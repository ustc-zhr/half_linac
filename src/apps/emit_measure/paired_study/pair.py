"""One offline R1 pair. No recovery resume, production backend or automatic apply."""
from dataclasses import asdict
from datetime import datetime, timezone
import json
import time
from uuid import uuid4

from .archive import Journal, artifact, encode, replay
from .evaluate import finite
from .pair_report import arm_record, comparison, fingerprint
from .r1 import run_arm
from .r1_report import verify_arm_events


def different_fields(a, b, path=""):
    """Return differing leaf paths so a preflight refusal is actionable."""
    if isinstance(a, dict) and isinstance(b, dict):
        found = []
        for key in sorted(a.keys() | b.keys()):
            child = f"{path}.{key}" if path else key
            if key not in a or key not in b:
                found.append(child)
            else:
                found.extend(different_fields(a[key], b[key], child))
        return found
    if isinstance(a, (tuple, list)) and isinstance(b, (tuple, list)) and len(a) == len(b):
        return [field for i, (x, y) in enumerate(zip(a, b))
                for field in different_fields(x, y, f"{path}[{i}]")]
    return [] if encode(a) == encode(b) else [path]


class _Settings:
    """Compare both snapshots under their respective leases before preparation."""
    def __init__(self, tolerance):
        self.tolerance = tolerance
        self.first = None

    def check(self, contract, initial):
        current = dict(contract=contract, exposure=initial.get("exposure"))
        if self.first is None:
            # Freeze a value copy even if the device reuses mutable metadata.
            self.first = (encode(current), tuple(initial["current_a"]), initial["scan_k1"])
            return
        metadata, start, k1 = self.first
        changed = different_fields(json.loads(metadata), current)
        if any(abs(x - y) > self.tolerance for x, y in zip(initial["current_a"], start)):
            changed.append("initial.current_a")
        if abs(initial["scan_k1"] - k1) > 1e-6:
            changed.append("initial.scan_k1")
        if changed:
            raise ValueError("Pair settings changed: " + ", ".join(changed))


def _save(root, name, data):
    path = root / name
    with path.open("xb") as stream:
        stream.write(encode(data) + b"\n")
    return artifact(root, path)


def run_pair(machine, plan, directory, *, order, stop_at_ns, drift_limit_pct,
             second_plan=None, clock=time.monotonic_ns, cancelled=lambda: False,
             progress=None, synthetic=False):
    """Execute the predeclared order. A clean restore and verified archive gate arm two."""
    if order not in ("EC", "CE"):
        raise ValueError("Order must be EC or CE")
    if machine.backend not in ("fake", "vm") or (synthetic and machine.backend != "fake"):
        raise ValueError("Expected an injected test double or HALF VM")
    if (not finite(drift_limit_pct) or drift_limit_pct < 0 or
            type(stop_at_ns) is not int or stop_at_ns < 0):
        raise ValueError("Specify a drift tolerance and a monotonic session stop")
    config = asdict(plan)
    other = config if second_plan is None else asdict(second_plan)
    changed = different_fields(config, other)
    manifest = dict(schema="half_r1_pair_v1", pair_id=uuid4().hex, order=order,
                    created_utc=datetime.now(timezone.utc).isoformat(), backend=machine.backend,
                    clock="synthetic" if synthetic else (
                        "monotonic_ns" if clock is time.monotonic_ns else "injected"),
                    stop_at_ns=stop_at_ns,
                    drift_limit_pct=drift_limit_pct, plan=config, config_sha256=fingerprint(config),
                    differences=changed, auto_apply=False, verification_feedback=False)
    if changed:
        manifest["rejected_plan"] = other
    book = Journal(directory, manifest)
    book.record("pair_plan", artifacts=[_save(book.root, "pair.json", manifest)])
    arms, settings = {}, _Settings(plan.tolerance_a)
    previous = 0

    def session_clock():
        nonlocal previous
        now = clock()
        if type(now) is not int or now < previous:
            raise ValueError("Pair monotonic clock failed")
        previous = now
        return now

    reason = "configuration_mismatch: " + ", ".join(changed) if changed else None

    for index, method in enumerate(order):
        if reason:
            break
        if cancelled():
            reason = "operator_stop"
            break
        if fingerprint(asdict(plan)) != manifest["config_sha256"]:
            reason = "configuration_changed"
            break
        # Hold back the entire second-arm allocation. An overrun cannot borrow it.
        limit = stop_at_ns - (1 - index) * plan.budget.total_ns
        try:
            now = session_clock()
        except (ValueError, OSError):
            reason = "pair_clock_failure"
            break
        if now + plan.budget.total_ns > limit:
            reason = "insufficient_pair_time" if not index else "insufficient_second_arm_time"
            break
        book.record("arm_start", method=method, index=index, stop_at_ns=limit)
        root = book.root / method

        def notify(kind, data):
            if progress is not None and kind in (
                    "arm", "search_start", "search_exposure", "published", "lock",
                    "scan_score", "verification_score", "recovery", "abort"):
                progress(method, kind, data)

        # An unsealed child or storage error propagates. The pair then remains
        # unsealed as evidence of interruption and cannot be exported.
        result = run_arm(machine, plan, method, root, stop_at_ns=limit,
                         cancelled=cancelled, clock=session_clock, pair_id=manifest["pair_id"],
                         preflight=settings.check, observer=notify)
        events = replay(root)
        if encode(verify_arm_events(events)) != encode(result):
            raise ValueError(f"Arm {method} differs from its sealed replay")
        arms[method] = arm_record(events, result)
        book.record("arm_end", method=method, status=result["status"],
                    artifacts=[artifact(book.root, root / "events.sha256")])
        if progress is not None:
            progress(method, "arm_end", arms[method])
        if result["status"] != "completed" or result["restoration"] != "verified":
            reason = f"{method}: " + result.get("restore_error", result.get("error", result["status"]))
        elif result["timing"]["overrun_ns"]:
            reason = f"{method}: global_time_overrun"

    summary = comparison(manifest, arms, reason)
    book.seal(dict(reason=reason, artifacts=[_save(book.root, "summary.json", summary)]))
    return summary
