"""Opt-in R1 single-arm lifecycle with injected machine and clock. No live path."""
from copy import deepcopy
from dataclasses import asdict
import time

from .archive import Journal
from .evaluate import finite, score_scan, score_window
from .r0 import _binding, _check_setting, _point, StopStudy, VARIABLES
from .r1_adapters import CAdapter, EAdapter
from .r1_report import exposure_metrics, metrics
from .timing import TimedArm


class _OutOfTime(Exception):
    """An admitted request exhausted its allowance before motion or retry."""


class _Run:
    def __init__(self, machine, plan, arm, journal, rejected, cancelled):
        self.machine, self.plan, self.arm = machine, plan, arm
        self.journal, self.rejected, self.cancelled = journal, rejected, cancelled
        self.seen, self.slot = set(), 0
        self.locked = None
        self.baselines, self.verifications, self.exposures = [], [], []

    def check(self):
        if self.cancelled():
            raise StopStudy("operator_stop")
        if not self.arm.can_continue():
            raise StopStudy(self.arm.summary()["reason"])

    def exposure(self, window_id, sample, accepted):
        # A failed frame can still have a fully measured charge pair.
        raw = sample.get("charge_windows", {}) if isinstance(sample, dict) else {}
        score = score_window(dict(charge_windows=raw, frames=[]), self.plan.scan)
        if self.arm.phase == "search" and self.arm.window(
                window_id, charge_pass=score["passed"], accepted=accepted):
            self.exposures.append(score)

    def acquire(self, phase, key, current, *, k1=None):
        full = k1 is None
        searching = phase == "search"
        windows = []
        grid = self.plan.scan.grid_k1 if full else (k1,)
        # Validate the entire setting before writing an intent or requesting motion.
        self.plan.domain.normalize(current, grid[0])
        def before_attempt(attempt):
            if not searching:
                return
            if attempt > 1:
                if self.arm.remaining_ns() <= 0:
                    raise _OutOfTime("retry_after_deadline")
            elif not windows and not self.arm.can_acquire():
                raise _OutOfTime("decision_overrun")

        for position, setting in enumerate(grid):
            target = dict(phase=phase, scan_id=key if full else None, current_a=list(current),
                          position=position if full else None, k1=setting)
            self.slot += 1
            windows.append(_point(self.machine, self.plan, self.journal, self.check,
                                  self.slot, target, self.rejected, self.seen,
                                  exposure=self.exposure if searching else None,
                                  before_attempt=before_attempt))
        if not full:
            return windows, None
        scan = dict(score_scan(windows, self.plan.scan), current_a=list(current))
        self.journal.record("scan_score", **scan)
        return windows, scan

    def search(self, adapter):
        arm, journal = self.arm, self.journal
        journal.record("seed", **adapter.seed)
        index = 0
        reason = "no_room"
        while True:
            self.check()
            index += 1
            action = f"a{index}"
            if not arm.admit(action):
                break
            query = adapter.propose()
            journal.record("query", action_id=action, **query)
            if query["status"] != "ready":
                reason = "algorithm_stopped"
                break
            if not arm.can_acquire():
                break
            try:
                windows, scan = self.acquire("search", f"s{index}", query["current_a"],
                                             k1=query.get("k1"))
            except _OutOfTime:
                break
            valid = scan is None or scan["fit_valid"]
            version = arm.commit_action(valid=valid)
            if version is None:
                if not valid and arm.remaining_ns() > 0:
                    raise StopStudy("invalid_search_fit")
                break
            observation = adapter.absorb(windows, scan)
            journal.record("observation", version=version, observation=observation)
            self.check()
            remaining = arm.remaining_ns()
            if remaining <= 0:
                break
            last = remaining < arm.cost.total_ns + arm.cost.publish_ns
            if adapter.due(version, last):
                current, eligible, evidence, checkpoint = adapter.snapshot()
                self.check()
                proposal_id = f"p{version}"
                journal.record("proposal", proposal_id=proposal_id, version=version,
                               eligible=eligible, evidence=evidence, checkpoint=checkpoint)
                arm.publish(proposal_id, version, current, eligible=eligible, evidence=evidence)
        return arm.freeze(early_reason=reason)

    def execute(self):
        baseline_windows = []
        for i in (1, 2):
            if not self.arm.can_scan():
                raise StopStudy(self.arm.summary()["reason"])
            key = f"b{i}"
            windows, scan = self.acquire("baseline", key, self.plan.initial_a)
            self.baselines.append(scan)
            baseline_windows.extend(windows)
            self.arm.baseline(key, self.plan.initial_a, passed=scan["passed"])
            if self.arm.phase == "restore":
                raise StopStudy(self.arm.summary()["reason"])

        # Model construction, seed processing and initialization all spend T.
        self.check()
        if self.arm.method == "E":
            adapter = EAdapter(self.plan, self.baselines, baseline_windows)
        else:
            adapter = CAdapter(self.plan, self.baselines)
        self.locked = self.search(adapter)
        if self.locked is None:
            return
        for i in (1, 2):
            if not self.arm.can_scan():
                raise StopStudy(self.arm.summary()["reason"])
            key = f"v{i}"
            _, scan = self.acquire("verification", key, self.locked.current_a)
            self.verifications.append(scan)
            self.arm.verification(key, self.locked.current_a, passed=scan["passed"])
        if self.arm.summary()["reason"] == "verification_overrun":
            raise StopStudy("verification_overrun")


def _state(machine, snapshot):
    state = deepcopy(snapshot)
    if hasattr(machine, "device"):
        state["current_readback_a"] = list(machine.device.readback())
    return state


def _restore(machine, initial, tolerance):
    machine.restore(initial)
    state = _state(machine, machine.verify_restored(initial))
    _check_setting(state, initial["current_a"], tolerance)
    if not finite(state.get("scan_k1")) or abs(state["scan_k1"] - initial["scan_k1"]) > 1e-6:
        raise RuntimeError("Scan quadrupole was not restored")
    return state


def run_arm(machine, plan, method, directory, *, stop_at_ns, cancelled=lambda: False,
            clock=time.monotonic_ns, pair_id=None, preflight=None, observer=None):
    """Run exactly one E or C attempt. Never apply the result or start another arm."""
    if method not in ("E", "C"):
        raise ValueError("Expected E or C")
    lease, contract, rejected = _binding(
        machine, plan, coordinates=((plan.initial_a, k) for k in plan.scan.grid_k1))
    with lease:
        config = dict(study="R1", method=method, plan=asdict(plan), variables=VARIABLES, contract=contract)
        if pair_id is not None:
            config["pair_id"] = pair_id
        journal = Journal(directory, config, observer=observer)
        arm = TimedArm(method, plan.budget, plan.e_cost if method == "E" else plan.c_cost,
                       plan.initial_a, plan.bounds_a, stop_at_ns=stop_at_ns,
                       tolerance_a=plan.tolerance_a, record=journal.record, clock=clock)
        run = _Run(machine, plan, arm, journal, rejected, cancelled)
        outcome = dict(status="completed", restoration="not_needed")
        armed = False
        try:
            run.check()
            initial = _state(machine, machine.snapshot())
            journal.record("initial", snapshot=initial)
            _check_setting(initial, plan.initial_a, plan.tolerance_a)
            if not finite(initial.get("scan_k1")):
                raise ValueError("Missing original K1")
            machine.verify_snapshot(initial)
            if preflight is not None:
                preflight(contract, initial)
            run.check()
            armed = True
            machine.prepare(initial, journal.root)
            run.execute()
        except StopStudy as exc:
            outcome.update(status="interrupted", error=str(exc))
        except Exception as exc:
            outcome.update(status="failed", error=f"{type(exc).__name__}: {exc}")
        finally:
            # Recovery must not depend on the clock, cancellation or a writable journal.
            if armed:
                recovery_started = time.monotonic_ns()
                try:
                    outcome["restored"] = _restore(machine, initial, plan.tolerance_a)
                    outcome["restoration"] = "verified"
                except Exception as exc:
                    outcome.update(restoration="failed", restore_error=str(exc))
                outcome["restore_elapsed_s"] = (time.monotonic_ns() - recovery_started) / 1e9
        if journal.failed:
            raise OSError(f"R1 journal failure. Restoration: {outcome['restoration']}")
        if outcome["status"] != "completed":
            arm.abort(outcome["error"])
        if armed:
            arm.restoration(verified=outcome["restoration"] == "verified")
        outcome["timing"] = arm.summary()
        outcome["measurement_status"] = outcome["status"]
        outcome["locked_current_a"] = list(run.locked.current_a) if run.locked else None
        outcome["exposure"] = exposure_metrics(run.exposures, plan.scan, outcome["timing"])
        outcome["metrics"] = metrics(run.baselines, run.verifications, outcome["timing"],
                                     outcome["status"] == "completed")
        if outcome["restoration"] == "failed":
            outcome["status"] = "restore_failed"
        journal.seal(outcome)
        return outcome
