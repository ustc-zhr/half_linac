"""Read-only R1 pair audit, descriptive comparisons and CSV export."""
import csv
from hashlib import sha256
import json
from pathlib import Path
from statistics import fmean

from .archive import encode, replay
from .evaluate import MONITORS
from .r1_report import verify_arm_events


def fingerprint(config):
    return sha256(encode(config)).hexdigest()


def relative_gap(a, b):
    """Symmetric absolute percentage difference for positive baseline emittances."""
    return 200 * abs(a - b) / (a + b) if a and b else None


def arm_record(events, result):
    initial = None
    scans, marks = [], {}
    compute_ns = 0
    for event in events:
        kind, data, stamp = event["kind"], event["data"], event["monotonic_ns"]
        if kind == "initial":
            initial = data["snapshot"]
        elif kind == "scan_score":
            scans.append(data)
        elif kind == "request":
            marks.setdefault(data["phase"], stamp)
        elif kind == "query":
            compute_ns += stamp - marks["admission_request"]
        elif kind == "proposal":
            compute_ns += stamp - marks["observation"]
        elif kind == "observation":
            compute_ns += stamp - marks["batch_committed"]
        marks[kind] = stamp

    def elapsed(start, end):
        if start in marks and end in marks:
            return (marks[end] - marks[start]) / 1e9
        return None

    base = result["metrics"]["baseline_mm_mrad"]
    verified = [s for s in scans if s["phase"] == "verification"]
    return dict(result=result, initial=initial,
                baseline_gap_pct=relative_gap(*base) if len(base) == 2 else None,
                search_scans=sum(s["phase"] == "search" for s in scans),
                full_scans=len(scans), verification_pc=[
                    [s["monitors"][k]["value_pc"] for k in MONITORS] for s in verified],
                elapsed_s=dict(total=elapsed("start", "finish"),
                               baseline=elapsed("baseline", "baseline_score"),
                               search=elapsed("search_start", "lock"),
                               verification=elapsed("verification", "verification_score"),
                               compute_and_log=compute_ns / 1e9,
                               restore=result.get("restore_elapsed_s")))


def comparison(manifest, arms, reason):
    """Always report E minus C. Drift is a flag, never a post-hoc exclusion."""
    complete = reason is None and len(arms) == 2 and all(
        a["result"]["status"] == "completed" and a["result"]["restoration"] == "verified"
        for a in arms.values())
    tolerance = manifest["drift_limit_pct"]
    flags = [method + "_baseline" for method, a in arms.items()
             if a["baseline_gap_pct"] is not None and a["baseline_gap_pct"] > tolerance]
    gap, readback, gain, hit = None, None, None, None
    if set(arms) == {"C", "E"}:
        e, c = (arms[m]["result"]["metrics"] for m in "EC")
        bases = [m["baseline_mm_mrad"] for m in (e, c)]
        if all(len(b) == 2 and all(b) for b in bases):
            gap = relative_gap(*map(fmean, bases))
            if gap > tolerance:
                flags.append("between_baselines")
        if all(a["initial"] is not None for a in arms.values()):
            x, y = (arms[m]["initial"]["current_readback_a"] for m in "EC")
            readback = [a - b for a, b in zip(x, y)]
            if any(abs(d) > manifest["plan"]["tolerance_a"] for d in readback):
                flags.append("between_readbacks")
        if complete:
            gain = e["G"] - c["G"]
            if e["H"] is not None and c["H"] is not None:
                hit = 100 * (e["H"] - c["H"])
    return dict(pair_id=manifest["pair_id"], order=manifest["order"], created_utc=manifest["created_utc"],
                limits_pc=list(manifest["plan"]["scan"]["limits_pc"]),
                search_ns=manifest["plan"]["budget"]["search_ns"],
                drift_limit_pct=manifest["drift_limit_pct"],
                backend=manifest["backend"], clock=manifest["clock"],
                config_sha256=manifest["config_sha256"], started=bool(arms), complete=complete,
                reason=reason, flags=flags, baseline_gap_pct=gap, readback_delta_a=readback,
                delta_G_pp=gain, delta_H_pp=hit, arms=arms)


def replay_pair(directory):
    """Verify every seal and artifact before rebuilding any comparison."""
    root = Path(directory)
    events = replay(root)
    manifest = json.loads((root / "pair.json").read_bytes())
    config = events[0]["data"]["config"]
    if (config.get("schema") != "half_r1_pair_v1" or manifest != config
            or manifest["order"] not in ("EC", "CE")
            or fingerprint(manifest["plan"]) != manifest["config_sha256"]):
        raise ValueError("Invalid pair identity or configuration")
    methods = [e["data"]["method"] for e in events if e["kind"] == "arm_end"]
    if methods != list(manifest["order"][:len(methods)]):
        raise ValueError("Missing, repeated or reordered arm")
    arms = {}
    for method in methods:
        try:
            rows = replay(root / method)
            cfg = rows[0]["data"]["config"]
            if (cfg.get("pair_id") != manifest["pair_id"] or cfg["method"] != method
                    or fingerprint(cfg["plan"]) != manifest["config_sha256"]):
                raise ValueError("Arm ID, method or plan mismatch")
            arms[method] = arm_record(rows, verify_arm_events(rows))
        except (KeyError, ValueError, OSError) as exc:
            raise ValueError(f"Arm {method}: {exc}") from exc
    computed = comparison(manifest, arms, events[-1]["data"]["reason"])
    if computed != json.loads((root / "summary.json").read_bytes()):
        raise ValueError("Recomputed comparison differs from pair summary")
    return computed

def _row(pair):
    row = {k: v for k, v in pair.items() if k != "arms"}
    row["flags"] = "|".join(row["flags"])
    for method in "EC":
        arm = pair["arms"].get(method, {})
        result = arm.get("result", {})
        metrics = result.get("metrics", {})
        timing = result.get("timing", {})
        fields = {key: result.get(key) for key in ("status", "restoration", "locked_current_a")}
        fields.update({key: timing.get(key) for key in (
            "attempts", "on_time", "late", "valid", "hits", "model_windows", "locked_windows")})
        fields.update({key: metrics.get(key) for key in ("G", "H", "signed_percent", "result")})
        fields.update({key: arm.get(key) for key in ("baseline_gap_pct", "search_scans", "full_scans")})
        for phase in ("total", "baseline", "search", "verification", "compute_and_log", "restore"):
            fields[phase + "_s"] = arm.get("elapsed_s", {}).get(phase)
        for i in (0, 1):
            def item(values):
                return values[i] if values and i < len(values) else None
            fields[f"baseline{i+1}_mm_mrad"] = item(metrics.get("baseline_mm_mrad"))
            fields[f"verify{i+1}_mm_mrad"] = item(metrics.get("verification_mm_mrad"))
            fields[f"verify{i+1}_passed"] = item(metrics.get("verification_pass"))
            charges = item(arm.get("verification_pc"))
            for j, channel in enumerate(MONITORS):
                fields[f"verify{i+1}_{channel}_pc"] = charges[j] if charges else None
        row.update({method + "_" + k: v for k, v in fields.items()})
    return row


def export_pairs(directories, destination):
    """Audit first. Never truncate a prior export or count the same attempt twice."""
    pairs = [replay_pair(d) for d in directories]
    if not pairs or len({p["pair_id"] for p in pairs}) != len(pairs):
        raise ValueError("Expected unique pair IDs")
    if len({(p["backend"], p["clock"]) for p in pairs}) != 1:
        raise ValueError("Do not pool different backends or clock modes")
    rows = [_row(pair) for pair in pairs]
    with Path(destination).open("x", encoding="utf-8-sig", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    g = [p["delta_G_pp"] for p in pairs if p["delta_G_pp"] is not None]
    h = [p["delta_H_pp"] for p in pairs if p["delta_H_pp"] is not None]
    return dict(planned=len(pairs), started=sum(p["started"] for p in pairs),
                complete=sum(p["complete"] for p in pairs), flagged=sum(bool(p["flags"]) for p in pairs),
                mean_delta_G_pp=fmean(g) if g else None, H_pairs=len(h),
                mean_delta_H_pp=fmean(h) if h else None, mean_delta_G_missing_pairs_zero_pp=sum(g)/len(pairs))
