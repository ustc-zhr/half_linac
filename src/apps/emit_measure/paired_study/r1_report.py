"""Recompute R1 scores and the frozen recommendation without any device handles."""
import json
from statistics import fmean

import numpy as np

from ..algorithms.multipoint_bax import Config, Domain
from .archive import replay
from .evaluate import MONITORS, ScanSpec, score_scan, score_window
from .r1_adapters import best_scan, emittance, recommendation_from_checkpoint
from .r1_plan import objective_from_scan


def exposure_metrics(scores, spec, timing):
    """Invalid charge breaks a low-charge streak and counts against conservative H."""
    n = len(scores)
    hits = sum(s["passed"] is True for s in scores)
    valid = sum(s["charge_valid"] for s in scores)
    longest = streak = 0
    for score in scores:
        streak = streak + 1 if score["passed"] is False else 0
        longest = max(longest, streak)
    by_channel = {}
    for i, key in enumerate(MONITORS):
        values = [s["charge_pc"][i] for s in scores if s["charge_pc"][i] is not None]
        count = sum(q >= spec.limits_pc[i] for q in values)
        by_channel[key] = dict(valid=len(values), hits=count,
                               fraction=count / len(values) if values else None)
    duration = (timing["deadline_ns"] - timing["start_ns"]
                if timing["start_ns"] is not None else None)
    return dict(valid_fraction=valid / n if n else None, conservative_H=hits / n if n else None,
                longest_low_streak=longest, monitors=by_channel,
                hits_per_budget_minute=hits * 60e9 / duration if duration and timing["frozen_ns"] is not None else None)


def metrics(baselines, verifications, timing, completed):
    base, final = ([emittance(s) for s in scans] for scans in (baselines, verifications))
    signed = None
    if len(base) == len(final) == 2 and all(s["fit_valid"] for s in baselines + verifications):
        signed = 100 * (1 - fmean(final) / fmean(base))
    if not completed:
        result = "incomplete"
    elif timing["no_recommendation"]:
        result = "no_recommendation"
    elif timing["at_start"]:
        result = "starting_point"
    elif len(final) != 2 or not all(s["passed"] for s in verifications):
        result = "verification_failed"
    elif signed <= 0:
        result = "no_improvement"
    else:
        result = "improved"
    gain = signed if result == "improved" else (0. if completed else None)
    return dict(result=result, G=gain, signed_percent=signed, H=timing["H"],
                baseline_mm_mrad=base, verification_mm_mrad=final,
                verification_pass=[s["passed"] for s in verifications])


def _verify_lock(snapshot, entries, scans, spec, method):
    if snapshot is None:
        return
    proposal_id = snapshot["proposal_id"]
    version = snapshot["version"]
    proposal = next(d for k, d in entries if k == "proposal" and d["proposal_id"] == proposal_id)
    if (not proposal["eligible"] or proposal["version"] != version
            or proposal["evidence"] != json.loads(snapshot["evidence_json"])):
        raise ValueError("Lock does not match its proposal")
    batches = {d["version"]: d["window_ids"] for k, d in entries
               if k == "batch_data" and d["version"] <= version}
    ids = [w for i in range(1, version + 1) for w in batches[i]]
    if len(ids) != snapshot["input_windows"]:
        raise ValueError("Wrong locked input size")
    if method == "C":
        by_ids = {tuple(s["window_ids"]): s for s in scans if s["phase"] == "search"}
        best = best_scan([by_ids[tuple(group)] for group in batches.values()])
        if best is None or best["scan_id"] != proposal["evidence"]["scan_id"]:
            raise ValueError("Wrong best feasible scan")
        point = best["current_a"]
    else:
        checkpoint = proposal["checkpoint"]
        if [o["measurement_id"] for o in checkpoint["observations"]] != ids:
            raise ValueError("Wrong E training prefix")
        objective = objective_from_scan(Domain(**checkpoint["domain"]), spec, Config(**checkpoint["config"]))
        rec = recommendation_from_checkpoint(objective, checkpoint)
        if rec.status != "predicted":
            raise ValueError("Locked E recommendation could not be reproduced")
        point = rec.current_a
    if not np.allclose(point, snapshot["current_a"], rtol=0, atol=1e-9):
        raise ValueError("Recomputed candidate differs from the lock")


def replay_arm(directory):
    """Verify the seal and raw images, refit scans, audit H/G and reproduce the lock."""
    return verify_arm_events(replay(directory))


def verify_arm_events(events):
    """Recompute one arm from events whose seal and artifacts were verified by replay."""
    entries = [(e["kind"], e["data"]) for e in events]
    config, result = entries[0][1]["config"], entries[-1][1]
    if config.get("study") != "R1":
        raise ValueError("Expected an R1 attempt")
    spec = ScanSpec(**config["plan"]["scan"])
    timing = result["timing"]
    windows = {d["window_id"]: d for k, d in entries if k == "window"}
    failed = {d["window_id"]: d["partial"] for k, d in entries if k == "failure"}
    scans, exposure, published = [], [], []
    snapshot = None
    for kind, data in entries:
        if kind == "scan_score":
            rows = [windows[w] for w in data["window_ids"]]
            scan = dict(score_scan(rows, spec), current_a=rows[0]["current_a"])
            if scan["passed"] != data["passed"] or scan["fit_valid"] != data["fit_valid"]:
                raise ValueError("Inconsistent scan result")
            scans.append(scan)
        elif kind == "search_exposure":
            key = data["window_id"]
            raw = windows.get(key, failed.get(key))
            if key in windows and raw["phase"] != "search":
                raise ValueError("Held-out data entered search")
            charges = raw.get("charge_windows", {}) if isinstance(raw, dict) else {}
            score = score_window(dict(frames=[], charge_windows=charges), spec)
            if score["passed"] != data["charge_pass"]:
                raise ValueError("Inconsistent charge exposure")
            if data["completed_ns"] <= timing["deadline_ns"]:
                exposure.append(score)
        elif kind == "published":
            if data["completed_ns"] > timing["deadline_ns"]:
                raise ValueError("Late publication")
            published.append(data)
        elif kind == "lock":
            snapshot = data["snapshot"]
            if bool(snapshot) != bool(published) or (published and any(
                    published[-1][key] != snapshot[key] for key in ("version", "proposal_id", "completed_ns"))):
                raise ValueError("Not the last eligible publication")
    if result["locked_current_a"] != (snapshot["current_a"] if snapshot else None):
        raise ValueError("Summary and locked settings differ")
    _verify_lock(snapshot, entries, scans, spec, config["method"])
    if exposure_metrics(exposure, spec, timing) != result["exposure"]:
        raise ValueError("Inconsistent exposure diagnostics")
    valid = [s["passed"] for s in exposure if s["charge_valid"]]
    h = sum(valid) / len(valid) if valid else None
    if (len(exposure), len(valid), h) != (timing["on_time"], timing["valid"], timing["H"]):
        raise ValueError("Inconsistent H denominator or exposure")
    base = [s for s in scans if s["phase"] == "baseline"]
    final = [s for s in scans if s["phase"] == "verification"]
    completed = result["measurement_status"] == "completed"
    computed = metrics(base, final, timing, completed)
    if computed != result["metrics"]:
        raise ValueError("Recomputed results differ from archived metrics")
    return result
