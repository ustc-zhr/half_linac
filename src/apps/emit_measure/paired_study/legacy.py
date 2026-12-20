"""Read existing full-scan and Multipoint-BAX archives without touching old runs."""
from collections import Counter, defaultdict
import json
from pathlib import Path

from .evaluate import FRAMES, MONITORS, POSITIONS, ScanSpec, score_scan, score_window, window_record


def _read(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def _multipoint(doc, contract):
    cfg = doc["core"]["config"]
    limits = tuple(cfg[k]["minimum_nc"] * 1000 for k in MONITORS)
    records = doc["records"]
    grid = contract.get("scan_k1") or [r["k1"] for r in records if r["phase"] == "baseline"]
    energy = doc["domain"]["energy_mev"]
    if contract and contract["domain"] != doc["domain"]:
        raise ValueError("Inconsistent experiment and transport domains")
    spec = ScanSpec(limits, grid, energy, contract.get("projections", {}).get("x", ()))
    windows, fits = [], {}
    queries = 0
    for r in records:
        phase = r["phase"]
        scan_id = None
        if phase == "search":
            phase = "initialization" if queries < cfg["initial_queries"] else "active"
            queries += 1
        elif phase in ("baseline", "verification"):
            scan_id = phase
            fits[phase] = doc.get(phase + "_fit")
        else:
            raise ValueError("Unknown Multipoint-BAX phase")
        windows.append(window_record(r["measurement_id"], phase, r["current_a"], r["k1"],
                                     r.get("measurement") or {}, position=r.get("scan_index"),
                                     scan_id=scan_id, state=r.get("state"),
                                     acquisition_interval_s=r.get("acquisition_interval_s")))
    return spec, windows, fits


def _consbo(doc):
    cfg = doc["config"]
    if doc["optimizer"]["name"] != "cbo" or cfg["plane"] != "x":
        raise ValueError("Expected horizontal consBO archive")
    limits = (cfg["charge_constraint"], *cfg["additional_charge_constraints"])
    if [c["element_id"] for c in limits] != ["ICT01", "ICT02"]:
        raise ValueError("Expected ICT01 followed by ICT02")
    first = doc["records"][0]["result"]["point_results"]
    spec = ScanSpec(tuple(c["minimum_nc"]*1000 for c in limits),
                    tuple(r["k1"] for r in first), doc["measurement"]["energy_mev"])
    # One combined baseline observation is included in the C initial sample count.
    initial = doc["optimizer"]["initial_samples"] - 1
    windows, fits = [], {}
    queries = 0
    for r in doc["records"]:
        sid = "scan-" + str(r["index"])
        if sid in fits:
            raise ValueError("Duplicate scan index")
        if r["stage"] == "Search":
            phase = "initialization" if queries < initial else "active"
            queries += 1
        else:
            phase = {"Baseline": "baseline", "Verify best": "verification"}[r["stage"]]
        fits[sid] = r["values"].get("x") if r["valid"] else None
        monitors = (r["charge_summary"], r["additional_charge_summaries"]["ICT02"])
        if any(m.get("unit") != "nC" or len(m["samples"]) != FRAMES*POSITIONS for m in monitors):
            raise ValueError("Cannot associate full-scan charge samples with 21 windows")
        for i, point in enumerate(r["result"]["point_results"]):
            # Legacy scans have no common event ID. Preserve order, never infer pulse pairing.
            charges = {k: dict(samples=m["samples"][i*FRAMES:(i+1)*FRAMES], completed=True)
                       for k, m in zip(MONITORS, monitors)}
            measurement = dict(metadata=point, charge_windows=charges)
            windows.append(window_record(f"{sid}-{i}", phase, r["point"], point["k1"],
                                         measurement, scan_id=sid, position=i,
                                         association="ordered_groups_of_three"))
    return spec, windows, fits


def load_legacy(path):
    """Load a single explicitly selected archive. No globbing across other runs."""
    path = Path(path)
    doc = _read(path)
    if path.name == "multipoint_experiment.json":
        contract = path.with_name("multipoint_framework.json")
        return _multipoint(doc, _read(contract) if contract.is_file() else {})
    if path.name == "optimization.json":
        return _consbo(doc)
    raise ValueError("Select multipoint_experiment.json or optimization.json")


def audit_legacy(path):
    spec, windows, fits = load_legacy(path)
    by_scan, flags, seen = defaultdict(list), Counter(), set()
    stages = {phase: dict(attempts=0, valid=0, hits=0)
              for phase in ("initialization", "active", "search")}
    for w in windows:
        if w["window_id"] in seen:
            raise ValueError("Duplicate window ID")
        seen.add(w["window_id"])
        score = score_window(w, spec)
        flags.update(score["flags"])
        if w["scan_id"]:
            by_scan[w["scan_id"]].append(w)
        if w["phase"] in ("initialization", "active"):
            for stage in (stages[w["phase"]], stages["search"]):
                stage["attempts"] += 1
                stage["valid"] += int(score["charge_valid"])
                stage["hits"] += int(score["passed"] is True)
    if set(by_scan) != set(fits):
        raise ValueError("Missing scan records")
    for stage in stages.values():
        stage["fraction"] = stage["hits"] / stage["valid"] if stage["valid"] else None
    scans = [score_scan(rows, spec, archived_emit=fits[key]) for key, rows in by_scan.items()]
    return dict(source=Path(path).name, limits_pc=list(spec.limits_pc), flags=dict(flags),
                windows=len(windows), stages=stages, scans=scans)
