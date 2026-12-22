"""Read a fixed HALF archive cohort as data. Never instantiate an archived backend."""
from __future__ import annotations

from collections import Counter
from dataclasses import dataclass
import json
from pathlib import Path
from zipfile import ZipFile

import numpy as np
import yaml


RUN_IDS = ("20261012_124134_702034", "20261016_184941_166648", "20261019_142404_038263")
CYCLE = "cycle_20261208_091905.zip"
LIBRARY = Path(__file__).resolve().parents[2] / "config/pv_libraries/half_pvlist.json"


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


@dataclass
class Geometry:
    names: tuple[str, ...]
    initial: np.ndarray
    points: np.ndarray
    span: np.ndarray

    def __post_init__(self):
        n = len(self.names)
        if (not n or len(set(self.names)) != n or self.points.ndim != 2
                or not len(self.points) or self.points.shape[1] != n
                or self.initial.shape != (n,) or self.span.shape != (n,)
                or not (self.span > 0).all()
                or not all(np.isfinite(x).all() for x in (self.initial, self.points, self.span))):
            raise ValueError("Invalid axes, positions or normalization")


@dataclass
class Archive:
    batch: int
    native: Geometry
    unit: np.ndarray
    fields: dict[str, np.ndarray]


def with_links(base, state, options):
    """Project saved delta links in memory, including gains and target offsets."""
    if options["write_policy"] == "none" and not state:
        return base
    rules = state["rules"]
    if (options["write_policy"] != "delta_link" or state["policy"] != "delta_link"
            or state["version"] != 1 or not rules or rules != options["write_policy_kwargs"]["links"]):
        raise ValueError("Inconsistent delta links")
    index = np.array([r["source_index"] for r in rules])
    gain = np.array([r["scale"] for r in rules])
    targets = np.asarray(state["target_initial"])
    if (index.dtype.kind not in "iu" or np.any(index < 0) or np.any(index >= len(base.names))
            or targets.shape != index.shape
            or not np.array_equal(base.initial[index], state["source_initial"])):
        raise ValueError("Invalid delta link initial state")
    followers = targets + gain * (base.points[:, index] - base.initial[index])
    return Geometry(base.names + tuple(r["target_pv"] for r in rules),
                    np.r_[base.initial, targets], np.column_stack((base.points, followers)),
                    np.r_[base.span, abs(gain) * base.span[index]])


def load_archive(directory):
    summary = read_json(directory / "run_summary.json")
    task = yaml.safe_load((directory / "task_config.yaml").read_text(encoding="utf-8"))
    opt = task["optimizer"]["kwargs"]
    backend = task["backend"]
    options = backend["kwargs"]
    batch = opt["pop_size"]
    expected = batch * (1 + opt["n_generations"])
    if (summary["run_state"] != "Finished" or summary["run_id"] != directory.name
            or summary["task"]["algorithm"] != "ConsMGGPO" or task["optimizer"]["name"] != "consmggpo"
            or backend["bounds_mode"] != "absolute" or options["combine_mode"] != "vector"
            or batch <= 0 or opt["evals_per_gen"] != batch or summary["eval_count"] != expected):
        raise ValueError(f"Unsupported batch history in {directory}")
    names = tuple(options["variable_names"])
    initial = np.array([summary["initial_x"][key] for key in names])
    rows = [json.loads(line) for line in (directory / "evaluations.jsonl").read_text().splitlines()]
    if ([r["eval_id"] for r in rows] != list(range(1, expected + 1))
            or any(set(r["x_values"]) != set(names) or type(r["feasible"]) is not bool
                   or r["status"] != ("ok" if r["feasible"] else "infeasible") for r in rows)):
        raise ValueError("Missing or inconsistent evaluation")
    x = np.array([[r["x_values"][key] for key in names] for r in rows])
    fields = {key: np.array([r[source] for r in rows]) for key, source in (
        ("objectives", "objective_values"), ("constraints", "constraint_values"),
        ("feasible", "feasible"), ("status", "status"))}
    history = np.loadtxt(directory / "history.dat", ndmin=2)
    table = np.column_stack((x, fields["objectives"], fields["constraints"], fields["feasible"]))
    if (history.shape != table.shape or not np.isfinite(table).all()
            or fields["objectives"].shape != (expected, opt["n_objectives"])
            or fields["constraints"].shape != (expected, len(options["constraint_names"]))
            or not np.allclose(history, table, atol=5.01e-7, rtol=0)):
        raise ValueError("Candidate, objective, constraint or feasibility differs from history.dat")
    low, high = np.asarray(backend["bounds"]).T
    base = Geometry(names, initial, x, high - low)
    if np.any(x < low) or np.any(x > high):
        raise ValueError("Candidate outside archived bounds")
    return Archive(batch, with_links(base, summary["write_policy_state"], options),
                   (x - low) / base.span, fields)


def current_geometry(unit, names, profile, initial):
    """Map dimensionless rows to local windows, never clip individual candidates."""
    lower, upper = np.array([[profile[n]["low"], profile[n]["high"]] for n in names]).T
    start = np.array([initial[n] for n in names])
    span = upper - lower
    if (unit.ndim != 2 or unit.shape[1] != len(names) or not np.all((unit >= 0) & (unit <= 1))
            or np.any(start < lower) or np.any(start > upper)):
        raise ValueError("Outside current or unit bounds")
    lo = np.maximum(lower, start - 0.05 * span)
    hi = np.minimum(upper, start + 0.05 * span)
    return Geometry(tuple(names), start, lo + unit * (hi - lo), span)


def half_inputs(root):
    config = root / "configs/machines/half"
    magnets = {e["id"]: e["limits"] for e in read_json(config / "machine.json")["elements"]
               if e["kind"] == "quad"}
    profile = {n: m["current_set"] for n, m in magnets.items()}
    channels = read_json(config / "control_backends/real.json")["channels"]
    knobs = [k for k in read_json(LIBRARY)["knobs"] if k["group"] == "quadrupole-current"]
    if len(knobs) != len(profile) or {k["name"] for k in knobs} != set(profile):
        raise ValueError("Quadrupole inventory mismatch")
    for k in knobs:
        n = k["name"]
        bounds = profile[n]
        if (bounds["unit"] != "A" or not bounds["low"] < bounds["high"]
                or channels[n]["current_set"] != k["pv_name"]
                or channels[n]["current_readback"] != k["readback"]):
            raise ValueError(f"{n} current range or channel mismatch")

    with ZipFile(root / "runs/cycle" / CYCLE) as archive:
        path, = [p for p in archive.namelist() if p.endswith("/events.jsonl")]
        events = [json.loads(line) for line in archive.read(path).splitlines()]
    header = events[0]
    if (header["event"], header["machine"], header["backend"], header["simulation"]) != (
            "start", "half", "real", False):
        raise ValueError("Unexpected cycle provenance")
    initial, last = {}, {}
    steps = []
    for e in events:
        if e["event"] == "initial":
            n, = e["magnets"]
            if n not in profile:
                continue
            if (n in initial or e["set_pv"] != channels[n]["current_set"]
                    or e["read_pv"] != channels[n]["current_readback"]):
                raise ValueError(f"Invalid cycle initial for {n}")
            initial[n] = last[n] = e["initial"]
        elif e["event"] == "write" and e["magnet"] in profile:
            n = e["magnet"]
            steps.append(e["value"] - last[n])
            last[n] = e["value"]
        else:
            continue
        if not profile[n]["low"] <= last[n] <= profile[n]["high"]:
            raise ValueError(f"Out-of-range cycle entry for {n}")

    # These are separate actions. Never chain them into a candidate batch.
    changes = []
    for f in sorted((root / "runs/1003").glob("matching_execution_*/execution.json")):
        entry = read_json(f)
        if (entry["schema"] != "matching_k1_execution_v1" or entry["machine"] != "half"
                or entry["status"] != "applied" or entry["backend"] != "real"
                or entry["errors"] or set(entry["verified"]) != set(entry["targets"])):
            raise ValueError(f"Unexpected matching record in {f}")
        for n, t in entry["targets"].items():
            k = magnets[n]["K1"]
            change = t["suggested"] - entry["original"][n]
            if (k["unit"] != "1/m^2" or channels[n]["K1"] != t["pv"]
                    or t["current"] != entry["original"][n]
                    or not np.isclose(t["change"], change, atol=1e-12, rtol=0)
                    or not k["low"] <= t["suggested"] <= k["high"]
                    or abs(change) > k["max_change"]):
                raise ValueError(f"Unexpected K1 change for {n}")
            changes.append(change)
    ranges = Counter((b["low"], b["high"]) for b in profile.values())
    audit = dict(ranges_A={str(k): v for k, v in sorted(ranges.items())}, initial=len(initial),
                 cycle_commands=len(steps), cycle_peak_A=max(map(abs, steps)),
                 cycle_end=events[-1]["event"], k1_changes=len(changes),
                 k1_max_change=max(map(abs, changes)))
    return profile, initial, audit


def symmetric_k1(root, unit):
    """Return relative K1 offsets for BL01. No absolute setting or current is inferred."""
    apps = root / "configs/machines/half/apps"
    pairs = read_json(apps / "symmetric_quad_adjust.json")
    sections = read_json(apps / "dispersion_correction.json")["sections"]
    section, = [s for s in sections if s["id"] == "bl01"]
    if (pairs["write_channel"] != "K1" or unit.ndim != 2 or unit.shape[1] != len(pairs["pairs"])
            or not np.all((unit >= 0) & (unit <= 1))):
        raise ValueError("Invalid symmetric K1 inputs")
    names, offsets, spans = [], [], []
    for i, (pair, knob) in enumerate(zip(pairs["pairs"], section["knobs"], strict=True)):
        left, right = pair["left"], pair["right"]
        scan = knob["scan"]
        if (knob["devices"] != {left: 1, right: 1}
                or scan["unit"] != "1/m^2" or scan["mode"] != "relative"):
            raise ValueError("K1 pair or relative scan mismatch")
        width = 2 * scan["max_offset"]
        delta = (unit[:, i] - 0.5) * width
        names.extend((left, right))
        offsets.extend((delta, delta))
        spans.extend((width, width))
    return Geometry(tuple(names), np.zeros(len(names)), np.column_stack(offsets), np.array(spans))
