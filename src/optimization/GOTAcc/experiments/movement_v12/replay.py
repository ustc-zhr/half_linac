"""V1.2 paired replay on archived coordinates and synthetic HALF current windows."""
from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import numpy as np

from gotacc.interfaces.movement import MovementPolicy, MovementSession, MovementError
from gotacc.interfaces.movement_planning import FixedEnd
from experiments.movement_v11.generate import Case, fingerprint, generate
from .sources import RUN_IDS, current_geometry, half_inputs, load_archive, symmetric_k1

QUADS20 = tuple([f"QL{i:02d}" for i in range(7, 21)] + [f"QT{i:02d}" for i in range(1, 7)])
QUADS8 = ("QL01", "QL07", "QL09", "QL13", "QL18", "QT01", "QT05", "QT06")
MODES = ("original", "distance", "direction", "fixed_distance", "fixed_direction")


def policy_for(geometry, mode, limit=None):
    cls = FixedEnd if mode.startswith("fixed_") else MovementPolicy
    order = mode.removeprefix("fixed_")
    if order == "amps":
        order = "distance"
    axes = {}
    for name, span in zip(geometry.names, geometry.span, strict=True):
        axes[name] = dict(scale=1. if mode == "amps" else float(span), direction="up")
        if limit is not None:
            axes[name]["max_step"] = float(limit * span)
    return cls(geometry.names, dict(order=order, axes=axes))


class MemorySession(MovementSession):
    def _log(self, event, **details):
        if event == "plan":
            self.order = np.asarray(details["order"])


def visits(geometry, batch, fields, mode, *, policy=None):
    """Use the production dispatcher. Carry row IDs as metadata outside the physical axes."""
    x = geometry.points
    if batch <= 0 or len(x) % batch or any(len(v) != len(x) for v in fields.values()):
        raise ValueError("Incomplete batch or fields")
    position = geometry.initial
    if policy is None:
        policy = policy_for(geometry, mode)
    session = MemorySession(policy, lambda: position, lambda row: row[1:], "unused")
    visited = []

    def measure(row):
        nonlocal position
        i = int(row[0])
        position = row[1:]
        if not np.array_equal(position, x[i]):
            raise ValueError("Changed target")
        visited.append(i)
        return dict(row_id=i, **{k: v[i] for k, v in fields.items()})

    for first in range(0, len(x), batch):
        sl = slice(first, first + batch)
        ids = np.arange(first, first + batch)
        out = session.evaluate_batch(np.column_stack((ids, x[sl])), measure)
        if (not np.array_equal(np.sort(session.order), np.arange(batch))
                or not np.array_equal(visited[sl], first + session.order)
                or not np.array_equal(out["row_id"], ids)
                or any(not np.array_equal(out[k], values[sl]) for k, values in fields.items())):
            raise ValueError("Visit order or restored evaluation mismatch")
    return np.asarray(visited)


def stress(geometry, batch, limit):
    """Independent one-batch feasibility checks from identical original starts."""
    policy = policy_for(geometry, "distance", limit)
    original = rescued = failed = 0
    for first in range(0, len(geometry.points), batch):
        start = geometry.points[first - 1] if first else geometry.initial
        points = geometry.points[first:first + batch]
        if (abs(policy._deltas(start, points)) <= policy.limit).all():
            original += 1
            continue
        try:
            route = policy.plan(start, points)
        except MovementError:
            failed += 1
            continue
        if (abs(policy._deltas(start, points[route])) > policy.limit).any():
            raise ValueError("Step limit exceeded")
        rescued += 1
    return dict(limit=limit, original=original, rescued=rescued, failed=failed)


def compare(geometry, batch, fields, current):
    metrics = policy_for(geometry, "original")
    start = geometry.initial
    base = abs(metrics._deltas(start, geometry.points)).max(axis=0)
    modes = MODES + (("amps",) if current else ())
    for mode in modes:
        idx = visits(geometry, batch, fields, mode)
        points = geometry.points[idx]
        stats = metrics.statistics(start, points)
        axes = list(stats["axes"].values())
        delta = abs(metrics._deltas(start, points))
        peak = delta.max(axis=0)
        travel = stats["normalized_travel"]
        if mode == "original":
            baseline = travel
        endpoints = np.arange(batch - 1, len(idx), batch)
        if mode.startswith("fixed_") and (np.any(peak > base) or travel > baseline + 1e-10
                                         or not np.array_equal(idx[endpoints], endpoints)):
            raise ValueError("Fixed endpoint invariant violated")
        crossings = (np.diff(np.vstack((start, points)) < 0, axis=0).sum() if current else "")
        # A changed start can also loosen a per-batch cap on an interior edge.
        boundary = delta[batch::batch].max(axis=0, initial=0.)
        increased = peak > base
        yield dict(mode=mode, axes=len(axes), rows=len(points), batches=len(idx) // batch,
                   reordered=int(np.any((idx != np.arange(len(idx))).reshape(-1, batch), axis=1).sum()),
                   travel=travel, saving_pct=100 * (1 - travel / baseline) if baseline else 0.,
                   travel_A=delta.sum() if current else "", peak_A=peak.max() if current else "",
                   negative_transitions=crossings,
                   reversals=sum(a["reversals"] for a in axes), opposite=sum(a["opposite"] for a in axes),
                   peak_increased_axes=int(increased.sum()),
                   increased_at_boundary=int((increased & (boundary == peak)).sum()),
                   max_excess_span=float(((peak - base) / geometry.span).max(initial=0.)),
                   peak_span=(peak / geometry.span).max(),
                   boundary_span=(boundary / geometry.span).max())


def write_csv(path, rows):
    with path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=rows[0], lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def replay_inputs(half, cache, k1_cache, record):
    """Supply the same checked histories to each offline comparison."""
    profile, initial, audit = half_inputs(half)
    saved = []
    for key in RUN_IDS:
        path, = (half / "src/optimization/GOTAcc/runs").rglob(f"{key}/run_summary.json")
        data = load_archive(path.parent)
        saved.append(data)
        record("native", key, data.native, data.batch, data.fields)
        record("mapped", key, current_geometry(data.unit, QUADS20, profile, initial),
               data.batch, data.fields)
    first, second = saved[1:]
    audit["timing_initial_batch_equal_unit"] = bool(np.allclose(
        first.unit[:first.batch], second.unit[:second.batch], rtol=0, atol=1e-12))

    stamp = fingerprint()
    for track, dim, folder in (("constrained", len(QUADS8), cache),
                               ("paired_k1", 3, k1_cache)):
        folder.mkdir(parents=True, exist_ok=True)
        for seed in range(30):
            case = Case("constrained", dim, 16, seed)
            generate((case, folder, stamp))
            with np.load(folder / (case.key + ".npz"), allow_pickle=False) as data:
                geometry = (symmetric_k1(half, data["x"]) if track == "paired_k1" else
                            current_geometry(data["x"], QUADS8, profile, initial))
                y, c = case.evaluate(data["x"])
                ok = (c <= 0).all(axis=1)
                fields = dict(objectives=y, constraints=c, feasible=ok,
                              status=np.where(ok, "ok", "infeasible"))
                for key, saved_key in (("objectives", "y"), ("constraints", "c"),
                                       ("feasible", "feasible"), ("status", "status")):
                    if not np.array_equal(fields[key], data[saved_key]):
                        raise ValueError(f"{case.key} {key} mismatch")
                record(track, case.key, geometry, case.batch, fields)
    return audit


def run(half, cache, output):
    results, trials = [], []

    def record(track, key, geometry, batch, fields):
        tags = dict(track=track, case=key)
        current = track in ("constrained", "mapped")
        results.extend({**tags, **row} for row in compare(geometry, batch, fields, current))
        if current:
            for limit in (0.075, 0.09):
                trials.append({**tags, **stress(geometry, batch, limit)})

    audit = replay_inputs(half, cache, output / "trajectories", record)
    write_csv(output / "metrics.csv", results)
    write_csv(output / "steps.csv", trials)
    (output / "audit.json").write_text(json.dumps(audit, indent=2) + "\n", encoding="utf-8")
    print(audit)
    print(f"{len(results)} routes, {len(trials)} step trials in {output}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--half-root", type=Path, default=Path("../half_linac"))
    parser.add_argument("--cache", type=Path, default=Path("runs/movement_v11/trajectories"))
    parser.add_argument("--output", type=Path, default=Path("runs/movement_v12"))
    args = parser.parse_args()
    run(args.half_root, args.cache, args.output)
