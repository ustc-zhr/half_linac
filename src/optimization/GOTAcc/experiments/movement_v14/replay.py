"""Joint distance and direction study on the V1.3 comparison cohort."""
from __future__ import annotations

import argparse
import csv
from pathlib import Path
from time import process_time_ns

import numpy as np

from experiments.movement_v12.replay import replay_inputs, visits, write_csv
from experiments.movement_v13.replay import TimedSearch
from gotacc.interfaces.movement_planning import JointSearch

BUDGETS = (0., 0.02, 0.05, 0.10)


def prefix_counts(delta, batch, policy):
    """Independent cumulative counts after each batch, skipping inactive steps per axis."""
    counts = np.zeros((len(delta) // batch, delta.shape[1], 2), dtype=int)
    for i, column in enumerate(delta.T):
        active = np.flatnonzero(abs(column) > policy.deadband[i])
        signs = np.sign(column[active])
        turns = active[1:][np.diff(signs) != 0]
        opposite = active[signs * policy.direction[i] < 0]
        np.add.at(counts[:, i, 0], turns // batch, 1)
        np.add.at(counts[:, i, 1], opposite // batch, 1)
    return counts.cumsum(axis=0)


def measure(geometry, batch, order, policy):
    x = geometry.points[order]
    if (not np.array_equal(np.sort(order.reshape(-1, batch), axis=1).ravel(), np.arange(len(x)))
            or not np.array_equal(order[batch - 1::batch], np.arange(batch - 1, len(x), batch))):
        raise ValueError("Changed batch membership or endpoint")
    delta = np.diff(x, axis=0, prepend=geometry.initial[None])
    stats = policy.statistics(geometry.initial, x)
    axes = list(stats["axes"].values())
    counts = prefix_counts(delta, batch, policy)
    totals = np.array([[axis["reversals"], axis["opposite"]] for axis in axes])
    if not np.array_equal(counts[-1], totals):
        raise ValueError("Inconsistent cross-batch direction counts")
    steps = abs(delta).reshape(-1, batch, x.shape[1])
    return dict(peak=steps.max(axis=1), travel=(steps / geometry.span).sum(axis=(1, 2)),
                counts=counts, totals=totals, physical=steps.sum())


def validate(trial, reference, original, budget, *, per_axis=False):
    if np.any(trial["peak"] > reference["peak"]):
        raise ValueError("Batch peak above V1.3 strict")
    if np.any(trial["travel"] > np.minimum(reference["travel"] * (1 + budget), original)):
        raise ValueError("Batch travel ceiling exceeded")
    if per_axis and np.any(trial["counts"] > reference["counts"]):
        raise ValueError("Individual axis direction counts increased")
    if np.any(trial["counts"].sum(axis=1) > reference["counts"].sum(axis=1)):
        raise ValueError("Cumulative reversals or opposite steps increased")


class TimedJoint(JointSearch):
    def __init__(self, geometry, budget, direction, *, per_axis=False):
        axes = {n: dict(scale=float(s), direction=direction)
                for n, s in zip(geometry.names, geometry.span, strict=True)}
        super().__init__(geometry.names, dict(order="distance", axes=axes),
                         travel_budget=budget, per_axis=per_axis)
        self.cpu_ms = []

    def plan(self, start, points):
        t = process_time_ns()
        order = super().plan(start, points)
        self.cpu_ms.append((process_time_ns() - t) / 1e6)
        return order


def compare(geometry, batch, fields, *, current, direction="up", budgets=BUDGETS):
    strict = TimedSearch(geometry, keep_fixed_peaks=True)
    base_order = visits(geometry, batch, fields, "strict", policy=strict)
    # Distance-only V1.3 has the same route under either direction convention.
    counter = TimedJoint(geometry, 0, direction)
    reference = measure(geometry, batch, base_order, counter)
    original = measure(geometry, batch, np.arange(len(geometry.points)), counter)["travel"]
    variants = [(budget, False) for budget in (None, *budgets)]
    if direction == "up" and 0.05 in budgets:
        variants.append((0.05, True))
    for budget, per_axis in variants:
        if budget is None:
            policy, order, data = strict, base_order, reference
            mode = "strict"
        else:
            policy = TimedJoint(geometry, budget, direction, per_axis=per_axis)
            order = visits(geometry, batch, fields, "joint", policy=policy)
            data = measure(geometry, batch, order, policy)
            validate(data, reference, original, budget, per_axis=per_axis)
            mode = "axis_5" if per_axis else f"joint_{budget * 100:g}"
        total = data["travel"].sum()
        rev, opp = data["totals"].sum(axis=0)
        base_rev, base_opp = reference["totals"].sum(axis=0)
        above = (data["totals"] > reference["totals"]).sum(axis=0)
        changed = (order != base_order).reshape(-1, batch).any(axis=1)
        yield dict(mode=mode, direction=direction, rows=len(order), batches=len(changed),
                   changed=int(changed.sum()), travel=total, travel_A=data["physical"] if current else "",
                   saving_pct=100 * (1 - total / original.sum()) if original.sum() else 0.,
                   extra_pct=100 * (total / reference["travel"].sum() - 1) if total else 0.,
                   reversals=rev, opposite=opp, fewer_reversals=base_rev - rev,
                   fewer_opposite=base_opp - opp,
                   more_reversal_axes=above[0], more_opposite_axes=above[1],
                   peak_increases=int((data["peak"] > reference["peak"]).sum())), policy.cpu_ms


def run(half, cache, k1_cache, output):
    report = Path(__file__).resolve().parents[1] / "movement_v13/report/metrics.csv"
    with report.open(encoding="utf-8") as stream:
        baseline = {(r["track"], r["case"]): r for r in csv.DictReader(stream)}
    rows, times = [], {}

    def record(track, key, geometry, batch, fields):
        saved = baseline.pop((track, key))
        settings = [("up", BUDGETS)]
        if track == "constrained":
            settings.append(("down", (0.05,)))
        for direction, budgets in settings:
            for row, elapsed in compare(geometry, batch, fields, current=track in ("constrained", "mapped"),
                                        direction=direction, budgets=budgets):
                if row["mode"] == "strict" and direction == "up":
                    if (not np.isclose(row["travel"], float(saved["strict_travel"]), rtol=1e-10, atol=1e-12)
                            or row["reversals"] != int(saved["strict_reversals"])
                            or row["opposite"] != int(saved["strict_opposite"])):
                        raise ValueError(f"{key} differs from V1.3")
                rows.append(dict(track=track, case=key, **row))
                times.setdefault((track, direction, row["mode"]), []).extend(elapsed)

    replay_inputs(half, cache, k1_cache, record)
    if baseline:
        raise ValueError("Missing V1.3 cases")
    output.mkdir(parents=True, exist_ok=True)
    write_csv(output / "metrics.csv", rows)
    write_csv(output / "timings.csv", [
        dict(track=track, direction=direction, mode=mode, batches=len(values),
             median_cpu_ms=np.median(values), p95_cpu_ms=np.percentile(values, 95))
        for (track, direction, mode), values in times.items()])
    print(f"{len(rows)} routes, {sum(r['batches'] for r in rows)} batches verified in {output}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--half-root", type=Path, default=Path("../half_linac"))
    parser.add_argument("--cache", type=Path, default=Path("runs/movement_v11/trajectories"))
    parser.add_argument("--k1-cache", type=Path, default=Path("runs/movement_v12/trajectories"))
    parser.add_argument("--output", type=Path, default=Path("runs/movement_v14"))
    args = parser.parse_args()
    run(args.half_root, args.cache, args.k1_cache, args.output)
