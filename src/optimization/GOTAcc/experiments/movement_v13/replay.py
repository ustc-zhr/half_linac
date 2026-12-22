"""Compare fixed-endpoint search against V1.2 using the same checked input rows."""
from __future__ import annotations

import argparse
import csv
from pathlib import Path
from time import process_time_ns

import numpy as np

from experiments.movement_v12.replay import policy_for, replay_inputs, visits, write_csv
from .search import optimal_length
from gotacc.interfaces.movement_planning import LocalSearch, edge_costs


class TimedSearch(LocalSearch):
    def __init__(self, geometry, *, keep_fixed_peaks=False):
        axes = {name: dict(scale=float(span), direction="up")
                for name, span in zip(geometry.names, geometry.span, strict=True)}
        super().__init__(geometry.names, dict(order="distance", axes=axes),
                         keep_fixed_peaks=keep_fixed_peaks)
        self.cpu_ms = []

    def plan(self, start, points):
        before = process_time_ns()
        result = super().plan(start, points)
        self.cpu_ms.append((process_time_ns() - before) / 1e6)
        return result


def assess_batches(geometry, batch, fixed, local, strict):
    """Validate fixed-endpoint routes independently of the search code."""
    x, scale = geometry.points, geometry.span
    greedy = policy_for(geometry, "distance")
    rows = []
    for i in range(0, len(x), batch):
        sl = slice(i, i + batch)
        start = geometry.initial if not i else x[i - 1]
        points = x[sl]
        base = np.abs(np.diff(points, axis=0, prepend=start[None, :]))
        cap = base.max(axis=0)
        row = dict(batch=i // batch, original=(base / scale).sum())
        peaks = {}
        for name, order in (("fixed", fixed[sl]), ("local", local[sl]), ("strict", strict[sl])):
            if (not np.array_equal(np.sort(order), np.arange(i, i + batch))
                    or order[-1] != i + batch - 1):
                raise ValueError("Changed batch membership or endpoint")
            delta = np.abs(np.diff(x[order], axis=0, prepend=start[None, :]))
            peaks[name] = delta.max(axis=0)
            row[name] = (delta / scale).sum()
            ceiling = peaks["fixed"] if name == "strict" else cap
            travel_cap = row["original"] if name == "fixed" else row["fixed"]
            if (peaks[name] > ceiling).any() or row[name] > travel_cap:
                raise ValueError(f"{name} route exceeded a peak or travel ceiling")
        row["local_above_fixed"] = int((peaks["local"] > peaks["fixed"]).sum())

        # Distinguish V1.2 tail rejection from no improvement on the prefix.
        if not np.array_equal(fixed[sl], np.arange(i, i + batch)):
            reason = "accepted"
        elif batch <= 2:
            reason = "unchanged"
        else:
            prefix = greedy.plan(start, points[:-1])
            if np.array_equal(prefix, np.arange(batch - 1)):
                reason = "unchanged"
            elif np.any(abs(points[prefix[-1]] - points[-1]) > cap):
                reason = "peak"
            else:
                reason = "travel"
        row["v12_result"] = reason
        row["improved"] = int(row["fixed"] - row["local"] > 1e-12)
        row["strict_improved"] = int(row["fixed"] - row["strict"] > 1e-12)
        for mode, label, ceiling in (("local", "optimum", cap),
                                     ("strict", "strict_optimum", peaks["fixed"])):
            row[label] = ""
            if batch <= 16:
                if mode == "strict" and np.array_equal(ceiling, cap):
                    row[label] = row["optimum"]
                else:
                    row[label] = optimal_length(edge_costs(start, points, scale, ceiling))
                if not np.isfinite(row[label]) or row[mode] < row[label] - 1e-10:
                    raise ValueError("Inconsistent exact optimum")
        rows.append(row)
    return rows


def compare(geometry, batch, fields, current):
    policy = TimedSearch(geometry)
    strict_policy = TimedSearch(geometry, keep_fixed_peaks=True)
    x, start = geometry.points, geometry.initial
    fixed = visits(geometry, batch, fields, "fixed_distance")
    local = visits(geometry, batch, fields, "local", policy=policy)
    strict = visits(geometry, batch, fields, "strict", policy=strict_policy)
    details = assess_batches(geometry, batch, fixed, local, strict)
    base = policy.statistics(start, x)
    summary = dict(rows=len(x), batches=len(details),
                   improved=sum(d["improved"] for d in details),
                   strict_improved=sum(d["strict_improved"] for d in details))
    fixed_axes = policy.statistics(start, x[fixed])["axes"]
    for label, order in (("distance", visits(geometry, batch, fields, "distance")),
                         ("fixed", fixed), ("local", local), ("strict", strict)):
        stats = policy.statistics(start, x[order])
        axes = stats["axes"]
        summary[label + "_travel"] = stats["normalized_travel"]
        summary[label + "_peak_increases"] = sum(
            axes[n]["max_step"] > base["axes"][n]["max_step"] for n in axes)
        if label in ("local", "strict"):
            summary[label + "_above_fixed"] = sum(
                axes[n]["max_step"] > fixed_axes[n]["max_step"] for n in axes)
        summary[label + "_reversals"] = sum(a["reversals"] for a in axes.values())
        summary[label + "_opposite"] = sum(a["opposite"] for a in axes.values())
        summary[label + "_A"] = sum(a["travel"] for a in axes.values()) if current else ""
    summary["original_travel"] = base["normalized_travel"]
    for label in ("optimum", "strict_optimum"):
        summary[label + "_travel"] = sum(d[label] for d in details) if batch <= 16 else ""
    for label in ("distance", "fixed", "local", "strict", "optimum", "strict_optimum"):
        length = summary[label + "_travel"]
        original = summary["original_travel"]
        if length == "":
            saving = ""
        else:
            saving = 100 * (1 - length / original) if original else 0.
        summary[label + "_pct"] = saving
    if summary["local_peak_increases"] or summary["strict_above_fixed"]:
        raise ValueError("Trajectory peak increased")
    return summary, details, {"local": policy.cpu_ms, "strict": strict_policy.cpu_ms}


def run(half, cache, k1_cache, output):
    report = Path(__file__).resolve().parents[1] / "movement_v12/report/metrics.csv"
    with report.open(encoding="utf-8") as stream:
        reference = {(r["track"], r["case"], r["mode"]): float(r["travel"])
                     for r in csv.DictReader(stream)
                     if r["mode"] in ("original", "distance", "fixed_distance")}
    metrics, batches, times = [], [], {}

    def record(track, key, geometry, batch, fields):
        tags = dict(track=track, case=key)
        summary, details, timings = compare(geometry, batch, fields, track in ("constrained", "mapped"))
        for name in ("original", "distance", "fixed"):
            mode = "fixed_distance" if name == "fixed" else name
            saved = reference.pop((track, key, mode))
            if not np.isclose(summary[name + "_travel"], saved, rtol=1e-10, atol=1e-12):
                raise ValueError(f"{key} {mode} differs from archived V1.2 baseline")
        metrics.append({**tags, **summary})
        batches.extend({**tags, **d} for d in details)
        for label, elapsed in timings.items():
            times.setdefault((track, label), []).extend(elapsed)

    replay_inputs(half, cache, k1_cache, record)
    if reference:
        raise ValueError("Missing V1.2 cases")
    output.mkdir(parents=True, exist_ok=True)
    write_csv(output / "metrics.csv", metrics)
    write_csv(output / "batches.csv", batches)
    write_csv(output / "timings.csv", [
        dict(track=track, mode=mode, batches=len(t), median_cpu_ms=np.median(t),
             p95_cpu_ms=np.percentile(t, 95)) for (track, mode), t in times.items()])
    print(f"{len(metrics)} trajectories, {len(batches)} batches verified in {output}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--half-root", type=Path, default=Path("../half_linac"))
    parser.add_argument("--cache", type=Path, default=Path("runs/movement_v11/trajectories"))
    parser.add_argument("--k1-cache", type=Path, default=Path("runs/movement_v12/trajectories"))
    parser.add_argument("--output", type=Path, default=Path("runs/movement_v13"))
    args = parser.parse_args()
    run(args.half_root, args.cache, args.k1_cache, args.output)
