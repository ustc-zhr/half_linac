"""Paired offline replay of preserved optimizer batches without refitting models."""
from __future__ import annotations

import csv
import json
import multiprocessing as mp
import time
from dataclasses import asdict
from pathlib import Path

import numpy as np

from gotacc.interfaces.movement import MovementError, MovementPolicy, MovementSession

from .generate import Case, arguments, cases, fingerprint

MODES = ("original", "distance", "direction")
STEP = 0.65


def policy_for(dim, mode, limit=None):
    # Normalized symmetric test box, all axes prefer increasing settings.
    axis = {"direction": "up"}
    if limit is not None:
        axis["max_step"] = limit
    names = [f"x{i}" for i in range(dim)]
    cls = TimedPolicy if limit is None else MovementPolicy
    return cls(names, {"order": mode, "axes": dict.fromkeys(names, axis)})


def hypervolume(y, feasible, reference):
    """Independent 2-D minimization HV by a sweep of the union of rectangles."""
    front = y[feasible & (y < reference).all(axis=1)]
    if not len(front):
        return 0.
    front = front[np.argsort(front[:, 0])]
    width = np.diff(front[:, 0], append=reference[0])
    height = reference[1] - np.minimum.accumulate(front[:, 1])
    return float(width @ height)


class ReplaySession(MovementSession):
    """Keep plans in memory. The production batch dispatcher restores candidate order."""

    def __init__(self, policy, start):
        self.position = start.copy()
        super().__init__(policy, lambda: self.position, np.asarray, "unused")

    def _log(self, event, **details):
        if event == "plan":
            self.plan_record = details


class TimedPolicy(MovementPolicy):
    """Measure only planning, excluding evaluation, logging and output validation."""

    def plan(self, start, points):
        t0 = time.perf_counter_ns()
        cpu = time.process_time_ns()
        order = super().plan(start, points)
        self.cpu_ms = (time.process_time_ns() - cpu) / 1e6
        self.elapsed_ms = (time.perf_counter_ns() - t0) / 1e6
        return order


def replay(case: Case, trajectory, mode):
    x, y, c, feasible, status, hv = (trajectory[k] for k in ("x", "y", "c", "feasible", "status", "hv"))
    start = np.full(case.dim, 0.5)
    policy = policy_for(case.dim, mode)
    limited = policy_for(case.dim, mode, STEP)
    session = ReplaySession(policy, start)
    visits = []
    batches = []
    restored = np.empty_like(y)
    valid = np.empty(len(x), dtype=bool)
    keys = {**asdict(case), "mode": mode}

    def evaluate_one(row):
        visits.append(row)
        session.position = row
        out = case.evaluate(row)
        obj, con = out if isinstance(out, tuple) else (out, np.empty((1, 0)))
        ok = bool(np.all(con <= 0))
        return {"objectives": obj[0], "constraints": con[0],
                "feasible": ok, "status": "ok" if ok else "infeasible"}

    for gen in range(case.generations + 1):
        first = gen * case.batch
        end = first + case.batch
        sl = slice(first, end)
        points = x[sl]
        before = session.position.copy()
        result = session.evaluate_batch(points, evaluate_one)
        plan = session.plan_record
        order = np.asarray(plan["order"])
        if not (np.array_equal(np.sort(order), np.arange(case.batch))
                and np.array_equal(points[order], visits[sl])
                and np.array_equal(plan["start"], before)):
            raise ValueError(f"{case.key} {mode} gen {gen}: visit mismatch")
        for field, expected in (("objectives", y), ("constraints", c),
                                ("feasible", feasible), ("status", status)):
            if not np.array_equal(result[field], expected[sl]):
                raise ValueError(f"{case.key} {mode} gen {gen}: {field} mismatch")
        restored[sl] = result["objectives"]
        valid[sl] = result["feasible"]
        volume = hypervolume(restored[:end], valid[:end], case.reference)
        if not np.isclose(volume, hv[gen], rtol=1e-10, atol=1e-12):
            raise ValueError(f"{case.key} {mode} gen {gen}: HV {volume} != {hv[gen]}")
        base, planned = plan["original"], plan["planned"]
        if (planned["normalized_travel"] > base["normalized_travel"]
                or any(planned["axes"][name]["max_step"] > base["axes"][name]["max_step"]
                       for name in policy.names)):
            raise ValueError(f"{case.key} {mode} gen {gen}: per-batch ceiling exceeded")

        # Independent stress test at identical starts, never feeding back a failed route.
        common = x[first - 1] if first else start
        try:
            trial = limited.plan(common, points)
        except MovementError:
            success = False
        else:
            success = True
            delta = np.diff(points[trial], axis=0, prepend=common[None, :])
            if not np.array_equal(np.sort(trial), np.arange(case.batch)) or (abs(delta) > STEP).any():
                raise ValueError("Invalid limited route")
        batches.append(dict(**keys, generation=gen, order=" ".join(map(str, order)),
                            changed=int(np.any(order != np.arange(case.batch))),
                            plan_ms=policy.elapsed_ms, plan_cpu_ms=policy.cpu_ms, step_success=int(success),
                            travel=planned["normalized_travel"], same_start_original=base["normalized_travel"],
                            hv=volume, optimizer_hv=hv[gen], feasible=int(valid[sl].sum())))
    stats = policy.statistics(start, visits)
    axes = [dict(**keys, axis=name, **values) for name, values in stats["axes"].items()]
    summary = dict(**keys, evaluations=len(visits), feasible=int(valid.sum()),
                   travel=stats["normalized_travel"], reversals=sum(a["reversals"] for a in axes),
                   opposite=sum(a["opposite"] for a in axes), peak=max(a["max_step"] for a in axes),
                   changed=sum(r["changed"] for r in batches),
                   plan_ms=np.mean([r["plan_ms"] for r in batches]),
                   plan_cpu_ms=np.mean([r["plan_cpu_ms"] for r in batches]),
                   step_success=sum(r["step_success"] for r in batches),
                   final_hv=batches[-1]["hv"], gp_restarts=int(trajectory["restarts"]),
                   fit_run_seconds=float(trajectory["seconds"]))
    return summary, axes, batches


def paired_replay(case, data):
    outputs = [replay(case, data, mode) for mode in MODES]
    base = outputs[0][0]
    for summary, _, batches in outputs:
        for field in ("travel", "reversals", "opposite", "peak"):
            value = base[field]
            summary[field + "_saving_pct"] = 100 * (value - summary[field]) / value if value else None
        for ref, row in zip(outputs[0][2], batches, strict=True):
            if ref["step_success"] and not row["step_success"]:
                raise ValueError(f"Lost a feasible original route in {case.key}")
            row["rescued"] = row["step_success"] - ref["step_success"]
    return outputs


def process(job):
    root, case, stamp = job
    src = root / "trajectories" / (case.key + ".npz")
    with np.load(src, allow_pickle=False) as saved:
        data = dict(saved)
    if str(data["stamp"]) != stamp:
        raise ValueError(f"Incompatible trajectory {src}")
    metrics = paired_replay(case, data)
    warning_counts = dict(zip(data["warning_types"].tolist(), data["warning_counts"].tolist()))
    return metrics, warning_counts


def write_rows(path, rows):
    tmp = path.with_suffix(".tmp")
    with tmp.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=rows[0].keys(), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    tmp.replace(path)


def run(root: Path, study, workers: int):
    from collections import Counter

    stamp = fingerprint()
    jobs = [(root, case, stamp) for case in study]
    missing = [c.key for c in study if not (root / "trajectories" / (c.key + ".npz")).is_file()]
    if missing:
        raise ValueError(f"{len(missing)} missing trajectories, starting with {missing[0]}")
    summaries, axes, batches = [], [], []
    warning_counts = Counter()
    t0 = time.perf_counter()
    with mp.Pool(workers) as pool:
        for i, (outputs, counts) in enumerate(pool.imap(process, jobs), 1):
            for summary, per_axis, per_batch in outputs:
                summaries.append(summary)
                axes.extend(per_axis)
                batches.extend(per_batch)
            warning_counts.update(counts)
            if i % 64 == 0 or i == len(jobs):
                print(f"{i}/{len(jobs)} paired replays in {time.perf_counter()-t0:.1f}s", flush=True)
    for name, rows in (("runs", summaries), ("axes", axes), ("batches", batches)):
        write_rows(root / f"{name}.csv", rows)
    manifest = dict(trajectories=len(study), rows=sum(r["evaluations"] for r in summaries),
                    step=STEP, modes=MODES, source_stamp=stamp, warnings=warning_counts,
                    workers=workers)
    (root / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    args = arguments()
    run(args.root, cases(args.seeds, args.generations), args.workers)
