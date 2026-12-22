"""V1.5 quadrupole direction robustness study. No control backend is loaded."""
from __future__ import annotations

import argparse
from collections import defaultdict
import csv
from itertools import product
import multiprocessing as mp
from pathlib import Path

import numpy as np

from experiments.movement_v11.generate import Case, fingerprint, generate
from experiments.movement_v12.replay import QUADS8, visits, write_csv
from experiments.movement_v12.sources import current_geometry, half_inputs
from experiments.movement_v13.replay import TimedSearch
from experiments.movement_v14.replay import measure, validate
from gotacc.interfaces.movement_planning import JointSearch
from .guard import MultiBandSearch
from .readback import counts, noise_steps, observe, signs

BATCHES = (4, 8, 16, 32)
PROFILES = {
    "up": ("up",) * 8,
    "down": ("down",) * 8,
    "alternating": ("up", "down") * 4,
    "mixed": ("up", "down", "either", "either") * 2,
}
DEADBANDS_MA = (0, 5, 20, 80)
SIGMAS_MA = (0, 1, 5, 20)
REPEATS = 10


def axes_for(geometry, profile, deadband_ma):
    return {name: dict(scale=float(span), direction=direction, deadband=deadband_ma / 1000)
            for name, span, direction in zip(geometry.names, geometry.span, PROFILES[profile], strict=True)}


def policy_for(geometry, profile, deadband_ma):
    axes = axes_for(geometry, profile, deadband_ma)
    return JointSearch(geometry.names, dict(order="distance", axes=axes),
                       travel_budget=.05, per_axis=True)


def routes(geometry, batch, fields):
    for profile in PROFILES:
        guard = MultiBandSearch(geometry.names, axes_for(geometry, profile, 0), DEADBANDS_MA)
        shared = visits(geometry, batch, fields, "guarded", policy=guard)
        for db in DEADBANDS_MA:
            policy = policy_for(geometry, profile, db)
            order = visits(geometry, batch, fields, "axis_5", policy=policy)
            yield "single", profile, db, policy, order
            yield "guarded", profile, db, policy, shared


def load_case(case, folder, stamp, limits, initial):
    generate((case, folder, stamp))
    with np.load(folder / (case.key + ".npz"), allow_pickle=False) as data:
        x = data["x"]
        if x.shape != ((case.generations + 1) * case.batch, case.dim):
            raise ValueError(f"Incomplete trajectory {case.key}")
        geometry = current_geometry(x, QUADS8, limits, initial)
        y, c = case.evaluate(x)
        ok = (c <= 0).all(axis=1)
        fields = dict(objectives=y, constraints=c, feasible=ok, status=np.where(ok, "ok", "infeasible"))
        for name, key in (("objectives", "y"), ("constraints", "c"),
                          ("feasible", "feasible"), ("status", "status")):
            if not np.array_equal(data[key], fields[name]):
                raise ValueError(f"{case.key} {name} mismatch")
    return geometry, fields


def check_archive(saved, data):
    rev, opp = data["totals"].sum(axis=0)
    if (not np.isclose(data["travel"].sum(), float(saved["travel"]), atol=1e-12, rtol=1e-10)
            or rev != int(saved["reversals"]) or opp != int(saved["opposite"])):
        raise ValueError("V1.4 baseline mismatch")


def evaluate(case, geometry, fields, saved):
    batch = case.batch
    strict = TimedSearch(geometry, keep_fixed_peaks=True)
    base = visits(geometry, batch, fields, "strict", policy=strict)
    original = measure(geometry, batch, np.arange(len(base)), strict)["travel"]
    base_delta = strict._deltas(geometry.initial, geometry.points[base])
    errors = noise_steps(case.seed, batch, base_delta.shape, REPEATS)
    plans, observations = [], []
    for mode, profile, db, policy, order in routes(geometry, batch, fields):
        keys = dict(batch=batch, seed=case.seed, mode=mode, profile=profile, deadband_ma=db)
        ref = measure(geometry, batch, base, policy)
        trial = measure(geometry, batch, order, policy)
        validate(trial, ref, original, .05, per_axis=True)
        if mode == "single" and profile == "up" and db == 0 and saved:
            check_archive(saved["strict"], ref)
            check_archive(saved["axis_5"], trial)
        delta = policy._deltas(geometry.initial, geometry.points[order])
        for steps, metrics in ((base_delta, ref), (delta, trial)):
            measured = counts(signs(steps[None], policy.deadband), policy.direction)[0]
            if not np.array_equal(measured, metrics["totals"]):
                raise ValueError("Inconsistent direction accounting")
        # Independent zero-deadband scoring exposes reversals hidden by a wide deadband.
        raw = counts(signs(np.stack((base_delta, delta)), 0.), policy.direction)
        gain = (ref["totals"] - trial["totals"]).sum(axis=0)
        raw_gain = (raw[0] - raw[1]).sum(axis=0)
        plans.append(dict(**keys, changed_batches=int((base != order).reshape(-1, batch).any(axis=1).sum()),
                          saving_pct=100 * (1 - trial["travel"].sum() / original.sum()),
                          extra_pct=100 * (trial["travel"].sum() / ref["travel"].sum() - 1),
                          fewer_reversals=int(gain[0]), fewer_opposite=int(gain[1]),
                          raw_fewer_reversals=int(raw_gain[0]), raw_fewer_opposite=int(raw_gain[1]),
                          raw_worse=int(np.any(raw[1] > raw[0]))))
        for sigma in SIGMAS_MA:
            error = (errors if sigma else errors[:1]) * (sigma / 1000)
            result = observe(base_delta, delta, error, policy)
            if not sigma and (result["worse"] or result["changed"]):
                raise ValueError("Noiseless observation mismatch")
            observations.append(dict(**keys, sigma_ma=sigma, **result))
    return plans, observations


def replay_case(job):
    case, folder, stamp, limits, initial, saved = job
    geometry, fields = load_case(case, folder, stamp, limits, initial)
    return evaluate(case, geometry, fields, saved)


def summarize(plans, observations):
    keys = ("batch", "mode", "profile", "deadband_ma")
    grouped = defaultdict(list)
    for row in plans:
        grouped[tuple(row[k] for k in keys)].append(row)
    clean = []
    for key, rows in grouped.items():
        means = {k: np.mean([r[k] for r in rows]) for k in
                 ("saving_pct", "extra_pct", "fewer_reversals", "fewer_opposite",
                  "raw_fewer_reversals", "raw_fewer_opposite")}
        clean.append(dict(zip(keys, key), cases=len(rows), **means,
                          changed_batches=sum(r["changed_batches"] for r in rows),
                          raw_worse=sum(r["raw_worse"] for r in rows)))
    keys += ("sigma_ma",)
    grouped.clear()
    for row in observations:
        grouped[tuple(row[k] for k in keys)].append(row)
    noisy = []
    for key, rows in grouped.items():
        totals = {k: sum(r[k] for r in rows) for k in rows[0] if k not in (*keys, "seed")}
        noisy.append(dict(zip(keys, key), **totals))
    return clean, noisy


def run(half, cache, output, workers):
    limits, initial, _ = half_inputs(half)
    report = Path(__file__).resolve().parents[1] / "movement_v14/report/metrics.csv"
    reference = defaultdict(dict)
    with report.open(encoding="utf-8") as stream:
        for row in csv.DictReader(stream):
            if row["track"] == "constrained" and row["direction"] == "up":
                reference[row["case"]][row["mode"]] = row
    stamp = fingerprint()
    cache.mkdir(parents=True, exist_ok=True)
    jobs = []
    for seed, batch in product(range(30), BATCHES):
        case = Case("constrained", len(QUADS8), batch, seed)
        saved = reference.pop(case.key) if batch == 16 else None
        jobs.append((case, cache, stamp, limits, initial, saved))
    if reference:
        raise ValueError("Missing V1.4 trajectories")
    plans, observations = [], []
    with mp.get_context("spawn").Pool(workers) as pool:
        for data, noise in pool.imap(replay_case, jobs):
            plans.extend(data)
            observations.extend(noise)
    clean, noisy = summarize(plans, observations)
    output.mkdir(parents=True, exist_ok=True)
    for name, rows in (("plans", plans), ("observations", observations),
                       ("summary", clean), ("noise", noisy)):
        write_csv(output / (name + ".csv"), rows)
    print(f"{len(jobs)} trajectories, {len(plans)} plan assessments, "
          f"{sum(r['repeats'] for r in noisy)} observation pairs in {output}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--half-root", type=Path, default=Path("../half_linac"))
    parser.add_argument("--cache", type=Path, default=Path("runs/movement_v11/trajectories"))
    parser.add_argument("--output", type=Path, default=Path("runs/movement_v15"))
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args()
    run(args.half_root, args.cache, args.output, args.workers)
