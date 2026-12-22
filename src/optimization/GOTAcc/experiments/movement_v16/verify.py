"""Check the packaged offline modes against all 66 V1.3 and V1.4 inputs."""
from __future__ import annotations

import argparse
import csv
from pathlib import Path

import numpy as np

from gotacc.interfaces.movement_planning import build_movement_policy
from experiments.movement_v12.replay import replay_inputs, visits
from experiments.movement_v14.replay import measure, validate


def verify(half, cache, k1_cache):
    root = Path(__file__).resolve().parents[1]
    with (root / "movement_v14/report/metrics.csv").open(encoding="utf-8") as stream:
        records = {(r["track"], r["case"], r["mode"]): r for r in csv.DictReader(stream)
                   if r["direction"] == "up" and r["mode"] in ("strict", "axis_5")}
    with (root / "movement_v13/report/metrics.csv").open(encoding="utf-8") as stream:
        original = {(r["track"], r["case"]): float(r["original_travel"]) for r in csv.DictReader(stream)}

    def record(track, key, geometry, batch, fields):
        axes = {n: dict(scale=float(s), direction="up")
                for n, s in zip(geometry.names, geometry.span, strict=True)}
        plans = {}
        for mode, saved_mode in (("monitor", None), ("fixed_distance", "strict"),
                                 ("fixed_direction", "axis_5")):
            policy = build_movement_policy(geometry.names, {"order": mode, "axes": axes})
            order = visits(geometry, batch, fields, mode, policy=policy)
            data = measure(geometry, batch, order, policy)
            plans[mode] = data
            if saved_mode is None:
                np.testing.assert_array_equal(order, np.arange(len(order)))
                expected = original.pop((track, key))
            else:
                saved = records.pop((track, key, saved_mode))
                expected = float(saved["travel"])
                np.testing.assert_array_equal(data["totals"].sum(axis=0),
                                              [int(saved["reversals"]), int(saved["opposite"])])
            np.testing.assert_allclose(data["travel"].sum(), expected, rtol=1e-10, atol=1e-12)
        strict = plans["fixed_distance"]
        if np.any(strict["peak"] > plans["monitor"]["peak"]):
            raise ValueError(f"{key} distance increased peak")
        validate(plans["fixed_direction"], strict, plans["monitor"]["travel"], .05, per_axis=True)

    cases = len(original)
    replay_inputs(half, cache, k1_cache, record)
    if records or original:
        raise ValueError("Incomplete reference comparison")
    print(f"Matched Monitor, Distance and Direction on {cases} archived trajectories.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--half-root", type=Path, default=Path("../half_linac"))
    parser.add_argument("--cache", type=Path, default=Path("runs/movement_v16/currents"))
    parser.add_argument("--k1-cache", type=Path, default=Path("runs/movement_v16/k1"))
    args = parser.parse_args()
    verify(args.half_root, args.cache, args.k1_cache)
