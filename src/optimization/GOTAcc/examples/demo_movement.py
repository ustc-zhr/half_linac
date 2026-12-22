"""Run the movement planner and a constrained evaluation without loading EPICS."""

from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
from scipy.stats import qmc

from gotacc.interfaces.factory import CallableObjectiveBackend
from gotacc.interfaces.movement_planning import build_movement_policy


def benchmark(batches=1000):
    # Normalized toy axes. No machine values or magnetic model are used.
    names = [f"x{i}" for i in range(4)]
    axes = {key: {"direction": "up", "scale": 1} for key in names}
    modes = ["monitor", "fixed_distance", "fixed_direction"]
    policies = [build_movement_policy(names, {"order": mode, "axes": axes}) for mode in modes]
    totals = np.zeros((len(modes), 3))
    start = np.full(4, 0.5)
    for seed in range(batches):
        points = qmc.LatinHypercube(d=4, seed=seed).random(16)
        baseline = policies[0].statistics(start, points)
        for i, policy in enumerate(policies):
            policy.reset_history()  # These batches are independent trials.
            order = policy.plan(start, points)
            assert sorted(order) == list(range(len(points)))
            assert order[-1] == len(points) - 1
            stats = policy.statistics(start, points[order])
            for name, axis in stats["axes"].items():
                assert axis["max_step"] <= baseline["axes"][name]["max_step"]
            totals[i] += [
                stats["normalized_travel"],
                sum(axis["reversals"] for axis in stats["axes"].values()),
                sum(axis["opposite"] for axis in stats["axes"].values()),
            ]
    print("mode              travel   reversals   opposite")
    for mode, row in zip(modes, totals / batches):
        print(f"{mode:<15} {row[0]:8.3f} {row[1]:11.3f} {row[2]:10.3f}")


def check_batch():
    visits = []

    def measure(x):
        visits.append(float(x[0]))
        return [x[0], -x[0]], [x[0] - 2]

    config = {"order": "distance", "axes": {"x0": {"max_step": 1}}}
    with TemporaryDirectory() as tmp:
        backend = CallableObjectiveBackend(measure, [0], config, Path(tmp) / "movement.jsonl")
        targets = np.array([[3.], [1.], [2.]])
        y, c = backend.evaluate_with_constraints(targets)
        assert visits == [1, 2, 3]
        np.testing.assert_array_equal(y, [[3, -3], [1, -1], [2, -2]])
        np.testing.assert_array_equal(c, [[1], [-1], [0]])
        print("Proposed", targets.ravel(), "visited", visits, "returned", y[:, 0])


if __name__ == "__main__":
    check_batch()
    benchmark()
