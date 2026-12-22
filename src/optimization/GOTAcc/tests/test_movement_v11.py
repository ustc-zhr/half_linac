"""Offline regression checks for the V1.1 study, including a real constrained GP fit."""
import numpy as np
import pytest

from experiments.movement_v11.generate import Case, cases, generate, task_config
from experiments.movement_v11.replay import MODES, hypervolume, paired_replay, replay


def test_factorial_design_and_known_objective_values():
    grid = cases()
    assert len(grid) == len(set(grid)) == 1920
    assert sum(c.batch * (c.generations + 1) for c in grid) == 604800
    x = np.array([0.25, 0., 0., 0.])
    for name, y in (("zdt1", [0.25, 0.5]), ("zdt2", [0.25, 0.9375])):
        case = Case(name, 4, 4, 0)
        np.testing.assert_allclose(case.evaluate(x), [y])
        cfg = task_config(case)
        assert cfg.backend.type == "offline" and cfg.backend.kwargs["combine_mode"] == "vector"
        assert not cfg.runtime.set_best
    case = Case("dtlz2", 4, 4, 0)
    np.testing.assert_allclose(case.evaluate([0., 0.5, 0.5, 0.5]), [[1., 0.]])
    y, c = Case("constrained", 4, 4, 0).evaluate([1., 0., 1., 1.])
    np.testing.assert_allclose(y, [[0.49, 0.19]])
    np.testing.assert_allclose(c, [[0.15, 0.8]])


def test_hypervolume_filters_infeasible_dominated_and_duplicate_points():
    y = np.array([[1, 3], [1, 3], [2, 2], [3, 3], [0, 0], [5, 1]], dtype=float)
    good = np.array([True, True, True, True, False, True])
    assert hypervolume(y, good, [4, 4]) == pytest.approx(5.)
    assert hypervolume(y, np.zeros_like(good), [4, 4]) == 0.


def test_replay_keeps_cross_generation_history_and_compares_common_starts():
    case = Case("constrained", 4, 4, 2, generations=1)
    # A repeated endpoint straddles two generations. Reversals must not reset.
    x = np.full((8, 4), 0.5)
    x[:, 0] = [0.9, 0., 0.4, 0.4, 0.4, 0.8, 0.7, 0.4]
    y, c = case.evaluate(x)
    ok = (c <= 0).all(axis=1)
    data = dict(x=x, y=y, c=c, feasible=ok, status=np.where(ok, "ok", "infeasible"),
                hv=[hypervolume(y[:n], ok[:n], case.reference) for n in [4, 8]],
                restarts=1, seconds=0)
    outputs = paired_replay(case, data)
    assert [s["mode"] for s, _, _ in outputs] == list(MODES)
    assert outputs[0][1][0]["reversals"] == 3
    assert outputs[0][2][0]["step_success"] == 0
    assert outputs[1][2][0]["rescued"] == 1
    for summary, axes, batches in outputs:
        assert summary["travel"] == pytest.approx(sum(b["travel"] for b in batches))
        assert summary["travel"] == pytest.approx(sum(a["travel"] for a in axes))
        assert summary["evaluations"] == 8
    for key, field in (("y", "objectives"), ("c", "constraints"), ("status", "status")):
        bad = {**data, key: data[key][::-1]}
        with pytest.raises(ValueError, match=field):
            replay(case, bad, "direction")


def test_real_optimizer_cache_and_paired_replay(tmp_path):
    case = Case("constrained", 4, 4, 5, generations=1)
    job = (case, tmp_path, "test-stamp")
    assert generate(job) > 0
    assert generate(job) == 0
    with pytest.raises(ValueError, match="changed"):
        generate((case, tmp_path, "stale-stamp"))
    with np.load(tmp_path / (case.key + ".npz")) as saved:
        data = dict(saved)
    for summary, _, batches in paired_replay(case, data):
        assert summary["final_hv"] == pytest.approx(data["hv"][-1])
        assert len(batches) == 2
