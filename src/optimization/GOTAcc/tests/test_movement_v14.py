"""Offline joint search, including cross-batch direction accounting."""
import numpy as np
import pytest

from experiments.movement_v12.replay import visits
from experiments.movement_v12.sources import Geometry
from experiments.movement_v14.replay import TimedJoint, compare, measure, prefix_counts, validate
from gotacc.interfaces.movement_planning import JointSearch, direction_counts, neighbors
from gotacc.interfaces.movement import MovementError


def example():
    points = np.array([[7, 8], [2, 3], [9, 2], [5, 7], [7, 5], [5, 8], [9, 6], [2, 5]])
    return Geometry(("a", "b"), np.zeros(2), points, np.ones(2))


def test_joint_improvement_and_travel_budget():
    rows = {r["mode"]: r for r, _ in compare(example(), 8, {}, current=True)}
    assert rows["strict"]["travel"] == 31
    assert rows["joint_0"]["travel"] <= 31
    assert rows["joint_5"]["travel"] <= 31 * 1.05
    assert rows["joint_10"]["travel"] == 33
    assert rows["joint_10"]["fewer_reversals"] == 3
    assert rows["joint_10"]["fewer_opposite"] == 3
    assert rows["joint_10"]["peak_increases"] == 0


@pytest.mark.parametrize("n", [1, 2, 3, 16, 50])
def test_candidate_moves_preserve_row_ids_and_end(n):
    moves = neighbors(n)
    assert moves.shape[1] == n
    assert np.all(moves[:, -1] == n - 1)
    assert np.all(np.sort(moves, axis=1) == np.arange(n))
    assert len(set(map(tuple, moves))) == len(moves)


def test_counts_skip_deadband_and_remember_signs_across_batch_boundary():
    config = dict(order="distance", axes={"a": dict(direction="up", deadband=0.25),
                                        "b": dict(direction="down"), "c": dict(direction="either")})
    policy = JointSearch(("a", "b", "c"), config, travel_budget=0.)
    delta = np.array([[1, -1, -1], [-.25, 0, 0], [0, 0, 0], [-1, 2, 1]])
    totals = prefix_counts(delta, 2, policy)
    np.testing.assert_array_equal(totals.sum(axis=1), [[0, 0], [3, 2]])
    rev, opp, final = direction_counts(delta[None, 2:], np.array([1, -1, -1]),
                                       policy.direction, policy.deadband)
    np.testing.assert_array_equal(rev, [[1, 1, 1]])
    np.testing.assert_array_equal(opp, [[1, 1, 0]])
    np.testing.assert_array_equal(final, [[-1, 1, 1]])


@pytest.mark.parametrize("direction", ["up", "down", "either"])
def test_continuous_replay_with_duplicate_coordinates_and_different_results(direction):
    rng = np.random.default_rng(141)
    points = rng.integers(-4, 5, size=(128, 3))
    points[1::8] = points[::8]
    g = Geometry(("a", "b", "c"), np.zeros(3), points, np.array([3, 8, 11]))
    fields = dict(objectives=np.arange(256).reshape(128, 2), constraints=np.arange(128)[:, None],
                  feasible=np.arange(128) % 2 == 0, status=["ok", "infeasible"] * 64)
    for row, _ in compare(g, 8, fields, current=True, direction=direction):
        assert row["fewer_reversals"] >= 0 and row["fewer_opposite"] >= 0
        assert row["peak_increases"] == 0
        if row["mode"] == "axis_5":
            assert row["more_reversal_axes"] == row["more_opposite_axes"] == 0
    policy = TimedJoint(g, 0.1, direction)
    first = visits(g, 8, fields, "joint", policy=policy)
    second = visits(g, 8, fields, "joint", policy=TimedJoint(g, 0.1, direction))
    np.testing.assert_array_equal(first, second)


def test_singletons_and_constant_batches():
    for size in (1, 2, 8):
        g = Geometry(("x",), np.zeros(1), np.zeros((8, 1)), np.ones(1))
        for row, _ in compare(g, size, {}, current=True):
            assert row["saving_pct"] == row["extra_pct"] == row["changed"] == 0


def test_audit_rejects_regression_even_if_final_counts_tie():
    g = example()
    policy = TimedJoint(g, .05, "up")
    base = measure(g, 4, np.arange(8), policy)
    trial = {key: value.copy() for key, value in base.items()}
    trial["counts"][0, 0, 0] += 1
    with pytest.raises(ValueError, match="Cumulative"):
        validate(trial, base, base["travel"], .05)
    trial["counts"][0, 1, 0] -= 1
    validate(trial, base, base["travel"], .05)
    with pytest.raises(ValueError, match="Individual axis"):
        validate(trial, base, base["travel"], .05, per_axis=True)
    with pytest.raises(ValueError, match="peak"):
        validate({**base, "peak": base["peak"] + 1}, base, base["travel"], .05)
    with pytest.raises(ValueError, match="travel"):
        validate({**base, "travel": base["travel"] + 1}, base, base["travel"], .05)
    with pytest.raises(ValueError, match="endpoint"):
        measure(g, 4, np.arange(8)[::-1], policy)


def test_invalid_budget_and_step_limit():
    g = example()
    for budget in (-1, np.nan, np.inf):
        with pytest.raises(ValueError, match="budget"):
            TimedJoint(g, budget, "up")
    p = JointSearch(g.names, dict(order="distance", axes={"a": dict(max_step=1), "b": {}}),
                    travel_budget=.1)
    with pytest.raises(MovementError, match="max_step"):
        p.plan(g.initial, g.points)
    np.testing.assert_array_equal(p.incoming, [0, 0])
