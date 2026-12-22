"""Independent fixed-endpoint checks without external archives or EPICS."""
from itertools import permutations

import numpy as np
import pytest

from experiments.movement_v12.replay import policy_for, visits
from experiments.movement_v12.sources import Geometry
from experiments.movement_v13.replay import TimedSearch, assess_batches, compare
from experiments.movement_v13.search import optimal_length
from gotacc.interfaces.movement_planning import LocalSearch, edge_costs
from gotacc.interfaces.movement import MovementError


def line(values):
    return Geometry(("x",), np.zeros(1), np.asarray(values, dtype=float)[:, None], np.ones(1))


def test_local_search_recovers_rejected_tail_with_same_peak_and_endpoint():
    g = line([2, 5, 3, 4, 1])
    summary, details, _ = compare(g, 5, {}, True)
    assert details[0]["v12_result"] == "peak"
    assert summary["original_travel"] == summary["fixed_travel"] == 11
    assert summary["local_travel"] == summary["optimum_travel"] == 9
    assert summary["local_peak_increases"] == 0


def test_strict_cap_preserves_v12_peak_even_when_original_allows_more():
    points = np.array([[4, 4], [7, 6], [3, 5], [9, 5], [1, 1], [1, 3]])
    g = Geometry(("x", "y"), np.zeros(2), points, np.ones(2))
    summary, details, _ = compare(g, 6, {}, True)
    assert summary["fixed_travel"] == 28
    assert summary["strict_travel"] == summary["local_travel"] == 26
    assert summary["local_above_fixed"] == 1
    assert summary["strict_above_fixed"] == 0
    assert details[0]["strict_optimum"] >= details[0]["optimum"]
    with pytest.raises(ValueError, match="ceiling"):
        fixed = policy_for(g, "fixed_distance").plan(g.initial, points)
        local = TimedSearch(g).plan(g.initial, points)
        assess_batches(g, 6, fixed, local, local)


@pytest.mark.parametrize("n", [1, 2, 3, 4, 5, 6, 7, 8])
def test_exact_reference_against_enumeration_and_search_bounds(n):
    rng = np.random.default_rng(100 + n)
    g = Geometry(("a", "b", "c"), rng.normal(size=3), rng.normal(size=(n, 3)),
                 np.array([1., 2., 10.]))
    base = abs(np.diff(np.vstack((g.initial, g.points)), axis=0))
    cap = base.max(axis=0)

    def length(order):
        delta = abs(np.diff(np.vstack((g.initial, g.points[list(order)])), axis=0))
        return (delta / g.span).sum() if np.all(delta <= cap) else np.inf

    best = min(length((*p, n - 1)) for p in permutations(range(n - 1)))
    assert optimal_length(edge_costs(g.initial, g.points, g.span, cap)) == pytest.approx(best)
    fixed = policy_for(g, "fixed_distance").plan(g.initial, g.points)
    local = TimedSearch(g).plan(g.initial, g.points)
    assert local[-1] == n - 1
    np.testing.assert_array_equal(np.sort(local), np.arange(n))
    assert best - 1e-12 <= length(local) <= length(fixed)
    assert np.isfinite(length(local))


def test_duplicate_rows_and_multiple_batches_keep_distinct_observations():
    g = line([2, 5, 3, 4, 1, 1, 3, 3, 0, 1])
    original = g.points.copy()
    fields = dict(objectives=np.arange(20).reshape(10, 2), constraints=np.arange(10)[:, None],
                  feasible=[i % 2 == 0 for i in range(10)],
                  status=["ok" if i % 2 == 0 else "infeasible" for i in range(10)])
    order = visits(g, 5, fields, "local", policy=TimedSearch(g))
    assert np.any(order != np.arange(10))
    np.testing.assert_array_equal(order[[4, 9]], [4, 9])
    np.testing.assert_array_equal(g.points, original)
    np.testing.assert_array_equal(order, visits(g, 5, fields, "local", policy=TimedSearch(g)))
    with pytest.raises(ValueError, match="endpoint"):
        assess_batches(g, 5, np.arange(10), np.arange(10)[::-1], np.arange(10))


def test_reject_infeasible_baseline_and_unsupported_objective():
    g = line([0, 2, 1])
    policy = LocalSearch(g.names, dict(order="distance", axes={"x": {"max_step": 1.}}))
    with pytest.raises(MovementError, match="max_step"):
        policy.plan(g.initial, g.points)
    with pytest.raises(ValueError, match="distance"):
        LocalSearch(g.names, dict(order="direction", axes={"x": {"direction": "up"}})).plan(
            g.initial, g.points)
    with pytest.raises(ValueError, match="16"):
        optimal_length(np.zeros((18, 18)))


def test_constant_and_large_batches():
    zero, _, _ = compare(line([0] * 16), 16, {}, True)
    assert zero["local_pct"] == zero["optimum_pct"] == 0
    large, _, _ = compare(line(np.random.default_rng(5).normal(size=50)), 50, {}, True)
    assert large["optimum_pct"] == ""
    assert large["local_travel"] <= large["fixed_travel"]
