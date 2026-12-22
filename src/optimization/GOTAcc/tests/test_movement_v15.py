"""Readback sensitivity checks without a HALF archive or EPICS."""
import numpy as np
import pytest

from experiments.movement_v11.generate import Case
from experiments.movement_v12.sources import Geometry
from experiments.movement_v14.replay import prefix_counts
from experiments.movement_v15.guard import MultiBandSearch
from experiments.movement_v15.readback import counts, noise_steps, observe, signs
from experiments.movement_v15.replay import (
    BATCHES, DEADBANDS_MA, PROFILES, REPEATS, SIGMAS_MA, axes_for, check_archive, evaluate,
    policy_for, summarize,
)


def geometry(points):
    return Geometry(tuple(f"q{i}" for i in range(8)), np.zeros(8), points, np.ones(8))


@pytest.mark.parametrize("profile", PROFILES)
def test_vector_counts_agree_with_independent_continuous_counts(profile):
    rng = np.random.default_rng(15)
    steps = rng.integers(-3, 4, size=(6, 32, 8)) * .005
    steps[:, 4:24, 0] = 0
    steps[:, :, 1] = 0
    policy = policy_for(geometry(steps[0]), profile, 5)
    expected = np.stack([prefix_counts(d, 8, policy)[-1] for d in steps])
    np.testing.assert_array_equal(counts(signs(steps, policy.deadband), policy.direction), expected)
    np.testing.assert_array_equal(signs(np.array([-.005, .005, -.006, .006]), .005), [0, 0, -1, 1])


def test_noise_is_differenced_after_sampling_initial_and_each_visited_position():
    error = noise_steps(2, 4, (8, 2), 3)
    rng = np.random.default_rng([15, 2, 4])
    samples = rng.standard_normal((3, 9, 2))
    np.testing.assert_array_equal(error, samples[:, 1:] - samples[:, :-1])
    np.testing.assert_array_equal(error, noise_steps(2, 4, (8, 2), 3))
    assert not np.array_equal(error, noise_steps(3, 4, (8, 2), 3))


def test_noise_can_invert_suppress_or_create_a_step_without_changing_targets():
    delta = np.zeros((4, 8))
    delta[:, 0] = [.01, -.01, 0, .004]
    policy = policy_for(geometry(delta), "up", 5)
    saved = delta.copy()
    noise = np.zeros((1, 4, 8))
    noise[0, :, 0] = [-.02, .01, .02, 0]
    result = observe(delta, delta, noise, policy)
    assert result["wrong"] == 1
    assert result["missed"] == 2
    assert result["spurious"] == 1
    assert result["changed"] == 3
    assert result["worse"] == result["both_better"] == 0
    np.testing.assert_array_equal(delta, saved)
    with pytest.raises(ValueError, match="error"):
        observe(delta, delta, noise[:, :-1], policy)


def test_paired_noise_preserves_identical_routes_and_clean_metrics():
    steps = np.random.default_rng(5).normal(size=(16, 8))
    policy = policy_for(geometry(steps), "mixed", 80)
    error = noise_steps(1, 8, steps.shape, 10)
    result = observe(steps, steps, error, policy)
    assert result["worse"] == result["fewer_reversals"] == result["fewer_opposite"] == 0
    clean = observe(steps, steps, error * 0, policy)
    assert clean["wrong"] == clean["spurious"] == clean["changed"] == 0


@pytest.mark.parametrize("batch", BATCHES)
def test_factorial_replay_retains_duplicate_rows_and_all_noiseless_guards(batch):
    case = Case("constrained", 8, batch, 3, generations=1)
    x = np.random.default_rng(5).uniform(size=(batch * 2, 8))
    x[1] = x[0]
    y, c = case.evaluate(x)
    ok = (c <= 0).all(axis=1)
    fields = dict(objectives=y, constraints=c, feasible=ok, status=np.where(ok, "ok", "infeasible"))
    plans, observations = evaluate(case, geometry(x), fields, None)
    summary, noise = summarize(plans, observations)
    assert len(summary) == 2 * len(PROFILES) * len(DEADBANDS_MA)
    assert len(noise) == len(summary) * len(SIGMAS_MA)
    for row in summary:
        assert row["fewer_reversals"] >= 0 and row["fewer_opposite"] >= 0
        assert row["extra_pct"] <= 5 + 1e-10
        if not row["deadband_ma"]:
            assert row["raw_worse"] == 0
            assert row["raw_fewer_reversals"] == row["fewer_reversals"]
        assert row["cases"] == 1
        if row["mode"] == "guarded":
            assert row["raw_worse"] == 0
    for profile in PROFILES:
        shared = [r for r in plans if r["profile"] == profile and r["mode"] == "guarded"]
        assert len({(r["saving_pct"], r["raw_fewer_reversals"], r["raw_fewer_opposite"])
                    for r in shared}) == 1
    for row in noise:
        assert row["repeats"] == (REPEATS if row["sigma_ma"] else 1)
        if not row["sigma_ma"]:
            assert row["worse"] == row["changed"] == 0
    combined, doubled = summarize(plans * 2, observations * 2)
    assert all(row["cases"] == 2 for row in combined)
    assert sum(r["samples"] for r in doubled) == 2 * sum(r["samples"] for r in noise)


def test_saved_baseline_requires_direction_and_travel_match():
    saved = dict(travel="1.5", reversals="1", opposite="2")
    values = dict(travel=np.array([.5, 1.]), totals=np.array([[1, 2]]))
    check_archive(saved, values)
    for key in saved:
        with pytest.raises(ValueError, match="baseline"):
            check_archive({**saved, key: "3"}, values)


def test_guard_requires_zero_and_keeps_separate_direction_histories():
    g = geometry(np.array([[.002] * 8, [-.01] * 8, [.02] * 8]))
    axes = axes_for(g, "alternating", 0)
    for bands in ((), (5, 20), (0, 5, 5)):
        with pytest.raises(ValueError, match="zero"):
            MultiBandSearch(g.names, axes, bands)
    guard = MultiBandSearch(g.names, axes, DEADBANDS_MA)
    start = g.initial
    for point in g.points:
        np.testing.assert_array_equal(guard.plan(start, point[None]), [0])
        start = point
    np.testing.assert_array_equal([p.incoming[0] for p in guard.searches], [1, 1, 1, 0])
