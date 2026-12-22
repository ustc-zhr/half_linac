from __future__ import annotations

import json

import numpy as np
import pytest

from gotacc.interfaces.factory import CallableObjectiveBackend
from gotacc.interfaces.movement import MovementError, MovementPolicy, MovementSession, check_batch_support
from gotacc.interfaces.movement_planning import build_movement_policy


def test_direction_history_respects_each_axis_deadband_across_batches():
    axes = {name: dict(direction="up", deadband=.25) for name in ("a", "b")}
    policy = build_movement_policy(list(axes), dict(order="fixed_direction", axes=axes))
    policy.plan([0, 0], [[1, 1]])
    start = [1.125, 1.5]
    policy.plan(start, [start])
    np.testing.assert_array_equal(policy.incoming, [1, 0])


def route(order="distance", **axis):
    return MovementPolicy(["a"], {"order": order, "axes": {"a": axis}})


def events(session):
    return [json.loads(row) for row in session.log_path.read_text(encoding="utf8").splitlines()]


def test_noisy_repeats_do_not_mask_reversals_and_limits_have_no_deadband():
    policy = route("original", max_step=1, deadband=0.05, direction="up", scale=2)
    stats = policy.statistics([0], [[1], [1.01], [1.01], [0.5], [1.5]])
    assert stats["normalized_travel"] == pytest.approx(1.26)
    assert stats["axes"]["a"]["reversals"] == 2
    assert stats["axes"]["a"]["opposite"] == 1
    with pytest.raises(MovementError, match="max_step"):
        policy.check_step([0], [1.01])


@pytest.mark.parametrize("fields", [
    {"max_step": -1}, {"deadband": -1}, {"scale": 0}, {"direction": "sideways"},
    {"scale": True}, {"max_step": float("nan")}, {"max_step": float("inf")},
    {"maxStep": 1}, {"scale": "1"},
])
def test_fail_closed_on_invalid_settings(fields):
    with pytest.raises(ValueError):
        route(**fields)


def test_plan_reachable_only_with_reorder_without_changing_a_single_value():
    x = np.array([[3.0], [1.0], [2.0]])
    np.testing.assert_array_equal(route(max_step=1).plan([0], x), [1, 2, 0])
    np.testing.assert_array_equal(x[:, 0], [3, 1, 2])
    with pytest.raises(MovementError, match="max_step"):
        route("original", max_step=1).plan([0], x)
    with pytest.raises(MovementError, match="complete route"):
        route(max_step=1).plan([0], [[1], [3]])


def test_direction_is_signed_and_starts_at_current_position():
    x = [[0], [-1], [1]]
    up = route("direction", direction="up")
    down = route("direction", direction="down")
    # The middle point is a repeat. A preference never turns it into another setpoint.
    for axis, start in ((up, [-1]), (down, [1])):
        chosen = axis.plan(start, x)
        assert axis.statistics(start, np.asarray(x)[chosen])["axes"]["a"]["opposite"] == 0
    with pytest.raises(ValueError):
        route("direction")


@pytest.mark.parametrize("mode", ["direction", "distance"])
def test_random_batches_preserve_feasible_peak_of_each_axis(mode):
    rng = np.random.default_rng(129)
    config = {"order": mode, "axes": {"Q1": {"direction": "down"}, "Q2": {"scale": 10}}}
    policy = MovementPolicy(["Q1", "Q2"], config)
    for _ in range(35):
        start = rng.random(2)
        x = rng.random((12, 2))
        idx = policy.plan(start, x)
        assert sorted(idx) == list(range(12))
        assert np.array_equal(policy.plan(start, x), idx)
        before, after = policy.statistics(start, x), policy.statistics(start, x[idx])
        assert after["normalized_travel"] <= before["normalized_travel"]
        for name in policy.names:
            assert after["axes"][name]["max_step"] <= before["axes"][name]["max_step"]
        if mode == "direction":
            assert after["axes"]["Q1"]["opposite"] <= before["axes"]["Q1"]["opposite"]


def test_invalid_batches_stop_before_first_evaluation(tmp_path):
    seen = []
    backend = CallableObjectiveBackend(
        seen.append, [0], {"axes": {"x0": {"max_step": 1}}}, tmp_path / "audit.jsonl"
    )
    for bad in ([[1], [np.nan]], [[1], [3]], [[0, 1]], [[np.inf]], np.empty((0, 1))):
        with pytest.raises(MovementError):
            backend.evaluate(bad)
    assert seen == []
    assert all(row["event"] == "batch_failed" for row in events(backend.movement))


def test_structured_results_are_permuted_by_row_even_with_duplicates(tmp_path):
    seen = []

    def f(x):
        seen.append(x[0])
        return {"objectives": x, "constraints": x + 10, "status": str(len(seen)),
                "feasible": bool(x[0] <= 2), "raw": {"visit": len(seen)}}

    backend = CallableObjectiveBackend(
        f, [0], {"order": "distance", "axes": {"x0": {}}}, tmp_path / "m.jsonl"
    )
    result = backend.evaluate([[3], [1], [2], [1]])
    assert seen == [1, 1, 2, 3]
    np.testing.assert_array_equal(result["objectives"][:, 0], [3, 1, 2, 1])
    np.testing.assert_array_equal(result["constraints"][:, 0], [13, 11, 12, 11])
    assert result["status"] == ["4", "1", "3", "2"]
    assert result["feasible"] == [False, True, True, True]
    assert result["raw"][0] == {"visit": 4}
    assert events(backend.movement)[0]["order"] == [1, 3, 2, 0]
    assert not backend.movement.visit


def test_serial_algorithms_keep_feedback_order():
    for algo in ("rcds", "bo", "consbo", "turbo", "mobo"):
        with pytest.raises(ValueError, match="exchangeable"):
            check_batch_support(algo, {"order": "distance"})
        check_batch_support(algo, {"order": "original"})


def test_reversal_history_is_per_axis_across_batches_and_external_changes(tmp_path):
    backend = CallableObjectiveBackend(
        lambda x: x, [0, 0], {"axes": {"x0": {}, "x1": {"direction": "up"}}},
        tmp_path / "m.jsonl",
    )
    backend.evaluate([[1, 1], [1, 1]])
    backend._position[0] = 8  # Only this axis has an unobserved change.
    backend.evaluate([[0, 0]])
    last = events(backend.movement)[-1]
    assert last["gap_axes"] == [True, False]
    assert last["reversals"] == [False, True]
    assert last["totals"]["axes"]["x0"]["travel"] == 9
    assert last["totals"]["axes"]["x1"]["opposite"] == 1
    assert last["totals"]["axes"]["x1"]["reversals"] == 1


def test_objective_tuple_and_constrained_list_are_not_transposed(tmp_path):
    cfg = {"order": "distance", "axes": {"x0": {}}}
    x = [[3], [1], [2]]
    plain = CallableObjectiveBackend(lambda v: (v[0], -v[0]), [0], cfg, tmp_path / "a.jsonl")
    paired = CallableObjectiveBackend(
        lambda v: [[v[0], -v[0]], [v[0] - 2]], [0], cfg, tmp_path / "b.jsonl"
    )
    y, c = paired.evaluate_with_constraints(x)
    np.testing.assert_array_equal(plain.evaluate(x), [[3, -3], [1, -1], [2, -2]])
    np.testing.assert_array_equal(y, plain.evaluate(x))
    np.testing.assert_array_equal(c, [[1], [-1], [0]])


def test_fresh_positions_block_external_motion_between_visits(tmp_path):
    position = [0.]
    seen = []
    session = MovementSession(route(max_step=1), lambda: position, np.asarray,
                              tmp_path / "steps.jsonl", tolerance=[0.001])

    def measure(x):
        with session.move(x, "simulate"):
            position[:] = x
        seen.append(x[0])
        position[0] = 8.
        return x

    with pytest.raises(MovementError, match="max_step"):
        session.evaluate_batch([[2], [1]], measure)
    assert seen == [1.]
    assert events(session)[-2]["event"] == "rejected"
    assert events(session)[-1]["row"] == 0
    assert session.visit == {}


def test_projected_follower_limits_and_endpoint_tolerance(tmp_path):
    policy = MovementPolicy(["a", "b"], {"axes": {"a": {}, "b": {"max_step": 1.5}}})
    position = [0., 10.]
    session = MovementSession(policy, lambda: position, lambda x: [x[0], 10 - 2 * x[0]],
                              tmp_path / "steps.jsonl", tolerance=[0.001, 0.001])
    with pytest.raises(MovementError, match="b step"):
        session.evaluate_batch([[0.5], [1.5]], lambda x: pytest.fail("Batch must not start"))
    assert session.attempts == 0
    with pytest.raises(MovementError, match="tolerance"):
        with session.move([0.5], "simulate"):
            position[0] = 0.5  # The simulated follower did not move.
    assert session.completed == 0
    assert events(session)[-1]["event"] == "failed"
    position[1] = float("nan")
    with pytest.raises(MovementError, match="finite"):
        with session.move([0.5], "simulate"):
            pytest.fail("Invalid starting position")
    assert session.attempts == 1


def test_reused_measurement_buffers_are_captured_at_each_visit(tmp_path):
    values = np.empty(2)
    constraints = np.empty(1)

    def sample(x):
        values[:] = [x[0], -x[0]]
        constraints[:] = x[0] - 2
        return values, constraints

    backend = CallableObjectiveBackend(
        sample, [0], {"order": "distance", "axes": {"x0": {}}}, tmp_path / "steps.jsonl"
    )
    y, c = backend.evaluate_with_constraints([[3], [1], [2], [1]])
    np.testing.assert_array_equal(y, [[3, -3], [1, -1], [2, -2], [1, -1]])
    np.testing.assert_array_equal(c[:, 0], [1, -1, 0, -1])


def test_failed_request_log_never_counts_as_attempt(tmp_path, monkeypatch):
    session = MovementSession(route(), lambda: [0], np.asarray, tmp_path / "steps.jsonl")
    log = session._log

    def fail_request(event, **kwargs):
        if event == "request":
            raise OSError("log unavailable")
        log(event, **kwargs)

    monkeypatch.setattr(session, "_log", fail_request)
    with pytest.raises(OSError, match="log unavailable"):
        with session.move([1], "simulate"):
            pytest.fail("No move before successful request logging")
    assert session.attempts == session.completed == 0


def test_monitor_keeps_serial_feedback_and_only_counts_large_steps(tmp_path):
    config = {"order": "monitor", "axes": {"Q": {"max_step": 1, "direction": "up"}}}
    check_batch_support("bo", config)
    backend = CallableObjectiveBackend(lambda x: -x, [0], config, tmp_path / "m.jsonl",
                                       variable_names=["Q"])
    np.testing.assert_equal(backend.evaluate([[3], [1], [2]]), [[-3], [-1], [-2]])
    records = events(backend.movement)
    assert records[0]["mode"] == "monitor" and records[0]["order"] == [0, 1, 2]
    assert records[-1]["totals"]["axes"]["Q"]["over_limit"] == 2
    assert records[-1]["totals"]["axes"]["Q"]["reversals"] == 2
    assert records[-1]["totals"]["axes"]["Q"]["opposite"] == 1


@pytest.mark.parametrize("mode", ["fixed_distance", "fixed_direction"])
def test_fixed_modes_require_feasible_original_and_exchangeable_batches(tmp_path, mode):
    config = {"order": mode, "axes": {"x0": {"max_step": 1, "direction": "down"}}}
    check_batch_support("consmggpo", config)
    with pytest.raises(ValueError, match="exchangeable"):
        check_batch_support("bo", config)
    calls = []
    backend = CallableObjectiveBackend(calls.append, [0], config, tmp_path / "steps.jsonl")
    with pytest.raises(MovementError, match="max_step"):
        backend.evaluate([[2], [1], [3]])
    assert not calls
    assert events(backend.movement)[0]["event"] == "batch_failed"


def test_direction_rejects_missing_preference_and_discards_unfinished_history(tmp_path):
    config = {"order": "fixed_direction", "axes": {"x0": {}}}
    with pytest.raises(ValueError, match="preference"):
        CallableObjectiveBackend(lambda x: x, [0], config, tmp_path / "m.jsonl")
    config["axes"]["x0"]["direction"] = "down"

    def evaluate(x):
        if x[0] == 4:
            raise RuntimeError("Simulated measurement failure")
        return x

    backend = CallableObjectiveBackend(evaluate, [0], config, tmp_path / "m.jsonl")
    backend.evaluate([[2], [1], [3]])
    assert backend.movement.policy.incoming[0] == 1
    with pytest.raises(RuntimeError, match="measurement failure"):
        backend.evaluate([[4], [6], [5]])
    assert backend.movement.policy.incoming[0] == 0
    backend.evaluate([[7], [8]])
    assert backend.movement.policy.incoming[0] == 1
    backend.evaluate([6])
    assert backend.movement.policy.incoming[0] == 0


def test_direction_large_batch_streams_moves_without_losing_rows(tmp_path):
    from gotacc.interfaces import movement_planning

    n = 65
    cost = np.zeros((n+1, n+1))
    idx = np.arange(n)
    chunks = list(movement_planning._candidate_chunks(idx, cost, 0.))
    assert max(map(len, chunks)) <= 128
    np.testing.assert_array_equal(np.vstack(chunks), movement_planning.neighbors(n))
    backend = CallableObjectiveBackend(lambda row: row, [0],
                                       {"order": "fixed_direction",
                                        "axes": {"x0": {"direction": "up"}}},
                                       tmp_path / "large.jsonl")
    x = np.random.default_rng(16).normal(size=(n, 1))
    np.testing.assert_array_equal(backend.evaluate(x), x)
    plan = events(backend.movement)[0]
    assert plan["order"][-1] == n - 1
    assert plan["mode"] == "fixed_direction"


@pytest.mark.parametrize("order", [[0, 0], [1], [-1, 0], [0., 1.], [False, True], [[0, 1]]])
def test_dispatch_rejects_invalid_permutation_before_first_visit(tmp_path, monkeypatch, order):
    from gotacc.interfaces.movement import InitialPlanRejected

    policy = route()
    monkeypatch.setattr(policy, "plan", lambda start, points: order)
    session = MovementSession(policy, lambda: [0], np.asarray, tmp_path / "steps.jsonl")
    callback = session.bind(lambda row: pytest.fail("Invalid plan reached a point evaluator"))
    with pytest.raises(InitialPlanRejected, match="exactly once"):
        callback([[1], [2]])
    assert session.attempts == 0 and not session.visit
    assert [entry["event"] for entry in events(session)] == ["batch_failed"]
