from types import SimpleNamespace

import numpy as np
import pytest

pytest.importorskip("PyQt5")

from gotacc.gui.views.controllers.run_results_presenter import RunResultsPresenter
from gotacc.gui.workers.engine_worker import EngineWorker


def _offline_task(tmp_path):
    return {
        "task_name": "failing_worker_task",
        "description": "",
        "mode": "Offline",
        "objective_type": "Single Objective",
        "algorithm": "BO",
        "max_evaluations": 3,
        "seed": 1,
        "workdir": str(tmp_path),
        "test_function": "sphere",
        "variables": [
            {
                "Enable": "Yes",
                "Name": "x0",
                "Lower": "-1",
                "Upper": "1",
                "Initial": "0",
            }
        ],
        "objectives": [
            {
                "Enable": "Yes",
                "Name": "sphere",
                "Direction": "maximize",
                "Weight": "1",
            }
        ],
        "constraints": [],
        "algorithm_params": [],
    }


class _FailingOptimizer:
    def optimize(self):
        raise RuntimeError("optimizer failed")


def test_worker_emits_visit_order_and_returns_candidate_order(tmp_path):
    from gotacc.interfaces.factory import CallableObjectiveBackend

    task = _offline_task(tmp_path)
    backend = CallableObjectiveBackend(
        lambda x: (x, x - 2), [0], {"order": "distance", "axes": {"x0": {}}},
        tmp_path / "steps.jsonl",
    )
    worker = EngineWorker(task)
    worker._variable_names = ["x0"]
    worker._movement = backend.movement
    live = []
    worker.sig_evaluation.connect(live.append)
    wrapped = worker._make_objective_wrapper(backend.evaluate_with_constraints)
    objectives, constraints = wrapped(np.array([[3.0], [1.0], [2.0]]))
    assert [record["movement"]["row"] for record in live] == [1, 2, 0]
    assert [record["x_values"]["x0"] for record in live] == [1, 2, 3]
    np.testing.assert_array_equal(objectives[:, 0], [3, 1, 2])
    np.testing.assert_array_equal(constraints[:, 0], [1, -1, 0])


def test_best_history_starts_at_first_feasible_evaluation():
    run = SimpleNamespace(best_value=None)
    state = SimpleNamespace(
        objective_dim=1,
        objective_history=[],
        best_history=[],
        run=run,
    )
    window = SimpleNamespace(state=state, view_adapter=SimpleNamespace())
    presenter = RunResultsPresenter(window)

    presenter._append_objective_snapshot(
        {"objective_value": 5.0, "best_value": None, "feasible": False}
    )
    run.best_value = 3.0
    presenter._append_objective_snapshot(
        {"objective_value": 3.0, "best_value": 3.0, "feasible": True}
    )
    presenter._append_objective_snapshot(
        {"objective_value": 8.0, "best_value": 3.0, "feasible": False}
    )

    assert state.objective_history == [5.0, 3.0, 8.0]
    assert np.isnan(state.best_history[0])
    assert state.best_history[1:] == [3.0, 3.0]


class _EvaluatingOptimizer:
    def __init__(self, objective_callable):
        self.objective_callable = objective_callable

    def optimize(self):
        return self.objective_callable(np.asarray([0.0]))


class _FakeBackend:
    def __init__(self, *, fail_restore=False):
        self.fail_restore = fail_restore
        self.restore_called = False
        self.close_called = False

    def init_knob_value(self):
        return [0.0]

    def evaluate(self, x):
        return 0.0

    def restore_initial(self):
        self.restore_called = True
        if self.fail_restore:
            raise RuntimeError("restore failed")

    def close(self):
        self.close_called = True


def test_engine_worker_routes_policy_events_to_run_log_signal(tmp_path):
    class EventPolicy:
        def set_event_sink(self, sink):
            self.sink = sink

    policy = EventPolicy()
    backend = type(
        "Backend",
        (),
        {"objective_policy": policy, "constraint_policy": None},
    )()
    worker = EngineWorker(_offline_task(tmp_path))
    messages = []
    worker.sig_log.connect(messages.append)

    worker._attach_policy_event_sink(backend)
    policy.sink("Policy triggered for beam_current [replace]: 5 → 0")

    assert messages == ["Policy triggered for beam_current [replace]: 5 → 0"]


def test_engine_worker_preserves_numeric_constraints_for_live_plots(tmp_path):
    worker = EngineWorker(_offline_task(tmp_path))

    normalized = worker._normalize_output(([1.25], [-0.2, 0.4]))

    np.testing.assert_allclose(normalized["constraint_values"], [-0.2, 0.4])
    assert normalized["constraint_summary"] == "c0=-0.200000, c1=0.400000"


@pytest.mark.parametrize("feasible", [True, False])
def test_evaluation_history_preserves_explicit_feasibility(tmp_path, feasible):
    import json
    from types import SimpleNamespace
    from gotacc.gui.views.controllers.results_controller import ResultsController

    worker = EngineWorker(_offline_task(tmp_path))
    worker._variable_names = ["x0"]
    evaluations = []
    worker.sig_evaluation.connect(evaluations.append)
    worker._evaluate_one(np.asarray([0.25]), lambda _x: {
        "objectives": [1.25], "constraints": [], "status": "ok", "feasible": feasible,
    })
    assert len(evaluations) == 1
    payload = evaluations[0]
    assert payload["status"] == "ok"
    assert payload["feasible"] is feasible

    window = SimpleNamespace(
        state=SimpleNamespace(latest_task_snapshot={"run_archive_dir": str(tmp_path)}),
        view_adapter=SimpleNamespace(),
    )
    ResultsController(window, canvas_class=None).archive_evaluation(payload)
    archived = json.loads((tmp_path / "evaluations.jsonl").read_text(encoding="utf-8"))
    assert archived["feasible"] is feasible
    assert archived["x_values"] == {"x0": 0.25}


def test_population_live_hypervolume_emits_only_new_generations(tmp_path):
    worker = EngineWorker(_offline_task(tmp_path))
    optimizer = type("PopulationOptimizer", (), {"hypervolume_history": [0.1]})()
    worker._single_objective = False
    worker._population_multi_objective = True
    worker._optimizer = optimizer

    assert worker._live_hypervolume_updates() == [0.1]
    assert worker._live_hypervolume_updates() == []

    optimizer.hypervolume_history.append(0.25)
    assert worker._live_hypervolume_updates() == [0.25]
    assert worker._live_hypervolume_updates() == []


@pytest.fixture
def worker_patches(monkeypatch):
    created_backends = []

    def patch_backend(*, fail_restore=False):
        def fake_build_backend(_task_cfg):
            backend = _FakeBackend(fail_restore=fail_restore)
            created_backends.append(backend)
            return backend

        monkeypatch.setattr("gotacc.interfaces.factory.build_backend", fake_build_backend)

    monkeypatch.setattr(
        "gotacc.runners.task_runner.build_optimizer",
        lambda **_kwargs: _FailingOptimizer(),
    )
    return patch_backend, created_backends


def _run_worker_and_capture(worker):
    errors = []
    warnings = []
    worker.sig_error.connect(errors.append)
    worker.sig_warning.connect(warnings.append)

    worker.run()

    return errors, warnings


def test_engine_worker_restores_initial_after_unhandled_run_error(tmp_path, worker_patches):
    patch_backend, created_backends = worker_patches
    patch_backend(fail_restore=False)
    worker = EngineWorker(_offline_task(tmp_path))

    errors, warnings = _run_worker_and_capture(worker)

    assert errors == ["optimizer failed"]
    assert warnings == ["Run failed; initial machine state was restored."]
    assert created_backends[0].restore_called
    assert created_backends[0].close_called


def test_engine_worker_reports_restore_failure_after_run_error(tmp_path, worker_patches):
    patch_backend, created_backends = worker_patches
    patch_backend(fail_restore=True)
    worker = EngineWorker(_offline_task(tmp_path))

    errors, warnings = _run_worker_and_capture(worker)

    assert "optimizer failed" in errors[0]
    assert "Restore initial failed after run error: restore failed" in errors[0]
    assert warnings == ["Restore initial failed after run error: restore failed"]
    assert created_backends[0].restore_called
    assert created_backends[0].close_called


def test_engine_worker_stop_does_not_restore(tmp_path, worker_patches, monkeypatch):
    patch_backend, created_backends = worker_patches
    patch_backend(fail_restore=False)
    monkeypatch.setattr(
        "gotacc.runners.task_runner.build_optimizer",
        lambda **kwargs: _EvaluatingOptimizer(kwargs["objective_callable"]),
    )
    worker = EngineWorker(_offline_task(tmp_path))
    finished = []
    worker.sig_finished.connect(finished.append)
    worker.request_stop()

    worker.run()

    assert finished[0]["state"] == "Stopped"
    assert finished[0]["restore_state"] == "not_requested"
    assert not created_backends[0].restore_called


@pytest.mark.parametrize(
    ("fail_restore", "expected_state", "expected_restore_state"),
    [
        (False, "Aborted", "restored"),
        (True, "Restore Failed", "failed"),
    ],
)
def test_engine_worker_reports_abort_restore_outcome(
    tmp_path,
    worker_patches,
    monkeypatch,
    fail_restore,
    expected_state,
    expected_restore_state,
):
    patch_backend, created_backends = worker_patches
    patch_backend(fail_restore=fail_restore)
    monkeypatch.setattr(
        "gotacc.runners.task_runner.build_optimizer",
        lambda **kwargs: _EvaluatingOptimizer(kwargs["objective_callable"]),
    )
    worker = EngineWorker(_offline_task(tmp_path))
    statuses = []
    finished = []
    warnings = []
    worker.sig_status.connect(statuses.append)
    worker.sig_finished.connect(finished.append)
    worker.sig_warning.connect(warnings.append)
    worker.request_abort_restore()

    worker.run()

    assert finished[0]["state"] == expected_state
    assert finished[0]["restore_state"] == expected_restore_state
    assert created_backends[0].restore_called
    assert created_backends[0].close_called
    assert any(payload.get("state") == "Restoring" for payload in statuses)
    if fail_restore:
        assert warnings == ["Restore initial failed after abort: restore failed"]


@pytest.mark.parametrize("entry,case", [
    (entry, case) for entry in ("gui", "script")
    for case in ("success", "reject", "later_reject", "measurement_error")
] + [("gui", "stop"), ("gui", "abort")])
def test_dispatch_and_restore_for_single_point_backend(tmp_path, monkeypatch, entry, case):
    """Both entry points must handle a backend that cannot accept a matrix."""
    import json
    from gotacc.gui.services.task_service import TaskService
    from gotacc.interfaces.movement import MovementError, MovementSession
    from gotacc.interfaces.movement_planning import build_movement_policy
    from gotacc.runners import task_runner

    task = _offline_task(tmp_path)
    task.update(algorithm="NSGA-II", objective_type="Multi Objective", test_function="tradeoff")
    task["objectives"].append({**task["objectives"][0], "Name": "Second"})
    config = {"order": "fixed_distance", "axes": {"x0": {"max_step": 1}}}
    task["machine"] = {"movement_policy": config}
    cfg = TaskService.build_task_config(task)
    worker = EngineWorker(task)
    writes, restores, live, finished = [], [], [], []
    worker.sig_evaluation.connect(live.append)
    worker.sig_finished.connect(finished.append)
    position = np.zeros(1)
    session = MovementSession(build_movement_policy(["x0"], config), lambda: position,
                              np.asarray, tmp_path / "steps.jsonl")

    def evaluate(x):
        assert x.shape == (1,)
        with session.move(x, "evaluate"):
            position[:] = x
            writes.append(x.item())
            if case == "measurement_error":
                raise MovementError("measurement failed")
        if case == "stop":
            worker.request_stop()
        if case == "abort":
            worker.request_abort_restore()
        return np.r_[x, -x]

    device = SimpleNamespace(movement=session, init_knob_value=lambda: np.zeros(1),
                             evaluate=evaluate, restore_initial=lambda: restores.append(0))
    monkeypatch.setattr(task_runner, "build_backend", lambda _: device)
    monkeypatch.setattr("gotacc.interfaces.factory.build_backend", lambda _: device)

    def optimize(evaluate_candidates):
        if case == "reject":
            return evaluate_candidates([[-.9], [.9]])
        if case == "later_reject":
            np.testing.assert_array_equal(evaluate_candidates([.3]), [.3, -.3])
            return evaluate_candidates([[-.9], [.9]])
        return evaluate_candidates([[.8], [.2], [.95]])

    monkeypatch.setattr(task_runner, "build_optimizer", lambda **kw: SimpleNamespace(
        optimize=lambda: optimize(kw["objective_callable"])))
    if entry == "gui":
        errors, _ = _run_worker_and_capture(worker)
        if case in ("reject", "later_reject", "measurement_error"):
            assert len(errors) == 1 and not finished
            assert ("measurement failed" if case == "measurement_error" else "max_step") in errors[0]
        else:
            assert not errors and len(finished) == 1
            assert finished[0]["state"] == {"stop": "Stopped", "abort": "Aborted"}.get(case, "Finished")
            if case == "success":
                result = finished[0]["optimize_result"]
                assert [e["movement"]["row"] for e in live] == [1, 0, 2]
                assert [e["movement"]["move_id"] for e in live] == [1, 2, 3]
    elif case in ("reject", "later_reject", "measurement_error"):
        with pytest.raises(MovementError, match="measurement failed" if case == "measurement_error" else "max_step"):
            task_runner.run_task(cfg)
    else:
        result = task_runner.run_task(cfg).optimize_result
    if case == "success":
        np.testing.assert_array_equal(result, [[.8, -.8], [.2, -.2], [.95, -.95]])
    assert not session.visit
    assert session.batch_id == 1
    events = [json.loads(line) for line in session.log_path.read_text().splitlines()]
    if case == "success":
        assert sum(e["event"] == "plan" for e in events) == 1
    else:
        assert events[-1]["event"] == "batch_failed"
    assert writes == {"success": [.2, .8, .95], "reject": [], "later_reject": [.3]}.get(case, [.2])
    assert len(restores) == int(case in ("later_reject", "measurement_error", "abort"))
