"""Real ConsMGGPO-SO with an in-memory EPICS transport and a Delta Link follower."""
from unittest.mock import patch

import numpy as np
import pytest

pytest.importorskip("PyQt5")

from experiments.movement_v17.verify import visit_order
from experiments.movement_v20b.verify import BATCHES, MODES, MemoryVM
from experiments.movement_v20c.verify import studio_task, task_config
from gotacc.configs.loader import load_task_config
from gotacc.gui.services.task_service import TaskService
from gotacc.gui.workers.engine_worker import EngineWorker
from gotacc.interfaces import epics
from gotacc.interfaces.movement import InitialPlanRejected
from gotacc.runners.task_runner import run_task


LIMITS = (1.0, 1.05)


def _task(path, vm, mode, check, limits=LIMITS):
    task = studio_task(path, vm, limits, mode, check, single=True)
    valid, errors = TaskService.validate_task_data(task)
    assert valid, errors
    return task


def _run(path, mode, check, entry="gui", *, limits=LIMITS, constant=False):
    vm = MemoryVM()
    task = _task(path, vm, mode, check, limits)
    first, second, write, read = vm.load()
    samples, live, finished, errors = [], [], [], []

    def publish(names, values):
        write(names, values)
        position = vm.position()
        vm.track(position)
        if constant:
            vm.values["F"] = 1.
        samples.append([*position, vm.values["F"], vm.values["C"], vm.values["D"]])

    with patch.object(epics, "_load_epics", return_value=(first, second, publish, read)):
        if entry == "gui":
            worker = EngineWorker(task)
            worker.sig_evaluation.connect(live.append)
            worker.sig_finished.connect(finished.append)
            worker.sig_error.connect(errors.append)
            worker.run()
            assert not errors
            assert len(finished) == 1 and finished[0]["state"] == "Finished"
            assert len(live) == finished[0]["eval_count"] == sum(BATCHES)
            assert finished[0].get("movement", {}).get("mode", "off") == mode
            opt = worker._optimizer
        else:
            pytest.importorskip("yaml")
            config = path / "task_config.yaml"
            TaskService.export_task_config(task, config)
            run = run_task(load_task_config(config))
            assert run.backend.movement.policy.mode == mode
            opt = run.optimizer

    order = visit_order(path, mode, BATCHES)
    assert len(samples) == len(vm.writes) == sum(BATCHES)
    assert (path / "movement.jsonl").exists() == (mode != "off")
    assert vm.reads.count(tuple(vm.names[:3])) == (0 if mode == "off" else len(BATCHES) + 2 * len(samples))
    assert vm.reads.count(("L:RB",)) == 1 + int(check) * len(samples)
    data = np.asarray(samples)
    np.testing.assert_array_equal(opt.history_X[order], data[:, :2])
    np.testing.assert_array_equal(data[:, 2], vm.initial[2] - .5 * (data[:, 0] - vm.initial[0]))
    # Studio uses the negative score for this minimization task.
    np.testing.assert_array_equal(opt.history_Y[order], -data[:, 3:4])
    np.testing.assert_array_equal(opt.history_C[order], data[:, 4:])
    feasible = np.all(data[:, 4:] <= limits, axis=1)
    np.testing.assert_array_equal(opt.history_feasible[order], feasible)
    np.testing.assert_array_equal(np.asarray(opt.history_status)[order],
                                  np.where(feasible, "ok", "infeasible"))
    for i, event in enumerate(live):
        np.testing.assert_array_equal(list(event["x_values"].values()), data[i, :2])
        np.testing.assert_array_equal(event["constraint_values"], data[i, 4:])
        assert event["objective_value"] == -data[i, 3]
        assert event["feasible"] == feasible[i]
        assert event["status"] == opt.history_status[order[i]]
        if mode != "off":
            meta = event["movement"]
            assert sum(BATCHES[:meta["batch"] - 1]) + meta["row"] == order[i]

    # Score independently in proposal order, including ties and no feasible rows.
    original = data[np.argsort(order)]
    violations = np.maximum(original[:, 4:] - limits, 0).sum(axis=1)
    valid = np.flatnonzero(violations == 0)
    best = valid[original[valid, 3].argmin()] if valid.size else violations.argmin()
    np.testing.assert_array_equal(opt.best_x_, original[best, :2])
    assert opt.best_y_ == -original[best, 3]
    if finished and valid.size:
        np.testing.assert_array_equal(list(finished[0]["best_x"].values()), opt.best_x_)
        assert finished[0]["best_value"] == opt.best_y_
    elif finished:
        assert finished[0]["best_x"] is None and finished[0]["best_value"] is None
    expected = np.column_stack((original[:, :2], -original[:, 3], original[:, 4:],
                                violations == 0, violations))
    np.testing.assert_allclose(np.loadtxt(path / "history.dat"), expected, rtol=0, atol=5.1e-7)
    return opt


@pytest.fixture(scope="module")
def control(tmp_path_factory):
    return _run(tmp_path_factory.mktemp("single_off"), "off", False)


@pytest.mark.parametrize("mode", MODES)
@pytest.mark.parametrize("check", [False, True])
def test_single_objective_reordering_matches_off(tmp_path, control, mode, check):
    for entry in (("gui",) if mode == "off" else ("gui", "script")):
        path = tmp_path / entry
        path.mkdir()
        opt = _run(path, mode, check, entry)
        assert opt.history_feasible.any()
        assert not opt.history_feasible[opt.history_Y.argmax()]
        for field in ("history_X", "history_Y", "history_C", "history_status", "history_feasible",
                      "population_X", "population_Y", "population_C", "population_status",
                      "population_feasible", "best_x_", "best_y_", "best_history"):
            np.testing.assert_array_equal(getattr(opt, field), getattr(control, field))


def test_equal_scores_prefer_first_original_candidate(tmp_path):
    opt = _run(tmp_path, "fixed_direction", False, limits=(1.5, 1.5), constant=True)
    assert visit_order(tmp_path, "fixed_direction", BATCHES)[0] != 0
    np.testing.assert_array_equal(opt.best_x_, opt.history_X[0])


def test_least_violation_is_not_a_feasible_gui_best(tmp_path):
    opt = _run(tmp_path, "fixed_distance", True, limits=(.1, .2))
    assert not opt.history_feasible.any()


@pytest.mark.parametrize("action", ["finish", "stop", "abort"])
def test_independent_axes_without_readback(tmp_path, monkeypatch, action):
    vm = MemoryVM()
    task = _task(tmp_path, vm, "fixed_direction", False)
    task["machine"].update(write_policy="none", write_links=[])
    for row in task["machine"]["mapping"]:
        row["Readback"] = ""
    task["objectives"][0]["Direction"] = "maximize"
    first, second, write, read = vm.load()

    def publish(names, values):
        write(names, values)
        vm.track(vm.position())

    monkeypatch.setattr(epics, "_load_epics", lambda: (first, second, publish, read))
    worker = EngineWorker(task)
    finished, errors = [], []
    worker.sig_finished.connect(finished.append)
    worker.sig_error.connect(errors.append)
    if action != "finish":
        request = worker.request_stop if action == "stop" else worker.request_abort_restore
        worker.sig_evaluation.connect(lambda event: request() if event["eval_id"] == 8 else None)
    worker.run()
    assert not errors
    assert finished[0]["state"] == dict(finish="Finished", stop="Stopped", abort="Aborted")[action]
    assert not any(name.endswith(":RB") for names in vm.reads for name in names)
    assert len(vm.writes) == dict(finish=16, stop=8, abort=9)[action]
    assert np.array_equal(vm.position(), vm.initial) == (action == "abort")
    if action == "finish":
        order = visit_order(tmp_path, "fixed_direction", BATCHES)
        opt = worker._optimizer
        np.testing.assert_array_equal(opt.history_X[order], vm.writes)
        np.testing.assert_array_equal(opt.history_Y[order, 0], [vm.track(x)[0] for x in vm.writes])
        np.testing.assert_array_equal(list(finished[0]["best_x"].values()), opt.best_x_)


@pytest.mark.parametrize("fault", ["step", "readback", "timeout"])
def test_single_objective_failure_does_not_retry(tmp_path, monkeypatch, fault):
    vm = MemoryVM()
    task = _task(tmp_path, vm, "fixed_direction", True)
    if fault == "step":
        task["machine"]["movement_policy"]["axes"]["L:SP"]["max_step"] = 1e-6
    first, second, write, read = vm.load()

    def sample(names):
        if fault == "readback" and names == ["L:RB"] and vm.writes:
            return [vm.initial[-1]]
        if names == ["F", "C", "D"]:
            if fault == "timeout" and len(vm.writes) == 2:
                raise TimeoutError("sample timeout")
            vm.track(vm.position())
        return read(names)

    monkeypatch.setattr(epics, "_load_epics", lambda: (first, second, write, sample))
    kind, message, writes = {
        "step": (InitialPlanRejected, "max_step", 0),
        "readback": (RuntimeError, "Linked PV readback check failed", 2),
        "timeout": (TimeoutError, "sample timeout", 3),
    }[fault]
    with pytest.raises(kind, match=message):
        run_task(task_config(task))
    assert len(vm.writes) == writes
    np.testing.assert_array_equal(vm.position(), vm.initial)
