"""Compatibility of the online task boundary with simulated EPICS only."""
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

pytest.importorskip("PyQt5")

from PyQt5.QtWidgets import QApplication, QDialog, QLabel, QMessageBox

from experiments.movement_v20b.verify import MemoryVM
from experiments.movement_v20c.verify import studio_task, task_config
from gotacc.gui.services.task_service import TaskService
from gotacc.gui.state import RunState
from gotacc.gui.views.controllers.run_session_presenter import RunSessionPresenter
from gotacc.gui.views.main_window import MainWindow
from gotacc.gui.views.tool_dialogs import MachineWriteConfirmationDialog
from gotacc.gui.workers.engine_worker import EngineWorker
from gotacc.interfaces import epics, factory


@pytest.fixture
def vm(monkeypatch):
    memory = MemoryVM()
    monkeypatch.setattr(epics, "_load_epics", memory.load)
    return memory


@pytest.mark.parametrize("mode", ["off", "fixed_direction"])
@pytest.mark.parametrize("action", ["stop", "abort", "failed_restore"])
@pytest.mark.parametrize("when", [8, 16])
def test_stop_at_batch_boundary(tmp_path, monkeypatch, vm, mode, action, when):
    worker = EngineWorker(studio_task(tmp_path, vm, [1., 1.05], mode, True))
    one, two, write, read = vm.load()
    finished, errors, late_reads, restores = [], [], [], []

    def publish(names, values):
        if worker._stop_requested:
            restores.append(values)
            if action == "failed_restore":
                raise RuntimeError("simulated restoration failed")
        write(names, values)
        vm.track(vm.position())

    def read_device(names):
        if worker._stop_requested:
            late_reads.append(names)
            raise RuntimeError("device unavailable after stop")
        return read(names)

    def on_point(event):
        if event["eval_id"] == when:
            if action == "stop":
                worker.request_stop()
            else:
                worker.request_abort_restore()

    monkeypatch.setattr(epics, "_load_epics", lambda: (one, two, publish, read_device))
    worker.sig_evaluation.connect(on_point)
    worker.sig_finished.connect(finished.append)
    worker.sig_error.connect(errors.append)
    worker.run()
    assert not errors and not late_reads
    expected = {"stop": "Stopped", "abort": "Aborted", "failed_restore": "Restore Failed"}
    assert [item["state"] for item in finished] == [expected[action]]
    assert finished[0]["eval_count"] == when
    assert len(restores) == int(action != "stop")
    if restores:
        np.testing.assert_array_equal(restores[0], vm.initial)
    if action == "failed_restore":
        assert finished[0]["restore_error"] == "simulated restoration failed"
    assert len(vm.writes) == when + int(action == "abort")
    assert np.array_equal(vm.position(), vm.initial) == (action == "abort")


@pytest.mark.parametrize("phase", ["Stopping", "Abort Requested", "Restoring"])
def test_queued_evaluation_status_cannot_reopen_running(phase):
    run = RunState(phase=phase)
    view = SimpleNamespace(update_runtime_labels=lambda: None, set_run_phase=lambda _: None)
    presenter = RunSessionPresenter(SimpleNamespace(state=SimpleNamespace(run=run), view_adapter=view))
    presenter.apply_status_payload(dict(state="Running", eval_count=8, elapsed_seconds=7))
    assert run.phase == phase
    assert run.eval_count == 8


@pytest.fixture
def window(monkeypatch, vm):
    monkeypatch.setenv("QT_QPA_PLATFORM", "offscreen")
    app = QApplication.instance() or QApplication([])
    gui = MainWindow()
    _, _, _, read = vm.load()
    monkeypatch.setattr(gui.machine_controller, "_prepare_epics_caget",
                        lambda: lambda name, timeout: read([name])[0])
    monkeypatch.setattr(QMessageBox, "information", lambda *args: None)
    monkeypatch.setattr(QMessageBox, "critical", lambda *args: pytest.fail(str(args[-1])))
    monkeypatch.setattr(QMessageBox, "warning", lambda *args: pytest.fail(str(args[-1])))
    yield gui
    gui.close()
    app.processEvents()


@pytest.mark.parametrize("policy", ["none", "equal", "delta_link"])
def test_legacy_off_channels_and_initial_values(tmp_path, vm, window, policy):
    task = studio_task(tmp_path, vm, [1., 1.05], "off", False)
    machine = task["machine"]
    if policy == "delta_link":
        task["variables"].insert(0, task["variables"].pop())
    else:
        machine.update(write_policy=policy, write_links=[])
        if policy == "equal":
            machine["write_links"].append({"Source Knob": "Q2", "Target PV": "FOLLOW:SP"})
    cfg = task_config(task)
    assert type(factory.build_backend(cfg)) is epics.EpicsObjective
    assert "movement_log" not in cfg.backend.kwargs
    assert "movement_policy" not in cfg.backend.kwargs
    dialog = MachineWriteConfirmationDialog(
        task, mode=MachineWriteConfirmationDialog.ONLINE_START, action_title="Authorize Online Run")
    table = dialog.table
    assert table.columnCount() == 6
    assert table.rowCount() == 3 + int(policy == "equal")
    assert [table.item(i, 1).text() for i in range(3)] == vm.names[:3]
    assert [float(table.item(i, 5).text()) for i in range(2)] == [1., -2.]
    if policy == "delta_link":
        assert table.item(2, 5).text() == "Snapshot"
    if policy == "equal":
        assert table.item(3, 1).text() == "FOLLOW:SP"
        exact = MachineWriteConfirmationDialog(
            task, mode=MachineWriteConfirmationDialog.EXACT_VALUES, action_title="Restore Initial",
            values={"Q1": 1., "Q2": -2., "Q3": .5})
        assert exact.table.item(3, 0).text() == "equal ← Q2"
        assert float(exact.table.item(3, 3).text()) == -2.
        exact.close()
    dialog.close()
    assert not vm.reads and not vm.writes


@pytest.mark.parametrize("order", ["original", "distance", "direction"])
def test_unsupported_online_orders_do_not_fall_back_to_off(tmp_path, vm, order):
    task = studio_task(tmp_path, vm, [1., 1.05], order, False)
    valid, errors = TaskService.validate_task_data(task)
    assert not valid and any("Online movement" in error for error in errors)
    with pytest.raises(ValueError, match="Online movement"):
        task_config(task)
    assert not vm.reads and not vm.writes


@pytest.mark.parametrize("single", [False, True])
def test_saved_online_preview_still_needs_start_authorization(tmp_path, vm, window, monkeypatch, single):
    task = studio_task(tmp_path, vm, [1., 1.05], "fixed_distance", False, single=single)
    task.pop("run_archive_dir")
    vm.track(vm.position())
    TaskService.export_task_json(task, tmp_path / "draft.json")
    window._apply_task_payload(json.loads((tmp_path / "draft.json").read_text()), goto_builder=False)
    prompts = []

    def cancel(dialog):
        prompts.append(dialog.mode)
        assert dialog.task_cfg.optimizer.name == ("consmggpo_so" if single else "consmggpo")
        assert "reorder" in dialog.label_warning.text()
        assert "Distance" in {label.text() for label in dialog.findChildren(QLabel)}
        return QDialog.Rejected

    monkeypatch.setattr(MachineWriteConfirmationDialog, "exec_", cancel)
    monkeypatch.setattr(window.run_session, "start", lambda *a, **kw: pytest.fail("Unexpected run"))
    window.run_controller.start_run()
    assert prompts == [MachineWriteConfirmationDialog.ONLINE_START]
    assert vm.reads and not vm.writes
    assert not (tmp_path / "native").exists()


@pytest.mark.parametrize("bad_baseline", [False, True])
def test_monitor_manual_best_uses_frozen_link_baseline(tmp_path, vm, window, monkeypatch, bad_baseline):
    task = studio_task(tmp_path, vm, [1., 1.05], "monitor", True)
    task.pop("run_archive_dir")
    task.update(algorithm="BO", objective_type="Single Objective", constraints=[],
                objectives=task["objectives"][:1], algorithm_params=[])
    task["machine"]["mapping"] = task["machine"]["mapping"][:4]
    window._apply_task_payload(task, goto_builder=False)
    draft = window.view_adapter.current_task()
    window.results_controller.update_results_after_start(draft)
    device = factory.build_backend(task_config(draft))
    device.init_knob_value()
    state = window.state
    state.latest_write_policy_state = device.export_write_policy_state()
    state.latest_best_x = {"Q2": -2.01, "Q1": 1.08}
    vm.values["L:SP"] = .9
    vm.track(vm.position())
    prompts, errors = [], []

    def confirm(dialog):
        prompts.append(float(dialog.table.item(2, 3).text()))
        return QDialog.Accepted

    if bad_baseline:
        state.latest_write_policy_state["rules"][0]["scale"] = .5
    monkeypatch.setattr(MachineWriteConfirmationDialog, "exec_", confirm)
    monkeypatch.setattr(QMessageBox, "critical", lambda *args: errors.append(args[-1]))
    window.run_controller.set_best_to_machine()
    if bad_baseline:
        assert len(errors) == 1 and "does not match" in errors[0]
        assert not prompts and not vm.writes
    else:
        assert not errors and prompts == pytest.approx([.46])
        np.testing.assert_allclose(vm.writes, [[1.08, -2.01, .46]])


def test_reordered_archive_manual_actions(tmp_path, vm, window, monkeypatch):
    task = studio_task(tmp_path, vm, [1., 1.05], "fixed_direction", True)
    task.pop("run_archive_dir")
    window._apply_task_payload(task, goto_builder=False)
    draft = window.view_adapter.current_task()
    archived = TaskService.create_run_archive(draft)
    root = Path(archived["run_archive_dir"])
    results = window.results_controller
    results.update_results_after_start(archived)
    one, two, write, read = vm.load()

    def publish(names, values):
        write(names, values)
        vm.track(vm.position())

    monkeypatch.setattr(epics, "_load_epics", lambda: (one, two, publish, read))
    worker = EngineWorker(archived)
    finished, errors = [], []
    worker.sig_status.connect(window.run_session_presenter.apply_status_payload)
    worker.sig_evaluation.connect(results.archive_evaluation)
    worker.sig_finished.connect(finished.append)
    worker.sig_error.connect(errors.append)
    worker.run()
    assert not errors and len(finished) == 1
    results.update_results_after_finish(finished[0])
    results.save_run_summary()
    log = root / "movement.jsonl"
    original_log = log.read_bytes()
    records = [json.loads(line) for line in (root / "evaluations.jsonl").read_text().splitlines()]
    index = next(i for i, row in enumerate(records) if row["feasible"] and
                 row["movement"]["row"] != row["movement"]["visit"])
    expected = vm.writes[index].copy()
    window.state.latest_write_policy_state.clear()
    results.load_run_archive(root)
    assert window.state.latest_task_identity == TaskService.normalized_task_identity(draft)
    window.run_ui.tableWidget_recent.selectRow(index)
    assert results.selected_evaluation_record() == records[index]
    previews = []

    def confirm(dialog):
        assert dialog.mode == dialog.EXACT_VALUES
        assert "only to optimizer evaluations" in dialog.label_notice.text()
        assert any("No post-write check" in label.text() for label in dialog.findChildren(QLabel))
        previews.append([float(dialog.table.item(i, 3).text()) for i in range(3)])
        return QDialog.Rejected if len(previews) == 1 else QDialog.Accepted

    monkeypatch.setattr(MachineWriteConfirmationDialog, "exec_", confirm)
    vm.writes.clear()
    window.set_selected_evaluation_to_machine()
    assert not vm.writes
    window.set_selected_evaluation_to_machine()
    np.testing.assert_array_equal(vm.writes[0], expected)
    window.ui.tableWidget_paretoSolutions.selectRow(0)
    point = results.selected_pareto_solution()["x_values"]
    window.set_selected_pareto_to_machine()
    np.testing.assert_array_equal(vm.writes[1], [*point, .5 - .5 * (point[0] - 1.)])
    window.restore_initial_to_machine()
    np.testing.assert_array_equal(vm.writes[2], vm.initial)
    np.testing.assert_array_equal(previews[1:], vm.writes)
    assert log.read_bytes() == original_log
