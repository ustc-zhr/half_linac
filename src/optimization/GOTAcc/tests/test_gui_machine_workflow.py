import copy
import os
from pathlib import Path
import subprocess
import sys

import pytest

pytest.importorskip("PyQt5")

from PyQt5.QtCore import QEvent, Qt
from PyQt5.QtWidgets import QApplication, QDialog, QFileDialog, QMessageBox

from gotacc.gui.services.task_service import TaskService
from gotacc.gui.views.main_window import MainWindow
from gotacc.gui.views.tool_dialogs import BoundsToolsDialog, PVMappingSelectorDialog
from gotacc.interfaces.policies import POLICY_REGISTRY


def _online_task(tmp_path):
    return {
        "task_name": "machine_sync_test",
        "description": "",
        "mode": "Online EPICS",
        "objective_type": "Single Objective",
        "algorithm": "BO",
        "max_evaluations": 5,
        "seed": 1,
        "workdir": str(tmp_path),
        "test_function": "",
        "variables": [
            {
                "Enable": "Y",
                "Name": "Q1",
                "Lower": "-1",
                "Upper": "1",
                "Initial": "0.1",
                "Group": "main",
            },
            {
                "Enable": "Y",
                "Name": "Q2",
                "Lower": "-2",
                "Upper": "2",
                "Initial": "0.2",
                "Group": "main",
            },
        ],
        "objectives": [
            {
                "Enable": "Y",
                "Name": "Transmission",
                "Direction": "maximize",
                "Weight": "1",
                "Samples": "1",
                "Math": "mean",
            }
        ],
        "constraints": [],
        "algorithm_params": [],
        "machine": {
            "ca_address": "",
            "restore_on_abort": True,
            "readback_check": True,
            "readback_tol": 1e-6,
            "set_interval": 0.5,
            "sample_interval": 0.1,
            "write_timeout": 2.0,
            "write_policy": "none",
            "objective_policies": [],
            "constraint_policies": [],
            "write_links": [],
            "mapping": [
                {"Role": "knob", "Name": "Q2", "PV Name": "TEST:Q2:SET", "Readback": "TEST:Q2:RB"},
                {"Role": "knob", "Name": "Q1", "PV Name": "TEST:Q1:SET", "Readback": "TEST:Q1:RB"},
                {"Role": "objective", "Name": "Transmission", "PV Name": "TEST:TRANS", "Readback": ""},
            ],
        },
    }


@pytest.fixture
def window(monkeypatch):
    monkeypatch.setenv("QT_QPA_PLATFORM", "offscreen")
    app = QApplication.instance() or QApplication(sys.argv)
    instance = MainWindow()
    yield instance
    instance.close()
    instance.deleteLater()
    app.sendPostedEvents(instance, QEvent.DeferredDelete)
    app.processEvents()


@pytest.mark.parametrize("policy", [
    {"order": "monitor", "axes": None},
    {"order": [], "axes": {}},
    {"order": "monitor", "axes": {"TEST:Q1:SET": []}},
])
def test_malformed_movement_settings_can_be_cleared(tmp_path, window, monkeypatch, policy):
    from gotacc.gui.views.movement_dialog import MovementDialog

    task = _online_task(tmp_path)
    task["machine"]["movement_policy"] = policy
    window._apply_task_payload(task, goto_builder=False)
    dialog = MovementDialog(task, window)
    warnings = []
    monkeypatch.setattr(QMessageBox, "warning", lambda *args: warnings.append(args[-1]))
    dialog.accept()
    assert warnings and dialog.result() != QDialog.Accepted
    dialog.mode.setCurrentIndex(0)
    dialog.accept()
    assert dialog.result() == QDialog.Accepted and dialog.policy is None


@pytest.mark.parametrize("mode,follower", [("fixed_distance", False), ("fixed_direction", True)])
def test_movement_renamed_setpoint_requires_review(tmp_path, window, mode, follower):
    from gotacc.gui.views.movement_dialog import MovementDialog

    task = _online_task(tmp_path)
    task["algorithm"] = "ConsMGGPO-SO"
    task["constraints"] = [dict(Enable="Y", Name="Limit", Upper="1", Math="mean")]
    machine = task["machine"]
    machine["mapping"].append({"Role": "constraint", "Name": "Limit", "PV Name": "TEST:LIMIT"})
    if follower:
        machine.update(write_policy="delta_link", readback_check=False, write_links=[
            {"Enabled": "Y", "Source Knob": "Q1", "Target Knob": "Q2", "Scale": "-2"}
        ])
    unchanged = dict(scale=2., max_step=.1, direction="up", deadband=.01)
    previous = dict(scale=3., max_step=.02, direction="down", deadband=.005)
    policy = {"order": mode, "axes": {"TEST:Q1:SET": unchanged, "TEST:Q2:SET": previous}}
    machine["movement_policy"] = copy.deepcopy(policy)
    assert TaskService.validate_task_data(task)[0]
    machine["mapping"][0]["PV Name"] = "TEST:NEW:SET"
    assert not TaskService.validate_task_data(task)[0]

    dialog = MovementDialog(task, window)
    changes = dialog.mapping_changes.toPlainText()
    assert "Added: TEST:NEW:SET" in changes and "Removed: TEST:Q2:SET" in changes
    assert "Max step = 0.02" in changes and "Direction = down" in changes
    assert "Scale = 3" in changes and "Deadband = 0.005" in changes
    assert "TEST:Q1:SET" not in changes
    assert dialog.table.item(1, 3).text() == ""
    assert dialog.table.cellWidget(1, 4).currentText() == "either"
    assert not dialog.save_button.isEnabled()
    dialog.accept()
    assert dialog.result() != QDialog.Accepted and dialog.policy == policy

    dialog.mapping_review.click()
    assert dialog.save_button.isEnabled()
    dialog.table.item(1, 3).setText("0.03")
    assert not dialog.save_button.isEnabled()
    dialog.mapping_review.click()
    dialog.table.cellWidget(1, 4).setCurrentText("up")
    assert not dialog.mapping_review.isChecked()
    dialog.mapping_review.click()
    dialog.save_button.click()
    assert dialog.result() == QDialog.Accepted
    assert machine["movement_policy"] == policy
    assert dialog.policy["axes"] == {
        "TEST:Q1:SET": unchanged,
        "TEST:NEW:SET": dict(scale=1., max_step=.03, direction="up", deadband=0.),
    }
    machine["movement_policy"] = dialog.policy
    assert TaskService.validate_task_data(task)[0]
    assert MovementDialog(task, window).mapping_review is None


@pytest.mark.parametrize("change", ["added", "removed"])
def test_movement_review_cancellation_and_off(tmp_path, window, change):
    from gotacc.gui.views.movement_dialog import MovementDialog

    task = _online_task(tmp_path)
    axes = {"TEST:Q1:SET": {"max_step": .1}}
    if change == "removed":
        axes.update({"TEST:Q2:SET": {}, "TEST:OLD:SET": {"max_step": .2}})
    task["machine"]["movement_policy"] = dict(order="monitor", axes=axes)
    original = copy.deepcopy(task)
    dialog = MovementDialog(task, window)
    assert not dialog.save_button.isEnabled()
    changes = dialog.mapping_changes.toPlainText()
    if change == "added":
        assert "Added: TEST:Q2:SET" in changes
    else:
        assert "Removed: TEST:OLD:SET" in changes and "Alert step = 0.2" in changes
    dialog.reject()
    assert task == original

    dialog = MovementDialog(task, window)
    dialog.mapping_review.click()
    dialog.mode.setCurrentIndex(0)
    assert dialog.save_button.isEnabled() and dialog.mapping_review.isHidden()
    dialog.mode.setCurrentIndex(1)
    assert not dialog.save_button.isEnabled()
    dialog.mode.setCurrentIndex(0)
    dialog.save_button.click()
    assert dialog.result() == QDialog.Accepted and dialog.policy is None


def test_movement_review_allows_explicit_blank_threshold(tmp_path, window, monkeypatch):
    from gotacc.gui.views.movement_dialog import MovementDialog

    task = _online_task(tmp_path)
    task["machine"]["movement_policy"] = {
        "order": "monitor",
        "axes": {"TEST:Q1:SET": {}, "TEST:OLD:SET": {"max_step": .02}},
    }
    dialog = MovementDialog(task, window)
    warnings = []
    monkeypatch.setattr(QMessageBox, "warning", lambda *args: warnings.append(args[-1]))
    dialog.table.item(1, 3).setText("invalid")
    dialog.mapping_review.click()
    dialog.save_button.click()
    assert warnings and dialog.result() != QDialog.Accepted
    dialog.table.item(1, 3).setText("")
    assert not dialog.save_button.isEnabled()
    dialog.mapping_review.click()
    dialog.save_button.click()
    assert dialog.result() == QDialog.Accepted
    assert "max_step" not in dialog.policy["axes"]["TEST:Q2:SET"]


def test_movement_reordering_rows_preserves_settings_without_review(tmp_path, window):
    from gotacc.gui.views.movement_dialog import MovementDialog

    task = _online_task(tmp_path)
    axes = {"TEST:Q1:SET": {"max_step": .1}, "TEST:Q2:SET": {"max_step": .2}}
    task["machine"]["movement_policy"] = dict(order="monitor", axes=axes)
    task["variables"].reverse()
    dialog = MovementDialog(task, window)
    assert dialog.mapping_review is None and dialog.save_button.isEnabled()
    assert dialog.names == ["TEST:Q2:SET", "TEST:Q1:SET"]
    dialog.save_button.click()
    assert dialog.result() == QDialog.Accepted
    assert [dialog.policy["axes"][name]["max_step"] for name in dialog.names] == [.2, .1]


def test_movement_dialog_from_standalone_gui_entry():
    # Start with a fresh import path, as when running src/gotacc/gui/main.py directly.
    src = Path(__file__).resolve().parents[1] / "src"
    env = dict(os.environ, QT_QPA_PLATFORM="offscreen")
    env["PYTHONPATH"] = os.pathsep.join([str(src), env.get("PYTHONPATH", "")])
    subprocess.run(
        [sys.executable, "-c", """
from main import MainWindow
from PyQt5.QtCore import QTimer
from PyQt5.QtWidgets import QApplication

app = QApplication([])
window = MainWindow()
opened = []

def close_dialog():
    dialog = app.activeModalWidget()
    opened.append(dialog.windowTitle())
    dialog.reject()

builder = window.task_builder_controller
builder.create_new_offline_task()
QTimer.singleShot(0, close_dialog)
window.offline_ui.pushButton_movement.click()
assert opened == ["Movement policy"]
builder.create_new_online_task()
window.machine_controller.edit_movement()
ui = window.machine_ui
assert ui.tabWidget_machine.currentWidget() is ui.tab_advancedMachine
assert ui.tabWidget_machineAdvanced.currentWidget() is ui.movement_editor
assert ui.movement_editor.mode.currentText() == "Off"
window.close()
"""],
        cwd=src / "gotacc" / "gui",
        env=env,
        check=True,
        timeout=30,
    )


def test_movement_editor_round_trip_and_frozen_identity(tmp_path, window, monkeypatch):
    task = _online_task(tmp_path)
    window._apply_task_payload(task, goto_builder=False)
    original = window.view_adapter.current_task()
    assert "movement_policy" not in original["machine"]

    monkeypatch.setattr(QMessageBox, "warning", lambda *a: pytest.fail(a[-1]))
    window.machine_controller.edit_movement()
    ui = window.machine_ui
    editor = ui.movement_editor
    assert ui.tabWidget_machineAdvanced.currentWidget() is editor
    assert editor.table.item(0, 0).text() == "TEST:Q1:SET"
    assert editor.table.item(1, 1).text() == "TEST:Q2:RB"
    editor.mode.setCurrentText("Monitor")
    editor.table.item(0, 3).setText("0.4")
    editor.table.cellWidget(1, 4).setCurrentText("down")
    assert "unapplied" in ui.label_machineSummary.text()
    assert not window.validate_task_silent()
    editor.save_button.click()
    assert "movement Monitor" in ui.label_machineSummary.text()
    assert not editor.dirty
    edited = window.view_adapter.current_task()
    cfg = TaskService.build_task_config(edited)
    policy = cfg.backend.kwargs["movement_policy"]
    valid, errors = TaskService.validate_task_data(edited)
    assert valid, errors
    assert policy["axes"]["TEST:Q1:SET"]["max_step"] == 0.4
    assert policy["axes"]["TEST:Q2:SET"]["direction"] == "down"
    assert TaskService.normalized_task_identity(edited) != TaskService.normalized_task_identity(original)
    window._apply_task_payload(edited, goto_builder=False)
    assert window.view_adapter.current_task()["machine"]["movement_policy"] == policy
    stale = copy.deepcopy(edited)
    stale["machine"]["movement_policy"]["axes"].pop("TEST:Q2:SET")
    assert not TaskService.validate_task_data(stale)[0]
    with pytest.raises(ValueError, match="must match"):
        TaskService.build_task_config(stale)
    window._apply_task_payload(original, goto_builder=False)
    assert "movement_policy" not in window.view_adapter.current_task()["machine"]
    assert editor.mode.currentText() == "Off"


def test_movement_editor_review_persists_across_mapping_and_readback_edits(tmp_path, window):
    task = _online_task(tmp_path)
    task["machine"]["movement_policy"] = {
        "order": "monitor", "axes": {"TEST:Q1:SET": {}, "TEST:Q2:SET": {"max_step": .02}},
    }
    window._apply_task_payload(task, goto_builder=False)
    ui = window.machine_ui
    editor = ui.movement_editor
    editor.table.item(0, 3).setText("0.5")
    ui.tableWidget_mapping.item(0, 2).setText("TEST:NEW:SET")
    assert "Alert step = 0.02" in editor.mapping_changes.toPlainText()
    assert editor.table.item(1, 3).text() == ""
    assert not editor.save_button.isEnabled()
    editor.mapping_review.click()
    ui.checkBox_readbackCheck.setChecked(False)
    assert editor.table.isColumnHidden(1)
    assert editor.table.item(0, 3).text() == "0.5"
    assert not editor.save_button.isEnabled()
    editor.mapping_review.click()
    editor.table.item(1, 3).setText("0.04")
    assert not editor.save_button.isEnabled()
    editor.save_button.click()
    assert ui.movement_policy == task["machine"]["movement_policy"]
    editor.mapping_review.click()
    editor.save_button.click()
    assert editor.mapping_review is None
    assert ui.movement_policy["axes"]["TEST:Q1:SET"]["max_step"] == .5
    assert ui.movement_policy["axes"]["TEST:NEW:SET"]["max_step"] == .04
    assert window.validate_task_silent()


def test_movement_editor_revert_invalid_and_block_unapplied_exports(tmp_path, window, monkeypatch):
    task = _online_task(tmp_path)
    window._apply_task_payload(task, goto_builder=False)
    editor = window.machine_ui.movement_editor
    warnings = []
    monkeypatch.setattr(QMessageBox, "warning", lambda *args: warnings.append(args[-1]))
    editor.mode.setCurrentText("Distance")
    editor.save_button.click()
    assert "ConsMGGPO" in warnings[-1]
    editor.mode.setCurrentText("Monitor")
    editor.table.item(0, 3).setText("invalid")
    editor.save_button.click()
    assert "numeric" in warnings[-1]
    window.task_builder_controller.save_project()
    window.task_builder_controller.export_config()
    assert all("Apply or revert" in text for text in warnings[-2:])
    editor.cancel_button.click()
    assert not editor.dirty and editor.mode.currentText() == "Off"
    assert editor.table.item(0, 3).text() == ""
    assert window.validate_task_silent()
    editor.mode.setCurrentText("Monitor")
    editor.save_button.click()
    editor.mode.setCurrentText("Off")
    editor.save_button.click()
    assert "movement_policy" not in window.view_adapter.current_task()["machine"]


def test_switch_pv_library_preserves_mapping_until_selection_confirmed(tmp_path, window, monkeypatch):
    window.task_builder_controller.create_new_online_task()
    ui = window.machine_ui
    first = tmp_path / "first.json"
    second = tmp_path / "second.json"
    first.write_text('{"knobs": [{"name": "Q1", "pv_name": "A:Q1"}]}')
    second.write_text('{"knobs": [{"name": "Q1", "pv_name": "B:Q1"}]}')
    paths = iter([str(first), "", str(tmp_path / "missing.json"), str(second)])
    monkeypatch.setattr(QFileDialog, "getOpenFileName", lambda *_: (next(paths), ""))
    errors = []
    monkeypatch.setattr(QMessageBox, "critical", lambda *args: errors.append(args[-1]))
    selections = []
    answers = iter([QDialog.Accepted, QDialog.Rejected, QDialog.Accepted, QDialog.Rejected])

    def handle_selector(dialog):
        selections.append([entry.pv_name for entry in dialog.selected_entries("knob")])
        answer = next(answers)
        if answer == QDialog.Accepted:
            dialog._tables["knob"].selectRow(0)
        return answer

    monkeypatch.setattr(PVMappingSelectorDialog, "exec_", handle_selector)
    ui.pushButton_selectPvs.click()
    original = TaskService.table_to_records(ui.tableWidget_mapping)
    assert original[0]["PV Name"] == "A:Q1"
    assert not ui.pushButton_loadPvLibrary.isHidden()
    assert ui.pushButton_loadPvLibrary.text() == "Change Library…"

    ui.pushButton_loadPvLibrary.click()  # Cancel the file chooser.
    assert not errors
    assert first.name in ui.label_pvLibrarySummary.toolTip()
    ui.pushButton_loadPvLibrary.click()  # Failed load.
    assert len(errors) == 1
    assert first.name in ui.label_pvLibrarySummary.toolTip()
    ui.pushButton_loadPvLibrary.click()
    assert second.name in ui.label_pvLibrarySummary.toolTip()
    assert TaskService.table_to_records(ui.tableWidget_mapping) == original

    ui.pushButton_selectPvs.click()
    assert selections[-1] == []  # Same display name, different PV.
    assert TaskService.table_to_records(ui.tableWidget_mapping) == original
    ui.pushButton_selectPvs.click()
    assert TaskService.table_to_records(ui.tableWidget_mapping)[0]["PV Name"] == "B:Q1"
    assert window.task_ui.tableWidget_variables.rowCount() == 0
    ui.pushButton_selectPvs.click()
    assert selections[-1] == ["B:Q1"]


def test_mapping_master_detail_displays_library_signal_as_read_only(tmp_path, window):
    task = _online_task(tmp_path)
    window._apply_task_payload(task, goto_builder=False)
    table = window.machine_ui.tableWidget_mapping
    table.setCurrentCell(2, 1)

    assert window.machine_ui.label_mappingDetailTitle.text() == "Objective · Transmission"
    assert window.machine_ui.lineEdit_mappingDetailPv.text() == "TEST:TRANS"
    assert window.machine_ui.pushButton_manageMappingPolicies.text() == "Add Policy"
    assert not window.machine_ui.comboBox_mappingDetailRole.isEnabled()
    assert all(
        editor.isReadOnly()
        for editor in (
            window.machine_ui.lineEdit_mappingDetailName,
            window.machine_ui.lineEdit_mappingDetailPv,
            window.machine_ui.lineEdit_mappingDetailReadback,
            window.machine_ui.lineEdit_mappingDetailGroup,
            window.machine_ui.lineEdit_mappingDetailNote,
        )
    )
    assert "PV library" in window.machine_ui.label_mappingDetailSubtitle.text()
    assert "Synced To Task" in window.machine_ui.label_pvLibrarySummary.text()
    assert not window.machine_ui.pushButton_applySelectedPvLibrary.isEnabled()


def test_new_tasks_use_mode_specific_defaults_without_mode_switch_data_loss(window):
    controller = window.task_builder_controller
    window.machine_ui.doubleSpinBox_setInterval.setValue(0.75)
    window.machine_ui.doubleSpinBox_sampleInterval.setValue(0.125)

    controller.create_new_online_task()

    assert window.task_ui.tableWidget_variables.rowCount() == 0
    assert window.task_ui.tableWidget_objectives.rowCount() == 0
    assert window.task_ui.tableWidget_constraints.rowCount() == 0
    assert window.machine_ui.tableWidget_mapping.rowCount() == 0
    assert window.machine_ui.tableWidget_writeLinks.rowCount() == 0
    assert window.machine_ui.doubleSpinBox_setInterval.value() == 0.75
    assert window.machine_ui.doubleSpinBox_sampleInterval.value() == 0.125
    assert not window.task_ui.label_variablesEmptyState.isHidden()
    assert "PV Mapping" in window.task_ui.label_variablesEmptyState.text()

    controller.create_new_offline_task()

    variables = TaskService.table_to_records(window.task_ui.tableWidget_variables)
    objectives = TaskService.table_to_records(window.task_ui.tableWidget_objectives)
    assert [row["Name"] for row in variables] == ["x0", "x1"]
    assert all(row["Lower"] == "-2.0" and row["Upper"] == "2.0" for row in variables)
    assert [row["Name"] for row in objectives] == ["rosenbrock"]
    assert window.task_ui.tableWidget_constraints.rowCount() == 0
    assert window.machine_ui.tableWidget_mapping.rowCount() == 0
    assert window.machine_ui.doubleSpinBox_setInterval.value() == 0.75
    assert window.machine_ui.doubleSpinBox_sampleInterval.value() == 0.125
    assert "constrained benchmarks" in window.task_ui.label_constraintsEmptyState.text()
    config = TaskService.build_task_config(window._current_task())
    assert config.backend.type == "offline"

    window.task_ui.comboBox_mode.setCurrentText("Online EPICS")
    QApplication.processEvents()
    assert [
        row["Name"]
        for row in TaskService.table_to_records(window.task_ui.tableWidget_variables)
    ] == ["x0", "x1"]
    assert [
        row["Name"]
        for row in TaskService.table_to_records(window.task_ui.tableWidget_objectives)
    ] == ["rosenbrock"]


def test_empty_task_tables_can_add_and_remove_real_rows(window):
    controller = window.task_builder_controller
    controller.create_new_online_task()

    for field in ("Variable", "Objective", "Constraint"):
        assert getattr(window.task_ui, f"pushButton_add{field}Row").isHidden()
        assert not getattr(window.task_ui, f"pushButton_remove{field}Rows").isEnabled()
    assert "manually" not in window.task_ui.label_variablesEmptyState.text()

    window.task_ui.comboBox_mode.setCurrentText("Offline")
    QApplication.processEvents()
    for field in ("Variable", "Objective", "Constraint"):
        assert not getattr(window.task_ui, f"pushButton_add{field}Row").isHidden()

    controller.add_task_table_row("constraints")
    rows = TaskService.table_to_records(window.task_ui.tableWidget_constraints)
    assert rows[0] == {
        "Enable": "Y",
        "Name": "constraint_1",
        "Lower": "",
        "Upper": "",
        "Math": "mean",
    }
    assert window.task_ui.label_constraintsEmptyState.isHidden()

    controller.remove_selected_task_rows("constraints")
    assert window.task_ui.tableWidget_constraints.rowCount() == 0
    assert not window.task_ui.label_constraintsEmptyState.isHidden()
    assert not window.task_ui.pushButton_removeConstraintRows.isEnabled()


def test_mapping_sync_preserves_parameters_by_name_and_can_undo(
    tmp_path, window, monkeypatch
):
    task = _online_task(tmp_path)
    task["variables"].append(
        {
            "Enable": "N",
            "Name": "Legacy",
            "Lower": "-5",
            "Upper": "5",
            "Initial": "0",
            "Group": "main",
        }
    )
    task["machine"]["mapping"].insert(
        2,
        {"Role": "knob", "Name": "Q3", "PV Name": "TEST:Q3:SET", "Readback": "TEST:Q3:RB"},
    )
    window._apply_task_payload(task, goto_builder=False)
    window.go_to_page(window.PAGE_MACHINE)
    monkeypatch.setattr(QMessageBox, "question", lambda *_args, **_kwargs: QMessageBox.Yes)

    assert "Selection Changed · Sync Needed" in (
        window.machine_ui.label_pvLibrarySummary.text()
    )
    assert window.machine_ui.pushButton_applySelectedPvLibrary.isEnabled()

    window.machine_controller.apply_selected_pv_library_entries()

    rows = TaskService.table_to_records(window.task_ui.tableWidget_variables)
    assert [row["Name"] for row in rows] == ["Q2", "Q1", "Q3"]
    assert rows[0]["Lower"] == "-2"
    assert rows[0]["Initial"] == "0.2"
    assert rows[1]["Lower"] == "-1"
    assert rows[1]["Initial"] == "0.1"
    assert rows[2]["Enable"] == "Y"
    assert rows[2]["Lower"] == ""
    assert rows[2]["Upper"] == ""
    assert rows[2]["Initial"] == ""
    assert "Synced · 1 Knob Needs Setup" in (
        window.machine_ui.label_pvLibrarySummary.text()
    )
    assert not window.machine_ui.pushButton_applySelectedPvLibrary.isEnabled()
    assert window.machine_ui.pushButton_undoMappingSync.isEnabled()
    assert window.ui.tabWidget_configure.currentIndex() == window.CONFIGURE_TAB_TASK_BUILDER
    assert window.task_ui.tabWidget_tables.currentIndex() == 0
    assert window.task_ui.tableWidget_variables.currentRow() == 2

    window.machine_controller.undo_last_mapping_sync()

    restored = TaskService.table_to_records(window.task_ui.tableWidget_variables)
    assert [row["Name"] for row in restored] == ["Q1", "Q2", "Legacy"]
    assert not window.machine_ui.pushButton_undoMappingSync.isEnabled()


def test_automatic_epics_preflight_covers_current_contract_and_becomes_stale(
    tmp_path,
    window,
    monkeypatch,
):
    task = _online_task(tmp_path)
    window._apply_task_payload(task, goto_builder=False)
    window.go_to_page(window.PAGE_MACHINE)
    monkeypatch.setattr(QMessageBox, "question", lambda *_args, **_kwargs: QMessageBox.Yes)
    window.machine_controller.apply_selected_pv_library_entries()
    assert window.ui.tabWidget_configure.currentIndex() == window.CONFIGURE_TAB_MACHINE
    assert window.machine_ui.pushButton_test.isHidden()
    reads = []

    def fake_caget(pvname, *, timeout):
        reads.append((pvname, timeout))
        return 1.0

    monkeypatch.setattr(window.machine_controller, "_prepare_epics_caget", lambda: fake_caget)

    expected_pvs = {
        "TEST:Q1:SET",
        "TEST:Q1:RB",
        "TEST:Q2:SET",
        "TEST:Q2:RB",
        "TEST:TRANS",
    }
    current = window._current_task()
    assert window.machine_controller.ensure_machine_ready_for_online(current)
    assert {pv for pv, _timeout in reads} == expected_pvs
    assert window.machine_ui.label_statusValue.text() == "Passed"

    reads.clear()
    offline = copy.deepcopy(current)
    offline["mode"] = "Offline"
    assert window.machine_controller.ensure_machine_ready_for_online(offline)
    assert reads == []

    assert window.machine_controller.ensure_machine_ready_for_online(current)
    assert {pv for pv, _timeout in reads} == expected_pvs

    window.task_ui.comboBox_algorithm.setCurrentText("TuRBO")
    QApplication.processEvents()

    reads.clear()
    assert window.machine_ui.label_statusValue.text() == "Passed"
    assert window.state.machine_check_identity
    assert window.machine_controller.ensure_machine_ready_for_online(window._current_task())
    assert {pv for pv, _timeout in reads} == expected_pvs

    non_connection_change = copy.deepcopy(current)
    non_connection_change["mode"] = "Offline"
    non_connection_change["algorithm"] = "TuRBO"
    non_connection_change["variables"][0]["Name"] = "Renamed Q1"
    non_connection_change["objectives"][0]["Name"] = "Renamed Transmission"
    non_connection_change["machine"]["mapping"][0]["Name"] = "Renamed Q2"
    non_connection_change["machine"]["write_policy"] = "pvlink"
    non_connection_change["machine"]["readback_check"] = False
    non_connection_change["machine"]["write_links"] = [
        {"Enabled": "Y", "Source Index": "1", "Target PV": ""}
    ]
    assert (
        window.machine_controller.machine_check_identity(non_connection_change)
        == window.state.machine_check_identity
    )

    for connection_change in (
        {**current, "machine": {**current["machine"], "ca_address": "10.0.0.2"}},
        {
            **current,
            "machine": {
                **current["machine"],
                "mapping": [
                    {**current["machine"]["mapping"][0], "Readback": "TEST:Q2:RB:NEW"},
                    *current["machine"]["mapping"][1:],
                ],
            },
        },
        {
            **current,
            "machine": {
                **current["machine"],
                "write_links": [
                    {"Enabled": "Y", "Source Index": "0", "Target PV": "TEST:FOLLOW"}
                ],
            },
        },
    ):
        assert (
            window.machine_controller.machine_check_identity(connection_change)
            != window.state.machine_check_identity
        )

    window.machine_ui.tableWidget_mapping.item(0, 2).setText("TEST:Q2:NEW")
    QApplication.processEvents()

    assert window.machine_ui.label_statusValue.text() == "Stale"
    assert window.state.last_test_read_status == "Stale"
    assert not window.state.machine_check_identity
    monkeypatch.setattr(
        window.machine_controller,
        "_prepare_epics_caget",
        lambda: lambda _pvname, **_kwargs: None,
    )
    assert not window.machine_controller.ensure_machine_ready_for_online(window._current_task())
    assert window.machine_ui.label_statusValue.text() == "Failed"
    assert "returned None" in window.state.last_test_read_detail

    window.machine_ui.tableWidget_mapping.setRowCount(0)
    window.machine_ui.tableWidget_writeLinks.setRowCount(0)
    window.machine_controller.refresh_machine_summary()
    assert window.machine_ui.pushButton_test.isHidden()



def test_objective_display_labels_include_online_aggregation(tmp_path, window):
    task = _online_task(tmp_path)
    task["objectives"][0]["Samples"] = "5"
    task["objectives"][0]["Weight"] = "2.5"

    assert window.results_controller.objective_labels(1, task=task) == [
        "Transmission [mean] ↑ · w=2.5"
    ]
    assert (
        window.results_controller.format_objective_values([0.9821], task=task)
        == "Transmission [mean] ↑ · w=2.5 = 0.9821"
    )
    tooltip = window.results_controller.objective_sampling_tooltip(1, task=task)
    assert "mean over 5 sample(s)" in tooltip
    assert "optimizer score = +1 × 2.5 × aggregated objective" in tooltip

    assert window.run_ui.tableWidget_recent.horizontalHeaderItem(4).text() == "Optimizer Score"
    assert window.ui.tableWidget_history.horizontalHeaderItem(2).text() == "Optimizer Score"
    assert window.run_ui.groupBox_table.title() == "Evaluation History · Optimizer Scores"

    window.state.latest_task_snapshot = copy.deepcopy(task)
    window.state.objective_dim = 1
    window.state.objective_history = [0.9, 0.9821]
    window.state.best_history = [0.9, 0.9821]
    window.results_controller.draw_objective_plot(
        window.obj_canvas, title="Objective History"
    )
    axis = window.obj_canvas.figure.axes[0]
    assert axis.get_ylabel() == "Optimizer Score · Transmission [mean] ↑ · w=2.5"
    assert axis.get_title() == "Transmission [mean] ↑ · w=2.5 · Optimizer Score History"
    window.runtime_status_controller.update_runtime_labels()
    assert (
        window.run_ui.label_bestTitle.text()
        == "Best Feasible Optimizer Score · Transmission [mean] ↑ · w=2.5"
    )
    assert "mean over 5 sample(s)" in window.run_ui.label_bestTitle.toolTip()

    task["objectives"][0]["Math"] = "std"
    task["objectives"][0]["Direction"] = "minimize"
    assert window.results_controller.objective_labels(1, task=task) == [
        "Transmission [std] ↓ · w=2.5"
    ]
    tooltip = window.results_controller.objective_sampling_tooltip(1, task=task)
    assert "population standard deviation (ddof=0)" in tooltip
    assert "optimizer score = -1 × 2.5 × aggregated objective" in tooltip

    offline_task = copy.deepcopy(task)
    offline_task["mode"] = "Offline"
    assert window.results_controller.objective_labels(1, task=offline_task) == [
        "Transmission ↓ · w=2.5"
    ]
    offline_tooltip = window.results_controller.objective_sampling_tooltip(
        1, task=offline_task
    )
    assert "configured weight=2.5" in offline_tooltip
    assert "weight is not applied by the offline backend" in offline_tooltip


def test_reference_point_field_marks_optimizer_space_and_shows_conversion(tmp_path, window):
    from gotacc.gui.views.tool_dialogs import AlgorithmDetailDialog

    task = _online_task(tmp_path)
    task["objective_type"] = "Multi Objective"
    task["algorithm"] = "MOBO"
    task["objectives"] = [
        {
            **task["objectives"][0],
            "Direction": "minimize",
            "Weight": "2",
        },
        {
            "Enable": "Y",
            "Name": "BPM Sum",
            "Direction": "maximize",
            "Weight": "0.5",
            "Samples": "1",
            "Math": "mean",
        },
    ]
    task["machine"]["mapping"].append(
        {
            "Role": "objective",
            "Name": "BPM Sum",
            "PV Name": "TEST:BPM:SUM",
            "Readback": "",
        }
    )
    window.task_builder_controller.apply_task_payload(task, goto_builder=False)

    algorithm, specs = window.task_builder_controller._recommended_param_specs(
        "MOBO", window.task_builder_controller.dynamic_table_records()
    )
    specs = window.task_builder_controller._algorithm_detail_specs_with_context(specs)
    dialog = AlgorithmDetailDialog(algorithm=algorithm, specs=specs, records=[])

    assert dialog._labels["ref_point"].text() == "Optimizer-space Reference Point"
    tooltip = dialog._editors["ref_point"][0].toolTip()
    assert "Values are passed directly" in tooltip
    assert "Transmission ↓ · w=2: r_optimizer[0] = -1 × 2 × r_physical[0]" in tooltip
    assert "BPM Sum ↑ · w=0.5: r_optimizer[1] = +1 × 0.5 × r_physical[1]" in tooltip
    assert dialog._labels["ref_point"].toolTip() == tooltip
    dialog.deleteLater()

    window.task_ui.comboBox_mode.setCurrentText("Offline")
    offline_tooltip = window.task_builder_controller._reference_point_optimizer_space_note()
    assert "r_optimizer[0] = -1 × r_physical[0]" in offline_tooltip
    assert "configured w=2 is not applied offline" in offline_tooltip


def test_online_std_objective_requires_multiple_samples(tmp_path):
    task = _online_task(tmp_path)
    task["objectives"][0]["Math"] = "std"
    task["objectives"][0]["Samples"] = "1"

    valid, errors = TaskService.validate_task_data(task)

    assert not valid
    assert "Objective row 1 uses std and requires Samples >= 2." in errors

    task["objectives"][0]["Samples"] = "2"
    _valid, errors = TaskService.validate_task_data(task)
    assert "Objective row 1 uses std and requires Samples >= 2." not in errors


@pytest.mark.parametrize("synced", [True, False])
def test_pv_check_does_not_require_optimizer_setup(tmp_path, window, monkeypatch, synced):
    task = _online_task(tmp_path)
    for row in task["variables"]:
        row.update(Lower="", Upper="", Initial="")
    if not synced:
        task["variables"] = []
        task["objectives"] = []
    task["machine"]["mapping"].append(
        {"Role": "constraint", "Name": "guard", "PV Name": "TEST:GUARD"}
    )
    task["machine"]["write_links"] = [
        {"Enabled": "Y", "Source Index": "", "Target PV": "TEST:LINK"},
        {"Enabled": "N", "Source Index": "0", "Target PV": "TEST:DISABLED"},
        {"Enabled": "Y", "Source Index": "0", "Target PV": "TEST:Q1:SET"},
    ]
    window._apply_task_payload(task, goto_builder=False)
    reads = []

    def fake_caget(pvname, *, timeout):
        reads.append(pvname)
        return 1.0

    monkeypatch.setattr(window.machine_controller, "_prepare_epics_caget", lambda: fake_caget)
    assert window.machine_controller.check_machine_pv(show_dialog=False)
    assert set(reads) == {
        "TEST:Q1:SET", "TEST:Q1:RB", "TEST:Q2:SET", "TEST:Q2:RB",
        "TEST:TRANS", "TEST:GUARD", "TEST:LINK",
    }
    assert len(reads) == len(set(reads))
    valid, errors = TaskService.validate_task_data(window._current_task())
    assert not valid
    assert errors

    monkeypatch.setattr(
        window.machine_controller, "_prepare_epics_caget",
        lambda: lambda pvname, **kwargs: None,
    )
    assert not window.machine_controller.check_machine_pv(show_dialog=False)
    assert "returned None" in window.state.last_test_read_detail
    assert not window.state.machine_check_identity


def test_online_validation_rejects_mapping_ambiguity(tmp_path):
    task = _online_task(tmp_path)
    task["machine"]["mapping"][1]["PV Name"] = "TEST:Q2:SET"
    task["variables"].append(dict(task["variables"][0]))

    ok, errors = TaskService.validate_task_data(task)

    assert not ok
    assert any("Duplicate enabled variable name" in error for error in errors)
    assert any("share Setpoint PV" in error for error in errors)


def test_mapping_policy_status_stays_compact_and_reports_task_setup(window):
    window.task_ui.comboBox_mode.setCurrentText("Online EPICS")
    window.task_builder_controller.fill_table_from_records(
        window.task_ui.tableWidget_constraints,
        [
            {
                "Enable": "Y",
                "Name": "orbit_x",
                "Lower": "",
                "Upper": "",
                "Math": "mean",
            }
        ],
    )
    window.task_builder_controller.fill_table_from_records(
        window.machine_ui.tableWidget_mapping,
        [
            {
                "Role": "constraint",
                "Name": "orbit_x",
                "PV Name": "TEST:BPM:X",
            }
        ],
    )
    spec = POLICY_REGISTRY.expand_preset("constraint", "bpm_guard")
    kwargs = spec["kwargs"]
    kwargs["target"] = "orbit_x"
    window.machine_ui.policy_bindings = [
        {
            "kind": "constraint",
            "target": "orbit_x",
            "enabled": True,
            "preset": "bpm_guard",
            "policy": {"name": spec["name"], "kwargs": kwargs},
        }
    ]

    window._refresh_mapping_policy_widgets()
    window.machine_controller.update_pv_library_summary()
    window.machine_ui.tableWidget_mapping.setCurrentCell(0, 1)
    QApplication.processEvents()

    policy_cell = window.machine_ui.tableWidget_mapping.item(0, 6)
    assert policy_cell.text() == "BPM Zero Guard · Issue"
    assert "requires Lower or Upper" in policy_cell.toolTip()
    assert "BPM Zero Guard · Issue" in window.machine_ui.label_mappingPolicySummary.text()
    assert "1 Issue" in window.machine_ui.label_pvLibrarySummary.text()
    assert not window.machine_ui.pushButton_applySelectedPvLibrary.isEnabled()

    window.task_ui.tableWidget_constraints.item(0, 3).setText("1.0")
    window._refresh_mapping_policy_widgets()
    window.machine_controller.update_pv_library_summary()

    assert window.machine_ui.tableWidget_mapping.item(0, 6).text() == (
        "BPM Zero Guard · Ready"
    )
    assert "Synced To Task" in window.machine_ui.label_pvLibrarySummary.text()
    assert not window.machine_ui.pushButton_applySelectedPvLibrary.isEnabled()


def test_quick_add_opens_advanced_editor_only_for_custom_rule(window, monkeypatch):
    import gotacc.gui.views.main_window as main_window_module

    window.task_builder_controller.fill_table_from_records(
        window.machine_ui.tableWidget_mapping,
        [
            {
                "Role": "objective",
                "Name": "beam_signal",
                "PV Name": "TEST:BEAM",
            }
        ],
    )
    window._refresh_mapping_policy_widgets()
    editor_calls = []
    manager_calls = []
    monkeypatch.setattr(
        main_window_module.PolicyTemplatePickerDialog,
        "exec_",
        lambda _dialog: QDialog.Accepted,
    )
    monkeypatch.setattr(
        main_window_module.PolicyTemplatePickerDialog,
        "selected_template",
        lambda _dialog: {
            "id": "custom",
            "name": "Custom Policy",
            "policy": None,
            "custom_rule": True,
        },
    )
    monkeypatch.setattr(
        main_window_module.SampleGuardRuleEditorDialog,
        "exec_",
        lambda _dialog: editor_calls.append(True) or QDialog.Accepted,
    )
    monkeypatch.setattr(
        main_window_module.MappingPolicyManagerDialog,
        "exec_",
        lambda _dialog: manager_calls.append(True) or QDialog.Rejected,
    )

    window._manage_mapping_policies(0)

    assert editor_calls == [True]
    assert manager_calls == []
    assert len(window.machine_ui.policy_bindings) == 1
    assert window.machine_ui.policy_bindings[0]["preset"] == "custom"
    assert window.machine_ui.policy_bindings[0]["target"] == "beam_signal"


def test_template_binding_requires_explicit_customize_before_edit(
    tmp_path, window, monkeypatch
):
    import gotacc.gui.views.main_window as main_window_module

    task = _online_task(tmp_path)
    spec = POLICY_REGISTRY.expand_preset("objective", "fel_energy_guard")
    spec["kwargs"]["target"] = "Transmission"
    task["machine"]["policy_bindings"] = [
        {
            "kind": "objective",
            "target": "Transmission",
            "enabled": True,
            "preset": "fel_energy_guard",
            "policy": spec,
        }
    ]
    window._apply_task_payload(task, goto_builder=False)

    calls = []
    responses = iter([QDialog.Accepted, QDialog.Rejected])

    def inspect_then_cancel(dialog):
        calls.append(dialog.read_only)
        return next(responses)

    monkeypatch.setattr(
        main_window_module.SampleGuardRuleEditorDialog,
        "exec_",
        inspect_then_cancel,
    )
    assert not window._edit_policy_rule_row("objective", 0)
    assert calls == [True, False]
    assert window.machine_ui.policy_bindings[0]["preset"] == "fel_energy_guard"

    calls.clear()
    monkeypatch.setattr(
        main_window_module.SampleGuardRuleEditorDialog,
        "exec_",
        lambda dialog: calls.append(dialog.read_only) or QDialog.Accepted,
    )
    assert window._edit_policy_rule_row("objective", 0)
    assert calls == [True, False]
    assert window.machine_ui.policy_bindings[0]["preset"] == "custom"
    assert window.machine_ui.policy_bindings[0]["policy"]["kwargs"]["target"] == (
        "Transmission"
    )


def test_policy_manager_reorders_existing_bindings_without_new_config_fields(
    tmp_path, window, monkeypatch
):
    import gotacc.gui.views.main_window as main_window_module

    task = _online_task(tmp_path)
    first = POLICY_REGISTRY.expand_preset("objective", "fel_energy_guard")
    second = POLICY_REGISTRY.expand_preset("objective", "zero_guard")
    for spec in (first, second):
        spec["kwargs"]["target"] = "Transmission"
    task["machine"]["policy_bindings"] = [
        {
            "kind": "objective",
            "target": "Transmission",
            "enabled": True,
            "preset": "fel_energy_guard",
            "policy": first,
        },
        {
            "kind": "objective",
            "target": "Transmission",
            "enabled": True,
            "preset": "zero_guard",
            "policy": second,
        },
    ]
    window._apply_task_payload(task, goto_builder=False)

    calls = []

    def move_first_down_then_close(dialog):
        calls.append(True)
        if len(calls) == 1:
            dialog._request = ("move_down", 0)
            return QDialog.Accepted
        return QDialog.Rejected

    monkeypatch.setattr(
        main_window_module.MappingPolicyManagerDialog,
        "exec_",
        move_first_down_then_close,
    )
    window._manage_mapping_policies(2)

    assert [
        binding["preset"] for binding in window.machine_ui.policy_bindings
    ] == ["zero_guard", "fel_energy_guard"]
    assert all("order" not in binding for binding in window.machine_ui.policy_bindings)


def test_legacy_policy_rows_migrate_to_canonical_machine_bindings(tmp_path, window):
    task = _online_task(tmp_path)
    task["machine"]["objective_policies"] = [
        {
            "Enabled": "True",
            "Policy Name": "fel_energy_guard",
            "Kwargs JSON": (
                '{"target_col": 0, "large_threshold": 2500.0, '
                '"change_threshold": 0.0002}'
            ),
        }
    ]

    window._apply_task_payload(task, goto_builder=False)

    assert len(window.machine_ui.policy_bindings) == 1
    binding = window.machine_ui.policy_bindings[0]
    assert binding["kind"] == "objective"
    assert binding["target"] == "Transmission"
    assert binding["preset"] == "fel_energy_guard"
    assert binding["policy"]["name"] == "sample_guard"
    assert binding["policy"]["kwargs"]["conditions"][0]["value"] == 2500.0
    assert binding["policy"]["kwargs"]["conditions"][1]["value"] == 0.0002

    serialized_machine = window._current_task()["machine"]
    assert serialized_machine["policy_bindings"] == window.machine_ui.policy_bindings
    assert "objective_policies" not in serialized_machine
    assert "constraint_policies" not in serialized_machine


def test_machine_custom_policy_preset_can_be_saved_renamed_and_deleted(
    tmp_path, window, monkeypatch
):
    import gotacc.gui.views.main_window as main_window_module

    task = _online_task(tmp_path)
    spec = POLICY_REGISTRY.expand_preset("objective", "fel_energy_guard")
    spec["kwargs"]["target"] = "Transmission"
    task["machine"]["policy_bindings"] = [
        {
            "kind": "objective",
            "target": "Transmission",
            "enabled": True,
            "preset": "custom",
            "policy": spec,
        }
    ]
    window._apply_task_payload(task, goto_builder=False)
    monkeypatch.setattr(
        main_window_module.QInputDialog,
        "getText",
        lambda *_args, **_kwargs: ("Transmission Quality", True),
    )

    window._save_policy_binding_as_preset("objective", 0)

    assert len(window.machine_ui.policy_presets) == 1
    preset = window.machine_ui.policy_presets[0]
    assert preset["id"] == "custom_transmission_quality"
    assert preset["policy"]["kwargs"]["target"] is None
    assert window.machine_ui.policy_bindings[0]["preset"] == preset["id"]
    assert window.machine_ui.tableWidget_policyPresets.rowCount() == 4
    assert window.machine_ui.tableWidget_policyPresets.item(3, 2).text() == "Machine"

    serialized_machine = window._current_task()["machine"]
    assert serialized_machine["policy_presets"] == [preset]
    assert serialized_machine["policy_bindings"][0]["preset"] == preset["id"]
    saved_task = window._current_task()
    window._apply_task_payload(saved_task, goto_builder=False)
    assert window.machine_ui.policy_presets[0]["id"] == preset["id"]
    assert window.machine_ui.policy_bindings[0]["preset"] == preset["id"]
    preset = window.machine_ui.policy_presets[0]

    monkeypatch.setattr(
        main_window_module.QInputDialog,
        "getText",
        lambda *_args, **_kwargs: ("Transmission Stable", True),
    )
    window._rename_custom_policy_preset(preset["id"])
    assert preset["name"] == "Transmission Stable"
    assert window.machine_ui.policy_bindings[0]["preset"] == preset["id"]

    monkeypatch.setattr(
        main_window_module.QMessageBox,
        "question",
        lambda *_args, **_kwargs: main_window_module.QMessageBox.Yes,
    )
    window._delete_custom_policy_preset(preset["id"])
    assert window.machine_ui.policy_presets == []
    assert window.machine_ui.policy_bindings[0]["preset"] == "custom"


def test_bounds_tool_previews_exact_plan_before_apply(tmp_path, window, monkeypatch):
    window._apply_task_payload(_online_task(tmp_path), goto_builder=False)
    controller = window.task_builder_controller
    dialog = BoundsToolsDialog(window)
    controller._bounds_dialog = dialog
    source_reads = []
    try:
        ui = dialog.ui
        ui.comboBox_boundsSource.setCurrentText("Initial values")
        ui.comboBox_boundsMode.setCurrentText("± absolute delta")
        ui.doubleSpinBox_boundsPrimary.setValue(0.5)
        ui.checkBox_boundsUpdateInitial.setChecked(True)
        controller.update_bounds_tool_controls()
        monkeypatch.setattr(
            controller,
            "_resolve_bounds_source_values",
            lambda _task, rows: source_reads.append(len(rows)) or [1.0, 2.0],
        )

        controller.preview_bounds_tool()

        assert source_reads == [2]
        assert ui.tableWidget_boundsPreview.rowCount() == 2
        assert ui.tableWidget_boundsPreview.item(0, 0).text() == "Q1"
        assert ui.tableWidget_boundsPreview.item(0, 1).text() == "1"
        assert ui.tableWidget_boundsPreview.item(0, 2).text() == "0.5"
        assert ui.tableWidget_boundsPreview.item(0, 3).text() == "1.5"
        assert ui.tableWidget_boundsPreview.item(0, 4).text() == "1"
        assert ui.pushButton_applyBounds.isEnabled()
        assert ui.pushButton_applyBounds.property("primary") is True

        controller.apply_bounds_tool()

        assert source_reads == [2]
        variables = TaskService.table_to_records(window.task_ui.tableWidget_variables)
        assert variables[0]["Lower"] == "0.5"
        assert variables[0]["Upper"] == "1.5"
        assert variables[0]["Initial"] == "1"
        assert variables[1]["Lower"] == "1.5"
        assert variables[1]["Upper"] == "2.5"
        assert variables[1]["Initial"] == "2"
        assert not ui.pushButton_applyBounds.isEnabled()

        ui.doubleSpinBox_boundsPrimary.setValue(0.75)
        controller._on_bounds_tool_settings_changed()
        assert ui.tableWidget_boundsPreview.rowCount() == 0
        assert not controller._bounds_preview_plan

        ui.comboBox_boundsMode.setCurrentText("Fixed lower / upper")
        ui.checkBox_boundsUpdateInitial.setChecked(False)
        controller.update_bounds_tool_controls()
        ui.doubleSpinBox_boundsPrimary.setValue(-3.0)
        ui.doubleSpinBox_boundsSecondary.setValue(3.0)
        assert not ui.comboBox_boundsSource.isEnabled()
        monkeypatch.setattr(
            controller,
            "_resolve_bounds_source_values",
            lambda *_args: pytest.fail("Fixed bounds should not read a source"),
        )
        controller.preview_bounds_tool()
        assert ui.tableWidget_boundsPreview.item(0, 1).text() == "Not used"
        assert ui.tableWidget_boundsPreview.item(0, 2).text() == "-3"
        assert ui.tableWidget_boundsPreview.item(0, 3).text() == "3"
    finally:
        controller._bounds_dialog = None
        dialog.close()


def test_delta_link_editors_select_mapped_knobs_and_resolve_pvs(tmp_path, window):
    task = _online_task(tmp_path)
    task["machine"]["write_policy"] = "delta_link"
    task["machine"]["write_links"] = [
        {
            "Source Knob": "Q1",
            "Target Knob": "Q2",
            "Scale": "1.0",
            "Readback Tol": "",
            "Enabled": "True",
        }
    ]

    window._apply_task_payload(task, goto_builder=False)
    table = window.machine_ui.tableWidget_writeLinks
    headers = window.task_builder_controller.table_headers(table)
    source_col = headers.index("Source Knob")
    target_col = headers.index("Target Knob")
    source_combo = table.cellWidget(0, source_col)
    target_combo = table.cellWidget(0, target_col)

    assert source_combo.currentText() == "Q1"
    assert target_combo.currentText() == "Q2"
    assert {source_combo.itemText(i) for i in range(source_combo.count())} >= {"Q1", "Q2"}
    assert {target_combo.itemText(i) for i in range(target_combo.count())} >= {"Q1", "Q2"}
    assert not table.isColumnHidden(target_col)
    assert table.isColumnHidden(headers.index("Target PV"))
    assert table.isColumnHidden(headers.index("Target Readback"))

    row = TaskService.table_to_records(table)[0]
    assert row["Target PV"] == "TEST:Q2:SET"
    assert row["Target Readback"] == "TEST:Q2:RB"


def test_delta_link_follower_fields_are_locked_and_skipped_by_bounds_tool(
    tmp_path, window
):
    task = _online_task(tmp_path)
    task["machine"]["write_policy"] = "delta_link"
    task["machine"]["write_links"] = [
        {
            "Source Knob": "Q1",
            "Target Knob": "Q2",
            "Scale": "1.0",
            "Readback Tol": "",
            "Enabled": "True",
        }
    ]

    window._apply_task_payload(task, goto_builder=False)
    controller = window.task_builder_controller
    table = window.task_ui.tableWidget_variables
    headers = controller.table_headers(table)
    rows_by_name = {
        table.item(row, headers.index("Name")).text(): row
        for row in range(table.rowCount())
    }
    source_row = rows_by_name["Q1"]
    follower_row = rows_by_name["Q2"]

    for header in ("Lower", "Upper", "Initial"):
        column = headers.index(header)
        assert table.item(source_row, column).flags() & Qt.ItemIsEditable
        follower_item = table.item(follower_row, column)
        assert not follower_item.flags() & Qt.ItemIsEditable
        assert "Controlled by delta_link" in follower_item.toolTip()

    dialog = BoundsToolsDialog(window)
    controller._bounds_dialog = dialog
    try:
        dialog.ui.checkBox_boundsSelectedOnly.setChecked(False)
        targets = controller._target_variable_rows()
        assert [record["Name"] for _, record in targets] == ["Q1"]
    finally:
        controller._bounds_dialog = None
        dialog.close()

    window.machine_ui.comboBox_policy.setCurrentText("equal")
    QApplication.processEvents()

    for header in ("Lower", "Upper", "Initial"):
        item = table.item(follower_row, headers.index(header))
        assert item.flags() & Qt.ItemIsEditable
    variables = TaskService.table_to_records(table)
    q2 = next(record for record in variables if record["Name"] == "Q2")
    assert (q2["Lower"], q2["Upper"], q2["Initial"]) == ("-2", "2", "0.2")


def test_delta_link_gui_rows_build_declarative_policy_kwargs(tmp_path):
    task = _online_task(tmp_path)
    task["machine"]["write_policy"] = "delta_link"
    task["machine"]["write_links"] = [
        {
            "Source Knob": "Q1",
            "Target Knob": "Q2",
            "Scale": "-2.5",
            "Readback Tol": "0.03",
            "Enabled": "True",
        }
    ]

    task_cfg = TaskService.build_task_config(task)
    kwargs = task_cfg.backend.kwargs
    assert kwargs["variable_names"] == ["Q1"]
    assert kwargs["knobs_pvnames"] == ["TEST:Q1:SET"]
    assert task_cfg.backend.bounds == [[-1.0, 1.0]]
    assert kwargs["write_policy_kwargs"] == {
        "links": [
            {
                "source_index": 0,
                "target_pv": "TEST:Q2:SET",
                "target_readback_pv": "TEST:Q2:RB",
                "scale": -2.5,
                "readback_tol": 0.03,
            }
        ]
    }


@pytest.mark.parametrize("policy", ["equal", "delta_link"])
def test_movement_checks_follower_readbacks_and_rejects_equal(tmp_path, policy):
    task = _online_task(tmp_path)
    machine = task["machine"]
    machine["write_policy"] = policy
    axes = {"TEST:Q1:SET": {}, "TEST:Q2:SET": {}}
    if policy == "equal":
        machine["write_links"] = [
            {"Enabled": "Y", "Source Knob": "Q1", "Target PV": "TEST:Q3:SET",
             "Target Readback": "TEST:Q3:RB"}
        ]
        axes["TEST:Q3:SET"] = {}
    else:
        machine["write_links"] = [
            {"Enabled": "Y", "Source Knob": "Q1", "Target Knob": "Q2", "Scale": "-2"}
        ]
    machine["movement_policy"] = {"order": "monitor", "axes": axes}
    names, reads, _ = TaskService.movement_channels(task)
    assert names == list(axes)
    assert reads == [name.replace(":SET", ":RB") for name in names]
    if policy == "equal":
        with pytest.raises(ValueError, match="independent knobs and delta_link"):
            TaskService.movement_config(task)
        return
    assert TaskService.movement_config(task)["axes"] == axes
    machine["mapping"][0]["Readback"] = "TEST:Q1:RB"
    with pytest.raises(ValueError, match="independent readback"):
        TaskService.movement_config(task)


@pytest.mark.parametrize("mode", ["monitor", "fixed_distance", "fixed_direction"])
def test_movement_dialog_accepts_online_without_readback(tmp_path, window, monkeypatch, mode):
    from gotacc.gui.views.movement_dialog import MovementDialog
    from gotacc.gui.views.tool_dialogs import MachineWriteConfirmationDialog

    task = _online_task(tmp_path)
    task["algorithm"] = "ConsMGGPO"
    task["constraints"] = [dict(Enable="Y", Name="Limit", Upper="1", Math="mean")]
    task["objective_type"] = "Multi Objective"
    task["objectives"].append({**task["objectives"][0], "Name": "Second"})
    machine = task["machine"]
    machine["mapping"].append({"Name": "Second", "Role": "objective", "PV Name": "TEST:SECOND"})
    machine["mapping"].append({"Name": "Limit", "Role": "constraint", "PV Name": "TEST:LIMIT"})
    machine.update(readback_check=False, readback_tol=None)
    for row in machine["mapping"]:
        row["Readback"] = ""
    monkeypatch.setattr(QMessageBox, "warning", lambda *a: pytest.fail(a[-1]))
    dialog = MovementDialog(task, window)
    assert dialog.table.isColumnHidden(1)
    dialog.mode.setCurrentIndex(dialog.mode.findData(mode))
    dialog.table.cellWidget(0, 4).setCurrentText("down")
    dialog.accept()
    machine["movement_policy"] = dialog.policy
    assert TaskService.movement_config(task)["order"] == mode
    valid, errors = TaskService.validate_task_data(task)
    assert valid, errors
    cfg = TaskService.make_backend_build_ready_config(TaskService.build_task_config(task))
    assert cfg.backend.kwargs["readback_check"] is False
    assert cfg.runtime.set_best is False
    assert cfg.backend.kwargs["movement_log"].endswith("machine_sync_test.movement.jsonl")
    confirmation = MachineWriteConfirmationDialog(
        task, mode=MachineWriteConfirmationDialog.ONLINE_START, action_title="Confirm")
    assert ("reorder" in confirmation.label_warning.text()) == (mode != "monitor")
    machine.update(readback_check=True, readback_tol=.01)
    with pytest.raises(ValueError, match="independent readback"):
        TaskService.movement_config(task)


def test_offline_movement_button_runs_named_variables_in_worker(tmp_path, window, monkeypatch):
    import json
    from gotacc.gui.views.movement_dialog import MovementDialog
    from gotacc.gui.workers.engine_worker import EngineWorker

    task = _online_task(tmp_path)
    task.update(mode="Offline", algorithm="NSGA-II", objective_type="Multi Objective",
                max_evaluations=16, test_function="tradeoff")
    task["objectives"].append({**task["objectives"][0], "Name": "Second"})
    task["machine"]["mapping"] = []
    window._apply_task_payload(task, goto_builder=False)
    monkeypatch.setattr(QMessageBox, "warning", lambda *a: pytest.fail(a[-1]))

    def configure(dialog):
        assert dialog.table.isColumnHidden(1)
        assert dialog.names == ["Q1", "Q2"]
        assert [dialog.mode.itemText(i) for i in range(4)] == ["Off", "Monitor", "Distance", "Direction"]
        dialog.mode.setCurrentIndex(3)
        dialog.table.cellWidget(0, 4).setCurrentText("up")
        dialog.accept()
        return dialog.result()

    monkeypatch.setattr(MovementDialog, "exec_", configure)
    window.offline_ui.pushButton_movement.click()
    edited = window.view_adapter.current_task()
    assert edited["machine"]["movement_policy"]["order"] == "fixed_direction"
    assert "Direction" in window.offline_ui.pushButton_movement.text()
    valid, errors = TaskService.validate_task_data(edited)
    assert valid, errors
    edited["run_archive_dir"] = str(tmp_path)
    cfg = TaskService.build_task_config(edited)
    assert cfg.backend.kwargs["movement_log"] == str(tmp_path / "movement.jsonl")
    signals, failures, finished = [], [], []
    worker = EngineWorker(edited)
    worker.sig_error.connect(failures.append)
    worker.sig_finished.connect(finished.append)
    worker.sig_evaluation.connect(signals.append)
    worker.run()
    assert not failures, failures
    assert finished[0]["state"] == "Finished"
    assert finished[0]["movement"]["completed"] == len(signals)
    assert finished[0]["movement"]["mode"] == "fixed_direction"
    records = [json.loads(s) for s in (tmp_path / "movement.jsonl").read_text().splitlines()]
    arrivals = [e for e in records if e["event"] == "arrived"]
    assert len(signals) == len(arrivals) > 0
    assert any(e["event"] == "plan" and e["mode"] == "fixed_direction" for e in records)
    for payload, event in zip(signals, arrivals):
        assert event["axes"] == ["Q1", "Q2"]
        assert payload["movement"]["row"] == event["row"]
        assert payload["movement"]["visit"] == event["visit"]
        assert list(payload["x_values"].values()) == event["target"]
