#!/usr/bin/env python3
"""Construct operator GUIs offscreen and verify their runtime-context layout."""

from __future__ import annotations

import argparse
import copy
import importlib.util
import math
import os
import subprocess
import sys
import tempfile
import time
from dataclasses import dataclass
from pathlib import Path


REPO_ROOT = Path(__file__).resolve().parents[1]
REPO_PARENT = REPO_ROOT.parent
sys.path.insert(0, str(REPO_ROOT))
from repo_bootstrap import ensure_repo_import_path
ensure_repo_import_path(__file__)
APP_ROOT = REPO_ROOT / "src" / "apps"
VM_ROOT = REPO_ROOT / "src" / "virtual_machine"


@dataclass(frozen=True)
class GuiSmokeSpec:
    entrypoint: Path
    window_class: str
    status_keys: frozenset[str]
    uses_selector: bool = False
    uses_runtime_context: bool = True
    machine_id: str = "half"
    control_backend: str = "vm"
    expected_hv_feedback_enabled: bool | None = None


GUI_SMOKE_SPECS = {
    "virtual_machine": GuiSmokeSpec(
        VM_ROOT / "half_elegant" / "mainVM.py",
        "myWindow",
        frozenset({"connection", "mode", "config", "current"}),
        uses_runtime_context=False,
    ),
    "virtual_machine_irfel": GuiSmokeSpec(
        VM_ROOT / "irfel_elegant" / "mainVM.py",
        "myWindow",
        frozenset({"connection", "mode", "config", "current"}),
        uses_runtime_context=False,
        machine_id="irfel",
    ),
    "launcher": GuiSmokeSpec(
        APP_ROOT / "launcher" / "main.py",
        "myWindow",
        frozenset({"real_access", "running"}),
        uses_selector=True,
        expected_hv_feedback_enabled=False,
    ),
    "launcher_irfel_real": GuiSmokeSpec(
        APP_ROOT / "launcher" / "main.py",
        "myWindow",
        frozenset({"real_access", "running"}),
        uses_selector=True,
        machine_id="irfel",
        control_backend="real",
        expected_hv_feedback_enabled=True,
    ),
    "launcher_irfel_vm": GuiSmokeSpec(
        APP_ROOT / "launcher" / "main.py",
        "myWindow",
        frozenset({"real_access", "running"}),
        uses_selector=True,
        machine_id="irfel",
        control_backend="vm",
        expected_hv_feedback_enabled=False,
    ),
    "beam_monitor": GuiSmokeSpec(
        APP_ROOT / "beam_monitor" / "main.py",
        "myWindow",
        frozenset({"flag", "acq", "profile"}),
    ),
    "energy_spectrum": GuiSmokeSpec(
        APP_ROOT / "energy_spectrum" / "main.py",
        "EnergySpectrumApp",
        frozenset({"station", "connection", "fit", "model", "tune", "readout"}),
    ),
    "orbit_display": GuiSmokeSpec(
        APP_ROOT / "orbit_display" / "main.py",
        "myWindow",
        frozenset({"x", "y", "hold", "refresh", "view"}),
    ),
    "ct_monitor": GuiSmokeSpec(
        APP_ROOT / "ct_monitor" / "main.py",
        "CTMonitorWindow",
        frozenset({"monitor"}),
    ),
    "ct_monitor_real": GuiSmokeSpec(
        APP_ROOT / "ct_monitor" / "main.py",
        "CTMonitorWindow",
        frozenset({"monitor"}),
        control_backend="real",
    ),
    "ct_monitor_irfel_real": GuiSmokeSpec(
        APP_ROOT / "ct_monitor" / "main.py",
        "CTMonitorWindow",
        frozenset({"monitor"}),
        machine_id="irfel",
        control_backend="real",
    ),
    "orbit_correct": GuiSmokeSpec(
        APP_ROOT / "orbit_correct" / "mainOrbCor.py",
        "myWindow",
        frozenset({"tab", "method", "targets", "process"}),
    ),
    "bba": GuiSmokeSpec(
        APP_ROOT / "bba" / "main.py",
        "myWindow",
        frozenset({"tab", "plane", "scan", "model"}),
    ),
    "emit_measure": GuiSmokeSpec(
        APP_ROOT / "emit_measure" / "main.py",
        "myWindow",
        frozenset({"model", "scan", "twiss", "fit", "emit", "data", "multi"}),
    ),
    "hv_feedback": GuiSmokeSpec(
        APP_ROOT / "hv_feedback" / "main.py",
        "HVFeedbackWindow",
        frozenset({"operation", "state", "write", "log"}),
        machine_id="irfel",
        control_backend="real",
    ),
}


def _require_offscreen_plugin() -> None:
    try:
        from PyQt5.QtCore import QLibraryInfo
    except ImportError as exc:
        raise SystemExit(
            f"PyQt5 is unavailable in {sys.executable}. Activate the environment created from environment.yml."
        ) from exc

    plugin_root = Path(QLibraryInfo.location(QLibraryInfo.PluginsPath))
    candidates = (
        plugin_root / "platforms" / "libqoffscreen.so",
        plugin_root / "libqoffscreen.so",
    )
    if not any(path.is_file() for path in candidates):
        raise SystemExit(
            "The active Python does not provide a Qt offscreen platform plugin.\n"
            f"Python: {sys.executable}\n"
            f"Qt plugin root: {plugin_root}\n"
            "Activate the Conda environment created from environment.yml before running this smoke."
        )


def _load_entrypoint(app_name: str, spec: GuiSmokeSpec):
    app_dir = str(spec.entrypoint.parent)
    if app_dir not in sys.path:
        sys.path.insert(0, app_dir)
    if str(REPO_PARENT) not in sys.path:
        sys.path.insert(0, str(REPO_PARENT))

    module_spec = importlib.util.spec_from_file_location(
        f"half_linac_gui_smoke_{app_name}",
        spec.entrypoint,
    )
    if module_spec is None or module_spec.loader is None:
        raise RuntimeError(f"Could not load {spec.entrypoint}.")
    module = importlib.util.module_from_spec(module_spec)
    module_spec.loader.exec_module(module)
    return module


def _check_startup_shutdown(window) -> None:
    from PyQt5.QtGui import QPalette
    from PyQt5.QtTest import QTest
    from PyQt5.QtWidgets import QApplication, QLabel
    from unittest.mock import patch

    from half_linac.src.apps.startup_shutdown.window import SHUTDOWN, STARTUP

    def wait_until(test, description):
        deadline = time.monotonic() + 10
        while not test():
            if time.monotonic() > deadline:
                raise AssertionError(f"Machine Start/Stop did not reach {description}.")
            QTest.qWait(20)

    action_button = window.startup_shutdown_button

    def check_card_order(category):
        window.category_buttons[category].click()
        cards = [window.app_grid.itemAt(index).widget() for index in range(window.app_grid.count())]
        if cards[:2] != [action_button, window.magnet_cycle_button]:
            raise AssertionError(f"Machine Start/Stop should be the first card before Magnet Cycle in {category}.")

    check_card_order("all")
    check_card_order("tools")
    window.category_buttons["rf"].click()
    if action_button.isVisible():
        raise AssertionError("Machine Start/Stop is visible in the RF category.")
    check_card_order("all")
    window.app_search.setText("machine start/stop")
    if window.app_grid.count() != 1 or window.app_grid.itemAt(0).widget() is not action_button:
        raise AssertionError("Launcher search did not find the Machine Start/Stop card.")
    window.app_search.clear()

    original_size = window.size()
    for width in (800, 1000, 1170, 1239, 1240, 1400):
        window.resize(width, original_size.height())
        QTest.qWait(20)
        if window.app_grid.itemAtPosition(0, 0).widget() is not action_button:
            raise AssertionError(f"Machine Start/Stop is not the first card at {width}px.")
        controls = [window.runtime_selector.layout().itemAt(index).widget()
                    for index in range(window.runtime_selector.layout().count())]
        visible = [control.geometry() for control in controls if control.isVisible()]
        if any(first.right() >= second.left() for first, second in zip(visible, visible[1:])):
            raise AssertionError(f"Runtime selector controls overlap at {width}px.")
    window.resize(original_size)
    QTest.qWait(20)

    action_button.click()
    dialog = window.startup_shutdown_window
    if dialog is None or dialog.isModal() or not dialog.isVisible():
        raise AssertionError("Machine Start/Stop card did not open its non-modal window.")
    if window.process_manager.is_running("startup_shutdown"):
        raise AssertionError("Machine Start/Stop should open inside the launcher process.")
    window.startup_shutdown_button.click()
    if window.startup_shutdown_window is not dialog:
        raise AssertionError("Launcher opened a duplicate Machine Start/Stop window.")

    step_label = dialog.step_rows["hv_on"][0].findChild(QLabel, "startStopStepTitle")
    if step_label.font().pixelSize() != 12:
        raise AssertionError("Workflow steps inherited the launcher label style on first open.")
    dark_text = step_label.palette().color(QPalette.WindowText)
    window._toggle_theme()
    if step_label.palette().color(QPalette.WindowText) == dark_text:
        raise AssertionError("Workflow steps did not follow the Control Room theme.")
    window._toggle_theme()

    with tempfile.TemporaryDirectory() as temporary:
        with patch(
            "half_linac.src.apps.startup_shutdown.window.new_app_run_dir",
            side_effect=lambda _directory, _context, *, kind, suffix: Path(temporary) / f"{kind}_{suffix}",
        ):
            try:
                for action, gates in (
                    (STARTUP, ("valve_open", "timing_on")),
                    (SHUTDOWN, ("valve_close",)),
                ):
                    dialog.workflow_buttons[action].click()
                    if dialog.busy or dialog.fct_label.isVisible() != (action == SHUTDOWN):
                        raise AssertionError("Selecting a workflow should preview its steps and signals.")
                    if action == SHUTDOWN:
                        wait_until(lambda: dialog.fct_observation is not None, "FCT observation")
                        if dialog.fct_label.parentWidget() is not dialog.step_rows["timing_off"][0]:
                            raise AssertionError("FCT readback must appear inside the timing OFF step.")
                        for _ in range(2):
                            window._toggle_theme()
                            QTest.qWait(20)
                            if dialog.fct_label.geometry().right() >= dialog.step_rows["timing_off"][1].geometry().left():
                                raise AssertionError("FCT readback overlaps the timing step status.")
                        with patch.object(window.process_manager, "start_process", return_value=None) as launch:
                            dialog.app_buttons["magnet_cycle"].click()
                            if launch.call_args.kwargs["key"] != "magnet_cycle":
                                raise AssertionError("Open Magnets did not use the existing launcher entry.")
                    dialog.run_button.click()
                    if (window.runtime_selector.isEnabled() or dialog.run_button.isVisible()
                            or any(button.isEnabled() for button in dialog.workflow_buttons.values())
                            or any(button.isEnabled() for button in dialog.app_buttons.values())):
                        raise AssertionError("Machine Start/Stop should lock workflow and runtime selection while busy.")
                    for gate in gates:
                        wait_until(lambda: dialog.pending_gate == gate, gate)
                        row, _, _ = dialog.step_rows[dialog.pending_step]
                        if not dialog.confirm_button.isVisible() or row.property("tone") != "warning":
                            raise AssertionError(f"Missing confirmation button for {gate}.")
                        dialog.confirm_button.click()
                    wait_until(lambda: not dialog.busy, "run completion")
                    if not dialog.message.text().startswith("Workflow complete."):
                        raise AssertionError(dialog.message.text())
                    if not dialog.log_button.isVisible() or not Path(dialog.log_button.toolTip()).is_file():
                        raise AssertionError("The completed workflow did not expose its log file.")
                    dialog.log_button.click()
                    if QApplication.clipboard().text() != dialog.log_button.toolTip():
                        raise AssertionError("Copy Log Path did not copy the completed workflow's log path.")
            finally:
                if dialog.busy:
                    dialog.cancel_button.click()
                    wait_until(lambda: not dialog.busy, "cancellation")
    dialog.close()
    if dialog.monitors:
        raise AssertionError("Closing the workflow window must stop all signal monitors.")

    window._apply_runtime_selection("half", "real")
    from half_linac.src.apps.startup_shutdown.profile_runtime import load_runtime
    from half_linac.src.apps.startup_shutdown.workflow import Sample

    with patch("half_linac.src.apps.startup_shutdown.window.EpicsMachineIO") as epics_io:
        runtime = load_runtime("half", "real")
        readings = {runtime.voltage_set: 50, runtime.voltage_readback: 49.5,
                    runtime.timing: 1, runtime.fct: 0}

        readings.update(dict.fromkeys(runtime.modulator_voltages.values(), 0))
        readings[runtime.modulator_voltages["KLY01"]] = 5

        def sample(name):
            if readings[name] is None:
                raise RuntimeError("Disconnected")
            return Sample(readings[name], time.time())

        epics_io.return_value.sample.side_effect = sample
        window.startup_shutdown_button.click()
        real_dialog = window.startup_shutdown_window
        if real_dialog is None:
            raise AssertionError("HALF real launcher did not show workflow previews.")
        wait_until(lambda: real_dialog.gun_label.text() == "Set 50 · Readback 49.5"
                   and real_dialog.timing_label.text() == "1", "read-only gun signals")
        for action in (STARTUP, SHUTDOWN):
            real_dialog.workflow_buttons[action].click()
            if (real_dialog.run_button.isEnabled() != (action == SHUTDOWN) or real_dialog.busy
                    or real_dialog.step_stack.currentWidget() is not real_dialog.step_pages[action]
                    or (action == STARTUP and "disabled pending commissioning" not in real_dialog.message.text())):
                raise AssertionError(f"Unexpected real {action} preview or execution permissions.")
        with patch("half_linac.src.apps.startup_shutdown.window.QMessageBox.question",
                   return_value=0) as confirmation:
            real_dialog.run_button.click()
            confirmation.assert_called_once()
            if real_dialog.busy:
                raise AssertionError("Declining shutdown must not start a worker.")
        wait_until(lambda: "19/21 below 5" in real_dialog.hv_progress.text()
                   and "KLY01" in real_dialog.hv_progress.text(), "HV threshold including gun")
        readings[runtime.modulator_voltages["KLY01"]] = 4.99
        readings[runtime.voltage_readback] = None
        readings[runtime.timing] = 0
        wait_until(lambda: real_dialog.gun_label.text() == "Set 50 · Readback Unavailable"
                   and real_dialog.timing_label.text() == "0", "independent signal updates")
        wait_until(lambda: "20/21 below 5" in real_dialog.hv_progress.text()
                   and "Unavailable: 1" in real_dialog.hv_progress.text(), "missing gun HV")
        readings[runtime.voltage_readback] = 0
        wait_until(lambda: real_dialog.gun_label.text() == "Set 50 · Readback 0", "readback recovery")
        wait_until(lambda: "21/21 below 5" in real_dialog.hv_progress.text(), "all HV below 5")
        real_dialog.close()
        epics_io.return_value.put.assert_not_called()
        epics_io.return_value.write.assert_not_called()


def _run_child(app_name: str) -> None:
    _require_offscreen_plugin()

    from PyQt5.QtWidgets import QApplication

    from half_linac.src.shared.app_theme import resolve_initial_theme
    from half_linac.src.shared.machine_profile import (
        CONTROL_BACKEND_ENV,
        LEGACY_CONTROL_BACKEND_ENV,
        LEGACY_MACHINE_ID_ENV,
        MACHINE_ID_ENV,
        RuntimeContextWidget,
        RuntimeSelectorWidget,
    )

    spec = GUI_SMOKE_SPECS[app_name]
    qt_app = QApplication.instance() or QApplication([f"gui-smoke-{app_name}"])
    module = _load_entrypoint(app_name, spec)
    ct_pv_calls = []
    if app_name.startswith("ct_monitor"):
        class SmokePV:
            def __init__(self, pvname, **kwargs):
                self.pvname = pvname
                self.init_kwargs = kwargs
                self.callback_kwargs = None
                ct_pv_calls.append(self)

            def add_callback(self, _callback, **kwargs):
                self.callback_kwargs = kwargs

            def clear_callbacks(self):
                return None

        module.PV = SmokePV
    window_type = getattr(module, spec.window_class)
    window = window_type()
    window.show()
    qt_app.processEvents()

    initial_log = window.textEdit.toPlainText() if spec.uses_selector else ""
    if spec.uses_selector:
        expected_runtime_log = (
            f"Runtime: machine={spec.machine_id}, backend={spec.control_backend}."
        )
        if expected_runtime_log not in initial_log:
            raise AssertionError(
                f"{app_name} did not log its initialized runtime context."
            )
        expected_guidance = (
            "Virtual Accelerator should be started before VM applications."
            if spec.control_backend == "vm"
            else "Real-machine mode active. Application write permissions follow commissioning policy."
        )
        if expected_guidance not in initial_log:
            raise AssertionError(f"{app_name} displayed the wrong runtime guidance.")
        unexpected_guidance = (
            "Real-machine mode active. Application write permissions follow commissioning policy."
            if spec.control_backend == "vm"
            else "Virtual Accelerator should be started before VM applications."
        )
        if unexpected_guidance in initial_log:
            raise AssertionError(f"{app_name} displayed guidance for the wrong backend.")

        logs_button_size = window.logs_button.size()
        window.logs_button.click()
        qt_app.processEvents()
        if window.logs_button.size() != logs_button_size:
            raise AssertionError(f"{app_name} Logs button resized when the log was opened.")
        window.logs_button.click()
        qt_app.processEvents()
        if window.logs_button.size() != logs_button_size:
            raise AssertionError(f"{app_name} Logs button resized when the log was closed.")

    status_items = set(getattr(window.status_panel, "_items", {}))
    if status_items != set(spec.status_keys):
        raise AssertionError(
            f"{app_name} status keys are {sorted(status_items)}, expected {sorted(spec.status_keys)}."
        )

    if app_name in {"virtual_machine", "virtual_machine_irfel"}:
        expected_reference = "p_central" if app_name == "virtual_machine" else "p_central_mev"
        if window.beam_source_combo.currentData() not in {"bunched_beam", "sdds_beam"}:
            raise AssertionError(f"{app_name} did not load a valid beam source mode.")
        if window.beam_reference_key != expected_reference:
            raise AssertionError(f"{app_name} displayed the wrong reference momentum parameter.")
        if window.beam_source_group.sizeHint().width() > window.width():
            raise AssertionError(f"{app_name} beam source panel exceeds the window width.")
        expected_theme = resolve_initial_theme()
        window._toggle_theme()
        if window.current_theme == expected_theme:
            raise AssertionError(f"{app_name} could not switch its theme independently.")
        original_handoff_probe = window._beam_source_is_segment_handoff
        window._beam_source_is_segment_handoff = lambda: True
        window._refresh_beam_source_availability()
        if window.apply_beam_source_button.isEnabled():
            raise AssertionError(f"{app_name} allows beam edits during a segment handoff.")
        window._beam_source_is_segment_handoff = original_handoff_probe
        window._refresh_beam_source_availability()
        window.reference_edit.clear()
        window._apply_beam_source()
        if not window.beam_source_status.text().startswith("Invalid settings:"):
            raise AssertionError(f"{app_name} did not report invalid beam settings.")

    if spec.expected_hv_feedback_enabled is not None:
        actual = window.hv_feedback_button.isEnabled()
        if actual is not spec.expected_hv_feedback_enabled:
            raise AssertionError(
                f"{app_name} HV feedback enabled={actual}; "
                f"expected {spec.expected_hv_feedback_enabled}."
            )

    if app_name == "launcher_irfel_real" and not window.ct_monitor_button.isEnabled():
        raise AssertionError("IRFEL real launcher did not enable CT Monitor.")
    if app_name == "launcher_irfel_real":
        if window.feedback_group.title() != "Feedback":
            raise AssertionError("Launcher feedback group has the wrong title.")
        for button_name in ("energy_feedback_button", "hv_feedback_button"):
            button = getattr(window, button_name)
            if button.parent() is not window.feedback_group:
                raise AssertionError(
                    f"{button_name} was not moved into the Feedback group."
                )

        groups = (
            window.groupBox_3,
            window.groupBox_4,
            window.groupBox_5,
            window.feedback_group,
        )
        expected_positions = {
            1240: [(0, 0), (0, 1), (0, 2), (0, 3)],
            1000: [(0, 0), (0, 1), (1, 0), (1, 1)],
            800: [(0, 0), (1, 0), (2, 0), (3, 0)],
        }
        for width, expected in expected_positions.items():
            window.resize(width, 800)
            qt_app.processEvents()
            qt_app.processEvents()
            actual = []
            for group in groups:
                index = window.group_panel_grid.indexOf(group)
                row, column, _row_span, _column_span = (
                    window.group_panel_grid.getItemPosition(index)
                )
                actual.append((row, column))
            if actual != expected:
                raise AssertionError(
                    f"Launcher group positions at {width}px are {actual}; expected {expected}."
                )

        window.resize(1240, 800)
        qt_app.processEvents()
        qt_app.processEvents()
        aligned_button_pairs = (
            (window.orbit_correct, window.energy_feedback_button),
            (window.solenoid_centering_button, window.hv_feedback_button),
        )
        for tuning_button, feedback_button in aligned_button_pairs:
            tuning_geometry = tuning_button.geometry()
            feedback_geometry = feedback_button.geometry()
            if (
                tuning_geometry.top() != feedback_geometry.top()
                or tuning_geometry.height() != feedback_geometry.height()
            ):
                raise AssertionError(
                    f"{tuning_button.objectName()} and {feedback_button.objectName()} "
                    "are not vertically aligned."
                )

        expected_real_statuses = {
            "BBA": "write_smoke_passed",
            "emitmeasure": "write_smoke_passed",
            "solenoid_centering_button": "commissioned",
            "dispersion_correction_button": "commissioned",
        }
        for button_name, expected_status in expected_real_statuses.items():
            actual_status = getattr(window, button_name).property("realStatus")
            if actual_status != expected_status:
                raise AssertionError(
                    f"IRFEL real {button_name} status={actual_status!r}; "
                    f"expected {expected_status!r}."
                )
        for palette_name in ("DARK_THEME", "LIGHT_THEME"):
            palette = getattr(module, palette_name)
            if palette["metric_smoke_fg"] == palette["metric_active_fg"]:
                raise AssertionError(
                    f"{palette_name} uses the same border for write-smoke and commissioned apps."
                )
            launcher_theme = module.build_launcher_theme(palette)
            for status, color in (
                ("write_smoke_passed", palette["metric_smoke_fg"]),
                ("commissioned", palette["metric_active_fg"]),
            ):
                expected_rule = (
                    f'QPushButton[realStatus="{status}"] {{\n'
                    f"    border-color: {color};\n"
                    "}"
                )
                if expected_rule not in launcher_theme:
                    raise AssertionError(
                        f"{palette_name} does not style {status} with {color}."
                    )
    if app_name == "launcher_irfel_vm" and window.ct_monitor_button.isEnabled():
        raise AssertionError("IRFEL VM launcher incorrectly enabled the real-only CT Monitor.")
    if app_name == "launcher_irfel_vm" and not window.dispersion_correction_button.isEnabled():
        raise AssertionError("IRFEL VM launcher did not enable model-only Dispersion Correction.")

    if spec.uses_selector:
        selectors = window.findChildren(RuntimeSelectorWidget)
        if len(selectors) != 1:
            raise AssertionError(f"{app_name} has {len(selectors)} runtime selectors; expected 1.")
    elif spec.uses_runtime_context:
        contexts = window.findChildren(RuntimeContextWidget)
        if len(contexts) != 1:
            raise AssertionError(f"{app_name} has {len(contexts)} runtime contexts; expected 1.")
        context = contexts[0]
        expected_backend_label = (
            "Backend: Real Machine"
            if spec.control_backend == "real"
            else "Backend: Virtual Machine"
        )
        if context.backend_label.text() != expected_backend_label:
            raise AssertionError(f"Unexpected {app_name} backend label: {context.backend_label.text()!r}.")
        if context.sizeHint().width() <= 0 or context.sizeHint().height() <= 0:
            raise AssertionError(f"{app_name} runtime context has an invalid size hint.")

        expected_theme = resolve_initial_theme()
        if window.current_theme != expected_theme:
            raise AssertionError(
                f"{app_name} started with theme {window.current_theme!r}; "
                f"expected {expected_theme!r}."
            )
        if app_name.startswith("ct_monitor"):
            expected_size = module.THEME_BUTTON_SIZE
            if window.theme_button.width() != expected_size or window.theme_button.height() != expected_size:
                raise AssertionError("CT theme toggle does not match the compact BBA button size.")
        window._toggle_theme()
        if window.current_theme == expected_theme:
            raise AssertionError(f"{app_name} could not switch its inherited theme independently.")

    if app_name == "bba":
        if window.comboBox_11.isVisible():
            raise AssertionError("BBA legacy backend combo must remain hidden.")
        if window._profile_default_control_backend() != "vm":
            raise AssertionError("BBA did not retain the global VM backend.")

    if app_name.startswith("ct_monitor"):
        import time

        if window.pause_button.parent() is not window.status_panel.parent():
            raise AssertionError("CT Pause button was not moved into the device-control row.")
        if window.clear_button.parent() is not window.status_panel.parent():
            raise AssertionError("CT Clear button was not moved into the device-control row.")
        if window.theme_button.parent() is window.pause_button.parent():
            raise AssertionError("CT theme button should remain in the title row.")
        if window.selection_policy_label.text():
            raise AssertionError("CT monitor shows redundant physical-order status text.")
        expected_pv_count = len(window.measurement_elements) + len(window.fct_elements)
        if len(ct_pv_calls) != expected_pv_count:
            raise AssertionError("CT monitor created an unexpected number of PV monitors.")
        measurement_pvs = [pv for pv in ct_pv_calls if "FCT" not in pv.pvname]
        fct_pvs = [pv for pv in ct_pv_calls if "FCT" in pv.pvname]
        if any(pv.init_kwargs.get("form") != "time" for pv in measurement_pvs):
            raise AssertionError("CT monitor ICT callbacks must retain CA time metadata.")
        if any(pv.init_kwargs.get("form") != "ctrl" for pv in fct_pvs):
            raise AssertionError("CT monitor FCT callback must receive CTRL units metadata.")
        if any(pv.callback_kwargs.get("with_ctrlvars") is not False for pv in ct_pv_calls):
            raise AssertionError("CT monitor unexpectedly requested synchronous CTRL metadata.")
        timestamp = time.time()
        upstream_id, downstream_id = window._selected_ids()
        uses_coulomb_source = (
            window.measurement_channel == "charge" and spec.control_backend == "vm"
        )
        upstream_value = 5.5e-10 if uses_coulomb_source else 0.55
        downstream_value = 4.4e-10 if uses_coulomb_source else 0.44
        for index in range(8):
            sample_time = timestamp + index * 0.01
            window.store.update(upstream_id, value=upstream_value, timestamp=sample_time)
            window.store.update(downstream_id, value=downstream_value, timestamp=sample_time + 0.005)
            if window.fct_elements:
                window.store.update(
                    window.fct_elements[0].id,
                    value=12.0 + index,
                    timestamp=sample_time,
                )
        window._refresh()
        if len(window.transmission_history) != 8:
            raise AssertionError(
                "CT monitor did not preserve every queued sample between GUI refreshes."
            )
        if window.efficiency_card.value_label.text() != "80.00%":
            raise AssertionError("CT monitor did not display the queued-pair efficiency.")
        if window.fct_elements and len(window.fct_history) != 8:
            raise AssertionError("CT monitor did not preserve every queued FCT sample.")
        if not window.fct_elements and window.fct_history:
            raise AssertionError("CT monitor created FCT history without an available FCT channel.")
        if app_name == "ct_monitor_irfel_real":
            if window.measurement_channel != "current" or window.measurement_unit != "A":
                raise AssertionError("IRFEL CT monitor did not select current in amperes.")
            if window.upstream_card.value_label.text() != "0.55 A":
                raise AssertionError("IRFEL CT monitor did not display ICT current in amperes.")
            if window.measurement_axis.get_ylabel() != "Current (A)":
                raise AssertionError("IRFEL CT current trend has the wrong axis label.")
            metric_cards = (
                window.upstream_card,
                window.efficiency_card,
                window.downstream_card,
            )
            widths_before = [card.width() for card in metric_cards]
            if abs(widths_before[0] - widths_before[2]) > 1:
                raise AssertionError(
                    f"IRFEL CT endpoint cards are not equal width: {widths_before}."
                )
            if widths_before[1] <= widths_before[0]:
                raise AssertionError(
                    f"IRFEL CT transmission card is not emphasized: {widths_before}."
                )
            window.efficiency_card.set_value(
                "N/A",
                "timestamp mismatch while waiting for paired update",
                True,
            )
            qt_app.processEvents()
            widths_after = [card.width() for card in metric_cards]
            if widths_after != widths_before:
                raise AssertionError("CT metric card widths changed with detail text.")
            if window.efficiency_card.detail_label.toolTip() != (
                "timestamp mismatch while waiting for paired update"
            ):
                raise AssertionError("CT metric detail tooltip did not preserve full text.")
        if window.trend_window_combo.count() != 4 or window.rolling_window_combo.count() != 4:
            raise AssertionError("CT monitor is missing trend or rolling window choices.")
        if not window.trend_window_combo.isEditable() or not window.rolling_window_combo.isEditable():
            raise AssertionError("CT monitor trend and rolling controls must accept manual input.")
        if not isinstance(window.trend_window_combo, module.CleanComboBox):
            raise AssertionError("CT monitor did not apply the clean combo-box style.")
        window.trend_window_combo.setEditText("90")
        window._apply_trend_window_input()
        window.rolling_window_combo.setEditText("75")
        window._apply_rolling_window_input()
        if window.trend_window_s != 90.0 or window.rolling_window != 75:
            raise AssertionError("CT monitor did not apply valid custom window values.")
        window.trend_window_combo.setEditText("9")
        window._apply_trend_window_input()
        window.rolling_window_combo.setEditText("1001")
        window._apply_rolling_window_input()
        if window.trend_window_s != 90.0 or window.rolling_window != 75:
            raise AssertionError("CT monitor did not reject out-of-range window values.")
        window.trend_window_combo.setEditText("30")
        window._apply_trend_window_input()
        window.rolling_window_combo.setEditText("100")
        window._apply_rolling_window_input()
        old_sample = module.TransmissionSample(timestamp - 200.0, 0.55, 0.44, 80.0)
        window.transmission_history.insert(0, old_sample)
        window._refresh()
        if old_sample not in window.transmission_history:
            raise AssertionError("CT rolling history was incorrectly trimmed by trend span.")
        if "Rolling 9:" not in window.efficiency_card.detail_label.text():
            raise AssertionError("CT rolling statistics did not use retained valid samples.")
        plotted_x = window.measurement_axis.lines[0].get_xdata()
        if any(value < -30.0 for value in plotted_x if math.isfinite(value)):
            raise AssertionError("CT trend plotted samples outside the selected time span.")
        if window.measurement_axis.get_ylim()[0] > 0.0:
            raise AssertionError("CT measurement axis does not include zero.")
        if window.efficiency_axis.get_ylim()[1] < 110.0:
            raise AssertionError("CT efficiency axis default range is too narrow.")
        window.trend_gap_s = 3.0
        gap_x, gap_up, _gap_down, _gap_eff = window._transmission_plot_series(
            [
                module.TransmissionSample(timestamp - 10.0, 0.55, 0.44, 80.0),
                module.TransmissionSample(timestamp - 1.0, 0.55, 0.44, 80.0),
            ],
            timestamp,
        )
        if not any(math.isnan(value) for value in gap_up) or len(gap_x) != 3:
            raise AssertionError("CT trend did not break the line across a beam gap.")
        window._toggle_pause()
        paused_count = len(window.transmission_history)
        window.store.update(upstream_id, value=upstream_value, timestamp=timestamp + 1.0)
        window.store.update(downstream_id, value=downstream_value, timestamp=timestamp + 1.005)
        window._refresh()
        if len(window.transmission_history) != paused_count:
            raise AssertionError("CT monitor retained samples while paused.")
        pairing_text = window.status_panel._items["monitor"][1].text()
        if "Paused" not in pairing_text:
            raise AssertionError("CT monitor does not expose paused state in its compact badge.")
        if "discarded" not in window.statusBar().currentMessage():
            raise AssertionError("CT monitor does not explain its paused discard policy.")
        window._toggle_pause()
        window._swap_selection()
        if "Reverse order" not in window.selection_policy_label.text():
            raise AssertionError("CT monitor did not warn about a reverse-order CT pair.")
        if window.fct_elements:
            window.fct_waveform_elements = window.fct_elements[:1]
            window._waveform_value_callback()(
                value=[0.0, 1.0, 0.4, -0.1],
                timestamp=time.time(),
                units="A",
            )
            window._draw_plots(time.time())
            fct_title = window.fct_axis.get_title(loc="left")
            if "latest waveform" not in fct_title:
                raise AssertionError(
                    "CT monitor did not prefer an available FCT waveform: "
                    f"{fct_title!r}."
                )
            if list(window.fct_axis.lines[0].get_ydata()) != [0.0, 1.0, 0.4, -0.1]:
                raise AssertionError("CT monitor did not plot the latest FCT waveform values.")

    if app_name == "hv_feedback":
        required_buttons = (
            "start_monitor_button",
            "start_feedback_button",
            "measure_reference_button",
            "stop_button",
        )
        missing_buttons = [name for name in required_buttons if not hasattr(window, name)]
        if missing_buttons:
            raise AssertionError(
                "HV feedback is missing required actions: " + ", ".join(missing_buttons)
            )
        for forbidden_name in ("mock_check", "mode_combo", "write_check", "config_edit"):
            if hasattr(window, forbidden_name):
                raise AssertionError(f"HV feedback retained forbidden control {forbidden_name!r}.")
        visible_parameter_count = sum(
            spin.isVisible()
            for fields in window._parameter_spins.values()
            for spin in fields.values()
        )
        if visible_parameter_count != 4:
            raise AssertionError(
                "HV feedback should expose four primary control parameters; "
                f"found {visible_parameter_count}."
            )
        for dialog_name in (
            "advanced_settings_dialog",
            "reference_measurement_dialog",
            "reference_dialog",
            "safety_dialog",
        ):
            dialog = getattr(window, dialog_name, None)
            if dialog is None or dialog.isVisible():
                raise AssertionError(
                    f"HV feedback parameter dialog {dialog_name!r} is missing or opened at startup."
                )
        if window.session_thread is not None or window.reference_thread is not None:
            raise AssertionError("HV feedback started EPICS work while constructing the window.")
        if window.plot_scale_combo.currentText() != "Relative":
            raise AssertionError("HV feedback trends should default to the relative scale.")
        if window.plot_window_combo.currentText() != "Recent 15 min":
            raise AssertionError("HV feedback trends should default to the recent 15 minute view.")
        if window.plot_time_axis_combo.currentText() != "Elapsed":
            raise AssertionError("HV feedback trends should default to elapsed time.")
        expected_metrics = {"hv_setpoint", "hv_readback", "hv_mismatch"}
        if set(window._value_labels) != expected_metrics:
            raise AssertionError("HV feedback Latest Sample metrics are incomplete.")
        if window.feedback_unit_combo.count() != 1:
            raise AssertionError("HV feedback did not expose the configured feedback unit.")
        if window.feedback_channel_combo.count() != 2:
            raise AssertionError("HV feedback did not expose the unit's RF channels.")
        if set(window._rf_value_labels) != {"acc1", "buncher"}:
            raise AssertionError("HV feedback RF channel metrics are incomplete.")

        reference = window.config["reference"]
        timestamp = time.time()
        sample = {
            "event": "SAMPLE",
            "timestamp": timestamp,
            "hv_setpoint": reference["hv_kv"],
            "hv_readback": reference["hv_kv"],
        }
        for channel_id, values in reference["channels"].items():
            sample[f"rf.{channel_id}.amplitude"] = values["amplitude"]
            sample[f"rf.{channel_id}.phase"] = values["phase_deg"]
        window._operation = "monitor"
        window._append_sample(sample)
        window._append_hv_command(
            {"event": "CAPUT_HV", "timestamp": timestamp, "hv_next": reference["hv_kv"]}
        )
        window._draw_plots()
        if "ratio +0.000%" not in window._rf_value_labels["buncher"]["amplitude"].text():
            raise AssertionError("HV feedback did not derive the live amplitude-ratio error.")
        if "Computed target" not in window.hv_axis.get_legend_handles_labels()[1]:
            raise AssertionError("HV feedback trend omitted the computed HV target.")
        window.plot_scale_combo.setCurrentText("Raw")
        if window.amp_axis.get_ylabel() != "Amplitude (a.u.)":
            raise AssertionError("HV feedback raw trend scale did not apply.")
        window.plot_time_axis_combo.setCurrentText("Clock")
        if window.hv_axis.get_xlabel() != "Clock time":
            raise AssertionError("HV feedback clock-time axis did not apply.")
        window.plot_scale_combo.setCurrentText("Relative")
        window.plot_time_axis_combo.setCurrentText("Elapsed")

        invalid_sample = dict(sample, timestamp=timestamp + 1.0)
        invalid_sample["rf.acc1.phase"] = None
        window._append_sample(invalid_sample)
        if window._rf_value_labels["acc1"]["phase"].text() != "INVALID":
            raise AssertionError("HV feedback retained a stale phase value after an invalid sample.")
        window.feedback_channel_combo.setCurrentIndex(1)
        if window.feedback_channel_id != "buncher":
            raise AssertionError("HV feedback did not switch the selected feedback channel.")
        if window._signal_history["time"]:
            raise AssertionError("HV feedback did not clear history after a channel switch.")
        window._set_busy(True)
        if window.feedback_unit_combo.isEnabled() or window.feedback_channel_combo.isEnabled():
            raise AssertionError("HV feedback selectors remained enabled during an operation.")
        window._set_busy(False)
        single = copy.deepcopy(window.config)
        single["feedback_unit_id"] = "single"
        single["feedback_unit_label"] = "Single-channel unit"
        single["rf_channels"] = single["rf_channels"][:1]
        single["reference"]["channels"] = {
            "acc1": single["reference"]["channels"]["acc1"]
        }
        single["safety"]["phase_limit_deg"] = {
            "acc1": single["safety"]["phase_limit_deg"]["acc1"]
        }
        single["pvs"] = {
            key: value
            for key, value in single["pvs"].items()
            if key in {
                "hv_setpoint",
                "hv_readback",
                "rf.acc1.amplitude",
                "rf.acc1.phase",
            }
        }
        window.base_configs["single"] = copy.deepcopy(single)
        window.unit_configs["single"] = copy.deepcopy(single)
        window.selected_feedback_channels["single"] = "acc1"
        window.feedback_unit_combo.addItem("Single-channel unit", "single")
        window.feedback_unit_combo.setCurrentIndex(1)
        if window.active_unit_id != "single":
            raise AssertionError("HV feedback did not switch feedback units.")
        if window.feedback_channel_combo.count() != 1:
            raise AssertionError("HV feedback did not rebuild a one-channel unit layout.")
        if set(window._rf_value_labels) != {"acc1"}:
            raise AssertionError("HV feedback retained channels from the previous unit.")
        window._reset_monitor_display()
        if window._signal_history["time"] or window._hv_command_history["time"]:
            raise AssertionError("HV feedback did not clear trend history for a new session.")

    if app_name == "launcher":
        _check_startup_shutdown(window)
        # App cards render their title in a child label, not QPushButton.text().
        if window.rf_phase_scan_button.title_label.text() != "RF Tuning":
            raise AssertionError("Launcher did not expose the RF Tuning label.")
        window.category_buttons["rf"].click()
        for search_term in ("Power Scan", "Transmission Recovery", "BPM SUM"):
            window.app_search.setText(search_term)
            if not window.rf_phase_scan_button.isVisible():
                raise AssertionError(f"Launcher search did not find RF Tuning for {search_term!r}.")
        window.app_search.clear()
        window._apply_runtime_selection("irfel", "real")
        if window.startup_shutdown_button.isEnabled():
            raise AssertionError("Machine Start/Stop should be disabled outside HALF.")
        switched_log = window.textEdit.toPlainText()
        if "Runtime: machine=irfel, backend=real." not in switched_log:
            raise AssertionError("Launcher did not refresh the log for IRFEL real mode.")
        if (
            "Real-machine mode active. Application write permissions follow commissioning policy."
            not in switched_log
        ):
            raise AssertionError("Launcher omitted real-machine guidance after switching runtime.")
        if "Virtual Accelerator should be started before VM applications." in switched_log:
            raise AssertionError("Launcher retained VM guidance after switching to real mode.")

        selector = window.runtime_selector
        selector.machine_combo.setCurrentIndex(selector.machine_combo.findData("irfel"))
        selector.backend_combo.setCurrentIndex(selector.backend_combo.findData("vm"))
        selector.apply_button.click()
        selector.machine_combo.setCurrentIndex(selector.machine_combo.findData("half"))
        window.close()

        for name in (MACHINE_ID_ENV, LEGACY_MACHINE_ID_ENV, CONTROL_BACKEND_ENV, LEGACY_CONTROL_BACKEND_ENV):
            os.environ.pop(name, None)
        window = window_type()
        selector = window.runtime_selector
        if (selector.current_machine_id(), selector.current_control_backend()) != ("irfel", "vm"):
            raise AssertionError("Launcher did not restore the last applied runtime in the selector.")
        if (window.machine_profile.machine.id, window.control_backend) != ("irfel", "vm"):
            raise AssertionError("Launcher did not activate the restored runtime.")

    window.close()
    qt_app.processEvents()
    print(f"PASS {app_name}")


def _run_parent(selected_apps: list[str]) -> None:
    _require_offscreen_plugin()
    mpl_config_dir = Path(tempfile.gettempdir()) / "half_linac_gui_smoke_mpl"
    mpl_config_dir.mkdir(parents=True, exist_ok=True)

    env = os.environ.copy()
    env.update(
        {
            "QT_QPA_PLATFORM": "offscreen",
            "MPLCONFIGDIR": str(mpl_config_dir),
            "PYTHONPATH": os.pathsep.join(
                path for path in (str(REPO_PARENT), env.get("PYTHONPATH", "")) if path
            ),
            "HALF_LINAC_MACHINE_ID": "half",
            "HALF_LINAC_CONTROL_BACKEND": "vm",
            "HALF_MACHINE_ID": "half",
            "HALF_CONTROL_BACKEND": "vm",
            "EPICS_CA_AUTO_ADDR_LIST": "NO",
            "EPICS_CA_ADDR_LIST": "127.0.0.1",
        }
    )

    failures: list[str] = []
    for app_name in selected_apps:
        spec = GUI_SMOKE_SPECS[app_name]
        app_env = env.copy()
        app_env.update(
            {
                "HALF_LINAC_MACHINE_ID": spec.machine_id,
                "HALF_LINAC_CONTROL_BACKEND": spec.control_backend,
                "HALF_MACHINE_ID": spec.machine_id,
                "HALF_CONTROL_BACKEND": spec.control_backend,
            }
        )
        try:
            result = subprocess.run(
                [sys.executable, str(Path(__file__).resolve()), "--app", app_name],
                cwd=REPO_ROOT,
                env=app_env,
                capture_output=True,
                text=True,
                timeout=45,
                check=False,
            )
        except subprocess.TimeoutExpired as exc:
            failures.append(app_name)
            print(f"FAIL {app_name}: timed out after 45 seconds", file=sys.stderr)
            if exc.stdout:
                print(exc.stdout.rstrip(), file=sys.stderr)
            if exc.stderr:
                print(exc.stderr.rstrip(), file=sys.stderr)
            continue
        if result.returncode == 0:
            print(result.stdout.strip())
            continue
        failures.append(app_name)
        print(f"FAIL {app_name}", file=sys.stderr)
        if result.stdout.strip():
            print(result.stdout.rstrip(), file=sys.stderr)
        if result.stderr.strip():
            print(result.stderr.rstrip(), file=sys.stderr)

    if failures:
        raise SystemExit(f"GUI smoke failed: {', '.join(failures)}")
    print(f"GUI layout smoke passed for {len(selected_apps)} app(s).")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--app", choices=tuple(GUI_SMOKE_SPECS), help=argparse.SUPPRESS)
    parser.add_argument(
        "apps",
        nargs="*",
        help="Optional subset of apps; the default checks every supported app.",
    )
    args = parser.parse_args()

    if args.app:
        from PyQt5.QtCore import QSettings

        with tempfile.TemporaryDirectory(prefix="half_linac_gui_settings_") as settings_dir:
            QSettings.setPath(QSettings.IniFormat, QSettings.UserScope, settings_dir)
            _run_child(args.app)
        return 0

    unknown_apps = sorted(set(args.apps) - set(GUI_SMOKE_SPECS))
    if unknown_apps:
        parser.error(
            "unknown app(s): "
            + ", ".join(unknown_apps)
            + "; choose from "
            + ", ".join(GUI_SMOKE_SPECS)
        )
    selected_apps = args.apps or list(GUI_SMOKE_SPECS)
    _run_parent(selected_apps)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
