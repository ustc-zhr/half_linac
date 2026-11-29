from __future__ import annotations

from datetime import datetime
import json
from pathlib import Path
import time
from uuid import uuid4

from PyQt5.QtCore import Qt, QThread, pyqtSignal
from PyQt5.QtWidgets import (
    QApplication, QButtonGroup, QDialog, QFrame, QGridLayout, QHBoxLayout, QLabel,
    QMessageBox, QPushButton, QSizePolicy, QStackedWidget, QToolButton, QVBoxLayout,
    QWidget,
)

from half_linac.src.apps.magnet_cycle.runner import Stopped
from half_linac.src.shared.machine_profile import new_app_run_dir

from .profile_runtime import SHUTDOWN, STARTUP
from .workflow import EpicsMachineIO, RunControl, SimulatedMachineIO, Workflow


STEPS = {
    STARTUP: (
        ("hv_on", "Turn on high voltage"),
        ("valve_open", "Open vacuum valve 1"),
        ("cycle", "Run Magnet Cycle"),
        ("timing_on", "Enable electron gun timing"),
    ),
    SHUTDOWN: (
        ("timing_off", "Disable electron gun timing"),
        ("hv_off", "Turn off high voltage"),
        ("zero", "Ramp magnets to zero"),
        ("valve_close", "Close vacuum valve 1"),
    ),
}

CONFIRMATIONS = {
    "valve_open": "Valve is open",
    "valve_close": "Valve is closed",
    "timing_on": "Enable gun timing",
    "fct": "Confirm no beam on FCT",
}

ACTIONS = {
    STARTUP: ("Startup", "Start Up"),
    SHUTDOWN: ("Shutdown", "Shut Down"),
}

STEP_NOTES = {
    "valve_open": "Manual",
    "valve_close": "Manual",
    "timing_on": "Confirm",
    "timing_off": "FCT check",
}


class Worker(QThread):
    update = pyqtSignal(str, str, object)
    outcome = pyqtSignal(str, object, str, object)

    def __init__(self, runtime, plan, simulator, parent):
        super().__init__(parent)
        self.runtime = runtime
        self.plan = plan
        self.simulator = simulator
        self.control = RunControl()

    def run(self):
        folder = None
        workflow = None
        state, message = "Complete", "Workflow complete."
        try:
            folder = new_app_run_dir(
                Path(__file__).parent, self.runtime.context, kind=self.plan.action,
                suffix=uuid4().hex[:8],
            )
            folder.mkdir(parents=True, exist_ok=False)
            with (folder / "events.jsonl").open("w", encoding="utf-8") as stream:
                def record(event):
                    stream.write(json.dumps({"time": time.time(), **event}) + "\n")
                    stream.flush()

                record({"event": "run_started", "action": self.plan.action,
                        "machine": self.runtime.context.machine.id, "simulated": self.runtime.simulated})
                try:
                    io = self.simulator if self.runtime.simulated else EpicsMachineIO()
                    try:
                        workflow = Workflow(self.runtime, self.plan, io, self.control, self.update.emit, record)
                        workflow.run()
                    finally:
                        io.close()
                except Stopped as exc:
                    state, message = "Cancelled", str(exc)
                except Exception as exc:
                    state, message = "Failed", str(exc)
                record({"event": "run_finished", "state": state, "detail": message,
                        "step": workflow.step if workflow else None})
        except Exception as exc:
            state, message = "Failed", str(exc)
        log = folder / "events.jsonl" if folder is not None else None
        self.outcome.emit(state, workflow.step if workflow else None, message,
                          log if log is not None and log.is_file() else None)


class StartupShutdownWindow(QDialog):
    busy_changed = pyqtSignal(bool)

    def __init__(self, runtime, palette, parent=None):
        super().__init__(parent)
        self.runtime = runtime
        self.worker = None
        self.pending_gate = None
        self.pending_step = None
        self.last_runs = {}
        self.simulator = SimulatedMachineIO(runtime) if runtime.simulated else None
        self.plans = {}
        self.blocked = {}
        for action in STEPS:
            try:
                self.plans[action] = runtime.plan(action)
            except (ValueError, TypeError) as exc:
                self.blocked[action] = str(exc)

        self.setWindowTitle("HALF Linac · Machine Start/Stop")
        self.setModal(False)
        self.setObjectName("startupShutdown")
        self._build_ui()
        self.ensurePolished()
        self.apply_theme(palette)
        self.resize(600, self.sizeHint().height())

    @property
    def busy(self):
        return self.worker is not None

    def _build_ui(self):
        layout = QVBoxLayout(self)
        layout.setContentsMargins(16, 16, 16, 16)
        layout.setSpacing(12)

        header = QHBoxLayout()
        title = QLabel("Machine Start/Stop", self)
        title.setObjectName("startStopTitle")
        header.addWidget(title)
        header.addStretch()
        self.mode_label = QLabel("VM SIMULATION" if self.runtime.simulated else "REAL MACHINE", self)
        self.mode_label.setObjectName("startStopMode")
        self.mode_label.setProperty("real", not self.runtime.simulated)
        header.addWidget(self.mode_label, 0, Qt.AlignVCenter)
        layout.addLayout(header)

        selector = QFrame(self)
        selector.setObjectName("startStopSelector")
        buttons = QHBoxLayout(selector)
        buttons.setContentsMargins(3, 3, 3, 3)
        buttons.setSpacing(4)
        self.workflow_buttons = {}
        group = QButtonGroup(self)
        for action, (label, _) in ACTIONS.items():
            button = QPushButton(label, selector)
            button.setProperty("workflowTab", True)
            button.setAutoDefault(False)
            button.setCheckable(True)
            button.clicked.connect(lambda _checked, mode=action: self._select_workflow(mode))
            group.addButton(button)
            self.workflow_buttons[action] = button
            buttons.addWidget(button, 1)
        layout.addWidget(selector)

        steps_panel = QFrame(self)
        steps_panel.setObjectName("startStopSteps")
        steps_layout = QVBoxLayout(steps_panel)
        steps_layout.setContentsMargins(5, 5, 5, 5)
        self.step_stack = QStackedWidget(steps_panel)
        self.step_pages = {}
        self.step_rows = {}
        for action, steps in STEPS.items():
            page = QWidget(self.step_stack)
            rows = QVBoxLayout(page)
            rows.setContentsMargins(0, 0, 0, 0)
            rows.setSpacing(2)
            for index, (key, label) in enumerate(steps, 1):
                row = QFrame(page)
                row.setObjectName("startStopStep")
                grid = QGridLayout(row)
                grid.setContentsMargins(9, 6, 9, 6)
                grid.setHorizontalSpacing(10)
                grid.setVerticalSpacing(4)
                grid.setColumnStretch(1, 1)
                number = QLabel(f"{index:02d}", row)
                number.setObjectName("startStopStepNumber")
                name = QLabel(label, row)
                name.setObjectName("startStopStepTitle")
                state = QLabel(STEP_NOTES.get(key, ""), row)
                state.setProperty("styleRole", "stepStatus")
                detail = QLabel(row)
                detail.setWordWrap(True)
                detail.setTextFormat(Qt.PlainText)
                detail.setObjectName("startStopDetail")
                detail.hide()
                grid.addWidget(number, 0, 0, Qt.AlignTop)
                grid.addWidget(name, 0, 1)
                grid.addWidget(state, 0, 2, Qt.AlignRight)
                grid.addWidget(detail, 1, 1, 1, 2)
                rows.addWidget(row)
                self.step_rows[key] = (row, state, detail)
            rows.addStretch()
            self.step_pages[action] = page
            self.step_stack.addWidget(page)
        steps_layout.addWidget(self.step_stack)
        layout.addWidget(steps_panel, 1)

        signals_panel = QFrame(self)
        signals_panel.setObjectName("startStopSignals")
        signals = QHBoxLayout(signals_panel)
        signals.setContentsMargins(12, 8, 12, 8)
        signals.setSpacing(12)
        for name, title, value in (
            ("gun", "Electron Gun HV", "Set — · Readback —"),
            ("timing", "Gun Timing", "Actual state unknown"),
            ("fct", "FCT1", "Awaiting data"),
        ):
            panel = QWidget(signals_panel)
            column = QVBoxLayout(panel)
            column.setContentsMargins(0, 0, 0, 0)
            column.setSpacing(3)
            heading = QLabel(title, panel)
            heading.setObjectName("startStopSignalTitle")
            label = QLabel(value, panel)
            label.setWordWrap(True)
            label.setTextFormat(Qt.PlainText)
            label.setAlignment(Qt.AlignLeft | Qt.AlignTop)
            column.addWidget(heading)
            column.addWidget(label, 1)
            signals.addWidget(panel, 1)
            setattr(self, f"{name}_label", label)
            if name == "fct":
                self.fct_panel = panel
        layout.addWidget(signals_panel)

        actions = QHBoxLayout()
        actions.setSpacing(8)
        self.message = QLabel(self)
        self.message.setProperty("styleRole", "message")
        self.message.setWordWrap(True)
        self.message.setTextFormat(Qt.PlainText)
        self.message.setTextInteractionFlags(Qt.TextSelectableByMouse)
        self.message.setSizePolicy(QSizePolicy.Ignored, QSizePolicy.Preferred)
        actions.addWidget(self.message, 1)

        self.log_button = QToolButton(self)
        self.log_button.setObjectName("startStopLog")
        self.log_button.setText("Copy Log Path")
        self.log_button.clicked.connect(self._copy_log_path)
        self.log_button.hide()
        actions.addWidget(self.log_button)

        self.run_button = QPushButton(self)
        self.run_button.setProperty("primaryAction", True)
        self.run_button.setAutoDefault(False)
        self.run_button.clicked.connect(lambda: self._start(self.action))
        actions.addWidget(self.run_button)

        self.cancel_button = QPushButton("Cancel Run", self)
        self.cancel_button.setAutoDefault(False)
        self.cancel_button.clicked.connect(self._cancel)
        actions.addWidget(self.cancel_button)
        self.confirm_button = QPushButton(self)
        self.confirm_button.setProperty("primaryAction", True)
        self.confirm_button.setAutoDefault(False)
        self.confirm_button.clicked.connect(self._confirm)
        actions.addWidget(self.confirm_button)
        self.cancel_button.hide()
        self.confirm_button.hide()
        layout.addLayout(actions)
        self._select_workflow(next(iter(self.plans), STARTUP))

    def apply_theme(self, palette):
        danger = "#ef8a7e" if palette["window_bg"] == "#0f1519" else "#b91c1c"
        self.setStyleSheet(f"""
            QDialog#startupShutdown {{
                background: {palette['window_bg']};
                font-family: "IBM Plex Sans", "Source Han Sans SC", "Segoe UI", sans-serif;
                font-size: 12px;
            }}
            QLabel, QStackedWidget {{ background: transparent; border: none; padding: 0; }}
            QLabel {{ color: {palette['window_fg']}; font-size: 12px; }}
            QLabel#startStopTitle {{ color: {palette['title_fg']}; font-size: 21px; font-weight: 700; }}
            QLabel#startStopMode {{
                background: {palette['status_strip_bg']}; border: 1px solid {palette['status_strip_border']};
                border-radius: 6px; color: {palette['metric_active_fg']};
                font-size: 10px; font-weight: 700; padding: 4px 7px;
            }}
            QLabel#startStopMode[real="true"] {{ color: {palette['metric_warning_fg']}; }}
            QFrame#startStopSelector, QFrame#startStopSteps, QFrame#startStopSignals {{
                background: {palette['status_strip_bg']}; border: 1px solid {palette['status_strip_border']};
                border-radius: 8px;
            }}
            QFrame#startStopStep {{ background: transparent; border: 1px solid transparent; border-radius: 6px; }}
            QFrame#startStopStep[tone="running"] {{
                background: {palette['summary_panel_bg']}; border-color: {palette['button_border']};
            }}
            QFrame#startStopStep[tone="warning"] {{
                background: {palette['summary_panel_bg']}; border-color: {palette['metric_warning_fg']};
            }}
            QFrame#startStopStep[tone="danger"] {{
                background: {palette['summary_panel_bg']}; border-color: {danger};
            }}
            QLabel#startStopStepNumber, QLabel#startStopSignalTitle, QLabel[styleRole="stepStatus"] {{
                color: {palette['subtitle_fg']}; font-size: 11px; font-weight: 700;
            }}
            QLabel#startStopDetail, QLabel[styleRole="message"] {{ color: {palette['subtitle_fg']}; }}
            QLabel[tone="running"] {{ color: {palette['metric_smoke_fg']}; }}
            QLabel[tone="success"] {{ color: {palette['metric_active_fg']}; }}
            QLabel[tone="warning"] {{ color: {palette['metric_warning_fg']}; }}
            QLabel[tone="danger"] {{ color: {danger}; }}
            QPushButton {{
                background: {palette['button_bg']}; color: {palette['button_fg']};
                border: 1px solid {palette['button_border']}; border-radius: 7px;
                font-size: 12px; font-weight: 700; min-height: 31px; max-height: 31px; padding: 0 12px;
            }}
            QPushButton:disabled {{
                background: {palette['button_disabled_bg']}; color: {palette['button_disabled_fg']};
                border-color: {palette['button_disabled_border']};
            }}
            QPushButton[workflowTab="true"] {{
                background: transparent; border-color: transparent; color: {palette['subtitle_fg']};
                min-height: 27px; max-height: 27px; border-radius: 5px;
            }}
            QPushButton[workflowTab="true"]:checked {{
                background: {palette['nav_active_bg']}; color: {palette['nav_active_fg']};
            }}
            QPushButton[primaryAction="true"]:enabled {{
                background: {palette['button_running_bg']}; border-color: {palette['button_running_border']};
                color: {palette['button_running_fg']};
            }}
            QPushButton:hover:enabled {{ background: {palette['button_hover_bg']}; }}
            QPushButton:pressed:enabled {{ background: {palette['button_pressed_bg']}; }}
            QToolButton#startStopLog {{
                background: transparent; border: 1px solid transparent; border-radius: 5px;
                color: {palette['metric_active_fg']}; font-size: 11px; padding: 4px;
            }}
            QToolButton#startStopLog:hover {{ background: {palette['button_hover_bg']}; }}
            QPushButton:focus, QToolButton#startStopLog:focus {{ border-color: {palette['metric_smoke_fg']}; }}
        """)

    @staticmethod
    def _set_tone(widget, tone):
        if widget.property("tone") != tone:
            widget.setProperty("tone", tone)
            widget.style().unpolish(widget)
            widget.style().polish(widget)
            widget.update()

    def _select_workflow(self, action):
        if self.busy:
            return
        self.action = action
        self.workflow_buttons[action].setChecked(True)
        self.step_stack.setCurrentWidget(self.step_pages[action])
        self.fct_panel.setVisible(action == SHUTDOWN)
        self.run_button.setText(ACTIONS[action][1])
        self.run_button.setEnabled(action in self.plans)
        self.run_button.setToolTip(self.blocked.get(action, ""))
        self._restore_footer()

    def _set_message(self, text, tone="neutral"):
        self.message.setText(text)
        self._set_tone(self.message, tone)

    def _restore_footer(self):
        reason = self.blocked.get(self.action, "")
        default = (reason, "warning" if reason else "neutral", None)
        message, tone, log = self.last_runs.get(self.action, default)
        self._set_message(message, tone)
        self.log_button.setVisible(log is not None)
        self.log_button.setText("Copy Log Path")
        self.log_button.setToolTip(str(log) if log is not None else "")

    def _copy_log_path(self):
        log = self.last_runs[self.action][2]
        if log is not None:
            QApplication.clipboard().setText(str(log))
            self.log_button.setText("Copied")

    def _start(self, action):
        if self.busy or action != self.action or action not in self.plans:
            return
        plan = self.plans[action]
        if not self.runtime.simulated:
            title = ACTIONS[action][1]
            if action == STARTUP:
                magnet_count = sum(len(group.magnets) for group in plan.cycle_groups)
                magnet_summary = f"Cycle {magnet_count} magnets using the daily preset."
            else:
                magnet_summary = f"Ramp {len(self.runtime.magnets)} magnets to zero."
            modulator_count = len(self.runtime.modulators)
            answer = QMessageBox.question(
                self, title,
                f"Start the {title.lower()} workflow on the real HALF machine?\n\n"
                f"Switch HV for {modulator_count} modulators and the electron gun.\n"
                f"{magnet_summary}",
                QMessageBox.Yes | QMessageBox.No, QMessageBox.No,
            )
            if answer != QMessageBox.Yes:
                return
        for key, _ in STEPS[action]:
            self._show_step(key, "Pending", "")
        if action == SHUTDOWN:
            self.fct_label.setText("Awaiting data")
            self.fct_label.setToolTip("")
            self._set_tone(self.fct_label, "neutral")
        self._set_message(f"{ACTIONS[action][0]} in progress")
        self.log_button.hide()
        self.run_button.setEnabled(False)
        self.run_button.hide()
        worker = Worker(self.runtime, plan, self.simulator, self)
        self.worker = worker
        worker.update.connect(self._on_update)
        worker.outcome.connect(self._on_outcome)
        worker.finished.connect(self._worker_finished)
        for button in self.workflow_buttons.values():
            button.setEnabled(False)
        self.cancel_button.setEnabled(True)
        self.cancel_button.show()
        self.busy_changed.emit(True)
        worker.start()

    def _on_update(self, kind, key, payload):
        if kind == "confirm":
            if self.worker.control.stop.is_set():
                return
            step, detail = payload
            self.pending_gate = key
            self.pending_step = step
            self.confirm_button.setText(CONFIRMATIONS[key])
            self.confirm_button.show()
            self._show_step(step, "Awaiting confirmation", detail)
        elif kind == "step":
            self._show_step(key, *payload)
        elif kind == "detail":
            self._show_step(key, "Running", payload)
        elif key == "voltage":
            self.gun_label.setText(payload)
        elif key == "timing":
            self.timing_label.setText(payload)
        elif key == "fct":
            if "error" in payload:
                self.fct_label.setText("Unknown · Check original display")
                self.fct_label.setToolTip(payload["error"])
                self._set_tone(self.fct_label, "warning")
            else:
                timestamp = datetime.fromtimestamp(payload["timestamp"]).strftime("%H:%M:%S")
                self.fct_label.setText(f"{payload['value']:g} · Updated {timestamp}")
                self.fct_label.setToolTip("")
                self._set_tone(self.fct_label, "neutral")

    def _show_step(self, step, state, detail):
        row, state_label, detail_label = self.step_rows[step]
        tone = {
            "Running": "running",
            "Awaiting confirmation": "warning",
            "Complete": "success",
            "Failed": "danger",
            "Cancelled": "warning",
        }.get(state, "neutral")
        state_label.setText(state)
        detail_label.setText(detail)
        detail_label.setVisible(bool(detail))
        self._set_tone(row, tone)
        self._set_tone(state_label, tone)

    def _confirm(self):
        if self.worker is not None and self.worker.control.confirm(self.pending_gate):
            self._show_step(self.pending_step, "Running", "")
            self.pending_gate = None
            self.pending_step = None
            self.confirm_button.hide()

    def _cancel(self):
        if self.worker is not None:
            self.worker.control.cancel()
            if self.pending_step is not None:
                self._show_step(self.pending_step, "Cancelling", "")
            self.pending_gate = None
            self.pending_step = None
            self.confirm_button.hide()
            self.cancel_button.setEnabled(False)
            self._set_message("Cancelling…", "warning")

    def _on_outcome(self, state, step, message, log):
        if step is not None and state != "Complete":
            self._show_step(step, state, self.step_rows[step][2].text())
        tone = {"Complete": "success", "Cancelled": "warning", "Failed": "danger"}[state]
        self.last_runs[self.action] = (message, tone, log)
        self._restore_footer()

    def _worker_finished(self):
        worker, self.worker = self.worker, None
        worker.deleteLater()
        self.pending_gate = None
        self.pending_step = None
        self.confirm_button.hide()
        self.cancel_button.hide()
        self.run_button.setEnabled(self.action in self.plans)
        self.run_button.show()
        for button in self.workflow_buttons.values():
            button.setEnabled(True)
        self.busy_changed.emit(False)

    def reject(self):
        if self.busy:
            self._set_message("Cancel the run and wait for it to stop before closing this window.", "warning")
            return
        super().reject()

    def closeEvent(self, event):
        if self.busy:
            self.reject()
            event.ignore()
            return
        super().closeEvent(event)
