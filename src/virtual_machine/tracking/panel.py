"""VM beam-source controls for a configured tracking chain."""
from pathlib import Path

from PyQt5.QtCore import Qt, pyqtSignal
from PyQt5.QtWidgets import QCheckBox, QFileDialog, QFormLayout, QGroupBox, QHBoxLayout, QLabel, QLineEdit, QPushButton, QToolButton, QVBoxLayout, QWidget

from half_linac.src.shared.runtime_state import read_runtime_state, write_runtime_state
from half_linac.src.virtual_machine.workbench_data import observation_dir
from .chain import chain_signature, load_adapter, resolve_settings
from .jobs import ACTIVE, PENDING, clear_request, configuration, on_line, submit


def _read(path):
    try:
        return read_runtime_state(path)
    except (OSError, ValueError):
        return {}


class TrackingPanel(QWidget):
    layout_changed = pyqtSignal()

    def __init__(self, runtime, parent=None):
        super().__init__(parent)
        self.runtime = runtime
        self.config = configuration(runtime)
        self.signature = chain_signature(self.config)
        self.root = observation_dir(runtime.vm.runtime_json) / "tracking"
        self.form = QFormLayout(self)
        self.form.setContentsMargins(0, 0, 0, 0)
        self.form.setRowWrapPolicy(QFormLayout.WrapAllRows)
        self.form.setFieldGrowthPolicy(QFormLayout.AllNonFixedFieldsGrow)
        self.resources_toggle = QToolButton()
        self.resources_toggle.setText("Model resource directories")
        self.resources_toggle.setToolButtonStyle(Qt.ToolButtonTextBesideIcon)
        self.resources_toggle.setArrowType(Qt.RightArrow)
        self.resources_toggle.setCheckable(True)
        self.resources = QWidget()
        resources = QVBoxLayout(self.resources)
        resources.setContentsMargins(0, 0, 0, 0)
        self.form.addRow(self.resources_toggle)
        self.form.addRow(self.resources)
        self.resources_toggle.toggled.connect(self.resources.setVisible)
        self.resources_toggle.toggled.connect(
            lambda opened: self.resources_toggle.setArrowType(Qt.DownArrow if opened else Qt.RightArrow))
        self.resources_toggle.toggled.connect(self.layout_changed)
        self.edits = {}
        self.overrides = {}
        self.adapters = {}
        custom_forms = {}
        self.load_error = None
        draft = _read(self.root / "draft.json")
        for index, stage in enumerate(self.config["stages"]):
            key = str(index)
            try:
                adapter = load_adapter(stage["kind"])
                if not callable(getattr(adapter, "describe", None)) or not callable(getattr(adapter, "run", None)):
                    raise ValueError(f"Invalid tracking adapter {stage['kind']}")
            except (ImportError, ValueError) as error:
                self.load_error = str(error)
                break
            self.adapters[key] = adapter
            defaults = resolve_settings(stage)
            numerical_form = None
            for name, label, default, kind in getattr(adapter, "fields", lambda: [])():
                saved = draft.get(key, {})
                value = saved.get(name, defaults.get(name, default))
                if kind == "directory" and not value:
                    value = defaults.get(name, default)
                edit = QLineEdit(str(value))
                if kind != "directory":
                    edit.setAlignment(Qt.AlignRight)
                    edit.setMinimumWidth(100)
                self.edits[key, name] = edit
                edit.editingFinished.connect(self.save_draft)
                if kind == "directory":
                    resources.addWidget(QLabel(label))
                    row = QHBoxLayout()
                    row.addWidget(edit, 1)
                    browse = QToolButton()
                    browse.setText("Browse…")
                    browse.setMinimumWidth(82)
                    browse.clicked.connect(lambda _, e=edit: self.browse(e))
                    row.addWidget(browse)
                    resources.addLayout(row)
                elif kind == "numerical":
                    if numerical_form is None:
                        numerical = QGroupBox("Numerical settings")
                        numerical_form = QFormLayout(numerical)
                        numerical_form.setRowWrapPolicy(QFormLayout.WrapLongRows)
                        numerical_form.setFieldGrowthPolicy(QFormLayout.AllNonFixedFieldsGrow)
                        self.form.addRow(numerical)
                    edit.setPlaceholderText(str(default))
                    edit.setToolTip("2–40,000 input macroparticles. Lower counts increase statistical noise; total source charge is preserved.")
                    numerical_form.addRow(label, edit)
                else:
                    if key not in self.overrides:
                        override = QCheckBox("Custom working point")
                        override.setChecked(bool(saved.get("_custom")))
                        self.overrides[key] = override
                        self.form.addRow(override)
                        override.toggled.connect(self.save_draft)
                        custom = QWidget()
                        custom.setVisible(override.isChecked())
                        custom_form = QFormLayout(custom)
                        custom_form.setContentsMargins(0, 0, 0, 0)
                        custom_form.setRowWrapPolicy(QFormLayout.WrapLongRows)
                        custom_form.setFieldGrowthPolicy(QFormLayout.AllNonFixedFieldsGrow)
                        custom_forms[key] = custom_form
                        self.form.addRow(custom)
                        override.toggled.connect(custom.setVisible)
                    toggle = self.overrides[key]
                    edit.setEnabled(toggle.isChecked())
                    toggle.toggled.connect(edit.setEnabled)
                    edit.setPlaceholderText("Use model default")
                    field_label = QLabel(label)
                    field_label.setWordWrap(True)
                    field_label.setMinimumWidth(130)
                    field_label.setMaximumWidth(145)
                    field_label.setBuddy(edit)
                    custom_forms[key].addRow(field_label, edit)
                    for widget in (field_label, edit):
                        widget.setVisible(toggle.isChecked())
                        toggle.toggled.connect(widget.setVisible)
                    toggle.toggled.connect(self.layout_changed)
        self.resources_toggle.setChecked(any(
            not edit.text().strip() or not Path(edit.text().strip()).expanduser().is_dir()
            for (index, name), edit in self.edits.items()
            if name in self.config["stages"][int(index)].get("resources", {})))
        self.resources.setVisible(self.resources_toggle.isChecked())
        self.status_widget = QWidget()
        self.status_widget.setObjectName("trackingStatus")
        status = QFormLayout(self.status_widget)
        status.setContentsMargins(0, 0, 0, 0)
        status.setFieldGrowthPolicy(QFormLayout.AllNonFixedFieldsGrow)
        self.active = QLabel()
        self.active.setWordWrap(True)
        self.pending = QLabel()
        self.pending.setWordWrap(True)
        self.source_label = QLabel("Configured source")
        status.addRow(self.source_label, self.active)
        pending_row = QHBoxLayout()
        pending_row.addWidget(self.pending, 1)
        self.cancel = QPushButton("Cancel pending job")
        self.cancel.setStyleSheet("min-height: 24px; padding: 3px 8px; font-size: 12px;")
        self.cancel.clicked.connect(self.cancel_job)
        pending_row.addWidget(self.cancel)
        self.job_label = QLabel("Upstream job")
        status.addRow(self.job_label, pending_row)
        for widget in (self.job_label, self.pending, self.cancel):
            widget.hide()
        self.form.addRow(self.status_widget)
        self.token = None
        self.last_submitted_id = None
        self.setToolTip("\n".join(a.HANDOFF_NOTE for a in self.adapters.values() if hasattr(a, "HANDOFF_NOTE")))

    def browse(self, edit):
        path = QFileDialog.getExistingDirectory(self, "Model resource directory", edit.text())
        if path:
            edit.setText(path)
            self.save_draft()

    def settings(self, *, draft=False):
        values = {}
        for (index, name), edit in self.edits.items():
            if draft or edit.isEnabled():
                values.setdefault(index, {})[name] = edit.text().strip()
        if draft:
            for index, toggle in self.overrides.items():
                values.setdefault(index, {})["_custom"] = toggle.isChecked()
        return values

    def save_draft(self):
        write_runtime_state(self.root / "draft.json", self.settings(draft=True))

    def submit_job(self):
        settings = self.settings()
        for index, adapter in self.adapters.items():
            if hasattr(adapter, "validate"):
                stage = self.config["stages"][int(index)]
                adapter.validate(resolve_settings(stage, settings.get(index)))
        self.save_draft()
        self.last_submitted_id = submit(self.runtime, settings)
        return self.last_submitted_id

    def cancel_job(self):
        if self.token:
            clear_request(self.runtime.vm.runtime_json, self.token)

    def summary(self, record):
        if record.get("chain", self.signature) != self.signature:
            return f"Tracking beam · {record['id'][:8]} (configuration changed)"
        details = [self.config["label"], record["id"][:8]]
        for index, adapter in self.adapters.items():
            if hasattr(adapter, "summary"):
                details.append(adapter.summary(record["settings"].get(index, {})))
        return " · ".join(filter(None, details))

    def refresh(self, state, phase=None, *, running=True, frame_state=None, tracking_selected=False):
        source = frame_state if running and frame_state is not None else state
        self.source_label.setText("Active beam" if running and frame_state is not None else "Configured source")
        active, pending = source.get(ACTIVE), state.get(PENDING)
        tooltip = ""
        if tracking_selected and frame_state is None and not active:
            label = f"{self.config['label']} · {self.config['line']} (selected)"
        elif not source:
            label = "Waiting for VM state"
        elif active:
            label = self.summary(active)
            stages = active.get("stages", [])
            if stages and stages[-1].get("handoff"):
                handoff = stages[-1]["handoff"]
                source = {"cached": "from cache", "computed": "newly computed"}[stages[-1]["preparation"]]
                label += (f"\n{handoff['boundary']} ({source}) · p_ref {handoff['p_ref_mev_c']:.4g} MeV/c"
                          f" · |Q| {handoff['charge_magnitude_pc']:.4g} pC"
                          f" · RMS x/y {handoff['sigma_x_mm']:.4g} / {handoff['sigma_y_mm']:.4g} mm")
                tooltip = "\n".join(f"{stage['kind']}: {stage['preparation']}" for stage in stages)
                if "macroparticles" in handoff:
                    tooltip += f"\nMacroparticles at handoff: {handoff['macroparticles']:,}"
        elif running and phase == "Waiting for entrance beam":
            label = phase
        else:
            control = source.get("control", {})
            label = "SDDS beam → ELEGANT" if "sdds_beam" in control else "Generated bunch → ELEGANT"
        self.active.setText(label)
        self.active.setToolTip(tooltip)
        self.token = pending["id"] if pending else None
        if not running:
            self.last_submitted_id = None
        elif self.token:
            self.last_submitted_id = self.token
        self.cancel.setVisible(bool(running and pending))
        self.cancel.setEnabled(bool(running and pending))
        status = _read(self.root / "status.json") if running else {}
        ended = (status.get("phase") in ("Failed", "Cancelled")
                 and self.last_submitted_id is not None and status.get("id") == self.last_submitted_id)
        show_job = bool(self.load_error or (running and pending) or ended)
        self.job_label.setVisible(show_job)
        self.pending.setVisible(show_job)
        if self.load_error:
            self.pending.setText(self.load_error)
            return False
        if pending:
            message = status.get("message", "") if status.get("id") == self.token else "Queued"
            self.pending.setText(f"{self.summary(pending)} · {message}")
        elif ended:
            self.pending.setText(f"{status['phase']} · {status['message']}")
        else:
            self.pending.setText("Idle")
        return not pending and on_line(self.config, state)
