"""VM beam-source controls for a configured tracking chain."""
from pathlib import Path
from copy import deepcopy
from decimal import Decimal, InvalidOperation

from PyQt5.QtCore import Qt, pyqtSignal
from PyQt5.QtWidgets import QCheckBox, QFileDialog, QFormLayout, QGroupBox, QHBoxLayout, QLabel, QLineEdit, QPushButton, QToolButton, QVBoxLayout, QWidget

from half_linac.src.shared.runtime_state import read_runtime_state, write_runtime_state
from half_linac.src.virtual_machine.workbench_data import observation_dir
from .chain import chain_signature, load_adapter, resolve_settings
from .jobs import ACTIVE, PENDING, clear_request, configuration, on_line, submit
from .job_details import JobDetails, elapsed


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
        self.field_info = {}
        self._reference_settings = None
        self._loading_current = False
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
                self.field_info[key, name] = (label, default, kind)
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
                elif kind == 'source':
                    edit.setPlaceholderText('P0 ≈ 522.374 pC')
                    edit.setToolTip('Positive emitted charge magnitude in pC. Empty uses the original P0 charge. '
                                    'Sets the source current for space charge; the transmitted exit charge depends on losses and the phase gate.')
                    row = QHBoxLayout()
                    caption = QLabel(label)
                    caption.setMinimumWidth(145)
                    caption.setBuddy(edit)
                    row.addWidget(caption)
                    row.addWidget(edit, 1)
                    self.form.addRow(row)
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
        self.pending.setTextFormat(Qt.PlainText)
        self.pending.setTextInteractionFlags(Qt.TextSelectableByMouse)
        self.source_label = QLabel("Configured source")
        status.addRow(self.source_label, self.active)
        pending_row = QHBoxLayout()
        pending_row.addWidget(self.pending, 1)
        self.cancel = QPushButton("Cancel pending job")
        self.cancel.setStyleSheet("min-height: 24px; padding: 3px 8px; font-size: 12px;")
        self.cancel.clicked.connect(self.cancel_job)
        pending_row.addWidget(self.cancel)
        self.details = QPushButton('Job details…')
        self.details.setToolTip('View this submission, its full status and available engine logs.')
        self.details.clicked.connect(self.show_job_details)
        pending_row.addWidget(self.details)
        self.job_label = QLabel("Upstream job")
        status.addRow(self.job_label, pending_row)
        for widget in (self.job_label, self.pending, self.cancel, self.details):
            widget.hide()
        self.form.addRow(self.status_widget)
        self.draft_row = QWidget()
        draft_layout = QVBoxLayout(self.draft_row)
        draft_layout.setContentsMargins(0, 0, 0, 0)
        draft_layout.setSpacing(4)
        self.draft_status = QLabel()
        self.draft_status.setObjectName('draftSummary')
        self.draft_status.setWordWrap(True)
        self.draft_status.setTextFormat(Qt.PlainText)
        self.load_current = QPushButton('Load current parameters')
        self.load_current.setToolTip('Replace the editing draft with the current beam parameters. Does not submit a job.')
        self.load_current.clicked.connect(self.load_current_settings)
        draft_layout.addWidget(self.draft_status)
        draft_layout.addWidget(self.load_current, 0, Qt.AlignLeft)
        self.form.addRow(self.draft_row)
        self.draft_row.hide()
        self._field_tooltips = {key: edit.toolTip() for key, edit in self.edits.items()}
        for edit in self.edits.values():
            edit.textChanged.connect(self._refresh_draft_status)
        for toggle in self.overrides.values():
            toggle.toggled.connect(self._refresh_draft_status)
        self.token = None
        self.last_submitted_id = None
        self.job_busy = False
        self._job_status = {}
        self._cancel_requested = None
        self.details_dialog = None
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
        if self._loading_current:
            return
        write_runtime_state(self.root / "draft.json", self.settings(draft=True))

    def _field_value(self, key, *, current=False):
        index, name = key
        _, default, kind = self.field_info[key]
        if current:
            saved = self._reference_settings.get(index, {})
            # Old records may omit resource locations; do not invent them.
            if kind == 'directory' and name not in saved:
                return None
            value = saved.get(name, default)
        else:
            value = self.edits[key].text().strip()
            if kind == 'value' and index in self.overrides and not self.overrides[index].isChecked():
                value = ''
        if kind == 'numerical' and value in ('', None):
            value = default
        return str('' if value is None else value)

    def _equivalent(self, key, left, right):
        kind = self.field_info[key][2]
        try:
            if kind == 'directory':
                index, name = key
                stage = self.config['stages'][int(index)]
                return resolve_settings(stage, {name: left}).get(name) == resolve_settings(stage, {name: right}).get(name)
            if kind == 'numerical':
                return int(left) == int(right)
            a, b = Decimal(left), Decimal(right)
            return a.is_finite() and b.is_finite() and a == b
        except (ValueError, InvalidOperation, OSError):
            return left == right

    def _refresh_draft_status(self, *args):
        if self._loading_current:
            return
        differences = []
        summaries = []
        for key, edit in self.edits.items():
            current = self._field_value(key, current=True) if self._reference_settings is not None else None
            draft = self._field_value(key)
            changed = current is not None and not self._equivalent(key, draft, current)
            if edit.property('draftChanged') != changed:
                edit.setProperty('draftChanged', changed)
                edit.style().unpolish(edit)
                edit.style().polish(edit)
                edit.update()
            tip = self._field_tooltips[key]
            if changed:
                label = self.field_info[key][0]
                detail = f'{label}: current {current or "model default"} → draft {draft or "model default"}'
                differences.append(detail)
                summaries.append(f'{label} differs' if self.field_info[key][2] == 'directory' else
                                 f'{label}: current {current or "model default"}')
                tip = '\n'.join(filter(None, (tip, 'Not applied · ' + detail)))
            edit.setToolTip(tip)
        text = ('Not applied · ' + summaries[0] if len(differences) == 1 else
                f'Not applied · {len(differences)} settings differ from the current beam')
        self.draft_status.setText(text if differences else '')
        self.draft_status.setToolTip('\n'.join(differences))
        visible = bool(differences)
        changed = self.draft_row.isHidden() == visible
        self.draft_row.setVisible(visible)
        if changed:
            self.layout_changed.emit()

    def load_current_settings(self):
        if self._reference_settings is None:
            return
        self._loading_current = True
        try:
            for key, edit in self.edits.items():
                value = self._field_value(key, current=True)
                if value is not None:
                    edit.setText(value)
            for index, toggle in self.overrides.items():
                custom = any(self._field_value(key, current=True) not in ('', None)
                             for key in self.edits if key[0] == index and self.field_info[key][2] == 'value')
                toggle.setChecked(custom)
        finally:
            self._loading_current = False
        self.save_draft()
        self._refresh_draft_status()
        self.layout_changed.emit()

    def submit_job(self):
        settings = self.settings()
        for index, adapter in self.adapters.items():
            if hasattr(adapter, "validate"):
                stage = self.config["stages"][int(index)]
                adapter.validate(resolve_settings(stage, settings.get(index)))
        self.save_draft()
        self.last_submitted_id = submit(self.runtime, settings)
        self._cancel_requested = None
        self._job_status = dict(id=self.last_submitted_id, settings=settings, phase='Queued', message='Waiting for the VM worker')
        return self.last_submitted_id

    def cancel_job(self):
        if self.token:
            try:
                removed = clear_request(self.runtime.vm.runtime_json, self.token)
            except (OSError, ValueError) as error:
                self.pending.setText(f'Cancellation failed: {error}')
                return
            if removed:
                self._cancel_requested = self.token
                self.cancel.setEnabled(False)
                self.pending.setText(f'{self.token[:8]} · Cancellation requested')

    def show_job_details(self):
        if not self._job_status:
            return
        if self.details_dialog is not None:
            self.details_dialog.close()
            self.details_dialog.deleteLater()
        self.details_dialog = JobDetails(self.root.parent, self._job_status, self)
        self.details_dialog.show()

    def summary(self, record):
        if record.get("chain", self.signature) != self.signature:
            return f"Tracking beam · {record['id'][:8]} (configuration changed)"
        details = [self.config["label"], record["id"][:8]]
        for index, adapter in self.adapters.items():
            if hasattr(adapter, "summary"):
                details.append(adapter.summary(record["settings"].get(index, {})))
        return " · ".join(filter(None, details))

    def refresh(self, state, phase=None, *, running=True, frame_state=None, tracking_selected=False, session=None):
        source = frame_state if running and frame_state is not None else state
        self.source_label.setText("Active beam" if running and frame_state is not None else "Configured source")
        active, pending = source.get(ACTIVE), state.get(PENDING)
        compatible = (active and active.get('chain', self.signature) == self.signature
                      and isinstance(active.get('settings'), dict)
                      and all(isinstance(value, dict) for value in active['settings'].values()))
        self._reference_settings = deepcopy(active['settings']) if compatible and not self.load_error else None
        self._refresh_draft_status()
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
        return self._refresh_job(state, (frame_state or {}).get(ACTIVE), pending, running, session)

    def _refresh_job(self, state, active, pending, running, session):
        self.token = pending["id"] if pending else None
        if self.token:
            self.last_submitted_id = self.token
        status = _read(self.root / 'status.json')
        matching = status.get('id') and (status['id'] == self.last_submitted_id
                   or (self.last_submitted_id is None and status.get('chain') == self.signature))
        if pending:
            job = dict(pending, phase='Queued', message='Waiting for the VM worker')
            if status.get('id') == self.token and (not running or not session or status.get('worker_session') == session):
                job.update(status)
        elif matching:
            job = dict(status)
        elif self._cancel_requested and self._job_status.get('id') == self._cancel_requested:
            job = dict(self._job_status, phase='Withdrawn', message='Cancellation requested; request removed')
        else:
            job = {}
        terminal = job.get('phase') in ('Active', 'Failed', 'Cancelled', 'Withdrawn')
        current_worker = not session or job.get('worker_session') == session
        cancelling = bool(running and current_worker and job and not pending and not terminal)
        self.job_busy = bool(pending or cancelling)
        if job:
            self._job_status = job
        self.cancel.setVisible(bool(running and pending))
        self.cancel.setEnabled(bool(running and pending and self._cancel_requested != self.token))
        show_job = bool(self.load_error or job)
        self.job_label.setVisible(show_job)
        self.pending.setVisible(show_job)
        self.details.setVisible(bool(job) and not self.load_error)
        self.job_label.setText('Last job' if terminal or not running or not pending else 'Upstream job')
        if self.load_error:
            self.pending.setText(self.load_error)
            return False
        if job:
            phase = job.get('phase', 'Queued')
            if phase == 'Active':
                phase = 'Completed · Beam active' if running and (active or {}).get('id') == job['id'] else 'Completed'
            elif not running and phase == 'Queued':
                phase = 'Queued · VM stopped'
            elif not running and not terminal:
                phase = 'VM stopped · Completion unconfirmed'
            elif not pending and not current_worker and not terminal:
                phase = 'Previous VM session · Completion unconfirmed'
            elif cancelling or (pending and self._cancel_requested == self.token):
                phase = 'Cancelling'
            message = job.get('message', '')
            duration = elapsed(job) if (running and current_worker) or terminal else ''
            identity = self.summary(job) if 'settings' in job else job['id'][:8]
            detail = ' · '.join(filter(None, (phase, duration, message)))
            heading = identity + '\n' if pending else job['id'][:8] + ' · '
            self.pending.setText(heading + detail[:180] + ('…' if len(detail) > 180 else ''))
            self.pending.setToolTip(f'{identity}\n{detail}')
        else:
            self.pending.setText("Idle")
        return not pending and not cancelling and on_line(self.config, state)
