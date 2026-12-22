"""Shared movement settings for the offline dialog and the online Policies tab."""

from __future__ import annotations

from PyQt5.QtCore import Qt, pyqtSignal
from PyQt5.QtWidgets import (
    QCheckBox, QComboBox, QDialog, QDialogButtonBox, QHBoxLayout, QHeaderView, QLabel,
    QMessageBox, QPlainTextEdit, QTableWidget, QTableWidgetItem, QVBoxLayout, QWidget,
)

from gotacc.gui.services.task_service import TaskService
from gotacc.interfaces.optimizer_capabilities import ONLINE_REORDER_REQUIREMENT


class _MovementForm:
    """Controls and validation shared by the two Qt hosts."""

    def _setup(self, *, offline, embedded):
        self.offline = offline
        self._loading = True
        self._channels = None
        self._draft = {}
        self.mapping_review = None
        self.policy = None
        self.names = []
        layout = QVBoxLayout(self)
        toolbar = QHBoxLayout()
        self.mode = QComboBox()
        self.mode.addItem("Off", None)
        self.mode.addItem("Monitor", "monitor")
        self.mode.addItem("Distance", "fixed_distance")
        self.mode.addItem("Direction", "fixed_direction")
        self.mode.setMinimumWidth(160)
        toolbar.addWidget(QLabel("Mode"))
        toolbar.addWidget(self.mode)
        toolbar.addStretch()
        self.readback = QLabel()
        toolbar.addWidget(self.readback)
        layout.addLayout(toolbar)
        self.help = QLabel()
        self.help.setWordWrap(True)
        self.help.setTextFormat(Qt.PlainText)
        layout.addWidget(self.help)
        self.table = QTableWidget(0, 6)
        self.table.setHorizontalHeaderLabels(
            ["Variable" if offline else "Setpoint", "Readback", "Scale", "Max step",
             "Direction", "Deadband"]
        )
        self.table.verticalHeader().hide()
        header = self.table.horizontalHeader()
        for col in (0, 1):
            header.setSectionResizeMode(col, QHeaderView.Stretch)
        for col in range(2, 6):
            self.table.setColumnWidth(col, 102)
        self.table.horizontalHeaderItem(2).setToolTip("Divide each change by this positive scale to compare axes.")
        self.table.horizontalHeaderItem(4).setToolTip("Prefer increasing or decreasing signed setpoints.")
        self.table.horizontalHeaderItem(5).setToolTip("Ignore small changes when counting direction reversals.")
        layout.addWidget(self.table, 1)

        self.mapping_changes = QPlainTextEdit()
        self.mapping_changes.setReadOnly(True)
        self.mapping_changes.setFixedHeight(90)
        layout.addWidget(self.mapping_changes)
        self._review = QCheckBox(
            "I reviewed the changed setpoints and step thresholds, including any blank values."
        )
        layout.addWidget(self._review)
        self.buttons = QDialogButtonBox(QDialogButtonBox.Save | QDialogButtonBox.Cancel)
        self.save_button = self.buttons.button(QDialogButtonBox.Save)
        self.cancel_button = self.buttons.button(QDialogButtonBox.Cancel)
        footer = QHBoxLayout()
        if embedded:
            self.status = QLabel()
            self.status.setWordWrap(True)
            footer.addWidget(self.status, 1)
            self.save_button.setText("Apply")
            self.cancel_button.setText("Revert")
            for button in self.buttons.buttons():
                button.setProperty("compact", True)
        footer.addWidget(self.buttons)
        layout.addLayout(footer)
        self._review.toggled.connect(self.save_button.setEnabled)
        self.table.itemChanged.connect(self._edited)
        self.mode.currentIndexChanged.connect(self._edited)

    def _load(self, task, *, reset=False):
        self.task = task
        policy = task["machine"].get("movement_policy")
        previous = policy if isinstance(policy, dict) else {}
        saved_axes = previous.get("axes", {})
        saved_order = previous.get("order", "original")
        verification = bool(task["machine"].get("readback_check"))
        error = ""
        try:
            names, reads, _ = TaskService.movement_channels(task)
            if policy is not None and (
                not isinstance(policy, dict)
                or not isinstance(saved_order, str)
                or not isinstance(saved_axes, dict)
                or any(not isinstance(axis, dict) or axis.get("direction", "either")
                       not in ("up", "down", "either") for axis in saved_axes.values())
            ):
                raise ValueError("Invalid saved movement settings. Select Off to clear them.")
        except (KeyError, ValueError, TypeError) as exc:
            names, reads = [], []
            error = str(exc)

        # Preview refreshes also run on unrelated edits. Keep active cell editors intact.
        channels = (names, reads, verification, error)
        reset = reset or self._channels is None or self.policy != policy
        if not reset and self._channels == channels:
            return
        self._loading = True
        self._channels = channels
        self.names = names
        self.channel_error = error
        self.policy = policy
        if reset:
            self._draft.clear()
            if self.mode.count() > 4:
                self.mode.removeItem(4)
            if policy is not None and self.mode.findData(str(saved_order)) < 0:
                self.mode.addItem(f"Previous configuration · {saved_order}", str(saved_order))
            self.mode.setCurrentIndex(0 if policy is None else self.mode.findData(str(saved_order)))

        if not self.offline:
            self.readback.setText("Readback check  ·  " + ("Enabled" if verification else "Disabled"))
            self.readback.setToolTip("Change readback confirmation in Run Safeguards.")
        self.table.setColumnHidden(1, self.offline or not verification)
        self.table.setRowCount(0)
        self.table.setRowCount(len(names))
        for idx, (name, read) in enumerate(zip(names, reads)):
            saved = self._draft.get(name, saved_axes.get(name, {}))
            for col, value in enumerate([name, read, saved.get("scale", 1),
                                         saved.get("max_step", ""), "", saved.get("deadband", 0)]):
                cell = QTableWidgetItem(str(value))
                if col in (0, 1):
                    cell.setFlags(cell.flags() & ~Qt.ItemIsEditable)
                    cell.setToolTip(str(value))
                self.table.setItem(idx, col, cell)
            direction = QComboBox()
            direction.addItems(["either", "up", "down"])
            direction.setCurrentText(saved.get("direction", "either"))
            direction.currentIndexChanged.connect(self._edited)
            self.table.setCellWidget(idx, 4, direction)
        self.mapping_review = None
        if not self.offline and policy is not None and not error and set(names) != set(saved_axes):
            self._show_mapping_changes(saved_axes, saved_order)
        self._loading = False
        self._update_mode()

    def _show_mapping_changes(self, saved_axes, saved_order):
        # A renamed PV is a removal and an addition. Row order cannot identify a device.
        current = set(self.names)
        lines = ["Setpoint PVs changed. New PVs start with defaults and no step threshold."]
        lines.extend(f"Added: {name}" for name in self.names if name not in saved_axes)
        step = "Alert step" if saved_order == "monitor" else "Max step"
        for name, axis in saved_axes.items():
            if name not in current:
                lines.append(
                    f"Removed: {name}  |  {step} = {axis.get('max_step', 'none')}, "
                    f"Scale = {axis.get('scale', 1)}, Direction = {axis.get('direction', 'either')}, "
                    f"Deadband = {axis.get('deadband', 0)}"
                )
        self.mapping_changes.setPlainText("\n".join(lines))
        self.mapping_review = self._review

    def _edited(self):
        if self._loading:
            return
        self._update_mode()

    def _update_mode(self):
        mode = self.mode.currentData()
        review = self.mapping_review is not None and mode is not None
        self._review.setChecked(False)
        self.mapping_changes.setVisible(review)
        self._review.setVisible(review)
        self.save_button.setEnabled(not review)
        self.table.setEnabled(mode is not None)
        step = self.table.horizontalHeaderItem(3)
        step.setText("Alert step" if mode == "monitor" else "Max step")
        step.setToolTip("Leave blank for no threshold. Monitor only counts threshold violations.")
        help_text = {
            None: "Keep the existing evaluation order without movement logging.",
            "monitor": "Log the original order. Alert steps are counted without blocking evaluation.",
            "fixed_distance": "Shorten travel while keeping the last point and each axis peak within its limit.",
            "fixed_direction": "Choose up or down on at least one axis. Allow up to 5% extra travel "
                               "over Distance to reduce reversals.",
        }.get(mode, "Keep the previously saved ordering rules.")
        if mode in ("fixed_distance", "fixed_direction"):
            help_text += " The original order must meet any Max step limits."
        if self.offline:
            scope = "Offline simulation. "
        else:
            scope = "Use independent knobs or Delta Link. "
            if mode in ("fixed_distance", "fixed_direction"):
                scope = ONLINE_REORDER_REQUIREMENT + " "
            if not self.names and not self.channel_error:
                scope = "Add knobs in Task Builder and map their setpoints in PV Mapping. "
        self.help.setText(self.channel_error or scope + help_text)

    def _fields(self, row):
        return dict(scale=self.table.item(row, 2).text().strip(),
                    max_step=self.table.item(row, 3).text().strip(),
                    direction=self.table.cellWidget(row, 4).currentText(),
                    deadband=self.table.item(row, 5).text().strip())

    def _validate(self):
        order = self.mode.currentData()
        if order is None:
            self.policy = None
            return True
        if self.mapping_review is not None and not self.mapping_review.isChecked():
            return False
        axes = {}
        try:
            if self.channel_error:
                raise ValueError(self.channel_error)
            for i, name in enumerate(self.names):
                fields = self._fields(i)
                if not fields["max_step"]:
                    del fields["max_step"]
                for key in ("scale", "max_step", "deadband"):
                    if key not in fields:
                        continue
                    try:
                        fields[key] = float(fields[key])
                    except ValueError:
                        raise ValueError(f"{name}: enter a numeric {key}.") from None
                axes[name] = fields
            policy = {"order": order, "axes": axes}
            machine = {**self.task["machine"], "movement_policy": policy}
            TaskService.movement_config({**self.task, "machine": machine})
        except (ValueError, KeyError, TypeError) as exc:
            QMessageBox.warning(self, "Movement policy", str(exc))
            return False
        self.policy = policy
        return True


class MovementDialog(QDialog, _MovementForm):
    def __init__(self, task, parent=None):
        super().__init__(parent)
        self.setWindowTitle("Movement policy" if task["mode"] == "Offline" else "Online movement policy")
        self._setup(offline=task["mode"] == "Offline", embedded=False)
        self._load(task)
        self.resize(880, 565 if self.mapping_review is not None else 435)
        self.buttons.accepted.connect(self.accept)
        self.buttons.rejected.connect(self.reject)

    def accept(self):
        if self._validate():
            super().accept()


class MovementEditor(QWidget, _MovementForm):
    """Online editor. Only Apply changes the task used by preview, export and runs."""

    changed = pyqtSignal()
    applied = pyqtSignal(object)

    def __init__(self, parent=None):
        super().__init__(parent)
        self.setObjectName("tab_movementPolicy")
        self._setup(offline=False, embedded=True)
        self.dirty = False
        self._review.toggled.connect(self._update_status)
        self.buttons.accepted.connect(self._apply)
        self.buttons.rejected.connect(self.revert)

    def sync(self, task, *, reset=False):
        if reset:
            self._channels = None
            self._draft.clear()
            self.dirty = False
        if task["mode"] != "Online EPICS":
            return
        if self.policy != task["machine"].get("movement_policy"):
            self.dirty = False
        self._load(task, reset=reset)
        self._update_status()

    def _edited(self):
        if self._loading:
            return
        self._draft.update((name, self._fields(i)) for i, name in enumerate(self.names))
        self.dirty = True
        super()._edited()
        self._update_status()
        self.changed.emit()

    def _update_status(self):
        if self.mapping_review is not None and self.mode.currentData() is not None:
            message = ("Apply to use the reviewed setpoints." if self._review.isChecked()
                       else "Review the changed setpoints before applying.")
        elif self.dirty:
            message = "Unapplied changes. Apply or revert before saving or running."
        else:
            message = "Use Apply to update the task, then Save Project to keep the settings."
        self.status.setText(message)
        self.cancel_button.setEnabled(self.dirty or self._review.isChecked())

    def _apply(self):
        if self._validate():
            self.applied.emit(self.policy)

    def revert(self):
        self.sync(self.task, reset=True)
        self.changed.emit()
