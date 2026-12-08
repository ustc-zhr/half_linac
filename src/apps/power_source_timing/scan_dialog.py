from __future__ import annotations

import math
from dataclasses import replace
from datetime import datetime
from pathlib import Path
from typing import Any

import epics
import numpy as np
from epics import PV, caget
from PyQt5.QtCore import QSignalBlocker, QThread, Qt, pyqtSignal
from PyQt5.QtWidgets import (
    QAbstractItemView,
    QCheckBox,
    QDialog,
    QDialogButtonBox,
    QDoubleSpinBox,
    QFormLayout,
    QFrame,
    QGridLayout,
    QHBoxLayout,
    QHeaderView,
    QLabel,
    QMessageBox,
    QProgressBar,
    QPushButton,
    QSpinBox,
    QSplitter,
    QTabWidget,
    QTableWidget,
    QTableWidgetItem,
    QVBoxLayout,
    QWidget,
)

from half_linac.src.shared.beam_diagnostics import ROIControl
from half_linac.src.shared.beam_diagnostics.background_store import (
    BackgroundStoreError,
    load_background,
    save_background,
)
from half_linac.src.shared.machine_profile.app_runtime import (
    resolve_app_runtime_paths,
)

from .model import DEVICES
from .mplwidget import MplWidget
from .profile_runtime import (
    TimingEnergyScanConfig,
    TimingGroup,
    TimingRuntime,
)
from .scan import TimingEnergyScanResult, TimingEnergyScanSettings
from .scan_executor import (
    TimingEnergyScanCallbacks,
    TimingEnergyScanExecutor,
    TimingEnergyScanRequest,
    run_timing_energy_batch,
)
from .scan_review import (
    ScanHistoryDialog,
    append_point_row,
    create_points_table,
    draw_energy_curve,
    format_number,
    show_stability_columns,
    stability_summary,
    set_plot_theme,
)


class ImageReadWorker(QThread):
    done = pyqtSignal(object)
    failed = pyqtSignal(str)

    def __init__(self, pv_name: str, shape: tuple[int, int], flip_y: bool, parent=None):
        super().__init__(parent)
        self.pv_name = pv_name
        self.shape = tuple(shape)
        self.flip_y = bool(flip_y)

    def run(self) -> None:
        pv = None
        try:
            epics.ca.use_initial_context()
            pv = PV(self.pv_name, auto_monitor=False)
            if not pv.wait_for_connection(timeout=3):
                raise RuntimeError("ENY image PV connection timed out.")
            raw = pv.get(timeout=5)
            if raw is None:
                raise RuntimeError("ENY image PV returned no data.")
            image = np.asarray(raw, dtype=float).reshape(
                self.shape[1],
                self.shape[0],
            )
            if self.flip_y:
                image = np.flipud(image)
            self.done.emit(image)
        except Exception as exc:
            self.failed.emit(str(exc))
        finally:
            if pv is not None:
                try:
                    pv.disconnect()
                except Exception:
                    pass


class TimingScanWorker(QThread):
    point = pyqtSignal(object)
    diagnostic = pyqtSignal(object, float, object)
    state = pyqtSignal(str)
    progress = pyqtSignal(int, int)
    match_state = pyqtSignal(object)
    group_started = pyqtSignal(int, str)
    group_finished = pyqtSignal(str, object)
    batch_done = pyqtSignal(str, str)
    batch_write = pyqtSignal(str, object)

    def __init__(
        self,
        request: TimingEnergyScanRequest,
        parent=None,
        *,
        batch_groups: tuple[TimingGroup, ...],
        write_best: bool = False,
    ):
        super().__init__(parent)
        self.request = request
        self.batch_groups = batch_groups
        self.write_best = write_best

    def run(self) -> None:
        callbacks = TimingEnergyScanCallbacks(
            point=self.point.emit,
            diagnostic=self.diagnostic.emit,
            state=self.state.emit,
            progress=self.progress.emit,
            match_state=self.match_state.emit,
            batch_write=self.batch_write.emit,
        )
        status, message = run_timing_energy_batch(
            self.request,
            self.batch_groups,
            cancel_requested=self.isInterruptionRequested,
            callbacks=callbacks,
            group_started=self.group_started.emit,
            group_finished=self.group_finished.emit,
            write_best=self.write_best,
        )
        self.batch_done.emit(status, message)


class TimingWriteWorker(QThread):
    def __init__(
        self,
        request: TimingEnergyScanRequest,
        result: TimingEnergyScanResult,
        *,
        restore: bool,
        parent=None,
    ):
        super().__init__(parent)
        self.request = request
        self.result = result
        self.restore = restore
        self.payload: dict[str, Any] = {}

    def run(self) -> None:
        try:
            epics.ca.use_initial_context()
            executor = TimingEnergyScanExecutor(self.request)
            operation = executor.restore_initial if self.restore else executor.apply_best
            self.payload = operation(self.result)
        except Exception as exc:
            self.payload = {"status": "BLOCKED", "message": str(exc)}


class EnergyMatchSettingsDialog(QDialog):
    def __init__(
        self,
        config: TimingEnergyScanConfig,
        parent=None,
    ) -> None:
        super().__init__(parent)
        self.setWindowTitle("Energy Match Settings")
        defaults = dict(config.energy_match_defaults)
        measurement = dict(defaults.get("measurement", {}))
        stages = dict(defaults.get("stages", {}))
        center = dict(stages.get("center_lock", {}))
        search = dict(config.energy_match.get("range", {}))

        self.after_energy_change = self._double(
            float(search.get("settle_time_s", 3.0)),
            0.0,
            60.0,
            " s",
        )
        self.min_fit_r_squared = self._double(
            float(measurement.get("min_fit_r_squared", 0.3)),
            0.0,
            1.0,
        )
        beam_presence = dict(measurement.get("beam_presence", {}))
        self.beam_sigma = self._double(
            float(beam_presence.get("sigma_threshold", 6.0)),
            0.1,
            100.0,
        )
        self.beam_area = QSpinBox(self)
        self.beam_area.setRange(1, 1000000)
        self.beam_area.setValue(int(beam_presence.get("min_area_px", 50)))
        self.center_trigger = self._double(
            float(center.get("center_lock_trigger_mm", 10.0)),
            0.01,
            1000.0,
            " mm",
        )
        self.center_tolerance = self._double(
            float(center.get("center_tolerance_mm", 0.2)),
            0.001,
            100.0,
            " mm",
        )
        self.max_iterations = QSpinBox(self)
        self.max_iterations.setRange(1, 100)
        self.max_iterations.setValue(int(center.get("max_iterations", 6)))
        self.max_correction = self._double(
            float(center.get("max_correction_step_mev", 20.0)),
            0.01,
            1000.0,
            " MeV",
        )

        form = QFormLayout()
        form.addRow("After energy change", self.after_energy_change)
        form.addRow("Minimum Gaussian R²", self.min_fit_r_squared)
        form.addRow("Beam threshold σ", self.beam_sigma)
        form.addRow("Minimum beam area", self.beam_area)
        form.addRow("Center-lock trigger", self.center_trigger)
        form.addRow("Final center tolerance", self.center_tolerance)
        form.addRow("Maximum iterations", self.max_iterations)
        form.addRow("Maximum correction step", self.max_correction)
        buttons = QHBoxLayout()
        buttons.addStretch(1)
        cancel = QPushButton("Cancel", self)
        save = QPushButton("Use Settings", self)
        cancel.clicked.connect(self.reject)
        save.clicked.connect(self._accept)
        buttons.addWidget(cancel)
        buttons.addWidget(save)
        layout = QVBoxLayout(self)
        layout.addLayout(form)
        layout.addLayout(buttons)

    def _double(
        self,
        value: float,
        low: float,
        high: float,
        suffix: str = "",
    ) -> QDoubleSpinBox:
        spin = QDoubleSpinBox(self)
        spin.setRange(low, high)
        spin.setDecimals(3)
        spin.setValue(value)
        spin.setSuffix(suffix)
        return spin

    def _accept(self) -> None:
        if self.center_trigger.value() < self.center_tolerance.value():
            QMessageBox.warning(
                self,
                "Energy Match Settings",
                "Center-lock trigger cannot be smaller than final tolerance.",
            )
            return
        self.accept()

    def values(self) -> dict[str, Any]:
        return {
            "settle_time_s": self.after_energy_change.value(),
            "min_fit_r_squared": self.min_fit_r_squared.value(),
            "beam_presence_sigma": self.beam_sigma.value(),
            "beam_presence_min_area_px": self.beam_area.value(),
            "center_lock_trigger_mm": self.center_trigger.value(),
            "center_tolerance_mm": self.center_tolerance.value(),
            "max_iterations": self.max_iterations.value(),
            "max_correction_step_mev": self.max_correction.value(),
        }


class LinkedTimingEnergyScanDialog(QDialog):
    scanActiveChanged = pyqtSignal(bool)

    def __init__(
        self,
        runtime: TimingRuntime,
        group: TimingGroup | None,
        *,
        theme: str = "dark",
        parent=None,
    ) -> None:
        super().__init__(parent)
        if runtime.linked_energy_scan is None:
            raise ValueError("Linked timing-energy scan is not configured.")
        if not runtime.scan_groups:
            raise ValueError("Linked scan requires a complete timing chain.")
        self.runtime = runtime
        self.current_group = group
        self._current_group_wait_reason = None
        self.batch_groups = runtime.scan_groups
        self.batch_rows = {
            group.element_id: row for row, group in enumerate(self.batch_groups)
        }
        self.config = runtime.linked_energy_scan
        self.theme = theme
        self.points_data: list[dict[str, Any]] = []
        self.batch_results: dict[str, TimingEnergyScanResult] = {}
        self._batch_best_writes = 0
        self.scan_request: TimingEnergyScanRequest | None = None
        self.worker: TimingScanWorker | None = None
        self.write_worker: TimingWriteWorker | None = None
        self.image_worker: ImageReadWorker | None = None
        self._image_action = "preview"
        self._image_group_id: str | None = None
        self._latest_image: np.ndarray | None = None
        self._close_requested = False
        self.background_image = None
        self._latest_fit_center_mm: float | None = None
        self.background_metadata: dict[str, Any] = {}
        self.runtime_paths = resolve_app_runtime_paths(
            Path(__file__).resolve().parent,
            runtime.context,
        )
        self.background_path = (
            self.runtime_paths["latest_dir"] / "linked_scan_background.npy"
        )
        self.background_metadata_path = (
            self.runtime_paths["latest_dir"] / "linked_scan_background.json"
        )

        self.setObjectName("linkedEnergyScan")
        self.setWindowTitle("Linked Energy Scan")
        self.setModal(True)
        self.resize(1420, 900)
        self.setMinimumSize(1120, 720)
        self._build_ui()
        self._load_latest_background(silent=True)
        self._apply_plot_theme()

    @staticmethod
    def _double(
        value: float,
        low: float,
        high: float,
        *,
        decimals: int = 3,
        suffix: str = "",
    ) -> QDoubleSpinBox:
        spin = QDoubleSpinBox()
        spin.setRange(low, high)
        spin.setDecimals(decimals)
        spin.setValue(value)
        spin.setSuffix(suffix)
        return spin

    def _build_ui(self) -> None:
        root = QVBoxLayout(self)
        root.setContentsMargins(12, 10, 12, 10)
        root.setSpacing(8)

        heading = QHBoxLayout()
        self.scan_title = QLabel("Linked Energy Scan", self)
        self.scan_title.setToolTip("Linked timing channels: HV, LLRF, SSA, and KLY")
        self.scan_title.setStyleSheet("font-size: 18px; font-weight: 700;")
        heading.addWidget(self.scan_title)
        self.recommendation = QLabel(self)
        self.recommendation.setWordWrap(True)
        heading.addWidget(self.recommendation)
        heading.addStretch(1)
        self.machine_state = QLabel(self)
        heading.addWidget(self.machine_state)
        root.addLayout(heading)

        parameters = QFrame(self)
        parameters.setObjectName("panel")
        scan_form = QGridLayout(parameters)
        cfg = self.config
        self.low = self._double(
            cfg.offset_low_us,
            -cfg.hard_limit_us,
            0.0,
            suffix=" μs",
        )
        self.high = self._double(
            cfg.offset_high_us,
            0.0,
            cfg.hard_limit_us,
            suffix=" μs",
        )
        self.step = self._double(
            cfg.offset_step_us,
            0.001,
            cfg.hard_limit_us,
            decimals=3,
            suffix=" μs",
        )
        self.timing_settle = self._double(
            cfg.timing_settle_time_s,
            0.0,
            60.0,
            suffix=" s",
        )
        self.samples = QSpinBox(parameters)
        self.samples.setRange(1, 100)
        self.samples.setValue(cfg.samples_per_point)
        self.sample_interval = self._double(
            cfg.sample_interval_s,
            0.0,
            60.0,
            suffix=" s",
        )
        fields = (
            ("Negative limit", self.low), ("Positive limit", self.high),
            ("Step", self.step), ("Timing settle", self.timing_settle),
            ("Frames per point", self.samples), ("Frame interval", self.sample_interval),
        )
        for column, (text, editor) in enumerate(fields):
            label = QLabel(text, parameters)
            label.setBuddy(editor)
            scan_form.addWidget(label, 0, column)
            scan_form.addWidget(editor, 1, column)
            scan_form.setColumnStretch(column, 1)
        self.energy_settings_dialog = EnergyMatchSettingsDialog(cfg, self)
        self.energy_settings = QPushButton("Energy Match…", parameters)
        self.energy_settings.clicked.connect(self._show_energy_settings)
        self.energy_summary = QLabel(parameters)
        self.energy_summary.setWordWrap(True)
        self._update_energy_summary()
        scan_form.addWidget(self.energy_settings, 2, 0)
        scan_form.addWidget(self.energy_summary, 2, 1, 1, 3)
        limit = QLabel(f"Limit ±{cfg.hard_limit_us:g} μs · zero measured first", parameters)
        scan_form.addWidget(limit, 2, 4, 1, 2, Qt.AlignRight)
        self.stability = QPushButton("Consider stability", parameters)
        self.stability.setCheckable(True)
        self.stability.setToolTip("Minimize frame-to-frame energy jitter near the energy peak")
        self.drop_label = QLabel("Allowed energy drop", parameters)
        self.energy_drop = self._double(0.5, 0, cfg.energy_high_mev - cfg.energy_low_mev, suffix=" MeV")
        self.drop_label.setBuddy(self.energy_drop)
        self.retest = QCheckBox("Retest candidates", parameters)
        self.retest_label = QLabel("Retest frames / point", parameters)
        self.retest_frames = QSpinBox(parameters)
        self.retest_frames.setRange(2, 100)
        self.retest_frames.setValue(20)
        self.retest_label.setBuddy(self.retest_frames)
        for column, widget in enumerate((self.stability, self.drop_label, self.energy_drop,
                                         self.retest, self.retest_label, self.retest_frames)):
            scan_form.addWidget(widget, 3, column)
        self.stability.toggled.connect(self._update_stability_controls)
        self.retest.toggled.connect(self._update_stability_controls)
        root.addWidget(parameters)

        workspace = QSplitter(Qt.Horizontal, self)
        workspace.setChildrenCollapsible(False)
        self.batch_tabs = QTabWidget()
        self.batch_panel = self._build_batch_panel()
        self.table = create_points_table(self.batch_tabs)
        self.batch_tabs.addTab(self.batch_panel, "Groups")
        self.batch_tabs.addTab(self.table, "Scan Points")
        workspace.addWidget(self.batch_tabs)

        plots = QSplitter(Qt.Vertical)
        plots.setChildrenCollapsible(False)
        self.energy_plot = MplWidget()
        self.energy_plot.setMinimumHeight(145)
        plots.addWidget(self.energy_plot)
        image_panel = QWidget()
        image_layout = QVBoxLayout(image_panel)
        image_layout.setContentsMargins(0, 4, 0, 0)
        image_layout.setSpacing(4)
        diagnostic_header = QHBoxLayout()
        image_title = QLabel(f"{cfg.flag_element} image", image_panel)
        image_title.setProperty("role", "sectionTitle")
        diagnostic_header.addWidget(image_title)
        self.background_status = QLabel(image_panel)
        self.background_status.setProperty("role", "field")
        diagnostic_header.addWidget(self.background_status)
        diagnostic_header.addStretch()
        image_layout.addLayout(diagnostic_header)

        self.roi_dialog = QDialog(self)
        self.roi_dialog.setWindowTitle(f"Software ROI — {cfg.flag_element}")
        self.roi_dialog.setMinimumWidth(340)
        roi_layout = QVBoxLayout(self.roi_dialog)
        geometry = cfg.image_geometry
        self.roi_control = ROIControl(
            image_shape=(geometry.shape[1], geometry.shape[0]),
            runtime_path=self.runtime_paths["latest_dir"] / "roi" / f"{cfg.flag_element}.json",
            configured=geometry.default_roi,
            parent=self.roi_dialog,
        )
        roi_layout.addWidget(self.roi_control)
        close_roi = QDialogButtonBox(QDialogButtonBox.Close, parent=self.roi_dialog)
        close_roi.rejected.connect(self.roi_dialog.close)
        roi_layout.addWidget(close_roi)
        controls = QHBoxLayout()
        self.roi_button = QPushButton(image_panel)
        self.roi_button.setToolTip("Edit software ROI")
        self.roi_button.clicked.connect(self._show_roi_dialog)
        self.roi_control.warningRaised.connect(self._show_status)
        self.roi_control.roiChanged.connect(self._update_roi_summary)
        self.roi_control.roiChanged.connect(self._redraw_latest_image)
        self._update_roi_summary()
        self.use_background = QCheckBox("Apply BG", image_panel)
        self.capture_background = QPushButton("Capture BG…", image_panel)
        self.capture_background.setToolTip("Capture or replace the ENY background")
        self.preview = QPushButton("Preview", image_panel)
        controls.addWidget(self.roi_button)
        controls.addWidget(self.use_background)
        controls.addWidget(self.capture_background)
        controls.addWidget(self.preview)
        controls.addStretch()
        image_layout.addLayout(controls)
        self.image_plot = MplWidget()
        self.image_plot.setMinimumHeight(145)
        image_layout.addWidget(self.image_plot, 1)
        plots.addWidget(image_panel)
        plots.setSizes([290, 350])
        workspace.addWidget(plots)
        workspace.setStretchFactor(1, 1)
        workspace.setSizes([460, 920])
        root.addWidget(workspace, 1)

        self.write_best = QCheckBox("Write best after each group", self)
        self.write_best.setToolTip(
            "Write each valid best timing and shared energy setpoint before the next group"
        )
        bottom = QHBoxLayout()
        self.status = QLabel("Ready", self)
        self.status.setWordWrap(True)
        self.progress = QProgressBar(self)
        self.progress.setTextVisible(True)
        self.progress.setMinimumWidth(190)
        self.start = QPushButton("Start", self)
        self.stop = QPushButton("Stop", self)
        self.apply_best = QPushButton("Write Best", self)
        self.restore = QPushButton("Restore", self)
        self.history = QPushButton("Load History…", self)
        self.close_button = QPushButton("Close", self)
        self.stop.setEnabled(False)
        self.start.clicked.connect(self._start_scan)
        self.stop.clicked.connect(self._stop_scan)
        self.apply_best.clicked.connect(lambda: self._write_result(restore=False))
        self.restore.clicked.connect(lambda: self._write_result(restore=True))
        self.history.clicked.connect(self._load_history)
        self.close_button.clicked.connect(self.close)
        bottom.addWidget(self.write_best)
        bottom.addWidget(self.start)
        bottom.addWidget(self.stop)
        bottom.addWidget(self.progress, 1)
        bottom.addWidget(self.apply_best)
        bottom.addWidget(self.restore)
        bottom.addWidget(self.history)
        bottom.addWidget(self.close_button)
        root.addWidget(self.status)
        root.addLayout(bottom)

        self.capture_background.clicked.connect(
            lambda: self._read_image("background")
        )
        self.preview.clicked.connect(lambda: self._read_image("preview"))
        self.use_background.toggled.connect(self._redraw_latest_image)
        self._update_stability_controls()
        self._show_batch_result()

    def _update_stability_controls(self) -> None:
        enabled = self.stability.isChecked()
        for widget in (self.drop_label, self.energy_drop, self.retest):
            widget.setVisible(enabled)
        for widget in (self.retest_label, self.retest_frames):
            widget.setVisible(enabled and self.retest.isChecked())
        _, result = self._selected_result()
        if result is None and self.worker is None:
            self._reset_scan_points(0)

    def _show_roi_dialog(self) -> None:
        self.roi_dialog.show()
        self.roi_dialog.raise_()
        self.roi_dialog.activateWindow()

    def _update_roi_summary(self) -> None:
        roi = self.roi_control.active_roi()
        self.roi_button.setText(f"ROI: {roi.width} × {roi.height} px…" if roi else "ROI: Off…")

    def _build_batch_panel(self) -> QWidget:
        panel = QWidget(self)
        layout = QVBoxLayout(panel)
        self.batch_choices = QWidget(panel)
        controls = QHBoxLayout(self.batch_choices)
        controls.setContentsMargins(0, 0, 0, 0)
        select_all = QPushButton("Select All", self.batch_choices)
        clear = QPushButton("Clear", self.batch_choices)
        select_all.clicked.connect(lambda: self._check_batch_groups(Qt.Checked))
        clear.clicked.connect(lambda: self._check_batch_groups(Qt.Unchecked))
        controls.addWidget(select_all)
        controls.addWidget(clear)
        controls.addStretch()
        layout.addWidget(self.batch_choices)

        table = QTableWidget(len(self.batch_groups), 4, panel)
        table.setHorizontalHeaderLabels(
            ("Group", "Status", "Best Δt (μs)", "Energy (MeV)")
        )
        table.setEditTriggers(QAbstractItemView.NoEditTriggers)
        table.setSelectionBehavior(QAbstractItemView.SelectRows)
        table.setSelectionMode(QAbstractItemView.SingleSelection)
        table.verticalHeader().hide()
        table.horizontalHeader().setSectionResizeMode(QHeaderView.ResizeToContents)
        table.horizontalHeader().setSectionResizeMode(1, QHeaderView.Stretch)
        table.horizontalHeaderItem(3).setToolTip("Measured energy at the best offset")
        for row, group in enumerate(self.batch_groups):
            item = QTableWidgetItem(group.element_id)
            item.setCheckState(Qt.Checked if group == self.current_group else Qt.Unchecked)
            table.setItem(row, 0, item)
            for column in range(1, table.columnCount()):
                table.setItem(row, column, QTableWidgetItem("—"))
        self.batch_table = table
        if self.current_group in self.batch_groups:
            table.setCurrentCell(self.batch_rows[self.current_group.element_id], 0)
        table.itemChanged.connect(self._refresh_actions)
        table.currentCellChanged.connect(self._show_batch_result)
        layout.addWidget(table)
        return panel

    def _check_batch_groups(self, state: Qt.CheckState) -> None:
        with QSignalBlocker(self.batch_table):
            for row in range(self.batch_table.rowCount()):
                self.batch_table.item(row, 0).setCheckState(state)
        self._refresh_actions()

    def _selected_batch_groups(self) -> tuple[TimingGroup, ...]:
        return tuple(
            group for row, group in enumerate(self.batch_groups)
            if self.batch_table.item(row, 0).checkState() == Qt.Checked
        )

    def _show_energy_settings(self) -> None:
        self.energy_settings_dialog.exec_()
        self._update_energy_summary()

    def _update_energy_summary(self) -> None:
        values = self.energy_settings_dialog.values()
        self.energy_summary.setText(
            f"After energy change {values['settle_time_s']:g} s · "
            f"center return {2 * values['settle_time_s']:g} s · "
            f"R² ≥ {values['min_fit_r_squared']:.2f} · "
            f"center tolerance {values['center_tolerance_mm']:g} mm"
        )

    def _match_settings(self) -> dict[str, Any]:
        cfg = self.config
        energy_match = dict(cfg.energy_match)
        search = dict(energy_match.get("range", {}))
        defaults = dict(cfg.energy_match_defaults)
        stages = dict(defaults.get("stages", {}))
        center = dict(stages.get("center_lock", {}))
        measurement = dict(defaults.get("measurement", {}))
        values = self.energy_settings_dialog.values()
        center.update(
            {
                "center_lock_trigger_mm": values["center_lock_trigger_mm"],
                "center_tolerance_mm": values["center_tolerance_mm"],
                "max_iterations": values["max_iterations"],
                "max_correction_step_mev": values["max_correction_step_mev"],
            }
        )
        return {
            "settle_time_s": values["settle_time_s"],
            "restore_initial_on_failure": bool(
                search.get("restore_initial_on_failure", True)
            ),
            "profile_fit_method": str(
                measurement.get("profile_fit_method", "Gauss fit")
            ),
            "min_fit_r_squared": values["min_fit_r_squared"],
            "beam_presence_sigma": values["beam_presence_sigma"],
            "beam_presence_min_area_px": values[
                "beam_presence_min_area_px"
            ],
            "x_reference_mm": cfg.x_reference_mm,
            "design_eta_m": cfg.design_eta_m,
            "image_flip_y": cfg.image_geometry.flip_y,
            "center_lock_trigger_mm": center["center_lock_trigger_mm"],
            "center_tolerance_mm": center["center_tolerance_mm"],
            "max_iterations": center["max_iterations"],
            "max_correction_step_mev": center["max_correction_step_mev"],
            "pipelines": dict(energy_match.get("pipelines", {})),
            "stages": {
                "center_lock": {
                    **center,
                    "strategy": str(
                        center.get("strategy", "secant_dispersion")
                    ),
                }
            },
        }

    def _build_request(
        self, group: TimingGroup
    ) -> TimingEnergyScanRequest:
        settings_values = self.energy_settings_dialog.values()
        settings = TimingEnergyScanSettings(
            low_offset_us=self.low.value(),
            high_offset_us=self.high.value(),
            step_us=self.step.value(),
            hard_limit_us=self.config.hard_limit_us,
            timing_settle_time_s=self.timing_settle.value(),
            energy_settle_time_s=settings_values["settle_time_s"],
            tracking_half_window_mev=self.config.tracking_half_window_mev,
            energy_low_mev=self.config.energy_low_mev,
            energy_high_mev=self.config.energy_high_mev,
            minimum_delay_us=self.runtime.minimum_us,
            min_relative_brightness=self.config.min_relative_brightness,
            max_energy_drop_mev=self.energy_drop.value() if self.stability.isChecked() else None,
            retest_frames=(self.retest_frames.value()
                           if self.stability.isChecked() and self.retest.isChecked() else None),
        )
        metadata = dict(self.background_metadata)
        metadata["path"] = (
            str(self.background_path)
            if self.background_image is not None
            else None
        )
        metadata["shape"] = (
            list(self.background_image.shape)
            if self.background_image is not None
            else None
        )
        return TimingEnergyScanRequest(
            context=self.runtime.context,
            group=group,
            settings=settings,
            scan=self._match_settings(),
            image_pv=self.config.flag_image_pv,
            image_shape=self.config.image_geometry.shape,
            pixel_width_mm=self.config.image_geometry.pixel_width_mm,
            energy_pv=self.config.energy_pv,
            remove_bg=(
                self.use_background.isChecked()
                and self.background_image is not None
            ),
            bg_image=self.background_image,
            background_metadata=metadata,
            point_measurement={
                "samples": self.samples.value(),
                "interval_s": self.sample_interval.value(),
                "min_valid_samples": min(
                    self.config.min_valid_samples,
                    self.samples.value(),
                ),
            },
            roi=self.roi_control.active_roi(),
            readback_tolerance_us=self.config.readback_tolerance_us,
            readback_timeout_s=self.config.readback_timeout_s,
            readback_poll_interval_s=self.config.readback_poll_interval_s,
        )

    def _start_scan(self) -> None:
        if not self.start.isEnabled():
            return
        groups = self._selected_batch_groups()
        write_best = self.write_best.isChecked()
        try:
            request = self._build_request(groups[0])
        except Exception as exc:
            QMessageBox.warning(self, "Invalid Scan Settings", str(exc))
            return
        target = ", ".join(group.element_id for group in groups)
        sequence = (
            "HV, LLRF, SSA, and KLY delays will move together. Groups run in beamline order. "
            "Initial timing and energy will be restored after each group."
        )
        if write_best:
            sequence = (
                "After each selected group, its best HV, LLRF, SSA and KLY delays and the "
                "shared energy setpoint will be written and verified before the next scan. "
                "Valid boundary points are included. Groups without a valid best are skipped. "
                "Stopping keeps completed writes."
            )
        if request.settings.max_energy_drop_mev is not None:
            sequence += f"\nSelect minimum jitter within {request.settings.max_energy_drop_mev:g} MeV of peak."
            if request.settings.retest_frames is not None:
                sequence += f" Retest each candidate with {request.settings.retest_frames} frames."
        answer = QMessageBox.question(
            self,
            "Scan + Write Best" if write_best else "Start Linked Timing Energy Scan",
            f"Scan {target} from {request.settings.low_offset_us:g} "
            f"to {request.settings.high_offset_us:g} μs in "
            f"{request.settings.step_us:g} μs steps?\n\n{sequence}",
            QMessageBox.Yes | QMessageBox.No,
            QMessageBox.No,
        )
        if answer != QMessageBox.Yes:
            return
        if not self.start.isEnabled():
            self._show_status(self.start.toolTip())
            return
        self.batch_results.clear()
        self._batch_best_writes = 0
        self.scan_request = request
        self.status.setStyleSheet("")
        self._show_status("Starting scan")
        self.machine_state.setText(
            "Valid bests will be written after each group" if write_best
            else "Machine state will be restored after scanning"
        )
        self.progress.setFormat("%p%")
        self._reset_scan_points(len(request.settings.offsets()))
        self.worker = TimingScanWorker(request, self, batch_groups=groups, write_best=write_best)
        self.worker.point.connect(self._point_received)
        self.worker.diagnostic.connect(self._diagnostic_received)
        self.worker.state.connect(self._show_status)
        self.worker.progress.connect(self._progress_received)
        self.worker.match_state.connect(self._match_state_received)
        selected = {group.element_id for group in groups}
        for group in self.batch_groups:
            state = "Queued" if group.element_id in selected else "—"
            self._set_batch_row(group.element_id, state)
        self.batch_tabs.setCurrentWidget(self.table if len(groups) == 1 else self.batch_panel)
        self.worker.group_started.connect(self._batch_group_started)
        self.worker.group_finished.connect(self._batch_group_finished)
        self.worker.batch_done.connect(self._batch_done)
        self.worker.batch_write.connect(self._batch_write_done)
        self.worker.finished.connect(self.worker.deleteLater)
        self._set_running(True)
        self.worker.start()

    def _reset_scan_points(self, total: int) -> None:
        self.points_data.clear()
        self._latest_fit_center_mm = None
        self.table.setRowCount(0)
        self.progress.setRange(0, total)
        self.progress.setValue(0)
        self.recommendation.clear()
        self._draw_scan_progress()

    def _set_batch_row(
        self,
        group_id: str,
        status: str,
        offset: str = "—",
        energy: str = "—",
        tooltip: str = "",
    ) -> None:
        row = self.batch_rows[group_id]
        for column, text in enumerate((status, offset, energy), start=1):
            self.batch_table.item(row, column).setText(text)
        self.batch_table.item(row, 1).setToolTip(tooltip)

    def _batch_group_started(self, index: int, group_id: str) -> None:
        self.scan_title.setText(f"Timing Group · {group_id}")
        total_groups = len(self.worker.batch_groups)
        self.progress.setFormat(f"Group {index + 1}/{total_groups} · %v/%m points")
        self._reset_scan_points(len(self.worker.request.settings.offsets()))
        self._latest_image = None
        self._image_group_id = group_id
        self._draw_image(None)
        self._set_batch_row(group_id, "Scanning")
        self.batch_table.setCurrentCell(self.batch_rows[group_id], 0)

    def _batch_group_finished(
        self, group_id: str, result: TimingEnergyScanResult
    ) -> None:
        self.batch_results[group_id] = result
        best = result.best_point if result.status == "DONE" else None
        status = result.status.replace("_", " ").capitalize()
        if result.status == "DONE":
            if best is None:
                status = "No stable point" if result.max_energy_drop_mev is not None else "No valid point"
            elif result.best_at_boundary:
                status = "Done · best at boundary"
        self._show_result(result)
        tooltip = "\n".join(
            detail for detail in (result.message, result.csv_path, result.json_path)
            if detail
        )
        self._set_batch_row(
            group_id,
            status,
            f"{best.offset_us:+.3f}" if best is not None else "—",
            format_number(best.matched_energy_mev, 3) if best is not None else "—",
            tooltip,
        )

    def _batch_write_done(self, group_id: str, action: dict[str, Any]) -> None:
        status = action["status"]
        detail = action.get("message", "")
        if status == "APPLIED":
            self._batch_best_writes += 1
            label = "Best written"
            if self.batch_results[group_id].best_at_boundary:
                label += " · boundary"
            detail = f"Shared energy setpoint: {action['energy_setpoint_mev']:g} MeV"
            self.machine_state.setText(f"{group_id} · {detail}")
        elif action.get("rollback_errors"):
            label = "Rollback failed"
        else:
            label = status.replace("_", " ").capitalize()
        cell = self.batch_table.item(self.batch_rows[group_id], 1)
        cell.setText(label)
        cell.setToolTip("\n".join(filter(None, (cell.toolTip(), detail, action.get("log_warning")))))

    def _batch_done(self, status: str, message: str) -> None:
        write_best = self.worker.write_best
        groups = self.worker.batch_groups
        for group in groups:
            cell = self.batch_table.item(self.batch_rows[group.element_id], 1)
            if cell.text() == "Queued":
                cell.setText("Not run")
            elif cell.text() == "Scanning":
                cell.setText(status.capitalize())
                cell.setToolTip(message)
        self.worker = None
        if len(groups) > 1:
            self.batch_tabs.setCurrentWidget(self.batch_panel)
        self._set_running(False)
        self._show_batch_result()
        if status == "DONE" and len(groups) == 1:
            result = self.batch_results[groups[0].element_id]
            if result.message:
                message += f" · {result.message}"
            if result.best_point is not None:
                best = result.best_point
                message += f" · best {best.offset_us:+g} μs / {best.matched_energy_mev:.3f} MeV"
                if result.best_at_boundary:
                    message += " · WARNING: best point is on the scan boundary"
        self._show_status(message)
        if write_best:
            self.machine_state.setText(f"Groups with verified best writes: {self._batch_best_writes}")
        elif status == "DONE":
            self.machine_state.setText("Initial timing and energy restored after each group")
        self._finish_scan_close(status)

    def _selected_result(self) -> tuple[TimingGroup | None, TimingEnergyScanResult | None]:
        row = self.batch_table.currentRow()
        if row < 0:
            return None, None
        group = self.batch_groups[row]
        return group, self.batch_results.get(group.element_id)

    def _show_batch_result(self) -> None:
        if self.worker is not None:
            return
        group, result = self._selected_result()
        self.scan_title.setText(
            f"Timing Group · {group.element_id}" if group else "Linked Energy Scan"
        )
        if result is None:
            self.recommendation.clear()
            self.points_data.clear()
            self.table.setRowCount(0)
            self._draw_scan_progress()
        else:
            self._show_result(result)
        self._redraw_latest_image()
        self._refresh_actions()

    def _stop_scan(self) -> None:
        if self.worker is not None and self.worker.isRunning():
            self.worker.requestInterruption()
            self.stop.setEnabled(False)
            self._show_status(
                "Stop requested · finishing current restore or write" if self.worker.write_best
                else "Stop requested · restoring machine state"
            )

    def _finish_scan_close(self, status: str) -> None:
        if status == "RESTORE_FAILED":
            self.status.setStyleSheet(
                "color: #ff5f6d; font-weight: 600;"
            )
            self.machine_state.setText("RESTORE FAILED · verify machine state")
        if self._close_requested:
            self._close_requested = False
            if status != "RESTORE_FAILED":
                self.accept()

    def _write_result(self, *, restore: bool) -> None:
        button = self.restore if restore else self.apply_best
        if not button.isEnabled() or self.scan_request is None:
            return
        group, result = self._selected_result()
        if group is None or result is None:
            return
        title = "Restore Scan-Start Values" if restore else "Write Best Timing and Energy"
        if restore:
            targets = result.initial_delays_us
            energy = result.initial_energy_mev
            description = f"Restore {group.element_id} to its scan-start values?"
        else:
            best = result.best_point
            targets = best.targets_us
            energy = best.energy_setpoint_mev
            description = f"Write the best point for {group.element_id} ({best.offset_us:+g} μs)?"
            if result.best_at_boundary:
                description += "\nThe best point is on the scan boundary."
        delays = "\n".join(f"{device.upper()}  {targets[device]:.6f} μs" for device in DEVICES)
        answer = QMessageBox.question(
            self, title,
            f"{description}\n\n{delays}\nShared energy setpoint  {energy:.3f} MeV",
            QMessageBox.Yes | QMessageBox.No, QMessageBox.No,
        )
        if answer != QMessageBox.Yes:
            return

        self.write_worker = TimingWriteWorker(
            replace(self.scan_request, group=group), result, restore=restore, parent=self
        )
        self.write_worker.finished.connect(self._write_done)
        self._set_running(True)
        self._show_status(f"{group.element_id} · {title}")
        self.write_worker.start()

    def _write_done(self) -> None:
        worker = self.write_worker
        self.write_worker = None
        group_id = worker.request.group.element_id
        payload = worker.payload
        status = payload.get("status")
        success = status in {"APPLIED", "RESTORED"}
        unverified = status == "RESTORE_FAILED" or bool(payload.get("rollback_errors"))
        if success:
            action = "Best timing and energy written" if status == "APPLIED" else "Scan-start timing and energy restored"
            message = f"{group_id} · {action}"
            self.machine_state.setText(message)
            self.status.setStyleSheet("")
        else:
            title = "Restore Failed" if worker.restore else "Write Best Failed"
            message = f"{group_id} · {payload.get('message') or title}"
            rollback = payload.get("rollback_errors") or {}
            if rollback:
                message += " · Rollback failed · " + " · ".join(
                    f"{name}: {error}" for name, error in rollback.items()
                )
            if unverified:
                self.machine_state.setText(f"{group_id} · timing or energy restoration unverified")
                self.status.setStyleSheet("color: #ff5f6d; font-weight: 600;")

        if payload.get("log_warning"):
            message += f" · {payload['log_warning']}"
        if success or unverified:
            cell = self.batch_table.item(self.batch_rows[group_id], 1)
            cell.setText(status.replace("_", " ").capitalize())
            cell.setToolTip(message)
        worker.deleteLater()
        self._set_running(False)
        self._show_status(message)
        if not success:
            QMessageBox.warning(self, title, message)

    def _load_history(self) -> None:
        dialog = ScanHistoryDialog(self.runtime_paths["runs_dir"], self.theme, self)
        dialog.exec_()
        dialog.deleteLater()

    def _point_received(self, point: dict[str, Any]) -> None:
        self.points_data.append(dict(point))
        append_point_row(self.table, point)
        self.table.scrollToBottom()
        self._draw_scan_progress()

    def _show_result(self, result: TimingEnergyScanResult) -> None:
        self.points_data = [point.to_mapping() for point in result.points]
        self.table.setRowCount(0)
        for point in self.points_data:
            append_point_row(self.table, point)
        best = result.best_point.to_mapping() if result.best_point else None
        self.recommendation.setText(
            (stability_summary(result.peak_point, result.best_point) or result.message or "")
            if result.max_energy_drop_mev is not None else ""
        )
        self._configure_energy_plot(result.max_energy_drop_mev)
        draw_energy_curve(self.energy_plot, self.points_data, best, live=False,
                          max_energy_drop_mev=result.max_energy_drop_mev,
                          peak=result.peak_point.to_mapping() if result.peak_point else None)

    def _diagnostic_received(
        self,
        image: Any,
        energy_mev: float,
        quality: dict[str, Any],
    ) -> None:
        self._latest_image = np.asarray(image, dtype=float)
        try:
            center = float(quality.get("center_mm"))
            self._latest_fit_center_mm = (
                center if math.isfinite(center) else None
            )
        except (TypeError, ValueError):
            self._latest_fit_center_mm = None
        self._draw_image(self._latest_image)
        details = [
            f"ENY {energy_mev:.3f} MeV · "
            f"{quality.get('valid_frames', '—')}/"
            f"{quality.get('total_frames', '—')} valid frames"
        ]
        if self._latest_fit_center_mm is not None:
            details.append(
                f"center {self._latest_fit_center_mm:+.3f} mm"
            )
        try:
            fit_r_squared = float(quality.get("fit_r_squared"))
            if math.isfinite(fit_r_squared):
                details.append(f"R² {fit_r_squared:.3f}")
        except (TypeError, ValueError):
            pass
        self.machine_state.setText(" · ".join(details))

    def _match_state_received(self, payload: dict[str, Any]) -> None:
        stage = payload.get("stage")
        energy = payload.get("energy_mev")
        if stage and energy is not None:
            self._show_status(
                f"Energy Match · {stage} · {float(energy):.3f} MeV"
            )

    def _progress_received(self, complete: int, total: int) -> None:
        self.progress.setRange(0, total)
        self.progress.setValue(complete)

    def _configure_energy_plot(self, drop: float | None) -> None:
        show_stability_columns(self.table, drop is not None)
        self.energy_plot.setMinimumHeight(255 if drop is not None else 145)

    def _draw_scan_progress(self) -> None:
        drop = self.energy_drop.value() if self.stability.isChecked() else None
        self._configure_energy_plot(drop)
        self._redraw_energy_plot(max_drop=drop)

    def _redraw_energy_plot(self, best: dict[str, Any] | None = None, *, max_drop=None) -> None:
        draw_energy_curve(self.energy_plot, self.points_data, best, max_energy_drop_mev=max_drop)

    def _draw_image(self, image: np.ndarray | None) -> None:
        axes = self.image_plot.axes
        axes.clear()
        geometry = self.config.image_geometry
        width = geometry.shape[0] * geometry.pixel_width_mm
        height = geometry.shape[1] * geometry.pixel_width_mm
        extent = (-width / 2, width / 2, -height / 2, height / 2)
        if image is None:
            group, result = self._selected_result()
            missing = result is not None and self._image_group_id != group.element_id
            axes.text(
                0.5,
                0.5,
                "No ENY image for this group" if missing else "ENY image waiting",
                color="#90a1ad" if self.theme != "light" else "#746c62",
                ha="center",
                va="center",
                transform=axes.transAxes,
            )
        else:
            analysis = np.asarray(image, dtype=float)
            if (
                self.use_background.isChecked()
                and self.background_image is not None
            ):
                analysis = np.maximum(analysis - self.background_image, 0.0)
            axes.imshow(
                analysis,
                origin="lower",
                extent=extent,
                aspect="auto",
                cmap="viridis",
            )
            self.roi_control.attach_axes(axes, extent=extent)
            if self._latest_fit_center_mm is not None:
                axes.axvline(
                    self._latest_fit_center_mm,
                    color="#ff5f6d",
                    linewidth=1.5,
                    linestyle="--",
                    label="Fitted center",
                )
                axes.legend(loc="upper right")
        axes.set_xlabel("x (mm)")
        axes.set_ylabel("y (mm)")
        self.image_plot.canvas.draw_idle()

    def _redraw_latest_image(self) -> None:
        group, _ = self._selected_result()
        image = self._latest_image
        if group is not None and group.element_id != self._image_group_id:
            image = None
        self._draw_image(image)

    def _read_image(self, action: str) -> None:
        if self.image_worker is not None and self.image_worker.isRunning():
            return
        if action == "background":
            answer = QMessageBox.question(
                self,
                "Capture ENY Background",
                "Confirm that beam is absent before capturing the background.",
                QMessageBox.Yes | QMessageBox.No,
                QMessageBox.No,
            )
            if answer != QMessageBox.Yes:
                return
        self._image_action = action
        self.image_worker = ImageReadWorker(
            self.config.flag_image_pv,
            self.config.image_geometry.shape,
            self.config.image_geometry.flip_y,
            self,
        )
        self.image_worker.done.connect(self._image_read_done)
        self.image_worker.failed.connect(self._image_read_failed)
        self.preview.setEnabled(False)
        self.capture_background.setEnabled(False)
        self._refresh_actions()
        self.image_worker.start()

    def _image_read_done(self, image: np.ndarray) -> None:
        self._latest_image = np.asarray(image, dtype=float)
        group, _ = self._selected_result()
        self._image_group_id = group.element_id if group else None
        self._latest_fit_center_mm = None
        if self._image_action == "background":
            metadata = {
                "created_at": datetime.now().astimezone().isoformat(
                    timespec="seconds"
                ),
                "machine_id": self.runtime.context.machine.id,
                "backend": self.runtime.context.control_backend.name,
                "flag_element": self.config.flag_element,
                "shape": list(self._latest_image.shape),
                "exposure_s": (
                    caget(self.config.flag_exposure_pv)
                    if self.config.flag_exposure_pv
                    else None
                ),
            }
            try:
                save_background(
                    self._latest_image,
                    self.background_path,
                    self.background_metadata_path,
                    metadata,
                )
                self.background_image = self._latest_image.copy()
                self.background_metadata = metadata
                self.use_background.setChecked(True)
                self._update_background_status()
            except (BackgroundStoreError, OSError, ValueError) as exc:
                QMessageBox.warning(self, "Background", str(exc))
        self._draw_image(self._latest_image)
        self._finish_image_worker()

    def _image_read_failed(self, message: str) -> None:
        QMessageBox.warning(self, "ENY Image", message)
        self._finish_image_worker()

    def _finish_image_worker(self) -> None:
        self.preview.setEnabled(True)
        self.capture_background.setEnabled(True)
        if self.image_worker is not None:
            self.image_worker.deleteLater()
            self.image_worker = None
        self._refresh_actions()

    def _load_latest_background(self, *, silent: bool = False) -> bool:
        if not self.background_path.is_file():
            self._update_background_status()
            return False
        try:
            image, metadata = load_background(
                self.background_path,
                self.background_metadata_path,
                expected_shape=(
                    self.config.image_geometry.shape[1],
                    self.config.image_geometry.shape[0],
                ),
            )
            if metadata.get("machine_id") not in (
                None,
                self.runtime.context.machine.id,
            ):
                raise ValueError("Background belongs to another machine.")
            if metadata.get("backend") not in (
                None,
                self.runtime.context.control_backend.name,
            ):
                raise ValueError("Background belongs to another backend.")
            if metadata.get("flag_element") not in (
                None,
                self.config.flag_element,
            ):
                raise ValueError("Background belongs to another screen.")
            self.background_image = image
            self.background_metadata = metadata
            self.use_background.setChecked(True)
            self._update_background_status()
            return True
        except (BackgroundStoreError, OSError, ValueError) as exc:
            self.use_background.setChecked(False)
            if not silent:
                QMessageBox.warning(self, "Background", str(exc))
            self._update_background_status()
            return False

    def _update_background_status(self) -> None:
        if self.background_image is None:
            self.background_status.setText("Background: none")
        else:
            created = self.background_metadata.get("created_at", "saved")
            self.background_status.setText(f"Background: {created}")

    def _set_running(self, running: bool) -> None:
        for widget in (
            self.low,
            self.high,
            self.step,
            self.timing_settle,
            self.write_best,
            self.stability,
            self.energy_drop,
            self.retest,
            self.retest_frames,
            self.samples,
            self.sample_interval,
            self.use_background,
            self.capture_background,
            self.preview,
            self.energy_settings,
            self.roi_button,
            self.roi_control,
        ):
            widget.setEnabled(not running)
        if running:
            self.roi_dialog.hide()
        self.batch_choices.setEnabled(not running)
        flags = Qt.ItemIsEnabled | Qt.ItemIsSelectable
        if not running:
            flags |= Qt.ItemIsUserCheckable
        with QSignalBlocker(self.batch_table):
            for row in range(self.batch_table.rowCount()):
                self.batch_table.item(row, 0).setFlags(flags)
        self._refresh_actions()
        self.stop.setEnabled(self.worker is not None)
        self.close_button.setEnabled(self.write_worker is None)
        self.scanActiveChanged.emit(running)

    def set_current_group_readiness(self, reason: str | None) -> None:
        if reason != self._current_group_wait_reason:
            self._current_group_wait_reason = reason
            self._refresh_actions()

    def _refresh_actions(self) -> None:
        idle = (
            self.worker is None
            and self.write_worker is None
            and self.image_worker is None
        )
        groups = self._selected_batch_groups()
        reason = self._current_group_wait_reason if self.current_group in groups else None
        self.start.setEnabled(idle and bool(groups) and not reason)
        self.start.setToolTip(reason or ("Scan checked groups" if groups else "Check at least one group"))
        self.history.setEnabled(idle)
        _, result = self._selected_result()
        can_apply = result is not None and result.can_write_best
        can_restore = bool(
            result is not None
            and result.initial_energy_mev is not None
            and all(device in result.initial_delays_us for device in DEVICES)
        )
        self.apply_best.setEnabled(idle and can_apply)
        self.restore.setEnabled(idle and can_restore)
        self.apply_best.setToolTip(
            "Write the highlighted group's best delays and shared energy setpoint"
            if can_apply else "Requires a completed scan with a valid best point"
        )
        self.restore.setToolTip(
            "Restore the group's original delays and shared energy setpoint"
            if can_restore else "Requires scan-start delay and energy values"
        )

    def _show_status(self, message: str) -> None:
        self.status.setText(str(message))

    def _apply_plot_theme(self) -> None:
        for widget in (self.energy_plot, self.image_plot):
            set_plot_theme(widget, self.theme)

    def _defer_close(self) -> bool:
        if self.worker is not None:
            self._close_requested = True
            self._stop_scan()
            return True
        if self.write_worker is not None:
            self._show_status("Wait for the timing and energy operation to finish before closing")
            return True
        return False

    def reject(self) -> None:
        if not self._defer_close():
            super().reject()

    def closeEvent(self, event) -> None:
        if self._defer_close():
            event.ignore()
            return
        super().closeEvent(event)
