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
    QDoubleSpinBox,
    QFormLayout,
    QFrame,
    QGridLayout,
    QGroupBox,
    QHBoxLayout,
    QHeaderView,
    QLabel,
    QMessageBox,
    QProgressBar,
    QPushButton,
    QScrollArea,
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
    done = pyqtSignal(object)
    group_started = pyqtSignal(int, str)
    group_finished = pyqtSignal(str, object)
    batch_done = pyqtSignal(str, str)
    batch_write = pyqtSignal(str, object)

    def __init__(
        self,
        request: TimingEnergyScanRequest,
        parent=None,
        *,
        batch_groups: tuple[TimingGroup, ...] = (),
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
        if self.batch_groups:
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
            return
        executor = TimingEnergyScanExecutor(
            self.request,
            cancel_requested=self.isInterruptionRequested,
            callbacks=callbacks,
        )
        self.done.emit(executor.run())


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
        batch_groups: tuple[TimingGroup, ...] = (),
        theme: str = "dark",
        parent=None,
    ) -> None:
        super().__init__(parent)
        if runtime.linked_energy_scan is None:
            raise ValueError("Linked timing-energy scan is not configured.")
        if group is None and not batch_groups:
            raise ValueError("Select a power-source group first.")
        self.runtime = runtime
        self.group = group
        self.batch_groups = batch_groups
        self.batch_rows = {
            group.element_id: row for row, group in enumerate(batch_groups)
        }
        self.config = runtime.linked_energy_scan
        self.theme = theme
        self.points_data: list[dict[str, Any]] = []
        self.result: TimingEnergyScanResult | None = None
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

        self.setWindowTitle(
            "Linked Timing Energy Batch Scan" if batch_groups
            else f"{group.element_id} · Linked Timing Energy Scan"
        )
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
        self.scan_title = QLabel(
            "Batch Scan" if self.batch_groups
            else f"{self.group.element_id} · HV / LLRF / SSA / KLY",
            self,
        )
        self.scan_title.setStyleSheet("font-size: 18px; font-weight: 700;")
        heading.addWidget(self.scan_title)
        heading.addStretch(1)
        self.machine_state = QLabel("Machine state will be restored after scanning", self)
        heading.addWidget(self.machine_state)
        root.addLayout(heading)

        results_splitter = QSplitter(Qt.Vertical, self)
        results_splitter.setChildrenCollapsible(False)
        results_splitter.setHandleWidth(8)
        splitter = QSplitter(Qt.Horizontal, results_splitter)
        splitter.setChildrenCollapsible(False)
        scroll = QScrollArea(splitter)
        scroll.setWidgetResizable(True)
        scroll.setFrameShape(QFrame.NoFrame)
        scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarAlwaysOff)
        left = QWidget(scroll)
        scroll.setWidget(left)
        left_layout = QVBoxLayout(left)
        left_layout.setContentsMargins(0, 0, 4, 0)
        left_layout.setSpacing(6)

        scan_box = QGroupBox("Linked timing scan", left)
        scan_form = QFormLayout(scan_box)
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
        self.samples = QSpinBox(scan_box)
        self.samples.setRange(1, 100)
        self.samples.setValue(cfg.samples_per_point)
        self.sample_interval = self._double(
            cfg.sample_interval_s,
            0.0,
            60.0,
            suffix=" s",
        )
        scan_form.addRow("Negative limit", self.low)
        scan_form.addRow("Positive limit", self.high)
        scan_form.addRow("Step", self.step)
        scan_form.addRow("After timing change", self.timing_settle)
        scan_form.addRow("Frames per point", self.samples)
        scan_form.addRow("Frame interval", self.sample_interval)
        limit = QLabel(
            f"Hard limit ±{cfg.hard_limit_us:g} μs · zero is always measured first",
            scan_box,
        )
        limit.setWordWrap(True)
        scan_form.addRow(limit)
        left_layout.addWidget(scan_box)

        diagnostic_box = QGroupBox("ENY diagnostics", left)
        diagnostic_layout = QVBoxLayout(diagnostic_box)
        background_row = QHBoxLayout()
        self.use_background = QCheckBox("Use background", diagnostic_box)
        self.capture_background = QPushButton("Capture / Replace", diagnostic_box)
        self.preview = QPushButton("Preview", diagnostic_box)
        background_row.addWidget(self.use_background)
        background_row.addWidget(self.capture_background)
        background_row.addWidget(self.preview)
        diagnostic_layout.addLayout(background_row)
        self.background_status = QLabel("Background: none", diagnostic_box)
        self.background_status.setWordWrap(True)
        diagnostic_layout.addWidget(self.background_status)

        geometry = cfg.image_geometry
        self.roi_control = ROIControl(
            image_shape=(geometry.shape[1], geometry.shape[0]),
            runtime_path=(
                self.runtime_paths["latest_dir"]
                / "roi"
                / f"{cfg.flag_element}.json"
            ),
            configured=geometry.default_roi,
            parent=diagnostic_box,
        )
        self.roi_control.warningRaised.connect(self._show_status)
        self.roi_control.roiChanged.connect(
            lambda _roi, _enabled: self._redraw_latest_image()
        )
        diagnostic_layout.addWidget(self.roi_control)
        left_layout.addWidget(diagnostic_box)

        energy_box = QGroupBox("Energy Match", left)
        energy_layout = QVBoxLayout(energy_box)
        self.energy_settings_dialog = EnergyMatchSettingsDialog(cfg, self)
        self.energy_summary = QLabel(energy_box)
        self.energy_summary.setWordWrap(True)
        self.energy_settings = QPushButton("Advanced Settings…", energy_box)
        self.energy_settings.clicked.connect(self._show_energy_settings)
        energy_layout.addWidget(self.energy_summary)
        energy_layout.addWidget(self.energy_settings)
        left_layout.addWidget(energy_box)
        left_layout.addStretch(1)
        self._update_energy_summary()
        scroll.setMinimumWidth(
            left.minimumSizeHint().width() + scroll.verticalScrollBar().sizeHint().width()
        )

        right = QSplitter(Qt.Vertical, splitter)
        right.setChildrenCollapsible(False)
        right.setHandleWidth(8)
        self.energy_plot = MplWidget(right)
        self.energy_plot.setMinimumHeight(145)
        self.image_plot = MplWidget(right)
        self.image_plot.setMinimumHeight(145)
        right.addWidget(self.energy_plot)
        right.addWidget(self.image_plot)
        right.setSizes([290, 290])
        splitter.addWidget(scroll)
        splitter.addWidget(right)
        splitter.setStretchFactor(0, 0)
        splitter.setStretchFactor(1, 1)
        splitter.setSizes([380, 980])
        results_splitter.addWidget(splitter)

        self.table = create_points_table(self)
        if self.batch_groups:
            self.batch_tabs = QTabWidget(self)
            self.batch_panel = self._build_batch_panel()
            self.batch_tabs.addTab(self.batch_panel, "Groups")
            self.batch_tabs.addTab(self.table, "Scan Points")
            results_splitter.addWidget(self.batch_tabs)
        else:
            results_splitter.addWidget(self.table)
        results_splitter.setStretchFactor(0, 1)
        results_splitter.setStretchFactor(1, 0)
        results_splitter.setSizes([600, 212])
        root.addWidget(results_splitter, 1)

        bottom = QHBoxLayout()
        self.status = QLabel("Ready", self)
        self.status.setWordWrap(True)
        self.progress = QProgressBar(self)
        self.progress.setTextVisible(True)
        self.progress.setMinimumWidth(260)
        self.start = QPushButton("Start", self)
        if self.batch_groups:
            self.start_write_best = QPushButton("Scan + Write Best", self)
            self.start_write_best.setToolTip("Write each valid best before scanning the next selected group")
            self.start_write_best.clicked.connect(lambda: self._start_scan(write_best=True))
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
        bottom.addWidget(self.status, 1)
        bottom.addWidget(self.progress)
        bottom.addWidget(self.start)
        if self.batch_groups:
            bottom.addWidget(self.start_write_best)
        bottom.addWidget(self.stop)
        bottom.addWidget(self.apply_best)
        bottom.addWidget(self.restore)
        bottom.addWidget(self.history)
        bottom.addWidget(self.close_button)
        root.addLayout(bottom)

        self.capture_background.clicked.connect(
            lambda: self._read_image("background")
        )
        self.preview.clicked.connect(lambda: self._read_image("preview"))
        self._refresh_actions()
        self._redraw_energy_plot()
        self._draw_image(None)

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
            ("Group", "Status", "Best Offset (μs)", "Measured Energy (MeV)")
        )
        table.setEditTriggers(QAbstractItemView.NoEditTriggers)
        table.setSelectionBehavior(QAbstractItemView.SelectRows)
        table.setSelectionMode(QAbstractItemView.SingleSelection)
        table.verticalHeader().hide()
        table.horizontalHeader().setSectionResizeMode(QHeaderView.ResizeToContents)
        table.horizontalHeader().setStretchLastSection(True)
        for row, group in enumerate(self.batch_groups):
            item = QTableWidgetItem(group.element_id)
            item.setCheckState(Qt.Unchecked)
            table.setItem(row, 0, item)
            for column in range(1, table.columnCount()):
                table.setItem(row, column, QTableWidgetItem("—"))
        self.batch_table = table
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
        self, group: TimingGroup | None = None
    ) -> TimingEnergyScanRequest:
        group = group or self.group
        if group is None:
            raise ValueError("Select a power-source group first.")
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

    def _start_scan(self, *, write_best: bool = False) -> None:
        if not self.start.isEnabled():
            return
        groups = self._selected_batch_groups()
        try:
            request = self._build_request(groups[0] if groups else self.group)
        except Exception as exc:
            QMessageBox.warning(self, "Invalid Scan Settings", str(exc))
            return
        target = request.group.element_id
        sequence = (
            "HV, LLRF, SSA, and KLY delays will move together. "
            "The initial timing and energy will be restored at the end."
        )
        if groups:
            target = ", ".join(group.element_id for group in groups)
            sequence = (
                "Groups will run in beamline order. Initial timing and energy will be "
                "restored after each group. Best points are saved for review."
            )
        if write_best:
            sequence = (
                "After each selected group, its best HV, LLRF, SSA and KLY delays and the "
                "shared energy setpoint will be written and verified before the next scan. "
                "Valid boundary points are included. Groups without a valid best are skipped. "
                "Stopping keeps completed writes."
            )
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
        self.result = None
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
        if groups:
            selected = {group.element_id for group in groups}
            for group in self.batch_groups:
                state = "Queued" if group.element_id in selected else "—"
                self._set_batch_row(group.element_id, state)
            self.scan_title.setText("Batch Scan")
            self.batch_tabs.setCurrentWidget(self.batch_panel)
            self.worker.group_started.connect(self._batch_group_started)
            self.worker.group_finished.connect(self._batch_group_finished)
            self.worker.batch_done.connect(self._batch_done)
            self.worker.batch_write.connect(self._batch_write_done)
        else:
            self.worker.done.connect(self._scan_done)
        self.worker.finished.connect(self.worker.deleteLater)
        self._set_running(True)
        self.worker.start()

    def _reset_scan_points(self, total: int) -> None:
        self.points_data.clear()
        self._latest_fit_center_mm = None
        self.table.setRowCount(0)
        self.progress.setRange(0, total)
        self.progress.setValue(0)
        self._redraw_energy_plot()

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
        self.scan_title.setText(f"{group_id} · HV / LLRF / SSA / KLY")
        total_groups = len(self.worker.batch_groups)
        self.progress.setFormat(f"Group {index + 1}/{total_groups} · %v/%m points")
        self._reset_scan_points(self.progress.maximum())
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
                status = "No valid point"
            elif result.best_at_boundary:
                status = "Done · best at boundary"
        if best is not None:
            self._redraw_energy_plot(best.to_mapping())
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
        for group in self.worker.batch_groups:
            cell = self.batch_table.item(self.batch_rows[group.element_id], 1)
            if cell.text() == "Queued":
                cell.setText("Not run")
            elif cell.text() == "Scanning":
                cell.setText(status.capitalize())
                cell.setToolTip(message)
        self.worker = None
        self.batch_tabs.setCurrentWidget(self.batch_panel)
        self._set_running(False)
        self._show_batch_result()
        self._show_status(message)
        if write_best:
            self.machine_state.setText(f"Groups with verified best writes: {self._batch_best_writes}")
        elif status == "DONE":
            self.machine_state.setText("Initial timing and energy restored after each group")
        self._finish_scan_close(status)

    def _selected_result(self) -> tuple[TimingGroup | None, TimingEnergyScanResult | None]:
        if not self.batch_groups:
            return self.group, self.result
        row = self.batch_table.currentRow()
        if row < 0:
            return None, None
        group = self.batch_groups[row]
        return group, self.batch_results.get(group.element_id)

    def _show_batch_result(self) -> None:
        if self.worker is not None:
            return
        group, result = self._selected_result()
        if result is None:
            self.scan_title.setText("Batch Scan")
            self.points_data.clear()
            self.table.setRowCount(0)
            self._redraw_energy_plot()
        else:
            self.scan_title.setText(f"{group.element_id} · HV / LLRF / SSA / KLY")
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

    def _scan_done(self, result: TimingEnergyScanResult) -> None:
        self.result = result
        self.worker = None
        self._set_running(False)
        self._show_result(result)
        if result.status == "DONE":
            self.machine_state.setText("Initial timing and energy restored")
            text = "Scan complete · initial timing and energy restored"
            if result.best_point is not None:
                text += (
                    f" · best {result.best_point.offset_us:+g} μs / "
                    f"{result.best_point.matched_energy_mev:.3f} MeV"
                )
            if result.best_at_boundary:
                text += " · WARNING: best point is on the scan boundary"
        else:
            text = result.message or result.status
        self._show_status(text)
        self._finish_scan_close(result.status)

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
        if self.batch_groups and (success or unverified):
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
        self._redraw_energy_plot()

    def _show_result(self, result: TimingEnergyScanResult) -> None:
        self.points_data = [point.to_mapping() for point in result.points]
        self.table.setRowCount(0)
        for point in self.points_data:
            append_point_row(self.table, point)
        best = result.best_point.to_mapping() if result.best_point else None
        draw_energy_curve(self.energy_plot, self.points_data, best, live=False)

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

    def _redraw_energy_plot(self, best: dict[str, Any] | None = None) -> None:
        draw_energy_curve(self.energy_plot, self.points_data, best)

    def _draw_image(self, image: np.ndarray | None) -> None:
        axes = self.image_plot.axes
        axes.clear()
        geometry = self.config.image_geometry
        width = geometry.shape[0] * geometry.pixel_width_mm
        height = geometry.shape[1] * geometry.pixel_width_mm
        extent = (-width / 2, width / 2, -height / 2, height / 2)
        if image is None:
            group, result = self._selected_result()
            missing = result is not None and self.batch_groups and self._image_group_id != group.element_id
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
        if self.batch_groups and group is not None and group.element_id != self._image_group_id:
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
            self.samples,
            self.sample_interval,
            self.use_background,
            self.capture_background,
            self.preview,
            self.energy_settings,
            self.roi_control,
        ):
            widget.setEnabled(not running)
        if self.batch_groups:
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

    def _refresh_actions(self) -> None:
        idle = (
            self.worker is None
            and self.write_worker is None
            and self.image_worker is None
        )
        self.start.setEnabled(idle and (not self.batch_groups or bool(self._selected_batch_groups())))
        if self.batch_groups:
            self.start_write_best.setEnabled(self.start.isEnabled())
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
