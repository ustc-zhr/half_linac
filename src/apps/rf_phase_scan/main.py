from __future__ import annotations

import json
import sys
from dataclasses import asdict
import time
from datetime import datetime
from pathlib import Path

ROOT = next(p for p in Path(__file__).resolve().parents if (p / "repo_bootstrap.py").is_file())
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
from repo_bootstrap import ensure_repo_import_path
ensure_repo_import_path(__file__)

import numpy as np
from epics import PV, caget, caput
from PyQt5.QtCore import Qt, QThread, pyqtSignal
from PyQt5.QtWidgets import (
    QApplication, QCheckBox, QComboBox, QDialog, QDialogButtonBox,
    QDoubleSpinBox, QFileDialog, QFormLayout, QFrame, QGridLayout, QGroupBox,
    QAbstractItemView, QHBoxLayout, QHeaderView, QLabel, QMainWindow,
    QMessageBox, QProgressBar, QPushButton, QSizePolicy, QSpinBox, QSplitter,
    QTableWidget, QTableWidgetItem, QTabWidget, QToolBar, QToolButton,
    QVBoxLayout, QWidget,
)
from half_linac.src.shared.app_theme import resolve_initial_theme

from half_linac.src.apps.rf_phase_scan.energy_match_tuner import (
    RFPhaseEnergyMatcher, reference_x_pixel,
)
from half_linac.src.apps.rf_phase_scan.amp_scan_ui import AmpScanPage
from half_linac.src.apps.rf_phase_scan.executor import (
    RFPhaseScanCallbacks,
    RFPhaseScanExecutor,
    RFPhaseScanRequest,
)
from half_linac.src.apps.rf_phase_scan.image_acquisition import RFImageAcquisition
from half_linac.src.apps.rf_phase_scan.history import (
    RFPhaseHistoryError,
    format_peak_history,
    latest_scan_history_path,
    load_peak_history,
)
from half_linac.src.apps.energy_spectrum.mplwidget import MplWidget as SpectrumPlot
from half_linac.src.apps.rf_phase_scan.mplwidget import MplWidget
from half_linac.src.apps.rf_phase_scan.transmission_recovery_ui import (
    TransmissionRecoveryPage,
)
from half_linac.src.apps.rf_phase_scan.spectrum_profile import (
    SpectrumProfileError, fit_projection_profile, project_image_profiles,
)
from half_linac.src.shared.energy_tuning import normalize_pipeline
from half_linac.src.shared.beam_diagnostics.background_store import (
    BackgroundStoreError, load_background, save_background,
)
from half_linac.src.shared.beam_diagnostics import ROIControl


PALETTES = {
    "dark": {
        "window": "#0f1519", "panel": "#172027", "border": "#24333d",
        "summary": "#1b262d", "text": "#e6edf2", "muted": "#90a1ad",
        "input": "#10171c", "button": "#11191f", "button_hover": "#18242c",
        "accent": "#45d0bc", "warning": "#e4b86f", "plot": "#11181e",
        "grid": "#2a3943", "trace": "#6cb6ff", "fit": "#ff5f6d",
    },
    "light": {
        "window": "#f2ede5", "panel": "#fffdf9", "border": "#d7cec1",
        "summary": "#fcf9f3", "text": "#2c3942", "muted": "#7c7368",
        "input": "#fffdf9", "button": "#f8f3eb", "button_hover": "#efe6d9",
        "accent": "#2d7f6d", "warning": "#a97118", "plot": "#fffdf8",
        "grid": "#ddd4c7", "trace": "#2f7dc5", "fit": "#d93645",
    },
}


def _frame_energies_mev(energy_setpoint, frame_centers_mm, x_reference_mm, design_eta_m):
    if not frame_centers_mm:
        return []
    setpoint = float(energy_setpoint)
    reference = float(x_reference_mm)
    eta = float(design_eta_m)
    return [
        float(setpoint * (1.0 + (float(center) - reference) * 1e-3 / eta))
        for center in frame_centers_mm
    ]


def _frame_sample_plot_data(points, phase_mode):
    x_values, energies = [], []
    phase_key = (
        "requested_phase_unwrapped_deg"
        if phase_mode == "absolute"
        else "offset_deg"
    )
    for point in points:
        phase = point.get(phase_key)
        if phase is None:
            continue
        for energy in point.get("frame_energies_mev") or ():
            if np.isfinite(float(energy)):
                x_values.append(float(phase))
                energies.append(float(energy))
    return x_values, energies


def _excluded_frame_sample_plot_data(points, phase_mode):
    x_values, energies = [], []
    phase_key = (
        "requested_phase_unwrapped_deg"
        if phase_mode == "absolute" else "offset_deg"
    )
    for point in points:
        phase = point.get(phase_key)
        if phase is None:
            continue
        frame_energies = list(point.get("frame_energies_mev") or ())
        frame_use = list(point.get("frame_use") or [True] * len(frame_energies))
        for energy, use in zip(frame_energies, frame_use):
            if not use and np.isfinite(float(energy)):
                x_values.append(float(phase))
                energies.append(float(energy))
    return x_values, energies


def build_style(p):
    icons = (Path(__file__).resolve().parent / "icons").as_posix()
    return f"""
QMainWindow, QDialog, QWidget#centralwidget {{ background: {p['window']}; color: {p['text']}; font-family: "IBM Plex Sans", "Source Han Sans SC", "Segoe UI", sans-serif; }}
QTabWidget#modeTabs {{ background: {p['window']}; }}
QTabWidget#modeTabs::pane {{ background: {p['window']}; border: none; }}
QTabBar#modeTabBar {{ background: {p['window']}; }}
QTabBar#modeTabBar::tab {{ background: {p['panel']}; color: {p['muted']}; border: 1px solid {p['border']}; border-bottom: none; border-top-left-radius: 8px; border-top-right-radius: 8px; min-width: 180px; padding: 7px 22px; margin-right: 4px; font-size: 13px; font-weight: 700; }}
QTabBar#modeTabBar::tab:hover {{ background: {p['button_hover']}; color: {p['text']}; }}
QTabBar#modeTabBar::tab:selected {{ background: {p['summary']}; color: {p['text']}; border-bottom: 2px solid {p['accent']}; }}
QSplitter#scanSplitter::handle {{ background: {p['window']}; }}
QSplitter#scanSplitter::handle:hover {{ background: {p['border']}; }}
QFrame#summaryPanel {{ background: {p['summary']}; border: 1px solid {p['border']}; border-radius: 14px; }}
QFrame#workspaceCard, QFrame#plotCard {{ background: {p['panel']}; border: 1px solid {p['border']}; border-radius: 14px; }}
QFrame#parameterCard {{ background: {p['panel']}; border: 1px solid {p['border']}; border-radius: 10px; }}
QFrame#backgroundCard, QGroupBox#dialogCard {{ background: {p['panel']}; border: 1px solid {p['border']}; border-radius: 12px; margin-top: 0; padding: 0; }}
QDialog#energySpectrumDialog QAbstractSpinBox {{ padding-right: 22px; selection-background-color: {p['accent']}; selection-color: {p['input']}; }}
QDialog#energySpectrumDialog QAbstractSpinBox:focus {{ border-color: {p['accent']}; }}
QDialog#energySpectrumDialog QAbstractSpinBox::up-button, QDialog#energySpectrumDialog QAbstractSpinBox::down-button {{ width: 18px; border: none; background: {p['input']}; }}
QDialog#energySpectrumDialog QAbstractSpinBox::up-button:hover, QDialog#energySpectrumDialog QAbstractSpinBox::down-button:hover {{ background: {p['button_hover']}; }}
QDialog#energySpectrumDialog QAbstractSpinBox::up-arrow {{ image: url("{icons}/step-up.svg"); width: 12px; height: 8px; }}
QDialog#energySpectrumDialog QAbstractSpinBox::down-arrow {{ image: url("{icons}/step-down.svg"); width: 12px; height: 8px; }}
QDialog#energySpectrumDialog QTableWidget, QDialog#energySpectrumDialog QHeaderView::section {{ font-size: 13px; }}
QDialog#energySpectrumDialog QToolBar {{ background-color: {p['plot']}; color: {p['text']}; border: none; spacing: 2px; }}
QDialog#energySpectrumDialog QToolBar QToolButton {{ background: transparent; border: none; border-radius: 4px; padding: 3px; }}
QDialog#energySpectrumDialog QToolBar QToolButton:hover {{ background-color: {p['button_hover']}; }}
QScrollArea#recoveryScanScroll,
QScrollArea#recoveryScanScroll > QWidget#qt_scrollarea_viewport,
QWidget#recoveryScanStations {{ background: {p['window']}; }}
QScrollArea#recoveryScanScroll {{ border: 1px solid {p['border']}; }}
QScrollBar#recoveryScanScrollBar:vertical {{ background: {p['input']}; border: none; width: 12px; margin: 0; }}
QScrollBar#recoveryScanScrollBar::handle:vertical {{ background: {p['muted']}; border-radius: 5px; min-height: 24px; }}
QScrollBar#recoveryScanScrollBar::handle:vertical:hover {{ background: {p['accent']}; }}
QScrollBar#recoveryScanScrollBar::add-line:vertical,
QScrollBar#recoveryScanScrollBar::sub-line:vertical {{ height: 0; }}
QScrollBar#recoveryScanScrollBar::add-page:vertical,
QScrollBar#recoveryScanScrollBar::sub-page:vertical {{ background: transparent; }}
QLabel {{ color: {p['text']}; font-size: 12px; font-weight: 600; background: transparent; }}
QLabel#summaryTitle {{ font-size: 22px; font-weight: 700; }}
QLabel#summarySubtitle, QLabel[role="muted"] {{ color: {p['muted']}; font-size: 11px; }}
QLabel#cardTitle, QLabel#dialogCardTitle {{ font-size: 14px; font-weight: 700; }}
QLabel#metricValue {{ color: {p['accent']}; font-size: 17px; font-weight: 700; }}
QComboBox, QDoubleSpinBox, QSpinBox {{ background: {p['input']}; border: 1px solid {p['border']}; border-radius: 9px; color: {p['text']}; padding: 5px 8px; min-height: 20px; }}
QComboBox QAbstractItemView {{
  background: {p['input']}; color: {p['text']};
  selection-background-color: {p['accent']}; selection-color: {p['window']};
  border: 1px solid {p['border']};
}}
QComboBox QAbstractItemView::item {{ min-height: 24px; padding: 4px 8px; color: {p['text']}; }}
QComboBox QAbstractItemView::item:disabled {{ color: {p['muted']}; }}
QPushButton {{ background: {p['button']}; border: 1px solid {p['border']}; border-radius: 10px; color: {p['text']}; padding: 4px 10px; min-height: 24px; font-weight: 700; }}
QPushButton[compact="true"] {{ padding: 4px 10px; min-height: 24px; }}
QPushButton:hover {{ background: {p['button_hover']}; }}
QPushButton:disabled {{ color: {p['muted']}; }}
QPushButton#startButton {{ border-color: {p['accent']}; }}
QPushButton#stopButton {{ border-color: {p['warning']}; }}
QToolButton#themeToggleButton {{ background: {p['button']}; border: 1px solid {p['border']}; border-radius: 11px; color: {p['text']}; font-size: 14px; font-weight: 700; }}
QToolButton#themeToggleButton:hover {{ background: {p['button_hover']}; }}
QToolButton#themeToggleButton:pressed {{ background: {p['input']}; }}
QTableWidget {{ background: {p['input']}; color: {p['text']}; border: 1px solid {p['border']}; gridline-color: {p['border']}; selection-background-color: {p['button_hover']}; }}
QDialog QTableWidget, QFileDialog QAbstractItemView, QFileDialog QLineEdit {{
  background: {p['input']}; color: {p['text']};
  alternate-background-color: {p['summary']};
  selection-background-color: {p['accent']}; selection-color: {p['input']};
  border: 1px solid {p['border']};
}}
QFileDialog QComboBox QAbstractItemView::item:selected {{ background: {p['accent']}; color: {p['input']}; }}
QFileDialog QLineEdit:focus {{ border-color: {p['accent']}; }}
QFileDialog QToolButton {{ background: {p['window']}; color: {p['text']}; }}
QFileDialog QToolButton:hover, QFileDialog QToolButton:checked {{ background: {p['border']}; }}
QFileDialog QToolButton:disabled {{ color: {p['muted']}; }}
QDialog#batchHistoryDialog QScrollBar,
QFileDialog QScrollBar {{ background: {p['input']}; color: {p['text']}; }}
QHeaderView::section {{ background: {p['summary']}; color: {p['text']}; border: none; border-right: 1px solid {p['border']}; border-bottom: 1px solid {p['border']}; padding: 5px; font-weight: 700; }}
QHeaderView#scanTableHeader::section {{ font-size: 13px; }}
QCheckBox {{ color: {p['text']}; font-size: 12px; font-weight: 600; spacing: 8px; }}
QCheckBox::indicator {{ width: 16px; height: 16px; border: 1px solid {p['border']}; border-radius: 4px; background-color: {p['input']}; }}
QCheckBox::indicator:checked {{ background-color: {p['accent']}; border: 2px solid {p['text']}; }}
QCheckBox[stageSelector="true"] {{ background: transparent; border: none; spacing: 0; }}
QCheckBox[stageSelector="true"]::indicator {{ width: 16px; height: 16px; border: 1px solid {p['border']}; border-radius: 4px; background-color: {p['input']}; }}
QCheckBox[stageSelector="true"]::indicator:checked {{ background-color: {p['accent']}; border: 1px solid {p['accent']}; }}
QProgressBar {{ background: {p['input']}; border: 1px solid {p['border']}; border-radius: 7px; color: {p['text']}; min-height: 12px; text-align: center; }}
QProgressBar::chunk {{ background: {p['accent']}; border-radius: 6px; }}
"""


def build_status_strip_style(p):
    return f"""
QWidget#statusStrip {{ background: {p['input']}; border: 1px solid {p['border']}; border-radius: 10px; }}
QFrame#statusItem {{ background: transparent; border: none; border-left: 4px solid {p['muted']}; border-radius: 0; }}
QFrame#statusItem[tone="success"] {{ border-left-color: {p['accent']}; }}
QFrame#statusItem[tone="warning"] {{ border-left-color: {p['warning']}; }}
QFrame#statusSeparator {{ background: {p['border']}; min-width: 1px; max-width: 1px; border: none; }}
QLabel[role="title"] {{ color: {p['muted']}; background: transparent; border: none; font-size: 9px; font-weight: 700; letter-spacing: 0.8px; }}
QLabel[role="value"][tone="subtle"] {{ color: {p['text']}; background: transparent; border: none; font-size: 13px; font-weight: 700; }}
QLabel[role="value"][tone="success"] {{ color: {p['accent']}; background: transparent; border: none; font-size: 13px; font-weight: 700; }}
QLabel[role="value"][tone="warning"] {{ color: {p['warning']}; background: transparent; border: none; font-size: 13px; font-weight: 700; }}
"""


class RFPhaseStatusStrip(QWidget):
    def __init__(self, parent=None):
        super().__init__(parent)
        self._items = {}
        self.setObjectName("statusStrip")
        layout = QHBoxLayout(self)
        layout.setContentsMargins(8, 4, 8, 4)
        layout.setSpacing(0)
        self._layout = layout

    def add_item(self, key, title, value):
        if self._items:
            separator = QFrame(self)
            separator.setObjectName("statusSeparator")
            separator.setFrameShape(QFrame.VLine)
            separator.setFrameShadow(QFrame.Plain)
            self._layout.addWidget(separator)
        container = QFrame(self)
        container.setObjectName("statusItem")
        container.setProperty("tone", "subtle")
        container.setMinimumWidth(112)
        container.setSizePolicy(QSizePolicy.Minimum, QSizePolicy.Fixed)
        inner = QVBoxLayout(container)
        inner.setContentsMargins(8, 0, 6, 0)
        inner.setSpacing(2)
        title_label = QLabel(title, container)
        title_label.setProperty("role", "title")
        value_label = QLabel(value, container)
        value_label.setProperty("role", "value")
        value_label.setProperty("tone", "subtle")
        value_label.setWordWrap(False)
        value_label.setSizePolicy(QSizePolicy.Minimum, QSizePolicy.Fixed)
        inner.addWidget(title_label)
        inner.addWidget(value_label)
        self._layout.addWidget(container)
        self._items[key] = (container, value_label)
        self._sync_item_width(container, value_label)

    def finish(self):
        self._layout.addStretch(1)

    def apply_theme(self, palette):
        self.setStyleSheet(build_status_strip_style(palette))
        for container, value_label in self._items.values():
            self._sync_item_width(container, value_label)
            self._refresh_tone(container, value_label)

    def set_item(self, key, text, tone="subtle", tooltip=None):
        item = self._items.get(key)
        if item is None:
            return
        container, value_label = item
        container.setProperty("tone", tone)
        value_label.setProperty("tone", tone)
        value_label.setText(text)
        self._sync_item_width(container, value_label)
        container.setToolTip(tooltip or "")
        value_label.setToolTip(tooltip or "")
        self._refresh_tone(container, value_label)

    @staticmethod
    def _sync_item_width(container, value_label):
        value_label.setMinimumWidth(0)
        value_label.updateGeometry()
        value_label.setMinimumWidth(value_label.sizeHint().width())
        value_label.updateGeometry()
        container.updateGeometry()

    @staticmethod
    def _refresh_tone(container, value_label):
        for widget in (container, value_label):
            widget.style().unpolish(widget)
            widget.style().polish(widget)
            widget.update()
from half_linac.src.apps.rf_phase_scan.phase_energy_scan import (
    EnergyMatchResult, PhaseEnergyScanner, PhaseScanPoint, PhaseScanSettings,
    aggregate_frame_energies, fit_phase_energy_curve, wait_for_phase_readback,
)
from half_linac.src.apps.rf_phase_scan.phase_scan_log import PhaseEnergyScanLog
from half_linac.src.shared.machine_profile.app_runtime import resolve_app_runtime_paths
from half_linac.src.shared.machine_profile import (
    MachineProfileError, RuntimeContextWidget, get_workflow, list_elements, load_app_context,
    require_workflow_write_allowed, resolve_channel, resolve_element_image_geometry,
    resolve_write_target, workflow_writes_allowed, EnergyControlLock,
)


def _factory(*, image_pv, image_shape, pixel_width_mm, bend_pv, scan, progress, cancel,
             remove_bg=False, bg_image=None, roi=None):
    return RFPhaseEnergyMatcher(
        flag_pv_obj=image_pv, flag_pixel=image_shape, bend_pv=bend_pv,
        design_eta_m=float(scan["design_eta_m"]),
        progress_callback=progress, remove_bg=remove_bg, bg_image=bg_image, roi=roi,
        flip_y=bool(scan.get("image_flip_y", False)),
        settle_time_s=float(scan.get("settle_time_s", 3)),
        restore_initial_on_failure=bool(scan.get("restore_initial_on_failure", True)),
        cancel_requested=cancel,
        restore_initial_on_cancel=True,
        frame_samples=int(scan.get("frame_samples", 3)),
        min_valid_frames=int(scan.get("min_valid_frames", 2)),
        frame_interval_s=float(scan.get("frame_interval_s", 0.2)),
        pixel_width_mm=float(pixel_width_mm),
        profile_fit_method=str(scan.get("profile_fit_method", "Gauss fit")),
        min_fit_r_squared=float(scan.get("min_fit_r_squared", 0.7)),
        beam_presence_sigma=float(scan.get("beam_presence_sigma", 6.0)),
        beam_presence_min_area_px=int(scan.get("beam_presence_min_area_px", 50)),
        x_reference_mm=float(scan.get("x_reference_mm", 0.0)),
        center_lock_trigger_mm=scan.get("center_lock_trigger_mm"),
        center_tolerance_mm=float(scan.get("center_tolerance_mm", 0.2)),
        max_iterations=int(scan.get("max_iterations", 6)),
        max_correction_step_mev=float(scan.get("max_correction_step_mev", 25)),
        objective=str(scan.get("objective", "profile_lock")),
        pipeline=scan.get("pipeline"),
    )


class ScanThread(QThread):
    point = pyqtSignal(dict)
    diagnostic = pyqtSignal(object, float, dict)
    done = pyqtSignal(dict)
    state = pyqtSignal(str)
    progress = pyqtSignal(int, int)
    match_state = pyqtSignal(dict)

    def __init__(self, *, context, target, settings, scan, image_pv, image_shape,
                 pixel_width_mm, phase_pv, phase_readback_pv, phase_verification,
                 energy_pv, remove_bg, bg_image,
                 background_metadata, point_measurement, roi=None):
        super().__init__()
        self.context, self.target, self.settings = context, target, settings
        self.scan, self.image_pv, self.image_shape = dict(scan), image_pv, image_shape
        self.pixel_width_mm = float(pixel_width_mm)
        self.phase_pv = phase_pv
        self.phase_readback_pv = phase_readback_pv
        self.phase_verification = dict(phase_verification)
        self.energy_pv = energy_pv
        self.remove_bg = bool(remove_bg)
        self.bg_image = bg_image
        self.acquisition = RFImageAcquisition(
            image_pv,
            image_shape,
            pixel_width_mm,
            background=bg_image if remove_bg else None,
            roi=roi,
            flip_y=bool(self.scan.get("image_flip_y", False)),
            beam_presence_sigma=float(self.scan.get("beam_presence_sigma", 6.0)),
            beam_presence_min_area_px=int(
                self.scan.get("beam_presence_min_area_px", 50)
            ),
        )
        self.background_metadata = dict(background_metadata or {})
        self.point_measurement = dict(point_measurement)
        self._match_count = 0

    def _match(self, center, low, high, attempt):
        scan = dict(self.scan)
        scan.update(min=float(low), max=float(high), start_energy=float(center))
        scan["frame_samples"] = int(self.point_measurement["samples"])
        scan["min_valid_frames"] = int(self.point_measurement["min_valid_samples"])
        scan["frame_interval_s"] = float(self.point_measurement["interval_s"])
        if self._match_count == 0:
            pipeline_name = "initial"
        else:
            pipeline_name = "tracking"
        configured_pipelines = self.scan.get("pipelines", {})
        scan["pipeline"] = configured_pipelines.get(pipeline_name)
        # Accept the old flat keys while profiles migrate to ``pipelines``.
        if scan["pipeline"] is None:
            scan["pipeline"] = self.scan.get(f"{pipeline_name}_pipeline")
        scan["objective"] = str(
            self.scan.get(f"{pipeline_name}_objective", "profile_lock")
        )
        self._match_count += 1
        scan["pipeline"] = normalize_pipeline(
            scan.get("pipeline"), legacy_objective=scan["objective"]
        )
        tuner = _factory(
            image_pv=self.image_pv,
            image_shape=self.image_shape,
            pixel_width_mm=self.pixel_width_mm,
            bend_pv=self.energy_pv,
            scan=scan,
            progress=self._match_progress,
            cancel=self.isInterruptionRequested,
            remove_bg=self.remove_bg,
            bg_image=self.bg_image,
            roi=self.acquisition.roi,
        )
        best = tuner.run(
            B_min=float(low),
            B_max=float(high),
            start_energy=float(center),
            center_lock_config=dict(
                scan.get("stages", {}).get("center_lock", scan.get("center_lock", {}))
            ),
        )
        info = tuner.center_lock_result or {}
        measurement = tuner.result_measurement
        if best is not None and measurement is not None:
            energy_setpoint = float(measurement["energy"])
            frame_energies_mev = _frame_energies_mev(
                energy_setpoint,
                measurement.get("frame_centers_mm"),
                scan.get("x_reference_mm", 0.0),
                scan["design_eta_m"],
            )
            center_offset_mm = (
                float(measurement["center_mm"])
                - float(scan.get("x_reference_mm", 0.0))
            )
            energy_statistics = aggregate_frame_energies(
                frame_energies_mev, min_frames=1
            )
            if energy_statistics is None:
                return EnergyMatchResult(
                    False, "MEASUREMENT_FAILED",
                    message="No finite per-frame energy remained after measurement.",
                )
            beam_energy = energy_statistics["mean_mev"]
            residual_energy = beam_energy - energy_setpoint
            measurement_mode = str(
                info.get("measurement_mode", "position_inference")
            )
            center_lock_applied = bool(info.get("center_lock_applied", False))
            self.diagnostic.emit(
                measurement["raw_image"],
                energy_setpoint,
                {
                    "valid_frames": int(measurement["valid_frames"]),
                    "total_frames": int(measurement["total_frames"]),
                    "fit_r_squared": measurement["fit_r_squared"],
                    "beam_energy_mev": beam_energy,
                    "energy_standard_deviation_mev": energy_statistics[
                        "standard_deviation_mev"
                    ],
                    "measurement_mode": measurement_mode,
                    "center_lock_applied": center_lock_applied,
                },
            )
            return EnergyMatchResult(
                ok=True, status=tuner.get_last_status(), energy_mev=beam_energy,
                energy_setpoint_mev=energy_setpoint,
                residual_energy_mev=residual_energy,
                energy_standard_deviation_mev=energy_statistics[
                    "standard_deviation_mev"
                ],
                energy_standard_error_mev=energy_statistics[
                    "standard_error_mev"
                ],
                measurement_mode=measurement_mode,
                center_lock_applied=center_lock_applied,
                message=tuner.get_last_message(),
                center_offset_mm=center_offset_mm,
                brightness=float(measurement["brightness"]),
                valid_frames=int(measurement["valid_frames"]),
                total_frames=int(measurement["total_frames"]),
                invalid_frames=int(measurement["invalid_frames"]),
                fit_method=str(measurement["fit_method"]),
                fit_r_squared=measurement["fit_r_squared"],
                center_spread_mm=measurement.get("center_spread_mm"),
                frame_centers_mm=measurement.get("frame_centers_mm"),
                frame_energies_mev=frame_energies_mev,
                frame_rejection_reasons=measurement.get("frame_rejection_reasons"),
                frame_fit_methods=measurement.get("frame_fit_methods"),
                frame_fit_r_squared=measurement.get("frame_fit_r_squared"),
                frame_brightness=measurement.get("frame_brightness"),
                fallback_reasons=measurement.get("fallback_reasons"),
                gaussian_frames=measurement.get("gaussian_frames"),
                centroid_frames=measurement.get("centroid_frames"),
                beam_threshold=measurement.get("beam_threshold"),
                beam_area_px=measurement.get("beam_area_px"),
                beam_major_axis_px=measurement.get("beam_major_axis_px"),
                beam_minor_axis_px=measurement.get("beam_minor_axis_px"),
                beam_aspect_ratio=measurement.get("beam_aspect_ratio"),
                beam_orientation_rad=measurement.get("beam_orientation_rad"),
            )
        diagnostic = dict(tuner.acquisition.last_diagnostic or {})
        return EnergyMatchResult(
            ok=False, status=tuner.get_last_status(),
            message=tuner.get_last_message(),
            center_offset_mm=info.get("final_offset_mm"),
            brightness=info.get("brightness"),
            valid_frames=diagnostic.get("valid_frames", info.get("valid_frames")),
            total_frames=diagnostic.get("total_frames"),
            invalid_frames=diagnostic.get("invalid_frames"),
            fit_method=info.get("fit_method"),
            fit_r_squared=info.get("fit_r_squared"),
            center_spread_mm=diagnostic.get("center_spread_mm"),
            frame_centers_mm=diagnostic.get("frame_centers_mm"),
            frame_rejection_reasons=diagnostic.get("frame_rejection_reasons"),
            frame_fit_methods=diagnostic.get("frame_fit_methods"),
            frame_fit_r_squared=diagnostic.get("frame_fit_r_squared"),
            frame_brightness=diagnostic.get("frame_brightness"),
            fallback_reasons=diagnostic.get("fallback_reasons"),
            gaussian_frames=diagnostic.get("gaussian_frames"),
            centroid_frames=diagnostic.get("centroid_frames"),
        )

    def _match_progress(self, payload):
        update = dict(payload)
        raw_image = update.pop("raw_image", None)
        if raw_image is not None:
            self.diagnostic.emit(
                raw_image,
                float(update["energy_mev"]),
                {
                    "valid_frames": update.get("valid_frames"),
                    "total_frames": update.get("total_frames"),
                    "fit_r_squared": update.get("fit_r_squared"),
                    "match_stage": update.get("stage"),
                },
            )
        self.match_state.emit(update)


    def run(self):
        request = RFPhaseScanRequest(
            context=self.context,
            target=self.target,
            settings=self.settings,
            scan=self.scan,
            image_pv=self.image_pv,
            image_shape=tuple(self.image_shape),
            pixel_width_mm=self.pixel_width_mm,
            phase_pv=self.phase_pv,
            phase_readback_pv=self.phase_readback_pv,
            phase_verification=self.phase_verification,
            energy_pv=self.energy_pv,
            remove_bg=self.remove_bg,
            bg_image=self.bg_image,
            background_metadata=self.background_metadata,
            point_measurement=self.point_measurement,
            roi=self.acquisition.roi,
        )
        callbacks = RFPhaseScanCallbacks(
            point=self.point.emit,
            diagnostic=self.diagnostic.emit,
            state=self.state.emit,
            progress=self.progress.emit,
            match_state=self.match_state.emit,
        )
        result = RFPhaseScanExecutor(
            request,
            cancel_requested=self.isInterruptionRequested,
            callbacks=callbacks,
            manage_lock=True,
        ).run()
        self.done.emit(result)

    def _set_phase(self, value):
        if not caput(self.phase_pv, float(value), wait=True, timeout=5):
            raise RuntimeError("LLRF phase setpoint write failed.")
        wait_for_phase_readback(
            lambda: caget(self.phase_readback_pv),
            float(value),
            tolerance_deg=float(self.phase_verification["tolerance_deg"]),
            timeout_s=float(self.phase_verification["timeout_s"]),
            poll_interval_s=float(self.phase_verification["poll_interval_s"]),
        )

    def _progress(self, payload, log):
        event = str(payload.get("event", ""))
        if event in {"phase_set", "match_start"}:
            self.state.emit("Running")
        elif event == "restore":
            self.state.emit("Restoring")
        if event in {"phase_set", "match_start", "restore"}:
            log.write(event, **{key: value for key, value in payload.items() if key != "event"})
        if event == "point":
            point = dict(payload.get("point") or {})
            log.record_point(point)
            self.point.emit(point)
            self.progress.emit(
                int(point.get("acquisition_index", point.get("index", 0))) + 1,
                int(self.settings.points),
            )


class RFPhaseScanWindow(QMainWindow):
    def __init__(self):
        super().__init__()
        self.setMinimumSize(1200, 900)
        self.resize(1500, 1040)
        self.context = load_app_context("rf_phase_scan")
        self.current_theme = resolve_initial_theme()
        self.setWindowTitle(f"{self.context.machine.display_name} RF Tuning")
        self.config = dict(get_workflow(self.context.profile, "rf_phase_scan"))
        self.runtime_paths = resolve_app_runtime_paths(Path(__file__).resolve().parent, self.context)
        self.thread = None
        self.batch_dialog = None
        self.recovery_page = None
        self.crest_page = None
        self.amp_page = None
        self._phase_selection = None
        self._batch_selection = None
        self.scan_enabled = workflow_writes_allowed(self.context, "rf_phase_scan")
        if "scan" not in self.config:
            self._build_tuning_tabs()
            self._apply_theme()
            return
        self.station = self.config
        self.batch_config = dict(self.config.get("batch", {}))
        self.diagnostics = dict(self.config["diagnostics"])
        diagnostic_geometry = resolve_element_image_geometry(
            self.context,
            self.diagnostics["flag_element"],
            self.context.control_backend.name,
        )
        self.image_flip_y = diagnostic_geometry.flip_y
        self.preview_energy_mev = float(self.config.get("preview_energy_mev", 2200.0))
        self.targets = []
        if self.scan_enabled and self.config.get("enabled", True):
            for element in list_elements(self.context, kind="rf"):
                if "llrf" in element.tags and "wrapped_phase" in element.tags:
                    try: self.targets.append(resolve_write_target(self.context, element.id, logical_channel="phase_set", unit="deg"))
                    except MachineProfileError: pass
        self.combo = QComboBox()
        self.combo.addItems([t.element_id for t in self.targets])
        default = str(self.config.get("default_element", ""))
        idx = self.combo.findText(default)
        if idx >= 0:
            self.combo.setCurrentIndex(idx)
        scan_config = dict(self.config["scan"])
        phase_config = dict(scan_config["phase"])
        self.phase_verification = dict(phase_config.get("readback_verification", {}))
        self.phase_verification.setdefault("channel", "phase_readback")
        self.phase_verification.setdefault("tolerance_deg", 0.1)
        self.phase_verification.setdefault("timeout_s", 2.0)
        self.phase_verification.setdefault("poll_interval_s", 0.05)
        tracking_config = dict(scan_config["energy_tracking"])
        sampling_config = dict(scan_config["point_measurement"])
        self.phase_mode = QComboBox()
        self.phase_mode.addItem("Relative", "relative")
        self.phase_mode.addItem("Absolute", "absolute")
        mode_index = self.phase_mode.findData(str(phase_config.get("mode", "relative")))
        self.phase_mode.setCurrentIndex(max(mode_index, 0))
        self.low = self._spin(float(phase_config.get("low", -30)), -720, 720)
        self.high = self._spin(float(phase_config.get("high", 30)), -720, 720)
        self.points = QSpinBox()
        self.points.setRange(3, 721)
        self.points.setValue(int(phase_config.get("steps", 13)))
        self.settle = self._spin(float(phase_config.get("settle_time_s", 1)), 0, 60)
        self.tracking = self._spin(float(tracking_config.get("tracking_half_window_mev", 25)), 0.01, 1000)
        self.measurement_samples = QSpinBox()
        self.measurement_samples.setRange(1, 100)
        self.measurement_samples.setValue(int(sampling_config.get("samples_per_point", 5)))
        self.measurement_interval = self._spin(float(sampling_config.get("sample_interval_s", 0.2)), 0, 60)
        self.auto_tune_config = dict(self.config["energy_match"])
        self.auto_tune_defaults = dict(self.config["energy_match_defaults"])
        self.auto_tune_stages = dict(self.auto_tune_defaults.get("stages", {}))
        if not self.auto_tune_stages:
            self.auto_tune_stages = {
                name: dict(self.auto_tune_defaults.get(name, {}))
                for name in ("center_lock",)
                if self.auto_tune_defaults.get(name) is not None
            }
        auto_scan = dict(self.auto_tune_config["range"])
        self.auto_tune_settle = self._spin(
            float(auto_scan["settle_time_s"]), 0, 60
        )
        auto_center_lock = dict(self.auto_tune_stages.get("center_lock", {}))
        auto_center_lock.update(self.auto_tune_config.get("center_lock", {}))
        auto_measurement = dict(self.auto_tune_defaults.get("measurement", {}))
        auto_measurement.update(self.auto_tune_config.get("measurement", {}))
        beam_presence = dict(auto_measurement.get("beam_presence", {}))
        self.beam_presence_sigma = float(beam_presence.get("sigma_threshold", 6.0))
        self.beam_presence_min_area_px = int(beam_presence.get("min_area_px", 50))
        self.min_fit_r_squared = float(
            auto_measurement.get("min_fit_r_squared", auto_center_lock.get("min_fit_r_squared", 0.7))
        )
        self.auto_tune_min_fit_r_squared = QDoubleSpinBox()
        self.auto_tune_min_fit_r_squared.setRange(0.0, 1.0)
        self.auto_tune_min_fit_r_squared.setDecimals(2)
        self.auto_tune_min_fit_r_squared.setSingleStep(0.05)
        self.auto_tune_min_fit_r_squared.setValue(self.min_fit_r_squared)
        self.auto_tune_lock_trigger = self._spin(
            float(auto_center_lock.get("center_lock_trigger_mm", 10.0)), 0.01, 100
        )
        self.auto_tune_center_tolerance = self._spin(
            float(auto_center_lock["center_tolerance_mm"]), 0.01, 10
        )
        self.auto_tune_lock_trigger.setToolTip(
            "Start physical center lock only when the fitted center exceeds this "
            "offset; otherwise infer beam energy from dispersion."
        )
        self.auto_tune_center_tolerance.setToolTip(
            "Required final center error after physical center lock."
        )
        self.auto_tune_max_offset = self._spin(float(auto_center_lock["max_correction_step_mev"]), 0.01, 1000)
        self.auto_tune_fine_steps = QSpinBox()
        self.auto_tune_fine_steps.setRange(1, 100)
        self.auto_tune_fine_steps.setValue(int(auto_center_lock["max_iterations"]))
        self.auto_tune_settings_button = QPushButton("Settings...")
        self.auto_tune_settings_summary = QLabel()
        self.auto_tune_settings_summary.setProperty("role", "muted")
        self.auto_tune_settings_summary.setWordWrap(True)
        self._build_auto_tune_dialog()
        self._auto_tune_default_values = self._auto_tune_settings_values()
        self._update_auto_tune_settings_summary()
        self.use_background = QCheckBox("Use background")
        self.load_background_button = QPushButton("Load File")
        self.capture_background_button = QPushButton("Sample BG")
        self.background_status = QLabel("BG: None")
        self.background_status.setProperty("role", "field")
        self.background_settings_button = QPushButton("Manage...")
        self.background_settings_button.clicked.connect(self._show_background_dialog)
        self.background_image = None
        self.background_metadata = {}
        self.background_image_path = None
        self.runtime_paths["background_image_path"] = self.runtime_paths["latest_dir"] / "background.npy"
        self.runtime_paths["background_metadata_path"] = self.runtime_paths["latest_dir"] / "background.json"
        roi_geometry = resolve_element_image_geometry(self.context, self.diagnostics["flag_element"], self.context.control_backend.name)
        self.roi_control = ROIControl(
            image_shape=(roi_geometry.shape[1], roi_geometry.shape[0]),
            runtime_path=self.runtime_paths["latest_dir"] / "roi" / f"{self.diagnostics['flag_element']}.json",
            configured=roi_geometry.default_roi,
        )
        self.roi_control.warningRaised.connect(lambda message: self.statusBar().showMessage(message, 8000))
        self.roi_control.roiChanged.connect(self._roi_changed)
        self.roi_dialog = None
        self.roi_status_label = QLabel("ROI: Off")
        self.roi_status_label.setProperty("role", "field")
        self.roi_button = QPushButton("Edit...")
        self.roi_button.clicked.connect(self._show_roi_dialog)
        self.preview_button = QPushButton("Preview")
        self.preview_button.clicked.connect(self.preview_current_diagnostic)
        self.fit_status_label = QLabel("Fit: Gaussian · waiting")
        self.fit_status_label.setProperty("role", "field")
        self.progress = QProgressBar()
        self.progress.setRange(0, self.points.value())
        self.progress.setValue(0)
        self.progress.setTextVisible(False)
        self.progress.setVisible(False)
        self.result = QLabel(
            "Machine state unchanged"
            if self.scan_enabled
            else f"Preview only · nominal energy {self.preview_energy_mev:g} MeV"
        )
        self.result.setProperty("role", "muted")
        self.result.setWordWrap(True)
        self.plot = MplWidget()
        for toolbar in self.plot.findChildren(QToolBar):
            toolbar.hide()
        self.plot.setMinimumHeight(260)
        self.plot.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Expanding)
        self.image_plot = MplWidget()
        for toolbar in self.image_plot.findChildren(QToolBar):
            toolbar.hide()
        self.image_plot.setMinimumHeight(280)
        self.image_plot.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Expanding)
        self.energy_axis = None
        self.latest_diagnostic = None
        self.last_fit = None
        self.last_initial_phase = None
        self.active_phase_mode = str(self.phase_mode.currentData())
        self.spectrum_summary = QLabel("Energy N/A  |  Spread N/A  |  Fit waiting")
        self.spectrum_summary.setProperty("role", "muted")
        self.start = QPushButton("Start scan")
        self.start.setObjectName("startButton")
        self.batch_button = QPushButton("Batch…")
        self.stop = QPushButton("Stop")
        self.history_button = QPushButton("History...")
        self.review_button = QPushButton("Review data...")
        self.review_button.setEnabled(False)
        self.stop.setObjectName("stopButton")
        self.stop.setEnabled(False)
        self.start.clicked.connect(self.start_scan)
        self.batch_button.clicked.connect(self._show_batch_dialog)
        self.batch_button.setVisible(bool(self.batch_config.get("enabled", False)))
        self.stop.clicked.connect(self.stop_scan)
        self.history_button.clicked.connect(self._show_peak_history)
        self.load_background_button.clicked.connect(self.load_background_file)
        self.capture_background_button.clicked.connect(self.capture_background)
        self.use_background.toggled.connect(self._background_toggled)
        body = QWidget()
        body.setObjectName("centralwidget")
        root = QVBoxLayout(body)
        root.setContentsMargins(16, 14, 16, 16)
        root.setSpacing(12)

        summary = QFrame()
        summary.setObjectName("summaryPanel")
        summary_layout = QVBoxLayout(summary)
        summary_layout.setContentsMargins(12, 10, 12, 10)
        summary_layout.setSpacing(6)
        header_layout = QHBoxLayout()
        header_layout.setContentsMargins(0, 0, 0, 0)
        header_layout.setSpacing(12)
        title = QLabel("Crest & Gain")
        title.setObjectName("summaryTitle")
        runtime_context = RuntimeContextWidget(
            machine_id=self.context.machine.id,
            machine_display_name=self.context.machine.display_name,
            control_backend=self.context.control_backend.name,
            parent=summary,
        )
        self.theme_toggle_button = QToolButton(summary)
        self.theme_toggle_button.setObjectName("themeToggleButton")
        self.theme_toggle_button.setFixedSize(32, 32)
        self.theme_toggle_button.clicked.connect(self._toggle_theme)
        header_layout.addWidget(title)
        header_layout.addStretch(1)
        header_layout.addWidget(runtime_context)
        header_layout.addWidget(self.theme_toggle_button)
        summary_layout.addLayout(header_layout)

        self.status_panel = RFPhaseStatusStrip(summary)
        self.status_panel.add_item("device", "Device", self.combo.currentText() or "No LLRF")
        self.status_panel.add_item("station", "Station", str(self.diagnostics["flag_element"]))
        self.status_panel.add_item(
            "scan",
            "Scan",
            "Ready" if self.targets else "Preview only",
        )
        self.status_panel.add_item(
            "restore",
            "Restore",
            "Not run" if self.scan_enabled else "Not applicable",
        )
        self.status_panel.finish()
        self.status_panel.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Fixed)
        summary_layout.addWidget(self.status_panel)
        root.addWidget(summary)

        workspace = QHBoxLayout()
        workspace.setSpacing(12)
        control_column = QVBoxLayout()
        control_column.setSpacing(10)
        control_panel = QWidget()
        control_panel.setFixedWidth(360)
        controls_layout = QVBoxLayout(control_panel)
        controls_layout.setContentsMargins(0, 0, 0, 0)
        controls_layout.setSpacing(10)

        def parameter_card(title, form):
            card = QFrame()
            card.setObjectName("parameterCard")
            layout = QVBoxLayout(card)
            layout.setContentsMargins(12, 10, 12, 11)
            layout.setSpacing(8)
            layout.addWidget(self._section_title(title))
            layout.addLayout(form)
            controls_layout.addWidget(card)
            return card

        phase_form = QFormLayout()
        phase_form.setSpacing(7)
        phase_form.addRow("LLRF", self.combo)
        phase_form.addRow("Phase mode", self.phase_mode)
        self.low_label = QLabel()
        self.high_label = QLabel()
        phase_form.addRow(self.low_label, self.low)
        phase_form.addRow(self.high_label, self.high)
        phase_form.addRow("Points", self.points)
        phase_form.addRow("Phase settle time", self.settle)
        phase_form.addRow("Samples per point", self.measurement_samples)
        phase_form.addRow("Sample interval", self.measurement_interval)
        parameter_card("Phase scan", phase_form)

        energy_form = QFormLayout()
        energy_form.setSpacing(7)
        energy_form.addRow("Correction window", self.tracking)
        parameter_card("Energy tracking", energy_form)

        auto_tune_header = QHBoxLayout()
        auto_tune_header.addWidget(self._section_title("Energy Match"))
        auto_tune_header.addStretch(1)
        auto_tune_header.addWidget(self.auto_tune_settings_button)
        match_card = QFrame()
        match_card.setObjectName("parameterCard")
        match_layout = QVBoxLayout(match_card)
        match_layout.setContentsMargins(12, 10, 12, 11)
        match_layout.setSpacing(8)
        match_layout.addLayout(auto_tune_header)
        match_layout.addWidget(self.auto_tune_settings_summary)
        controls_layout.addWidget(match_card)

        controls_layout.addStretch(1)
        action_layout = QHBoxLayout()
        action_layout.setContentsMargins(12, 0, 12, 0)
        action_layout.setSpacing(8)
        action_layout.addWidget(self.start, 1)
        action_layout.addWidget(self.batch_button)
        action_layout.addWidget(self.stop)
        controls_layout.addLayout(action_layout)
        controls_layout.addWidget(self.progress)
        control_panel.setEnabled(bool(self.targets))

        control_column.addWidget(control_panel, 1)

        plot_card = QFrame()
        plot_card.setObjectName("plotCard")
        plot_layout = QVBoxLayout(plot_card)
        plot_layout.setContentsMargins(14, 13, 14, 12)
        plot_layout.setSpacing(8)
        phase_plot_header = QHBoxLayout()
        phase_plot_header.addWidget(self._section_title("Phase-Energy"))
        phase_plot_header.addStretch(1)
        phase_plot_header.addWidget(self.history_button)
        phase_plot_header.addWidget(self.review_button)
        plot_layout.addLayout(phase_plot_header)
        plot_layout.addWidget(self.plot, 2)
        diagnostic_header = QHBoxLayout()
        diagnostic_header.setContentsMargins(0, 0, 0, 0)
        diagnostic_header.addWidget(
            self._section_title(f"{self.diagnostics['flag_element']} Image / Energy Spectrum")
        )
        diagnostic_header.addStretch(1)
        diagnostic_header.addWidget(self.spectrum_summary)
        plot_layout.addLayout(diagnostic_header)
        diagnostic_controls = QHBoxLayout()
        diagnostic_controls.setContentsMargins(0, 0, 0, 0)
        diagnostic_controls.setSpacing(7)
        diagnostic_controls.addWidget(self.fit_status_label)
        diagnostic_controls.addStretch(1)
        diagnostic_controls.addWidget(self.roi_status_label)
        diagnostic_controls.addWidget(self.roi_button)
        diagnostic_controls.addWidget(self.background_status)
        diagnostic_controls.addWidget(self.background_settings_button)
        self.use_background.setText("Apply BG")
        diagnostic_controls.addWidget(self.use_background)
        diagnostic_controls.addWidget(self.preview_button)
        plot_layout.addLayout(diagnostic_controls)
        plot_layout.addWidget(self.image_plot, 2)
        plot_layout.addWidget(self.result)
        workspace.addLayout(control_column)
        workspace.addWidget(plot_card, 1)
        root.addLayout(workspace, 1)
        self.crest_page = body
        self._build_tuning_tabs()
        self.points_data = []
        self.last_result = {}
        self.last_review_path = None
        self.review_dirty = False
        self._build_data_review_dialog()
        self.review_button.clicked.connect(self._show_data_review)
        self.combo.currentTextChanged.connect(
            lambda text: self.status_panel.set_item("device", text or "No LLRF")
        )
        self.phase_mode.currentIndexChanged.connect(self._sync_phase_mode_labels)
        self.auto_tune_settings_button.clicked.connect(self._show_auto_tune_settings)
        self._sync_phase_mode_labels()
        self._apply_theme()
        self._redraw_plot()
        self._draw_diagnostic_placeholders()
        self._build_background_dialog()
        self._update_roi_status()
        self._load_latest_background(silent=True)
        self.start.setEnabled(bool(self.targets))
        self.batch_button.setEnabled(
            bool(self.targets) and bool(self.batch_config.get("enabled", False))
        )

        for widget in (self.low, self.high):
            widget.setSuffix(" deg")
        self.settle.setSuffix(" s")
        self.measurement_interval.setSuffix(" s")
        self.auto_tune_max_offset.setSuffix(" MeV")
        self.auto_tune_settle.setSuffix(" s")
        self.auto_tune_lock_trigger.setSuffix(" mm")
        self.auto_tune_center_tolerance.setSuffix(" mm")
        self.tracking.setSuffix(" MeV")

    def _build_tuning_tabs(self):
        self.tuning_tabs = QTabWidget(self)
        self.tuning_tabs.setObjectName("modeTabs")
        tab_bar = self.tuning_tabs.tabBar()
        tab_bar.setObjectName("modeTabBar")
        tab_bar.setExpanding(False)
        tab_bar.setElideMode(Qt.ElideNone)
        if self.crest_page is not None:
            recovery_config = self.config.get("transmission_recovery")
            if isinstance(recovery_config, dict) and recovery_config.get("enabled", False):
                self.recovery_page = TransmissionRecoveryPage(
                    window=self,
                    context=self.context,
                    workflow=self.config,
                    runtime_paths=self.runtime_paths,
                    write_enabled=self.scan_enabled,
                    parent=self.tuning_tabs,
                )
                self.tuning_tabs.addTab(self.recovery_page, "Transmission Recovery")
            self.tuning_tabs.addTab(self.crest_page, "Crest && Gain")
        amp_config = self.config.get("amp_scan")
        if amp_config is not None:
            self.amp_page = AmpScanPage(
                self.context, amp_config, self.runtime_paths["runs_dir"], self.scan_enabled,
                PALETTES[self.current_theme], parent=self.tuning_tabs,
            )
            self.tuning_tabs.addTab(self.amp_page, "Power Scan")
            self.amp_page.busy_changed.connect(self._refresh_tuning_tabs)
            self.amp_page.applied.connect(self._queue_phase_selection)
        self.tuning_tabs.currentChanged.connect(self._select_phase_targets)
        self.setCentralWidget(self.tuning_tabs)

    def _amp_busy(self):
        return self.amp_page is not None and self.amp_page.is_running()

    def _recovery_busy(self):
        return self.recovery_page is not None and self.recovery_page.is_busy()

    def _phase_busy(self):
        return (
            self.thread is not None
            or (self.batch_dialog is not None and self.batch_dialog.worker is not None)
            or self._recovery_busy()
        )

    def _refresh_tuning_tabs(self, *_):
        amp_busy = self._amp_busy()
        for page, busy in (
            (self.recovery_page, amp_busy),
            (self.crest_page, amp_busy or self._recovery_busy()),
            (self.amp_page, self._phase_busy()),
        ):
            if page is not None:
                self.tuning_tabs.setTabEnabled(self.tuning_tabs.indexOf(page), not busy)

    def _queue_phase_selection(self, stations):
        self._phase_selection = stations or None

    def _select_phase_targets(self, _index):
        if self.crest_page is None or self.tuning_tabs.currentWidget() not in (
            self.recovery_page, self.crest_page
        ):
            return
        if self._phase_selection is None:
            return
        stations, self._phase_selection = self._phase_selection, None
        if self.recovery_page is not None:
            self.recovery_page.select_stations(stations)
        for station in stations:
            index = self.combo.findText(station)
            if index >= 0:
                self.combo.setCurrentIndex(index)
                break
        if self.batch_dialog is None:
            self._batch_selection = stations
        else:
            self.batch_dialog.select_stations(stations)

    @staticmethod
    def _spin(value, low, high):
        spin = QDoubleSpinBox()
        spin.setRange(low, high)
        spin.setDecimals(2)
        spin.setValue(value)
        return spin

    @staticmethod
    def _section_title(text):
        label = QLabel(text)
        label.setObjectName("cardTitle")
        return label

    @staticmethod
    def _separator():
        line = QFrame()
        line.setFrameShape(QFrame.HLine)
        line.setFrameShadow(QFrame.Plain)
        return line

    def _sync_phase_mode_labels(self):
        relative = self.phase_mode.currentData() == "relative"
        self.low_label.setText("Low offset" if relative else "Start phase")
        self.high_label.setText("High offset" if relative else "Stop phase")

    def _build_data_review_dialog(self):
        self.review_dialog = QDialog(self)
        self.review_dialog.setObjectName("energySpectrumDialog")
        self.review_dialog.setWindowTitle("Phase-Energy Data Review")
        self.review_dialog.setModal(False)
        self.review_dialog.resize(900, 650)
        layout = QVBoxLayout(self.review_dialog)
        layout.setContentsMargins(14, 14, 14, 14)
        layout.setSpacing(9)
        self.review_summary = QLabel(
            "Automatic selection · final point energy is the mean of selected frames.",
            self.review_dialog,
        )
        self.review_summary.setProperty("role", "muted")
        self.review_summary.setWordWrap(True)
        layout.addWidget(self.review_summary)

        splitter = QSplitter(Qt.Vertical, self.review_dialog)
        splitter.setChildrenCollapsible(False)
        self.phase_review_table = QTableWidget(0, 7)
        self.phase_review_table.setHorizontalHeaderLabels(
            ("Use", "Phase (°)", "Mean E (MeV)", "σ E (MeV)", "Frames", "Brightness", "Status")
        )
        self.frame_review_table = QTableWidget(0, 7)
        self.frame_review_table.setHorizontalHeaderLabels(
            ("Use", "Frame", "Energy (MeV)", "Center (mm)", "Method", "R²", "Brightness")
        )
        for title, table in (("Phase points", self.phase_review_table),
                             ("Frames at selected phase", self.frame_review_table)):
            pane = QWidget()
            pane_layout = QVBoxLayout(pane)
            pane_layout.setContentsMargins(0, 0, 0, 0)
            pane_layout.addWidget(self._section_title(title))
            pane_layout.addWidget(table)
            splitter.addWidget(pane)
            table.setEditTriggers(QAbstractItemView.NoEditTriggers)
            table.setSelectionBehavior(QAbstractItemView.SelectRows)
            table.setSelectionMode(QAbstractItemView.ExtendedSelection)
            table.setAlternatingRowColors(True)
            table.verticalHeader().hide()
            table.horizontalHeader().setSectionResizeMode(QHeaderView.ResizeToContents)
            table.horizontalHeader().setStretchLastSection(True)
        splitter.setStretchFactor(0, 1)
        splitter.setStretchFactor(1, 1)
        layout.addWidget(splitter, 1)

        actions = QHBoxLayout()
        self.review_exclude_button = QPushButton("Exclude selected", self.review_dialog)
        self.review_use_all_button = QPushButton("Use all valid", self.review_dialog)
        self.review_reset_button = QPushButton("Reset automatic", self.review_dialog)
        self.review_recalculate_button = QPushButton("Recalculate", self.review_dialog)
        for button in (
            self.review_exclude_button, self.review_use_all_button,
            self.review_reset_button,
        ):
            button.setProperty("compact", True)
            actions.addWidget(button)
        actions.addStretch(1)
        close_buttons = QDialogButtonBox(QDialogButtonBox.Close, self.review_dialog)
        layout.addLayout(actions)
        close_buttons.addButton(self.review_recalculate_button, QDialogButtonBox.ActionRole)
        close_buttons.rejected.connect(self.review_dialog.hide)
        layout.addWidget(close_buttons)

        self.phase_review_table.currentCellChanged.connect(
            self._review_phase_changed
        )
        self._review_active_table = self.phase_review_table
        self.phase_review_table.itemSelectionChanged.connect(
            lambda: self._set_review_active_table(self.phase_review_table)
        )
        self.frame_review_table.itemSelectionChanged.connect(
            lambda: self._set_review_active_table(self.frame_review_table)
        )
        self.phase_review_table.itemChanged.connect(
            self._review_phase_use_changed
        )
        self.frame_review_table.itemChanged.connect(
            self._review_frame_use_changed
        )
        self.review_exclude_button.clicked.connect(self._exclude_review_selected)
        self.review_use_all_button.clicked.connect(self._use_all_review_samples)
        self.review_reset_button.clicked.connect(self._reset_automatic_review)
        self.review_recalculate_button.clicked.connect(self._recalculate_review)

    def _prepare_review_point(self, point):
        energies = list(point.get("frame_energies_mev") or ())
        frame_use = list(point.get("frame_use") or ())
        if len(frame_use) != len(energies):
            frame_use = [True] * len(energies)
        point["frame_use"] = frame_use
        if point.get("use_in_fit") is None:
            point["use_in_fit"] = point.get("status") == "ok"
        point.setdefault("_automatic_use_in_fit", bool(point["use_in_fit"]))

    def _review_point(self, index):
        for point in self.points_data:
            if int(point.get("index", -1)) == int(index):
                return point
        return None

    def _current_review_point(self):
        row = self.phase_review_table.currentRow()
        item = self.phase_review_table.item(row, 0) if row >= 0 else None
        return None if item is None else self._review_point(item.data(Qt.UserRole))



    @staticmethod
    def _table_text(value, precision=3):
        if value is None:
            return "--"
        try:
            number = float(value)
        except (TypeError, ValueError):
            return str(value)
        return "--" if not np.isfinite(number) else f"{number:.{precision}f}"

    def _populate_review_tables(self, selected_index=None):
        if selected_index is None:
            current = self._current_review_point()
            selected_index = None if current is None else current.get("index")
        self.phase_review_table.blockSignals(True)
        self.phase_review_table.setRowCount(len(self.points_data))
        selected_row = -1
        phase_key = (
            "requested_phase_unwrapped_deg"
            if self.active_phase_mode == "absolute" else "offset_deg"
        )
        for row, point in enumerate(self.points_data):
            self._prepare_review_point(point)
            use = QTableWidgetItem("")
            use.setData(Qt.UserRole, int(point.get("index", row)))
            usable = bool(point.get("frame_energies_mev"))
            flags = Qt.ItemIsSelectable
            if usable:
                flags |= Qt.ItemIsEnabled | Qt.ItemIsUserCheckable
            use.setFlags(flags)
            use.setCheckState(
                Qt.Checked if point.get("use_in_fit") and usable else Qt.Unchecked
            )
            self.phase_review_table.setItem(row, 0, use)
            values = (
                self._table_text(point.get(phase_key), 2),
                self._table_text(point.get("matched_energy_mev"), 3),
                self._table_text(point.get("energy_standard_deviation_mev"), 3),
                f"{sum(point['frame_use'])}/{len(point['frame_use'])}",
                self._table_text(point.get("brightness"), 0),
                str(point.get("status", "--")),
            )
            for column, value in enumerate(values, start=1):
                item = QTableWidgetItem(value)
                item.setFlags(item.flags() & ~Qt.ItemIsEditable)
                self.phase_review_table.setItem(row, column, item)
            if selected_index is not None and int(point.get("index", -1)) == int(selected_index):
                selected_row = row
        self.phase_review_table.blockSignals(False)
        if selected_row < 0 and self.points_data:
            selected_row = 0
        if selected_row >= 0:
            self.phase_review_table.selectRow(selected_row)
            self._populate_review_frames(self.points_data[selected_row])
        else:
            self.frame_review_table.setRowCount(0)

    def _populate_review_frames(self, point):
        energies = list(point.get("frame_energies_mev") or ())
        centers = list(point.get("frame_centers_mm") or ())
        methods = list(point.get("frame_fit_methods") or ())
        r_squared = list(point.get("frame_fit_r_squared") or ())
        brightness = list(point.get("frame_brightness") or ())
        frame_use = list(point.get("frame_use") or [True] * len(energies))
        self.frame_review_table.blockSignals(True)
        self.frame_review_table.setRowCount(len(energies))
        for row, energy in enumerate(energies):
            use = QTableWidgetItem("")
            use.setData(Qt.UserRole, row)
            use.setFlags(Qt.ItemIsEnabled | Qt.ItemIsSelectable | Qt.ItemIsUserCheckable)
            use.setCheckState(Qt.Checked if frame_use[row] else Qt.Unchecked)
            self.frame_review_table.setItem(row, 0, use)
            values = (
                str(row + 1),
                self._table_text(energy, 4),
                self._table_text(centers[row] if row < len(centers) else None, 4),
                str(methods[row]) if row < len(methods) else "--",
                self._table_text(r_squared[row] if row < len(r_squared) else None, 3),
                self._table_text(brightness[row] if row < len(brightness) else None, 0),
            )
            for column, value in enumerate(values, start=1):
                item = QTableWidgetItem(value)
                item.setFlags(item.flags() & ~Qt.ItemIsEditable)
                self.frame_review_table.setItem(row, column, item)
        self.frame_review_table.blockSignals(False)

    def _review_phase_changed(self, current_row, _current_column, _previous_row, _previous_column):
        item = self.phase_review_table.item(current_row, 0)
        point = None if item is None else self._review_point(item.data(Qt.UserRole))
        self._populate_review_frames(point or {})

    def _review_phase_use_changed(self, item):
        if item.column() != 0:
            return
        point = self._review_point(item.data(Qt.UserRole))
        if point is not None:
            point["use_in_fit"] = item.checkState() == Qt.Checked
            self._review_selection_changed()

    def _review_frame_use_changed(self, item):
        if item.column() != 0:
            return
        point = self._current_review_point()
        if point is None:
            return
        frame = int(item.data(Qt.UserRole))
        point["frame_use"][frame] = item.checkState() == Qt.Checked
        self._review_selection_changed()

    def _review_selection_changed(self):
        self.review_dirty = True
        self.review_summary.setText(
            "Selection changed · click Recalculate; no PV will be written."
        )

    def _set_review_active_table(self, table):
        self._review_active_table = table

    def _exclude_review_selected(self):
        table = self._review_active_table
        for row in {index.row() for index in table.selectionModel().selectedRows()}:
            item = table.item(row, 0)
            if item is not None and item.flags() & Qt.ItemIsUserCheckable:
                item.setCheckState(Qt.Unchecked)

    def _use_all_review_samples(self):
        for point in self.points_data:
            energies = list(point.get("frame_energies_mev") or ())
            point["frame_use"] = [True] * len(energies)
            point["use_in_fit"] = len(energies) >= 2
        self._populate_review_tables()
        self._review_selection_changed()

    def _reset_automatic_review(self):
        for point in self.points_data:
            energies = list(point.get("frame_energies_mev") or ())
            point["frame_use"] = [True] * len(energies)
            point["use_in_fit"] = bool(point.get("_automatic_use_in_fit", False))
        self._populate_review_tables()
        self._review_selection_changed()

    def _fit_review_points(self):
        names = PhaseScanPoint.__dataclass_fields__
        return [
            PhaseScanPoint(**{name: point[name] for name in names if name in point})
            for point in self.points_data
        ]

    def _save_review(self, fit):
        source = self.last_result.get("json_path")
        if not source:
            return None
        source_path = Path(source)
        review_path = source_path.with_name(source_path.stem + "_review.json")
        review_points = []
        for point in self.points_data:
            review_points.append({
                "index": point.get("index"),
                "offset_deg": point.get("offset_deg"),
                "requested_phase_unwrapped_deg": point.get("requested_phase_unwrapped_deg"),
                "status": point.get("status"),
                "use_in_fit": bool(point.get("use_in_fit")),
                "frame_use": list(point.get("frame_use") or ()),
                "matched_energy_mev": point.get("matched_energy_mev"),
                "energy_standard_deviation_mev": point.get("energy_standard_deviation_mev"),
                "energy_standard_error_mev": point.get("energy_standard_error_mev"),
            })
        payload = {
            "schema_version": "phase_energy_review_v1",
            "created_at": datetime.now().astimezone().isoformat(timespec="seconds"),
            "source_json_path": str(source_path),
            "aggregation": "arithmetic_mean_of_selected_frame_energies",
            "minimum_selected_frames": 2,
            "points": review_points,
            "fit": None if fit is None else asdict(fit),
        }
        review_path.write_text(
            json.dumps(payload, indent=2, sort_keys=True), encoding="utf-8"
        )
        self.last_review_path = review_path
        return review_path

    def _recalculate_review(self):
        if self.thread is not None:
            return
        for point in self.points_data:
            statistics = aggregate_frame_energies(
                point.get("frame_energies_mev"),
                point.get("frame_use"),
                min_frames=2,
            )
            if statistics is None:
                point["use_in_fit"] = False
                continue
            point["matched_energy_mev"] = statistics["mean_mev"]
            point["energy_standard_deviation_mev"] = statistics[
                "standard_deviation_mev"
            ]
            point["energy_standard_error_mev"] = statistics[
                "standard_error_mev"
            ]
            if point.get("energy_setpoint_mev") is not None:
                point["residual_energy_mev"] = (
                    statistics["mean_mev"] - float(point["energy_setpoint_mev"])
                )
        fit = fit_phase_energy_curve(self._fit_review_points())
        self.last_fit = None if fit is None else asdict(fit)
        try:
            review_path = self._save_review(fit)
            saved = "" if review_path is None else f" · saved {review_path.name}"
        except OSError as exc:
            saved = f" · save failed: {exc}"
        self.review_dirty = False
        used = sum(bool(point.get("use_in_fit")) for point in self.points_data)
        self.review_summary.setText(
            f"Manual review · {used}/{len(self.points_data)} phase points used{saved}"
        )
        self._populate_review_tables()
        self._redraw_plot(self.last_fit, self.last_initial_phase)
        self._update_result_summary(reviewed=True)

    def _fit_crest_dialog(self, dialog):
        available = self.screen().availableGeometry().adjusted(12, 12, -12, -36)
        dialog.resize(dialog.size().boundedTo(available.size()))
        frame = dialog.frameGeometry()
        if not dialog.testAttribute(Qt.WA_Moved) or not available.contains(frame):
            frame.moveCenter(self.frameGeometry().intersected(available).center())
            dialog.move(max(available.left(), min(frame.left(), available.right() - frame.width() + 1)),
                        max(available.top(), min(frame.top(), available.bottom() - frame.height() + 1)))

    def _show_data_review(self):
        self._populate_review_tables()
        self._fit_crest_dialog(self.review_dialog)
        self.review_dialog.show()
        self.review_dialog.raise_()
        self.review_dialog.activateWindow()

    def _show_peak_history(self):
        latest = latest_scan_history_path(self.runtime_paths["runs_dir"])
        start = latest or self.runtime_paths["runs_dir"]
        path, _ = QFileDialog.getOpenFileName(
            self,
            "View Historical RF Crest",
            str(start),
            "RF phase scan JSON (phase_energy_scan_*.json);;JSON files (*.json)",
        )
        if not path:
            return
        try:
            history = load_peak_history(path)
        except RFPhaseHistoryError as exc:
            QMessageBox.warning(self, "Historical RF Crest", str(exc))
            return
        QMessageBox.information(
            self,
            "Historical RF Crest",
            format_peak_history(history),
        )

    def _build_auto_tune_dialog(self):
        self.auto_tune_settings_dialog = QDialog(self)
        self.auto_tune_settings_dialog.setObjectName("energySpectrumDialog")
        self.auto_tune_settings_dialog.setWindowTitle("Energy Match Settings")
        self.auto_tune_settings_dialog.setModal(True)
        self.auto_tune_settings_dialog.resize(480, 320)
        layout = QVBoxLayout(self.auto_tune_settings_dialog)
        layout.setContentsMargins(14, 14, 14, 14)
        layout.setSpacing(10)

        form = QFormLayout()
        form.setVerticalSpacing(8)
        form.addRow("After energy change", self.auto_tune_settle)
        form.addRow("Minimum Gaussian fit R²", self.auto_tune_min_fit_r_squared)
        form.addRow("Center-lock trigger", self.auto_tune_lock_trigger)
        form.addRow("Final lock tolerance", self.auto_tune_center_tolerance)
        form.addRow("Center-lock iterations", self.auto_tune_fine_steps)
        form.addRow("Center-lock correction limit", self.auto_tune_max_offset)
        layout.addLayout(form)
        layout.addStretch(1)
        buttons = QDialogButtonBox(
            QDialogButtonBox.Ok | QDialogButtonBox.Cancel | QDialogButtonBox.RestoreDefaults,
            parent=self.auto_tune_settings_dialog,
        )
        buttons.button(QDialogButtonBox.Ok).setText("Apply")
        buttons.accepted.connect(self._accept_auto_tune_settings)
        buttons.rejected.connect(self.auto_tune_settings_dialog.reject)
        buttons.button(QDialogButtonBox.RestoreDefaults).clicked.connect(
            self._reset_auto_tune_settings
        )
        layout.addWidget(buttons)

    def _auto_tune_settings_values(self):
        return {
            "max_iterations": self.auto_tune_fine_steps.value(),
            "settle_time_s": self.auto_tune_settle.value(),
            "min_fit_r_squared": self.auto_tune_min_fit_r_squared.value(),
            "center_lock_trigger_mm": self.auto_tune_lock_trigger.value(),
            "center_tolerance_mm": self.auto_tune_center_tolerance.value(),
            "max_correction_step_mev": self.auto_tune_max_offset.value(),
            "profile_fit_method": "Gauss fit",
        }

    def _set_auto_tune_settings_values(self, values):
        controls = (
            (self.auto_tune_fine_steps, "max_iterations"),
            (self.auto_tune_settle, "settle_time_s"),
            (self.auto_tune_min_fit_r_squared, "min_fit_r_squared"),
            (self.auto_tune_lock_trigger, "center_lock_trigger_mm"),
            (self.auto_tune_center_tolerance, "center_tolerance_mm"),
            (self.auto_tune_max_offset, "max_correction_step_mev"),
        )
        for widget, key in controls:
            widget.setValue(values[key])

    def _reset_auto_tune_settings(self):
        self._set_auto_tune_settings_values(self._auto_tune_default_values)

    def _validate_auto_tune_settings(self):
        values = self._auto_tune_settings_values()
        if values["center_lock_trigger_mm"] < values["center_tolerance_mm"]:
            raise ValueError(
                "Center-lock trigger cannot be smaller than final lock tolerance."
            )

    def _accept_auto_tune_settings(self):
        try:
            self._validate_auto_tune_settings()
        except ValueError as exc:
            QMessageBox.warning(self.auto_tune_settings_dialog, "Energy Match Settings", str(exc))
            self.auto_tune_lock_trigger.setFocus()
            return
        self.auto_tune_settings_dialog.accept()

    def _show_auto_tune_settings(self):
        if self.thread is not None:
            return
        previous = self._auto_tune_settings_values()
        self._fit_crest_dialog(self.auto_tune_settings_dialog)
        if self.auto_tune_settings_dialog.exec_() != QDialog.Accepted:
            self._set_auto_tune_settings_values(previous)
            return
        self.min_fit_r_squared = self.auto_tune_min_fit_r_squared.value()
        self._update_auto_tune_settings_summary()

    def _update_auto_tune_settings_summary(self):
        self.auto_tune_settings_summary.setText(
            "single measurement · center lock only on trigger · "
            "best approximate result on incomplete lock · "
            f"step <= {self.auto_tune_max_offset.value():g} MeV · "
            f"trigger {self.auto_tune_lock_trigger.value():g} mm · "
            f"final tol {self.auto_tune_center_tolerance.value():g} mm · "
            f"R2 >= {self.auto_tune_min_fit_r_squared.value():.2f}"
        )

    def _resolved_auto_tune_settings(self, geometry):
        scan = self._auto_tune_settings_values()
        configured_scan = dict(self.auto_tune_config.get("range", self.auto_tune_config.get("search", {})))
        scan["restore_initial_on_failure"] = bool(
            configured_scan["restore_initial_on_failure"]
        )
        scan["pixel_width_mm"] = float(geometry.pixel_width_mm)
        scan["x_reference_mm"] = float(self.diagnostics.get("x_reference_mm", 0.0))
        scan["design_eta_m"] = geometry.model_x_to_image_x(
            self.diagnostics["design_eta_m"]
        )
        scan["image_flip_y"] = self.image_flip_y
        scan["min_fit_r_squared"] = self.min_fit_r_squared
        scan["beam_presence_sigma"] = self.beam_presence_sigma
        scan["beam_presence_min_area_px"] = self.beam_presence_min_area_px
        scan["pipelines"] = {
            "initial": ["center_lock"],
            "tracking": ["center_lock"],
        }
        scan["stages"] = {
            "center_lock": {
                "strategy": str(
                    dict(
                        self.auto_tune_stages.get("center_lock", {}),
                        **self.auto_tune_config.get("center_lock", {}),
                    ).get("strategy", "secant_dispersion")
                )
            },
        }
        scan["center_lock"] = scan["stages"]["center_lock"]
        scan["max_iterations"] = int(self.auto_tune_fine_steps.value())
        scan["target_x_pixel"] = reference_x_pixel(
            scan["x_reference_mm"], geometry.shape[0], geometry.pixel_width_mm
        )
        return scan

    def _apply_theme(self):
        palette = PALETTES.get(self.current_theme, PALETTES["dark"])
        self.setStyleSheet(build_style(palette))
        if self.amp_page is not None:
            self.amp_page.apply_theme(palette)
        if self.crest_page is None:
            return
        self.status_panel.apply_theme(palette)
        self.status_panel.setFixedHeight(self.status_panel.sizeHint().height())
        for widget in (self.plot, self.image_plot):
            figure = widget.fig
            axes = widget.axes
            figure.patch.set_facecolor(palette["plot"])
            axes.set_facecolor(palette["plot"])
            axes.tick_params(colors=palette["muted"])
            for spine in axes.spines.values():
                spine.set_color(palette["border"])
            axes.xaxis.label.set_color(palette["muted"])
            axes.yaxis.label.set_color(palette["muted"])
        if self.recovery_page is not None:
            self.recovery_page.apply_theme(palette)
        self._update_theme_button()

    def _set_scan_status(self, text, tooltip=None):
        normalized = str(text).strip().lower()
        if any(
            marker in normalized
            for marker in (
                "fail", "invalid", "stopping", "restoring", "cancel",
                "unavailable", "low_signal", "low signal", "approximate",
            )
        ):
            tone = "warning"
        elif normalized in {"running", "preparing", "done", "success"} or normalized.startswith("point "):
            tone = "success"
        else:
            tone = "subtle"
        self.status_panel.set_item("scan", str(text), tone, tooltip)

    def _update_theme_button(self):
        if self.current_theme == "dark":
            self.theme_toggle_button.setText("\u2600")
            self.theme_toggle_button.setToolTip("Switch to light theme.")
        else:
            self.theme_toggle_button.setText("\u263D")
            self.theme_toggle_button.setToolTip("Switch to dark theme.")

    def _toggle_theme(self):
        self.current_theme = "light" if self.current_theme == "dark" else "dark"
        self._redraw_plot(self.last_fit, self.last_initial_phase)
        if self.latest_diagnostic is None:
            self._draw_diagnostic_placeholders()
        else:
            image, reference_energy, quality = self.latest_diagnostic
            self._update_diagnostics(image, reference_energy, quality)
        self._refresh_background_preview()

    def _update_roi_status(self):
        if self.roi_control.use_roi.isChecked():
            roi = self.roi_control.roi()
            text = f"ROI: {roi.width} × {roi.height} px"
        else:
            text = "ROI: Off"
        self.roi_status_label.setText(text)

    def _roi_changed(self, _roi, _enabled):
        self._update_roi_status()
        self._refresh_latest_diagnostic()

    def _show_roi_dialog(self):
        if self.thread is not None:
            return
        if self.roi_dialog is None:
            dialog = QDialog(self)
            dialog.setWindowTitle(
                f"Software ROI — {self.diagnostics['flag_element']}"
            )
            dialog.setMinimumWidth(340)
            layout = QVBoxLayout(dialog)
            layout.addWidget(self.roi_control)
            buttons = QDialogButtonBox(QDialogButtonBox.Close, parent=dialog)
            buttons.rejected.connect(dialog.hide)
            layout.addWidget(buttons)
            self.roi_dialog = dialog
        self.roi_dialog.show()
        self.roi_dialog.raise_()
        self.roi_dialog.activateWindow()

    def _diagnostic_channels(self):
        flag_element = self.diagnostics["flag_element"]
        image_pv = PV(
            resolve_channel(
                self.context,
                flag_element,
                self.diagnostics["flag_image_channel"],
            )
        )
        try:
            energy_pv = resolve_channel(
                self.context,
                str(self.config["energy_element"]),
                self.config["energy_set_channel"],
            )
        except MachineProfileError:
            energy_pv = None
        return image_pv, energy_pv

    def preview_current_diagnostic(self, _checked=False, *, show_warning=True):
        if self.thread is not None:
            return False
        try:
            if self.use_background.isChecked() and self._background_exposure_mismatch():
                raise SpectrumProfileError(
                    "Saved background exposure differs from the current ENY exposure."
                )
            image_pv, energy_pv = self._diagnostic_channels()
            geometry = resolve_element_image_geometry(
                self.context,
                self.diagnostics["flag_element"],
                self.context.control_backend.name,
            )
            acquisition = RFImageAcquisition(
                image_pv,
                geometry.shape,
                geometry.pixel_width_mm,
                flip_y=self.image_flip_y,
            )
            reference_energy = caget(energy_pv) if energy_pv else None
            reference_source = "channel"
            if reference_energy is None:
                reference_energy = self.preview_energy_mev
                reference_source = "nominal"
            valid = self._update_diagnostics(
                acquisition.read_raw(),
                float(reference_energy),
                {"reference_source": reference_source},
            )
        except (MachineProfileError, SpectrumProfileError, TypeError, ValueError) as exc:
            valid = False
            self.fit_status_label.setText("Fit: Gaussian · unavailable")
            self._set_scan_status("Preview failed", str(exc))
            if show_warning:
                QMessageBox.warning(self, "PRF Preview", str(exc))
        else:
            self._set_scan_status(
                "Ready" if valid else "Preview fit unavailable"
            )
            if not valid and show_warning:
                QMessageBox.warning(
                    self,
                    "PRF Preview",
                    "The ENY image did not provide a valid Gaussian fit. "
                    "Check beam, ROI, and background settings before scanning.",
                )
        return valid

    def _style_axes(self, axes, xlabel, ylabel):
        palette = PALETTES.get(self.current_theme, PALETTES["dark"])
        axes.set_facecolor(palette["plot"])
        axes.set_xlabel(xlabel)
        axes.set_ylabel(ylabel)
        axes.tick_params(colors=palette["muted"], labelsize=8)
        axes.xaxis.label.set_color(palette["muted"])
        axes.yaxis.label.set_color(palette["muted"])
        axes.grid(True, color=palette["grid"], linewidth=0.6, alpha=0.55)
        for spine in axes.spines.values():
            spine.set_color(palette["border"])

    def _draw_diagnostic_placeholders(self):
        palette = PALETTES.get(self.current_theme, PALETTES["dark"])
        self._remove_energy_axis()
        self.image_plot.axes.clear()
        self._style_axes(self.image_plot.axes, "x (mm)", "y (mm)")
        self._place_position_axis_on_top()
        self.image_plot.axes.text(
            0.5, 0.5, "Waiting for matched beam",
            ha="center", va="center", color=palette["muted"],
            transform=self.image_plot.axes.transAxes,
        )
        self.image_plot.fig.tight_layout()
        self.image_plot.fig.subplots_adjust(
            left=0.09, right=0.97, bottom=0.14, top=0.80
        )
        self.image_plot.canvas.draw_idle()
        self.spectrum_summary.setText("Energy N/A  |  Spread N/A  |  Fit waiting")
        self.fit_status_label.setText("Fit: Gaussian · waiting")

    def _remove_energy_axis(self):
        if self.energy_axis is not None:
            self.energy_axis.remove()
            self.energy_axis = None

    def _place_position_axis_on_top(self):
        axes = self.image_plot.axes
        axes.xaxis.set_label_position("top")
        axes.xaxis.tick_top()
        axes.tick_params(
            axis="x",
            labeltop=True,
            labelbottom=False,
            colors=PALETTES.get(self.current_theme, PALETTES["dark"])["muted"],
        )

    def _update_diagnostics(self, raw_image, reference_energy_mev, quality=None):
        palette = PALETTES.get(self.current_theme, PALETTES["dark"])
        image = np.asarray(raw_image, dtype=float)
        quality = dict(quality or {})
        self.latest_diagnostic = (
            image.copy(),
            float(reference_energy_mev),
            quality,
        )
        geometry = resolve_element_image_geometry(
            self.context,
            self.diagnostics["flag_element"],
            self.context.control_backend.name,
        )
        width_mm = geometry.shape[0] * geometry.pixel_width_mm
        height_mm = geometry.shape[1] * geometry.pixel_width_mm
        extent = (-width_mm / 2, width_mm / 2, -height_mm / 2, height_mm / 2)

        self._remove_energy_axis()
        self.image_plot.axes.clear()
        self._style_axes(self.image_plot.axes, "x (mm)", "y (mm)")
        self._place_position_axis_on_top()
        self.image_plot.axes.grid(False)
        analysis_image = image.copy()
        if self.use_background.isChecked() and self.background_image is not None:
            analysis_image -= self.background_image
            analysis_image[analysis_image < 0] = 0
        self.image_plot.axes.imshow(
            analysis_image,
            origin="lower",
            cmap="viridis",
            extent=extent,
            aspect="auto",
        )
        self.roi_control.attach_axes(self.image_plot.axes, extent=extent)
        try:
            projection = project_image_profiles(analysis_image, geometry.pixel_width_mm, self.roi_control.active_roi())
            profile_fit = fit_projection_profile(
                projection.x_mm,
                projection.density_x,
                "Gauss fit",
                allow_direct_fallback=True,
                min_r_squared=self.min_fit_r_squared,
            )
            if (
                profile_fit.method == "Gauss fit"
                and (
                    profile_fit.r_squared is None
                    or profile_fit.r_squared < self.min_fit_r_squared
                )
            ):
                raise SpectrumProfileError(
                    f"Gaussian fit R2 {profile_fit.r_squared!r} is below "
                    f"{self.min_fit_r_squared:.3f}."
                )
            eta_m = geometry.model_x_to_image_x(
                self.diagnostics["design_eta_m"]
            )
            x_reference_mm = float(self.diagnostics.get("x_reference_mm", 0.0))
            center_offset_mm = profile_fit.center_mm - x_reference_mm
            energy_center = float(reference_energy_mev) * (
                1.0 + center_offset_mm * 1e-3 / eta_m
            )
            spread_percent = abs(
                profile_fit.sigma_mm * 1e-3 / eta_m
                * float(reference_energy_mev) / energy_center
            ) * 100.0
            projection_height = height_mm * 0.25
            projection_base = -height_mm / 2 + height_mm * 0.03
            self.image_plot.axes.plot(
                projection.x_mm,
                projection_base + profile_fit.normalized_density * projection_height,
                "--", color=palette["trace"], linewidth=1.3, label="projection",
            )
            self.image_plot.axes.plot(
                projection.x_mm,
                projection_base + profile_fit.fitted_density * projection_height,
                "-", color=palette["fit"], linewidth=1.3,
                label=profile_fit.method,
            )
            self.energy_axis = self.image_plot.axes.secondary_xaxis(
                "bottom",
                functions=(
                    lambda x: float(reference_energy_mev)
                    * (1.0 + (x - x_reference_mm) * 1e-3 / eta_m),
                    lambda energy: x_reference_mm
                    + (energy / float(reference_energy_mev) - 1.0) * eta_m * 1e3,
                ),
            )
            self.energy_axis.set_xlabel("Energy (MeV)", color=palette["muted"])
            reference_is_nominal = quality.get("reference_source") == "nominal"
            if reference_is_nominal:
                self.energy_axis.set_xlabel(
                    "Energy (MeV · nominal reference)",
                    color=palette["muted"],
                )
            self.energy_axis.tick_params(colors=palette["muted"], labelsize=8)
            legend = self.image_plot.axes.legend(
                frameon=False, fontsize=8, loc="upper right",
            )
            for text in legend.get_texts():
                text.set_color(palette["text"])
            fit_quality = (
                "N/A" if profile_fit.r_squared is None
                else f"{profile_fit.r_squared:.3f}"
            )
            valid_frames = quality.get("valid_frames")
            total_frames = quality.get("total_frames")
            frames_text = (
                f"  |  Frames {int(valid_frames)}/{int(total_frames)}"
                if valid_frames is not None and total_frames is not None
                else ""
            )
            reference_text = (
                f"Nominal reference {float(reference_energy_mev):.2f} MeV"
                if reference_is_nominal
                else (
                    f"Beam {energy_center:.2f} MeV  |  "
                    f"setpoint {float(reference_energy_mev):.2f} MeV"
                )
            )
            self.spectrum_summary.setText(
                f"{reference_text}  |  "
                f"dx {center_offset_mm:+.3f} mm{frames_text}  |  "
                f"R2 {fit_quality}  |  Spread {spread_percent:.3f}%"
            )
            self.fit_status_label.setText("Fit: Gaussian · valid")
            diagnostic_ok = True
        except (KeyError, SpectrumProfileError, TypeError, ValueError, ZeroDivisionError) as exc:
            self.spectrum_summary.setText("Energy N/A  |  Spread N/A  |  Fit unavailable")
            self.fit_status_label.setText("Fit: Gaussian · unavailable")
            self.image_plot.axes.text(
                0.02, 0.04, f"Spectrum unavailable: {exc}",
                ha="left", va="bottom", color=palette["muted"],
                transform=self.image_plot.axes.transAxes,
            )
            diagnostic_ok = False
        self.image_plot.fig.tight_layout()
        self.image_plot.fig.subplots_adjust(
            left=0.09, right=0.97, bottom=0.20, top=0.80
        )
        self.image_plot.canvas.draw_idle()
        return diagnostic_ok

    def _refresh_latest_diagnostic(self):
        if self.latest_diagnostic is not None and self.thread is None:
            image, energy, quality = self.latest_diagnostic
            self._update_diagnostics(image, energy, quality)

    def _redraw_plot(self, fit=None, initial_phase=None):
        palette = PALETTES.get(self.current_theme, PALETTES["dark"])
        axes = self.plot.axes
        axes.clear()
        valid = [
            point for point in self.points_data
            if point.get("use_in_fit", point.get("status") == "ok")
            and point.get("matched_energy_mev") is not None
        ]
        frame_x, frame_energy = _frame_sample_plot_data(
            self.points_data, self.active_phase_mode
        )
        if frame_energy:
            axes.scatter(
                frame_x, frame_energy, s=18, color=palette["muted"], alpha=0.35,
                edgecolors="none", zorder=1, label="frame samples",
            )
        excluded_frame_x, excluded_frame_energy = _excluded_frame_sample_plot_data(
            self.points_data, self.active_phase_mode
        )
        if excluded_frame_energy:
            axes.scatter(
                excluded_frame_x, excluded_frame_energy, s=28,
                color=palette["muted"], marker="x", alpha=0.9, zorder=2,
                label="excluded frames",
            )
        if valid:
            x_values = [
                point["requested_phase_unwrapped_deg"]
                if self.active_phase_mode == "absolute"
                else point["offset_deg"]
                for point in valid
            ]
            valid_energies = [point["matched_energy_mev"] for point in valid]
            axes.plot(
                x_values, valid_energies,
                "o-", color=palette["trace"], linewidth=1.6, markersize=5,
                label="phase mean",
            )
            deviations = [
                float(point.get("energy_standard_deviation_mev") or 0.0)
                for point in valid
            ]
            if any(value > 0 for value in deviations):
                axes.errorbar(
                    x_values, valid_energies, yerr=deviations, fmt="none",
                    ecolor=palette["trace"], alpha=0.65, capsize=3, zorder=2,
                )
        low_signal = [
            point for point in self.points_data
            if point.get("status") == "low_signal"
            and not point.get("use_in_fit", False)
            and point.get("matched_energy_mev") is not None
        ]
        if low_signal:
            x_low_signal = [
                point["requested_phase_unwrapped_deg"]
                if self.active_phase_mode == "absolute"
                else point["offset_deg"]
                for point in low_signal
            ]
            axes.plot(
                x_low_signal,
                [point["matched_energy_mev"] for point in low_signal],
                "x", color=palette["warning"], markersize=7,
                markeredgewidth=1.5, label="low signal",
            )
        excluded = [
            point for point in self.points_data
            if point.get("status") not in {"failed", "low_signal"}
            and not point.get("use_in_fit", point.get("status") == "ok")
            and point.get("matched_energy_mev") is not None
        ]
        if excluded:
            x_excluded = [
                point["requested_phase_unwrapped_deg"]
                if self.active_phase_mode == "absolute" else point["offset_deg"]
                for point in excluded
            ]
            axes.plot(
                x_excluded, [point["matched_energy_mev"] for point in excluded],
                "x", color=palette["muted"], markersize=7,
                markeredgewidth=1.5, label="excluded phase",
            )
        failed = [point for point in self.points_data if point.get("status") == "failed"]
        if failed:
            x_failed = [
                point["requested_phase_unwrapped_deg"]
                if self.active_phase_mode == "absolute"
                else point["offset_deg"]
                for point in failed
            ]
            baseline = (
                min(point["matched_energy_mev"] for point in valid) if valid else 0.0
            )
            axes.plot(
                x_failed, [baseline] * len(x_failed), "x", color=palette["warning"],
                markersize=7, markeredgewidth=1.5, label="match failed",
            )
        if fit and initial_phase is not None and self.points_data:
            if self.active_phase_mode == "absolute":
                low = min(point["requested_phase_unwrapped_deg"] for point in self.points_data)
                high = max(point["requested_phase_unwrapped_deg"] for point in self.points_data)
                x_values = np.linspace(low, high, 240)
                phase = x_values
            else:
                low = min(point["offset_deg"] for point in self.points_data)
                high = max(point["offset_deg"] for point in self.points_data)
                x_values = np.linspace(low, high, 240)
                phase = float(initial_phase) + x_values
            energy = float(fit["baseline_energy_mev"]) + float(fit["amplitude_mev"]) * np.cos(
                np.deg2rad(phase - float(fit["crest_phase_unwrapped_deg"]))
            )
            axes.plot(x_values, energy, "--", color=palette["accent"], linewidth=1.4)
            crest = float(fit["crest_phase_unwrapped_deg"])
            crest_x = crest if self.active_phase_mode == "absolute" else crest - float(initial_phase)
            if crest_x < low or crest_x > high:
                axes.text(
                    0.02, 0.96, "Crest outside scan range", ha="left", va="top",
                    color=palette["warning"], transform=axes.transAxes,
                )
            elif min(abs(crest_x - low), abs(high - crest_x)) <= max((high - low) * 0.05, 1.0):
                axes.text(
                    0.02, 0.96, "Crest near scan boundary", ha="left", va="top",
                    color=palette["warning"], transform=axes.transAxes,
                )
        axes.set_xlabel(
            "Phase (deg)" if self.active_phase_mode == "absolute" else "Phase offset (deg)"
        )
        axes.set_ylabel("Measured beam energy (MeV)")
        axes.grid(True, color=palette["grid"], linewidth=0.7, alpha=0.7)
        if frame_energy or valid or failed or low_signal or excluded or excluded_frame_energy:
            legend = axes.legend(frameon=False, fontsize=8, loc="best")
            for text in legend.get_texts():
                text.set_color(palette["text"])
        self._apply_theme()
        self.plot.fig.tight_layout()
        self.plot.fig.subplots_adjust(
            left=0.09, right=0.97, bottom=0.18, top=0.95
        )
        self.plot.canvas.draw_idle()

    def _build_background_dialog(self):
        self.background_dialog = QDialog(self)
        self.background_dialog.setObjectName("energySpectrumDialog")
        self.background_dialog.setWindowTitle("Background Reference")
        self.background_dialog.setModal(True)
        self.background_dialog.resize(760, 620)
        layout = QVBoxLayout(self.background_dialog)
        layout.setContentsMargins(14, 14, 14, 14)
        layout.setSpacing(10)
        self.background_plot = SpectrumPlot(self.background_dialog)
        self.background_plot.setObjectName("background_plot")
        self.background_plot.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Expanding)
        self.background_plot.setMinimumHeight(180)
        layout.addWidget(self.background_plot, 1)
        controls = QGroupBox("", self.background_dialog)
        controls.setObjectName("dialogCard")
        grid = QGridLayout(controls)
        grid.setContentsMargins(10, 9, 10, 10)
        grid.setHorizontalSpacing(7)
        grid.setVerticalSpacing(7)
        controls_title = self._section_title("Background Controls")
        controls_title.setObjectName("dialogCardTitle")
        grid.addWidget(controls_title, 0, 0, 1, 5)
        self.background_samples_spin = QSpinBox()
        self.background_samples_spin.setRange(1, 100)
        self.background_samples_spin.setValue(3)
        self.background_interval_spin = self._spin(1.0, 0, 60)
        self.background_interval_spin.setSuffix(" s")
        grid.addWidget(QLabel("Samples"), 1, 0)
        grid.addWidget(self.background_samples_spin, 1, 1)
        grid.addWidget(QLabel("Interval"), 1, 2)
        grid.addWidget(self.background_interval_spin, 1, 3)
        grid.addWidget(self.capture_background_button, 1, 4)
        self.save_background_button = QPushButton("Save As")
        self.load_latest_background_button = QPushButton("Load Latest")
        background_action_layout = QHBoxLayout()
        background_action_layout.setContentsMargins(0, 0, 0, 0)
        background_action_layout.setSpacing(7)
        background_action_layout.addWidget(self.save_background_button, 1)
        background_action_layout.addWidget(self.load_background_button, 1)
        background_action_layout.addWidget(self.load_latest_background_button, 1)
        grid.addLayout(background_action_layout, 2, 0, 1, 5)
        grid.setColumnStretch(1, 1)
        grid.setColumnStretch(3, 1)
        layout.addWidget(controls)
        self.background_path_label = QLabel("No background loaded")
        self.background_path_label.setProperty("role", "field")
        self.background_path_label.setWordWrap(True)
        layout.addWidget(self.background_path_label)
        close_buttons = QDialogButtonBox(QDialogButtonBox.Close)
        for button in close_buttons.buttons():
            button.setProperty("dialogAction", True)
        close_buttons.rejected.connect(self.background_dialog.reject)
        layout.addWidget(close_buttons)
        self.save_background_button.clicked.connect(self.save_background_file)
        self.load_latest_background_button.clicked.connect(self._load_latest_background)
        self._refresh_background_preview()

    def _refresh_background_preview(self):
        if not hasattr(self, "background_plot"):
            return
        palette = PALETTES.get(self.current_theme, PALETTES["dark"])
        self.background_plot.set_toolbar_colors(palette["plot"], palette["text"])
        axes = self.background_plot.axes
        axes.clear()
        axes.set_facecolor(palette["plot"])
        geometry = resolve_element_image_geometry(
            self.context,
            self.diagnostics["flag_element"],
            self.context.control_backend.name,
        )
        width_mm = geometry.shape[0] * geometry.pixel_width_mm
        height_mm = geometry.shape[1] * geometry.pixel_width_mm
        if self.background_image is not None:
            axes.imshow(
                self.background_image,
                origin="lower",
                cmap="viridis",
                extent=(-width_mm / 2, width_mm / 2, -height_mm / 2, height_mm / 2),
                aspect="auto",
            )
        else:
            axes.text(0.5, 0.5, "No background", ha="center", va="center", color=palette["muted"], transform=axes.transAxes)
        axes.set_title("Background Preview", color=palette["text"], fontsize=11, fontweight="bold", loc="left")
        axes.set_xlabel("x (mm)", color=palette["muted"])
        axes.set_ylabel("y (mm)", color=palette["muted"])
        axes.tick_params(colors=palette["muted"])
        for spine in axes.spines.values():
            spine.set_color(palette["border"])
        self.background_plot.fig.patch.set_facecolor(palette["plot"])
        self.background_plot.canvas.draw_idle()

    def _update_background_status(self):
        if self.background_image is None:
            summary = "BG: None"
            detail = "No background loaded"
        else:
            created = str(self.background_metadata.get("created_at", "unknown time"))
            filename = self.background_image_path.name if self.background_image_path else "in memory"
            if self._background_exposure_mismatch():
                state = "exposure mismatch"
            else:
                state = "applied" if self.use_background.isChecked() else "off"
            summary = f"BG: Ready · {state}"
            detail = (
                f"{self.background_image_path or 'Sampled background is not saved'}"
                f"\nCreated: {created}\nFile: {filename}"
            )
        self.background_status.setText(summary)
        self.background_status.setToolTip(detail)
        if hasattr(self, "background_path_label"):
            self.background_path_label.setText(detail)

    def _show_background_dialog(self):
        if self.thread is not None:
            return
        self._refresh_background_preview()
        self._update_background_status()
        self._fit_crest_dialog(self.background_dialog)
        self.background_dialog.exec_()

    def _load_latest_background(self, _checked=False, *, silent=False):
        path = self.runtime_paths["background_image_path"]
        if not path.is_file():
            if not silent:
                QMessageBox.warning(self, "Background", f"No latest background exists at {path}.")
            self._update_background_status()
            return False
        try:
            geometry = resolve_element_image_geometry(self.context, self.diagnostics["flag_element"], self.context.control_backend.name)
            image, metadata = load_background(path, self.runtime_paths["background_metadata_path"], expected_shape=(geometry.shape[1], geometry.shape[0]))
            self._set_background(image, metadata, path)
        except (BackgroundStoreError, ValueError) as exc:
            if not silent:
                QMessageBox.warning(self, "Background", str(exc))
            return False
        return True

    def _set_background(self, image, metadata, path):
        metadata = dict(metadata)
        expected_flag = self.diagnostics["flag_element"]
        if metadata.get("flag_element") not in (None, expected_flag):
            raise ValueError(
                f"Background belongs to {metadata['flag_element']}, not {expected_flag}."
            )
        expected_backend = self.context.control_backend.name
        if metadata.get("backend") not in (None, expected_backend):
            raise ValueError(
                f"Background backend is {metadata['backend']}, not {expected_backend}."
            )
        self.background_image = image
        self.background_metadata = metadata
        self.background_image_path = Path(path)
        if self._background_exposure_mismatch():
            self.use_background.setChecked(False)
        self._update_background_status()
        self._refresh_background_preview()

    def _current_exposure_s(self):
        try:
            exposure_pv = resolve_channel(
                self.context,
                self.diagnostics["flag_element"],
                "exposure_time",
            )
            value = caget(exposure_pv)
            return None if value is None else float(value)
        except (MachineProfileError, TypeError, ValueError):
            return None

    def _background_exposure_mismatch(self):
        saved = self.background_metadata.get("exposure_s")
        current = self._current_exposure_s()
        if saved is None or current is None:
            return False
        return not np.isclose(float(saved), current, rtol=0.01, atol=1e-6)

    def save_background_file(self):
        if self.background_image is None:
            QMessageBox.warning(self, "Background", "No background image is available to save.")
            return
        default = self.runtime_paths["runs_dir"] / f"background_{datetime.now().astimezone():%Y%m%d_%H%M%S}.npy"
        path, _ = QFileDialog.getSaveFileName(self, "Save Background Image", str(default), "NumPy image (*.npy)")
        if not path:
            return
        image_path = Path(path).with_suffix(".npy")
        metadata = dict(self.background_metadata, source="save_as", created_at=datetime.now().astimezone().isoformat(timespec="seconds"))
        save_background(self.background_image, image_path, image_path.with_suffix(".json"), metadata)
        self._set_background(self.background_image, metadata, image_path)

    def _build_batch_scan_request(self, target):
        if self.low.value() >= self.high.value() or self.high.value() - self.low.value() > 360:
            raise ValueError("Phase scan range must be increasing and no wider than 360 degrees.")
        self._validate_auto_tune_settings()
        scan_config = dict(self.config["scan"])
        sampling_config = dict(scan_config["point_measurement"])
        geometry = resolve_element_image_geometry(
            self.context,
            self.diagnostics["flag_element"],
            self.context.control_backend.name,
        )
        auto_tune_settings = self._resolved_auto_tune_settings(geometry)
        energy_element = str(self.config["energy_element"])
        energy_target = resolve_write_target(
            self.context,
            energy_element,
            logical_channel=self.config["energy_set_channel"],
            unit="MeV",
        )
        energy_limit = energy_target.machine_limit
        if energy_limit.low is None or energy_limit.high is None:
            raise ValueError(
                f"Configure finite limits for {energy_element}."
                f"{self.config['energy_set_channel']}."
            )
        configured_energy_range = dict(self.auto_tune_config["range"])
        energy_low = max(float(energy_limit.low), float(configured_energy_range["low"]))
        energy_high = min(float(energy_limit.high), float(configured_energy_range["high"]))
        if energy_low >= energy_high:
            raise ValueError(
                "Energy Match range does not overlap the machine energy limits."
            )
        phase = PhaseScanSettings(
            low_offset_deg=float(self.low.value()),
            high_offset_deg=float(self.high.value()),
            points=self.points.value(),
            phase_settle_time_s=float(self.settle.value()),
            tracking_half_window_mev=float(self.tracking.value()),
            energy_low_mev=energy_low,
            energy_high_mev=energy_high,
            phase_mode=str(self.phase_mode.currentData()),
            min_relative_brightness=float(
                sampling_config.get("fit_min_relative_brightness", 0.05)
            ),
        )
        point_measurement = {
            "samples": self.measurement_samples.value(),
            "interval_s": self.measurement_interval.value(),
            "min_valid_samples": min(
                int(sampling_config["min_valid_samples"]),
                self.measurement_samples.value(),
            ),
        }
        background_metadata = dict(self.background_metadata)
        background_metadata["path"] = (
            str(self.runtime_paths["background_image_path"])
            if self.background_image is not None
            else None
        )
        background_metadata["shape"] = (
            list(self.background_image.shape)
            if self.background_image is not None
            else None
        )
        background_metadata["phase_mode"] = phase.phase_mode
        background_metadata["point_measurement"] = dict(point_measurement)
        background_metadata["energy_match_settings"] = dict(auto_tune_settings)
        background_metadata["roi_enabled"] = self.roi_control.use_roi.isChecked()
        background_metadata["roi"] = self.roi_control.roi().as_dict()
        return RFPhaseScanRequest(
            context=self.context,
            target=target,
            settings=phase,
            scan=auto_tune_settings,
            image_pv=PV(
                resolve_channel(
                    self.context,
                    self.diagnostics["flag_element"],
                    self.diagnostics["flag_image_channel"],
                )
            ),
            image_shape=geometry.shape,
            pixel_width_mm=geometry.pixel_width_mm,
            phase_pv=target.pv_name,
            phase_readback_pv=resolve_channel(
                self.context,
                target.element_id,
                str(self.phase_verification["channel"]),
            ),
            phase_verification=dict(self.phase_verification),
            energy_pv=energy_target.pv_name,
            remove_bg=self.use_background.isChecked() and self.background_image is not None,
            bg_image=self.background_image,
            background_metadata=background_metadata,
            point_measurement=point_measurement,
            roi=self.roi_control.active_roi(),
            energy_machine_low_mev=float(energy_limit.low),
            energy_machine_high_mev=float(energy_limit.high),
        )

    def _show_batch_dialog(self):
        if self._amp_busy() or self.thread is not None or (
            self.recovery_page is not None
            and self.recovery_page.is_running()
        ):
            return
        from half_linac.src.apps.rf_phase_scan.batch import RFPhaseBatchDialog

        if self.batch_dialog is None:
            self.batch_dialog = RFPhaseBatchDialog(self)
            if self._batch_selection is not None:
                self.batch_dialog.select_stations(self._batch_selection)
                self._batch_selection = None
        self.batch_dialog.show()
        self.batch_dialog.raise_()
        self.batch_dialog.activateWindow()

    def _set_batch_running(self, running):
        self._refresh_tuning_tabs()
        for widget in (
            self.combo, self.phase_mode, self.low, self.high, self.points,
            self.settle, self.tracking, self.measurement_samples,
            self.measurement_interval, self.auto_tune_settings_button,
            self.use_background, self.background_settings_button,
            self.roi_button, self.preview_button,
        ):
            widget.setEnabled(not running)
        self.start.setEnabled(not running and bool(self.targets))
        self.batch_button.setEnabled(
            not running
            and bool(self.targets)
            and bool(self.batch_config.get("enabled", False))
        )
        self.review_button.setEnabled(not running and bool(self.points_data))

    def _set_recovery_running(self, running):
        self._refresh_tuning_tabs()
        self.start.setEnabled(
            not running and self.thread is None and bool(self.targets)
        )
        self.batch_button.setEnabled(
            not running
            and self.thread is None
            and bool(self.targets)
            and bool(self.batch_config.get("enabled", False))
        )

    def _begin_batch_item(self, element_id):
        index = self.combo.findText(str(element_id))
        if index >= 0:
            self.combo.setCurrentIndex(index)
        self.points_data = []
        self.last_result = {}
        self.last_review_path = None
        self.review_dirty = False
        self.review_button.setEnabled(False)
        self.last_fit = None
        self.last_initial_phase = None
        self.active_phase_mode = str(self.phase_mode.currentData())
        self.progress.setRange(0, self.points.value())
        self.progress.setValue(0)
        self.progress.setTextVisible(True)
        self.progress.setVisible(True)
        self.status_panel.set_item("restore", "Pending", "subtle")
        self._redraw_plot()

    def _batch_point(self, point):
        self._point(point)
        self._update_progress(len(self.points_data), self.points.value())

    def _batch_scan_finished(self, result):
        self.last_result = dict(result)
        if not self.points_data and result.get("points"):
            self.points_data = [dict(point) for point in result["points"]]
        for point in self.points_data:
            self._prepare_review_point(point)
        self.last_fit = result.get("fit") or None
        self.last_initial_phase = result.get("initial_phase_deg")
        batch_running = (
            self.batch_dialog is not None
            and self.batch_dialog.worker is not None
        )
        self.review_button.setEnabled(bool(self.points_data) and not batch_running)
        self._populate_review_tables()
        self._redraw_plot(self.last_fit, self.last_initial_phase)
        self._update_result_summary()
        self.progress.setVisible(False)
        if result.get("phase_restored") and result.get("energy_restored"):
            self.status_panel.set_item("restore", "Phase + energy OK", "success")
        else:
            self.status_panel.set_item("restore", "Failed", "warning")

    def start_scan(self):
        if self._amp_busy() or not self.targets or self.thread is not None: return
        if (
            self.recovery_page is not None
            and self.recovery_page.is_running()
        ):
            return
        if self.batch_dialog is not None and self.batch_dialog.worker is not None:
            return
        target = self.targets[self.combo.currentIndex()]
        energy_element = str(self.config["energy_element"])
        if self.low.value() >= self.high.value() or self.high.value() - self.low.value() > 360:
            self._set_scan_status("Invalid phase range")
            return
        try:
            self._validate_auto_tune_settings()
        except ValueError as exc:
            self._set_scan_status("Invalid Energy Match settings", str(exc))
            QMessageBox.warning(self, "Energy Match Settings", str(exc))
            return
        if not self.preview_current_diagnostic(show_warning=True):
            return
        scan_config = dict(self.config["scan"])
        tracking_config = dict(scan_config["energy_tracking"])
        sampling_config = dict(scan_config["point_measurement"])
        auto_tune_settings = self._resolved_auto_tune_settings(
            resolve_element_image_geometry(
                self.context,
                self.diagnostics["flag_element"],
                self.context.control_backend.name,
            )
        )
        energy_target = resolve_write_target(
            self.context,
            energy_element,
            logical_channel=self.config["energy_set_channel"],
            unit="MeV",
        )
        energy_limit = energy_target.machine_limit
        if energy_limit.low is None or energy_limit.high is None:
            self._set_scan_status(
                "Missing energy limits",
                f"Configure finite limits for {energy_element}.{self.config['energy_set_channel']}.",
            )
            return
        configured_energy_range = dict(self.auto_tune_config["range"])
        energy_low = max(float(energy_limit.low), float(configured_energy_range["low"]))
        energy_high = min(float(energy_limit.high), float(configured_energy_range["high"]))
        if energy_low >= energy_high:
            self._set_scan_status(
                "Invalid energy limits",
                "Energy Match range does not overlap the machine energy limits.",
            )
            return
        phase = PhaseScanSettings(
            low_offset_deg=float(self.low.value()),
            high_offset_deg=float(self.high.value()),
            points=self.points.value(),
            phase_settle_time_s=float(self.settle.value()),
            tracking_half_window_mev=float(self.tracking.value()),
            energy_low_mev=energy_low,
            energy_high_mev=energy_high,
            phase_mode=str(self.phase_mode.currentData()),
            min_relative_brightness=float(
                sampling_config.get("fit_min_relative_brightness", 0.05)
            ),
        )
        image_pv = PV(resolve_channel(
            self.context,
            self.diagnostics["flag_element"],
            self.diagnostics["flag_image_channel"],
        ))
        geometry = resolve_element_image_geometry(self.context, self.diagnostics["flag_element"], self.context.control_backend.name)
        point_measurement = {
            "samples": self.measurement_samples.value(),
            "interval_s": self.measurement_interval.value(),
            "min_valid_samples": min(
                int(sampling_config["min_valid_samples"]),
                self.measurement_samples.value(),
            ),
        }
        energy_pv = energy_target.pv_name
        phase_readback_pv = resolve_channel(
            self.context,
            target.element_id,
            str(self.phase_verification["channel"]),
        )
        self.points_data = []
        self.last_result = {}
        self.last_review_path = None
        self.review_dirty = False
        self.review_button.setEnabled(False)
        self.review_dialog.hide()
        self.phase_review_table.setRowCount(0)
        self.frame_review_table.setRowCount(0)
        self.review_summary.setText(
            "Automatic selection · final point energy is the mean of selected frames."
        )
        self.active_phase_mode = phase.phase_mode
        self.last_fit = None
        self.last_initial_phase = None
        self.progress.setRange(0, phase.points)
        self.progress.setValue(0)
        self.progress.setFormat(f"0 / {phase.points}")
        self.progress.setTextVisible(True)
        self.progress.setVisible(True)
        self.status_panel.set_item("restore", "Pending", "subtle")
        background_metadata = dict(self.background_metadata)
        background_metadata["path"] = str(self.runtime_paths["background_image_path"]) if self.background_image is not None else None
        background_metadata["shape"] = list(self.background_image.shape) if self.background_image is not None else None
        background_metadata["phase_mode"] = phase.phase_mode
        background_metadata["point_measurement"] = dict(point_measurement)
        background_metadata["energy_match_settings"] = dict(auto_tune_settings)
        background_metadata["roi_enabled"] = self.roi_control.use_roi.isChecked()
        background_metadata["roi"] = self.roi_control.roi().as_dict()
        self.thread = ScanThread(context=self.context, target=target, settings=phase, scan=auto_tune_settings, image_pv=image_pv, image_shape=geometry.shape, pixel_width_mm=geometry.pixel_width_mm, phase_pv=target.pv_name, phase_readback_pv=phase_readback_pv, phase_verification=self.phase_verification, energy_pv=energy_pv, remove_bg=self.use_background.isChecked() and self.background_image is not None, bg_image=self.background_image, background_metadata=background_metadata, point_measurement=point_measurement, roi=self.roi_control.active_roi())
        for widget in (self.combo, self.phase_mode, self.low, self.high, self.points, self.settle, self.tracking, self.measurement_samples, self.measurement_interval, self.auto_tune_settings_button, self.use_background, self.background_settings_button, self.roi_button, self.preview_button):
            widget.setEnabled(False)
        self.thread.point.connect(self._point)
        self.thread.diagnostic.connect(self._update_diagnostics)
        self.thread.state.connect(self._set_scan_status)
        self.thread.match_state.connect(self._match_state)
        self.thread.progress.connect(self._update_progress)
        self.thread.done.connect(self.finished)
        self._set_scan_status("Preparing")
        self._refresh_tuning_tabs()
        self.thread.start()
        self.start.setEnabled(False)
        self.batch_button.setEnabled(False)
        self.stop.setEnabled(True)

    def _point(self, point):
        self._prepare_review_point(point)
        self.points_data.append(point)
        self.points_data.sort(key=lambda item: int(item.get("index", 0)))
        self._redraw_plot()
        point_number = int(point.get("acquisition_index", point.get("index", 0))) + 1
        self._set_scan_status(
            f"Point {point_number}/{self.points.value()} | {point.get('status')}",
            f"Search {point.get('search_low_mev', '')}..{point.get('search_high_mev', '')} MeV",
        )

    def _match_state(self, payload):
        stage = str(payload.get("stage", "match")).replace("_", " ").title()
        energy = payload.get("energy_mev")
        detail = None if energy is None else f"Coordinated energy {float(energy):.2f} MeV"
        self._set_scan_status(f"Energy Match: {stage}", detail)

    def _update_progress(self, completed, total):
        self.progress.setRange(0, int(total))
        self.progress.setValue(int(completed))
        self.progress.setFormat(f"{int(completed)} / {int(total)}")

    def stop_scan(self):
        if self.thread is not None:
            self.thread.requestInterruption()
            self._set_scan_status("Stopping")

    def _update_result_summary(self, *, reviewed=False):
        result = self.last_result
        fit = self.last_fit or {}
        review_text = "  |  MANUAL REVIEW" if reviewed else ""
        paths = ""
        if result.get("csv_path") or result.get("json_path"):
            paths = f"\nCSV: {result.get('csv_path')}\nJSON: {result.get('json_path')}"
        if self.last_review_path is not None:
            paths += f"\nReview: {self.last_review_path}"
        self.result.setText(
            f"Restore: phase {'OK' if result.get('phase_restored') else 'FAILED'}  |  "
            f"energy {'OK' if result.get('energy_restored') else 'FAILED'}"
            + review_text
            + (
                f"  |  Crest phase {float(fit['crest_phase_command_deg']):+.2f} deg  |  "
                f"Energy gain {float(fit['amplitude_mev']):.2f} MeV  |  "
                f"Baseline energy {float(fit['baseline_energy_mev']):.2f} MeV  |  "
                f"RMSE {float(fit['rmse_mev']):.3f} MeV  |  "
                f"R2 {float(fit['r_squared']):.3f}"
                if fit else "  |  fit unavailable"
            )
            + paths
        )

    def finished(self, result):
        self._set_scan_status(str(result.get("status", "FAILED")))
        self.stop.setEnabled(False); self.start.setEnabled(True); self.thread = None
        self._refresh_tuning_tabs()
        self.batch_button.setEnabled(
            bool(self.targets) and bool(self.batch_config.get("enabled", False))
        )
        self.progress.setVisible(False)
        self.last_result = dict(result)
        if not self.points_data and result.get("points"):
            self.points_data = [dict(point) for point in result["points"]]
        for point in self.points_data:
            self._prepare_review_point(point)
        fit = result.get("fit") or {}
        self.last_fit = fit or None
        self.last_initial_phase = result.get("initial_phase_deg")
        self.review_button.setEnabled(bool(self.points_data))
        self._populate_review_tables()
        self._redraw_plot(self.last_fit, self.last_initial_phase)
        self._update_result_summary()
        phase_restored = bool(result.get("phase_restored"))
        energy_restored = bool(result.get("energy_restored"))
        if phase_restored and energy_restored:
            self.status_panel.set_item("restore", "Phase + energy OK", "success")
        elif phase_restored or energy_restored:
            self.status_panel.set_item("restore", "Partial failure", "warning")
        else:
            self.status_panel.set_item("restore", "Failed", "warning")
        for widget in (self.combo, self.phase_mode, self.low, self.high, self.points, self.settle, self.tracking, self.measurement_samples, self.measurement_interval, self.auto_tune_settings_button, self.use_background, self.background_settings_button, self.roi_button, self.preview_button):
            widget.setEnabled(True)

    def closeEvent(self, event):
        if self._amp_busy() and not self.amp_page.stop_and_wait(15000):
            event.ignore()
            return
        if (
            self.recovery_page is not None
            and self.recovery_page.is_running()
        ):
            if not self.recovery_page.stop_and_wait(15000):
                self._set_scan_status(
                    "Restoring",
                    "Transmission Recovery is still restoring device settings. Close deferred.",
                )
                event.ignore()
                return
        if (
            self.batch_dialog is not None
            and self.batch_dialog.worker is not None
            and self.batch_dialog.worker.isRunning()
        ):
            self.batch_dialog.worker.stop()
            if not self.batch_dialog.worker.wait(15000):
                self._set_scan_status("Restoring", "Batch restore is still in progress; close deferred.")
                event.ignore()
                return
        if self.thread is not None and self.thread.isRunning():
            self.thread.requestInterruption()
            if not self.thread.wait(15000):
                self._set_scan_status("Restoring", "Machine state restore is still in progress; close deferred.")
                event.ignore()
                return
        if self.recovery_page is not None:
            self.recovery_page.stop_phase_monitors()
        super().closeEvent(event)

    def _background_toggled(self, enabled):
        if enabled and self.background_image is None:
            self.use_background.blockSignals(True)
            self.use_background.setChecked(False)
            self.use_background.blockSignals(False)
        elif enabled and self._background_exposure_mismatch():
            self.use_background.blockSignals(True)
            self.use_background.setChecked(False)
            self.use_background.blockSignals(False)
            QMessageBox.warning(
                self,
                "Background",
                "Saved background exposure differs from the current ENY exposure.",
            )
        self._update_background_status()
        self._refresh_latest_diagnostic()

    def load_background_file(self):
        image_path, _ = QFileDialog.getOpenFileName(self, "Load background", str(self.runtime_paths["background_image_path"]), "NumPy image (*.npy)")
        if not image_path:
            return
        try:
            geometry = resolve_element_image_geometry(self.context, self.diagnostics["flag_element"], self.context.control_backend.name)
            image, metadata = load_background(
                Path(image_path), Path(image_path).with_suffix(".json"),
                expected_shape=(geometry.shape[1], geometry.shape[0]),
            )
            self._set_background(image, metadata, Path(image_path))
            self.use_background.setChecked(True)
        except (BackgroundStoreError, OSError, ValueError) as exc:
            QMessageBox.warning(self, "Background", str(exc))

    def capture_background(self):
        if QMessageBox.question(
            self,
            "Sample ENY Background",
            "Confirm that the beam is absent before sampling the background.",
            QMessageBox.Yes | QMessageBox.Cancel,
            QMessageBox.Cancel,
        ) != QMessageBox.Yes:
            return
        try:
            image_pv = PV(resolve_channel(
                self.context,
                self.diagnostics["flag_element"],
                self.diagnostics["flag_image_channel"],
            ))
            geometry = resolve_element_image_geometry(self.context, self.diagnostics["flag_element"], self.context.control_backend.name)
            acquisition = RFImageAcquisition(
                image_pv,
                geometry.shape,
                geometry.pixel_width_mm,
                flip_y=self.image_flip_y,
            )
            images = []
            for index in range(self.background_samples_spin.value()):
                if index and self.background_interval_spin.value() > 0:
                    time.sleep(self.background_interval_spin.value())
                images.append(acquisition.read_raw())
            image = np.mean(images, axis=0)
            metadata = {
                "schema_version": "rf_phase_scan_background_v1",
                "created_at": datetime.now().astimezone().isoformat(timespec="seconds"),
                "machine_id": self.context.machine.id,
                "backend": self.context.control_backend.name,
                "station_id": "eny",
                "flag_element": self.diagnostics["flag_element"],
                "flag_pv": image_pv.pvname,
                "shape": list(image.shape),
                "pixel_width_mm": geometry.pixel_width_mm,
                "image_flip_y": self.image_flip_y,
                "exposure_s": self._current_exposure_s(),
                "sample_count": len(images),
                "sample_interval_s": self.background_interval_spin.value(),
                "source": "sampled_latest",
            }
            path, metadata_path = save_background(image, self.runtime_paths["background_image_path"], self.runtime_paths["background_metadata_path"], metadata)
            image, metadata = load_background(path, metadata_path, expected_shape=(geometry.shape[1], geometry.shape[0]))
            self._set_background(image, metadata, path)
            self.use_background.setChecked(True)
        except (BackgroundStoreError, OSError, ValueError, TypeError) as exc:
            QMessageBox.warning(self, "Background", str(exc))


if __name__ == "__main__":
    app = QApplication(sys.argv)
    window = RFPhaseScanWindow()
    window.show()
    sys.exit(app.exec_())
