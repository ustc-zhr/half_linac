
import sys
import csv
import epics
import time
import json
import numpy as np
import math
from pathlib import Path
from datetime import datetime
from collections.abc import Mapping
from dataclasses import replace
from functools import partial
from copy import deepcopy

_REPO_BOOTSTRAP_ROOT = next(
    parent for parent in Path(__file__).resolve().parents if (parent / "repo_bootstrap.py").is_file()
)
if str(_REPO_BOOTSTRAP_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_BOOTSTRAP_ROOT))

from repo_bootstrap import ensure_repo_import_path

ensure_repo_import_path(__file__)

import matplotlib as mpl
import matplotlib.pyplot as plt
from scipy.optimize import curve_fit
from collections import defaultdict
from scipy.stats import truncnorm

from gui import Ui_Form
from mplwidget import MplWidget
from PyQt5.QtCore import Qt, QThread, QTimer, QSettings, pyqtSignal
from PyQt5.QtWidgets import (
    QApplication,
    QAbstractItemView,
    QButtonGroup,
    QCheckBox,
    QComboBox,
    QDialog,
    QDialogButtonBox,
    QDoubleSpinBox,
    QFrame,
    QGridLayout,
    QHeaderView,
    QHBoxLayout,
    QFileDialog,
    QLabel,
    QLineEdit,
    QMessageBox,
    QMenu,
    QProgressBar,
    QPushButton,
    QSpinBox,
    QScrollArea,
    QSizePolicy,
    QStackedWidget,
    QTableWidget,
    QTableWidgetItem,
    QTextEdit,
    QToolButton,
    QVBoxLayout,
    QWidget,
)

from half_linac.src.shared.app_theme import resolve_initial_theme
from half_linac.src.shared.beam_diagnostics import (
    BEAM_IMAGE_COLORMAPS,
    DEFAULT_BEAM_IMAGE_COLORMAP,
    BackgroundStoreError,
    analyze_beam_image,
    analyze_raw_beam_image,
    assess_projection_quality,
    load_background,
    resolve_beam_background_paths,
    save_background,
    ROIControl,
    resolve_image_display_scale,
)
from half_linac.src.shared.machine_profile import (
    METADATA_FILENAME,
    MachineProfileError,
    RuntimeContextWidget,
    build_model_backend,
    build_model_snapshot,
    describe_app_model_support,
    get_emit_preset,
    get_workflow,
    list_elements,
    load_app_context,
    load_profile,
    model_snapshot_lattice_overrides,
    require_workflow_write_allowed,
    resolve_app_runtime_paths,
    resolve_channel,
    resolve_element_image_geometry,
    resolve_write_target,
)
from half_linac.src.shared.window_activation import install_qt_window_raise_handler
from half_linac.src.apps.emit_measure.adaptive_scan import (
    AdaptiveObservation,
    AdaptiveScanConfig,
    MAX_QUALITY_SUPPLEMENT_POINTS,
    MIN_FINAL_POINTS_PER_PLANE,
    build_adaptive_plan,
    build_final_fit_windows,
    final_window_point_count,
    quality_supplement_values,
    quality_recovery_values,
    seed_values,
    validate_adaptive_scan,
    restore_scan_quality,
)
from half_linac.src.apps.emit_measure.run_archives import history_dir
from half_linac.src.apps.emit_measure.profile_runtime import effective_k1_scan_limit
from half_linac.src.apps.emit_measure.multi_screen_workspace import MultiScreenWorkspace
from half_linac.src.apps.emit_measure.sample_selection import configure_sample_selection
from half_linac.src.apps.emit_measure.matching_workspace import MatchingWorkspace
from half_linac.src.apps.emit_measure.measurement_service import (
    LOCAL_FIT,
    PUBLISHED_SIZE,
    WINDOWED_RMS,
    read_scan_sample,
    scan_sample_error,
    solve_beam_matrix,
    window_summary,
)

from half_linac.src.apps.emit_measure import twiss_snapshot, twiss_transport, twiss_tracking
from half_linac.src.apps.emit_measure import twiss_particle_tracking as particles
from half_linac.src.apps.emit_measure.twiss_particle_view import ParticleView
from half_linac.src.apps.emit_measure.matching_model import ElegantMatchingModel

nest_dict    = lambda: defaultdict(nest_dict)

ELECTRON_MASS_EV = 0.51099895000e6
SCAN_RESULTS_FILENAME = "scanResults.txt"
BEAM_SIZES_FILENAME = "beam_sizes.csv"
TWISS_RESULTS_FILENAME = "twissResults.jsonl"
APP_DIR = Path(__file__).resolve().parent
SCAN_DATA_SCHEMA_VERSION = "emit_scan_v2"
BEAM_SIZE_SOURCE_LABELS = {LOCAL_FIT: "Local fit", PUBLISHED_SIZE: "Published size"}
SCAN_POINT_COLUMNS = ("Use", "K₁ (m⁻²)", "σₓ (mm)", "σᵧ (mm)")
TWISS_TRANSPORT_TOOLTIP = (
    "Compare linear optics with model RF and a frozen K₁ snapshot. "
    "Tracking Validation reads a VM result. Particle Tracking runs Elegant in isolation."
)
TWISS_PLOT_METRICS = {
    "beta": ("β", "m", "beta"),
    "sqrt_beta": ("√β", "m¹⁄²", "beta"),
    "alpha": ("α", "", "alpha"),
    "gamma": ("γ", "m⁻¹", "gamma"),
    "bmag": ("Bmag−1", "", "bmag"),
    "rms": ("RMS", "mm", "rms_mm"),
    "norm": ("εn", "mm·mrad", "norm_um"),
}

HEADER_ACTION_HEIGHT = 32
LEAST_SQUARES_REQUIRED_RANK = 3
LEAST_SQUARES_MAX_CONDITION = 1.0e12
ADAPTIVE_SCAN_STRATEGIES = frozenset(("adaptive", "adaptive_quality"))
QUALITY_MIN_SIGMA_PIXELS = 1.5
QUALITY_MIN_CONTAINMENT_SIGMA = 2.8
QUALITY_WARNING_CONTAINMENT_SIGMA = 3.0
QUALITY_MAX_EDGE_RATIO = 0.05
QUALITY_MAX_FIT_RESIDUAL = 0.15

K1_AXIS_LABEL = r"$K_1$ (m$^{-2}$)"
NEGATIVE_KL_AXIS_LABEL = r"$-K = K_1 L_q$ (m$^{-1}$)"
POSITIVE_KL_AXIS_LABEL = r"$K = K_1 L_q$ (m$^{-1}$)"
SIGMA_X_AXIS_LABEL = r"$\sigma_x$ (mm)"
SIGMA_Y_AXIS_LABEL = r"$\sigma_y$ (mm)"
SIGMA_X_SQUARED_AXIS_LABEL = r"$\sigma_x^2$ (mm$^2$)"
SIGMA_Y_SQUARED_AXIS_LABEL = r"$\sigma_y^2$ (mm$^2$)"

FIT_METHOD_DISPLAY_NAMES = {
    "leastSquares": "Least-squares fit",
    "parabolic": "Quadratic fit",
    "fit": "Fit",
    "scan": "Scan",
}

FIT_STATUS_DISPLAY_NAMES = {
    "valid": "Valid",
    "validated": "Validated",
    "partial": "Partial result",
    "unresolved": "No valid result",
    "unknown": "Unknown",
    "error": "Error",
    "failed": "Fit failed",
    "fit_failed": "Fit failed",
    "non_physical": "Non-physical solution",
    "rank_deficient": "Rank-deficient fit",
    "ill_conditioned": "Ill-conditioned fit",
    "insufficient_quality_points": "Insufficient valid points",
    "insufficient_points": "Insufficient points",
    "insufficient_window": "Insufficient points in fit window",
    "needs_both_sides": "Needs coverage on both sides",
    "needs_low_k_coverage": "Needs lower-K₁ coverage",
    "needs_high_k_coverage": "Needs higher-K₁ coverage",
    "bound_limited": "Limited by scan bounds",
    "fit_unresolved": "Fit unresolved",
    "all_points": "All valid points",
    "missing_window": "Fit window unavailable",
    "missing_window_all_points": "Fit window unavailable; using all points",
    "expanded_window": "Expanded fit window",
    "window": "Fit window",
    "skipped": "Not calculated",
    "usable": "Usable",
    "containment_warning": "Usable · edge coverage warning",
    "clipped": "Beam image clipped",
    "underresolved": "Beam under-resolved",
    "poor_fit": "Poor fit",
    "empty_window": "Empty ROI",
    "low_signal": "Low signal",
    "running": "Running",
}


def _image_extent_from_geometry(geometry):
    pixel_width = geometry.pixel_width_mm
    width = geometry.shape[0] * pixel_width
    height = geometry.shape[1] * pixel_width
    return (-0.5 * width, 0.5 * width, -0.5 * height, 0.5 * height)


def _projection_measurement_quality(projection):
    return assess_projection_quality(
        projection,
        min_sigma_pixels=QUALITY_MIN_SIGMA_PIXELS,
        min_containment_sigma=QUALITY_MIN_CONTAINMENT_SIGMA,
        warning_containment_sigma=QUALITY_WARNING_CONTAINMENT_SIGMA,
        max_edge_ratio=QUALITY_MAX_EDGE_RATIO,
        max_fit_residual=QUALITY_MAX_FIT_RESIDUAL,
    )


def _read_flag_image_fit(*args, **kwargs):
    from half_linac.src.apps.emit_measure.measurement_service import read_flag_image_fit
    return read_flag_image_fit(*args, get=epics.caget, **kwargs)


def _read_full_line_k1(pvs, *, connection_timeout, timeout):
    # Each scan starts a new QThread. Attach before caget_many caches its first channel.
    epics.ca.use_initial_context()
    return epics.caget_many(pvs, connection_timeout=connection_timeout, timeout=timeout)


def _read_optional_scalar_pv(pv_name, *, use_monitor=True):
    if not pv_name:
        return None
    try:
        return _finite_float_or_none(epics.caget(pv_name, timeout=0.05, use_monitor=use_monitor))
    except Exception:
        return None


def _read_optional_size_pvs(sigx_pv, sigy_pv, *, use_monitor=True):
    values = (_read_optional_scalar_pv(sigx_pv, use_monitor=use_monitor),
              _read_optional_scalar_pv(sigy_pv, use_monitor=use_monitor))
    return tuple(value if value is not None and value > 0 else None for value in values)


def _load_beam_monitor_config(machine_id):
    profile = load_profile(machine_id)
    try:
        return get_workflow(profile, "beam_monitor")
    except MachineProfileError as exc:
        raise MachineProfileError(
            "emit_measure local image fitting requires beam_monitor configuration "
            f"for machine {machine_id!r}."
        ) from exc


def _finite_float_or_none(value):
    if value is None:
        return None
    try:
        number = float(value)
    except (TypeError, ValueError):
        return None
    return number if math.isfinite(number) else None


def _display_fit_method(value):
    text = str(value or "fit").strip()
    return FIT_METHOD_DISPLAY_NAMES.get(text, text.replace("_", " ").strip().title())


def _display_fit_status(value):
    text = str(value or "unresolved").strip()
    return FIT_STATUS_DISPLAY_NAMES.get(text, text.replace("_", " ").strip().capitalize())


def _display_k1_unit(value):
    text = str(value or "").strip()
    return {
        "1/m^2": "m⁻²",
        "1/m²": "m⁻²",
        "m^-2": "m⁻²",
        "1/m": "m⁻¹",
        "m^-1": "m⁻¹",
    }.get(text, text)


def _display_twiss_direction(value):
    text = str(value or "").strip()
    return {
        "full": "Full line",
        "forward": "Forward",
        "backward": "Backward",
    }.get(text, text.replace("_", " ").strip().title())


def _display_diagnostic_message(value):
    text = str(value or "").strip()
    for source, replacement in (
        ("sigma-squared", "σ²"),
        ("sigx", "σₓ"),
        ("sigy", "σᵧ"),
        ("lower-K measurement", "lower-K₁ measurement"),
        ("higher-K measurement", "higher-K₁ measurement"),
        ("low-K leverage", "low-K₁ leverage"),
        ("high-K leverage", "high-K₁ leverage"),
        ("K1", "K₁"),
        ("m12", "M₁₂"),
        ("4ac-b^2", "4ac − b²"),
        ("determinant=", "determinant = "),
        ("rank=", "rank = "),
        ("condition=", "condition number = "),
    ):
        text = text.replace(source, replacement)
    return text[:1].upper() + text[1:] if text else ""


def _format_quadratic_equation(symbol, result):
    coefficients = tuple(_finite_float_or_none(result.get(key)) for key in ("a", "b", "c"))
    if any(value is None for value in coefficients):
        return f"{symbol} = unavailable"
    a, b, c = coefficients

    def number(value):
        return f"{abs(value):.6g}".replace("-", "−")

    a_text = f"{a:.6g}".replace("-", "−")
    b_sign = "+" if b >= 0 else "−"
    c_sign = "+" if c >= 0 else "−"
    return (
        f"{symbol} = {a_text} K² {b_sign} {number(b)} K "
        f"{c_sign} {number(c)}"
    )


def _status_from_plane_result(result):
    status = _read_result_field(result, "status")
    if status:
        return str(status)
    return "valid" if _finite_float_or_none(_read_result_field(result, "ex")) is not None else "unresolved"


def _read_result_field(result, key, default=None):
    if isinstance(result, Mapping):
        return result.get(key, default)
    return getattr(result, key, default)


def _plane_summary(result):
    status = _status_from_plane_result(result)
    summary = {
        "status": status,
        "message": str(_read_result_field(result, "message", "") or ""),
    }
    for source_key, target_key in (
        ("ex", "emittance"),
        ("exn", "normalized_emittance"),
        ("beta", "beta"),
        ("alpha", "alpha"),
        ("gamma", "gamma"),
        ("determinant", "determinant"),
        ("discriminant", "discriminant"),
        ("rank", "rank"),
        ("condition_number", "condition_number"),
        ("residual_rms", "residual_rms"),
    ):
        value = _finite_float_or_none(_read_result_field(result, source_key))
        if value is not None:
            summary[target_key] = int(value) if source_key == "rank" else value
    solver = _read_result_field(result, "solver")
    if solver:
        summary["solver"] = str(solver)
    fit_selection = _read_result_field(result, "fit_selection")
    if isinstance(fit_selection, Mapping):
        summary["fit_selection"] = dict(fit_selection)
    return summary


def _method_fit_summary(method, xplane, yplane):
    x_summary = _plane_summary(xplane)
    y_summary = _plane_summary(yplane)
    valid_count = sum(
        1
        for plane_summary in (x_summary, y_summary)
        if plane_summary["status"] == "valid"
    )
    if valid_count == 2:
        status = "valid"
    elif valid_count == 1:
        status = "partial"
    else:
        status = "unresolved"
    return {
        "method": method,
        "status": status,
        "xplane": x_summary,
        "yplane": y_summary,
    }


def _psf_analysis(inputs, fwhm_um):
    """Secondary fit only. Use exactly the same selected rows as the raw LS fit."""
    if not math.isfinite(fwhm_um) or fwhm_um <= 0:
        raise ValueError("PSF FWHM must be finite and positive.")
    sigma_mm = fwhm_um / (1000 * math.sqrt(8 * math.log(2)))
    planes = {}
    for plane in ("xplane", "yplane"):
        design, k1, variances, selection = inputs[plane]
        corrected = variances - sigma_mm**2
        if not len(k1):
            result = _invalid_plane_result("insufficient_points", "No usable fit points.")
        elif not np.all(np.isfinite(corrected)) or np.any(corrected <= 0):
            result = _invalid_plane_result(
                "unresolved_width",
                f"Measured width at or below PSF σ ({sigma_mm * 1000:.2f} µm), or unavailable.",
            )
        else:
            result = solve_beam_matrix(
                design, k1, corrected, inputs["energy_mev"], LEAST_SQUARES_MAX_CONDITION
            )
            if result.status == "valid" and result.beta <= 0:
                result = _invalid_plane_result("non_physical", "Corrected beam matrix is not positive definite.")
        planes[plane] = {**_plane_summary(result), "fit_selection": selection}
    # These are deliberately separate from fit_summary and its matching consumers.
    return {"model": "gaussian", "method": "leastSquares", "fwhm_um": fwhm_um,
            "sigma_um": sigma_mm * 1000, **planes}


def _invalid_plane_result(status, message):
    return {
        "status": status,
        "message": str(message),
        "ex": None,
        "exn": None,
        "beta": None,
        "alpha": None,
        "gamma": None,
    }


def _compact_status_text(message, limit=120):
    text = str(message or "").strip()
    if not text:
        return "No details available"
    if len(text) <= limit:
        return text
    return text[: limit - 3].rstrip() + "..."


def _least_squares_diagnostic_text(result, *, include_message=False):
    details = []
    fit_selection = _read_result_field(result, "fit_selection")
    if isinstance(fit_selection, Mapping):
        used = fit_selection.get("points_used")
        total = fit_selection.get("points_total")
        status = fit_selection.get("status")
        if used is not None and total is not None:
            details.append(f"Fit points: {used}/{total} ({_display_fit_status(status)})")
    validation_status = _read_result_field(result, "validation_status")
    if validation_status:
        details.append(f"Validation: {_display_fit_status(validation_status)}")
    coverage_message = str(_read_result_field(result, "coverage_message", "") or "").strip()
    if coverage_message:
        details.append(_display_diagnostic_message(coverage_message))
    solver = _read_result_field(result, "solver")
    if solver:
        solver_name = {
            "numpy.linalg.lstsq": "Linear least squares",
        }.get(str(solver), str(solver))
        details.append(f"Solver: {solver_name}")
    rank = _read_result_field(result, "rank")
    if rank is not None:
        details.append(f"Rank: {int(rank)}/{LEAST_SQUARES_REQUIRED_RANK}")
    condition = _finite_float_or_none(_read_result_field(result, "condition_number"))
    if condition is not None:
        details.append(f"Condition number: {condition:.3e}")
    elif rank is not None and int(rank) < LEAST_SQUARES_REQUIRED_RANK:
        details.append("Condition number: infinite")
    residual_rms = _finite_float_or_none(_read_result_field(result, "residual_rms"))
    if residual_rms is not None:
        details.append(f"Residual RMS: {residual_rms:.3e} mm²")
    if include_message:
        message = str(_read_result_field(result, "message", "") or "").strip()
        if message:
            details.append(_display_diagnostic_message(message))
    return "; ".join(details)


def _twiss_from_transfer_matrix(matrix, twiss0, plane="xplane"):
    if plane == "xplane":
        m11 = matrix[0, 0]
        m12 = matrix[0, 1]
        m21 = matrix[1, 0]
        m22 = matrix[1, 1]
    else:
        m11 = matrix[2, 2]
        m12 = matrix[2, 3]
        m21 = matrix[3, 2]
        m22 = matrix[3, 3]

    beta0 = twiss0["beta0"]
    alpha0 = twiss0["alpha0"]
    gamma0 = twiss0["gamma0"]
    beta = m11**2 * beta0 - 2 * m11 * m12 * alpha0 + m12**2 * gamma0
    alpha = (
        -m11 * m21 * beta0
        + (m11 * m22 + m12 * m21) * alpha0
        - m12 * m22 * gamma0
    )
    gamma = m21**2 * beta0 - 2 * m21 * m22 * alpha0 + m22**2 * gamma0
    return {
        "beta": beta,
        "alpha": alpha,
        "gamma": gamma,
    }


def _twiss_plot_value(metric, value):
    value = float(value)
    if metric == "sqrt_beta":
        return math.sqrt(value) if value >= 0 else math.nan
    return value


def _plane_transfer_matrix_summary(matrix, plane="xplane"):
    if plane == "xplane":
        entries = (matrix[0, 0], matrix[0, 1], matrix[1, 0], matrix[1, 1])
    else:
        entries = (matrix[2, 2], matrix[2, 3], matrix[3, 2], matrix[3, 3])
    return {
        key: float(value)
        for key, value in zip(("r11", "r12", "r21", "r22"), entries)
    }


def _format_matrix_summary(matrix_summary):
    if not matrix_summary:
        return ""
    return (
        f"[ {matrix_summary['r11']:.6g}  {matrix_summary['r12']:.6g} ]\n"
        f"[ {matrix_summary['r21']:.6g}  {matrix_summary['r22']:.6g} ]"
    )


DARK_THEME = {
    "window_bg": "#0f1519",
    "window_fg": "#e6edf2",
    "panel_bg": "#172027",
    "panel_border": "#24333d",
    "summary_bg": "#1b262d",
    "summary_border": "#2b3a45",
    "summary_title_fg": "#f3efe3",
    "muted_fg": "#90a1ad",
    "button_bg": "#11191f",
    "button_border": "#2b3d48",
    "button_fg": "#edf3f7",
    "button_hover_bg": "#18242c",
    "button_pressed_bg": "#0c1217",
    "button_disabled_fg": "#6f7f89",
    "button_disabled_border": "#22313a",
    "button_disabled_bg": "#0f1519",
    "input_bg": "#10171c",
    "input_border": "#31424d",
    "input_fg": "#edf3f7",
    "plot_card_bg": "#121a20",
    "plot_bg": "#11181e",
    "plot_grid": "#2a3943",
    "plot_spine": "#445764",
    "plot_text": "#d7e2ea",
    "plot_point": "#78d5e3",
    "plot_fit": "#ff6b6b",
    "plot_error": "#8ac9a2",
    "status_strip_bg": "#131c22",
    "status_strip_border": "#2a3943",
    "status_separator": "#31424d",
    "status_item_idle_bar": "#4f6270",
    "status_title_fg": "#8ea0ad",
    "metric_active_fg": "#45d0bc",
    "metric_warning_fg": "#e4b86f",
    "metric_idle_fg": "#c8d2da",
}

LIGHT_THEME = {
    "window_bg": "#f2ede5",
    "window_fg": "#2c3942",
    "panel_bg": "#fffdf9",
    "panel_border": "#d7cec1",
    "summary_bg": "#fcf9f3",
    "summary_border": "#ddd4c8",
    "summary_title_fg": "#2d3940",
    "muted_fg": "#7c7368",
    "button_bg": "#f8f3eb",
    "button_border": "#d9d0c3",
    "button_fg": "#2c3942",
    "button_hover_bg": "#efe6d9",
    "button_pressed_bg": "#e3d8c8",
    "button_disabled_fg": "#91897e",
    "button_disabled_border": "#ddd4c8",
    "button_disabled_bg": "#f1ece4",
    "input_bg": "#fffdf9",
    "input_border": "#d9d0c3",
    "input_fg": "#2c3942",
    "plot_card_bg": "#f6f1e8",
    "plot_bg": "#fffdf8",
    "plot_grid": "#ddd4c7",
    "plot_spine": "#b5aa9a",
    "plot_text": "#304049",
    "plot_point": "#2f9aad",
    "plot_fit": "#d9534f",
    "plot_error": "#6aa17a",
    "status_strip_bg": "#f7f1e8",
    "status_strip_border": "#ddd2c4",
    "status_separator": "#ddd4c7",
    "status_item_idle_bar": "#c8bfb3",
    "status_title_fg": "#7c7368",
    "metric_active_fg": "#2d7f6d",
    "metric_warning_fg": "#a97118",
    "metric_idle_fg": "#4e5a62",
}


def build_emit_measure_theme(palette):
    theme_values = dict(palette, header_action_height=HEADER_ACTION_HEIGHT)
    return """
QWidget {{
    background-color: {window_bg};
    color: {window_fg};
    font-family: "IBM Plex Sans", "Source Han Sans SC", "Segoe UI", sans-serif;
}}

QFrame#summaryPanel {{
    background-color: {summary_bg};
    border: 1px solid {summary_border};
    border-radius: 14px;
}}

QFrame#plotCard, QWidget#controlCard, QWidget#resultCard {{
    background-color: {panel_bg};
    border: 1px solid {panel_border};
    border-radius: 14px;
}}

QTabWidget::pane {{
    border-left: 1px solid {panel_border};
    border-right: 1px solid {panel_border};
    border-bottom: 1px solid {panel_border};
    border-radius: 14px;
    background: {panel_bg};
    top: -1px;
}}

QTabBar::base {{
    border: none;
    background: transparent;
    height: 0px;
}}

QTabBar::tab {{
    background: {button_bg};
    border: 1px solid {button_border};
    color: {button_fg};
    min-width: 116px;
    padding: 8px 14px;
    margin-right: 6px;
    border-top-left-radius: 10px;
    border-top-right-radius: 10px;
    font-size: 12px;
    font-weight: 700;
}}

QTabBar::tab:selected {{
    background: {panel_bg};
    color: {summary_title_fg};
    border-bottom-color: {panel_bg};
}}

QTabBar::tab:hover:!selected {{
    background: {button_hover_bg};
}}

QLabel#summaryTitle {{
    color: {summary_title_fg};
    font-size: 22px;
    font-weight: 700;
    letter-spacing: 0.3px;
}}

QLabel#panelTitle {{
    color: {summary_title_fg};
    font-size: 15px;
    font-weight: 700;
}}

QLabel[role="field"] {{
    color: {muted_fg};
    font-size: 11px;
    font-weight: 600;
    background: transparent;
    border: none;
}}

QLabel#multiScreenDetail {{
    color: {window_fg};
    font-size: 11px;
    font-weight: 600;
    background: transparent;
    border: none;
}}

QLabel[role="sectionTitle"] {{
    color: {summary_title_fg};
    font-size: 12px;
    font-weight: 700;
    background: transparent;
    border: none;
    padding: 2px 0px 4px 0px;
}}

QLabel#twissStatus {{
    color: {summary_title_fg};
    font-weight: 600;
}}

QLabel {{
    color: {window_fg};
    font-size: 12px;
    font-weight: 600;
    background: transparent;
    border: none;
}}

QPushButton {{
    background-color: {button_bg};
    border: 1px solid {button_border};
    border-radius: 12px;
    color: {button_fg};
    padding: 6px 12px;
    min-height: 32px;
    font-size: 12px;
    font-weight: 700;
}}

QPushButton:hover {{
    background-color: {button_hover_bg};
}}

QPushButton:pressed {{
    background-color: {button_pressed_bg};
}}

QPushButton[role="primary"] {{
    background-color: {metric_active_fg};
    border-color: {metric_active_fg};
    color: {panel_bg};
}}

QPushButton[role="danger"] {{
    border-color: {metric_warning_fg};
    color: {metric_warning_fg};
}}

QPushButton#scanViewButton {{
    border-top-right-radius: 0;
    border-bottom-right-radius: 0;
}}

QPushButton#analysisViewButton {{
    border-top-left-radius: 0;
    border-bottom-left-radius: 0;
}}

QWidget#X_Plane QLineEdit, QWidget#X_Plane QComboBox,
QWidget#X_Plane QTableWidget, QWidget#X_Plane QProgressBar {{
    font-size: 13px;
}}

QWidget#resultCard QLineEdit {{
    padding: 4px 6px;
}}

QLabel#scanFitNotice {{
    color: {metric_warning_fg};
}}

QPushButton[twissMetric="true"]:checked,
QPushButton#scanViewButton:checked, QPushButton#analysisViewButton:checked {{
    background-color: {metric_active_fg};
    border-color: {metric_active_fg};
    color: {panel_bg};
}}

QPushButton:disabled {{
    color: {button_disabled_fg};
    border-color: {button_disabled_border};
    background-color: {button_disabled_bg};
}}

QPushButton[compact="true"] {{
    padding: 3px 10px;
    min-height: 22px;
    font-size: 11px;
}}

QPushButton[headerAction="true"] {{
    padding: 2px 12px;
    min-height: 24px;
    max-height: 24px;
}}

QLineEdit, QComboBox, QTextEdit, QDoubleSpinBox#psfFwhm {{
    background-color: {input_bg};
    border: 1px solid {input_border};
    border-radius: 10px;
    color: {input_fg};
    padding: 5px 10px;
    min-height: 16px;
    selection-background-color: {metric_active_fg};
}}

QLineEdit[readOnly="true"], QTextEdit[readOnly="true"] {{
    color: {summary_title_fg};
    font-weight: 600;
}}

QComboBox::drop-down {{
    border: none;
    width: 20px;
}}

QComboBox QAbstractItemView {{
    background-color: {input_bg};
    color: {input_fg};
    border: 1px solid {input_border};
    selection-background-color: {button_hover_bg};
}}

QTableWidget {{
    background-color: {input_bg};
    alternate-background-color: {panel_bg};
    border: 1px solid {input_border};
    border-radius: 10px;
    color: {input_fg};
    gridline-color: {panel_border};
}}

QTableWidget::item {{
    padding: 3px 6px;
}}

QHeaderView::section {{
    background-color: {button_bg};
    border: none;
    border-right: 1px solid {button_border};
    border-bottom: 1px solid {button_border};
    color: {button_fg};
    padding: 4px 6px;
    font-size: 11px;
    font-weight: 700;
}}

QRadioButton, QCheckBox {{
    color: {window_fg};
    font-size: 12px;
    font-weight: 600;
    spacing: 8px;
    background-color: transparent;
    border: none;
    padding: 0px;
}}

QRadioButton::indicator, QCheckBox::indicator {{
    width: 16px;
    height: 16px;
    border: 1px solid {panel_border};
    border-radius: 8px;
    background-color: {input_bg};
}}

QRadioButton::indicator:checked, QCheckBox::indicator:checked {{
    background-color: {metric_active_fg};
    border: 2px solid {window_fg};
}}

QProgressBar {{
    background-color: {input_bg};
    border: 1px solid {input_border};
    border-radius: 7px;
    color: {window_fg};
    min-height: 20px;
    max-height: 20px;
    text-align: center;
}}

QProgressBar::chunk {{
    background-color: {metric_active_fg};
    border-radius: 6px;
}}

QToolButton#themeToggleButton {{
    background-color: {button_bg};
    border: 1px solid {button_border};
    border-radius: 11px;
    color: {button_fg};
    min-width: {header_action_height}px;
    max-width: {header_action_height}px;
    min-height: {header_action_height}px;
    max-height: {header_action_height}px;
    font-size: 14px;
    font-weight: 700;
}}

QToolButton#themeToggleButton:hover {{
    background-color: {button_hover_bg};
}}

QToolButton#themeToggleButton:pressed {{
    background-color: {button_pressed_bg};
}}
""".format_map(theme_values)


def build_status_strip_theme(palette):
    theme_values = dict(
        palette,
        status_tone_success_bar=palette["metric_active_fg"],
        status_tone_warning_bar=palette["metric_warning_fg"],
        status_tone_success_fg=palette["metric_active_fg"],
        status_tone_warning_fg=palette["metric_warning_fg"],
        status_tone_subtle_fg=palette["metric_idle_fg"],
    )
    return """
QWidget#statusStrip {{
    background: {status_strip_bg};
    border: 1px solid {status_strip_border};
    border-radius: 10px;
}}
QFrame#statusItem {{
    background: transparent;
    border: none;
    border-left: 4px solid {status_item_idle_bar};
    border-radius: 0px;
}}
QFrame#statusItem[tone="success"] {{
    border-left-color: {status_tone_success_bar};
}}
QFrame#statusItem[tone="warning"] {{
    border-left-color: {status_tone_warning_bar};
}}
QFrame#statusSeparator {{
    background: {status_separator};
    min-width: 1px;
    max-width: 1px;
    border: none;
}}
QLabel[role="title"] {{
    color: {status_title_fg};
    background: transparent;
    border: none;
    font-size: 9px;
    font-weight: 700;
    letter-spacing: 0.8px;
}}
QLabel[role="value"][tone="subtle"] {{
    color: {status_tone_subtle_fg};
    background: transparent;
    border: none;
    font-size: 13px;
    font-weight: 700;
}}
QLabel[role="value"][tone="success"] {{
    color: {status_tone_success_fg};
    background: transparent;
    border: none;
    font-size: 13px;
    font-weight: 700;
}}
QLabel[role="value"][tone="warning"] {{
    color: {status_tone_warning_fg};
    background: transparent;
    border: none;
    font-size: 13px;
    font-weight: 700;
}}
""".format_map(theme_values)


class EmitStatusStrip(QWidget):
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

        inner = QVBoxLayout(container)
        inner.setContentsMargins(8, 0, 6, 0)
        inner.setSpacing(2)

        title_label = QLabel(title, container)
        title_label.setProperty("role", "title")
        value_label = QLabel(value, container)
        value_label.setProperty("role", "value")
        value_label.setProperty("tone", "subtle")
        # The status strip is one line high. Allow long values to shrink.
        value_label.setMinimumWidth(1)

        inner.addWidget(title_label)
        inner.addWidget(value_label)
        self._layout.addWidget(container)
        self._items[key] = (container, value_label)

    def finish(self):
        self._layout.addStretch(1)

    def apply_theme(self, palette):
        self.setStyleSheet(build_status_strip_theme(palette))
        for container, value_label in self._items.values():
            self._refresh_tone(container, value_label)

    def set_item(self, key, text, tone="subtle", tooltip=None):
        item = self._items.get(key)
        if item is None:
            return
        container, value_label = item
        container.setProperty("tone", tone)
        value_label.setProperty("tone", tone)
        value_label.setText(text)
        container.setToolTip(tooltip or "")
        value_label.setToolTip(tooltip or text)
        self._refresh_tone(container, value_label)

    @staticmethod
    def _refresh_tone(container, value_label):
        container.style().unpolish(container)
        container.style().polish(container)
        value_label.style().unpolish(value_label)
        value_label.style().polish(value_label)
        container.update()
        value_label.update()


class structData:
    def __init__(self):
        pass
        
class myWindow(QWidget,Ui_Form):
    def __init__(self):
        super().__init__()
        self.setupUi(self)
        install_qt_window_raise_handler(self)
        self.app_context = load_app_context("emit_measure")
        self.machine_profile = self.app_context.profile
        self.emit_workflow = self.app_context.emit_measure_workflow
        if self.emit_workflow is None:
            raise ValueError("Emit measure workflow is not available in the current app context.")
        self.beam_monitor_config = _load_beam_monitor_config(self.machine_profile.machine.id)

        self.current_theme = resolve_initial_theme()
        self.machine_type = self.app_context.control_backend.name
        self.scan_mode = None

        # default settings 
        # ----------------
        self.lineEdit_2.setText("2200") # energy=2200MeV
        self.lineEdit_24.setText("5") # settle time=5s
        self.lineEdit_7.setText("0")  # K1-start
        self.lineEdit_8.setText("5")  # K1-end 
        self.lineEdit_9.setText("15") # steps=15
        self.lineEdit_10.setText("5") # samples=5 

        self.scan = None
        self.twissCal = None
        self.clear = None
        self.sample_interval_edit = None
        self.sample_interval_label = None
        self.adaptive_search_min = None
        self.adaptive_search_max = None
        self.adaptive_initial_points = None
        self.adaptive_waist_size_squared_ratio = None
        self.custom_k1_mode = "absolute"
        self.custom_k1_unit = "1/m^2"
        self.adaptive_search_button = None
        self.scan_strategy_combo = QComboBox(self)
        self.scan_strategy_combo.addItem("Grid", "grid")
        self.scan_strategy_combo.addItem("Adaptive", "adaptive")
        self.scan_strategy_combo.addItem("Adaptive Quality", "adaptive_quality")
        self.scan_strategy_label = QLabel("Mode", self)
        self.scan_strategy_status_label = QLabel("Grid scan", self)
        self._last_scan_strategy = "grid"
        self._grid_steps_text = self.lineEdit_9.text()
        self._adaptive_max_points_text = None
        self.use_result_button = QPushButton("Use Result", self)
        self.use_result_menu = QMenu(self.use_result_button)
        self.use_quad_scan_result_action = self.use_result_menu.addAction("Quad-Scan Result")
        self.use_multi_screen_result_action = self.use_result_menu.addAction("Multi-Screen Result")
        self.use_result_button.setMenu(self.use_result_menu)
        self.twiss_initial_title = QLabel("Initial Twiss at From", self)
        self.twiss_result_title = QLabel("Computed Twiss at To", self)
        self.twiss_line_label = QLabel("Line", self)
        self.twiss_line_combo = QComboBox(self)
        self.twiss_plane_label = QLabel("Plane", self)
        self.twiss_plane_combo = QComboBox(self)
        self.twiss_status_label = QLabel("Status", self)
        self.twiss_status_edit = QLabel(self)
        self.twiss_map_label = QLabel("Transfer Map", self)
        self.twiss_map_edit = QTextEdit(self)
        self.scan_points_table = None
        self.scan_points_summary_label = None
        self.loaded_scan_metadata = None
        self.loaded_scan_results_path = None
        self.pending_scan_metadata = None
        self.latest_emit_fit_summary = None
        self.latest_scan_completion = None
        self._scan_result_ready = False
        self._fitted_rows = None
        self._psf_inputs = None
        self._psf_flag = None
        self._recalc_rows = None
        self.twiss_revision = 0
        self.twiss_result = None
        self.twiss_measurement = None
        self.twiss_snapshots = {}
        self.twiss_k1_thread = None
        self.latest_twiss_summary = None
        self.latest_twiss_profile = None
        self.latest_twiss_design_profile = None
        self.twiss_initial_source = {"kind": "manual"}
        self.latest_beam_image = None
        self.latest_beam_fit_result = None
        self.latest_beam_fit_flag = None
        self.latest_beam_fit_k1 = None
        self.latest_beam_extent = None
        self.latest_beam_roi_overlay = False
        self.latest_beam_size_pv = (None, None)
        self.latest_beam_background_status = "Off"
        self.beam_image_colormap = DEFAULT_BEAM_IMAGE_COLORMAP
        self.beam_image_logarithmic = False
        self.beam_image_show_colorbar = False
        self.beam_image_colorbar = None
        self.beam_image_vmin = None
        self.beam_image_vmax = None
        self.beam_image_overlays = True
        self._applying_emit_preset = False
        self.background_dialog = None
        self.roi_dialog = None
        self.beam_image_display_dialog = None
        self.roi_control = None
        self.roi_status_label = None
        self.background_sample_button = None
        self.background_preview = None
        self.background_image = None
        self.background_metadata = {}
        self.background_image_path = None
        self.background_flag_id = None
        self.scan_progress = None
        self._scan_progress_completed = 0
        self._scan_progress_limit = 1
        self._scan_progress_bounded = True
        self._scan_progress_stage = "Idle"
        self._beam_image_auto_refresh_ready = False
        self._model_backend_available, self._model_backend_error = describe_app_model_support(
            self.machine_profile.machine.id,
            "emit_measure",
        )
        self.beam_image_timer = QTimer(self)
        self.beam_image_timer.setInterval(2000)
        self.beam_image_timer.timeout.connect(self._auto_refresh_beam_image_fit)
        self._plot_wrappers = {}
        self._configure_window()
        self._build_shell()
        self._configure_form_content()
        self.particle_view = ParticleView(self)

        # basic function
        self.pushButton.clicked.connect(self.startScan)
        self.pushButton_2.clicked.connect(self.recalculate)
        self.pushButton_3.clicked.connect(self.clearPlot)
        self.pushButton_4.clicked.connect(self.start_twissCalc)
        self.pushButton_5.clicked.connect(self.stopScan)
        self.use_quad_scan_result_action.triggered.connect(self._use_latest_fit_for_twiss)
        self.use_multi_screen_result_action.triggered.connect(
            self._use_multi_screen_result_for_twiss
        )
        self.scan_strategy_combo.currentIndexChanged.connect(
            self._handle_scan_strategy_changed
        )

        # other function
        self.comboBox.currentIndexChanged.connect(self.updateComboBox4)
        self.comboBox_4.currentIndexChanged.connect(self._handle_emit_flag_changed)
        self.comboBox_2.currentTextChanged.connect(self._twiss_reference_changed)
        for combo in (self.twiss_line_combo, self.twiss_edge,
                      self.twiss_source, self.twiss_occurrence):
            combo.currentIndexChanged.connect(self._invalidate_twiss)
        self.twiss_mode.currentTextChanged.connect(self._twiss_mode_changed)
        self.twiss_source.currentTextChanged.connect(self._twiss_source_changed)
        self.twiss_corrected.toggled.connect(self._invalidate_twiss)
        for edit in (self.lineEdit, self.lineEdit_3, self.twiss_energy, self.twiss_emit):
            edit.textChanged.connect(self._invalidate_twiss)
        self.twiss_line_combo.currentIndexChanged.connect(self._twiss_line_changed)
        self._twiss_mode_changed()
        self._twiss_source_changed()
        self.comboBox_3.currentIndexChanged.connect(self._update_twiss_path_status)
        self.twiss_line_combo.currentIndexChanged.connect(self._update_twiss_path_status)
        self.twiss_plane_combo.currentIndexChanged.connect(self._handle_twiss_plane_changed)
        self.lineEdit.textEdited.connect(self._mark_twiss_initial_manual)
        self.lineEdit_3.textEdited.connect(self._mark_twiss_initial_manual)
        self.lineEdit.textChanged.connect(self._sync_initial_twiss_gamma)
        self.lineEdit_3.textChanged.connect(self._sync_initial_twiss_gamma)
        self.tabWidget.currentChanged.connect(self._refresh_status)
        for edit in (
            self.lineEdit_2,
            self.lineEdit_24,
            self.lineEdit_7,
            self.lineEdit_8,
            self.lineEdit_9,
            self.lineEdit_10,
            self.sample_interval_edit,
        ):
            edit.textEdited.connect(self._mark_emit_preset_modified)
        self.lineEdit_9.textEdited.connect(self._handle_scan_points_text_edited)
        # self.pushButton_6.clicked.connect(self.simply_VM)
        # self.pushButton_7.clicked.connect(self.full_VM)

        self._configure_machine_profile()
        self._reconfigure_roi()
        self._refresh_model_controls()
        self._apply_theme()
        self._draw_placeholder_plots()
        self._draw_twiss_profile()
        self._refresh_status()
        self._beam_image_auto_refresh_ready = True
        self._schedule_beam_image_refresh()
        self._update_beam_image_auto_refresh()

    def _configure_window(self):
        self.setWindowTitle(f"{self.machine_profile.machine.display_name} Emittance Measurement")
        self.resize(1760, 1020)
        self.setMinimumSize(1320, 880)

    def _build_shell(self):
        self.verticalLayout.setContentsMargins(10, 10, 10, 10)
        self.verticalLayout.setSpacing(12)
        self.tabWidget.setDocumentMode(False)
        self.tabWidget.tabBar().setDrawBase(False)
        self.tabWidget.setElideMode(Qt.ElideNone)
        self._attach_tab_roots()

        self._build_summary_panel()
        self._style_plot_cards()
        self._style_control_cards()
        self._arrange_main_tabs()

    def _attach_tab_roots(self):
        self.tabWidget.setTabText(self.tabWidget.indexOf(self.X_Plane), "Quad-Scan")
        # Reuse the existing fit plots and result panels inside Quad-Scan.
        self.tabWidget.removeTab(self.tabWidget.indexOf(self.tab_2))
        if self.X_Plane.layout() is self.gridLayout:
            self.gridLayout.setContentsMargins(0, 0, 0, 0)
        if self.tab_2.layout() is None:
            tab_layout = QVBoxLayout(self.tab_2)
            tab_layout.setContentsMargins(0, 0, 0, 0)
            tab_layout.setSpacing(0)
            tab_layout.addWidget(self.layoutWidget_2)
        self.twiss_tab = QWidget()
        self.twiss_tab.setObjectName("twissTab")
        self.twiss_tab_layout = QGridLayout(self.twiss_tab)
        self.twiss_tab_layout.setContentsMargins(0, 0, 6, 6)
        self.twiss_tab_layout.setSpacing(10)
        self._build_twiss_plot_panel()
        self.multi_screen_workspace = MultiScreenWorkspace(
            self.app_context,
            parent=self,
        )
        self.multi_screen_workspace.status_changed.connect(
            self._handle_multi_screen_status
        )
        multi_screen_tab_index = self.tabWidget.addTab(
            self.multi_screen_workspace,
            "Multi-Screen",
        )
        self.tabWidget.setTabToolTip(
            multi_screen_tab_index,
            "Read-only multi-screen beam-matrix reconstruction.",
        )
        twiss_tab_index = self.tabWidget.addTab(self.twiss_tab, "Twiss")
        self.tabWidget.setTabToolTip(twiss_tab_index, TWISS_TRANSPORT_TOOLTIP)
        self.matching_workspace = MatchingWorkspace(self.app_context, parent=self)
        self.tabWidget.addTab(self.matching_workspace, "Matching")

    def _handle_multi_screen_status(self, state, message):
        if not hasattr(self, "status_panel"):
            return
        tone = {
            "Complete": "success",
            "Ready": "success",
            "Fit Ready": "success",
            "Partial": "warning",
            "Invalid": "warning",
        }.get(state, "subtle")
        text = state if not message else f"{state}: {message}"
        self.status_panel.set_item("multi", text, tone)

    def _build_twiss_plot_panel(self):
        self.twiss_plot_card = QFrame(self.twiss_tab)
        self.twiss_plot_card.setObjectName("plotCard")
        self.twiss_plot_card.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Expanding)

        layout = QVBoxLayout(self.twiss_plot_card)
        layout.setContentsMargins(10, 10, 10, 10)
        layout.setSpacing(8)

        header = QHBoxLayout()
        header.setContentsMargins(0, 0, 0, 0)
        header.setSpacing(6)
        title = QLabel("Twiss Profile", self.twiss_plot_card)
        title.setObjectName("panelTitle")
        self.twiss_mode = QComboBox()
        self.twiss_mode.addItems([name for name in twiss_transport.PAIRS
                                  if name != "Tracking Validation" or self.machine_type == "vm"])
        if self.machine_type == "vm" and self.machine_profile.machine.id == "half":
            self.twiss_mode.addItem(particles.MODE)
        header.addWidget(title)
        header.addWidget(self.twiss_mode)
        header.addStretch(1)
        self.twiss_plot_cursor_label = QLabel("--", self.twiss_plot_card)
        self.twiss_plot_cursor_label.setProperty("role", "field")
        self.twiss_plot_cursor_label.setWordWrap(True)
        self.twiss_plot_cursor_label.setMinimumHeight(38)
        legends = QHBoxLayout()
        self.twiss_visible = {}
        for key, label in (("design", "Design"), ("current", "Current Optics"),
                           ("reconstructed", "Reconstructed"), *particles.LABELS.items()):
            check = QCheckBox(label)
            check.toggled.connect(self._draw_twiss_profile)
            legends.addWidget(check)
            self.twiss_visible[key] = check
        self.twiss_corrected = QCheckBox("Dispersion corrected")
        legends.addWidget(self.twiss_corrected)
        self.twiss_residual = QCheckBox("Relative error")
        self.twiss_residual.setToolTip("Linear / Tracking − 1 for β, RMS and normalized emittance")
        self.twiss_residual.toggled.connect(self._draw_twiss_profile)
        legends.addWidget(self.twiss_residual)
        legends.addStretch()
        self.twiss_diagnostics = QLabel()
        self.twiss_diagnostics.setWordWrap(True)
        self.twiss_diagnostics.setTextFormat(Qt.PlainText)
        self.twiss_diagnostics.setTextInteractionFlags(Qt.TextSelectableByMouse)

        self.twiss_metric_group = QButtonGroup(self.twiss_plot_card)
        self.twiss_metric_group.setExclusive(True)
        self.twiss_metric_buttons = {}
        self.twiss_plot_metric = "beta"
        for metric, (label, _, _) in TWISS_PLOT_METRICS.items():
            button = QPushButton(label, self.twiss_plot_card)
            button.setCheckable(True)
            button.setFixedWidth(78 if metric == "bmag" else 48)
            button.setProperty("compact", True)
            button.setProperty("twissMetric", True)
            button.setToolTip(f"Plot {label} along the selected model path.")
            button.clicked.connect(
                lambda _checked=False, selected=metric: self._select_twiss_plot_metric(selected)
            )
            self.twiss_metric_group.addButton(button)
            self.twiss_metric_buttons[metric] = button
            header.addWidget(button)
        self.twiss_metric_buttons["beta"].setChecked(True)
        layout.addLayout(header)
        layout.addLayout(legends)
        layout.addWidget(self.twiss_diagnostics)
        layout.addWidget(self.twiss_plot_cursor_label)
        self.twiss_plot_widget = MplWidget(self.twiss_plot_card)
        self.twiss_plot_widget.fig.clear()
        twiss_grid = self.twiss_plot_widget.fig.add_gridspec(
            2,
            1,
            height_ratios=(10, 2),
            hspace=0.04,
        )
        self.twiss_plot_widget.axes = self.twiss_plot_widget.fig.add_subplot(twiss_grid[0])
        self.twiss_lattice_axes = self.twiss_plot_widget.fig.add_subplot(
            twiss_grid[1],
            sharex=self.twiss_plot_widget.axes,
        )
        self.twiss_plot_widget.setMinimumHeight(360)
        self.twiss_plot_widget.canvas.mpl_connect(
            "motion_notify_event",
            self._handle_twiss_plot_hover,
        )
        layout.addWidget(self.twiss_plot_widget, 1)

    def _build_summary_panel(self):
        panel = QFrame(self)
        panel.setObjectName("summaryPanel")
        panel.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Maximum)

        outer_layout = QVBoxLayout(panel)
        outer_layout.setContentsMargins(12, 10, 12, 10)
        outer_layout.setSpacing(6)

        header_layout = QHBoxLayout()
        header_layout.setContentsMargins(0, 0, 0, 0)
        header_layout.setSpacing(12)

        title = QLabel("Emittance Measurement", panel)
        title.setObjectName("summaryTitle")
        header_layout.addWidget(title)
        header_layout.addStretch(1)

        self.optimization_dialog = None
        self.optimization_button = QPushButton("Emittance Optimization", panel)
        self.optimization_button.setProperty("headerAction", True)
        self.optimization_button.setVisible(self.machine_profile.machine.id == "half")
        self.optimization_button.clicked.connect(self._show_optimization)
        header_layout.addWidget(self.optimization_button)

        header_layout.addWidget(
            RuntimeContextWidget(
                machine_id=self.machine_profile.machine.id,
                machine_display_name=self.machine_profile.machine.display_name,
                control_backend=self.machine_type,
                parent=panel,
            )
        )

        self.theme_toggle_button = QToolButton(panel)
        self.theme_toggle_button.setObjectName("themeToggleButton")
        self.theme_toggle_button.setFixedSize(HEADER_ACTION_HEIGHT, HEADER_ACTION_HEIGHT)
        self.theme_toggle_button.clicked.connect(self._toggle_theme)
        header_layout.addWidget(self.theme_toggle_button)

        outer_layout.addLayout(header_layout)

        self.status_panel = EmitStatusStrip(panel)
        self.status_panel.add_item("model", "MODEL", self._model_backend_status_text())
        self.status_panel.add_item("scan", "SCAN", "Idle")
        self.status_panel.add_item("twiss", "TWISS", "Idle")
        self.status_panel.add_item("fit", "PRF FIT", "No image")
        self.status_panel.add_item("emit", "EMITTANCE", "No result")
        self.status_panel.add_item("data", "DATA", "No scan file")
        self.status_panel.add_item("multi", "MULTI", "Configuring")
        self.status_panel.finish()
        self.status_panel.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Fixed)
        outer_layout.addWidget(self.status_panel)

        self.verticalLayout.insertWidget(0, panel)

    def _style_plot_cards(self):
        self._wrap_plot_card(
            self.gridLayout_2,
            self.widget,
            "Horizontal Beam-Size Scan",
            0,
            0,
            self.X_Plane,
        )
        self._wrap_plot_card(
            self.gridLayout_2,
            self.widget_2,
            "Horizontal Quadratic Fit",
            0,
            1,
            self.X_Plane,
        )
        self._wrap_plot_card(
            self.gridLayout_4,
            self.widget_8,
            "Vertical Beam-Size Scan",
            0,
            0,
            self.tab_2,
        )
        self._wrap_plot_card(
            self.gridLayout_4,
            self.widget_9,
            "Vertical Quadratic Fit",
            0,
            1,
            self.tab_2,
        )

        self._build_beam_image_card()
        for widget in (self.widget_6, self.widget_11, self.widget_12):
            widget.hide()

    def _build_beam_image_card(self):
        self.gridLayout_2.removeWidget(self.widget_3)
        self.widget_3.hide()

        card = QFrame(self.X_Plane)
        card.setObjectName("plotCard")
        card.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Expanding)

        layout = QVBoxLayout(card)
        self.beam_image_card_layout = layout
        layout.setContentsMargins(10, 10, 10, 10)
        layout.setSpacing(8)

        header = QHBoxLayout()
        header.setContentsMargins(0, 0, 0, 0)
        header.setSpacing(6)

        self.beam_image_title_label = QLabel("Current PRF Image", card)
        self.beam_image_title_label.setObjectName("panelTitle")
        self.beam_image_title_label.setMinimumHeight(HEADER_ACTION_HEIGHT)
        self.beam_image_title_label.setSizePolicy(QSizePolicy.Maximum, QSizePolicy.Fixed)
        header.addWidget(self.beam_image_title_label)
        header.addStretch(1)

        self.beam_image_auto_refresh_checkbox = QCheckBox("Auto refresh", card)
        self.beam_image_auto_refresh_checkbox.setChecked(True)
        self.beam_image_auto_refresh_checkbox.toggled.connect(
            self._beam_image_auto_refresh_toggled
        )
        self.beam_image_background_checkbox = QCheckBox("Apply background subtraction", card)
        self.beam_image_background_checkbox.setChecked(False)
        self.beam_image_background_checkbox.hide()
        self.beam_image_background_checkbox.setToolTip(
            "Subtract the matching saved background before fitting."
        )
        self.beam_image_background_checkbox.toggled.connect(
            self._set_background_application
        )

        self.roi_status_label = QLabel("ROI: Off", card)
        self.roi_status_label.setProperty("role", "field")
        self.roi_button = QPushButton("Edit…", card)
        self.roi_button.setProperty("compact", True)
        self.roi_button.clicked.connect(self._show_roi_dialog)
        self.beam_fit_summary_label = QLabel("Fit: Gaussian · No image", card)
        self.beam_fit_summary_label.setProperty("role", "field")
        header.addWidget(self.beam_fit_summary_label)
        header.addWidget(self.beam_image_auto_refresh_checkbox)
        self.beam_width_method_combo = QComboBox(card)
        self.beam_width_method_combo.addItem("Gaussian fit", "Gaussian fit")
        self.beam_width_method_combo.addItem("Projection RMS", "RMS moments")
        self.beam_width_method_combo.addItem(
            "Robust Projection RMS", "Robust RMS moments"
        )
        for name in WINDOWED_RMS:
            self.beam_width_method_combo.addItem(name, name)
        self.beam_width_method_combo.setToolTip(
            "Width method for the local fit. Projection RMS uses intensity-weighted "
            "second moments and is sensitive to background and ROI clipping. Robust Projection "
            "RMS replaces only narrow positive projection spikes before calculating the moments. "
            "Windowed RMS uses signed moments around a Gaussian guide. Hover over Span "
            "to compare windows. Changing this does not reprocess archived beam widths."
        )
        self.beam_width_method_combo.currentIndexChanged.connect(self._beam_width_method_changed)
        self.fit_intensity_checkbox = QCheckBox("Use vmin for fit", card)
        self.fit_intensity_checkbox.setToolTip(
            "Remove pixels below Display vmin from projections before fitting. "
            "vmax only changes image colors."
        )
        self.fit_intensity_checkbox.toggled.connect(self._fit_intensity_changed)
        self.beam_background_status_label = QLabel("Off", card)
        self.beam_background_status_label.setProperty("role", "field")
        self.beam_background_manage_button = QPushButton("Manage…", card)
        self.beam_background_manage_button.setProperty("compact", True)
        self.beam_background_manage_button.clicked.connect(self._show_background_dialog)
        self.beam_image_display_button = QPushButton("Display…", card)
        self.beam_image_display_button.setProperty("compact", True)
        self.beam_image_display_button.setToolTip(
            "Set image colormap and intensity scale."
        )
        self.beam_image_display_button.clicked.connect(
            self._show_beam_image_display_dialog
        )
        header.addWidget(self.beam_image_display_button)
        layout.addLayout(header)

        fit_row = QHBoxLayout()
        fit_row.setSpacing(8)
        fit_label = QLabel("Fit", card)
        fit_label.setProperty("role", "field")
        fit_row.addWidget(fit_label)
        fit_row.addWidget(self.beam_width_method_combo)
        fit_row.addWidget(self.fit_intensity_checkbox)
        fit_row.addSpacing(12)
        background_label = QLabel("BG:", card)
        background_label.setProperty("role", "field")
        fit_row.addWidget(background_label)
        fit_row.addWidget(self.beam_background_status_label)
        fit_row.addWidget(self.beam_background_manage_button)
        fit_row.addSpacing(12)
        fit_row.addWidget(self.roi_status_label)
        fit_row.addWidget(self.roi_button)
        fit_row.addStretch(1)
        layout.addLayout(fit_row)

        self.beam_image_widget = MplWidget(card)
        layout.addWidget(self.beam_image_widget, 1)

        status_grid = QGridLayout()
        status_grid.setHorizontalSpacing(8)
        status_grid.setVerticalSpacing(4)
        self.beam_fit_flag_label = QLabel("Local fit", card)
        self.beam_fit_sigx_label = QLabel("--", card)
        self.beam_fit_sigy_label = QLabel("--", card)
        self.beam_fit_status_label = QLabel("No image", card)
        published_size_tooltip = (
            "Beam sizes from the configured σₓ/σᵧ channels in mm. "
            "Choose Published size under Size source to use them for the quad scan."
        )
        self.beam_size_pv_source_label = QLabel("Published size", card)
        self.beam_size_pv_sigx_label = QLabel("--", card)
        self.beam_size_pv_sigy_label = QLabel("--", card)
        self.beam_size_pv_status_label = QLabel("Unavailable", card)
        for label in (
            self.beam_fit_flag_label,
            self.beam_fit_sigx_label,
            self.beam_fit_sigy_label,
            self.beam_fit_status_label,
            self.beam_size_pv_source_label,
            self.beam_size_pv_sigx_label,
            self.beam_size_pv_sigy_label,
            self.beam_size_pv_status_label,
        ):
            label.setWordWrap(True)
        for label in (
            self.beam_size_pv_source_label,
            self.beam_size_pv_sigx_label,
            self.beam_size_pv_sigy_label,
            self.beam_size_pv_status_label,
        ):
            label.setToolTip(published_size_tooltip)
        for col, text in enumerate(("Source", "σₓ (mm)", "σᵧ (mm)", "Status")):
            label = QLabel(text, card)
            label.setProperty("role", "field")
            status_grid.addWidget(label, 0, col)
        status_grid.addWidget(self.beam_fit_flag_label, 1, 0)
        status_grid.addWidget(self.beam_fit_sigx_label, 1, 1)
        status_grid.addWidget(self.beam_fit_sigy_label, 1, 2)
        status_grid.addWidget(self.beam_fit_status_label, 1, 3)
        status_grid.addWidget(self.beam_size_pv_source_label, 2, 0)
        status_grid.addWidget(self.beam_size_pv_sigx_label, 2, 1)
        status_grid.addWidget(self.beam_size_pv_sigy_label, 2, 2)
        status_grid.addWidget(self.beam_size_pv_status_label, 2, 3)
        status_grid.setColumnStretch(0, 2)
        status_grid.setColumnStretch(1, 1)
        status_grid.setColumnStretch(2, 1)
        status_grid.setColumnStretch(3, 2)
        layout.addLayout(status_grid)

        self.beam_image_card = card
        self._plot_wrappers[self.beam_image_widget] = card

    @staticmethod
    def _clear_layout_positions(layout):
        while layout.count():
            layout.takeAt(0)

    def _arrange_main_tabs(self):
        self._clear_layout_positions(self.gridLayout_2)
        self._clear_layout_positions(self.gridLayout_4)
        self._clear_layout_positions(self.twiss_tab_layout)

        self._clear_layout_positions(self.scan_left_column_layout)
        self.scan_left_column_layout.addWidget(self.widget_4)
        self.scan_left_column_layout.addWidget(self.scan_points_card, 1)
        self.gridLayout_2.setContentsMargins(0, 6, 6, 6)
        self.gridLayout_2.setSpacing(8)
        self.gridLayout_2.addWidget(self.scan_left_column, 0, 0)
        self.gridLayout_2.setColumnStretch(0, 1)
        self.gridLayout_2.setColumnStretch(1, 3)
        self.gridLayout_2.setRowStretch(1, 0)

        self.scan_views = QStackedWidget(self.X_Plane)
        self.scan_view = QWidget()
        self.scan_views.addWidget(self.scan_view)
        self.scan_views.addWidget(self.tab_2)
        self.gridLayout_2.addWidget(self.scan_views, 0, 1)

        view_switch = QWidget()
        header = QHBoxLayout(view_switch)
        header.setContentsMargins(0, 0, 6, 4)
        header.setSpacing(0)
        self.scan_fit_notice = QLabel()
        self.scan_fit_notice.setObjectName("scanFitNotice")
        header.addWidget(self.scan_fit_notice)
        header.addSpacing(12)
        self.scan_view_group = QButtonGroup(view_switch)
        for index, title in enumerate(("Scan", "Analysis")):
            button = QPushButton(title)
            button.setObjectName(title.lower() + "ViewButton")
            button.setProperty("compact", True)
            button.setFixedWidth(100)
            button.setCheckable(True)
            self.scan_view_group.addButton(button, index)
            header.addWidget(button)
        self.scan_view_group.button(0).setChecked(True)
        self.scan_view_group.buttonClicked[int].connect(self.scan_views.setCurrentIndex)
        self.scan_views.currentChanged.connect(
            lambda index: self.scan_view_group.button(index).setChecked(True)
        )
        self.tabWidget.setCornerWidget(view_switch, Qt.TopRightCorner)
        self.tabWidget.currentChanged.connect(
            lambda _: view_switch.setVisible(self.tabWidget.currentWidget() is self.X_Plane)
        )

        scan_layout = QGridLayout(self.scan_view)
        scan_layout.setContentsMargins(0, 0, 0, 0)
        scan_layout.setSpacing(10)
        scan_layout.addWidget(self.beam_image_card, 0, 0, 1, 2)
        scan_layout.addWidget(self._plot_wrappers[self.widget], 1, 0)
        scan_layout.addWidget(self._plot_wrappers[self.widget_8], 1, 1)
        scan_layout.setColumnStretch(0, 1)
        scan_layout.setColumnStretch(1, 1)
        # Let both rows grow even when the image canvas requests its full figure height.
        scan_layout.setRowStretch(0, 11)
        scan_layout.setRowStretch(1, 9)
        self.beam_image_widget.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Ignored)
        self.beam_image_widget.setMinimumHeight(175)
        for plot in (self.widget, self.widget_8):
            plot.setMinimumHeight(210)
            self._plot_wrappers[plot].setMinimumHeight(255)

        self.gridLayout_4.setContentsMargins(0, 0, 0, 0)
        self.gridLayout_4.setHorizontalSpacing(10)
        self.gridLayout_4.setVerticalSpacing(10)
        self.gridLayout_4.addWidget(self._plot_wrappers[self.widget_2], 0, 0)
        self.gridLayout_4.addWidget(self._plot_wrappers[self.widget_9], 0, 1)
        self.gridLayout_4.addWidget(self.widget_5, 1, 0, Qt.AlignTop)
        self.gridLayout_4.addWidget(self.widget_10, 1, 1, Qt.AlignTop)
        self.gridLayout_4.setColumnStretch(0, 1)
        self.gridLayout_4.setColumnStretch(1, 1)
        self.gridLayout_4.setRowStretch(0, 4)
        self.gridLayout_4.setRowStretch(1, 1)

        scroll = QScrollArea(self.twiss_tab)
        scroll.setWidgetResizable(True)
        scroll.setFrameShape(QFrame.NoFrame)
        scroll.setWidget(self.widget_13)
        scroll.setMinimumWidth(358)
        self.twiss_tab_layout.addWidget(scroll, 0, 0)
        self.twiss_tab_layout.addWidget(self.twiss_plot_card, 0, 1)
        self.twiss_tab_layout.setColumnStretch(0, 2)
        self.twiss_tab_layout.setColumnStretch(1, 5)
        self.twiss_tab_layout.setRowStretch(0, 1)

    def _wrap_plot_card(self, layout, widget, title_text, row, col, parent):
        layout.removeWidget(widget)

        card = QFrame(parent)
        card.setObjectName("plotCard")
        card.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Expanding)

        card_layout = QVBoxLayout(card)
        card_layout.setContentsMargins(10, 10, 10, 10)
        card_layout.setSpacing(8)

        title = QLabel(title_text, card)
        title.setObjectName("panelTitle")
        if widget in (self.widget_2, self.widget_9):
            title.setMinimumHeight(HEADER_ACTION_HEIGHT)
        card_layout.addWidget(title)
        card_layout.addWidget(widget)

        layout.addWidget(card, row, col)
        self._plot_wrappers[widget] = card

    def _style_control_cards(self):
        self.widget_4.setObjectName("controlCard")
        self.scan_points_card = QFrame(self.X_Plane)
        self.scan_points_card.setObjectName("plotCard")
        self.scan_left_column = QWidget(self.X_Plane)
        self.scan_left_column.setSizePolicy(
            QSizePolicy.Expanding,
            QSizePolicy.Expanding,
        )
        self.scan_left_column_layout = QVBoxLayout(self.scan_left_column)
        self.scan_left_column_layout.setContentsMargins(0, 0, 0, 0)
        self.scan_left_column_layout.setSpacing(10)
        self.widget_5.setObjectName("resultCard")
        self.widget_13.setObjectName("controlCard")
        self.widget_10.setObjectName("resultCard")
        for widget in (
            self.widget_4,
            self.widget_5,
            self.widget_10,
            self.widget_13,
        ):
            widget.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Maximum)
        self.scan_points_card.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Expanding)
        self.widget_13.setMaximumWidth(580)

        self.label_9.setText("Scan Control")
        self.label_15.setText("Horizontal Plane Results")
        self.label_42.setText("Vertical Plane Results")
        self.label_8.setText("Twiss Transport")
        for title in (self.label_9, self.label_15, self.label_42, self.label_8):
            title.setObjectName("panelTitle")
        for title in (self.twiss_initial_title, self.twiss_result_title):
            title.setProperty("role", "sectionTitle")
        display_labels = (
            (self.label, "Quadratic Fit"),
            (self.label_2, "Least-Squares Fit"),
            (self.label_5, "Quadratic Fit"),
            (self.label_6, "Least-Squares Fit"),
            (self.label_16, "εₓ (mm·mrad)"),
            (self.label_21, "εₙ,ₓ (mm·mrad)"),
            (self.label_17, "βₓ (m)"),
            (self.label_18, "αₓ"),
            (self.label_19, "γₓ (m⁻¹)"),
            (self.label_23, "Fit Equation"),
            (self.label_39, "εᵧ (mm·mrad)"),
            (self.label_43, "εₙ,ᵧ (mm·mrad)"),
            (self.label_40, "βᵧ (m)"),
            (self.label_41, "αᵧ"),
            (self.label_44, "γᵧ (m⁻¹)"),
            (self.label_47, "Fit Equation"),
            (self.label_49, "γ (m⁻¹)"),
            (self.label_50, "γ (m⁻¹)"),
        )
        for label, text in display_labels:
            label.setText(text)

        self.textEdit.hide()
        self.label_3.hide()
        self.gridLayout_2.setAlignment(self.widget_4, Qt.AlignTop)
        self.gridLayout_2.setAlignment(self.widget_5, Qt.AlignTop)
        self.gridLayout_4.setAlignment(self.widget_13, Qt.AlignTop)
        self.gridLayout_4.setAlignment(self.widget_10, Qt.AlignTop)

    def _configure_form_content(self):
        self.pushButton.setText("Start")
        self.pushButton_2.setText("Recalculate")
        self.pushButton_3.setText("Clear Results")
        self.pushButton_4.setText("Calculate Twiss")
        self.pushButton_5.setText("Stop")
        self.label_32.setText("Settle time (s)")
        self.label_22.setText("Energy (MeV)")
        self.label_45.setText("Screen")
        self.label_10.setText("Quadrupole")
        self.label_4.setText("Reference")
        self.label_7.setText("Boundary")
        self.twiss_initial_title.setText("Initial Twiss at Measurement Point")
        self.twiss_result_title.setText("Twiss at Line End")
        self.twiss_plane_label.setText("Plane")
        self.twiss_status_label.setText("Status")
        self.twiss_map_label.setText("Full Line Map")
        self.radioButton.hide()
        self.radioButton_2.hide()
        self.twiss_plane_combo.clear()
        self.twiss_plane_combo.addItem("X Plane", "xplane")
        self.twiss_plane_combo.addItem("Y Plane", "yplane")

        for button in (
            self.pushButton,
            self.pushButton_2,
            self.pushButton_3,
            self.pushButton_4,
            self.pushButton_5,
            self.use_result_button,
        ):
            button.setProperty("compact", True)

        for label in (
            self.label_10,
            self.label_45,
            self.label_22,
            self.label_32,
            self.label_12,
            self.label_20,
            self.label_11,
            self.label_13,
            self.label_14,
            self.label_16,
            self.label_17,
            self.label_18,
            self.label_21,
            self.label_19,
            self.label_23,
            self.label_39,
            self.label_40,
            self.label_41,
            self.label_43,
            self.label_44,
            self.label_47,
            self.label_4,
            self.label_7,
            self.label_49,
            self.label_48,
            self.label_46,
            self.label_50,
            self.label_51,
            self.label_52,
            self.twiss_plane_label,
            self.twiss_status_label,
            self.twiss_map_label,
        ):
            label.setProperty("role", "field")

        self.twiss_status_edit.setText("Idle")
        self.twiss_status_edit.setObjectName("twissStatus")
        self.twiss_status_edit.setProperty("role", "field")
        self.twiss_status_edit.setWordWrap(True)
        self.twiss_status_edit.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Preferred)
        self.twiss_map_edit.setReadOnly(True)
        self.twiss_map_edit.setPlainText("No Twiss calculation yet")
        self.twiss_map_edit.setFixedHeight(64)
        self.twiss_map_edit.setLineWrapMode(QTextEdit.NoWrap)
        self.lineEdit_6.setReadOnly(True)
        self.lineEdit_6.setToolTip("Derived from β and α using γ = (1 + α²) / β.")
        self.label_49.setToolTip(self.lineEdit_6.toolTip())

        self._scan_result_fields = [
            self.lineEdit_11, self.lineEdit_12, self.lineEdit_13, self.lineEdit_14, self.lineEdit_15, self.lineEdit_16,
            self.lineEdit_39, self.lineEdit_35, self.lineEdit_40, self.lineEdit_36, self.lineEdit_38, self.lineEdit_37,
            self.lineEdit_4, self.lineEdit_5, self.lineEdit_20, self.lineEdit_19, self.lineEdit_18,
            self.lineEdit_41, self.lineEdit_42, self.lineEdit_43, self.lineEdit_44, self.lineEdit_45,
        ]
        for widget in (*self._scan_result_fields, self.lineEdit_17, self.lineEdit_21, self.lineEdit_22):
            widget.setReadOnly(True)
        for widget in (self.lineEdit_16, self.lineEdit_37):
            widget.setMinimumWidth(0)
            widget.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Fixed)

        self._rebuild_panel_layouts()
        self._configure_tooltips()

    def _configure_tooltips(self):
        self.pushButton.setToolTip("Start a new emittance scan after checking the selected size source and write access.")
        self.pushButton_2.setToolTip("Recalculate emittance from the active scan points.")
        self.pushButton_3.setToolTip(
            "Clear plots, result fields, and the current scan point table. Saved archives are not deleted."
        )
        self.label_8.setToolTip(TWISS_TRANSPORT_TOOLTIP)
        self.twiss_tab.setToolTip(TWISS_TRANSPORT_TOOLTIP)
        self.pushButton_4.setToolTip(self._twiss_transport_tooltip())
        self.pushButton_5.setToolTip("Stop the running scan and restore the quadrupole setting.")
        self.use_result_button.setToolTip("Load initial Twiss values from a measurement result.")
        self.use_quad_scan_result_action.setToolTip(
            "Copy β, α, and γ from the latest valid emittance fit for the selected Twiss plane."
        )
        self.use_multi_screen_result_action.setToolTip(
            "Copy β, α, and γ from the latest valid Multi-Screen reconstruction."
        )
        self.beam_image_auto_refresh_checkbox.setToolTip(
            "Read and fit the current PRF image every 2 seconds outside scans. "
            "Turning this on also refreshes immediately; scan samples update the image independently."
        )
        self.load_points_button.setToolTip("Open an archived emittance scan for review or recalculation.")
        self.exclude_points_button.setToolTip("Disable the selected scan points without deleting the rows.")
        self.restore_points_button.setToolTip("Enable all scan points in the table.")
        for plot in (self.widget_2, self.widget_9):
            plot.setToolTip(
                "Each point is the squared mean beam width at one K₁. "
                "Error bars show ±2 × mean width × standard deviation of the included widths (mm²)."
            )
        self.lineEdit_24.setToolTip("Wait time after each K₁ change before taking the first sample.")
        self.label_32.setToolTip(self.lineEdit_24.toolTip())
        self.lineEdit_2.setToolTip(
            "Kinetic beam energy at the emittance measurement point. Twiss uses this "
            "value as the reference energy when the transport path includes RF acceleration."
        )
        self.label_22.setToolTip(self.lineEdit_2.toolTip())
        self.sample_interval_edit.setToolTip("Wait time between repeated PRF image samples at the same K₁.")
        self.sample_interval_label.setToolTip(self.sample_interval_edit.toolTip())
        self.lineEdit_10.setToolTip("Number of PRF image samples collected at each K₁ value.")
        self.label_14.setToolTip(self.lineEdit_10.toolTip())
        self.scan_strategy_combo.setToolTip(
            "Grid uses the existing fixed range. Adaptive uses From/To as a small "
            "initial probe, selects additional K₁ values inside the editable search bounds, "
            "then fits X/Y from their own adaptive windows."
        )
        self.scan_strategy_label.setToolTip(self.scan_strategy_combo.toolTip())
        search_tooltip = (
            "Edit adaptive scan settings for this scan. The preset supplies the defaults."
        )
        self.adaptive_search_button.setToolTip(search_tooltip)
        self.comboBox_2.setToolTip("Start element for Twiss transport.")
        self.label_4.setToolTip(self.comboBox_2.toolTip())
        self.comboBox_3.setToolTip("End element for Twiss transport.")
        self.label_7.setToolTip("Position at which the initial Twiss and kinetic energy are defined.")
        self.comboBox_3.hide()
        self.twiss_plane_combo.setToolTip("Choose the Twiss plane to calculate.")
        self.twiss_plane_label.setToolTip(self.twiss_plane_combo.toolTip())
        self.twiss_line_combo.setToolTip("Complete model line containing the measurement point.")
        self.twiss_line_label.setToolTip(self.twiss_line_combo.toolTip())
        self.twiss_status_edit.setToolTip("Latest Twiss calculation state or error message.")
        self.twiss_status_label.setToolTip(self.twiss_status_edit.toolTip())
        self.twiss_map_edit.setToolTip("2x2 transfer matrix block used by the latest Twiss calculation.")
        self.twiss_map_label.setToolTip(self.twiss_map_edit.toolTip())

    def _rebuild_panel_layouts(self):
        self._rebuild_scan_control_panel()
        self.quad_scan_diagnostics_button = self._rebuild_results_panel(
            self.widget_5, self.layoutWidget, self.gridLayout_3, self.label_15
        )
        self._rebuild_twiss_control_panel()
        self.gridLayout_6.addWidget(self.lineEdit_37, 6, 1, 1, 2)
        self.quad_scan_diagnostics_button_y = self._rebuild_results_panel(
            self.widget_10, self.layoutWidget_4, self.gridLayout_6, self.label_42
        )
        self._build_psf_columns()
        self.widget_7.hide()

    def _rebuild_scan_control_panel(self):
        layout = QVBoxLayout(self.widget_4)
        layout.setContentsMargins(8, 10, 8, 8)
        layout.setSpacing(6)

        self.label_9.setParent(self.widget_4)
        self.label_9.setMinimumHeight(HEADER_ACTION_HEIGHT)
        header = QHBoxLayout()
        header.addWidget(self.label_9)
        header.addStretch()
        self.full_line_status = QLabel(self.widget_4)
        self.full_line_status.setProperty("role", "field")
        header.addWidget(self.full_line_status)
        self.full_line_checkbox = QCheckBox("Capture full-line K₁", self.widget_4)
        self.full_line_checkbox.setToolTip(
            "Before each scan, save the K₁ readings for the Matching model line covering the "
            "quadrupole and screen. Missing extra readings do not stop the scan."
        )
        self.full_line_checkbox.toggled.connect(self.full_line_status.clear)
        if self.machine_type == "vm":
            self.full_line_checkbox.setChecked(True)
            self.full_line_checkbox.setToolTip("VM scans automatically reuse the frozen VM input when available.")
        header.addWidget(self.full_line_checkbox)
        layout.addLayout(header)
        self.label_20.hide()

        form = QGridLayout()
        form.setHorizontalSpacing(6)
        form.setVerticalSpacing(5)

        preset_label = QLabel("Preset", self.widget_4)
        preset_label.setProperty("role", "field")
        self.preset_combo = QComboBox(self.widget_4)
        self.preset_combo.setToolTip("Load recommended settings; all scan fields remain editable.")
        self.preset_combo.currentIndexChanged.connect(self._handle_preset_selected)
        self.preset_modified_label = QLabel("", self.widget_4)
        self.preset_modified_label.setProperty("role", "field")
        form.addWidget(preset_label, 0, 0)
        form.addWidget(self.preset_combo, 0, 1, 1, 2)
        form.addWidget(self.preset_modified_label, 0, 3, Qt.AlignRight)

        self.scan_strategy_label.setProperty("role", "field")
        self.scan_strategy_status_label.setProperty("role", "field")
        self.adaptive_search_button = QPushButton("Settings...", self.widget_4)
        self.adaptive_search_button.setProperty("compact", True)
        self.adaptive_search_button.setSizePolicy(
            QSizePolicy.Maximum,
            QSizePolicy.Fixed,
        )
        self.adaptive_search_button.clicked.connect(self._show_adaptive_search_dialog)
        form.addWidget(self.scan_strategy_label, 1, 0)
        form.addWidget(self.scan_strategy_combo, 1, 1)
        form.addWidget(self.adaptive_search_button, 1, 2)
        form.addWidget(self.scan_strategy_status_label, 1, 3, Qt.AlignRight)

        form.addWidget(self.label_45, 2, 0)
        form.addWidget(self.comboBox_4, 2, 1)
        form.addWidget(self.label_10, 2, 2)
        form.addWidget(self.comboBox, 2, 3)
        form.addWidget(self.label_22, 3, 0)
        form.addWidget(self.lineEdit_2, 3, 1)
        form.addWidget(self.label_32, 3, 2)
        form.addWidget(self.lineEdit_24, 3, 3)
        form.addWidget(self.label_11, 4, 0)
        form.addWidget(self.lineEdit_7, 4, 1)
        form.addWidget(self.label_12, 4, 2)
        form.addWidget(self.lineEdit_8, 4, 3)
        form.addWidget(self.label_13, 5, 0)
        form.addWidget(self.lineEdit_9, 5, 1)
        form.addWidget(self.label_14, 5, 2)
        form.addWidget(self.lineEdit_10, 5, 3)
        self.sample_interval_label = QLabel("Sample interval (s)", self.widget_4)
        self.sample_interval_label.setProperty("role", "field")
        self.sample_interval_edit = QLineEdit(self.widget_4)
        self.sample_interval_edit.setText("0.5")
        form.addWidget(self.sample_interval_label, 6, 0)
        form.addWidget(self.sample_interval_edit, 6, 1)
        source_label = QLabel("Size source", self.widget_4)
        source_label.setProperty("role", "field")
        self.beam_size_source_combo = QComboBox(self.widget_4)
        for source, label in BEAM_SIZE_SOURCE_LABELS.items():
            self.beam_size_source_combo.addItem(label, source)
        self.beam_size_source_combo.setToolTip(
            "Beam sizes used for the quad scan and emittance calculation. "
            "Published size requires valid σₓ and σᵧ readings. "
            "Adaptive Quality also checks the local image fit."
        )
        self.beam_size_source_combo.currentIndexChanged.connect(self._beam_size_source_changed)
        form.addWidget(source_label, 6, 2)
        form.addWidget(self.beam_size_source_combo, 6, 3)
        self.k1_range_mode_label = QLabel("", self.widget_4)
        self.k1_range_mode_label.setToolTip(
            "Adaptive bounds inherit the same K₁ unit and range mode. "
            "Relative ranges use the K₁ value read at scan start."
        )
        k1_range_mode_title = QLabel("Range mode", self.widget_4)
        k1_range_mode_title.setProperty("role", "field")
        form.addWidget(k1_range_mode_title, 7, 0)
        form.addWidget(self.k1_range_mode_label, 7, 1, 1, 3)
        form.setColumnStretch(1, 1)
        form.setColumnStretch(3, 1)
        layout.addLayout(form)

        actions = QHBoxLayout()
        actions.setContentsMargins(0, 0, 0, 0)
        actions.setSpacing(6)

        self.pushButton.setProperty("role", "primary")
        self.pushButton_5.setProperty("role", "danger")
        for button in (self.pushButton, self.pushButton_5):
            button.setMinimumWidth(88)
            button.setSizePolicy(QSizePolicy.Maximum, QSizePolicy.Fixed)
            actions.addWidget(button)
        self.save_raw_frames_checkbox = QCheckBox("Save raw frames", self.widget_4)
        self.save_raw_frames_checkbox.setToolTip(
            "Save the original camera frames sampled during the scan, including failed fits, "
            "in the scan archive."
        )
        actions.addWidget(self.save_raw_frames_checkbox)
        actions.addStretch(1)
        self.pushButton_3.setSizePolicy(QSizePolicy.Maximum, QSizePolicy.Fixed)
        actions.addWidget(self.pushButton_3)

        layout.addLayout(actions)

        self.scan_progress = QProgressBar(self.widget_4)
        self.scan_progress.setRange(0, 1)
        self.scan_progress.setValue(0)
        self.scan_progress.setFormat("Idle")
        self.scan_progress.setToolTip(
            "Grid shows exact K₁ progress. Adaptive shows consumed point budget."
        )
        layout.addWidget(self.scan_progress)

        points_layout = QVBoxLayout(self.scan_points_card)
        points_layout.setContentsMargins(8, 8, 8, 8)
        points_layout.setSpacing(6)

        points_header = QHBoxLayout()
        points_header.setContentsMargins(0, 0, 0, 0)
        points_header.setSpacing(6)

        points_title = QLabel("Scan Points", self.scan_points_card)
        points_title.setObjectName("panelTitle")
        points_header.addWidget(points_title)
        points_header.addStretch(1)

        self.scan_points_summary_label = QLabel(
            "0 active / 0 total",
            self.scan_points_card,
        )
        self.scan_points_summary_label.setProperty("role", "field")
        points_header.addWidget(self.scan_points_summary_label)
        points_layout.addLayout(points_header)

        psf_row = QHBoxLayout()
        self.psf_checkbox = QCheckBox("PSF correction")
        self.psf_checkbox.setToolTip(
            "Gaussian local fits only. Compare least-squares results in Analysis. "
            "Plots, Twiss, matching and optimization always use the original widths."
        )
        self.psf_fwhm = QDoubleSpinBox()
        self.psf_fwhm.setObjectName("psfFwhm")
        self.psf_fwhm.setButtonSymbols(QDoubleSpinBox.NoButtons)
        self.psf_fwhm.setStyleSheet("font-size: 13px;")
        self.psf_fwhm.setRange(0, 9999.99)
        self.psf_fwhm.setSuffix(" µm")
        self.psf_fwhm.setSpecialValueText("Set µm")
        self.psf_fwhm.setKeyboardTracking(False)
        self.psf_fwhm.setAccessibleName("PSF FWHM in micrometres")
        self.psf_notice = QLabel()
        self.psf_notice.setProperty("role", "field")
        psf_row.addWidget(self.psf_checkbox)
        psf_row.addSpacing(8)
        psf_row.addWidget(QLabel("FWHM"))
        psf_row.addWidget(self.psf_fwhm)
        psf_row.addWidget(self.psf_notice, 1)
        points_layout.addLayout(psf_row)
        self.psf_checkbox.toggled.connect(self._refresh_psf)
        self.psf_fwhm.valueChanged.connect(self._psf_value_changed)

        self.scan_points_table = QTableWidget(
            0,
            len(SCAN_POINT_COLUMNS),
            self.scan_points_card,
        )
        self.scan_points_table.setHorizontalHeaderLabels(SCAN_POINT_COLUMNS)
        configure_sample_selection(self.scan_points_table)
        self.scan_points_table.setSelectionBehavior(QAbstractItemView.SelectRows)
        self.scan_points_table.setSelectionMode(QAbstractItemView.ExtendedSelection)
        self.scan_points_table.setEditTriggers(QAbstractItemView.NoEditTriggers)
        self.scan_points_table.setAlternatingRowColors(True)
        self.scan_points_table.setMinimumHeight(150)
        self.scan_points_table.verticalHeader().setVisible(False)
        header = self.scan_points_table.horizontalHeader()
        header.setSectionResizeMode(0, QHeaderView.ResizeToContents)
        for column in range(1, len(SCAN_POINT_COLUMNS)):
            header.setSectionResizeMode(column, QHeaderView.Stretch)
        self.scan_points_table.itemChanged.connect(self._on_scan_point_item_changed)
        points_layout.addWidget(self.scan_points_table, 1)

        point_actions = QHBoxLayout()
        point_actions.setContentsMargins(0, 0, 0, 0)
        point_actions.setSpacing(6)
        self.pushButton_2.setParent(self.scan_points_card)
        self.load_points_button = QPushButton("Load Points", self.scan_points_card)
        self.exclude_points_button = QPushButton(
            "Exclude Selected",
            self.scan_points_card,
        )
        self.restore_points_button = QPushButton("Use All Points", self.scan_points_card)
        for button in (
            self.pushButton_2,
            self.load_points_button,
            self.exclude_points_button,
            self.restore_points_button,
        ):
            button.setProperty("compact", True)
            button.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Fixed)
            point_actions.addWidget(button)
        self.load_points_button.clicked.connect(self._load_scan_archive)
        self.exclude_points_button.clicked.connect(self._exclude_selected_scan_points)
        self.restore_points_button.clicked.connect(self._restore_all_scan_points)
        points_layout.addLayout(point_actions)

    def _build_psf_columns(self):
        self.psf_columns = {}
        for plane, grid, equation in (
            ("xplane", self.gridLayout_3, self.lineEdit_16),
            ("yplane", self.gridLayout_6, self.lineEdit_37),
        ):
            header = QLabel("LS + PSF")
            header.setAlignment(Qt.AlignCenter)
            header.setToolTip("Gaussian PSF correction for analysis only. Twiss uses raw LS.")
            fields = [QLineEdit() for _ in range(5)]
            for edit in fields:
                edit.setReadOnly(True)
                edit.setSizePolicy(QSizePolicy.Ignored, QSizePolicy.Fixed)
            for row, widget in enumerate([header, *fields]):
                grid.addWidget(widget, row, 3)
                widget.hide()
            grid.addWidget(equation, 6, 1, 1, 3)
            self.psf_columns[plane] = (grid, header, fields)

    def _psf_key(self):
        return f"psf/{self.machine_profile.machine.id}/{self.machine_type}/{self._psf_flag}/fwhm_um"

    def _sync_psf_controls(self):
        flag = self.comboBox_4.currentText()
        if flag != self._psf_flag:
            self._psf_flag = flag
            self.psf_checkbox.setChecked(False)
            estimates = get_workflow(self.machine_profile, "emit_measure").get("psf_estimate_fwhm_um", {})
            estimate = estimates.get(self.machine_type, {}).get(flag, 0.)
            value = QSettings("HALF", "EmitMeasure").value(self._psf_key(), estimate, type=float)
            self.psf_fwhm.blockSignals(True)
            self.psf_fwhm.setValue(value)
            self.psf_fwhm.blockSignals(False)
            tip = "Object-plane Gaussian FWHM for both X and Y. Saved separately for each screen."
            if estimate:
                tip += f" {flag} estimate: {estimate:g} µm (unverified)."
            self.psf_fwhm.setToolTip(tip)
        if not self._psf_supported():
            self.psf_checkbox.setChecked(False)
        self.psf_checkbox.setEnabled(
            self._psf_supported() and not self._scan_is_running() and not getattr(self, "_optimization_locked", False)
        )
        self._refresh_psf()

    def _psf_supported(self):
        return self._beam_size_source() == LOCAL_FIT and self._beam_width_method() == "Gaussian fit"

    def _psf_value_changed(self, value):
        QSettings("HALF", "EmitMeasure").setValue(self._psf_key(), value)
        self._refresh_psf()

    def _refresh_psf(self):
        active = self.psf_checkbox.isChecked() and self._psf_supported()
        self.psf_fwhm.setEnabled(active and self.psf_checkbox.isEnabled())
        fwhm = self.psf_fwhm.value()
        metadata = self.loaded_scan_metadata or {}
        saved = metadata.get("psf_analysis")
        analysis = None
        notice = "Analysis only" if self._psf_supported() else "Local Gaussian fit only"
        if active:
            if fwhm <= 0:
                notice = "Set FWHM · raw only"
            elif self._fitted_rows is None or tuple(self._enabled_scan_rows()) != self._fitted_rows:
                notice = "Recalculate" if self.scan_points_table.rowCount() else "Analysis only"
            elif (
                metadata.get("flag") != self._psf_flag
                or metadata.get("quad") != self.comboBox.currentText()
                or metadata.get("beam_width_method", "Gaussian fit") != "Gaussian fit"
                or metadata.get("beam_size_source", LOCAL_FIT) != LOCAL_FIT
            ):
                notice = "Check scan settings"
            elif self._psf_inputs is not None:
                analysis = _psf_analysis(self._psf_inputs, fwhm)
            elif (isinstance(saved, Mapping) and saved.get("fwhm_um") == fwhm
                  and all(isinstance(saved.get(p), Mapping) for p in self.psf_columns)):
                analysis = saved
                notice = "Saved analysis"
            else:
                notice = "Recalculate"
        self.psf_notice.setText(notice)
        for label in (self.label, self.label_5):
            label.setText("Quad." if active else "Quadratic Fit")
        for label in (self.label_2, self.label_6):
            label.setText("LS raw" if active else "Least-Squares Fit")
        for plane, (grid, header, fields) in self.psf_columns.items():
            for column in (1, 2, 3):
                grid.setColumnStretch(column, 1 if active else 0)
            header.setVisible(active)
            result = (analysis or {}).get(plane, {})
            keys = ("emittance", "normalized_emittance", "beta", "alpha", "gamma")
            for row, (edit, key) in enumerate(zip(fields, keys)):
                edit.setVisible(active)
                text = str(result.get(key, "—"))
                if result and result.get("status") != "valid" and row == 0:
                    text = "σ ≤ PSF" if result.get("status") == "unresolved_width" else "Invalid"
                edit.setText(text)
                edit.setToolTip(result.get("message") or header.toolTip())

    def _rebuild_results_panel(self, panel, fields, grid, title):
        layout = QVBoxLayout(panel)
        layout.setContentsMargins(8, 8, 8, 8)
        layout.setSpacing(4)
        header = QHBoxLayout()
        header.addWidget(title)
        header.addStretch()
        diagnostics = QPushButton("Diagnostics…", panel)
        diagnostics.setProperty("compact", True)
        diagnostics.setToolTip("Show scan coverage, data quality, fit and live-optics diagnostics.")
        diagnostics.clicked.connect(self._show_quad_scan_diagnostics)
        header.addWidget(diagnostics)
        layout.addLayout(header)
        fields.setParent(panel)
        fields.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Maximum)
        grid.setVerticalSpacing(5)
        layout.addWidget(fields)
        return diagnostics

    def _rebuild_twiss_control_panel(self):
        layout = QVBoxLayout(self.widget_13)
        layout.setContentsMargins(14, 12, 14, 12)
        layout.setSpacing(12)

        self.label_8.setParent(self.widget_13)
        layout.addWidget(self.label_8)

        top_row = QGridLayout()
        top_row.setHorizontalSpacing(10)
        top_row.setVerticalSpacing(5)
        for label in (self.twiss_line_label, self.twiss_plane_label, self.label_4, self.label_7):
            label.setAlignment(Qt.AlignLeft | Qt.AlignVCenter)
        self.twiss_plane_label.setParent(self.widget_13)
        self.twiss_plane_combo.setParent(self.widget_13)
        self.twiss_line_label.setParent(self.widget_13)
        self.twiss_line_combo.setParent(self.widget_13)
        top_row.addWidget(self.twiss_line_label, 0, 0)
        top_row.addWidget(self.twiss_plane_label, 0, 1)
        top_row.addWidget(self.twiss_line_combo, 1, 0)
        top_row.addWidget(self.twiss_plane_combo, 1, 1)
        top_row.addWidget(self.label_4, 2, 0)
        top_row.addWidget(self.label_7, 2, 1)
        top_row.addWidget(self.comboBox_2, 3, 0)
        self.comboBox_3.hide()
        self.twiss_edge = QComboBox()
        self.twiss_edge.addItems(["Entrance", "Exit"])
        self.twiss_occurrence = QComboBox()
        self.twiss_occurrence.hide()
        self.twiss_occurrence.setToolTip("Occurrence in the selected model line")
        top_row.addWidget(self.twiss_edge, 3, 1)
        top_row.addWidget(self.twiss_occurrence, 4, 0, 1, 2)
        self.twiss_energy = QLineEdit()
        self.twiss_energy.setPlaceholderText("Kinetic MeV")
        self.twiss_emit = QLineEdit()
        self.twiss_emit.setPlaceholderText("Optional")
        self.twiss_emit.setToolTip("Geometric emittance at the selected reference. Used for betatron RMS.")
        top_row.addWidget(QLabel("Energy (MeV)"), 5, 0)
        top_row.addWidget(QLabel("ε (mm·mrad)"), 5, 1)
        top_row.addWidget(self.twiss_energy, 6, 0)
        top_row.addWidget(self.twiss_emit, 6, 1)
        self.twiss_source = QComboBox()
        self.twiss_source.addItems(["Measurement", "Current", "Design", "Load"])
        self.twiss_source.setCurrentText("Design")
        self.twiss_source.setToolTip("K₁ for Current Optics and Reconstructed. Design Optics always uses design values.")
        self.twiss_read = QPushButton()
        self.twiss_read.setProperty("compact", True)
        self.twiss_read.setToolTip("Read a frozen K₁ snapshot or load a JSON file.")
        self.twiss_read.clicked.connect(self._read_twiss_source)
        self.twiss_details = QPushButton("K₁ details")
        self.twiss_details.setProperty("compact", True)
        self.twiss_details.clicked.connect(self._show_twiss_details)
        self.twiss_snapshot_label = QLabel("K₁ source")
        self.twiss_snapshot_label.setWordWrap(True)
        top_row.addWidget(self.twiss_snapshot_label, 7, 0, 1, 2)
        top_row.addWidget(self.twiss_source, 8, 0)
        top_row.addWidget(self.twiss_read, 8, 1)
        top_row.addWidget(self.twiss_details, 9, 0)
        self.twiss_fill = QComboBox()
        self.twiss_fill.addItems(["No fill", "Fill · Design", "Fill · Current"])
        self.twiss_fill.setToolTip("Fill missing K₁ only. Mixed results are hypothetical.")
        self.twiss_fill.currentIndexChanged.connect(self._invalidate_twiss)
        self.twiss_fill.currentIndexChanged.connect(self._twiss_fill_changed)
        top_row.addWidget(self.twiss_fill, 9, 1)
        self.use_result_menu.addAction("Open Twiss Archive…", self._open_twiss_archive)
        top_row.setColumnStretch(0, 3)
        top_row.setColumnStretch(1, 2)
        self.twiss_line_combo.setMinimumWidth(126)
        self.twiss_plane_combo.setMinimumWidth(126)
        layout.addLayout(top_row)

        self.gridLayoutWidget.hide()
        self.gridLayoutWidget_2.hide()
        layout.setSpacing(6)
        self.twiss_initial_title.setText("Measurement")
        self.twiss_result_title.setText("Line End")
        values_grid = QGridLayout()
        values_grid.setContentsMargins(0, 0, 0, 0)
        values_grid.setHorizontalSpacing(10)
        values_grid.setVerticalSpacing(6)
        values_grid.addWidget(self.twiss_initial_title, 0, 1)
        values_grid.addWidget(self.twiss_result_title, 0, 2)
        for row, (name, unit, initial, result) in enumerate(
            (
                ("β", "m", self.lineEdit, self.lineEdit_17),
                ("α", "", self.lineEdit_3, self.lineEdit_21),
                ("γ", "m⁻¹", self.lineEdit_6, self.lineEdit_22),
            ),
            start=1,
        ):
            label = QLabel(f"{name} ({unit})" if unit else name, self.widget_13)
            label.setProperty("role", "field")
            values_grid.addWidget(label, row, 0)
            for column, field in ((1, initial), (2, result)):
                field.setParent(self.widget_13)
                field.setMinimumWidth(112)
                field.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Fixed)
                values_grid.addWidget(field, row, column)
        values_grid.setColumnStretch(1, 1)
        values_grid.setColumnStretch(2, 1)
        layout.addLayout(values_grid)

        self.twiss_status_label.setParent(self.widget_13)
        self.twiss_status_edit.setParent(self.widget_13)
        layout.addWidget(self.twiss_status_label)
        layout.addWidget(self.twiss_status_edit)

        self.twiss_map_label.setParent(self.widget_13)
        self.twiss_map_edit.setParent(self.widget_13)
        layout.addWidget(self.twiss_map_label)
        layout.addWidget(self.twiss_map_edit)

        footer = QHBoxLayout()
        footer.setContentsMargins(0, 0, 0, 0)
        footer.setSpacing(8)
        self.radioButton.setParent(self.widget_13)
        self.radioButton_2.setParent(self.widget_13)
        self.use_result_button.setParent(self.widget_13)
        self.pushButton_4.setParent(self.widget_13)
        footer.addStretch(1)
        self.use_result_button.setSizePolicy(QSizePolicy.Maximum, QSizePolicy.Fixed)
        footer.addWidget(self.use_result_button)
        self.pushButton_4.setSizePolicy(QSizePolicy.Maximum, QSizePolicy.Fixed)
        footer.addWidget(self.pushButton_4)
        self.twiss_stop = QPushButton("Stop")
        self.twiss_stop.clicked.connect(self._stop_particle_tracking)
        self.twiss_stop.hide()
        footer.addWidget(self.twiss_stop)
        layout.addLayout(footer)

    def _palette(self):
        return DARK_THEME if self.current_theme == "dark" else LIGHT_THEME

    def _apply_theme(self):
        palette = self._palette()
        theme = build_emit_measure_theme(palette)
        self.setStyleSheet(theme)
        for dialog_name in (
            "background_dialog",
            "roi_dialog",
            "beam_image_display_dialog",
        ):
            dialog = getattr(self, dialog_name, None)
            if dialog is not None:
                dialog.setStyleSheet(theme)
        if self.adaptive_search_button is not None:
            self.scan_strategy_combo.ensurePolished()
            self.adaptive_search_button.setFixedHeight(
                self.scan_strategy_combo.sizeHint().height()
            )
        if hasattr(self, "status_panel"):
            self.status_panel.apply_theme(palette)
            self.status_panel.setFixedHeight(self.status_panel.sizeHint().height())
        self._update_theme_toggle_button()
        self._style_all_plots()
        for plot in (self.widget, self.widget_8, self.widget_2, self.widget_9, self.beam_image_widget):
            plot.set_toolbar_colors(palette["plot_card_bg"], palette["plot_text"])
        if hasattr(self, "matching_workspace"):
            self.matching_workspace.apply_theme(palette)
        if hasattr(self, "multi_screen_workspace"):
            self.multi_screen_workspace._draw_samples()
        optimization = getattr(self, "optimization_dialog", None)
        if optimization is not None:
            optimization.apply_theme()
        self._refresh_emit_background_preview()

    def _update_theme_toggle_button(self):
        if self.current_theme == "dark":
            self.theme_toggle_button.setText("\u2600")
            self.theme_toggle_button.setToolTip("Switch to light theme.")
        else:
            self.theme_toggle_button.setText("\u263D")
            self.theme_toggle_button.setToolTip("Switch to dark theme.")

    def _toggle_theme(self):
        self.current_theme = "light" if self.current_theme == "dark" else "dark"
        self._apply_theme()
        self._redraw_current_results()
        self._draw_twiss_profile()
        self._refresh_status()

    def _style_axes(self, widget, xlabel=None, ylabel=None):
        palette = self._palette()
        widget.fig.patch.set_facecolor(palette["plot_card_bg"])
        widget.axes.set_facecolor(palette["plot_bg"])
        widget.axes.tick_params(colors=palette["plot_text"], which="both", labelsize=9)
        widget.axes.xaxis.label.set_color(palette["plot_text"])
        widget.axes.yaxis.label.set_color(palette["plot_text"])
        for spine in widget.axes.spines.values():
            spine.set_edgecolor(palette["plot_spine"])
        if xlabel:
            widget.axes.set_xlabel(xlabel)
        if ylabel:
            widget.axes.set_ylabel(ylabel)
        widget.axes.grid(alpha=0.75, linestyle="--", color=palette["plot_grid"])

    def _style_twiss_plot_axes(self, metric):
        symbol, unit, _ = TWISS_PLOT_METRICS[metric]
        self._style_axes(self.twiss_plot_widget, ylabel=f"{symbol} ({unit})" if unit else symbol)
        self.twiss_plot_widget.axes.tick_params(labelbottom=False)

        palette = self._palette()
        axes = self.twiss_lattice_axes
        axes.set_facecolor(palette["plot_bg"])
        axes.set_ylim(0, 1.15)
        axes.set_yticks([])
        axes.set_xlabel("Distance from line start (m)", color=palette["plot_text"])
        axes.tick_params(colors=palette["plot_text"], which="both", labelsize=9)
        for spine in axes.spines.values():
            spine.set_edgecolor(palette["plot_spine"])
        axes.grid(False)

    def _style_all_plots(self):
        self._style_axes(self.widget, K1_AXIS_LABEL, SIGMA_X_AXIS_LABEL)
        self._style_axes(self.widget_2, NEGATIVE_KL_AXIS_LABEL, SIGMA_X_SQUARED_AXIS_LABEL)
        self._style_axes(self.widget_8, K1_AXIS_LABEL, SIGMA_Y_AXIS_LABEL)
        self._style_axes(self.widget_9, POSITIVE_KL_AXIS_LABEL, SIGMA_Y_SQUARED_AXIS_LABEL)
        if hasattr(self, "beam_image_widget"):
            self._style_axes(self.beam_image_widget, "x (mm)", "y (mm)")
        if hasattr(self, "twiss_plot_widget"):
            self._style_twiss_plot_axes(self.twiss_plot_metric)
        for plot in (self.widget, self.widget_2, self.widget_8, self.widget_9):
            plot.canvas.draw_idle()
        if hasattr(self, "beam_image_widget"):
            self.beam_image_widget.canvas.draw_idle()
        if hasattr(self, "twiss_plot_widget"):
            self.twiss_plot_widget.canvas.draw_idle()

    def _select_twiss_plot_metric(self, metric):
        if metric not in self.twiss_metric_buttons:
            return
        self.twiss_plot_metric = metric
        self.twiss_metric_buttons[metric].setChecked(True)
        self._draw_twiss_profile()

    def _plot_comparison(self, metric):
        result = self.twiss_result
        curves = result["curves"]
        primary = self.latest_twiss_profile
        request = result["request"]
        axes = self.twiss_plot_widget.axes
        palette = self._palette()
        axes.clear()
        self.twiss_lattice_axes.clear()
        self._style_twiss_plot_axes(metric)
        _, _, field = TWISS_PLOT_METRICS[metric]
        colors = dict(design=palette["muted_fg"], current="#428ad4", reconstructed="#e68b31",
                      tracking="#27ac82", difference=palette["plot_fit"])
        labels = dict(design="Design optics", current="Current optics · "+request["snapshot_source"],
                      reconstructed="Reconstructed · linear", difference=request["mode"])
        active = request["mode"] == particles.MODE
        if active:
            labels.update(particles.LABELS)
            colors.update(linear2=colors["current"], linear6=colors["reconstructed"])
        elif "tracking" in curves:
            labels["tracking"] = "Tracking · " + result["tracking"]["definition"]
        self._twiss_displayed = {}
        self.twiss_residual.setEnabled(metric in particles.RELATIVE)
        relative = active and self.twiss_residual.isEnabled() and self.twiss_residual.isChecked()
        if active and (metric == "bmag" or relative):
            series = {key: data for key, data in result["differences"].items()
                      if self.twiss_visible[key].isChecked()}
            if relative:
                field = particles.RELATIVE[metric]
                axes.set_ylabel(TWISS_PLOT_METRICS[metric][0] + " relative error (%)")
                axes.axhline(0, color=palette["muted_fg"], lw=.8)
        elif metric == "bmag":
            series = {"difference": result["differences"]}
        else:
            series = {name: data for name, data in curves.items() if self.twiss_visible[name].isChecked()}
        for key, data in series.items():
            available = {r["index"]: r for r in data if r.get(field) is not None}
            if not available:
                continue
            self._twiss_displayed[key] = available
            label = labels[key]
            if metric == "rms" and not active:
                label += " · projected" if key == "tracking" else " · betatron"
            axes.plot([r["distance_m"] for r in data],
                      [(100 if relative else 1)*_twiss_plot_value(metric, r[field])
                       if r.get(field) is not None else np.nan for r in data],
                      label=label, color=colors[key], linewidth=1.7,
                      linestyle="--" if key in ("current", "design", "linear2") else "-")
        ref = result["reference_index"]
        target = primary[ref-result["start"]] if ref is not None else primary[0]
        if ref is not None:
            axes.axvline(target["distance_m"], linestyle=":", color=palette["plot_point"])
            if "reconstructed" in self._twiss_displayed and metric in ("beta", "alpha", "gamma", "sqrt_beta"):
                beta, alpha = request["beta"], request["alpha"]
                value = dict(beta=beta, alpha=alpha, gamma=(1+alpha**2)/beta)[field]
                axes.scatter([target["distance_m"]], [_twiss_plot_value(metric, value)],
                             label=f"{request['source']} {request['edge']}", color=palette["plot_point"], zorder=4)
        if self._twiss_displayed:
            legend = axes.legend(loc="upper right", frameon=False, fontsize=8)
            for text in legend.get_texts():
                text.set_color(palette["plot_text"])
        else:
            axes.text(.5, .5, "No visible data for this metric", transform=axes.transAxes,
                      ha="center", color=palette["muted_fg"])
        self._twiss_cursor_line = axes.axvline(0, color=palette["plot_point"], lw=1, visible=False)
        self._twiss_cursor_rows = primary
        self._draw_twiss_lattice_strip(self._twiss_cursor_rows)
        if active:
            offset = next((r for r in primary[ref+1:] if r["transmission"] < target["transmission"]), None)
            if offset is not None:
                axes.axvspan(offset["distance_m"], primary[-1]["distance_m"], color="#dc9234", alpha=.09)
        if result["start"] and primary[-1]["distance_m"] > primary[0]["distance_m"]:
            self.twiss_lattice_axes.set_xlim(primary[0]["distance_m"], primary[-1]["distance_m"])
        self._set_twiss_cursor_point(target, metric)
        self.twiss_plot_widget.canvas.draw_idle()

    def _draw_twiss_profile(self):
        if not hasattr(self, "twiss_plot_widget"):
            return
        rows = self.latest_twiss_profile or ()
        design_rows = self.latest_twiss_design_profile or ()
        metric = self.twiss_plot_metric
        if self.twiss_result:
            return self._plot_comparison(metric)
        if rows and metric in ("bmag", "rms", "norm"):
            self._select_twiss_plot_metric("beta")
            return
        if not rows:
            self.twiss_plot_cursor_label.setText("--")
            axes = self.twiss_plot_widget.axes
            axes.clear()
            self.twiss_lattice_axes.clear()
            self._style_twiss_plot_axes(metric)
            axes.text(
                0.5,
                0.5,
                "No Twiss profile yet",
                transform=axes.transAxes,
                ha="center",
                va="center",
                color=self._palette()["muted_fg"],
                fontsize=10,
            )
            self._twiss_cursor_line = None
            self._twiss_lattice_cursor_line = None
            self.twiss_plot_widget.canvas.draw_idle()
            return

        palette = self._palette()
        distances = np.asarray([row["distance_m"] for row in rows], dtype=float)
        _, _, field = TWISS_PLOT_METRICS[metric]
        values = [_twiss_plot_value(metric, row[field]) for row in rows]
        axes = self.twiss_plot_widget.axes
        axes.clear()
        self.twiss_lattice_axes.clear()
        self._style_twiss_plot_axes(metric)
        if design_rows:
            axes.plot(
                [row["distance_m"] for row in design_rows],
                [_twiss_plot_value(metric, row[field]) for row in design_rows],
                color=palette["muted_fg"],
                linewidth=1.4,
                linestyle="--",
                label="Design lattice",
            )
        axes.plot(
            distances,
            values,
            color=palette["plot_fit"],
            linewidth=1.8,
            label="Current K₁ model",
        )
        source_element = (self.latest_twiss_summary or {}).get("source_element")
        source_row = next(
            (row for row in rows if row.get("element_name") == source_element),
            None,
        )
        if source_row is not None:
            source_distance = max(
                0.0,
                float(source_row["distance_m"])
                - float(source_row.get("element_length_m", 0.0)),
            )
            source_value = _twiss_plot_value(
                metric, (self.latest_twiss_summary or {}).get(f"{field}0", source_row[field])
            )
            axes.axvline(
                source_distance,
                color=palette["plot_point"],
                linewidth=1.2,
                linestyle="--",
                alpha=0.85,
            )
            axes.scatter(
                (source_distance,),
                (source_value,),
                color=palette["plot_point"],
                s=38,
                zorder=4,
                label=f"Measurement: {source_element}",
            )
        axes.scatter(
            (distances[0], distances[-1]),
            (values[0], values[-1]),
            color=palette["plot_point"],
            s=24,
            zorder=3,
        )
        axes.margins(x=0.02, y=0.08)
        legend = axes.legend(loc="upper right", frameon=False, fontsize=8)
        for text in legend.get_texts():
            text.set_color(palette["plot_text"])
        self._twiss_cursor_line = axes.axvline(
            distances[0],
            color=palette["plot_point"],
            linewidth=1,
            alpha=0.65,
            visible=False,
        )
        self._draw_twiss_lattice_strip(rows)
        self._set_twiss_cursor_point(rows[0], metric)
        self.twiss_plot_widget.canvas.draw_idle()

    def _draw_twiss_lattice_strip(self, rows):
        axes = self.twiss_lattice_axes
        palette = self._palette()
        total_distance = max(float(row["distance_m"]) for row in rows)
        minimum_width = 0.18
        colors = {
            "bend_h": "#db8b3d",
            "bend_v": "#3aa6b9",
            "quad": "#9b72cf",
            "bpm": "#4dbb83",
            "rf": "#d6b84c",
        }
        visible_families = set()

        axes.axhline(0.5, color=palette["muted_fg"], linewidth=0.8, alpha=0.75)
        source_element = (self.latest_twiss_summary or {}).get("source_element")
        source_row = next(
            (row for row in rows if row.get("element_name") == source_element),
            None,
        )
        if self.twiss_result and self.twiss_result["reference_index"] is not None:
            source_row = next(r for r in rows if r["index"] == self.twiss_result["reference_index"])
        if source_row is not None:
            source_distance = float(source_row["distance_m"]) if self.twiss_result else max(
                0.0,
                float(source_row["distance_m"])
                - float(source_row.get("element_length_m", 0.0)),
            )
            axes.axvline(
                source_distance,
                color=palette["plot_point"],
                linewidth=1.2,
                linestyle="--",
                alpha=0.85,
            )

        for row in rows:
            name = str(row.get("element_name", ""))
            element_type = str(row.get("element_type", "")).upper()
            is_bend = "BEND" in element_type or element_type in {"SBEN", "RBEN"}
            is_bpm = name.upper().startswith("BPM") or element_type == "MONI"
            is_rf = "RF" in element_type or element_type in {"TWLA", "KICKMAP"}
            if is_bend:
                tilt = float(row.get("element_tilt_rad") or 0.0)
                family = "bend_v" if abs(math.sin(tilt)) > 0.7 else "bend_h"
            elif "QUAD" in element_type:
                family = "quad"
            elif is_bpm:
                family = "bpm"
            elif is_rf:
                family = "rf"
            else:
                continue
            visible_families.add(family)

            distance = float(row["distance_m"])
            length = max(0.0, float(row.get("element_length_m", 0.0)))
            left = distance - length
            left = min(max(0.0, left), total_distance)
            width = max(length, minimum_width)
            width = min(width, max(0.0, total_distance - left))
            center = left + width / 2.0

            if family == "quad":
                k1 = _finite_float_or_none(row.get("element_k1_m2"))
                bottom = 0.5 if k1 is None or k1 >= 0 else 0.12
                axes.add_patch(
                    mpl.patches.Rectangle(
                        (left, bottom), width, 0.38,
                        facecolor=colors[family], edgecolor=colors[family], alpha=0.95,
                    )
                )
            elif family == "bpm":
                axes.vlines(center, 0.27, 0.76, color=colors[family], linewidth=1.5)
                axes.scatter(
                    [center], [0.82], marker="v", s=22,
                    color=colors[family], edgecolors="none", zorder=3,
                )
            else:
                height = 0.34 if family.startswith("bend") else 0.24
                axes.add_patch(
                    mpl.patches.Rectangle(
                        (left, 0.5 - height / 2.0), width, height,
                        facecolor=colors[family], edgecolor=colors[family], alpha=0.95,
                    )
                )

        legend_labels = (
            ("bend_h", "Bend-H"),
            ("bend_v", "Bend-V"),
            ("quad", "Quad +/-"),
            ("bpm", "BPM"),
            ("rf", "RF"),
        )
        handles = [
            mpl.patches.Patch(color=colors[family], label=label)
            for family, label in legend_labels
            if family in visible_families
        ]
        if handles:
            legend = axes.legend(
                handles=handles,
                loc="upper left",
                bbox_to_anchor=(0.0, 1.03),
                ncol=len(handles),
                frameon=False,
                fontsize=7,
                handlelength=1.0,
                handletextpad=0.35,
                columnspacing=0.8,
                borderaxespad=0.0,
            )
            for text in legend.get_texts():
                text.set_color(palette["muted_fg"])

        self._twiss_lattice_cursor_line = axes.axvline(
            0.0,
            color=palette["window_fg"],
            linewidth=1,
            visible=False,
        )
        axes.set_xlim(0.0, total_distance if total_distance > 0 else 1.0)

    @staticmethod
    def _format_twiss_profile_point(row, metric):
        symbol, unit, field = TWISS_PLOT_METRICS[metric]
        suffix = f" {unit}" if unit else ""
        value = _twiss_plot_value(metric, row[field])
        text = (
            f"{row['element_name']} · {row['distance_m']:.3f} m · "
            f"{symbol} = {value:.5g}{suffix}"
        )
        k1 = _finite_float_or_none(row.get("element_k1_m2"))
        if k1 is not None and math.isfinite(k1):
            text += f" · K₁ = {k1:.5g} m⁻²"
        return text

    def _set_twiss_cursor_point(self, row, metric):
        if self.twiss_result:
            i = row["index"]
            ref = self.twiss_result["reference_index"]
            req = self.twiss_result["request"]
            where = row["element_name"] + (" entrance" if i == self.twiss_result["start"] else " exit")
            if i == ref:
                where = req["source"] + " " + req["edge"]
            parts = [f"{where} · {row['distance_m']:.3f} m"]
            active = req["mode"] == particles.MODE
            if active:
                self.particle_view.cursor(row)
                parts.append(f"{row['energy_mev']:.5g} MeV · transmission {row['transmission']:.3g}%")
            elif ref is not None and ref != i:
                parts.append("inferred" if i < ref else "predicted")
            symbol, unit, field = TWISS_PLOT_METRICS[metric]
            relative = active and self.twiss_residual.isEnabled() and self.twiss_residual.isChecked()
            if relative:
                field = particles.RELATIVE[metric]
                unit = "%"
            for key, data in self._twiss_displayed.items():
                if i in data:
                    value = _twiss_plot_value(metric, data[i][field])
                    label = particles.LABELS.get(key, key.capitalize())
                    parts.append(f"{label} {symbol} {value*(100 if relative else 1):.5g} {unit}")
                    if not active and data[i].get("transmission") is not None:
                        parts.append(f"Transmission {data[i]['transmission']:.3g}%")
            snap = req["snapshot"]
            name = req["source"] if i == ref else row["element_name"]
            for f in snap["fields"]:
                if f["element_id"] == name:
                    parts.append(f"ΔK₁ {f['value']-snap['design'][name]:+.5g} m⁻²")
                    break
            self.twiss_plot_cursor_label.setText(" · ".join(parts))
            return
        self.twiss_plot_cursor_label.setText(
            self._format_twiss_profile_point(row, metric)
        )

    def _handle_twiss_plot_hover(self, event):
        rows = self._twiss_cursor_rows if self.twiss_result else self.latest_twiss_profile or ()
        if (
            not rows
            or event.inaxes not in {self.twiss_plot_widget.axes, self.twiss_lattice_axes}
            or event.xdata is None
        ):
            return
        distances = np.asarray([row["distance_m"] for row in rows], dtype=float)
        index = int(np.argmin(np.abs(distances - float(event.xdata))))
        row = rows[index]
        self._set_twiss_cursor_point(row, self.twiss_plot_metric)
        if self._twiss_cursor_line is not None:
            self._twiss_cursor_line.set_xdata([row["distance_m"], row["distance_m"]])
            self._twiss_cursor_line.set_visible(True)
            if self._twiss_lattice_cursor_line is not None:
                self._twiss_lattice_cursor_line.set_xdata(
                    [row["distance_m"], row["distance_m"]]
                )
                self._twiss_lattice_cursor_line.set_visible(True)
            self.twiss_plot_widget.canvas.draw_idle()

    def _draw_placeholder(self, widget, xlabel, ylabel, note):
        palette = self._palette()
        widget.axes.clear()
        self._style_axes(widget, xlabel, ylabel)
        widget.axes.text(
            0.5,
            0.5,
            note,
            transform=widget.axes.transAxes,
            ha="center",
            va="center",
            color=palette["muted_fg"],
            fontsize=10,
        )
        widget.canvas.draw()

    def _draw_placeholder_plots(self):
        self._draw_scan_fit_placeholder_plots()
        self._draw_beam_image_placeholder()

    def _draw_scan_fit_placeholder_plots(self):
        self._draw_placeholder(self.widget, K1_AXIS_LABEL, SIGMA_X_AXIS_LABEL, "Waiting for scan points")
        self._draw_placeholder(self.widget_2, NEGATIVE_KL_AXIS_LABEL, SIGMA_X_SQUARED_AXIS_LABEL, "Waiting for fit")
        self._draw_placeholder(self.widget_8, K1_AXIS_LABEL, SIGMA_Y_AXIS_LABEL, "Waiting for scan points")
        self._draw_placeholder(self.widget_9, POSITIVE_KL_AXIS_LABEL, SIGMA_Y_SQUARED_AXIS_LABEL, "Waiting for fit")

    def _draw_beam_image_placeholder(self, note="Update PRF image before scan"):
        if not hasattr(self, "beam_image_widget"):
            return
        if self.beam_image_colorbar is not None:
            self.beam_image_colorbar.remove()
            self.beam_image_colorbar = None
        self.latest_beam_image = None
        self.latest_beam_fit_result = None
        self.latest_beam_fit_flag = None
        self.latest_beam_fit_k1 = None
        self.latest_beam_extent = None
        self.latest_beam_roi_overlay = False
        self.latest_beam_size_pv = (None, None)
        self.latest_beam_background_status = "Off"
        if hasattr(self, "beam_image_title_label"):
            flag_name = self.comboBox_4.currentText()
            suffix = f" · {flag_name}" if flag_name else ""
            self.beam_image_title_label.setText(f"Current PRF Image{suffix}")
        self._draw_placeholder(self.beam_image_widget, "x (mm)", "y (mm)", note)
        if hasattr(self, "beam_fit_flag_label"):
            self._set_beam_size_source_labels(self._beam_size_source())
            self.beam_fit_summary_label.setText(f"Width: {self._beam_width_method()} · No image")
            self.beam_fit_summary_label.setToolTip("")
            self.beam_fit_sigx_label.setText("--")
            self.beam_fit_sigy_label.setText("--")
            self.beam_fit_status_label.setText("No image")
            self._display_published_size((None, None))

    def _display_beam_sample(self, sample):
        if sample["beam_fit"] is None:
            self._draw_beam_image_placeholder("PRF image unavailable")
            self._display_published_size(sample["size_pv"])
        else:
            self._display_beam_image_fit(
                sample["flag"], sample["beam_image"], sample["beam_fit"],
                k1=sample.get("k1"), extent=sample["beam_extent"],
                show_roi_overlay=sample["show_roi_overlay"],
                size_pv=sample["size_pv"], background_status=sample["background_status"],
            )
        self._set_beam_size_source_labels(sample["beam_size_source"])

    def _redraw_latest_beam_image(self, *args):
        del args
        if self.latest_beam_image is None or self.latest_beam_fit_result is None:
            return
        self._display_beam_image_fit(
            self.latest_beam_fit_flag or self.comboBox_4.currentText(),
            self.latest_beam_image,
            self.latest_beam_fit_result,
            k1=self.latest_beam_fit_k1,
            extent=self.latest_beam_extent,
            show_roi_overlay=self.latest_beam_roi_overlay,
            size_pv=self.latest_beam_size_pv,
            background_status=self.latest_beam_background_status,
        )

    def _display_beam_image_fit(
        self,
        flag_name,
        image,
        fit_result,
        *,
        k1=None,
        extent=None,
        show_roi_overlay=True,
        size_pv=(None, None),
        background_status="Off",
    ):
        if not hasattr(self, "beam_image_widget"):
            return
        if extent is None:
            extent = self._current_flag_image_extent(flag_name)
        palette = self._palette()
        widget = self.beam_image_widget
        if self.beam_image_colorbar is not None:
            self.beam_image_colorbar.remove()
            self.beam_image_colorbar = None
        widget.axes.clear()
        self._style_axes(widget, "x (mm)", "y (mm)")
        display_image, display_norm, _display_warning = resolve_image_display_scale(
            image,
            logarithmic=self.beam_image_logarithmic,
            vmin=self.beam_image_vmin,
            vmax=self.beam_image_vmax,
            preserve_manual_limits=True,
        )
        image_artist = widget.axes.imshow(
            display_image,
            cmap=self.beam_image_colormap,
            norm=display_norm,
            origin="lower",
            extent=extent,
            aspect="auto",
        )
        if self.beam_image_show_colorbar:
            self.beam_image_colorbar = widget.fig.colorbar(
                image_artist, ax=widget.axes, pad=0.02, fraction=0.046
            )
            self.beam_image_colorbar.set_label("Intensity", color=palette["plot_text"])
            self.beam_image_colorbar.ax.tick_params(colors=palette["plot_text"])

        height = abs(extent[3] - extent[2])
        width = abs(extent[1] - extent[0])
        x_projection = fit_result.x_projection.normalized_projection
        y_projection = fit_result.y_projection.normalized_projection
        if self.beam_image_overlays and x_projection is not None and y_projection is not None:
            denx = x_projection * height * 0.3 + extent[2] * 0.98
            deny = y_projection * width * 0.3 + extent[0] * 0.98
            widget.axes.plot(fit_result.x_axis, denx, "--c")
            widget.axes.plot(deny, fit_result.y_axis, "--c")
        if self.beam_image_overlays and fit_result.valid:
            if fit_result.x_projection.fitted_projection is not None:
                fit_denx = fit_result.x_projection.fitted_projection * height * 0.3 + extent[2] * 0.98
                widget.axes.plot(fit_result.x_axis, fit_denx, "--", color=palette["plot_fit"])
            if fit_result.y_projection.fitted_projection is not None:
                fit_deny = fit_result.y_projection.fitted_projection * width * 0.3 + extent[0] * 0.98
                widget.axes.plot(fit_deny, fit_result.y_axis, "--", color=palette["plot_fit"])

        if k1 is not None:
            widget.axes.set_title(
                f"K₁ = {float(k1):.6g} m⁻²",
                color=palette["plot_text"],
                fontsize=10,
                loc="left",
            )
        widget.canvas.draw()

        self.latest_beam_image = image
        self.latest_beam_fit_result = fit_result
        self.latest_beam_fit_flag = flag_name
        self.latest_beam_fit_k1 = k1
        self.latest_beam_extent = tuple(extent)
        self.latest_beam_roi_overlay = bool(show_roi_overlay)
        self.latest_beam_size_pv = tuple(size_pv)
        self.latest_beam_background_status = background_status
        self.beam_image_title_label.setText(f"Current PRF Image · {flag_name}")
        fit_status = "valid" if fit_result.valid else fit_result.status
        display_fit_status = _display_fit_status(fit_status)
        span, details = window_summary(fit_result)
        self.beam_fit_summary_label.setToolTip(details)
        self.beam_fit_summary_label.setText(
            f"{display_fit_status} · {span}" if span else f"Width: {fit_result.method} · {display_fit_status}"
        )
        self.beam_fit_sigx_label.setText(f"{fit_result.sigx_mm:.3f}" if fit_result.sigx_mm is not None else "--")
        self.beam_fit_sigy_label.setText(f"{fit_result.sigy_mm:.3f}" if fit_result.sigy_mm is not None else "--")
        if fit_result.valid:
            self.beam_fit_status_label.setText("Valid")
        else:
            self.beam_fit_status_label.setText(display_fit_status)
        self._display_published_size(size_pv)
        self.beam_background_status_label.setText(background_status)
        if show_roi_overlay and self.roi_control is not None:
            self.roi_control.attach_axes(
                self.beam_image_widget.axes,
                extent=self._current_flag_image_extent(flag_name),
            )
            self.beam_image_widget.canvas.draw_idle()
        self._refresh_status()

    def _display_published_size(self, size_pv):
        for label, value in zip((self.beam_size_pv_sigx_label, self.beam_size_pv_sigy_label), size_pv):
            label.setText(f"{value:.3f}" if value is not None else "--")
        valid_count = sum(value is not None for value in size_pv)
        self.beam_size_pv_status_label.setText(("Unavailable", "Incomplete", "Available")[valid_count])

    def _refresh_status(self):
        if not hasattr(self, "status_panel"):
            return
        self.status_panel.set_item(
            "model",
            self._model_backend_status_text(),
            self._model_backend_status_tone(),
            self._model_backend_status_tooltip(),
        )

        if self._scan_is_running():
            if self.scan_mode == "recalculate":
                scan_text = "Recalculate"
                scan_tone = "success"
            elif self.scan_mode == "stopping":
                scan_text = "Stopping"
                scan_tone = "warning"
            else:
                scan_text = "Running"
                scan_tone = "success"
            self.status_panel.set_item("scan", scan_text, scan_tone)
        elif self.latest_scan_completion:
            points = self.latest_scan_completion.get("points", 0)
            action = (
                "Recalculated"
                if self.latest_scan_completion.get("mode") == "recalculate"
                else "Complete"
            )
            points_text = f" · {points} points" if points else ""
            self.status_panel.set_item(
                "scan",
                f"{action}{points_text}",
                "success",
                "Measurement and transfer-matrix reconstruction completed.",
            )
        else:
            self.status_panel.set_item("scan", "Idle", "subtle")

        if self._twiss_is_running():
            twiss_summary = self.latest_twiss_summary or {}
            text = self._format_twiss_status_text(twiss_summary, default="Running")
            tooltip = self._format_twiss_status_tooltip(twiss_summary)
            self.status_panel.set_item("twiss", text, "success", tooltip)
        elif self.latest_twiss_summary is None:
            self.status_panel.set_item("twiss", "Idle", "subtle")
        elif self.latest_twiss_summary.get("status") == "error":
            self.status_panel.set_item(
                "twiss",
                "Error",
                "warning",
                self._format_twiss_status_tooltip(self.latest_twiss_summary),
            )
        else:
            self.status_panel.set_item(
                "twiss",
                self._format_twiss_status_text(self.latest_twiss_summary),
                "success",
                self._format_twiss_status_tooltip(self.latest_twiss_summary),
            )
        multi = getattr(self, "multi_screen_workspace", None)
        if multi is not None and self.tabWidget.currentWidget() is multi:
            self.status_panel.set_item(
                "fit", multi.beam_fit_summary_label.text(),
                "success" if multi._last_fit is not None and multi._last_fit.valid else "warning",
                multi.image_status_label.text(),
            )
        elif self.latest_beam_fit_result is None:
            self.status_panel.set_item("fit", "No image", "subtle")
        elif self.latest_beam_fit_result.valid:
            self.status_panel.set_item(
                "fit",
                f"{self.latest_beam_fit_flag} · σₓ = {self.latest_beam_fit_result.sigx_mm:.3f} mm "
                f"· σᵧ = {self.latest_beam_fit_result.sigy_mm:.3f} mm",
                "success",
            )
        else:
            self.status_panel.set_item(
                "fit",
                f"{self.latest_beam_fit_flag} · "
                f"{_display_fit_status(self.latest_beam_fit_result.status)}",
                "warning",
            )
        self._refresh_emit_fit_status()
        scan_results_path = self._latest_scan_results_path()
        if scan_results_path.exists():
            active, total = self._scan_points_counts()
            if total:
                self.status_panel.set_item("data", f"{active}/{total} points", "success")
            else:
                self.status_panel.set_item("data", "Latest saved scan", "success")
        else:
            self.status_panel.set_item("data", "No scan file", "warning")
        self._update_scan_run_controls()

    def _refresh_emit_fit_status(self):
        summary = self.latest_emit_fit_summary
        if not summary:
            self.status_panel.set_item("emit", "No result", "subtle")
            return
        status = summary.get("quality_status", summary.get("status", "unresolved"))
        method = _display_fit_method(summary.get("method", "fit"))
        if status in {"valid", "validated"}:
            tone = "success"
        elif status == "error":
            tone = "warning"
        else:
            tone = "warning"

        x_summary = summary.get("xplane", {})
        y_summary = summary.get("yplane", {})
        x_status = x_summary.get("validation_status", x_summary.get("status", "unknown"))
        y_status = y_summary.get("validation_status", y_summary.get("status", "unknown"))
        if status == "error":
            text = _compact_status_text(
                _display_diagnostic_message(summary.get("message", "error")),
                limit=90,
            )
        else:
            text = (
                f"{method} · {_display_fit_status(status)} "
                f"· X: {_display_fit_status(x_status)} "
                f"· Y: {_display_fit_status(y_status)}"
            )
        diagnostic_lines = []
        for plane_label, plane_key in (("X", "xplane"), ("Y", "yplane")):
            plane_summary = summary.get(plane_key, {})
            details = _least_squares_diagnostic_text(
                plane_summary,
                include_message=plane_summary.get("status") != "valid",
            )
            if details:
                diagnostic_lines.append(f"{plane_label}: {details}")
        self.status_panel.set_item(
            "emit",
            text,
            tone,
            "\n".join(diagnostic_lines) or None,
        )

    def _show_quad_scan_diagnostics(self):
        dialog = QDialog(self)
        dialog.setWindowTitle("Quad Scan Diagnostics")
        dialog.setMinimumWidth(580)

        layout = QVBoxLayout(dialog)
        layout.setContentsMargins(16, 16, 16, 12)
        layout.setSpacing(10)
        for title, text in self._quad_scan_diagnostics_sections():
            title_label = QLabel(title, dialog)
            title_label.setObjectName("panelTitle")
            layout.addWidget(title_label)
            value_label = QLabel(text, dialog)
            value_label.setProperty("role", "field")
            value_label.setWordWrap(True)
            value_label.setTextInteractionFlags(Qt.TextSelectableByMouse)
            layout.addWidget(value_label)

        buttons = QDialogButtonBox(QDialogButtonBox.Close, parent=dialog)
        buttons.rejected.connect(dialog.reject)
        layout.addWidget(buttons)
        dialog.exec_()

    def _quad_scan_diagnostics_sections(self):
        return (
            ("Scan Coverage", self._format_quad_scan_coverage()),
            ("Data Quality", self._format_quad_scan_data_quality()),
            ("Fit Trust", self._format_quad_scan_fit_trust()),
            ("Model Optics", self._format_quad_scan_model_optics()),
        )

    def _current_quad_scan_metadata(self):
        for metadata in (self.pending_scan_metadata, self.loaded_scan_metadata):
            if isinstance(metadata, Mapping):
                return metadata
        return {}

    def _format_quad_scan_coverage(self):
        active, total = self._scan_points_counts()
        points = self._enabled_scan_points()
        if not points:
            return f"{active}/{total} active samples · no usable K₁ coverage"

        by_k1 = defaultdict(lambda: [[], []])
        for k1, sigx, sigy in points:
            by_k1[float(k1)][0].append(float(sigx))
            by_k1[float(k1)][1].append(float(sigy))
        k1_values = sorted(by_k1)
        lines = [
            f"{active}/{total} active samples · {len(k1_values)} unique K₁ · "
            f"range {k1_values[0]:.6g} to {k1_values[-1]:.6g} m⁻²"
        ]
        source = self._current_quad_scan_metadata().get("beam_size_source", LOCAL_FIT)
        if isinstance(source, str) and source in BEAM_SIZE_SOURCE_LABELS:
            lines.append(f"Size source · {BEAM_SIZE_SOURCE_LABELS[source]}")
        summary = self.latest_emit_fit_summary or {}
        for label, plane_key, value_index in (
            ("X", "xplane", 0),
            ("Y", "yplane", 1),
        ):
            plane = summary.get(plane_key, {}) if isinstance(summary, Mapping) else {}
            message = str(_read_result_field(plane, "coverage_message", "") or "").strip()
            if message:
                lines.append(f"{label}: {_display_diagnostic_message(message)}")
                continue
            means = [float(np.mean(by_k1[k1][value_index])) for k1 in k1_values]
            minimum_index = int(np.argmin(means))
            location = (
                "interior (bracketed by sampled K₁)"
                if 0 < minimum_index < len(k1_values) - 1
                else "at scan edge"
            )
            lines.append(
                f"{label}: sampled minimum {location} at K₁={k1_values[minimum_index]:.6g} m⁻²"
            )
        return "\n".join(lines)

    def _format_quad_scan_data_quality(self):
        active, total = self._scan_points_counts()
        excluded = total - active
        metadata = self._current_quad_scan_metadata()
        entries = metadata.get("point_quality")
        if not isinstance(entries, list) or not entries:
            return (
                f"Operator-excluded samples: {excluded} · "
                "recorded image-quality details unavailable"
            )

        lines = [f"Operator-excluded samples: {excluded}"]
        worst = None
        priority = {
            "usable": 0,
            "containment_warning": 1,
            "poor_fit": 2,
            "underresolved": 3,
            "clipped": 4,
            "low_signal": 5,
            "empty_window": 6,
        }
        for label, plane_key in (("X", "x"), ("Y", "y")):
            usable = 0
            for entry in entries:
                quality = entry.get(plane_key, {}) if isinstance(entry, Mapping) else {}
                status = str(_read_result_field(quality, "status", "unknown"))
                is_usable = bool(
                    _read_result_field(
                        quality,
                        "usable",
                        status in {"usable", "containment_warning"},
                    )
                )
                usable += int(is_usable)
                score = priority.get(status, 2)
                if worst is None or score > worst[0]:
                    k1 = _finite_float_or_none(_read_result_field(entry, "k1"))
                    worst = (score, label, status, k1)
            lines.append(f"{label}: {usable}/{len(entries)} image fits usable")
        if worst is not None and worst[0] > 0:
            k1_text = "" if worst[3] is None else f" at K₁={worst[3]:.6g} m⁻²"
            lines.append(
                f"Worst recorded quality: {worst[1]} · "
                f"{_display_fit_status(worst[2])}{k1_text}"
            )
        else:
            lines.append("No recorded image-quality warning")
        return "\n".join(lines)

    def _format_quad_scan_fit_trust(self):
        summary = self.latest_emit_fit_summary
        if not isinstance(summary, Mapping):
            return "No Quad Scan fit available."

        lines = [
            f"{_display_fit_method(summary.get('method', 'fit'))} · "
            f"{_display_fit_status(summary.get('quality_status', summary.get('status')))}"
        ]
        for label, plane_key in (("X", "xplane"), ("Y", "yplane")):
            plane = summary.get(plane_key, {})
            status = _read_result_field(
                plane,
                "validation_status",
                _read_result_field(plane, "status", "unknown"),
            )
            parts = [f"{label}: {_display_fit_status(status)}"]
            selection = _read_result_field(plane, "fit_selection")
            if isinstance(selection, Mapping):
                used = selection.get("points_used")
                total = selection.get("points_total")
                if used is not None and total is not None:
                    parts.append(f"fit points {used}/{total}")
            condition = _finite_float_or_none(_read_result_field(plane, "condition_number"))
            residual = _finite_float_or_none(_read_result_field(plane, "residual_rms"))
            if condition is not None:
                parts.append(f"cond {condition:.3g}")
            if residual is not None:
                parts.append(f"residual RMS {residual:.3g} mm²")
            lines.append(" · ".join(parts))
        lines.append(
            "ε uncertainty / χ²ν: unavailable (scan archive has no per-point size errors)"
        )
        return "\n".join(lines)

    def _format_quad_scan_model_optics(self):
        metadata = self._current_quad_scan_metadata()
        snapshot = metadata.get("model_snapshot")
        if not isinstance(snapshot, Mapping):
            return "No model snapshot available."

        source = str(snapshot.get("source", "unknown")).upper()
        created_at = str(snapshot.get("created_at", "")).strip()
        quad = str(metadata.get("quad", self.comboBox.currentText()) or "--")
        flag = str(metadata.get("flag", self.comboBox_4.currentText()) or "--")
        line_name = str(metadata.get("model_line", "") or "--")
        lines = [
            f"{source}" + (f" · {created_at}" if created_at else ""),
            f"{line_name} · {quad} → {flag}",
        ]
        strengths = []
        fields = snapshot.get("fields", ())
        if isinstance(fields, (list, tuple)):
            for field in fields:
                if not isinstance(field, Mapping):
                    continue
                element = str(field.get("element_id", "")).strip()
                name = str(field.get("field_name", "")).strip()
                value = _finite_float_or_none(field.get("value"))
                if element and name and value is not None:
                    strengths.append(f"{element}.{name}={value:.6g}")
        if strengths:
            lines.append("Model strengths: " + " · ".join(strengths))
        full = metadata.get("full_line_snapshot") or {}
        if full.get("capture_scope") == "full_line" or full.get("capture_warning"):
            summary, detail = self._full_line_summary(full)
            lines.append(f"Full-line K₁ · {summary}")
            if detail:
                lines.append(detail)
        return "\n".join(lines)

    @staticmethod
    def _full_line_summary(snapshot):
        if snapshot.get("capture_scope") != "full_line":
            return "Local K₁ only", snapshot.get("capture_warning") or "Full-line K₁ unavailable"
        errors = snapshot.get("k1_errors", {})
        total = snapshot["expected_k1_count"]
        detail = "Missing K₁ · " + ", ".join(errors) if errors else ""
        return f"{snapshot['line']} · {total - len(errors)}/{total}", detail

    @staticmethod
    def _format_twiss_plane_label(plane):
        return "Y" if plane == "yplane" else "X"

    def _format_twiss_status_text(self, summary, default="Idle"):
        if not summary:
            return default
        plane_label = self._format_twiss_plane_label(summary.get("plane"))
        direction = summary.get("direction")
        if direction:
            return f"{plane_label} · {_display_twiss_direction(direction)}"
        return plane_label

    def _format_twiss_status_tooltip(self, summary):
        if not summary:
            return ""
        plane_label = self._format_twiss_plane_label(summary.get("plane"))
        direction = summary.get("direction", "")
        from_element = summary.get("from_element", "")
        to_element = summary.get("to_element", "")
        status = summary.get("status", "")
        energy = summary.get("measurement_energy_mev")
        parts = [f"{plane_label} plane"]
        if direction:
            parts.append(_display_twiss_direction(direction))
        if from_element and to_element:
            parts.append(f"{from_element} → {to_element}")
        if energy is not None:
            parts.append(f"Measurement kinetic energy: {energy:g} MeV")
        entrance_energy = summary.get("entrance_energy_mev")
        if entrance_energy is not None:
            entrance = summary.get("entrance_element") or "line start"
            parts.append(
                f"Inferred entrance kinetic energy at {entrance}: "
                f"{entrance_energy:.6f} MeV"
            )
        if status == "error":
            parts.append(_compact_status_text(summary.get("message", "error"), limit=100))
        return ", ".join(parts)

    def _model_backend_status_text(self):
        return "Ready" if self._model_backend_available else "Unavailable"

    def _model_backend_status_tone(self):
        return "success" if self._model_backend_available else "warning"

    def _model_backend_status_tooltip(self):
        if self._model_backend_available:
            return "Model backend is available for emittance and Twiss calculations."
        return f"Model backend unavailable: {self._model_backend_error}"

    @staticmethod
    def _twiss_transport_tooltip(prefix=None):
        base = "Calculate the interval covered by the selected K₁ snapshot."
        if prefix:
            base = f"{prefix} {base}"
        return f"{base} {TWISS_TRANSPORT_TOOLTIP}"

    @staticmethod
    def _refresh_widget_style(widget):
        style = widget.style()
        style.unpolish(widget)
        style.polish(widget)
        widget.update()

    def _refresh_model_controls(self):
        if self._model_backend_available:
            self.pushButton.setEnabled(True)
            self.pushButton.setToolTip("Start a new emittance scan after checking the selected size source and write access.")
            self.pushButton_2.setEnabled(True)
            self.pushButton_2.setToolTip("Recalculate emittance from the active scan points.")
            self.pushButton_4.setEnabled(True)
            self.pushButton_4.setToolTip(self._twiss_transport_tooltip())
        else:
            message = self._model_backend_status_tooltip()
            self.pushButton.setEnabled(False)
            self.pushButton.setToolTip(message)
            self.pushButton_2.setEnabled(False)
            self.pushButton_2.setToolTip(message)
            self.pushButton_4.setEnabled(False)
            self.pushButton_4.setToolTip(self._twiss_transport_tooltip(prefix=message))

        for button in (self.pushButton, self.pushButton_2, self.pushButton_4):
            self._refresh_widget_style(button)
        self._update_scan_run_controls()

    def _require_model_backend_available(self, operation, *, title="Emittance Measurement"):
        if self._model_backend_available:
            return True
        message = f"{operation} requires the model backend. {self._model_backend_status_tooltip()}"
        print(message)
        QMessageBox.warning(self, title, message)
        return False

    def _scan_points_counts(self):
        table = self.scan_points_table
        if table is None:
            return 0, 0
        total = table.rowCount()
        active = 0
        for row in range(total):
            item = table.item(row, 0)
            if item is not None and item.checkState() == Qt.Checked:
                active += 1
        return active, total

    def _update_scan_points_summary(self):
        if self.scan_points_summary_label is None:
            return
        active, total = self._scan_points_counts()
        self.scan_points_summary_label.setText(f"{active} active / {total} total")
        self._update_scan_fit_notice()
        self._refresh_status()

    def _update_scan_fit_notice(self):
        changed = self._fitted_rows is not None and tuple(self._enabled_scan_rows()) != self._fitted_rows
        self.scan_fit_notice.setText("Points changed · Recalculate" if changed else "")
        if self.psf_checkbox.isChecked():
            self._refresh_psf()

    def _on_scan_point_item_changed(self, item):
        if item.column() != 0:
            return
        self._update_scan_points_summary()
        self._redraw_scan_points_from_table()

    def _clear_scan_points(self):
        self._psf_inputs = None
        if self.scan_points_table is None:
            return
        self.scan_points_table.blockSignals(True)
        self.scan_points_table.setRowCount(0)
        self.scan_points_table.blockSignals(False)
        self._update_scan_points_summary()

    def _append_scan_point(self, k1, sigx, sigy, *, enabled=True):
        table = self.scan_points_table
        if table is None:
            return
        table.blockSignals(True)
        row = table.rowCount()
        table.insertRow(row)

        use_item = QTableWidgetItem("")
        use_item.setFlags(Qt.ItemIsEnabled | Qt.ItemIsSelectable | Qt.ItemIsUserCheckable)
        use_item.setCheckState(Qt.Checked if enabled else Qt.Unchecked)
        use_item.setTextAlignment(Qt.AlignCenter)
        table.setItem(row, 0, use_item)

        for column, value in enumerate((k1, sigx, sigy), start=1):
            numeric_value = float(value)
            data_item = QTableWidgetItem(f"{numeric_value:.6g}")
            data_item.setData(Qt.UserRole, numeric_value)
            data_item.setTextAlignment(Qt.AlignRight | Qt.AlignVCenter)
            data_item.setFlags(Qt.ItemIsEnabled | Qt.ItemIsSelectable)
            table.setItem(row, column, data_item)

        table.blockSignals(False)
        if self.loaded_scan_metadata is None and self.pending_scan_metadata is not None:
            self.loaded_scan_metadata = dict(self.pending_scan_metadata)
            self.loaded_scan_results_path = self._latest_scan_results_path()
        self._update_scan_points_summary()

    def _scan_point_value(self, row, column):
        item = self.scan_points_table.item(row, column)
        if item is None:
            raise ValueError(f"Scan point row {row + 1} is incomplete.")
        value = item.data(Qt.UserRole)
        if value is None:
            value = item.text()
        return float(value)

    def _enabled_scan_rows(self):
        table = self.scan_points_table
        if table is None:
            return
        for row in range(table.rowCount()):
            use_item = table.item(row, 0)
            if use_item is not None and use_item.checkState() == Qt.Checked:
                yield row

    def _enabled_scan_points(self):
        return [
            tuple(self._scan_point_value(row, column) for column in (1, 2, 3))
            for row in self._enabled_scan_rows()
        ]

    def _exclude_selected_scan_points(self):
        table = self.scan_points_table
        if table is None:
            return
        rows = sorted({index.row() for index in table.selectedIndexes()})
        if not rows:
            return
        table.blockSignals(True)
        for row in rows:
            item = table.item(row, 0)
            if item is not None:
                item.setCheckState(Qt.Unchecked)
        table.blockSignals(False)
        self._update_scan_points_summary()
        self._redraw_scan_points_from_table()

    def _restore_all_scan_points(self):
        table = self.scan_points_table
        if table is None:
            return
        table.blockSignals(True)
        for row in range(table.rowCount()):
            item = table.item(row, 0)
            if item is not None:
                item.setCheckState(Qt.Checked)
        table.blockSignals(False)
        self._update_scan_points_summary()
        self._redraw_scan_points_from_table()

    def _scan_archive_dir(self):
        return resolve_app_runtime_paths(APP_DIR, self.app_context)["runs_dir"]

    def _scan_latest_dir(self):
        return resolve_app_runtime_paths(APP_DIR, self.app_context)["latest_dir"]

    def _latest_scan_results_path(self):
        return self._scan_latest_dir() / SCAN_RESULTS_FILENAME

    def _twiss_results_path(self):
        if self.twiss_initial_source.get("kind") == "latest_fit" and self.twiss_initial_source.get("scan_results_path"):
            return Path(self.twiss_initial_source["scan_results_path"]).parent / TWISS_RESULTS_FILENAME
        return self._scan_latest_dir() / TWISS_RESULTS_FILENAME

    def _emit_model_snapshot_fields_for_path(self, elem1, elem2, *, model_line=None):
        backend = build_model_backend(self.app_context, line_name=model_line)
        fields = {
            (str(element["NAME"]), "K1")
            for element in backend.get_line_elements(elem1, elem2)
            if str(element.get("TYPE", "")).upper() == "QUAD" and "K1" in element
        }
        return tuple(sorted(fields))

    def _build_emit_model_snapshot_metadata_for_path(self, elem1, elem2, *, model_line=None):
        fields = self._emit_model_snapshot_fields_for_path(elem1, elem2, model_line=model_line)
        if not fields:
            return None
        snapshot = build_model_snapshot(self.app_context, fields)
        return snapshot.as_metadata()

    def _prepare_emit_model_snapshot(self, paras):
        if getattr(paras, "dual_state_quads", None):
            fields = [(q, "K1") for q in paras.dual_state_quads]
            metadata = build_model_snapshot(self.app_context, fields).as_metadata()
            # Downstream magnets are only needed when matching the A working point.
            for q in getattr(paras, "dual_optional_quads", ()):
                try:
                    extra = build_model_snapshot(self.app_context, [(q, "K1")]).as_metadata()
                except MachineProfileError as exc:
                    metadata.setdefault("optional_k1_errors", {})[q] = str(exc)
                else:
                    metadata["fields"].extend(extra["fields"])
        else:
            metadata = self._build_emit_model_snapshot_metadata_for_path(
                paras.quad_name, paras.flag_name, model_line=paras.model_line)
        paras.model_snapshot_metadata = metadata
        paras.model_lattice_overrides = model_snapshot_lattice_overrides(metadata)

    def _scan_metadata_from_paras(self, paras):
        metadata = {
            "schema_version": SCAN_DATA_SCHEMA_VERSION,
            "machine_id": self.machine_profile.machine.id,
            "machine_display_name": self.machine_profile.machine.display_name,
            "backend": self.machine_type,
            "quad": paras.quad_name,
            "flag": paras.flag_name,
            "model_line": paras.model_line,
            "beam_size_source": getattr(paras, "beam_size_source", LOCAL_FIT),
            "beam_width_method": getattr(paras, "beam_width_method", "Gaussian fit"),
            "fit_vmin": getattr(paras, "fit_vmin", None),
            "flag_image_pv": paras.flagImagePV,
            "size_pv_sigx": paras.flagSigxPV,
            "size_pv_sigy": paras.flagSigyPV,
            "background_status": paras.background_status,
            "energy_mev": paras.EnergyMeV,
            "k1_from": paras.k1_from,
            "k1_end": paras.k1_end,
            "k1_steps": paras.k1_steps,
            "k1_mode": paras.k1_mode,
            "k1_unit": paras.k1_unit,
            "samples": paras.samples,
            "settle_time": paras.settle_time,
            "sample_interval": paras.sample_interval,
            "scan_strategy": paras.scan_strategy,
            "image_geometry": {
                "shape": list(paras.flag_pixel_shape),
                "extent_mm": list(paras.flag_image_extent),
                "flip_y": bool(paras.flag_image_flip_y),
            },
        }
        roi = getattr(paras, "roi", None)
        metadata["roi_enabled"] = roi is not None
        metadata["roi"] = roi.as_dict() if roi is not None else None
        if paras.scan_strategy == "adaptive_quality":
            metadata["quality_limits"] = {
                "min_sigma_pixels": QUALITY_MIN_SIGMA_PIXELS,
                "min_containment_sigma": QUALITY_MIN_CONTAINMENT_SIGMA,
                "warning_containment_sigma": QUALITY_WARNING_CONTAINMENT_SIGMA,
                "max_edge_ratio": QUALITY_MAX_EDGE_RATIO,
                "max_fit_residual": QUALITY_MAX_FIT_RESIDUAL,
            }
        adaptive_config = getattr(paras, "adaptive_config", None)
        if adaptive_config is not None:
            metadata["adaptive"] = {
                "k1_min": adaptive_config.k1_min,
                "k1_max": adaptive_config.k1_max,
                "initial_points": adaptive_config.initial_points,
                "target_points_per_plane": adaptive_config.target_points_per_plane,
                "max_unique_points": adaptive_config.max_unique_points,
                "waist_size_squared_ratio": adaptive_config.waist_size_squared_ratio,
                "reuse_tolerance": adaptive_config.reuse_tolerance,
                "max_retries": adaptive_config.max_retries,
            }
            metadata["adaptive_preset_defaults"] = {
                "k1_min": getattr(paras, "adaptive_preset_k1_min", None),
                "k1_max": getattr(paras, "adaptive_preset_k1_max", None),
            }
        model_snapshot = getattr(paras, "model_snapshot_metadata", None)
        if isinstance(model_snapshot, Mapping):
            metadata["model_snapshot"] = dict(model_snapshot)
        if getattr(paras, "full_line_snapshot", None):
            metadata["full_line_snapshot"] = paras.full_line_snapshot
        if getattr(paras, "dual_state_id", None):
            metadata["dual_state_id"] = paras.dual_state_id
            metadata["dual_scan_id"] = paras.dual_scan_id
            metadata["dual_scan_plane"] = paras.dual_scan_plane
        background_path = getattr(paras, "background_image_path", None)
        if background_path is not None:
            metadata["background_image_path"] = str(background_path)
        return metadata

    def _metadata_path_for_results(self, results_path):
        results_path = Path(results_path)
        if results_path.name == SCAN_RESULTS_FILENAME:
            return results_path.parent / METADATA_FILENAME
        return results_path.with_suffix(".json")

    def _read_scan_metadata(self, results_path):
        metadata_path = self._metadata_path_for_results(results_path)
        if not metadata_path.exists():
            return None
        try:
            return json.loads(metadata_path.read_text(encoding="utf-8"))
        except json.JSONDecodeError as exc:
            raise RuntimeError(f"Invalid scan metadata file: {metadata_path}") from exc

    def _validate_scan_metadata(self, metadata, expected, source_label):
        if metadata is None:
            raise RuntimeError(f"{source_label} has no scan metadata.")
        if metadata.get("schema_version") != SCAN_DATA_SCHEMA_VERSION:
            raise RuntimeError(
                f"{source_label} has unsupported metadata schema: {metadata.get('schema_version')!r}."
            )

        mismatches = []
        file_source = metadata.get("beam_size_source", LOCAL_FIT)
        current_source = expected.get("beam_size_source", LOCAL_FIT)
        if not isinstance(file_source, str) or file_source not in BEAM_SIZE_SOURCE_LABELS:
            raise RuntimeError(f"{source_label} has unsupported size source {file_source!r}.")
        if file_source != current_source:
            mismatches.append(
                f"size source file={BEAM_SIZE_SOURCE_LABELS[file_source]!r}, "
                f"current={BEAM_SIZE_SOURCE_LABELS.get(current_source, current_source)!r}"
            )
        if file_source == LOCAL_FIT or metadata.get("scan_strategy") == "adaptive_quality":
            file_method = metadata.get("beam_width_method", "Gaussian fit")
            current_method = expected.get("beam_width_method", "Gaussian fit")
            if file_method != current_method:
                mismatches.append(
                    f"beam width method: file={file_method!r}, current={current_method!r}; "
                    "saved widths cannot be converted without the original images"
                )
            if metadata.get("fit_vmin") != expected.get("fit_vmin"):
                mismatches.append(
                    f"fit vmin: file={metadata.get('fit_vmin')!r}, "
                    f"current={expected.get('fit_vmin')!r}; saved widths cannot be converted"
                )
        for key in ("machine_id", "backend", "quad", "flag"):
            if metadata.get(key) != expected.get(key):
                mismatches.append(f"{key}: file={metadata.get(key)!r}, current={expected.get(key)!r}")

        try:
            file_energy = float(metadata.get("energy_mev"))
            current_energy = float(expected.get("energy_mev"))
        except (TypeError, ValueError):
            mismatches.append(
                f"energy_mev: file={metadata.get('energy_mev')!r}, current={expected.get('energy_mev')!r}"
            )
        else:
            if abs(file_energy - current_energy) > 1e-9:
                mismatches.append(f"energy_mev: file={file_energy:g}, current={current_energy:g}")

        if mismatches:
            detail = "; ".join(mismatches)
            raise RuntimeError(f"{source_label} does not match current emit settings: {detail}.")

    def _apply_scan_metadata_to_controls(self, metadata, source_label):
        if metadata is None:
            raise RuntimeError(f"{source_label} has no scan metadata.")
        size_source = metadata.get("beam_size_source", LOCAL_FIT)
        source_index = self.beam_size_source_combo.findData(size_source)
        if source_index < 0:
            raise RuntimeError(f"{source_label} has unsupported size source {size_source!r}.")
        width_method = metadata.get("beam_width_method", "Gaussian fit")
        fit_vmin = metadata.get("fit_vmin")
        if fit_vmin is not None and (not isinstance(fit_vmin, (int, float)) or not math.isfinite(fit_vmin)):
            raise RuntimeError(f"{source_label} has invalid fit vmin: {fit_vmin!r}.")
        if self.beam_width_method_combo.findData(width_method) < 0:
            raise RuntimeError(f"{source_label} has unsupported beam width method: {width_method!r}.")
        if width_method in WINDOWED_RMS and fit_vmin is not None:
            raise RuntimeError(f"{source_label} has an incompatible Windowed RMS threshold.")
        if metadata.get("schema_version") != SCAN_DATA_SCHEMA_VERSION:
            raise RuntimeError(
                f"{source_label} has unsupported metadata schema: "
                f"{metadata.get('schema_version')!r}."
            )

        runtime_context = {
            "machine_id": self.machine_profile.machine.id,
            "backend": self.machine_type,
        }
        mismatches = [
            f"{key}: file={metadata.get(key)!r}, current={runtime_context[key]!r}"
            for key in ("machine_id", "backend")
            if metadata.get(key) != runtime_context[key]
        ]
        if mismatches:
            raise RuntimeError(
                f"{source_label} cannot be loaded in the current runtime: "
                + "; ".join(mismatches)
                + "."
            )

        required_fields = (
            "quad",
            "flag",
            "energy_mev",
            "k1_from",
            "k1_end",
            "k1_mode",
            "k1_unit",
            "samples",
            "settle_time",
            "sample_interval",
            "scan_strategy",
            "model_snapshot",
        )
        missing_fields = [field for field in required_fields if metadata.get(field) is None]
        if missing_fields:
            raise RuntimeError(
                f"{source_label} is missing required scan metadata: "
                + ", ".join(missing_fields)
                + "."
            )
        if not isinstance(metadata["model_snapshot"], Mapping):
            raise RuntimeError(f"{source_label} has invalid model_snapshot metadata.")

        quad_name = str(metadata.get("quad") or "")
        flag_name = str(metadata.get("flag") or "")
        if self.comboBox.findText(quad_name) < 0:
            raise RuntimeError(f"{source_label} references unavailable quad {quad_name!r}.")
        if self.comboBox_4.findText(flag_name) < 0:
            raise RuntimeError(f"{source_label} references unavailable flag {flag_name!r}.")

        strategy = str(metadata["scan_strategy"])
        if strategy not in {"grid", *ADAPTIVE_SCAN_STRATEGIES}:
            raise RuntimeError(
                f"{source_label} uses unsupported scan strategy {strategy!r}."
            )
        gui_strategy = strategy
        adaptive = metadata.get("adaptive")
        if gui_strategy in ADAPTIVE_SCAN_STRATEGIES and not isinstance(adaptive, Mapping):
            raise RuntimeError(f"{source_label} has no Adaptive scan metadata.")
        if gui_strategy == "adaptive_quality":
            for field in ("image_geometry", "quality_limits", "point_quality"):
                if not isinstance(metadata.get(field), (Mapping, list)):
                    raise RuntimeError(
                        f"{source_label} has invalid Adaptive Quality field {field!r}."
                    )
        archive_adaptive = None
        try:
            if gui_strategy in ADAPTIVE_SCAN_STRATEGIES:
                archive_adaptive = AdaptiveScanConfig(
                    k1_min=float(adaptive["k1_min"]),
                    k1_max=float(adaptive["k1_max"]),
                    initial_points=int(adaptive["initial_points"]),
                    target_points_per_plane=int(adaptive["target_points_per_plane"]),
                    max_unique_points=int(adaptive["max_unique_points"]),
                    waist_size_squared_ratio=float(adaptive["waist_size_squared_ratio"]),
                    reuse_tolerance=float(adaptive["reuse_tolerance"]),
                    max_retries=int(adaptive["max_retries"]),
                )
                points = archive_adaptive.max_unique_points
            else:
                points = int(metadata["k1_steps"])
                if points <= 0:
                    raise ValueError("k1_steps must be positive")
        except (KeyError, TypeError, ValueError) as exc:
            raise RuntimeError(f"{source_label} has invalid scan configuration: {exc}.") from exc

        if archive_adaptive is not None:
            self.adaptive_search_min = archive_adaptive.k1_min
            self.adaptive_search_max = archive_adaptive.k1_max
            self.adaptive_initial_points = archive_adaptive.initial_points
            self.adaptive_waist_size_squared_ratio = (
                archive_adaptive.waist_size_squared_ratio
            )

        self._applying_emit_preset = True
        try:
            self.beam_size_source_combo.setCurrentIndex(source_index)
            blocked = self.beam_width_method_combo.blockSignals(True)
            self.beam_width_method_combo.setCurrentIndex(self.beam_width_method_combo.findData(width_method))
            self.beam_width_method_combo.blockSignals(blocked)
            self.beam_image_vmin = fit_vmin
            blocked = self.fit_intensity_checkbox.blockSignals(True)
            self.fit_intensity_checkbox.setChecked(fit_vmin is not None)
            self.fit_intensity_checkbox.blockSignals(blocked)
            self.fit_intensity_checkbox.setEnabled(width_method not in WINDOWED_RMS)
            if self.beam_image_display_dialog is not None:
                blocked = self.beam_image_vmin_edit.blockSignals(True)
                self.beam_image_vmin_edit.setText("" if fit_vmin is None else f"{fit_vmin:g}")
                self.beam_image_vmin_edit.blockSignals(blocked)
            self._set_combo_current_text(self.comboBox, quad_name)
            self._set_combo_current_text(self.comboBox_4, flag_name)
            custom_index = self.preset_combo.findData(None)
            self.preset_combo.setCurrentIndex(custom_index)

            field_values = (
                (self.lineEdit_2, metadata["energy_mev"]),
                (self.lineEdit_7, metadata["k1_from"]),
                (self.lineEdit_8, metadata["k1_end"]),
                (self.lineEdit_10, metadata["samples"]),
                (self.lineEdit_24, metadata["settle_time"]),
                (self.sample_interval_edit, metadata["sample_interval"]),
            )
            for field, value in field_values:
                field.setText(f"{value:g}" if isinstance(value, float) else str(value))

            points_text = str(points)
            if gui_strategy == "grid":
                self._grid_steps_text = points_text
            else:
                self._adaptive_max_points_text = points_text

            blocked = self.scan_strategy_combo.blockSignals(True)
            self.scan_strategy_combo.setCurrentIndex(
                self.scan_strategy_combo.findData(gui_strategy)
            )
            self.scan_strategy_combo.blockSignals(blocked)
            self.lineEdit_9.setText(points_text)
            self._last_scan_strategy = gui_strategy
            if gui_strategy == "grid":
                self._set_adaptive_search_fields_visible(False)
                self.label_13.setText("Steps")
                self.scan_strategy_status_label.setText("Grid scan")
            else:
                self._set_adaptive_search_fields_visible(True)
                self.label_13.setText("Max points")
                self._update_adaptive_search_status()
        finally:
            self._applying_emit_preset = False

        mode = str(metadata["k1_mode"])
        self.custom_k1_mode = mode
        self.custom_k1_unit = str(metadata["k1_unit"])
        mode_text = "Relative to initial setpoint" if mode == "relative" else "Absolute setpoints"
        unit = _display_k1_unit(self.custom_k1_unit)
        self.k1_range_mode_label.setText(f"K₁: {mode_text} ({unit}) · Loaded archive")
        self.preset_modified_label.setText("Loaded")
        self._sync_psf_controls()
        self._draw_beam_image_placeholder()
        self._sync_emit_background_for_flag()
        if self._beam_image_auto_refresh_ready:
            self._schedule_beam_image_refresh()

    def _load_scan_results_into_table(self, results_path=None, *, expected_metadata=None):
        if results_path is None:
            results_path = self._latest_scan_results_path()
        results_path = Path(results_path)
        if not results_path.exists():
            raise RuntimeError(f"{results_path} not found. Run a scan or load an archive before recalculating.")
        metadata = self._read_scan_metadata(results_path)
        if expected_metadata is not None:
            self._validate_scan_metadata(metadata, expected_metadata, str(results_path))
        data = np.loadtxt(results_path, ndmin=2)
        if data.ndim != 2 or data.shape[1] < 3:
            raise RuntimeError(
                f"{results_path.name} must contain K₁, σₓ, and σᵧ columns."
            )
        self._clear_scan_points()
        for k1, sigx, sigy in data[:, :3]:
            self._append_scan_point(k1, sigx, sigy)
        self.loaded_scan_metadata = metadata
        self.loaded_scan_results_path = results_path
        saved_psf = (metadata or {}).get("psf_analysis")
        if expected_metadata is None and isinstance(saved_psf, Mapping) and self._psf_supported():
            fwhm = _finite_float_or_none(saved_psf.get("fwhm_um"))
            if fwhm is not None and 0 < fwhm <= self.psf_fwhm.maximum():
                self.psf_fwhm.blockSignals(True)
                self.psf_fwhm.setValue(fwhm)
                self.psf_fwhm.blockSignals(False)
        self.latest_scan_completion = None
        self._scan_result_ready = False
        self.latest_emit_fit_summary = None
        if isinstance(metadata, Mapping) and isinstance(metadata.get("fit_summary"), Mapping):
            fit_summary = metadata["fit_summary"]
            preferred_method = "leastSquares" if "leastSquares" in fit_summary else "parabolic"
            self.latest_emit_fit_summary = fit_summary.get(preferred_method)
        self._fitted_rows = tuple(self._enabled_scan_rows()) if self.latest_emit_fit_summary else None
        self._update_scan_fit_notice()
        self._redraw_scan_points_from_table()
        self._show_archived_scan_results()
        self._refresh_status()

    def _show_archived_scan_results(self):
        # A saved summary contains numbers, but no sampled fit curve or error bars.
        for field in self._scan_result_fields:
            field.clear()
            field.setToolTip("")
        summary = (self.loaded_scan_metadata or {}).get("fit_summary") or {}
        for plane, plot, xlabel, ylabel in (
            ("xplane", self.widget_2, NEGATIVE_KL_AXIS_LABEL, SIGMA_X_SQUARED_AXIS_LABEL),
            ("yplane", self.widget_9, POSITIVE_KL_AXIS_LABEL, SIGMA_Y_SQUARED_AXIS_LABEL),
        ):
            for method, display in (("parabolic", self._display_parabolic_fields),
                                    ("leastSquares", self._display_least_square_plane)):
                fit = summary.get(method) if isinstance(summary, Mapping) else None
                saved = fit.get(plane) if isinstance(fit, Mapping) else None
                if isinstance(saved, Mapping):
                    display(plane, {**saved, "ex": saved.get("emittance", "--"),
                                    "exn": saved.get("normalized_emittance", "--")})
            self._draw_placeholder(plot, xlabel, ylabel, "Recalculate to plot the fit")

    def _load_scan_archive(self):
        archive_dir = self._scan_archive_dir()
        archive_dir.mkdir(parents=True, exist_ok=True)
        path, _ = QFileDialog.getOpenFileName(
            self,
            "Load Emit Scan Archive",
            str(history_dir(archive_dir, "quad_scan")),
            "Emit scan data (*.txt);;All files (*)",
        )
        if not path:
            return
        try:
            results_path = Path(path)
            metadata = self._read_scan_metadata(results_path)
            self._apply_scan_metadata_to_controls(metadata, str(results_path))
            self._load_scan_results_into_table(results_path)
            self.scan_progress.setRange(0, 1)
            self.scan_progress.setValue(0)
            self.scan_progress.setFormat("Archive loaded")
            self.scan_progress.setToolTip(str(results_path))
            self.scan_views.setCurrentWidget(self.tab_2)
        except RuntimeError as exc:
            self._warn(str(exc))

    def _latest_twiss_initial_source(self):
        if isinstance(self.twiss_initial_source, Mapping):
            source = dict(self.twiss_initial_source)
            source.setdefault("source_quad", self.comboBox_2.currentText() or None)
            return source
        return {
            "kind": "manual",
            "source_quad": self.comboBox_2.currentText() or None,
        }

    def _append_twiss_result_log(self, result):
        path = self._twiss_log_target
        path.parent.mkdir(parents=True, exist_ok=True)
        def clean(value):
            if isinstance(value, dict):
                return {k: clean(v) for k, v in value.items()}
            if isinstance(value, (tuple, list)):
                return [clean(v) for v in value]
            return None if isinstance(value, float) and not math.isfinite(value) else value

        with path.open("a", encoding="utf-8") as handle:
            handle.write(json.dumps(clean(result), allow_nan=False) + "\n")
        return path

    def _redraw_scan_points_from_table(self):
        table = self.scan_points_table
        if table is None:
            return

        active = []
        excluded = []
        for row in range(table.rowCount()):
            point = (
                self._scan_point_value(row, 1),
                self._scan_point_value(row, 2),
                self._scan_point_value(row, 3),
            )
            use_item = table.item(row, 0)
            if use_item is not None and use_item.checkState() == Qt.Checked:
                active.append(point)
            else:
                excluded.append(point)

        palette = self._palette()
        self.widget.axes.clear()
        self._style_axes(self.widget, K1_AXIS_LABEL, SIGMA_X_AXIS_LABEL)
        self.widget_8.axes.clear()
        self._style_axes(self.widget_8, K1_AXIS_LABEL, SIGMA_Y_AXIS_LABEL)

        if excluded:
            k1, sigx, sigy = np.array(excluded).T
            self.widget.axes.plot(k1, sigx, marker="x", linestyle="None", color=palette["muted_fg"], alpha=0.45)
            self.widget_8.axes.plot(k1, sigy, marker="x", linestyle="None", color=palette["muted_fg"], alpha=0.45)
        if active:
            k1, sigx, sigy = np.array(active).T
            self.widget.axes.plot(k1, sigx, marker="x", linestyle="None", color=palette["plot_point"])
            self.widget_8.axes.plot(k1, sigy, marker="x", linestyle="None", color=palette["plot_point"])
        else:
            self.widget.axes.text(
                0.5,
                0.5,
                "No active scan points",
                transform=self.widget.axes.transAxes,
                ha="center",
                va="center",
                color=palette["muted_fg"],
                fontsize=10,
            )
            self.widget_8.axes.text(
                0.5,
                0.5,
                "No active scan points",
                transform=self.widget_8.axes.transAxes,
                ha="center",
                va="center",
                color=palette["muted_fg"],
                fontsize=10,
            )

        self.widget.canvas.draw()
        self.widget_8.canvas.draw()

    def _redraw_current_results(self):
        palette = self._palette()
        has_points = bool(self.widget.axes.lines or self.widget_8.axes.lines)
        has_fits = bool(self.widget_2.axes.lines or self.widget_9.axes.lines)
        if not has_points and not has_fits:
            self._draw_placeholder_plots()
            return
        for plot, xlabel, ylabel in (
            (self.widget, K1_AXIS_LABEL, SIGMA_X_AXIS_LABEL),
            (self.widget_2, NEGATIVE_KL_AXIS_LABEL, SIGMA_X_SQUARED_AXIS_LABEL),
            (self.widget_8, K1_AXIS_LABEL, SIGMA_Y_AXIS_LABEL),
            (self.widget_9, POSITIVE_KL_AXIS_LABEL, SIGMA_Y_SQUARED_AXIS_LABEL),
        ):
            self._style_axes(plot, xlabel, ylabel)
            for line in plot.axes.lines:
                if line.get_marker() and line.get_marker() != "None":
                    line.set_color(palette["plot_point"])
                elif line.get_linestyle() and line.get_linestyle() != "None":
                    line.set_color(palette["plot_fit"])
            for collection in plot.axes.collections:
                try:
                    collection.set_color(palette["plot_error"])
                except Exception:
                    pass
            legend = plot.axes.get_legend()
            if legend is not None:
                for text in legend.get_texts():
                    text.set_color(palette["plot_text"])
            plot.canvas.draw()

    def _warn(self, message):
        print(message)
        QMessageBox.warning(self, "Emittance Measurement", message)

    def _warn_twiss(self, message):
        print(message)
        QMessageBox.warning(self, "Twiss Calculation", message)

    def _scan_is_running(self):
        return self.scan is not None and self.scan.isRunning()

    @staticmethod
    def _scan_progress_stage_label(stage):
        return {
            "grid": "Grid",
            "seed": "Seed",
            "seed_recovery": "Seed recovery",
            "adapt_range": "Planning",
            "refine": "Refine",
            "validation_supplement": "Validate",
            "quality_supplement": "Quality supplement",
            "validate": "Validate",
            "finalizing": "Finalizing",
        }.get(str(stage or ""), "Scanning")

    def _update_scan_run_controls(self):
        if not hasattr(self, "pushButton_5"):
            return
        running = self.scan is not None and (
            self.scan.isRunning() or self.scan_mode in {"scan", "recalculate", "stopping"}
        )
        stopping = running and self.scan_mode == "stopping"
        self.pushButton.setEnabled(self._model_backend_available and not running)
        self.pushButton_5.setEnabled(running and not stopping)
        self.pushButton_5.setText("Stopping..." if stopping else "Stop")
        self.pushButton_3.setEnabled(not running)
        can_select_source = not running and not getattr(self, "_optimization_locked", False)
        self.load_points_button.setEnabled(can_select_source)
        self.beam_size_source_combo.setEnabled(can_select_source)
        self.save_raw_frames_checkbox.setEnabled(can_select_source)
        self.full_line_checkbox.setEnabled(can_select_source and self.machine_type == "real")
        self.beam_width_method_combo.setEnabled(not running)
        self.psf_checkbox.setEnabled(can_select_source and self._psf_supported())
        self.psf_fwhm.setEnabled(self.psf_checkbox.isEnabled() and self.psf_checkbox.isChecked())
        self.fit_intensity_checkbox.setEnabled(not running and self._beam_width_method() not in WINDOWED_RMS)
        self.beam_image_background_checkbox.setEnabled(not running)
        if self.beam_image_display_dialog is not None:
            self.beam_image_vmin_edit.setEnabled(not running or not self.fit_intensity_checkbox.isChecked())

    def _begin_scan_progress(self, paras):
        strategy = str(paras.scan_strategy)
        self._scan_progress_completed = 0
        self._scan_progress_bounded = strategy == "grid"
        if strategy == "grid":
            self._scan_progress_limit = max(1, int(paras.k1_steps))
            self._scan_progress_stage = "Grid"
            suffix = str(self._scan_progress_limit)
        else:
            extra = MAX_QUALITY_SUPPLEMENT_POINTS if strategy == "adaptive_quality" else 0
            self._scan_progress_limit = max(
                1,
                int(paras.adaptive_config.max_unique_points) + extra,
            )
            self._scan_progress_stage = "Seed"
            suffix = f"≤{self._scan_progress_limit}"
        self.scan_progress.setRange(0, self._scan_progress_limit)
        self.scan_progress.setValue(0)
        self.scan_progress.setFormat(
            f"{self._scan_progress_stage} · 0 / {suffix} points"
        )

    def _update_scan_progress(self, payload):
        if self.scan_progress is None or not isinstance(payload, Mapping):
            return
        completed = max(0, int(payload.get("completed_points", self._scan_progress_completed)))
        self._scan_progress_completed = completed
        if payload.get("stage"):
            self._scan_progress_stage = self._scan_progress_stage_label(payload["stage"])
        self.scan_progress.setValue(min(completed, self._scan_progress_limit))
        total_text = (
            str(self._scan_progress_limit)
            if self._scan_progress_bounded
            else f"≤{self._scan_progress_limit}"
        )
        sample_index = payload.get("sample_index")
        sample_count = payload.get("sample_count")
        if sample_index is not None and sample_count is not None:
            current_point = min(completed + 1, self._scan_progress_limit)
            text = (
                f"{self._scan_progress_stage} · Point {current_point} / {total_text} "
                f"· Sample {int(sample_index)}/{int(sample_count)}"
            )
        else:
            text = (
                f"{self._scan_progress_stage} · {completed} / {total_text} points"
            )
        self.scan_progress.setFormat(text)

    def _finish_scan_progress(self, status):
        if self.scan_progress is None:
            return
        completed = self._scan_progress_completed
        if status == "complete":
            self.scan_progress.setValue(self._scan_progress_limit)
            self.scan_progress.setFormat(f"Complete · {completed} points")
        elif status == "stopped":
            self.scan_progress.setFormat(f"Stopped · {completed} points")
        else:
            self.scan_progress.setFormat(f"Failed · {completed} points")

    def _twiss_is_running(self):
        return self.twissCal is not None and self.twissCal.isRunning()

    def _on_scan_finished(self):
        completed_mode = self.scan_mode
        completed = self._scan_result_ready and completed_mode != "stopping"
        should_show_analysis = completed and self.tabWidget.currentWidget() is self.X_Plane
        if completed:
            active, total = self._scan_points_counts()
            if completed_mode == "scan":
                try:
                    self.loaded_scan_metadata = self._read_scan_metadata(
                        self._latest_scan_results_path()
                    )
                    self.loaded_scan_results_path = self._latest_scan_results_path()
                    pending = self.pending_scan_metadata or {}
                    if (pending.get("dual_scan_id") and self.loaded_scan_metadata
                            and self.loaded_scan_metadata.get("dual_scan_id") == pending["dual_scan_id"]
                            and self.loaded_scan_metadata.get("dual_scan_plane") == pending.get("dual_scan_plane")
                            and self.scan.terminal_result.get("restored")
                            and not self.scan.terminal_result.get("error")):
                        self.matching_workspace.combine.scan_finished(self.loaded_scan_metadata)
                except RuntimeError as exc:
                    print(f"Warning: could not refresh completed scan metadata: {exc}")
            self.latest_scan_completion = {
                "mode": completed_mode,
                "active_points": active,
                "points": total,
            }
            action = "Recalculated" if completed_mode == "recalculate" else "Scan complete"
            self.scan_strategy_status_label.setText(f"{action} · {total} points")
            self.scan_strategy_status_label.setToolTip(
                "Measurement and transfer-matrix reconstruction completed."
            )
            if completed_mode == "recalculate":
                self.scan_progress.setRange(0, 1)
                self.scan_progress.setValue(1)
                self.scan_progress.setFormat("Recalculated")
            else:
                self._finish_scan_progress("complete")
        elif completed_mode == "stopping":
            self._finish_scan_progress("stopped")
        raw_frame_index = getattr(self.scan, "raw_frame_index", None)
        if raw_frame_index is not None:
            self.scan_progress.setToolTip(f"Raw frames saved in {raw_frame_index.parent}")
        self.scan = None
        self.scan_mode = None
        self._recalc_rows = None
        self.pending_scan_metadata = None
        self.scan_strategy_combo.setEnabled(True)
        self._sync_psf_controls()
        self._refresh_status()
        if should_show_analysis:
            QTimer.singleShot(0, self._show_completed_scan_analysis)
        if self._beam_image_auto_refresh_ready:
            self._schedule_beam_image_refresh()

    def _show_completed_scan_analysis(self):
        if self.latest_scan_completion and self.tabWidget.currentWidget() is self.X_Plane:
            self.scan_views.setCurrentWidget(self.tab_2)

    def _stop_particle_tracking(self):
        if self.twissCal is not None and self.twissCal.request["mode"] == particles.MODE:
            self.twissCal.requestInterruption()
            self._invalidate_twiss()
            self.twiss_stop.setEnabled(False)
            self.twiss_status_edit.setText("Tracking cancelled")

    def _tracking_progress(self, revision, message):
        if revision == self.twiss_revision:
            self.twiss_status_edit.setText(message)

    def _on_twiss_finished(self):
        if self.sender() is self.twissCal:
            if self.twissCal.request["mode"] == particles.MODE:
                self.twiss_stop.hide()
                self.pushButton_4.setEnabled(self._model_backend_available)
            self.twissCal = None
        self._refresh_status()

    def _selected_twiss_plane(self):
        return self.twiss_plane_combo.currentData() or "xplane"

    def _twiss_element_index(self, element_id):
        return next(
            (
                index
                for index, element in enumerate(self.machine_profile.elements)
                if element.id == element_id
            ),
            None,
        )

    def _twiss_path_validation_message(self):
        return None if self.twiss_line_combo.currentData() else "No complete model line is available."

    def _format_twiss_path_status(self):
        line_name = self.twiss_line_combo.currentData() or "--"
        source_element = self.comboBox_2.currentText() or "--"
        plane = self._format_twiss_plane_label(self._selected_twiss_plane())
        return f"Idle: {line_name}, {plane} plane, measurement at {source_element}"

    def _update_twiss_path_status(self):
        if not hasattr(self, "twiss_status_edit") or self._twiss_is_running():
            return
        summary = self.latest_twiss_summary or {}
        current_selection = (
            self.twiss_line_combo.currentData(),
            self.comboBox_2.currentText(),
            self._selected_twiss_plane(),
        )
        result_selection = (
            summary.get("line_name"),
            summary.get("source_element"),
            summary.get("plane"),
        )
        if summary.get("status") in {"valid", "error"} and current_selection != result_selection:
            self.latest_twiss_summary = None
            self.latest_twiss_profile = None
            for field in (self.lineEdit_17, self.lineEdit_21, self.lineEdit_22):
                field.clear()
            self.twiss_map_edit.setPlainText("No Twiss calculation yet")
            self._draw_twiss_profile()
        message = self._twiss_path_validation_message()
        if not self.particle_view.active:
            self.twiss_status_edit.setText(message or self._format_twiss_path_status())

    def _mark_twiss_initial_manual(self):
        if self.twiss_measurement:
            self.twiss_status_edit.setText("Measurement edited · hypothetical")
            return
        self.twiss_initial_source = {
            "kind": "manual",
            "source_quad": self.comboBox_2.currentText() or None,
        }

    def _handle_twiss_plane_changed(self, _index):
        if self.particle_view.active:
            if self.twiss_result:
                self.particle_view.show(self.twiss_result, switch=True)
            return
        self._invalidate_twiss()
        self.twiss_measurement = None
        self.twiss_snapshots.pop("Measurement", None)
        self.twiss_emit.clear()
        for field in (self.lineEdit, self.lineEdit_3, self.lineEdit_6):
            field.clear()
        self.twiss_initial_source = {"kind": "manual"}
        self.latest_twiss_summary = None
        self.latest_twiss_profile = None
        self.latest_twiss_design_profile = None
        self.twiss_status_edit.setText("Enter Twiss values or use latest fit")
        self.twiss_map_edit.setPlainText("No Twiss calculation yet")
        self._draw_twiss_profile()
        self._update_twiss_path_status()

    def _sync_initial_twiss_gamma(self):
        try:
            beta = float(self.lineEdit.text())
            alpha = float(self.lineEdit_3.text())
        except ValueError:
            self.lineEdit_6.clear()
            return
        if beta <= 0 or not math.isfinite(beta) or not math.isfinite(alpha):
            self.lineEdit_6.clear()
            return
        self.lineEdit_6.setText(f"{(1.0 + alpha**2) / beta:.8g}")

    def _latest_fit_source_quad(self):
        for source in (
            self.latest_emit_fit_summary,
            self.loaded_scan_metadata,
            self.pending_scan_metadata,
        ):
            if not isinstance(source, Mapping):
                continue
            quad = source.get("source_quad") or source.get("quad")
            if quad:
                return str(quad)
        current_quad = self.comboBox.currentText()
        return current_quad or None

    def _use_latest_fit_for_twiss(self):
        if self.particle_view.active:
            self.twiss_mode.setCurrentText("Beam Mismatch")
        if not self.latest_emit_fit_summary:
            self._warn_twiss("No emittance fit is available. Run a scan or recalculate first.")
            return

        plane = self._selected_twiss_plane()
        plane_summary = self.latest_emit_fit_summary.get(plane)
        if not isinstance(plane_summary, Mapping):
            self._warn_twiss(f"No latest fit summary is available for {self._format_twiss_plane_label(plane)} plane.")
            return
        if plane_summary.get("validation_status") not in (None, "valid", "validated"):
            self._warn_twiss("Scan quality validation failed for this plane.")
            return
        if plane_summary.get("status") != "valid":
            fit_status = _display_fit_status(plane_summary.get("status"))
            message = str(plane_summary.get("message") or "").strip()
            status_detail = (
                f"{fit_status}. "
                f"{_compact_status_text(_display_diagnostic_message(message))}"
                if message
                else fit_status
            )
            self._warn_twiss(
                f"Latest {self._format_twiss_plane_label(plane)} plane fit is not valid: "
                f"{status_detail}"
            )
            return

        beta = _finite_float_or_none(plane_summary.get("beta"))
        alpha = _finite_float_or_none(plane_summary.get("alpha"))
        if beta is None or alpha is None:
            self._warn_twiss(f"Latest {self._format_twiss_plane_label(plane)} plane fit has incomplete Twiss values.")
            return

        source_quad = self._latest_fit_source_quad()
        if source_quad and not self._set_combo_current_text(self.comboBox_2, source_quad):
            self._warn_twiss(f"Latest fit source element {source_quad} is not available in the Twiss From list.")
            return
        self.lineEdit.setText(f"{beta:.12g}")
        self.lineEdit_3.setText(f"{alpha:.12g}")
        self.twiss_initial_source = {
            "kind": "latest_fit",
            "beam_width_method": (self.loaded_scan_metadata or self.pending_scan_metadata or {}).get("beam_width_method"),
            "scan_results_path": str(self.loaded_scan_results_path) if self.loaded_scan_results_path else None,
            "method": self.latest_emit_fit_summary.get("method"),
            "plane": plane,
            "source_quad": source_quad,
        }
        metadata = self.loaded_scan_metadata or self.pending_scan_metadata or {}
        det = _finite_float_or_none(plane_summary.get("determinant"))
        emit = math.sqrt(det) if det and det > 0 else _finite_float_or_none(plane_summary.get("emittance"))
        self._import_twiss_measurement(metadata, "Entrance", emit)
        source_text = f" from {source_quad}" if source_quad else ""
        self.twiss_status_edit.setText(
            f"Loaded latest {self._format_twiss_plane_label(plane)} plane fit{source_text}."
        )

    def _use_multi_screen_result_for_twiss(self):
        if self.particle_view.active:
            self.twiss_mode.setCurrentText("Beam Mismatch")
        workspace = getattr(self, "multi_screen_workspace", None)
        session = getattr(workspace, "session", None)
        reconstruction = getattr(workspace, "reconstruction", None)
        if session is None or reconstruction is None:
            self._warn_twiss("No completed Multi-Screen reconstruction is available.")
            return

        plane_name = "x" if self._selected_twiss_plane() == "xplane" else "y"
        plane_result = getattr(reconstruction, plane_name, None)
        if plane_result is None or not plane_result.valid:
            self._warn_twiss(
                f"Multi-Screen {plane_name.upper()} plane reconstruction is not valid."
            )
            return
        beta = _finite_float_or_none(getattr(plane_result, "beta_m", None))
        alpha = _finite_float_or_none(getattr(plane_result, "alpha", None))
        reference = str(getattr(session.optics, "reference_element", "")).strip()
        if beta is None or alpha is None or not reference:
            self._warn_twiss("Multi-Screen result has incomplete Twiss values or reference element.")
            return

        if self.comboBox_2.findText(reference) < 0:
            self.comboBox_2.addItem(reference)
        self._set_combo_current_text(self.comboBox_2, reference)
        try:
            self._configure_twiss_line_choices(reference)
        except Exception as exc:
            self._warn_twiss(f"Could not configure a model line at {reference}: {exc}")
            return
        self.lineEdit.setText(f"{beta:.8g}")
        self.lineEdit_3.setText(f"{alpha:.8g}")
        self._sync_initial_twiss_gamma()
        emit = _finite_float_or_none(getattr(plane_result, "geometric_emittance_m_rad", None))
        self._import_twiss_measurement(vars(session), "Exit", emit * 1e6 if emit else None)
        self.twiss_initial_source = {
            "kind": "multi_screen_result",
            "beam_width_method": getattr(session, "beam_width_method", None),
            "plane": self._selected_twiss_plane(),
            "source_element": reference,
            "preset": session.preset,
        }
        self.twiss_status_edit.setText(
            f"Loaded Multi-Screen {plane_name.upper()} result at {reference}."
        )
        self._update_twiss_path_status()

    def _parse_positive_int(self, text, field_name):
        try:
            value = int(text)
        except ValueError:
            raise ValueError(f"{field_name} must be an integer.")
        if value <= 0:
            raise ValueError(f"{field_name} must be positive.")
        return value

    def _parse_non_negative_float(self, text, field_name):
        try:
            value = float(text)
        except ValueError:
            raise ValueError(f"{field_name} must be numeric.")
        if value < 0:
            raise ValueError(f"{field_name} must be non-negative.")
        return value

    def _parse_finite_float(self, text, field_name):
        try:
            value = float(text)
        except ValueError:
            raise ValueError(f"{field_name} must be numeric.")
        if not math.isfinite(value):
            raise ValueError(f"{field_name} must be finite.")
        return value

    @staticmethod
    def _set_combo_items(combo, items):
        combo.blockSignals(True)
        combo.clear()
        combo.addItems(items)
        combo.blockSignals(False)

    @staticmethod
    def _set_combo_current_text(combo, value):
        index = combo.findText(value)
        if index >= 0:
            combo.setCurrentIndex(index)
            return True
        return False

    def _emit_presets_by_quad(self):
        grouped = defaultdict(list)
        for preset in self.emit_workflow.presets:
            grouped[preset.quad].append(preset)
        return grouped

    def _find_emit_preset(self, preset_id):
        return get_emit_preset(self.app_context, preset_id)

    def _current_emit_preset(self):
        quad_name = self.comboBox.currentText()
        flag_name = self.comboBox_4.currentText()
        for preset in self.emit_workflow.presets:
            if preset.quad == quad_name and preset.flag == flag_name:
                return preset
        return None

    def _active_emit_preset(self):
        preset_id = self.preset_combo.currentData()
        if preset_id is None:
            return None
        preset = self._find_emit_preset(preset_id)
        if preset is None:
            return None
        if preset.quad != self.comboBox.currentText() or preset.flag != self.comboBox_4.currentText():
            return None
        return preset

    def _adaptive_template_preset(self):
        active = self._active_emit_preset()
        if active is not None:
            return active
        default = self._find_emit_preset(self.emit_workflow.default_preset)
        if default is not None and default.scan.adaptive is not None:
            return default
        return next(
            (preset for preset in self.emit_workflow.presets if preset.scan.adaptive is not None),
            None,
        )

    def _emit_quad_choices(self):
        return [
            element.id
            for element in list_elements(
                self.app_context,
                kind="quad",
                logical_channel="K1",
                control_backend=self.machine_type,
            )
        ]

    def _emit_flag_choices(self):
        return [
            element.id
            for element in list_elements(
                self.app_context,
                kind="flag",
                logical_channel="image",
                control_backend=self.machine_type,
            )
        ]

    def _selected_scan_strategy(self):
        return str(self.scan_strategy_combo.currentData() or "grid")

    @staticmethod
    def _adaptive_config_from_preset(
        preset,
        *,
        initial_points=None,
        k1_min=None,
        k1_max=None,
        max_unique_points=None,
        waist_size_squared_ratio=None,
    ):
        raw = None if preset is None else preset.scan.adaptive
        if raw is None:
            return None
        values = raw.as_dict()
        required = ("k1_min", "k1_max", "initial_points")
        if any(values.get(name) is None for name in required):
            return None
        return AdaptiveScanConfig(
            k1_min=float(values["k1_min"] if k1_min is None else k1_min),
            k1_max=float(values["k1_max"] if k1_max is None else k1_max),
            initial_points=int(
                values["initial_points"] if initial_points is None else initial_points
            ),
            target_points_per_plane=int(values.get("target_points_per_plane", 7)),
            max_unique_points=int(
                values.get("max_unique_points", 16)
                if max_unique_points is None
                else max_unique_points
            ),
            waist_size_squared_ratio=float(
                values.get("waist_size_squared_ratio", 2.0)
                if waist_size_squared_ratio is None
                else waist_size_squared_ratio
            ),
            reuse_tolerance=float(values.get("reuse_tolerance", 0.01)),
            max_retries=int(values.get("max_retries", 2)),
        )

    def _set_adaptive_search_fields_visible(self, visible):
        self.adaptive_search_button.setVisible(visible)

    def _update_adaptive_search_status(self, *_args):
        if self._selected_scan_strategy() not in ADAPTIVE_SCAN_STRATEGIES:
            return
        if self.adaptive_search_min is None or self.adaptive_search_max is None:
            self.scan_strategy_status_label.setText("Set search range")
            return
        details = [f"{self.adaptive_search_min:g} … {self.adaptive_search_max:g}"]
        if self.adaptive_initial_points is not None:
            details.append(f"seed {self.adaptive_initial_points}")
        max_points = self._adaptive_max_points_text
        if self._selected_scan_strategy() in ADAPTIVE_SCAN_STRATEGIES:
            max_points = self.lineEdit_9.text().strip() or max_points
        if max_points:
            details.append(f"max {max_points}")
        self.scan_strategy_status_label.setText(" · ".join(details))

    def _handle_scan_points_text_edited(self, text):
        if self._selected_scan_strategy() in ADAPTIVE_SCAN_STRATEGIES:
            self._adaptive_max_points_text = text
            self._update_adaptive_search_status()

    def _set_adaptive_search_bounds(self, lower, upper, *, mark_modified=False):
        lower = self._parse_finite_float(str(lower), "Adaptive K₁ minimum")
        upper = self._parse_finite_float(str(upper), "Adaptive K₁ maximum")
        if lower >= upper:
            raise ValueError("Adaptive K₁ minimum must be smaller than its maximum.")
        self.adaptive_search_min = lower
        self.adaptive_search_max = upper
        if mark_modified:
            self._mark_emit_preset_modified()
        self._update_adaptive_search_status()

    def _show_adaptive_search_dialog(self):
        if self._selected_scan_strategy() not in ADAPTIVE_SCAN_STRATEGIES:
            return

        dialog = QDialog(self)
        dialog.setWindowTitle("Adaptive Settings")
        dialog.setModal(True)
        layout = QVBoxLayout(dialog)

        form = QGridLayout()
        lower_edit = QLineEdit(dialog)
        upper_edit = QLineEdit(dialog)
        initial_points_spin = QSpinBox(dialog)
        waist_ratio_spin = QDoubleSpinBox(dialog)
        lower_edit.setText(
            "" if self.adaptive_search_min is None else f"{self.adaptive_search_min:g}"
        )
        upper_edit.setText(
            "" if self.adaptive_search_max is None else f"{self.adaptive_search_max:g}"
        )
        preset = self._adaptive_template_preset()
        adaptive = self._adaptive_config_from_preset(preset)
        initial_points_spin.setRange(3, 100)
        initial_points_spin.setValue(
            self.adaptive_initial_points
            if self.adaptive_initial_points is not None
            else adaptive.initial_points
        )
        waist_ratio_spin.setRange(1.01, 10.0)
        waist_ratio_spin.setDecimals(2)
        waist_ratio_spin.setSingleStep(0.1)
        waist_ratio_spin.setValue(
            self.adaptive_waist_size_squared_ratio
            if self.adaptive_waist_size_squared_ratio is not None
            else adaptive.waist_size_squared_ratio
        )
        waist_ratio_spin.setToolTip(
            "Defines each plane's fitting window by the allowed σ² "
            "growth relative to its estimated waist."
        )
        form.addWidget(QLabel("K₁ minimum (m⁻²)", dialog), 0, 0)
        form.addWidget(lower_edit, 0, 1)
        form.addWidget(QLabel("K₁ maximum (m⁻²)", dialog), 1, 0)
        form.addWidget(upper_edit, 1, 1)
        form.addWidget(QLabel("Initial points", dialog), 2, 0)
        form.addWidget(initial_points_spin, 2, 1)
        waist_ratio_label = QLabel("Waist coverage ratio", dialog)
        waist_ratio_label.setToolTip(waist_ratio_spin.toolTip())
        form.addWidget(waist_ratio_label, 3, 0)
        form.addWidget(waist_ratio_spin, 3, 1)
        layout.addLayout(form)

        actions = QHBoxLayout()
        actions.addStretch(1)
        cancel_button = QPushButton("Cancel", dialog)
        apply_button = QPushButton("Apply", dialog)
        actions.addWidget(cancel_button)
        actions.addWidget(apply_button)
        layout.addLayout(actions)

        def apply_settings():
            try:
                lower = self._parse_finite_float(lower_edit.text(), "Adaptive K₁ minimum")
                upper = self._parse_finite_float(upper_edit.text(), "Adaptive K₁ maximum")
                if lower >= upper:
                    raise ValueError("Adaptive K₁ minimum must be smaller than its maximum.")
                seed_from = self._parse_finite_float(self.lineEdit_7.text(), "K₁ start")
                seed_to = self._parse_finite_float(self.lineEdit_8.text(), "K₁ end")
                if not lower <= seed_from < seed_to <= upper:
                    raise ValueError(
                        "Adaptive range must satisfy minimum ≤ start < end ≤ maximum."
                    )
                initial_points = initial_points_spin.value()
                max_points = self._parse_positive_int(
                    self.lineEdit_9.text(), "Max points"
                )
                if max_points < initial_points + 4:
                    raise ValueError(
                        "Max points must be at least Initial points + 4 "
                        "to leave room for refinement and validation."
                    )
                waist_ratio = waist_ratio_spin.value()
                self._adaptive_config_from_preset(
                    preset,
                    initial_points=initial_points,
                    k1_min=lower,
                    k1_max=upper,
                    max_unique_points=max_points,
                    waist_size_squared_ratio=waist_ratio,
                )
            except ValueError as exc:
                QMessageBox.warning(dialog, "Adaptive Settings", str(exc))
                return
            self.adaptive_search_min = lower
            self.adaptive_search_max = upper
            self.adaptive_initial_points = initial_points
            self.adaptive_waist_size_squared_ratio = waist_ratio
            self._adaptive_max_points_text = str(max_points)
            self._mark_emit_preset_modified()
            self._update_adaptive_search_status()
            dialog.accept()

        cancel_button.clicked.connect(dialog.reject)
        apply_button.clicked.connect(apply_settings)
        lower_edit.returnPressed.connect(apply_settings)
        upper_edit.returnPressed.connect(apply_settings)
        dialog.exec_()

    def _handle_scan_strategy_changed(self, _index):
        strategy = self._selected_scan_strategy()
        preset = self._adaptive_template_preset()
        adaptive = self._adaptive_config_from_preset(preset)
        if strategy in ADAPTIVE_SCAN_STRATEGIES and adaptive is None:
            self._set_adaptive_search_fields_visible(False)
            blocked = self.scan_strategy_combo.blockSignals(True)
            self.scan_strategy_combo.setCurrentIndex(
                self.scan_strategy_combo.findData("grid")
            )
            self.scan_strategy_combo.blockSignals(blocked)
            self.scan_strategy_status_label.setText("Adaptive unavailable")
            if not self._applying_emit_preset:
                self._warn("The selected preset has no adaptive scan configuration.")
            return

        if self._last_scan_strategy == "grid":
            self._grid_steps_text = self.lineEdit_9.text()
        else:
            self._adaptive_max_points_text = self.lineEdit_9.text()

        if strategy in ADAPTIVE_SCAN_STRATEGIES:
            self._set_adaptive_search_fields_visible(True)
            if self.adaptive_search_min is None or self.adaptive_search_max is None:
                self._set_adaptive_search_bounds(adaptive.k1_min, adaptive.k1_max)
            if self.adaptive_initial_points is None:
                self.adaptive_initial_points = adaptive.initial_points
            if self.adaptive_waist_size_squared_ratio is None:
                self.adaptive_waist_size_squared_ratio = adaptive.waist_size_squared_ratio
            max_points_text = self._adaptive_max_points_text or str(
                adaptive.max_unique_points
            )
            self.lineEdit_9.setText(max_points_text)
            self.label_13.setText("Max points")
            self._update_adaptive_search_status()
        else:
            self._set_adaptive_search_fields_visible(False)
            self.lineEdit_9.setText(self._grid_steps_text)
            self.label_13.setText("Steps")
            self.scan_strategy_status_label.setText("Grid scan")
        self._last_scan_strategy = strategy

    def _sync_scan_strategy_for_preset(self, preset):
        self._grid_steps_text = (
            str(preset.scan.k1_steps)
            if preset is not None and preset.scan.k1_steps is not None
            else self.lineEdit_9.text()
        )
        adaptive = self._adaptive_config_from_preset(preset)
        self.adaptive_initial_points = adaptive.initial_points if adaptive is not None else None
        self.adaptive_waist_size_squared_ratio = (
            adaptive.waist_size_squared_ratio if adaptive is not None else None
        )
        self._adaptive_max_points_text = (
            str(adaptive.max_unique_points) if adaptive is not None else None
        )
        if self._selected_scan_strategy() in ADAPTIVE_SCAN_STRATEGIES and adaptive is not None:
            self.lineEdit_9.setText(self._adaptive_max_points_text)
        elif self._selected_scan_strategy() == "grid":
            self.lineEdit_9.setText(self._grid_steps_text)
        self._handle_scan_strategy_changed(self.scan_strategy_combo.currentIndex())

    def _resolve_optional_channel(self, element_id, logical_channel):
        try:
            return resolve_channel(
                self.machine_profile,
                element_id,
                logical_channel,
                self.machine_type,
            )
        except MachineProfileError:
            return None

    def _current_flag_pixel_geometry(self, flag_name=None):
        flag_name = flag_name or self.comboBox_4.currentText()
        return resolve_element_image_geometry(
            self.app_context,
            flag_name,
            self.machine_type,
        )

    def _reconfigure_roi(self, flag_name=None):
        flag_name = flag_name or self.comboBox_4.currentText()
        geometry = self._current_flag_pixel_geometry(flag_name)
        runtime_path = self._scan_latest_dir() / "roi" / f"{flag_name}.json"
        if self.roi_control is None:
            self.roi_control = ROIControl(
                image_shape=(geometry.shape[1], geometry.shape[0]),
                runtime_path=runtime_path,
                configured=geometry.default_roi,
            )
            self.roi_control.warningRaised.connect(
                lambda _message: self._refresh_status()
            )
            self.roi_control.roiChanged.connect(self._update_roi_status)
        else:
            self.roi_control.reconfigure(
                image_shape=(geometry.shape[1], geometry.shape[0]),
                runtime_path=runtime_path,
                configured=geometry.default_roi,
            )
        self._update_roi_status()

    def _update_roi_status(self, *_args):
        if self.roi_status_label is None or self.roi_control is None:
            return
        roi = self.roi_control.roi()
        text = f"ROI: {roi.width} × {roi.height} px" if self.roi_control.use_roi.isChecked() else "ROI: Off"
        self.roi_status_label.setText(text)

    def _show_beam_image_display_dialog(self):
        if self.beam_image_display_dialog is None:
            dialog = QDialog(self)
            dialog.setWindowTitle("PRF Image Display")
            dialog.setMinimumWidth(300)
            layout = QVBoxLayout(dialog)

            settings = QGridLayout()
            settings.setHorizontalSpacing(10)
            settings.setVerticalSpacing(10)
            colormap_label = QLabel("Colormap", dialog)
            colormap_label.setProperty("role", "field")
            self.beam_image_colormap_combo = QComboBox(dialog)
            self.beam_image_colormap_combo.addItems(BEAM_IMAGE_COLORMAPS)
            self.beam_image_colormap_combo.setCurrentText(self.beam_image_colormap)
            self.beam_image_colormap_combo.currentTextChanged.connect(
                self._set_beam_image_colormap
            )
            settings.addWidget(colormap_label, 0, 0)
            settings.addWidget(self.beam_image_colormap_combo, 0, 1)
            self.beam_image_vmin_edit = QLineEdit(dialog)
            self.beam_image_vmax_edit = QLineEdit(dialog)
            for row, label, edit, value in (
                (1, "vmin", self.beam_image_vmin_edit, self.beam_image_vmin),
                (2, "vmax", self.beam_image_vmax_edit, self.beam_image_vmax),
            ):
                edit.setPlaceholderText("Auto")
                edit.setText("" if value is None else f"{value:g}")
                edit.textChanged.connect(lambda _text: self._set_beam_image_limits(refit=False))
                edit.editingFinished.connect(self._set_beam_image_limits)
                settings.addWidget(QLabel(label, dialog), row, 0)
                settings.addWidget(edit, row, 1)
            settings.setColumnStretch(1, 1)
            layout.addLayout(settings)

            self.beam_image_log_checkbox = QCheckBox("Log intensity", dialog)
            self.beam_image_log_checkbox.setChecked(self.beam_image_logarithmic)
            self.beam_image_log_checkbox.setToolTip(
                "Use logarithmic image colors without changing profile analysis."
            )
            self.beam_image_log_checkbox.toggled.connect(
                self._set_beam_image_logarithmic
            )
            layout.addWidget(self.beam_image_log_checkbox)

            self.beam_image_colorbar_checkbox = QCheckBox("Show colorbar", dialog)
            self.beam_image_colorbar_checkbox.setChecked(
                self.beam_image_show_colorbar
            )
            self.beam_image_colorbar_checkbox.setToolTip(
                "Show the current image intensity scale beside the PRF image."
            )
            self.beam_image_colorbar_checkbox.toggled.connect(
                self._set_beam_image_colorbar_visible
            )
            layout.addWidget(self.beam_image_colorbar_checkbox)

            close_button = QPushButton("Close", dialog)
            close_button.setProperty("compact", True)
            close_button.clicked.connect(dialog.hide)
            layout.addWidget(close_button)
            dialog.setStyleSheet(build_emit_measure_theme(self._palette()))
            self.beam_image_display_dialog = dialog

        self.beam_image_display_dialog.show()
        self.beam_image_display_dialog.raise_()
        self.beam_image_display_dialog.activateWindow()

    def _set_beam_image_colormap(self, colormap):
        self.beam_image_colormap = colormap
        self._redraw_latest_beam_image()
        self._refresh_emit_background_preview()

    def _set_beam_image_logarithmic(self, checked):
        self.beam_image_logarithmic = bool(checked)
        self._redraw_latest_beam_image()

    def _set_beam_image_colorbar_visible(self, checked):
        self.beam_image_show_colorbar = bool(checked)
        self._redraw_latest_beam_image()

    def _set_beam_image_limits(self, *, refit=True):
        try:
            values = [float(edit.text()) if edit.text().strip() else None
                      for edit in (self.beam_image_vmin_edit, self.beam_image_vmax_edit)]
            if any(value is not None and not math.isfinite(value) for value in values):
                raise ValueError("vmin and vmax must be finite")
            if all(value is not None for value in values) and values[0] >= values[1]:
                raise ValueError("vmin must be below vmax")
            if self.fit_intensity_checkbox.isChecked() and values[0] is None:
                raise ValueError("set vmin before using it for fit")
        except ValueError as exc:
            if refit:
                self._warn(f"Invalid image range: {exc}")
            return
        self.beam_image_vmin, self.beam_image_vmax = values
        self._redraw_latest_beam_image()
        if refit and self.fit_intensity_checkbox.isChecked() and self._beam_image_auto_refresh_ready:
            self._schedule_beam_image_refresh()

    def _fit_intensity_changed(self, checked):
        if checked and self.beam_image_vmin is None:
            self.fit_intensity_checkbox.blockSignals(True)
            self.fit_intensity_checkbox.setChecked(False)
            self.fit_intensity_checkbox.blockSignals(False)
            self._warn("Set vmin in Display before using it for fit.")
            return
        if self._beam_image_auto_refresh_ready:
            self._schedule_beam_image_refresh()

    def _show_roi_dialog(self):
        if self.roi_control is None:
            self._reconfigure_roi()
        if self.roi_dialog is None:
            self.roi_dialog = QDialog(self)
            self.roi_dialog.setMinimumWidth(340)
            layout = QVBoxLayout(self.roi_dialog)
            layout.addWidget(self.roi_control)
            close_button = QPushButton("Close", self.roi_dialog)
            close_button.setProperty("compact", True)
            close_button.clicked.connect(self.roi_dialog.hide)
            layout.addWidget(close_button)
            self.roi_dialog.setStyleSheet(
                build_emit_measure_theme(self._palette())
            )
        self.roi_dialog.setWindowTitle(
            f"Software ROI — {self.comboBox_4.currentText()}"
        )
        self.roi_dialog.show()
        self.roi_dialog.raise_()
        self.roi_dialog.activateWindow()

    def _current_flag_image_extent(self, flag_name=None):
        return _image_extent_from_geometry(self._current_flag_pixel_geometry(flag_name))

    def _twiss_from_choices(self):
        if self.emit_workflow.twiss_quads:
            return [
                element_id
                for element_id in self.emit_workflow.twiss_quads
                if self._twiss_element_is_available(element_id)
            ]

        return [
            element_id
            for element_id in self._emit_quad_choices()
            if self._twiss_element_is_available(element_id)
        ]

    def _twiss_element_is_available(self, element_id):
        return True

    def _twiss_to_choices(self):
        return self._emit_flag_choices() or self._twiss_from_choices()

    def _configure_twiss_line_choices(self, source_element):
        current_line = self.twiss_line_combo.currentData()
        backend = build_model_backend(self.app_context)
        line_names = [line.name for line in backend.get_element_model_lines(source_element)]
        preferred_line = str(self.app_context.model_backend.config.get("line_name", ""))
        self.twiss_line_combo.blockSignals(True)
        self.twiss_line_combo.clear()
        for line_name in line_names:
            self.twiss_line_combo.addItem(line_name, line_name)
        selected_line = current_line if current_line in line_names else preferred_line
        selected_index = self.twiss_line_combo.findData(selected_line)
        if selected_index < 0 and self.twiss_line_combo.count():
            selected_index = 0
        self.twiss_line_combo.setCurrentIndex(selected_index)
        self.twiss_line_combo.blockSignals(False)

    def _configure_machine_profile(self):
        self._set_combo_items(self.comboBox, self._emit_quad_choices())
        self._set_combo_items(self.comboBox_4, self._emit_flag_choices())
        self.preset_combo.blockSignals(True)
        self.preset_combo.clear()
        self.preset_combo.addItem("Custom", None)
        for preset in self.emit_workflow.presets:
            self.preset_combo.addItem(f"{preset.flag}  ·  {preset.quad}", preset.id)
        self.preset_combo.blockSignals(False)

        twiss_from_quads = self._twiss_from_choices()
        twiss_to_quads = self._twiss_to_choices()
        self._set_combo_items(self.comboBox_2, twiss_from_quads)
        self._set_combo_items(self.comboBox_3, twiss_to_quads)

        default_preset = self._find_emit_preset(self.emit_workflow.default_preset)
        self._apply_emit_preset(default_preset)
        self._update_twiss_path_status()

    def _apply_emit_preset(self, preset):
        if preset is None:
            return
        self._applying_emit_preset = True
        try:
            self.preset_combo.blockSignals(True)
            preset_index = self.preset_combo.findData(preset.id)
            if preset_index >= 0:
                self.preset_combo.setCurrentIndex(preset_index)
            self.preset_combo.blockSignals(False)

            self.comboBox.blockSignals(True)
            self._set_combo_current_text(self.comboBox, preset.quad)
            self.comboBox.blockSignals(False)
            self.comboBox_4.blockSignals(True)
            self._set_combo_current_text(self.comboBox_4, preset.flag)
            self.comboBox_4.blockSignals(False)
            self._set_combo_current_text(self.comboBox_2, preset.quad)
            self._set_combo_current_text(self.comboBox_3, preset.flag)
            self._configure_twiss_line_choices(preset.quad)
            self._sync_emit_preset_defaults()
            self._sync_scan_strategy_for_preset(preset)
            self.preset_modified_label.setText("")
        finally:
            self._applying_emit_preset = False
        self._sync_psf_controls()
        self._draw_beam_image_placeholder()
        self._sync_emit_background_for_flag()
        if self._beam_image_auto_refresh_ready:
            self._schedule_beam_image_refresh()

    def _handle_preset_selected(self, index):
        if self._applying_emit_preset or index < 0:
            return
        preset_id = self.preset_combo.itemData(index)
        if preset_id is None:
            return
        self._apply_emit_preset(self._find_emit_preset(preset_id))

    def _mark_emit_preset_modified(self, *_args):
        if not self._applying_emit_preset:
            self.preset_modified_label.setText("Modified")

    def _mark_emit_pair_custom(self):
        self.preset_combo.blockSignals(True)
        custom_index = self.preset_combo.findData(None)
        self.preset_combo.setCurrentIndex(custom_index)
        self.preset_combo.blockSignals(False)
        self.preset_modified_label.setText("Custom")
        self.k1_range_mode_label.setText(
            "K₁: Absolute setpoints (m⁻²) · Custom selection"
        )

    def _sync_emit_preset_defaults(self):
        preset = self._current_emit_preset()
        if preset is None:
            return
        if preset.energy_mev is not None:
            self.lineEdit_2.setText(str(preset.energy_mev))
        scan = preset.scan
        mode_text = (
            "Relative to initial setpoint"
            if scan.mode == "relative"
            else "Absolute setpoints"
        )
        unit_suffix = f" ({_display_k1_unit(scan.unit)})" if scan.unit else ""
        self.k1_range_mode_label.setText(
            f"K₁: {mode_text}{unit_suffix} · Adaptive inherits this setting"
        )
        if scan.k1_from is not None:
            self.lineEdit_7.setText(str(scan.k1_from))
        if scan.k1_end is not None:
            self.lineEdit_8.setText(str(scan.k1_end))
        if scan.k1_steps is not None and self._selected_scan_strategy() == "grid":
            self.lineEdit_9.setText(str(scan.k1_steps))
        if scan.samples is not None:
            self.lineEdit_10.setText(str(scan.samples))
        if scan.settle_time is not None:
            self.lineEdit_24.setText(str(scan.settle_time))
        if scan.sample_interval is not None and self.sample_interval_edit is not None:
            self.sample_interval_edit.setText(str(scan.sample_interval))
        adaptive = self._adaptive_config_from_preset(preset)
        if adaptive is not None:
            self._set_adaptive_search_bounds(adaptive.k1_min, adaptive.k1_max)
        self.custom_k1_mode = scan.mode or "absolute"
        self.custom_k1_unit = scan.unit or "1/m^2"

    def _handle_emit_flag_changed(self, index):
        self._reconfigure_roi()
        self._sync_psf_controls()
        del index
        if self._applying_emit_preset:
            return
        self._mark_emit_pair_custom()
        self._draw_beam_image_placeholder()
        self._sync_emit_background_for_flag()
        if self._beam_image_auto_refresh_ready:
            self._schedule_beam_image_refresh()

    def updateComboBox4(self, index):
        del index
        if self._applying_emit_preset:
            return
        self._mark_emit_pair_custom()
        self._refresh_psf()
        self._draw_beam_image_placeholder()
        self._sync_emit_background_for_flag()
        if self._beam_image_auto_refresh_ready:
            self._schedule_beam_image_refresh()


    def _beam_size_source(self):
        return self.beam_size_source_combo.currentData() or LOCAL_FIT

    def _beam_size_source_changed(self, _index):
        self._set_beam_size_source_labels(self._beam_size_source())
        self._sync_psf_controls()

    def _set_beam_size_source_labels(self, source):
        for key, label in (
            (LOCAL_FIT, self.beam_fit_flag_label),
            (PUBLISHED_SIZE, self.beam_size_pv_source_label),
        ):
            suffix = " · Scan input" if source == key else ""
            label.setText(BEAM_SIZE_SOURCE_LABELS[key] + suffix)

    def _beam_width_method(self):
        return self.beam_width_method_combo.currentData() or "Gaussian fit"

    def _beam_width_method_changed(self, _index):
        self._sync_psf_controls()
        windowed = self._beam_width_method() in WINDOWED_RMS
        if windowed:
            self.fit_intensity_checkbox.setChecked(False)
        self.fit_intensity_checkbox.setEnabled(not windowed and not self._scan_is_running())
        self._draw_beam_image_placeholder()
        if self._beam_image_auto_refresh_ready:
            self._schedule_beam_image_refresh()

    def _show_optimization(self):
        from half_linac.src.apps.emit_measure.optimization_gui import OptimizationDialog
        if self.optimization_dialog is None:
            self.optimization_dialog = OptimizationDialog(self)
        self.optimization_dialog.refresh_note()
        self.optimization_dialog.show()
        self.optimization_dialog.raise_()
        self.optimization_dialog.activateWindow()

    def optimization_parameters(self, variables=(), *, defer_io=False):
        """Freeze the current measurement without changing ordinary scan settings."""
        from half_linac.src.apps.emit_measure.optimization import VerifiedQuadRestore
        if self.machine_profile.machine.id != "half" or self.machine_type != "real":
            raise ValueError("Emittance optimization requires HALF real channels.")
        require_workflow_write_allowed(self.app_context, "emit_measure", "Emittance optimization")
        if self.beam_image_background_checkbox.isChecked() and not self._background_reference_is_usable():
            raise ValueError("Selected screen background is not usable; correct it before optimization.")
        para = self.get_setting(show_warning=False)
        if para is None:
            raise ValueError("Invalid main-window measurement settings; check the scan range, sampling and model path.")
        para.beam_size_source = LOCAL_FIT
        if not math.isfinite(para.EnergyMeV) or para.EnergyMeV <= 0:
            raise ValueError("Measurement energy must be finite and positive.")
        for variable in variables:
            element = self.machine_profile.get_element(variable.element_id)
            # Profile order groups the device catalog by kind; it is not a
            # longitudinal coordinate (HALF solenoids follow all quads there).
            # Upstream solenoids are selected by the operator. The measurement
            # quad-to-screen path is independently validated by get_setting().
            if element.kind != "solenoid":
                raise ValueError(f"{element.id}: select a solenoid as an optimization variable.")
        para.roi = deepcopy(para.roi)
        if para.background_image is not None:
            para.background_image = np.array(para.background_image, copy=True)
        para.recal = False
        para.scan_metadata = self._scan_metadata_from_paras(para)
        para.defer_measurement_prepare = True
        if not defer_io:
            from half_linac.src.apps.emit_measure.measurement_service import prepare_measurement
            # Preserve the public legacy preparation behavior for existing callers.
            self._prepare_emit_model_snapshot(para)
            prepare_measurement(para, model_prepared=True)
        return para

    def get_setting(self, *, show_warning=True):
        try:
            para = structData()
            para.beam_size_source = self._beam_size_source()
            para.beam_width_method = self._beam_width_method()
            para.fit_vmin = self.beam_image_vmin if self.fit_intensity_checkbox.isChecked() else None
            # get scan parameters
            para.quad_name = self.comboBox.currentText()
            para.flag_name = self.comboBox_4.currentText()
            preset = self._active_emit_preset()
            para.quadPV = resolve_write_target(
                self.machine_profile,
                para.quad_name,
                quantity="K1",
                mode=self.machine_type,
            ).pv_name
            para.flagImagePV = resolve_channel(self.machine_profile, para.flag_name, "image", self.machine_type)
            para.flagSigxPV = self._resolve_optional_channel(para.flag_name, "sigx")
            para.flagSigyPV = self._resolve_optional_channel(para.flag_name, "sigy")
            para.flagExposurePV = self._resolve_optional_channel(
                para.flag_name,
                "exposure_time",
            )
            geometry = self._current_flag_pixel_geometry(para.flag_name)
            para.flag_pixel_shape = geometry.shape
            para.flag_image_extent = _image_extent_from_geometry(geometry)
            para.flag_image_flip_y = geometry.flip_y
            para.roi = self.roi_control.active_roi()
            para.background_image = None
            para.background_status = "Off"
            para.background_image_path = None
            if self.beam_image_background_checkbox.isChecked():
                if not self._background_reference_is_usable():
                    blocked = self.beam_image_background_checkbox.blockSignals(True)
                    self.beam_image_background_checkbox.setChecked(False)
                    self.beam_image_background_checkbox.blockSignals(blocked)
                    self._update_emit_background_status()
                else:
                    para.background_image = self.background_image
                    para.background_status = "Applied"
                    para.background_image_path = self.background_image_path
            selected_line = build_model_backend(self.app_context).get_measurement_model_line(
                para.quad_name,
                para.flag_name,
            )
            model_backend = build_model_backend(
                self.app_context,
                line_name=selected_line.name,
            )
            model_path = model_backend.get_line_elements(
                para.quad_name,
                para.flag_name,
            )
            if not model_path or str(model_path[0]["NAME"]) != para.quad_name:
                raise ValueError(
                    f"Select a flag downstream of {para.quad_name}; "
                    f"{para.flag_name} is upstream."
                )
            para.model_line = model_backend.line_name
            para.app_context = self.app_context

            para.k1_from  = float(self.lineEdit_7.text())
            para.k1_end   = float(self.lineEdit_8.text())
            para.k1_mode = (
                preset.scan.mode if preset is not None else self.custom_k1_mode
            ) or "absolute"
            para.k1_unit = (
                preset.scan.unit if preset is not None else self.custom_k1_unit
            ) or "1/m^2"
            para.scan_strategy = self._selected_scan_strategy()
            steps_name = (
                "Max points"
                if para.scan_strategy in ADAPTIVE_SCAN_STRATEGIES
                else "K₁ steps"
            )
            para.k1_steps = self._parse_positive_int(self.lineEdit_9.text(), steps_name)
            para.adaptive_config = None
            if para.scan_strategy in ADAPTIVE_SCAN_STRATEGIES:
                search_min = self.adaptive_search_min
                search_max = self.adaptive_search_max
                if search_min is None or search_max is None:
                    raise ValueError("Set the adaptive K₁ search range before scanning.")
                initial_points = self.adaptive_initial_points
                waist_ratio = self.adaptive_waist_size_squared_ratio
                if initial_points is None or waist_ratio is None:
                    raise ValueError("Open Adaptive Settings and apply the scan settings.")
                if para.k1_steps < initial_points + 4:
                    raise ValueError(
                        "Max points must be at least Initial points + 4 "
                        "to leave room for refinement and validation."
                    )
                adaptive_template = self._adaptive_template_preset()
                para.adaptive_config = self._adaptive_config_from_preset(
                    adaptive_template,
                    initial_points=initial_points,
                    k1_min=search_min,
                    k1_max=search_max,
                    max_unique_points=para.k1_steps,
                    waist_size_squared_ratio=waist_ratio,
                )
                if para.adaptive_config is None:
                    raise ValueError("No usable adaptive scan configuration is available.")
                preset_adaptive = self._adaptive_config_from_preset(preset)
                para.adaptive_preset_k1_min = (
                    preset_adaptive.k1_min if preset_adaptive is not None else None
                )
                para.adaptive_preset_k1_max = (
                    preset_adaptive.k1_max if preset_adaptive is not None else None
                )
                if not (
                    para.adaptive_config.k1_min
                    <= para.k1_from
                    < para.k1_end
                    <= para.adaptive_config.k1_max
                ):
                    raise ValueError(
                        "Adaptive range must satisfy minimum ≤ start < end ≤ maximum "
                        f"([{para.adaptive_config.k1_min:g}, "
                        f"{para.adaptive_config.k1_max:g}])."
                    )
                seed_values(para.k1_from, para.k1_end, para.adaptive_config)
            para.samples  = self._parse_positive_int(self.lineEdit_10.text(), "Samples per step")
            para.EnergyMeV = float(self.lineEdit_2.text())
            para.settle_time = self._parse_non_negative_float(self.lineEdit_24.text(), "Settle time")
            para.sample_interval = self._parse_non_negative_float(
                self.sample_interval_edit.text(),
                "Sample interval",
            )
            if para.EnergyMeV <= 0:
                raise ValueError("Energy must be positive.")
            return para
        except (MachineProfileError, ValueError) as exc:
            if show_warning:
                self._warn(str(exc))
            return None

    def refresh_current_beam_image_fit(self, paras=None, *, show_warning=True):
        if getattr(self, "_closing", False) or getattr(self, "_optimization_locked", False):
            return False
        if paras is None:
            paras = self.get_setting(show_warning=show_warning)
            if paras is None:
                return False
        read_sizes = partial(
            _read_optional_size_pvs,
            use_monitor=getattr(paras, "beam_size_source", LOCAL_FIT) != PUBLISHED_SIZE,
        )
        sample = read_scan_sample(paras, read_image_fit=_read_flag_image_fit, read_sizes=read_sizes)
        self._display_beam_sample(sample)
        error = scan_sample_error(
            sample, check_image_quality=paras.scan_strategy == "adaptive_quality",
            format_status=_display_fit_status,
        )
        if error is not None and show_warning:
            self._warn(error)
        return error is None

    def _auto_refresh_beam_image_fit(self):
        if (self.tabWidget.currentWidget() is not self.X_Plane
                or self.scan_views.currentWidget() is not self.scan_view):
            return
        if not self._beam_image_auto_refresh_ready:
            return
        if self._scan_is_running():
            return
        if not hasattr(self, "beam_image_auto_refresh_checkbox"):
            return
        if not self.beam_image_auto_refresh_checkbox.isChecked():
            return
        self.refresh_current_beam_image_fit(show_warning=False)

    def _update_beam_image_auto_refresh(self, *args):
        del args
        if not hasattr(self, "beam_image_auto_refresh_checkbox"):
            return
        if self.beam_image_auto_refresh_checkbox.isChecked():
            if not self.beam_image_timer.isActive():
                self.beam_image_timer.start()
        else:
            self.beam_image_timer.stop()

    def _beam_image_auto_refresh_toggled(self, checked):
        self._update_beam_image_auto_refresh()
        if checked:
            self._auto_refresh_beam_image_fit()

    def _schedule_beam_image_refresh(self):
        QTimer.singleShot(250, self._auto_refresh_beam_image_fit)

    def _show_background_dialog(self):
        if self.background_dialog is None:
            dialog = QDialog(self)
            dialog.setWindowTitle("Background Reference")
            dialog.setModal(True)
            dialog.resize(720, 620)
            layout = QVBoxLayout(dialog)
            note = QLabel(
                "Remove the beam before sampling. The reference is shared with Beam Monitor "
                "and is valid only for the same PRF, image size and exposure.",
                dialog,
            )
            note.setWordWrap(True)
            layout.addWidget(note)

            self.background_preview = MplWidget(dialog)
            self.background_preview.setMinimumHeight(300)
            layout.addWidget(self.background_preview, 1)

            form = QGridLayout()
            self.background_samples_spin = QSpinBox(dialog)
            self.background_samples_spin.setRange(1, 100)
            self.background_samples_spin.setValue(
                int(self.beam_monitor_config.get("background_sample_count", 5))
            )
            self.background_interval_spin = QDoubleSpinBox(dialog)
            self.background_interval_spin.setRange(0.0, 60.0)
            self.background_interval_spin.setDecimals(2)
            self.background_interval_spin.setSuffix(" s")
            self.background_interval_spin.setValue(
                float(self.beam_monitor_config.get("background_sample_interval_s", 1.0))
            )
            form.addWidget(QLabel("Samples", dialog), 0, 0)
            form.addWidget(self.background_samples_spin, 0, 1)
            form.addWidget(QLabel("Interval", dialog), 0, 2)
            form.addWidget(self.background_interval_spin, 0, 3)
            form.setColumnStretch(1, 1)
            form.setColumnStretch(3, 1)
            layout.addLayout(form)

            self.background_dialog_status_label = QLabel("", dialog)
            self.background_dialog_status_label.setWordWrap(True)
            self.background_dialog_status_label.setProperty("role", "field")
            layout.addWidget(self.background_dialog_status_label)
            layout.addWidget(self.beam_image_background_checkbox)
            self.beam_image_background_checkbox.show()

            buttons = QHBoxLayout()
            self.background_sample_button = QPushButton("Sample Background", dialog)
            load_latest_button = QPushButton("Load Latest", dialog)
            load_file_button = QPushButton("Load File", dialog)
            save_as_button = QPushButton("Save As", dialog)
            close_button = QPushButton("Close", dialog)
            for button in (
                self.background_sample_button,
                load_latest_button,
                load_file_button,
                save_as_button,
                close_button,
            ):
                button.setProperty("compact", True)
            self.background_sample_button.clicked.connect(self._sample_background)
            load_latest_button.clicked.connect(
                lambda: self._load_latest_emit_background(silent=False)
            )
            load_file_button.clicked.connect(self._load_emit_background_file)
            save_as_button.clicked.connect(self._save_emit_background_as)
            close_button.clicked.connect(dialog.hide)
            buttons.addWidget(self.background_sample_button)
            buttons.addWidget(load_latest_button)
            buttons.addWidget(load_file_button)
            buttons.addWidget(save_as_button)
            buttons.addStretch(1)
            buttons.addWidget(close_button)
            layout.addLayout(buttons)
            self.background_dialog = dialog

        self.background_dialog.setWindowTitle(
            f"Background Reference — {self.comboBox_4.currentText()}"
        )
        self._update_emit_background_status()
        self._refresh_emit_background_preview()
        self.background_dialog.show()
        self.background_dialog.raise_()
        self.background_dialog.activateWindow()

    def _sync_emit_background_for_flag(self):
        self._clear_emit_background_reference()
        self._load_latest_emit_background(silent=True)
        if self.background_dialog is not None:
            self.background_dialog.setWindowTitle(
                f"Background Reference — {self.comboBox_4.currentText()}"
            )

    def _validate_emit_background_metadata(self, metadata, flag_name):
        expected = {
            "machine_id": self.machine_profile.machine.id,
            "control_backend": self.machine_type,
            "flag_id": flag_name,
        }
        for key, expected_value in expected.items():
            actual = metadata.get(key)
            if actual is not None and str(actual) != str(expected_value):
                raise BackgroundStoreError(
                    f"Background {key} {actual!r} does not match current {expected_value!r}."
                )

    def _emit_background_exposure_mismatch(self):
        if not self.background_metadata or not self.background_flag_id:
            return False
        exposure_pv = self._resolve_optional_channel(
            self.background_flag_id,
            "exposure_time",
        )
        current = _read_optional_scalar_pv(exposure_pv)
        saved = _finite_float_or_none(self.background_metadata.get("exposure_s"))
        return (
            current is not None
            and saved is not None
            and not math.isclose(current, saved, rel_tol=1e-6, abs_tol=1e-9)
        )

    def _background_reference_is_usable(self):
        return (
            self.background_image is not None
            and self.background_flag_id == self.comboBox_4.currentText()
            and not self._emit_background_exposure_mismatch()
        )

    def _set_emit_background_reference(self, image, metadata, image_path, *, warn=True):
        flag_name = self.comboBox_4.currentText()
        self._validate_emit_background_metadata(metadata, flag_name)
        self.background_image = np.asarray(image, dtype=float)
        self.background_metadata = dict(metadata)
        self.background_image_path = Path(image_path) if image_path is not None else None
        self.background_flag_id = flag_name
        if self._emit_background_exposure_mismatch():
            blocked = self.beam_image_background_checkbox.blockSignals(True)
            self.beam_image_background_checkbox.setChecked(False)
            self.beam_image_background_checkbox.blockSignals(blocked)
            if warn:
                self._warn(
                    "Loaded background exposure differs from the current camera exposure; "
                    "background subtraction remains disabled."
                )
        self._update_emit_background_status()
        self._refresh_emit_background_preview()

    def _clear_emit_background_reference(self):
        self.background_image = None
        self.background_metadata = {}
        self.background_image_path = None
        self.background_flag_id = None
        blocked = self.beam_image_background_checkbox.blockSignals(True)
        self.beam_image_background_checkbox.setChecked(False)
        self.beam_image_background_checkbox.blockSignals(blocked)
        self._update_emit_background_status()
        self._refresh_emit_background_preview()

    def _update_emit_background_status(self):
        if self.background_image is None:
            text = "Off"
        else:
            sample_count = self.background_metadata.get("sample_count")
            sample_text = f" · {sample_count} frames" if sample_count else ""
            mismatch = " · exposure mismatch" if self._emit_background_exposure_mismatch() else ""
            applied = " · applied" if self.beam_image_background_checkbox.isChecked() else " · not applied"
            text = f"{self.background_flag_id}{sample_text}{mismatch}{applied}"
        self.beam_background_status_label.setText(text)
        if self.background_dialog is not None:
            self.background_dialog_status_label.setText(f"Background: {text}")

    def _refresh_emit_background_preview(self):
        if self.background_preview is None:
            return
        palette = self._palette()
        axes = self.background_preview.axes
        axes.clear()
        self.background_preview.fig.patch.set_facecolor(palette["plot_card_bg"])
        axes.set_facecolor(palette["plot_bg"])
        axes.tick_params(colors=palette["plot_text"], which="both", labelsize=8)
        for spine in axes.spines.values():
            spine.set_edgecolor(palette["plot_spine"])
        if self.background_image is None:
            axes.text(
                0.5,
                0.5,
                "No background loaded",
                ha="center",
                va="center",
                color=palette["muted_fg"],
                transform=axes.transAxes,
            )
            axes.set_xticks([])
            axes.set_yticks([])
        else:
            display_background = self.background_image
            geometry = self._current_flag_pixel_geometry(self.background_flag_id)
            if geometry.flip_y:
                display_background = np.flipud(display_background)
            axes.imshow(
                display_background,
                cmap=self.beam_image_colormap,
                origin="lower",
                aspect="auto",
            )
            axes.set_title(
                f"{self.background_flag_id} background",
                color=palette["plot_text"],
                fontsize=10,
                loc="left",
            )
            axes.set_xlabel("x pixel", color=palette["plot_text"])
            axes.set_ylabel("y pixel", color=palette["plot_text"])
        self.background_preview.canvas.draw_idle()

    def _load_latest_emit_background(self, *, silent=False):
        flag_name = self.comboBox_4.currentText()
        if not flag_name:
            return False
        geometry = self._current_flag_pixel_geometry(flag_name)
        paths = resolve_beam_background_paths(self.app_context, flag_name)
        image_path = paths["background_image_path"]
        if not image_path.is_file():
            if not silent:
                self._warn(f"No saved background is available for {flag_name}.")
            return False
        try:
            image, metadata = load_background(
                image_path,
                paths["background_metadata_path"],
                expected_shape=(geometry.shape[1], geometry.shape[0]),
            )
            self._set_emit_background_reference(
                image,
                metadata,
                image_path,
                warn=not silent,
            )
        except (BackgroundStoreError, MachineProfileError, OSError, ValueError) as exc:
            if not silent:
                self._warn(f"Could not load background: {exc}")
            else:
                print(f"Could not auto-load background for {flag_name}: {exc}")
            return False
        return True

    def _choose_emit_background_file(self, *, save):
        paths = resolve_beam_background_paths(
            self.app_context,
            self.comboBox_4.currentText(),
        )
        dialog = QFileDialog(self.background_dialog or self)
        dialog.setOption(QFileDialog.DontUseNativeDialog, True)
        dialog.setNameFilter("NumPy files (*.npy)")
        if save:
            paths["runs_dir"].mkdir(parents=True, exist_ok=True)
            timestamp = datetime.now().astimezone().strftime("%Y%m%d_%H%M%S")
            dialog.setWindowTitle("Save PRF Background")
            dialog.setAcceptMode(QFileDialog.AcceptSave)
            dialog.setDefaultSuffix("npy")
            dialog.setDirectory(str(paths["runs_dir"]))
            dialog.selectFile(
                f"{self.comboBox_4.currentText()}_background_{timestamp}.npy"
            )
        else:
            dialog.setWindowTitle("Load PRF Background")
            dialog.setFileMode(QFileDialog.ExistingFile)
            initial = paths["background_image_path"]
            dialog.setDirectory(
                str(initial.parent if initial.parent.is_dir() else paths["latest_dir"])
            )
        if dialog.exec_() != QDialog.Accepted:
            return None
        selected = dialog.selectedFiles()
        return Path(selected[0]) if selected else None

    def _load_emit_background_file(self):
        image_path = self._choose_emit_background_file(save=False)
        if image_path is None:
            return
        geometry = self._current_flag_pixel_geometry()
        try:
            image, metadata = load_background(
                image_path,
                image_path.with_suffix(".json"),
                expected_shape=(geometry.shape[1], geometry.shape[0]),
            )
            self._set_emit_background_reference(image, metadata, image_path)
        except (BackgroundStoreError, MachineProfileError, OSError, ValueError) as exc:
            self._warn(f"Could not load background: {exc}")

    def _save_emit_background_as(self):
        if self.background_image is None:
            self._warn("No background is available to save.")
            return
        image_path = self._choose_emit_background_file(save=True)
        if image_path is None:
            return
        metadata = dict(self.background_metadata)
        metadata.update({
            "source": "emit_measure_save_as",
            "created_at": datetime.now().astimezone().isoformat(timespec="seconds"),
        })
        try:
            save_background(
                self.background_image,
                image_path,
                image_path.with_suffix(".json"),
                metadata,
            )
        except (BackgroundStoreError, OSError, ValueError) as exc:
            self._warn(f"Could not save background: {exc}")

    def _set_background_application(self, checked):
        if checked and not self._background_reference_is_usable():
            blocked = self.beam_image_background_checkbox.blockSignals(True)
            self.beam_image_background_checkbox.setChecked(False)
            self.beam_image_background_checkbox.blockSignals(blocked)
            self._warn(
                "Load or sample a matching background before enabling subtraction."
            )
            self._update_emit_background_status()
            return
        self._update_emit_background_status()
        self.refresh_current_beam_image_fit(show_warning=False)

    def _sample_background(self):
        if self._scan_is_running():
            self._warn("Stop the emittance scan before sampling a background.")
            return
        if QMessageBox.question(
            self,
            "Sample PRF Background",
            "Confirm that the beam is absent. Sample and replace the saved background now?",
            QMessageBox.Yes | QMessageBox.Cancel,
            QMessageBox.Cancel,
        ) != QMessageBox.Yes:
            return

        flag_name = self.comboBox_4.currentText()
        try:
            image_pv = resolve_channel(self.machine_profile, flag_name, "image", self.machine_type)
            exposure_pv = self._resolve_optional_channel(flag_name, "exposure_time")
            pixel_shape = self._current_flag_pixel_geometry(flag_name).shape
        except (MachineProfileError, ValueError) as exc:
            self._warn(str(exc))
            return

        count = self.background_samples_spin.value()
        interval_s = self.background_interval_spin.value()
        expected_shape = (pixel_shape[1], pixel_shape[0])
        timer_was_active = self.beam_image_timer.isActive()
        self.beam_image_timer.stop()
        self.background_sample_button.setEnabled(False)
        self.background_dialog_status_label.setText(f"Sampling {count} frames from {flag_name}…")
        QApplication.processEvents()
        images = []
        try:
            for index in range(count):
                if index > 0 and interval_s > 0:
                    deadline = time.monotonic() + interval_s
                    while time.monotonic() < deadline:
                        QApplication.processEvents()
                        time.sleep(min(0.05, max(0.0, deadline - time.monotonic())))
                raw = epics.caget(image_pv)
                if raw is None:
                    raise BackgroundStoreError(f"{image_pv} returned no image data.")
                image = np.asarray(raw, dtype=float).reshape(expected_shape)
                if not np.all(np.isfinite(image)):
                    raise BackgroundStoreError("Sampled background contains non-finite values.")
                images.append(image)

            background = np.mean(images, axis=0)
            paths = resolve_beam_background_paths(self.app_context, flag_name)
            metadata = {
                "machine_id": self.machine_profile.machine.id,
                "control_backend": self.machine_type,
                "flag_id": flag_name,
                "image_pv": image_pv,
                "pixel_shape": [int(pixel_shape[0]), int(pixel_shape[1])],
                "exposure_s": _read_optional_scalar_pv(exposure_pv),
                "source": "emit_measure_sampled",
                "created_at": datetime.now().astimezone().isoformat(timespec="seconds"),
                "sample_count": count,
                "sample_interval_s": interval_s,
            }
            image_path, _ = save_background(
                background,
                paths["background_image_path"],
                paths["background_metadata_path"],
                metadata,
            )
        except (BackgroundStoreError, OSError, TypeError, ValueError) as exc:
            self._warn(f"Background sampling failed: {exc}")
            self.background_dialog_status_label.setText(f"Sampling failed: {exc}")
        else:
            self._set_emit_background_reference(background, metadata, image_path)
            self.beam_image_background_checkbox.setChecked(True)
            self.background_dialog_status_label.setText(
                f"Saved {count} frames for {flag_name} · {image_path.name}"
            )
            self.refresh_current_beam_image_fit(show_warning=False)
        finally:
            self.background_sample_button.setEnabled(True)
            if timer_was_active and self.beam_image_auto_refresh_checkbox.isChecked():
                self.beam_image_timer.start()
 
    def startScan(self):
        if getattr(self, "_optimization_locked", False):
            return
        if not self._require_model_backend_available("Emit measurement scan"):
            return
        if self._scan_is_running():
            print("Scan is already running. Stop it before starting a new scan.")
            return

        self.paras = self.get_setting()
        if self.paras is None:
            return
        try:
            require_workflow_write_allowed(
                self.app_context,
                "emit_measure",
                "Emit measurement scan",
            )
        except MachineProfileError as exc:
            self._warn(str(exc))
            return
        if not self.refresh_current_beam_image_fit(self.paras):
            return
        try:
            self.matching_workspace.combine.scan_started(self.paras)
            self._prepare_emit_model_snapshot(self.paras)
            self.paras.capture_line = None
            if self.machine_type == "real" and self.full_line_checkbox.isChecked():
                self.paras.capture_line = self.matching_workspace.line.currentData() or self.paras.model_line
            else:
                self.paras.full_line_snapshot = twiss_snapshot.capture_baseline(
                    self.app_context, getattr(self.paras, "model_snapshot_metadata", None),
                    (self.paras.quad_name, self.paras.flag_name), self.paras.model_line)
            if getattr(self.paras, "dual_state_id", None):
                self.matching_workspace.combine.prepare_capture(
                    {"model_snapshot": self.paras.model_snapshot_metadata,
                     "dual_scan_plane": self.paras.dual_scan_plane})
        except (MachineProfileError, ValueError) as exc:
            self._warn(str(exc))
            return
        self.latest_scan_completion = None
        self._scan_result_ready = False
        self.display({"clear": True, "preserve_beam_image": True})
        self.scan_views.setCurrentWidget(self.scan_view)
        self.paras.recal = False
        self.paras.psf_fwhm_um = self.psf_fwhm.value() if self.psf_checkbox.isChecked() else None
        self.paras.clear = False 
        self.paras.archive_beam_sizes = True
        self.paras.save_raw_frames = self.save_raw_frames_checkbox.isChecked()
        self.paras.scan_metadata = self._scan_metadata_from_paras(self.paras)
        self.paras.scan_latest_dir = self._scan_latest_dir()
        self.paras.scan_archive_dir = self._scan_archive_dir() / "quad_scan"
        self.pending_scan_metadata = dict(self.paras.scan_metadata)
        if self.paras.capture_line:
            self.full_line_status.setText("Reading K₁…")
            self.full_line_status.setToolTip("")
        self.scan_mode = "scan"
        self._begin_scan_progress(self.paras)
        self.scan_progress.setToolTip("Grid shows exact K₁ progress. Adaptive shows consumed point budget.")
        self.scan_strategy_combo.setEnabled(False)
        scan_start_label = (
            "Starting adaptive scan"
            if self.paras.scan_strategy in ADAPTIVE_SCAN_STRATEGIES
            else "Grid scan running"
        )
        self.scan_strategy_status_label.setText(
            scan_start_label
        )
        self.scan_strategy_status_label.setToolTip("")
        self.scan = scanThread(self.paras)
        self.scan.trigger.connect(self.display)
        self.scan.finished.connect(self._on_scan_finished)
        self.scan.start()
        self._refresh_status()

    def stopScan(self):
        if self._scan_is_running():
            self.scan_mode = "stopping"
            self.latest_scan_completion = None
            self._scan_result_ready = False
            self.scan_progress.setFormat(
                f"Stopping · {self._scan_progress_completed} points"
            )
            self._refresh_status()
            self.scan.stop()
            if not self.scan.wait(3000):
                print("Timed out waiting for scan thread to stop; scan is still stopping.")
                self._refresh_status()
                return
            print("Scan thread stopped.")
        self.scan_mode = None
        self._refresh_status()

    def recalculate(self):
        if getattr(self, "_optimization_locked", False):
            return
        if not self._require_model_backend_available("Emit recalculation"):
            return
        if self._scan_is_running():
            print("Scan is already running. Stop it before recalculating.")
            return

        self.paras = self.get_setting()
        if self.paras is None:
            return
        expected_metadata = self._scan_metadata_from_paras(self.paras)

        try:
            if self.scan_points_table is not None and self.scan_points_table.rowCount() == 0:
                self._load_scan_results_into_table(expected_metadata=expected_metadata)
            else:
                self._validate_scan_metadata(
                    self.loaded_scan_metadata,
                    expected_metadata,
                    "current scan table",
                )
        except RuntimeError as exc:
            self._warn(str(exc))
            return

        model_snapshot = self.loaded_scan_metadata["model_snapshot"]
        archived_overrides = model_snapshot_lattice_overrides(model_snapshot)
        if archived_overrides is None:
            self._warn("Scan metadata model_snapshot has no usable lattice overrides.")
            return
        self.paras.model_snapshot_metadata = dict(model_snapshot)
        self.paras.model_lattice_overrides = archived_overrides
        if isinstance(self.loaded_scan_metadata, Mapping):
            self.paras.scan_metadata = dict(self.loaded_scan_metadata)
            self.paras.scan_strategy = str(self.loaded_scan_metadata["scan_strategy"])

        recal_points = self._enabled_scan_points()
        if self.scan_points_table is not None and self.scan_points_table.rowCount() > 0:
            if len(recal_points) < 3:
                self._warn("At least 3 active scan points are required for recalculation.")
                return
            quality = self.paras.scan_metadata.get("point_quality")
            if isinstance(quality, list) and len(quality) == self.scan_points_table.rowCount():
                self.paras.scan_metadata["point_quality"] = [
                    quality[row] for row in self._enabled_scan_rows()
                ]
            self._redraw_scan_points_from_table()

        self.paras.recal = True 
        self.paras.psf_fwhm_um = self.psf_fwhm.value() if self.psf_checkbox.isChecked() else None
        self.paras.clear = False 
        self.paras.recal_points = recal_points if recal_points else None
        self.paras.scan_latest_dir = self._scan_latest_dir()
        self.latest_scan_completion = None
        self._scan_result_ready = False
        self.scan_mode = "recalculate"
        self._recalc_rows = tuple(self._enabled_scan_rows())
        self._scan_progress_completed = 0
        self._scan_progress_limit = 1
        self._scan_progress_bounded = True
        self.scan_progress.setRange(0, 1)
        self.scan_progress.setValue(0)
        self.scan_progress.setFormat("Recalculating")
        self.scan = scanThread(self.paras)
        self.scan.trigger.connect(self.display)
        self.scan.finished.connect(self._on_scan_finished)
        self.scan.start()
        self._refresh_status()

    def clearPlot(self):
        self.clear = clearThread()
        self.clear.trigger.connect(self.display)
        self.clear.start()

    def _invalidate_twiss(self, *_):
        self.twiss_revision += 1
        if self.latest_twiss_summary or self.twiss_result or self._twiss_is_running():
            self.latest_twiss_summary = self.twiss_result = None
            self.latest_twiss_profile = self.latest_twiss_design_profile = None
            self.twiss_diagnostics.setMinimumHeight(0)
            self.twiss_diagnostics.setToolTip("")
            self.twiss_diagnostics.clear()
            if self.particle_view.active:
                self.particle_view.clear_reference()
            self.twiss_result_title.setText("Line End")
            self.twiss_map_label.setText("Transfer Map")
            for field in (self.lineEdit_17, self.lineEdit_21, self.lineEdit_22):
                field.clear()
            self.twiss_map_edit.clear()
            self.twiss_status_edit.setText("Inputs changed · recalculate")
            self._draw_twiss_profile()
            self._refresh_status()

    def _twiss_reference_changed(self, source):
        self._invalidate_twiss()
        if source and self._model_backend_available:
            if not self.particle_view.active:
                self._configure_twiss_line_choices(source)
            self._twiss_occurrences()
            if self.particle_view.active:
                self.particle_view.coverage()

    def _twiss_line_changed(self):
        if self.particle_view.active:
            self.particle_view.references()
        else:
            self._twiss_occurrences()

    def _twiss_occurrences(self):
        self.twiss_occurrence.clear()
        line = self.twiss_line_combo.currentData()
        if not line or not self._model_backend_available:
            return
        backend = build_model_backend(self.app_context, line_name=line)
        names = backend._new_parser().build_runtime_state()["usedline"]
        count = names.count(self.comboBox_2.currentText())
        self.twiss_occurrence.setVisible(count > 1)
        if count > 1:
            self.twiss_occurrence.addItem("Choose occurrence…", None)
            for i in range(count):
                self.twiss_occurrence.addItem(f"Occurrence {i+1}", i+1)
        self.twiss_snapshot_label.setText("K₁ source · " + line)

    def _twiss_mode_changed(self):
        self._invalidate_twiss()
        mode = self.twiss_mode.currentText()
        tracking = mode == "Tracking Validation"
        self.twiss_corrected.setVisible(tracking)
        active = mode == particles.MODE
        self.twiss_residual.setVisible(active)
        self.twiss_residual.setChecked(False)
        visible = set(particles.LABELS) if active else {"design", "current", "reconstructed"}
        if tracking:
            visible.add("tracking")
        if self.particle_view.active and not active:
            self.particle_view.leave()
        for key, check in self.twiss_visible.items():
            check.setVisible(key in visible)
            check.setEnabled(True)
            check.setChecked(key in (("linear6", "tracking") if active else twiss_transport.PAIRS[mode]))
        lattice = mode == "Lattice Change"
        for control in (self.lineEdit, self.lineEdit_3, self.twiss_energy, self.twiss_emit,
                        self.twiss_edge, self.twiss_occurrence):
            control.setEnabled(not lattice)
        if active:
            self.particle_view.enter()
            return
        self.twiss_status_edit.setText("Design entrance Twiss, energy and RF" if lattice else
                                       "Linear optics · model RF")

    def _twiss_source_changed(self):
        self.particle_view.archive = None
        source = self.twiss_source.currentText()
        self.twiss_fill.setCurrentIndex(0)
        self.twiss_snapshots.pop("Fill", None)
        self.twiss_fill.setEnabled(source in ("Measurement", "Load"))
        self.twiss_snapshot_label.setText("K₁ source")
        self._twiss_fill_changed()

    def _twiss_fill_changed(self):
        current = self.twiss_source.currentText() == "Current" or self.twiss_fill.currentIndex() == 2
        self.twiss_read.setText("Read K₁" if current else "Open file…")
        self.twiss_read.setVisible(current or self.twiss_source.currentText() == "Load")
        self.twiss_snapshot_label.setText("K₁ source")
        if self.particle_view.active:
            self.particle_view.coverage()

    def _twiss_model(self):
        line = self.twiss_line_combo.currentData()
        if not line:
            raise ValueError("Choose a complete model line.")
        return ElegantMatchingModel(build_model_backend(self.app_context, line_name=line))

    def _read_twiss_source(self):
        try:
            model = self._twiss_model()
            if self.twiss_source.currentText() == "Load" and self.twiss_fill.currentIndex() != 2:
                path, _ = QFileDialog.getOpenFileName(self, "Load K₁ snapshot", "", "JSON (*.json)")
                if not path:
                    return
                data = json.loads(Path(path).read_text())
                data = data.get("full_line_snapshot") or data.get("model_snapshot") or data
                key = "Load"
            else:
                key = "Current"
                names = None
                if self.twiss_fill.currentIndex() == 2:
                    names = self._twiss_selection(model, no_fill=True)["missing"]
                self._invalidate_twiss()
                self.twiss_snapshots.pop("Fill" if names is not None else key, None)
                self.twiss_read.setEnabled(False)
                self.twiss_snapshot_label.setText("Reading K₁…")
                worker = TwissSnapshotThread(self.app_context, model, names, self.twiss_revision)
                self.twiss_k1_thread = worker
                worker.ready.connect(self._receive_twiss_snapshot)
                worker.finished.connect(self._twiss_read_finished)
                worker.start()
                return
            twiss_snapshot.select_snapshot(self.app_context, model, data)
            self._invalidate_twiss()
            self.particle_view.archive = None
            self.twiss_snapshots[key] = data
            self._twiss_selection(model)
        except Exception as exc:
            self._warn_twiss(str(exc))

    def _twiss_read_finished(self):
        self.twiss_k1_thread = None
        self.twiss_read.setEnabled(True)

    def _receive_twiss_snapshot(self, revision, data, error):
        if revision != self.twiss_revision:
            self.twiss_snapshot_label.setText("Inputs changed · refresh K₁")
            return
        try:
            if error:
                raise ValueError(error)
            self.twiss_snapshots["Current" if self.twiss_source.currentText() == "Current" else "Fill"] = data
            self._twiss_selection(self._twiss_model())
        except Exception as exc:
            self.twiss_snapshot_label.setText("K₁ unavailable")
            self._warn_twiss(str(exc))

    def _twiss_selection(self, model, no_fill=False):
        source = self.twiss_source.currentText()
        design = twiss_snapshot.design_snapshot(self.app_context, model)
        data = design if source == "Design" else self.twiss_snapshots.get(source)
        if not data:
            raise ValueError(f"{source} snapshot unavailable. Import a result, read K₁ or choose Design.")
        fill = None
        if not no_fill:
            if self.twiss_fill.currentIndex() == 1:
                fill = design
            elif self.twiss_fill.currentIndex() == 2:
                fill = self.twiss_snapshots.get("Fill")
                if not fill:
                    raise ValueError("Click Read current K₁ to fill missing fields.")
        result = twiss_snapshot.select_snapshot(self.app_context, model, data, fill)
        label = "Mixed" if result.get("source") == "mixed" else source
        stamp = result.get("created_at")
        self.twiss_snapshot_label.setText(
            f"K₁ · {label} · {len(result['fields'])}/{len(result['design'])}" + (f" · {stamp}" if stamp else ""))
        return result

    def _show_twiss_details(self):
        try:
            snapshot = self._twiss_selection(self._twiss_model())
        except Exception as exc:
            self._warn_twiss(str(exc))
            return
        dialog = QDialog(self)
        dialog.setWindowTitle("K₁ snapshot · m⁻²")
        dialog.resize(850, 510)
        layout = QVBoxLayout(dialog)
        table = QTableWidget(len(snapshot["design"]), 6)
        table.setEditTriggers(QAbstractItemView.NoEditTriggers)
        table.setHorizontalHeaderLabels(["Quad", "Design", "Selected", "ΔK₁", "Source", "Captured"])
        by_name = {f["element_id"]: f for f in snapshot["fields"]}
        for row, (name, value) in enumerate(snapshot["design"].items()):
            field = by_name.get(name, {})
            k = field.get("value")
            cells = (name, f"{value:.8g}", "Missing" if k is None else f"{k:.8g}",
                     "" if k is None else f"{k-value:+.7g}", field.get("selected_from"),
                     field.get("captured_at"))
            for col, cell in enumerate(cells):
                table.setItem(row, col, QTableWidgetItem(str(cell or "")))
        table.resizeColumnsToContents()
        layout.addWidget(table)
        layout.addWidget(QLabel(" · ".join(snapshot["warnings"])))
        buttons = QDialogButtonBox(QDialogButtonBox.Close)
        buttons.rejected.connect(dialog.reject)
        layout.addWidget(buttons)
        dialog.exec_()

    def use_combined_twiss(self, measurement, plane):
        if self.particle_view.active:
            self.twiss_mode.setCurrentText("Beam Mismatch")
        from half_linac.src.apps.emit_measure.matching_combine import combination_label

        if self.twissCal is not None or self.twiss_k1_thread is not None:
            raise ValueError("Wait for the current Twiss calculation or K1 read to finish.")
        point = measurement.point
        info = measurement.provenance["combination"]
        if not self._set_combo_current_text(self.comboBox_2, point.element):
            raise ValueError(f"{point.element} is unavailable in the Twiss reference list.")
        self.twiss_plane_combo.setCurrentIndex(self.twiss_plane_combo.findData(plane + "plane"))
        t = measurement.planes[plane]
        self.lineEdit.setText(str(t.beta))
        self.lineEdit_3.setText(str(t.alpha))
        self._sync_initial_twiss_gamma()
        snapshot = dict(machine_id=measurement.machine, control_backend=measurement.backend,
                        line=measurement.line, fingerprint=info["fingerprint"],
                        fields=[dict(element_id=n, field_name="K1", model_unit="1/m^2", value=f["K1"])
                                for n, f in measurement.overrides.items() if "K1" in f])
        self._import_twiss_measurement(dict(energy_mev=measurement.energy_mev, full_line_snapshot=snapshot),
                                       point.edge.title(), t.emittance * 1e6)
        self.twiss_initial_source = dict(deepcopy(measurement.provenance), plane=plane + "plane")
        self.tabWidget.setCurrentWidget(self.twiss_tab)
        self.twiss_status_edit.setText(combination_label(info))

    def _import_twiss_measurement(self, data, edge, emit):
        self._invalidate_twiss()
        self._configure_twiss_line_choices(self.comboBox_2.currentText())
        snapshot = data.get("full_line_snapshot") or data.get("model_snapshot")
        self.twiss_snapshots["Measurement"] = deepcopy(snapshot)
        self.twiss_snapshots.pop("Fill", None)
        line = (snapshot or {}).get("line") or data.get("model_line")
        index = self.twiss_line_combo.findData(line)
        if index >= 0:
            self.twiss_line_combo.setCurrentIndex(index)
        self._twiss_occurrences()
        self.twiss_mode.setCurrentText("Beam Mismatch")
        self.twiss_edge.setCurrentText(edge)
        self.twiss_source.setCurrentText("Measurement")
        self.twiss_fill.setCurrentIndex(0)
        energy = _finite_float_or_none(data.get("energy_mev"))
        self.twiss_energy.setText("" if energy is None else f"{energy:.12g}")
        self.twiss_emit.setText(f"{emit:.12g}" if emit and emit > 0 else "")
        self.twiss_measurement = self._twiss_values()
        if not snapshot:
            self.twiss_snapshot_label.setText("K₁ · no measurement snapshot")
        if snapshot:
            try:
                self._twiss_selection(self._twiss_model())
            except Exception as exc:
                self.twiss_snapshot_label.setText(str(exc))

    def _twiss_values(self):
        emit = _finite_float_or_none(self.twiss_emit.text())
        return dict(source=self.comboBox_2.currentText(), edge=self.twiss_edge.currentText().lower(),
                    occurrence=self.twiss_occurrence.currentData(), plane=self._selected_twiss_plane(),
                    line=self.twiss_line_combo.currentData(), beta=_finite_float_or_none(self.lineEdit.text()),
                    alpha=_finite_float_or_none(self.lineEdit_3.text()),
                    energy=_finite_float_or_none(self.twiss_energy.text()),
                    emittance=emit * 1e-6 if emit is not None else None)

    def start_twissCalc(self):
        if not self._require_model_backend_available("Twiss calculation", title="Twiss Calculation"):
            return
        if self.twissCal is not None or self.twiss_k1_thread is not None:
            self.twiss_status_edit.setText("Wait for the running calculation or snapshot read.")
            return
        try:
            model = self._twiss_model()
            request = self._twiss_values()
            mode = self.twiss_mode.currentText()
            if mode not in ("Lattice Change", particles.MODE):
                if not request["beta"] or request["beta"] < 0 or request["alpha"] is None:
                    raise ValueError("Enter positive β and finite α or use a measurement.")
                if not request["energy"] or request["energy"] < 0:
                    raise ValueError("Enter a positive kinetic energy at the reference.")
                if self.twiss_emit.text().strip() and (request["emittance"] or 0) <= 0:
                    raise ValueError("Enter a positive geometric emittance or leave it blank.")
            selected = self._twiss_selection(model)
            original = self.twiss_measurement
            edited = [k for k in request if original and original[k] != request[k]]
            source = self.twiss_source.currentText()
            if selected.get("source") == "mixed":
                source = "Mixed"
            request.update(mode=mode, snapshot=selected, snapshot_source=source,
                           original=original, overrides=edited, initial_source=self._latest_twiss_initial_source(),
                           corrected=self.twiss_corrected.isChecked(),
                           hypothetical=bool(edited or (original and source != "Measurement") or
                                             selected.get("source") == "mixed"))
            if mode == particles.MODE:
                if selected["missing"]:
                    raise ValueError("Complete the K₁ snapshot first: " + ", ".join(selected["missing"]))
                request = {k: request[k] for k in ("source", "edge", "occurrence", "line", "plane",
                                                    "mode", "snapshot", "snapshot_source")}
                if self.particle_view.archive:
                    request["archived_inputs"] = self.particle_view.archive
            elif original:
                request["measurement_snapshot"] = deepcopy(self.twiss_snapshots.get("Measurement"))
        except Exception as exc:
            self._warn_twiss(str(exc))
            return
        self._invalidate_twiss()
        self.latest_twiss_summary = dict(status="running", plane=request["plane"], direction="full")
        self.twiss_status_edit.setText("Preparing VM inputs…" if mode == particles.MODE else "Calculating linear optics…")
        self._twiss_log_target = self._twiss_results_path()
        self.twissCal = twissCalThread(model, deepcopy(request), self.twiss_revision, self.app_context)
        if mode == particles.MODE:
            self.twiss_stop.setEnabled(True)
            self.twiss_stop.show()
            self.pushButton_4.setEnabled(False)
            self.twissCal.progress.connect(self._tracking_progress)
        self.twissCal.trigger.connect(self.showTwiss)
        self.twissCal.finished.connect(self._on_twiss_finished)
        self.twissCal.start()
        self._refresh_status()

    def _restore_twiss_inputs(self, record):
        """Restore a replayable selection without re-reading the control system."""
        request = record["request"]
        source = request["source"]
        if self.comboBox_2.findText(source) < 0:
            self.comboBox_2.addItem(source)
        self.comboBox_2.setCurrentText(source)
        self.twiss_plane_combo.setCurrentIndex(self.twiss_plane_combo.findData(request["plane"]))
        self.twiss_line_combo.setCurrentText(request["line"])
        self._twiss_occurrences()
        if request["occurrence"]:
            self.twiss_occurrence.setCurrentIndex(self.twiss_occurrence.findData(request["occurrence"]))
        self.twiss_edge.setCurrentText(request["edge"].title())
        self.twiss_corrected.setChecked(request["corrected"])
        for edit, key in ((self.lineEdit, "beta"), (self.lineEdit_3, "alpha"),
                          (self.twiss_energy, "energy"), (self.twiss_emit, "emittance")):
            value = request[key]
            if value is not None and key == "emittance":
                value *= 1e6
            edit.setText("" if value is None else str(value))
        self.twiss_initial_source = deepcopy(request["initial_source"])
        self.twiss_initial_source.pop("scan_results_path", None)
        self.twiss_measurement = deepcopy(request["original"])
        self.twiss_snapshots = {"Load": deepcopy(request["snapshot"]),
                                "Measurement": deepcopy(request.get("measurement_snapshot"))}
        self.twiss_source.setCurrentText("Load")
        self.twiss_fill.setCurrentIndex(0)
        self.twiss_snapshot_label.setText("K₁ · archived selection")

    def _open_twiss_archive(self):
        path, _ = QFileDialog.getOpenFileName(self, "Open Twiss results", "", "Twiss (*.jsonl)")
        if not path:
            return
        try:
            records = [json.loads(line) for line in Path(path).read_text().splitlines() if line.strip()]
            if not records:
                raise ValueError("Empty archive")
            from PyQt5.QtWidgets import QInputDialog
            opts = [f"{i+1} · {r.get('timestamp')} · {r.get('plane')} · {r.get('source_element')}"
                    for i, r in enumerate(records)]
            choice, ok = QInputDialog.getItem(self, "Twiss history", "Calculation", opts, len(opts)-1, False)
            if not ok:
                return
            record = records[opts.index(choice)]
            if record["machine_id"] != self.machine_profile.machine.id or record["backend"] != self.machine_type:
                raise ValueError("Archive machine or backend differs")
            self._invalidate_twiss()
            if record.get("schema_version") == "twiss_particles_v1":
                if self.twiss_mode.findText(particles.MODE) < 0:
                    raise ValueError("Particle Tracking requires HALF VM")
                self.twiss_mode.setCurrentText(particles.MODE)
                self.particle_view.restore(record)
                return
            self.twiss_mode.setCurrentText(record.get("request", {}).get("mode", "Design Comparison"))
            if record.get("schema_version") == "twiss_result_v2":
                self._restore_twiss_inputs(record)
                self.showTwiss(record, historical=True)
            else:
                for key, button in self.twiss_metric_buttons.items():
                    button.setEnabled(key in ("beta", "sqrt_beta", "alpha", "gamma"))
                self._select_twiss_plot_metric("beta")
                self.twiss_plane_combo.setCurrentIndex(self.twiss_plane_combo.findData(record["plane"]))
                for key, check in self.twiss_visible.items():
                    check.setEnabled(False)
                    check.setChecked(key in ("design", "reconstructed"))
                self.latest_twiss_summary = dict(record, status="valid",
                    **{key+"0": value for key, value in record["initial_twiss"].items()})
                self.latest_twiss_profile = record["profile"]
                self.latest_twiss_design_profile = record.get("design_profile")
                self.twiss_status_edit.setText("Historical v1 · reference boundary and state unverified")
                self.twiss_diagnostics.setText(f"History · {record.get('timestamp', '')} · "
                                               f"{record.get('line_name', '')} · {record['plane']}")
                self._draw_twiss_profile()
        except Exception as exc:
            self._warn_twiss(str(exc))

    def display(self,dict):
        if "full_line_snapshot" in dict:
            snapshot = dict["full_line_snapshot"]
            if self.pending_scan_metadata is not None:
                self.pending_scan_metadata["full_line_snapshot"] = snapshot
            summary, detail = self._full_line_summary(snapshot)
            self.full_line_status.setText(summary)
            self.full_line_status.setToolTip(detail)
            return
        if "error" in dict:
            if self.scan_mode == "scan" and "full_line_snapshot" not in (self.pending_scan_metadata or {}):
                self.full_line_status.clear()
            self._psf_inputs = None
            self._fitted_rows = None
            self._update_scan_fit_notice()
            self.latest_scan_completion = None
            self._scan_result_ready = False
            self.scan_strategy_status_label.setText("Scan error")
            self.scan_strategy_status_label.setToolTip(str(dict["error"]))
            self.latest_emit_fit_summary = {
                "method": "scan",
                "status": "error",
                "message": str(dict["error"]),
            }
            self._finish_scan_progress("failed")
            self._refresh_status()
            self._warn(dict["error"])
            return

        if "scan_progress" in dict:
            self._update_scan_progress(dict["scan_progress"])
        if "clear" in dict:
            # clear all the results
            if dict.get("preserve_beam_image"):
                self._draw_scan_fit_placeholder_plots()
            else:
                self._draw_placeholder_plots()

            self._fitted_rows = None
            for field in self._scan_result_fields:
                field.clear()
                field.setToolTip("")

            self.lineEdit_17.setText("")
            self.lineEdit_21.setText("")
            self.lineEdit_22.setText("")
            self.twiss_status_edit.setText("Idle")
            self.twiss_map_edit.setPlainText("No Twiss calculation yet")

            self._clear_scan_points()
            self.loaded_scan_metadata = None
            self.loaded_scan_results_path = None
            self.latest_emit_fit_summary = None
            self.latest_scan_completion = None
            self._scan_result_ready = False
            self._invalidate_twiss()
            if self.particle_view.active:
                self.twiss_mode.setCurrentText("Beam Mismatch")
            self.twiss_measurement = None
            self.twiss_snapshots.clear()
            self.twiss_energy.clear()
            self.twiss_emit.clear()
            self.lineEdit.clear()
            self.lineEdit_3.clear()
            self.latest_twiss_summary = None
            self.latest_twiss_profile = None
            self.twiss_initial_source = {"kind": "manual"}
            if self.scan_progress is not None:
                self._scan_progress_completed = 0
                self._scan_progress_limit = 1
                self.scan_progress.setRange(0, 1)
                self.scan_progress.setValue(0)
                self.scan_progress.setFormat("Idle")
            self._draw_twiss_profile()
            if self._selected_scan_strategy() == "grid":
                self.scan_strategy_status_label.setText("Grid scan")
                self.scan_strategy_status_label.setToolTip("")
            self._refresh_status()
            
            return

        if "adaptive_status" in dict:
            adaptive_status = str(dict["adaptive_status"])
            self.scan_strategy_status_label.setText(
                _compact_status_text(adaptive_status, limit=46)
            )
            self.scan_strategy_status_label.setToolTip(adaptive_status)

        if "beam_fit" in dict:
            self._display_beam_sample(dict)

        if dict["method"] == None:
            if "sigx" not in dict or "sigy" not in dict:
                return
            k1 = dict["k1"]
            sigx = dict["sigx"]
            sigy = dict["sigy"]
            self._append_scan_point(k1, sigx, sigy)

            palette = self._palette()
            if not self.widget.axes.lines:
                self.widget.axes.clear()
                self._style_axes(self.widget, K1_AXIS_LABEL, SIGMA_X_AXIS_LABEL)
            self.widget.axes.plot(k1, sigx, marker="x", linestyle="None", color=palette["plot_point"])
            self.widget.canvas.draw()

            if not self.widget_8.axes.lines:
                self.widget_8.axes.clear()
                self._style_axes(self.widget_8, K1_AXIS_LABEL, SIGMA_Y_AXIS_LABEL)
            self.widget_8.axes.plot(k1, sigy, marker="x", linestyle="None", color=palette["plot_point"])
            self.widget_8.canvas.draw()

        elif dict["method"] == "parabolic":
            self.latest_emit_fit_summary = dict.get("fit_summary")
            self._display_parabolic_plane("xplane", dict["xplane"])
            self._display_parabolic_plane("yplane", dict["yplane"])

        elif dict["method"] == "leastSquares":
            self._psf_inputs = getattr(self.scan, "psf_inputs", None)
            self.latest_emit_fit_summary = dict.get("fit_summary")
            self._display_least_square_plane("xplane", dict["xplane"])
            self._display_least_square_plane("yplane", dict["yplane"])
            self._fitted_rows = (self._recalc_rows if self._recalc_rows is not None
                                 else tuple(range(self.scan_points_table.rowCount())))
            self._update_scan_fit_notice()
            self._scan_result_ready = True

        else:
            print(f"Error, unexpected result method: {dict.get('method')}")
            return
        self._refresh_status()

    def _display_parabolic_plane(self, plane, result):
        palette = self._palette()
        if plane == "xplane":
            widget = self.widget_2
            xlabel = NEGATIVE_KL_AXIS_LABEL
            ylabel = SIGMA_X_SQUARED_AXIS_LABEL
            plot_sign = -1
        else:
            widget = self.widget_9
            xlabel = POSITIVE_KL_AXIS_LABEL
            ylabel = SIGMA_Y_SQUARED_AXIS_LABEL
            plot_sign = 1

        widget.axes.clear()
        self._style_axes(widget, xlabel, ylabel)
        if all(key in result for key in ("xx", "yy", "err")):
            xx = result["xx"]
            yy = result["yy"]
            err = result["err"]
            widget.axes.errorbar(
                plot_sign * xx,
                yy,
                err,
                fmt=".",
                color=palette["plot_point"],
                ecolor=palette["plot_error"],
                capsize=3,
            )
            if result.get("fit_yy") is not None:
                fit_x_raw = np.asarray(xx, dtype=float)
                fit_y_raw = np.asarray(result["fit_yy"], dtype=float)
                fit_coefficients = np.polyfit(fit_x_raw, fit_y_raw, 2)
                fit_x_internal = np.linspace(
                    float(np.min(fit_x_raw)),
                    float(np.max(fit_x_raw)),
                    200,
                )
                fit_x = plot_sign * fit_x_internal
                fit_y = np.polyval(fit_coefficients, fit_x_internal)
                fit_order = np.argsort(fit_x)
                widget.axes.plot(
                    fit_x[fit_order],
                    fit_y[fit_order],
                    "--",
                    color=palette["plot_fit"],
                    label="Fitted curve",
                )
                legend = widget.axes.legend(frameon=False)
                if legend is not None:
                    for text in legend.get_texts():
                        text.set_color(palette["plot_text"])
        else:
            widget.axes.text(
                0.5,
                0.5,
                _display_fit_status(result.get("status", "fit_failed")),
                transform=widget.axes.transAxes,
                ha="center",
                va="center",
                color=palette["muted_fg"],
                fontsize=10,
            )
        widget.canvas.draw()

        self._display_parabolic_fields(plane, result)

    def _display_parabolic_fields(self, plane, result):
        if plane == "xplane":
            fields = (self.lineEdit_11, self.lineEdit_12, self.lineEdit_13, self.lineEdit_14, self.lineEdit_15)
            text_field = self.lineEdit_16
            curve_name = "σₓ²"
        else:
            fields = (self.lineEdit_39, self.lineEdit_35, self.lineEdit_40, self.lineEdit_36, self.lineEdit_38)
            text_field = self.lineEdit_37
            curve_name = "σᵧ²"
        if result.get("status") == "valid":
            for field, key in zip(fields, ("ex", "beta", "alpha", "gamma", "exn")):
                field.setText(str(result.get(key)))
            text_field.setText(
                _format_quadratic_equation(curve_name, result)
            )
            text_field.setToolTip(text_field.text())
            return

        display_status = _display_fit_status(result.get("status", "fit_failed"))
        diagnostic_text = _compact_status_text(
            _display_diagnostic_message(
                result.get("message", result.get("status"))
            )
        )
        fields[0].setText(display_status)
        for field in fields[1:]:
            field.setText("--")
        text_field.setText(display_status)
        text_field.setToolTip(diagnostic_text)

    def _display_least_square_plane(self, plane, result):
        if plane == "xplane":
            fields = (self.lineEdit_4, self.lineEdit_5, self.lineEdit_20, self.lineEdit_19, self.lineEdit_18)
        else:
            fields = (self.lineEdit_41, self.lineEdit_42, self.lineEdit_43, self.lineEdit_44, self.lineEdit_45)

        diagnostic_text = _least_squares_diagnostic_text(
            result,
            include_message=result.get("status") != "valid",
        )
        for field in fields:
            field.setToolTip(diagnostic_text)

        if result.get("status") == "valid":
            for field, key in zip(fields, ("ex", "exn", "beta", "alpha", "gamma")):
                field.setText(str(result.get(key)))
            return

        fields[0].setText(_display_fit_status(result.get("status", "fit_failed")))
        for field in fields[1:]:
            field.setText("--")

    def showTwiss(self, result, historical=False):
        if not historical and result.get("revision") != self.twiss_revision:
            return
        if "error" in result:
            self.latest_twiss_summary = dict(result, status="error", message=result["error"])
            self.twiss_status_edit.setText("Error")
            self._warn_twiss(result["error"])
            return
        if result.get("schema_version") == "twiss_particles_v1":
            return self.particle_view.show(result, historical=historical)
        self.twiss_result = result
        request = result["request"]
        curves = result["curves"]
        rows = curves.get("reconstructed") or curves["current"]
        self.latest_twiss_profile = rows
        self.latest_twiss_design_profile = curves.get("design")
        direction = "partial" if request["snapshot"]["missing"] else "full"
        self.latest_twiss_summary = dict(status="valid", direction=direction, plane=request["plane"],
            line_name=request["line"], source_element=result["source_element"],
            from_element=result["entrance_element"], to_element=result["end_element"],
            entrance_element=result["entrance_element"], entrance_energy_mev=result["entrance_energy_mev"],
            measurement_energy_mev=request["energy"] if result["reference_index"] is not None else None)
        for edit, key in zip((self.lineEdit_17, self.lineEdit_21, self.lineEdit_22), ("beta", "alpha", "gamma")):
            edit.setText(f"{rows[-1][key]:.7g}")
        self.twiss_result_title.setText(result["end_element"]+" exit")
        self.twiss_map_label.setText(f"Map · {result['entrance_element']} → {result['end_element']}")
        self.twiss_map_edit.setPlainText(_format_matrix_summary(result["transfer_matrix"]))
        for name, check in self.twiss_visible.items():
            check.blockSignals(True)
            check.setEnabled(name in curves)
            check.setChecked(name in curves and name in twiss_transport.PAIRS[request["mode"]])
            check.blockSignals(False)
        for metric, (_, _, field) in TWISS_PLOT_METRICS.items():
            data = [result["differences"]] if metric == "bmag" else curves.values()
            self.twiss_metric_buttons[metric].setEnabled(any(r.get(field) is not None for c in data for r in c))
        if not self.twiss_metric_buttons[self.twiss_plot_metric].isEnabled():
            self._select_twiss_plot_metric("beta")
        ref = result["reference_index"]
        warnings = list(result["warnings"])
        if request["mode"] == "Tracking Validation" and result.get("tracking"):
            method = request["initial_source"].get("beam_width_method") or "unknown width method"
            definition = result["tracking"]["definition"]
            warnings.append(f"Measurement: {method} · tracking: {definition} moments")
        if request.get("overrides"):
            warnings.append("Edited: " + ", ".join(request["overrides"]))
        summary = [f"{request['line']} · {request['plane'][0].upper()} · {request['snapshot_source']} K₁"]
        if ref is not None:
            summary.append(f"{request['source']} {request['edge']} · {request['energy']:.6g} MeV")
        residual = next((d for d in result["differences"] if d["index"] == ref), None)
        if residual and "bmag" in residual:
            summary.append(f"Bmag−1 {residual['bmag']:.4g}   Δβ/β {residual['beta_relative']:+.3%}   Δα {residual['delta_alpha']:+.4g}")
        if historical:
            summary.insert(0, f"History · {result['timestamp']}")
        else:
            try:
                self._append_twiss_result_log(result)
            except (OSError, TypeError, ValueError) as exc:
                warnings.append(f"Could not save: {exc}")
        message = " · ".join(summary) + ("\n" + " · ".join(warnings) if warnings else "")
        self.twiss_diagnostics.setText(message)
        self.twiss_diagnostics.setToolTip(message)
        self.twiss_diagnostics.setMinimumHeight(max(22, self.twiss_diagnostics.heightForWidth(
            max(440, self.twiss_diagnostics.width())) + 6))
        self.twiss_status_edit.setText(f"Linear · model RF · {result['entrance_element']} entrance "
                                       f"{result['entrance_energy_mev']:.6g} MeV")
        self._draw_twiss_profile()
        self._refresh_status()

    def closeEvent(self, event):
        optimization = getattr(self, "optimization_dialog", None)
        if optimization is not None and not optimization.shutdown():
            event.ignore()
            if optimization.busy():
                QTimer.singleShot(250, self.close)
            else:
                optimization.show()
                optimization.raise_()
            return
        if hasattr(self, "matching_workspace") and not self.matching_workspace.shutdown():
            event.ignore()
            QTimer.singleShot(250, self.close)
            return
        self._closing = True
        if self._twiss_is_running():
            self._stop_particle_tracking()
        self.beam_image_timer.stop()
        if hasattr(self, "multi_screen_workspace"):
            self.multi_screen_workspace.stop()
        self.stopScan()
        if self._scan_is_running():
            event.ignore()
            QTimer.singleShot(250, self.close)
            return
        if self._twiss_is_running() or (self.twiss_k1_thread and self.twiss_k1_thread.isRunning()):
            event.ignore()
            QTimer.singleShot(250, self.close)
            return
        event.accept()

class clearThread(QThread):
    trigger = pyqtSignal(dict)
    def __init__(self):
        super().__init__()

    def run(self):
        todisp = {}
        todisp["clear"] = True
        self.trigger.emit(todisp)
 
class TwissSnapshotThread(QThread):
    ready = pyqtSignal(int, dict, str)

    def __init__(self, context, model, names, revision):
        super().__init__()
        self.context, self.model, self.names, self.revision = context, model, names, revision

    def run(self):
        try:
            data = twiss_snapshot.read_current(self.context, self.model, self.names)
            self.ready.emit(self.revision, data, "")
        except Exception as exc:
            self.ready.emit(self.revision, {}, str(exc))


class twissCalThread(QThread):
    trigger = pyqtSignal(dict)
    progress = pyqtSignal(int, str)

    def __init__(self, model, request, revision, context):
        super().__init__()
        self.model, self.request = model, request
        self.revision, self.context = revision, context

    def run(self):
        try:
            if self.request["mode"] == particles.MODE:
                result = particles.run_tracking_comparison(
                    self.context, self.model, self.request, self.isInterruptionRequested,
                    lambda text: self.progress.emit(self.revision, text))
                self.request.pop("archived_inputs", None)
                result.update(schema_version="twiss_particles_v1", revision=self.revision,
                              timestamp=datetime.now().astimezone().isoformat(timespec="seconds"),
                              machine_id=self.context.machine.id, backend=self.context.control_backend.name,
                              source_element=self.request["source"], plane=self.request["plane"],
                              request=self.request, calculation_method="particle_tracking")
                self.trigger.emit(result)
                return
            observation = None
            if self.request["mode"] == "Tracking Validation":
                try:
                    observation = twiss_tracking.read_observation(self.context)
                except Exception as exc:
                    self.request["tracking_error"] = str(exc)
            result, matrix = twiss_transport.compare(self.model, self.request, observation)
            result.update(schema_version="twiss_result_v2", revision=self.revision,
                          timestamp=datetime.now().astimezone().isoformat(timespec="seconds"),
                          machine_id=self.context.machine.id, backend=self.context.control_backend.name,
                          source_element=self.request["source"] if result["reference_index"] is not None else None,
                          plane=self.request["plane"], request=self.request,
                          model_energy_source="Lattice RF", calculation_method="linear",
                          transfer_matrix=_plane_transfer_matrix_summary(matrix, self.request["plane"]))
            self.trigger.emit(result)
        except Exception as exc:
            self.trigger.emit(dict(revision=self.revision, error=str(exc), plane=self.request["plane"]))



class scanThread(QThread):

    trigger = pyqtSignal(dict)

    def __init__(self,paras):
        super().__init__()
        self.quad_name  = paras.quad_name.upper() 
        self.flag_name  = paras.flag_name.upper() 
        self.quadPV     = paras.quadPV    
        self.flagImagePV = paras.flagImagePV
        self.flagSigxPV = getattr(paras, "flagSigxPV", None)
        self.flagSigyPV = getattr(paras, "flagSigyPV", None)
        self.beam_size_source = getattr(paras, "beam_size_source", LOCAL_FIT)
        self.flag_pixel_shape = paras.flag_pixel_shape
        self.flag_image_extent = paras.flag_image_extent
        self.flag_image_flip_y = getattr(paras, "flag_image_flip_y", False)
        self.roi = getattr(paras, "roi", None)
        self.background_image = getattr(paras, "background_image", None)
        self.background_status = getattr(paras, "background_status", "Off")
        self.beam_width_method = getattr(paras, "beam_width_method", "Gaussian fit")
        self.psf_fwhm_um = getattr(paras, "psf_fwhm_um", None)
        self.psf_inputs = None
        self.fit_vmin = getattr(paras, "fit_vmin", None)
        self.k1_from    = paras.k1_from   
        self.k1_end     = paras.k1_end    
        self.k1_steps   = paras.k1_steps  
        self.k1_mode = getattr(paras, "k1_mode", "absolute")
        self.k1_unit = getattr(paras, "k1_unit", "1/m^2")
        self.samples    = paras.samples   
        self.EnergyMeV  = paras.EnergyMeV
        self.settle_time = paras.settle_time
        self.sample_interval = paras.sample_interval
        self.scan_strategy = paras.scan_strategy
        self.adaptive_config = getattr(paras, "adaptive_config", None)
        self.model_line = paras.model_line
        self.capture_line = getattr(paras, "capture_line", None)
        self.app_context = paras.app_context
        self.control_lease = getattr(paras, "control_lease", None)
        self.explicit_k1_values = getattr(paras, "explicit_k1_values", None)
        self.previous_point_results = deepcopy(getattr(paras, "previous_point_results", []))
        self.point_results = []
        self.archive_beam_sizes = getattr(paras, "archive_beam_sizes", False)
        self.beam_sizes_path = None
        self.save_raw_frames = getattr(paras, "save_raw_frames", False)
        self.raw_archive_dir = getattr(paras, "raw_archive_dir", None)
        self.raw_frame_index = None
        self.scan_run_dir = None
        self.on_point_result = getattr(paras, "on_point_result", None)
        self.measurement_check = getattr(paras, "measurement_check", None)
        self.require_point_quality = getattr(paras, "require_point_quality", False)
        self.skip_parabolic = getattr(paras, "skip_parabolic", False)
        self.model_snapshot_metadata = getattr(paras, "model_snapshot_metadata", None)
        self.model_lattice_overrides = getattr(paras, "model_lattice_overrides", None)
        self.quad_length = None

        self.recal      = paras.recal 
        self.recal_points = getattr(paras, "recal_points", None)
        self.scan_metadata = getattr(paras, "scan_metadata", None)
        self.scan_archive_dir = Path(
            getattr(paras, "scan_archive_dir", APP_DIR / "runtime" / "unknown" / "unknown" / "runs")
        )
        self.scan_latest_dir = Path(
            getattr(paras, "scan_latest_dir", self.scan_archive_dir / "latest")
        )
        self.scan_results_path = self.scan_latest_dir / SCAN_RESULTS_FILENAME
        self.scan_results_meta_path = self.scan_latest_dir / METADATA_FILENAME
        self.scan_metadata_paths = []
        self.point_quality = []
        self.x_quality_usable = []
        self.y_quality_usable = []
        self.completed_k1_points = 0
        self._progress_stage = "grid" if self.scan_strategy == "grid" else "seed"
        self.adaptive_plane_validation = None
        self.final_plane_validation = None
        self.is_running = True
        self.effective_k1_limit = None
        self.terminal_result = {"restored": False}
        self.restore_quad_callback = getattr(paras, "restore_quad", None)
        self.before_point_images = getattr(paras, "before_point_images", None)
        self.charge_monitors = ()
        primary_monitor = getattr(paras, "charge_monitor", None)
        if primary_monitor:
            from half_linac.src.apps.emit_measure.measurement_service import ScanChargeMonitor
            settings = (primary_monitor, *getattr(paras, "additional_charge_monitors", ()))
            self.charge_monitors = tuple(ScanChargeMonitor(deepcopy(item)) for item in settings)

    def _sleep_or_stop(self, seconds):
        if self.measurement_check is not None:
            self.measurement_check()
        end_time = time.time() + seconds
        while self.is_running and time.time() < end_time:
            if self.measurement_check is not None:
                self.measurement_check()
            time.sleep(min(0.1, end_time - time.time()))
        return self.is_running

    def _restore_quad(self, value):
        if self.restore_quad_callback is not None:
            self.restore_quad_callback(value)
            return
        if value is not None:
            if epics.caput(self.quadPV, value, wait=True, timeout=10) != 1:
                raise RuntimeError(f"Failed to restore {self.quad_name} to {value}.")

    @staticmethod
    def _sample_error(values):
        values = np.asarray(values, dtype=float)
        if values.size < 2:
            return None
        return float(np.std(values, ddof=1) / np.sqrt(values.size))

    def _emit_adaptive_status(self, text, **extra):
        payload = {"method": None, "adaptive_status": text}
        payload.update(extra)
        if extra.get("adaptive_stage"):
            self._progress_stage = str(extra["adaptive_stage"])
            payload["scan_progress"] = self._scan_progress_payload()
        self.trigger.emit(payload)

    def _scan_progress_payload(self, *, sample_index=None):
        payload = {
            "completed_points": self.completed_k1_points,
            "stage": self._progress_stage,
        }
        if sample_index is not None:
            payload.update(
                {
                    "sample_index": sample_index,
                    "sample_count": self.samples,
                }
            )
        return payload

    def _emit_scan_progress(self, *, stage=None, sample_index=None):
        if stage is not None:
            self._progress_stage = str(stage)
        self.trigger.emit(
            {
                "method": None,
                "scan_progress": self._scan_progress_payload(
                    sample_index=sample_index,
                ),
            }
        )

    def _read_charge_samples(self):
        readings = {}
        for index, monitor in enumerate(self.charge_monitors):
            sample = monitor.read()
            if sample is not None:
                if index == 0:
                    readings["charge_sample"] = sample
                else:
                    readings.setdefault("additional_charge_samples", {})[monitor.element_id] = sample
        return readings

    def _acquire_k1(self, k1, *, adaptive=False):
        from half_linac.src.apps.emit_measure.measurement_service import acquire_scan_point
        read_sizes = partial(
            _read_optional_size_pvs, use_monitor=self.beam_size_source != PUBLISHED_SIZE,
        )
        return acquire_scan_point(
            self, k1, adaptive=adaptive, read_image_fit=_read_flag_image_fit,
            read_sizes=read_sizes, quality=_projection_measurement_quality,
            format_status=_display_fit_status,
            read_charge_samples=self._read_charge_samples if self.charge_monitors else None,
            before_images=self.before_point_images,
            on_sample=self._record_beam_sizes if self.beam_sizes_path is not None else None,
        )

    def _run_grid_scan(self):
        self._emit_scan_progress(stage="grid")
        for prior in self.previous_point_results:
            for frame in prior["frames"]:
                if "sigx" not in frame or "sigy" not in frame:
                    continue
                self.k1l.append(prior["k1"])
                self.sigxl.append(frame["sigx"])
                self.sigyl.append(frame["sigy"])
                quality = frame["quality"]
                self.x_quality_usable.append(quality["x"]["usable"])
                self.y_quality_usable.append(quality["y"]["usable"])
                self.point_quality.append({"k1": prior["k1"], **quality})
            self.point_results.append(prior)
            self.completed_k1_points += 1
        values = (np.linspace(self.k1_from, self.k1_end, self.k1_steps)
                  if self.explicit_k1_values is None else self.explicit_k1_values)
        for k1 in values:
            if any(abs(p["k1"]-float(k1)) < 1e-10 for p in self.previous_point_results):
                continue
            if not self.is_running:
                return
            if self._acquire_k1(float(k1), adaptive=False) is None:
                return

    def _run_adaptive_scan(self):
        if self.adaptive_config is None:
            raise RuntimeError("Adaptive scan configuration is missing.")
        observations = []
        initial_values = seed_values(
            self.k1_from,
            self.k1_end,
            self.adaptive_config,
        )
        for index, k1 in enumerate(initial_values, 1):
            if not self.is_running:
                return
            self._emit_adaptive_status(
                f"Seed {index}/{len(initial_values)} · K₁ = {k1:g} m⁻²",
                adaptive_stage="seed",
            )
            observation = self._acquire_k1(k1, adaptive=True)
            if observation is not None:
                observations.append(observation)

        if not self.is_running:
            return
        if len(observations) < 3:
            raise RuntimeError(
                "Adaptive seed scan produced fewer than 3 valid measurement points."
            )
        recovery_values = []
        if self.scan_strategy == "adaptive_quality":
            while len(observations) < self.adaptive_config.max_unique_points:
                candidates = quality_recovery_values(observations, self.adaptive_config)
                if not candidates:
                    break
                recovered_observation = False
                for k1 in candidates:
                    if not self.is_running:
                        return
                    recovery_values.append(k1)
                    self._emit_adaptive_status(
                        f"Seed recovery {len(recovery_values)} · K₁ = {k1:g} m⁻²",
                        adaptive_stage="seed_recovery",
                    )
                    observation = self._acquire_k1(k1, adaptive=True)
                    if observation is not None:
                        observations.append(observation)
                        recovered_observation = True
                if not recovered_observation:
                    break
        try:
            plan = build_adaptive_plan(observations, self.adaptive_config)
        except ValueError as exc:
            if self.scan_strategy == "adaptive_quality":
                raise RuntimeError(
                    "Adaptive Quality could not find 3 usable seed observations "
                    f"for both planes: {exc}"
                ) from exc
            raise
        self._emit_adaptive_status(
            "Adapted ranges · "
            f"X [{plan.x.k1_from:.3g}, {plan.x.k1_to:.3g}] m⁻² · "
            f"Y [{plan.y.k1_from:.3g}, {plan.y.k1_to:.3g}] m⁻²",
            adaptive_stage="adapt_range",
            adaptive_plan={
                "x": [plan.x.k1_from, plan.x.k1_to],
                "y": [plan.y.k1_from, plan.y.k1_to],
            },
        )
        for index, k1 in enumerate(plan.new_values, 1):
            if not self.is_running:
                return
            self._emit_adaptive_status(
                f"Refine {index}/{len(plan.new_values)} · K₁ = {k1:g} m⁻²",
                adaptive_stage="refine",
            )
            observation = self._acquire_k1(k1, adaptive=True)
            if observation is not None:
                observations.append(observation)
        if len({round(point.k1, 12) for point in observations}) < 3:
            raise RuntimeError("Adaptive scan has fewer than 3 valid unique K₁ values.")

        validation = validate_adaptive_scan(observations, self.adaptive_config)
        supplement_values = validation.new_values
        if supplement_values:
            self._emit_adaptive_status(
                "Validation supplement · "
                f"X: {_display_fit_status(validation.x.status)} · "
                f"Y: {_display_fit_status(validation.y.status)}",
                adaptive_stage="validation_supplement",
                plane_validation=validation.as_dict(),
            )
            for index, k1 in enumerate(supplement_values, 1):
                if not self.is_running:
                    return
                self._emit_adaptive_status(
                    f"Validate {index}/{len(supplement_values)} "
                    f"· K₁ = {k1:g} m⁻²",
                    adaptive_stage="validation_supplement",
                )
                observation = self._acquire_k1(k1, adaptive=True)
                if observation is not None:
                    observations.append(observation)
            validation = validate_adaptive_scan(observations, self.adaptive_config)

        quality_supplement_attempted = []
        if self.scan_strategy == "adaptive_quality":
            final_windows = build_final_fit_windows(observations, self.adaptive_config)
            remaining = MAX_QUALITY_SUPPLEMENT_POINTS
            while remaining > 0 and (
                final_window_point_count(observations, final_windows.x, self.adaptive_config)
                < MIN_FINAL_POINTS_PER_PLANE
                or final_window_point_count(observations, final_windows.y, self.adaptive_config)
                < MIN_FINAL_POINTS_PER_PLANE
            ):
                candidates = quality_supplement_values(
                    observations,
                    self.adaptive_config,
                    excluded_values=quality_supplement_attempted,
                    max_new_points=remaining,
                )
                if not candidates:
                    break
                acquired = False
                for k1 in candidates:
                    if not self.is_running:
                        return
                    quality_supplement_attempted.append(k1)
                    self._emit_adaptive_status(
                        "Quality supplement "
                        f"{len(quality_supplement_attempted)}/{MAX_QUALITY_SUPPLEMENT_POINTS} "
                        f"· K₁ = {k1:g} m⁻²",
                        adaptive_stage="quality_supplement",
                    )
                    observation = self._acquire_k1(k1, adaptive=True)
                    if observation is not None:
                        observations.append(observation)
                        acquired = True
                remaining = MAX_QUALITY_SUPPLEMENT_POINTS - len(
                    quality_supplement_attempted
                )
                if not acquired:
                    break
                final_windows = build_final_fit_windows(
                    observations,
                    self.adaptive_config,
                )
            validation = validate_adaptive_scan(observations, self.adaptive_config)
        else:
            final_windows = None

        validation_payload = validation.as_dict()
        validation_payload["supplement_attempted"] = list(supplement_values)
        if final_windows is not None:
            quality_counts = {
                "minimum": MIN_FINAL_POINTS_PER_PLANE,
                "x": final_window_point_count(
                    observations,
                    final_windows.x,
                    self.adaptive_config,
                ),
                "y": final_window_point_count(
                    observations,
                    final_windows.y,
                    self.adaptive_config,
                ),
                "supplement_attempted": list(quality_supplement_attempted),
                "supplement_limit": MAX_QUALITY_SUPPLEMENT_POINTS,
            }
            validation_payload["quality_points"] = quality_counts
            for plane in ("x", "y"):
                validation_payload[plane]["quality_points"] = quality_counts[plane]
                validation_payload[plane]["minimum_quality_points"] = (
                    MIN_FINAL_POINTS_PER_PLANE
                )
                if quality_counts[plane] < MIN_FINAL_POINTS_PER_PLANE:
                    validation_payload[plane]["status"] = "insufficient_quality_points"
                    validation_payload[plane]["message"] = (
                        f"only {quality_counts[plane]} quality-approved unique K₁ points "
                        f"are available; at least {MIN_FINAL_POINTS_PER_PLANE} are required"
                    )
        self.adaptive_plane_validation = validation_payload
        self._emit_adaptive_status(
            "Adaptive validation · "
            f"X: {_display_fit_status(validation.x.status)} · "
            f"Y: {_display_fit_status(validation.y.status)}",
            adaptive_stage="validate",
            plane_validation=validation_payload,
        )
        fit_x = final_windows.x if final_windows is not None else plan.x
        fit_y = final_windows.y if final_windows is not None else plan.y
        if isinstance(self.scan_metadata, dict):
            self.scan_metadata["adaptive_result"] = {
                "x_range": [fit_x.k1_from, fit_x.k1_to],
                "y_range": [fit_y.k1_from, fit_y.k1_to],
                "x_waist_k1": fit_x.waist_k1,
                "y_waist_k1": fit_y.waist_k1,
                "x_method": fit_x.method,
                "y_method": fit_y.method,
                "seed_x_range": [plan.x.k1_from, plan.x.k1_to],
                "seed_y_range": [plan.y.k1_from, plan.y.k1_to],
                "seed_recovery_values": list(recovery_values),
                "quality_supplement_values": list(quality_supplement_attempted),
                "minimum_final_points_per_plane": MIN_FINAL_POINTS_PER_PLANE,
                "max_quality_supplement_points": MAX_QUALITY_SUPPLEMENT_POINTS,
                "validation_reserved_points": plan.validation_reserved_points,
                "valid_unique_k1": len(observations),
            }
            self.scan_metadata["plane_validation"] = validation_payload
            self.scan_metadata["point_quality"] = list(self.point_quality)

    def _restore_point_quality_for_recalculation(self):
        total = len(self.k1l)
        if self.scan_strategy != "adaptive_quality":
            self.x_quality_usable = [True] * total
            self.y_quality_usable = [True] * total
            return
        metadata = self.scan_metadata if isinstance(self.scan_metadata, Mapping) else {}
        entries = metadata.get("point_quality")
        if not isinstance(entries, list):
            raise RuntimeError("Adaptive Quality scan metadata has no point_quality records.")

        self.x_quality_usable, self.y_quality_usable = restore_scan_quality(self.k1l, entries)

    def run(self):
        from contextlib import nullcontext
        from half_linac.src.apps.emit_measure.control import emittance_lease
        lease = (nullcontext() if self.recal else
                 emittance_lease(self.app_context, self.control_lease))
        try:
            with lease:
                self._run_scan_locked()
        except Exception as exc:
            self.terminal_result.update(error=str(exc), fatal=True)
            self.trigger.emit({"error": str(exc)})

    def _run_scan_locked(self):
        tmp = {"method": None}
        iniK1 = None
        try:
            if self.recal == False:
                require_workflow_write_allowed(
                    self.app_context,
                    "emit_measure",
                    "Emit measurement scan",
                )
                if self.capture_line:
                    snapshot = twiss_snapshot.capture_baseline(
                        self.app_context, self.model_snapshot_metadata, (self.quad_name, self.flag_name),
                        self.capture_line, read_many=_read_full_line_k1)
                    self.scan_metadata["full_line_snapshot"] = snapshot
                    self.trigger.emit({"full_line_snapshot": snapshot})
                    if not self.is_running:
                        return
                self.k1l =[]
                self.sigxl = []
                self.sigyl = []
                self.x_quality_usable = []
                self.y_quality_usable = []
                self.point_quality = []
                for monitor in self.charge_monitors:
                    monitor.prepare(epics.PV)

                iniK1 = epics.caget(self.quadPV)
                if iniK1 is None:
                    raise RuntimeError(f"Failed to read initial quad value from {self.quadPV}.")
                scan_limit = effective_k1_scan_limit(
                    self.app_context,
                    self.quad_name,
                    self.k1_from,
                    self.k1_end,
                    self.k1_mode,
                    self.k1_unit,
                    iniK1,
                )
                assert scan_limit.low is not None and scan_limit.high is not None
                self.k1_from, self.k1_end = scan_limit.low, scan_limit.high
                self.effective_k1_limit = scan_limit
                if self.archive_beam_sizes or self.save_raw_frames:
                    self._prepare_scan_archive()
                if self.scan_strategy in ADAPTIVE_SCAN_STRATEGIES:
                    adaptive_limit = effective_k1_scan_limit(
                        self.app_context,
                        self.quad_name,
                        self.adaptive_config.k1_min,
                        self.adaptive_config.k1_max,
                        self.k1_mode,
                        self.k1_unit,
                        iniK1,
                    )
                    assert adaptive_limit.low is not None and adaptive_limit.high is not None
                    self.adaptive_config = replace(
                        self.adaptive_config,
                        k1_min=adaptive_limit.low,
                        k1_max=adaptive_limit.high,
                    )
                    self.effective_k1_limit = adaptive_limit
                    self._run_adaptive_scan()
                else:
                    self._run_grid_scan()
                if not self.is_running:
                    print("Stop scan, quad is back to initial values, K1=", iniK1)
                    return

                self._emit_scan_progress(stage="finalizing")
                print("Scan finished, quad is back to initial values, K1=",iniK1)

                if self.charge_monitors:
                    primary_monitor, *additional_monitors = self.charge_monitors
                    charge_summary = primary_monitor.summary()
                    self.terminal_result["charge_summary"] = deepcopy(charge_summary)
                    self.scan_metadata = dict(self.scan_metadata or {})
                    self.scan_metadata["charge_monitor"] = deepcopy(charge_summary)
                    if additional_monitors:
                        summaries = {monitor.element_id: monitor.summary()
                                     for monitor in additional_monitors}
                        self.terminal_result["additional_charge_summaries"] = deepcopy(summaries)
                        self.scan_metadata["additional_charge_monitors"] = deepcopy(summaries)
                txt = np.matrix([self.k1l,self.sigxl,self.sigyl]).transpose()
                self._write_scan_results(txt)
            
            elif self.recal == True:
                if self.recal_points is not None:
                    print(f"Loading {len(self.recal_points)} enabled scan points from table ...")
                    data = np.asarray(self.recal_points, dtype=float)
                else:
                    source_path = self.scan_results_path
                    print(f"Loading {source_path} ...")
                    if not source_path.exists():
                        raise RuntimeError(f"{source_path} not found. Run a scan before recalculating.")
                    with open(source_path,"r") as f:
                        data = np.loadtxt(f, ndmin=2)
                if data.ndim != 2 or data.shape[1] < 3:
                    raise RuntimeError("Scan data must contain K₁, σₓ, and σᵧ columns.")
                self.k1l   = data[:,0]
                self.sigxl = data[:,1]   #[mm]
                self.sigyl = data[:,2]   #[mm]
                self._restore_point_quality_for_recalculation()
                if len(self.k1l) < 3:
                    raise RuntimeError("At least 3 scan points are required for emit recalculation.")

            else:
                raise RuntimeError("self.recal should be True or False.")

            fit_summary = {}
            if not self.skip_parabolic:
                # Parabolic fitting method
                # ========================
                # get the transfer matrix of (exit of quad-to-flag)
                trans = transfer(
                    self.EnergyMeV,
                    app_context=self.app_context,
                    model_line=self.model_line,
                    lattice_overrides=self.model_lattice_overrides,
                )
                mat = trans.get_map(
                    self.quad_name,
                    self.flag_name,
                    twiss_only=True,
                )
                self.quad_length = trans.get_lattice_float(self.quad_name, "L")

                m11 = mat[0,0]
                m12 = mat[0,1]
                m33 = mat[2,2]
                m34 = mat[2,3]
                k1_array = np.asarray(self.k1l, dtype=float)
                polynomial_design = np.column_stack(
                    (np.ones_like(k1_array), k1_array, k1_array**2)
                )
                tmp["method"] = "parabolic"
                for plane, widths, sign, m1, m2 in (
                    ("xplane", self.sigxl, 1, m11, m12),
                    ("yplane", self.sigyl, -1, m33, m34),
                ):
                    indices, selection = self._least_squares_selection(
                        k1_array, polynomial_design, plane
                    )
                    tmp[plane] = self._parabolic_plane_result(
                        sign * k1_array[indices], np.asarray(widths)[indices], m1, m2, plane
                    )
                    tmp[plane]["fit_selection"] = selection

                parabolic_summary = _method_fit_summary("parabolic", tmp["xplane"], tmp["yplane"])
                fit_summary["parabolic"] = parabolic_summary
                tmp["fit_summary"] = parabolic_summary
                self.trigger.emit(tmp)
                if not self._sleep_or_stop(2):
                    return
                print(f"Parabolic fitting finished: {parabolic_summary['status']}")

            # Least squares method
            # ========================
            tmpx, tmpy = self.leastSquare()
            
            # X-plane
            tmp["method"]    = "leastSquares"

            tmpxx = self._plane_result_payload(tmpx)
            tmp["xplane"] = tmpxx

            # Y-plane
            tmpyy = self._plane_result_payload(tmpy)
            tmp["yplane"] = tmpyy
            least_squares_summary = _method_fit_summary("leastSquares", tmpxx, tmpyy)
            self._attach_adaptive_plane_validation(
                least_squares_summary,
                {"xplane": tmpxx, "yplane": tmpyy},
            )
            fit_summary["leastSquares"] = least_squares_summary
            tmp["fit_summary"] = least_squares_summary
            tmp["all_fit_summary"] = fit_summary

            self.terminal_result.update(deepcopy(tmp))
            self.trigger.emit(tmp)
            self._write_scan_fit_summary(fit_summary)
            print(f"leastSquare finished: {least_squares_summary['status']}")
           
            print("Program finished !")
        except Exception as exc:
            self.terminal_result["error"] = str(exc)
            self.terminal_result["fatal"] = True
            self.trigger.emit({"error": str(exc)})
        finally:
            try:
                self._restore_quad(iniK1)
                self.terminal_result["restored"] = True
            except Exception as exc:
                self.terminal_result.update(restored=False, restore_error=str(exc))
                self.trigger.emit({"error": f"Quadrupole restoration failed: {exc}"})
            if iniK1 is not None and self.scan_metadata_paths:
                for path in self.scan_metadata_paths:
                    try:
                        data = json.loads(path.read_text())
                        data["restore"] = dict(requested_k1=float(iniK1),
                                               write_completed=self.terminal_result.get("restored", False))
                        path.write_text(json.dumps(data, indent=2, sort_keys=True))
                    except (ValueError, OSError) as exc:
                        print(f"Cannot record restoration: {exc}")
            self.terminal_result["point_results"] = self.point_results
            self.terminal_result["archive"] = str(self.scan_results_path)
            if not self.is_running:
                self.terminal_result["error"] = "Scan stopped."

    # Method-1, least squares method
    # --------------------
    def _scan_archive_stem(self, *, with_microseconds=False):
        time_format = "%Y%m%d_%H%M%S_%f" if with_microseconds else "%Y%m%d_%H%M%S"
        timestamp = datetime.now().strftime(time_format)
        quad = "".join(ch if ch.isalnum() or ch in ("-", "_") else "_" for ch in self.quad_name)
        flag = "".join(ch if ch.isalnum() or ch in ("-", "_") else "_" for ch in self.flag_name)
        prefix = "" if self.scan_archive_dir.name == "quad_scan" else "scan_"
        return f"{prefix}{timestamp}_{quad}_{flag}"

    def _prepare_scan_archive(self):
        archive_dir = self.scan_archive_dir / self._scan_archive_stem(with_microseconds=True)
        archive_dir.mkdir(parents=True)
        if self.archive_beam_sizes:
            self.beam_sizes_path = archive_dir / BEAM_SIZES_FILENAME
            with self.beam_sizes_path.open("x", encoding="utf-8", newline="") as handle:
                csv.writer(handle).writerow((
                    "k1", "sample", "attempt", "sample_time",
                    "local_sigx_mm", "local_sigy_mm", "published_sigx_mm", "published_sigy_mm",
                ))
        if self.save_raw_frames:
            self.raw_archive_dir = archive_dir / "frames"
            self.raw_archive_dir.mkdir()
            self.raw_frame_index = self.raw_archive_dir / "index.jsonl"
            self.raw_frame_index.touch(exist_ok=False)
            print(f"Saving raw scan frames to {self.raw_archive_dir}")
        metadata = dict(
            self.scan_metadata or {},
            created_at=datetime.now().isoformat(timespec="seconds"),
        )
        if self.scan_archive_dir.name == "quad_scan":
            metadata["scan_archive"] = f"quad_scan/{archive_dir.name}"
        self._write_archive_metadata(archive_dir, metadata)
        self.scan_run_dir = archive_dir

    def _record_beam_sizes(self, point, sample_number, attempt):
        sample_time = datetime.now().astimezone().isoformat(timespec="milliseconds")
        fit = point["beam_fit"]
        local_sizes = (None, None)
        if fit is not None:
            local_sizes = tuple(
                _finite_float_or_none(projection.sigma_abs) if projection.valid else None
                for projection in (fit.x_projection, fit.y_projection)
            )
        with self.beam_sizes_path.open("a", encoding="utf-8", newline="") as handle:
            csv.writer(handle).writerow((
                float(point["k1"]), sample_number, attempt, sample_time,
                *local_sizes, *point["size_pv"],
            ))

    def _write_archive_metadata(self, archive_dir, metadata):
        metadata = dict(metadata)
        if self.beam_sizes_path is not None:
            metadata["beam_sizes_file"] = self.beam_sizes_path.name
        if self.raw_frame_index is not None:
            metadata["raw_frame_index"] = self.raw_frame_index.relative_to(archive_dir).as_posix()
        (archive_dir / METADATA_FILENAME).write_text(
            json.dumps(metadata, indent=2, sort_keys=True), encoding="utf-8"
        )

    def _write_scan_results(self, data):
        data = np.asarray(data, dtype=float)
        metadata = dict(self.scan_metadata or {})
        if self.beam_width_method in WINDOWED_RMS and self.beam_size_source == LOCAL_FIT:
            metadata["point_quality"] = list(self.point_quality)
        metadata.update(
            {
                "schema_version": SCAN_DATA_SCHEMA_VERSION,
                "created_at": datetime.now().isoformat(timespec="seconds"),
                "points": int(data.shape[0]),
                "columns": ["k1", "sigx", "sigy"],
            }
        )

        archive_dir = self.scan_run_dir or self.scan_archive_dir / self._scan_archive_stem(
            with_microseconds=self.scan_archive_dir.name == "quad_scan")
        if self.scan_archive_dir.name == "quad_scan":
            metadata["scan_archive"] = f"quad_scan/{archive_dir.name}"
        self.scan_latest_dir.mkdir(parents=True, exist_ok=True)
        np.savetxt(self.scan_results_path, data, fmt="%.17e")
        metadata_text = json.dumps(metadata, indent=2, sort_keys=True)
        self.scan_results_meta_path.write_text(metadata_text, encoding="utf-8")

        archive_dir.mkdir(parents=True, exist_ok=True)
        archive_path = archive_dir / SCAN_RESULTS_FILENAME
        archive_meta_path = archive_dir / METADATA_FILENAME
        np.savetxt(archive_path, data, fmt="%.17e")
        self._write_archive_metadata(archive_dir, metadata)
        self.scan_metadata_paths = [
            self.scan_results_meta_path,
            archive_meta_path,
        ]
        print(f"Saved latest scan results: {self.scan_results_path}")
        print(f"Saved scan archive: {archive_path}")

    def _write_scan_fit_summary(self, fit_summary):
        if not self.scan_metadata_paths:
            return
        analysis = None
        if self.psf_inputs and self.psf_fwhm_um:
            analysis = _psf_analysis(self.psf_inputs, self.psf_fwhm_um)
        for metadata_path in self.scan_metadata_paths:
            try:
                metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
            except (OSError, json.JSONDecodeError):
                metadata = {}
            metadata["fit_summary"] = fit_summary
            if analysis:
                metadata["psf_analysis"] = analysis
            if self.final_plane_validation is not None:
                metadata["plane_validation"] = self.final_plane_validation
            metadata["fit_summary_updated_at"] = datetime.now().isoformat(timespec="seconds")
            metadata_path.write_text(
                json.dumps(metadata, indent=2, sort_keys=True),
                encoding="utf-8",
            )

    def _attach_adaptive_plane_validation(self, fit_summary, plane_payloads):
        validation = self.adaptive_plane_validation
        if self.scan_strategy not in ADAPTIVE_SCAN_STRATEGIES or not isinstance(validation, Mapping):
            return

        final = {"status": "unresolved"}
        validated_count = 0
        for plane_key, coverage_key in (("xplane", "x"), ("yplane", "y")):
            coverage = validation.get(coverage_key, {})
            reconstruction = fit_summary.get(plane_key, {})
            coverage_status = str(coverage.get("status", "unresolved"))
            reconstruction_status = str(reconstruction.get("status", "unresolved"))
            if coverage_status == "validated" and reconstruction_status == "valid":
                final_status = "validated"
                validated_count += 1
            elif reconstruction_status != "valid":
                final_status = reconstruction_status
            else:
                final_status = coverage_status

            plane_validation = dict(coverage)
            plane_validation.update(
                {
                    "status": final_status,
                    "coverage_status": coverage_status,
                    "reconstruction_status": reconstruction_status,
                }
            )
            final[coverage_key] = plane_validation
            reconstruction["validation_status"] = final_status
            reconstruction["coverage_status"] = coverage_status
            reconstruction["coverage_message"] = str(coverage.get("message", "") or "")
            reconstruction["coverage_warnings"] = list(coverage.get("warnings", ()))
            raw_payload = plane_payloads[plane_key]
            raw_payload["validation_status"] = final_status
            raw_payload["coverage_status"] = coverage_status
            raw_payload["coverage_message"] = reconstruction["coverage_message"]
            raw_payload["coverage_warnings"] = reconstruction["coverage_warnings"]

        if validated_count == 2:
            quality_status = "validated"
        elif validated_count == 1:
            quality_status = "partial"
        else:
            quality_status = "unresolved"
        final["status"] = quality_status
        final["supplement_attempted"] = list(validation.get("supplement_attempted", ()))
        fit_summary["quality_status"] = quality_status
        fit_summary["plane_validation"] = final
        self.final_plane_validation = final

    def _plane_result_payload(self, result):
        payload = {
            "status": getattr(result, "status", _status_from_plane_result(result)),
            "message": getattr(result, "message", ""),
            "ex": result.ex,
            "exn": result.exn,
            "beta": result.beta,
            "alpha": result.alpha,
            "gamma": result.gamma,
        }
        for key in (
            "exn_raw",
            "determinant",
            "rank",
            "condition_number",
            "residual_rms",
            "solver",
            "fit_selection",
        ):
            value = getattr(result, key, None)
            if value is not None:
                payload[key] = value
        return payload

    def _parabolic_plane_result(self, k1l, sigxl, m11, m12, plane):
        try:
            return self.parabolicfitting(k1l, sigxl, m11, m12)
        except Exception as exc:
            print(f"Warning: parabolic fitting failed for {plane}: {exc}")
            return _invalid_plane_result("fit_failed", str(exc))

    def leastSquare(self):
        k1l  = np.asarray(self.k1l, dtype=float)
        sigx = np.array(self.sigxl)    #[mm]
        sigy = np.array(self.sigyl)    #[mm]
        
        sigxx = sigx**2
        sigyy = sigy**2
        
        A0_x = []
        A0_y = []
        trans = transfer(
            self.EnergyMeV,
            app_context=self.app_context,
            model_line=self.model_line,
            lattice_overrides=self.model_lattice_overrides,
        )
        for k1 in k1l:
            # get the transfer map 
            mat = trans.get_map(
                self.quad_name,
                self.flag_name,
                k1=k1,
                seq="ent2exit",
                twiss_only=True,
            )
            
            # X-plane
            A11 = mat[0,0]**2
            A12 = 2*mat[0,0]*mat[0,1]
            A13 = mat[0,1]**2
            A0_x.append((A11, A12, A13))

            # Y-plane
            A11 = mat[2,2]**2
            A12 = 2*mat[2,2]*mat[2,3]
            A13 = mat[2,3]**2
            A0_y.append((A11, A12, A13))

        A0_x = np.asarray(A0_x, dtype=float)
        A0_y = np.asarray(A0_y, dtype=float)
        x_indices, x_selection = self._least_squares_selection(k1l, A0_x, "xplane")
        y_indices, y_selection = self._least_squares_selection(k1l, A0_y, "yplane")

        x_fit = A0_x[x_indices], k1l[x_indices], sigxx[x_indices]
        y_fit = A0_y[y_indices], k1l[y_indices], sigyy[y_indices]
        tmpx = self._solveMat(*x_fit)
        tmpy = self._solveMat(*y_fit)
        tmpx.fit_selection = x_selection
        tmpy.fit_selection = y_selection
        if self.beam_size_source == LOCAL_FIT and self.beam_width_method == "Gaussian fit":
            self.psf_inputs = {
                "energy_mev": self.EnergyMeV,
                "xplane": (*x_fit, x_selection),
                "yplane": (*y_fit, y_selection),
            }

        return tmpx,tmpy

    def _least_squares_selection(self, k1l, design, plane):
        all_indices = np.arange(len(k1l), dtype=int)
        if self.scan_strategy not in ADAPTIVE_SCAN_STRATEGIES:
            return all_indices, scanThread._fit_selection_payload(
                k1l,
                all_indices,
                status="all_points",
                requested_range=None,
            )

        metadata = self.scan_metadata if isinstance(self.scan_metadata, Mapping) else {}
        adaptive_result = metadata.get("adaptive_result")
        range_key = "x_range" if plane == "xplane" else "y_range"
        raw_range = adaptive_result.get(range_key) if isinstance(adaptive_result, Mapping) else None
        if not isinstance(raw_range, (list, tuple)) or len(raw_range) != 2:
            if self.scan_strategy == "adaptive_quality":
                return np.asarray([], dtype=int), scanThread._fit_selection_payload(
                    k1l,
                    np.asarray([], dtype=int),
                    status="missing_window",
                    requested_range=None,
                )
            return all_indices, scanThread._fit_selection_payload(
                k1l,
                all_indices,
                status="missing_window_all_points",
                requested_range=None,
            )

        lower, upper = sorted(float(value) for value in raw_range)
        tolerance = 0.0
        adaptive_metadata = metadata.get("adaptive")
        if isinstance(adaptive_metadata, Mapping):
            tolerance = max(0.0, float(adaptive_metadata.get("reuse_tolerance", 0.0)))
        quality_mask = np.ones(len(k1l), dtype=bool)
        if self.scan_strategy == "adaptive_quality":
            quality_values = (
                getattr(self, "x_quality_usable", ())
                if plane == "xplane"
                else getattr(self, "y_quality_usable", ())
            )
            if len(quality_values) != len(k1l):
                quality_mask[:] = False
            else:
                quality_mask = np.asarray(quality_values, dtype=bool)
        selected = set(
            np.flatnonzero(
                (k1l >= lower - tolerance)
                & (k1l <= upper + tolerance)
                & quality_mask
            ).tolist()
        )

        outside_groups = []
        for value in sorted(set(float(item) for item in k1l)):
            group = np.flatnonzero(
                np.isclose(k1l, value, rtol=0.0, atol=tolerance) & quality_mask
            ).tolist()
            if not group:
                continue
            if any(index in selected for index in group):
                continue
            distance = lower - value if value < lower else value - upper
            outside_groups.append((max(0.0, distance), value, group))
        outside_groups.sort(key=lambda item: (item[0], item[1]))

        expanded = False
        def usable_selection():
            unique = len(set(float(k1l[index]) for index in selected))
            minimum = MIN_FINAL_POINTS_PER_PLANE if self.scan_strategy == "adaptive_quality" else LEAST_SQUARES_REQUIRED_RANK
            return unique >= minimum and scanThread._fit_design_is_usable(design, selected)

        while not usable_selection():
            if not outside_groups:
                break
            _distance, _value, group = outside_groups.pop(0)
            selected.update(group)
            expanded = True

        indices = np.asarray(sorted(selected), dtype=int)
        usable = usable_selection()
        if usable:
            status = "expanded_window" if expanded else "window"
        else:
            status = "insufficient_window"
            indices = np.asarray([], dtype=int)
        return indices, scanThread._fit_selection_payload(
            k1l,
            indices,
            status=status,
            requested_range=(lower, upper),
        )

    @staticmethod
    def _fit_design_is_usable(design, selected):
        if len(selected) < LEAST_SQUARES_REQUIRED_RANK:
            return False
        rows = np.asarray(design, dtype=float)[sorted(selected)]
        if np.linalg.matrix_rank(rows) < LEAST_SQUARES_REQUIRED_RANK:
            return False
        singular_values = np.linalg.svd(rows, compute_uv=False)
        if not singular_values.size or singular_values[-1] <= 0:
            return False
        return float(singular_values[0] / singular_values[-1]) <= LEAST_SQUARES_MAX_CONDITION

    @staticmethod
    def _fit_selection_payload(k1l, indices, *, status, requested_range):
        selected_values = np.asarray(k1l, dtype=float)[indices]
        unique_values = sorted(set(float(value) for value in selected_values))
        payload = {
            "status": status,
            "points_used": int(len(indices)),
            "points_total": int(len(k1l)),
            "unique_k1_used": len(unique_values),
            "selected_k1": unique_values,
        }
        if requested_range is not None:
            payload["requested_range"] = [float(requested_range[0]), float(requested_range[1])]
        if unique_values:
            payload["actual_range"] = [unique_values[0], unique_values[-1]]
        return payload

    def _solveMat(self, A0, k1l, sigxx):
        return solve_beam_matrix(A0, k1l, sigxx, self.EnergyMeV, LEAST_SQUARES_MAX_CONDITION)

    # Method-2, parabolic fitting 
    #----------------------------------------
    def parabolicfitting(self, k1l, sigxl, m11, m12):
        # Exclusion and per-plane quality cuts can leave unequal sample counts.
        by_k1 = defaultdict(list)
        for k1, sigma in zip(k1l, sigxl, strict=True):
            by_k1[k1].append(sigma)
        if len(by_k1) < 3:
            return _invalid_plane_result("fit_failed", "Quadratic fit requires at least 3 distinct K₁ values.")

        k1_values = np.asarray(list(by_k1), dtype=float)
        mean_sigma = np.array([np.mean(group) for group in by_k1.values()])
        std_sigma = np.array([np.std(group) for group in by_k1.values()])

        if self.quad_length is None:
            trans = transfer(self.EnergyMeV, app_context=self.app_context)
            self.quad_length = trans.get_lattice_float(self.quad_name, "L")
        Lq = self.quad_length

        xx = -k1_values * float(Lq)
        yy = mean_sigma**2
        # Propagate the within-K₁ spread from σ (mm) to the plotted σ² (mm²).
        err_sigma_squared = 2 * mean_sigma * std_sigma

        # fitting with 2-nd curve
        # -------------------------
        def paraFunc(x,a,b,c):
            y = a*x**2+b*x+c
            return y
        popt,pcov = curve_fit(paraFunc,xx,yy)
        fit_yy = paraFunc(xx,popt[0],popt[1],popt[2])

        tmp = {}
        tmp["xx"]     = xx
        tmp["yy"]     = yy
        tmp["err"]    = err_sigma_squared
        tmp["fit_yy"] = fit_yy
        
        #plt.plot(xx,fit_yy,'--b',label='fitting-curve')
        #plt.legend()
        #plt.xlabel("-K1*Lq")
        #plt.ylabel("$sigx^2$")
        #plt.show()
        
        # calc to get twiss and emit 
        #=====================================
        a = popt[0]
        b = popt[1]
        c = popt[2]

        tmp["a"] = round(a,2)
        tmp["b"] = round(b,2)
        tmp["c"] = round(c,2)

        discriminant = float(4 * a * c - b**2)
        tmp["discriminant"] = discriminant
        if not math.isfinite(discriminant) or discriminant <= 0:
            tmp.update(
                _invalid_plane_result(
                    "non_physical",
                    "non-physical emittance discriminant "
                    f"4ac-b^2={discriminant:.6g}",
                )
            )
            return tmp
        if m12 == 0:
            tmp.update(
                _invalid_plane_result(
                    "failed",
                    "cannot solve emittance because transfer matrix m12 is zero",
                )
            )
            return tmp

        fac = math.sqrt(discriminant)
        ex    = fac/(2*m12**2)
        alpha = (-b+2*a*m11/m12)/fac
        beta  = 2*a/fac
        if not math.isfinite(beta) or beta == 0:
            tmp.update(_invalid_plane_result("failed", f"Invalid β = {beta}"))
            return tmp
        gamma = (1+alpha**2)/beta
        
        gam0 = self.EnergyMeV*1e6/ELECTRON_MASS_EV
        exn = ex*gam0
        
        #print("exn,beta,alpha,gamma",exn,beta,alpha,gamma)

        tmp["ex"]    = round(ex   ,4) 
        tmp["exn"]   = round(exn  ,2) 
        tmp["beta"]  = round(beta ,2)
        tmp["alpha"] = round(alpha,2)
        tmp["gamma"] = round(gamma,2)
        tmp["status"] = "valid"
        tmp["message"] = ""

        return tmp
    
    def stop(self):
        self.is_running = False

class transfer:
    def __init__(self,EnergyMeV=None, app_context=None, model_line=None, lattice_overrides=None):
        self.energy = EnergyMeV
        self.app_context = app_context or load_app_context("emit_measure")
        self.model_line = model_line
        self.lattice_overrides = lattice_overrides
        self.model_backend = build_model_backend(
            self.app_context,
            energy_mev=EnergyMeV,
            line_name=model_line,
        )

    def getTwiss1(self, quad1, quad2, twiss0, plane="xplane", inverse=False):
        return self.model_backend.get_twiss1(
            quad1,
            quad2,
            twiss0,
            plane=plane,
            inverse=inverse,
            lattice_overrides=self.lattice_overrides,
        )

    def getTwissProfile(self, quad1, quad2, twiss0, plane="xplane", inverse=False):
        return self.model_backend.get_twiss_profile(
            quad1,
            quad2,
            twiss0,
            plane=plane,
            inverse=inverse,
            lattice_overrides=self.lattice_overrides,
        )

    def get_map(self, elem1, elem2, k1=None, seq="exit2exit", twiss_only=False):
        return self.model_backend.get_map(
            elem1,
            elem2,
            k1=k1,
            lattice_overrides=self.lattice_overrides,
            seq=seq,
            twiss_only=twiss_only,
        )

    def get_lattice_float(self, element_id, field_name):
        element = self.model_backend.get_lattice_element(element_id)
        try:
            return float(element[field_name])
        except KeyError as exc:
            raise RuntimeError(
                f"Model backend lattice element {element_id!r} is missing {field_name!r}."
            ) from exc
        except (TypeError, ValueError) as exc:
            raise RuntimeError(
                f"Model backend lattice element {element_id!r}.{field_name} is not numeric."
            ) from exc

if __name__ == '__main__':
    app = QApplication(sys.argv)
    window = myWindow()
    window.show()
    sys.exit(app.exec_())
    
    # window.plot_beamprofile()
