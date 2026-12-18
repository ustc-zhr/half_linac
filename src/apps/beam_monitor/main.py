import sys
import time
import math
import threading
from datetime import datetime
from pathlib import Path
from tempfile import TemporaryDirectory

_REPO_BOOTSTRAP_ROOT = next(
    parent for parent in Path(__file__).resolve().parents if (parent / "repo_bootstrap.py").is_file()
)
if str(_REPO_BOOTSTRAP_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_BOOTSTRAP_ROOT))

from repo_bootstrap import ensure_repo_import_path

ensure_repo_import_path(__file__)

import numpy as np
from epics import PV, caget, caput
from PyQt5.QtCore import Qt, QTimer
from PyQt5.QtWidgets import (
    QApplication,
    QCheckBox,
    QComboBox,
    QDialog,
    QDoubleSpinBox,
    QFileDialog,
    QFrame,
    QGridLayout,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QMessageBox,
    QPushButton,
    QSizePolicy,
    QSpinBox,
    QStyle,
    QTextEdit,
    QToolButton,
    QToolTip,
    QVBoxLayout,
    QWidget,
)

from gui import Ui_Form
from mplwidget import MplWidget
from profile_runtime import resolve_beam_monitor_background_paths
from half_linac.src.shared.beam_diagnostics import (
    BEAM_IMAGE_COLORMAPS,
    DEFAULT_BEAM_IMAGE_COLORMAP,
    BackgroundStoreError,
    analyze_beam_image,
    load_background,
    save_background,
    ROIControl,
    resolve_image_display_scale,
    roi_extent,
)
from half_linac.src.shared.app_theme import resolve_initial_theme
from half_linac.src.shared.machine_profile import (
    MachineProfileError,
    RuntimeContextWidget,
    get_workflow,
    list_elements,
    load_app_context,
    resolve_app_runtime_paths,
    require_workflow_write_allowed,
    resolve_channel,
    resolve_element_image_geometry,
    resolve_write_target,
    workflow_writes_allowed,
)
from half_linac.src.shared.window_activation import install_qt_window_raise_handler


HEADER_ACTION_HEIGHT = 32
APP_DIR = Path(__file__).resolve().parent
IMAGE_PV_GET_TIMEOUT_S = 3.0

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
    "textedit_bg": "#10171c",
    "textedit_border": "#24343f",
    "textedit_fg": "#d7e2ea",
    "plot_card_bg": "#121a20",
    "plot_card_border": "#263640",
    "plot_bg": "#11181e",
    "plot_grid": "#2a3943",
    "plot_spine": "#445764",
    "plot_text": "#d7e2ea",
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
    "textedit_bg": "#fffdf9",
    "textedit_border": "#ddd4c8",
    "textedit_fg": "#304049",
    "plot_card_bg": "#f6f1e8",
    "plot_card_border": "#ddd2c4",
    "plot_bg": "#fffdf8",
    "plot_grid": "#ddd4c7",
    "plot_spine": "#b5aa9a",
    "plot_text": "#304049",
    "status_strip_bg": "#f7f1e8",
    "status_strip_border": "#ddd2c4",
    "status_separator": "#ddd4c7",
    "status_item_idle_bar": "#c8bfb3",
    "status_title_fg": "#7c7368",
    "metric_active_fg": "#2d7f6d",
    "metric_warning_fg": "#a97118",
    "metric_idle_fg": "#4e5a62",
}


def build_beam_monitor_theme(palette):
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

QFrame#plotCard, QFrame#controlCard, QFrame#resultCard {{
    background-color: {panel_bg};
    border: 1px solid {panel_border};
    border-radius: 14px;
}}

QWidget[role="controlSection"] {{
    background-color: transparent;
}}

QWidget#resultSection, QWidget#resultSection QLabel {{
    background-color: transparent;
}}

QLabel#summaryTitle {{
    background-color: transparent;
    color: {summary_title_fg};
    font-size: 22px;
    font-weight: 700;
    letter-spacing: 0.3px;
}}

QLabel#panelTitle {{
    background-color: transparent;
    border: none;
    color: {summary_title_fg};
    font-size: 15px;
    font-weight: 700;
}}

QLabel[role="sectionTitle"] {{
    background-color: transparent;
    color: {summary_title_fg};
    font-size: 13px;
    font-weight: 700;
}}

QLabel[role="field"] {{
    background-color: transparent;
    color: {muted_fg};
    font-size: 11px;
    font-weight: 600;
}}

QLabel[role="metricValue"] {{
    background-color: transparent;
    color: {summary_title_fg};
    font-size: 15px;
    font-weight: 700;
}}

QLabel[role="metricValue"][tone="active"] {{
    color: {metric_active_fg};
}}

QFrame#resultDivider {{
    background-color: {panel_border};
    border: none;
    min-width: 1px;
    max-width: 1px;
}}

QPushButton {{
    background-color: {button_bg};
    border: 1px solid {button_border};
    border-radius: 12px;
    color: {button_fg};
    padding: 8px 12px;
    min-height: 38px;
    font-size: 12px;
    font-weight: 700;
}}

QPushButton:hover {{
    background-color: {button_hover_bg};
}}

QPushButton:pressed {{
    background-color: {button_pressed_bg};
}}

QPushButton:disabled {{
    color: {button_disabled_fg};
    border-color: {button_disabled_border};
    background-color: {button_disabled_bg};
}}

QPushButton[compact="true"] {{
    padding: 5px 10px;
    min-height: 28px;
    font-size: 11px;
}}

QLineEdit, QComboBox, QSpinBox, QDoubleSpinBox {{
    background-color: {input_bg};
    border: 1px solid {input_border};
    border-radius: 10px;
    color: {input_fg};
    padding: 7px 10px;
    min-height: 18px;
    selection-background-color: {metric_active_fg};
}}

QFrame#plotCard QComboBox, QFrame#controlCard QLineEdit, QFrame#controlCard QComboBox,
QFrame#controlCard QPushButton, QPushButton#fullImageButton,
QPushButton#monitorToggleButton, QPushButton#saveRawFrameButton {{
    padding: 0px 10px;
    min-height: 30px;
    max-height: 30px;
    border-radius: 8px;
    font-size: 12px;
}}

QFrame#controlCard QLabel[role="field"], QFrame#controlCard QCheckBox {{
    font-size: 12px;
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

QFileDialog, QMessageBox {{
    background-color: {window_bg};
    color: {window_fg};
}}

QFileDialog QLabel, QMessageBox QLabel {{
    background: transparent;
    color: {window_fg};
}}

QFileDialog QAbstractItemView, QFileDialog QLineEdit, QFileDialog QComboBox {{
    background-color: {input_bg};
    alternate-background-color: {panel_bg};
    color: {input_fg};
    selection-background-color: {input_border};
    selection-color: {input_fg};
}}

QFileDialog QToolButton:hover, QFileDialog QToolButton:checked {{
    background-color: {button_hover_bg};
}}

QCheckBox {{
    background-color: transparent;
    color: {window_fg};
    spacing: 8px;
}}

QCheckBox::indicator {{
    width: 16px;
    height: 16px;
    border: 1px solid {panel_border};
    border-radius: 4px;
    background-color: {input_bg};
}}

QCheckBox::indicator:checked {{
    background-color: {metric_active_fg};
    border: 2px solid {window_fg};
}}

QTextEdit {{
    background-color: {textedit_bg};
    border: 1px solid {textedit_border};
    border-radius: 12px;
    color: {textedit_fg};
    padding: 10px;
    font-size: 12px;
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

QToolButton#settingsToggleButton {{
    background-color: {button_bg};
    border: 1px solid {button_border};
    border-radius: 8px;
    color: {button_fg};
    min-width: 86px;
    min-height: 28px;
    max-height: 28px;
    padding: 0 10px;
    font-weight: 600;
}}

QToolButton#settingsToggleButton:hover {{
    background-color: {button_hover_bg};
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
    font-size: 14px;
    font-weight: 700;
}}
QLabel[role="value"][tone="success"] {{
    color: {status_tone_success_fg};
    background: transparent;
    border: none;
    font-size: 14px;
    font-weight: 700;
}}
QLabel[role="value"][tone="warning"] {{
    color: {status_tone_warning_fg};
    background: transparent;
    border: none;
    font-size: 14px;
    font-weight: 700;
}}
""".format_map(theme_values)


class BeamStatusStrip(QWidget):
    def __init__(self, parent=None):
        super().__init__(parent)
        self._items = {}
        self.setObjectName("statusStrip")

        layout = QHBoxLayout(self)
        layout.setContentsMargins(10, 6, 10, 6)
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
        container.setMinimumWidth(120)

        inner = QVBoxLayout(container)
        inner.setContentsMargins(10, 0, 8, 0)
        inner.setSpacing(2)

        title_label = QLabel(title, container)
        title_label.setProperty("role", "title")
        value_label = QLabel(value, container)
        value_label.setProperty("role", "value")
        value_label.setProperty("tone", "subtle")
        value_label.setWordWrap(True)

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

    def set_item(self, key, text, tone="subtle"):
        item = self._items.get(key)
        if item is None:
            return
        container, value_label = item
        container.setProperty("tone", tone)
        value_label.setProperty("tone", tone)
        value_label.setText(text)
        self._refresh_tone(container, value_label)

    @staticmethod
    def _refresh_tone(container, value_label):
        container.style().unpolish(container)
        container.style().polish(container)
        value_label.style().unpolish(value_label)
        value_label.style().polish(value_label)
        container.update()
        value_label.update()


class myWindow(QWidget, Ui_Form):
    """
    Beam monitor with VM-safe shell and offline-friendly status handling.
    """

    def __init__(self):
        super().__init__()
        self.setupUi(self)
        install_qt_window_raise_handler(self)
        self.app_context = load_app_context("beam_monitor")
        self.machine_profile = self.app_context.profile
        self.control_backend = self.app_context.control_backend.name
        self.beam_monitor_config = get_workflow(self.machine_profile, "beam_monitor")
        self.image_flip_y = False
        self.flag_elements = list_elements(
            self.app_context,
            kind="flag",
            logical_channel="image",
            control_backend=self.control_backend,
        )
        self.flag_ids = [element.id for element in self.flag_elements]

        self.current_theme = resolve_initial_theme()
        self.is_timer_running = True
        self._pv_available = False
        self._pv_error = None
        self._profile_warning = None
        self._profile_status_text = "Waiting"
        self._profile_status_tone = "subtle"
        self._write_block_notice = None
        self.tmppv = self.flag_ids[0] if self.flag_ids else ""
        self._pixel_geometry_flag_id = None
        self._image_pv = None
        self._image_pv_name = None
        self._image_cache_lock = threading.Lock()
        self._image_cache_value = None
        self._image_cache_time = None
        self._image_cache_pv_name = None
        self._displayed_raw_frame = None
        self._size_pvs = (None, None)
        self._size_pv_names = (None, None)
        self.size_pv_sigx = None
        self.size_pv_sigy = None
        self.background_image = None
        self.background_metadata = {}
        self.background_image_path = None
        self.background_flag_id = None
        self.subtract_background_enabled = False
        self.background_dialog = None
        self.background_preview = None
        self.display_settings_dialog = None
        self.fit_intensity_checkbox = None
        self.fit_uses_vmin = False
        self.log_intensity_enabled = False
        self.show_colorbar_enabled = False
        self._image_display_warning = None
        self.roi_dialog = None
        self.roi_control = None
        self.roi_status_label = None

        self.h = None
        self.colorbar = None
        self.sigx = None
        self.sigy = None

        self._configure_pixel_geometry(self.tmppv)

        self._configure_window()
        self._build_shell()
        self._configure_default_state()
        self._connect_signals()

        self.timer = QTimer(self)
        self.timer.timeout.connect(self.plot_beamprofile)
        self.timer.start(1000)

        self._draw_placeholder_plot("Beam Profile")
        self._refresh_status()
        self.plot_beamprofile()

    def _configure_window(self):
        self.setWindowTitle(f"{self.machine_profile.machine.display_name} Beam Monitor")
        self.resize(1120, 920)
        self.setMinimumSize(900, 760)
        self._apply_theme()

    def _build_shell(self):
        self.verticalLayout_3.setContentsMargins(10, 10, 10, 10)
        self.verticalLayout_3.setSpacing(12)
        self.verticalLayout_2.setContentsMargins(0, 0, 0, 0)
        self.verticalLayout_2.setSpacing(12)
        self.verticalLayout_2.setStretch(0, 7)
        self.verticalLayout_2.setStretch(1, 0)
        self.widget_2.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Maximum)

        self._build_summary_panel()
        self._build_plot_card()
        self._build_control_workspace()

    def _build_summary_panel(self):
        panel = QFrame(self)
        panel.setObjectName("summaryPanel")
        panel.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Maximum)

        outer_layout = QVBoxLayout(panel)
        outer_layout.setContentsMargins(14, 12, 14, 12)
        outer_layout.setSpacing(8)

        header_layout = QHBoxLayout()
        header_layout.setContentsMargins(0, 0, 0, 0)
        header_layout.setSpacing(12)

        title = QLabel("Beam Monitor", panel)
        title.setObjectName("summaryTitle")
        header_layout.addWidget(title)
        header_layout.addStretch(1)

        header_layout.addWidget(
            RuntimeContextWidget(
                machine_id=self.machine_profile.machine.id,
                machine_display_name=self.machine_profile.machine.display_name,
                control_backend=self.control_backend,
                parent=panel,
            )
        )

        self.theme_toggle_button = QToolButton(panel)
        self.theme_toggle_button.setObjectName("themeToggleButton")
        self.theme_toggle_button.setFixedSize(HEADER_ACTION_HEIGHT, HEADER_ACTION_HEIGHT)
        self.theme_toggle_button.clicked.connect(self._toggle_theme)
        header_layout.addWidget(self.theme_toggle_button)

        outer_layout.addLayout(header_layout)

        self.status_panel = BeamStatusStrip(panel)
        self.status_panel.add_item("flag", "FLAG", self.tmppv or "--")
        self.status_panel.add_item("acq", "ACQ", "Running")
        self.status_panel.add_item("profile", "PROFILE", "Waiting")
        self.status_panel.finish()
        self.status_panel.apply_theme(self._palette())
        self.status_panel.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Fixed)
        self.status_panel.setFixedHeight(self.status_panel.sizeHint().height())
        self._update_theme_toggle_button()

        outer_layout.addWidget(self.status_panel)
        self.verticalLayout_3.insertWidget(0, panel)

    def _build_plot_card(self):
        self.verticalLayout_2.removeWidget(self.widget)

        card = QFrame(self)
        card.setObjectName("plotCard")
        card.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Expanding)

        layout = QVBoxLayout(card)
        layout.setContentsMargins(12, 12, 12, 12)
        layout.setSpacing(10)

        title = QLabel("Beam Profile", card)
        title.setObjectName("panelTitle")
        title.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Fixed)
        heading = QHBoxLayout()
        heading.setSpacing(8)
        heading.addWidget(title)
        heading.addStretch(1)
        self.label_10.setText("Flag")
        self.label_10.setProperty("role", "field")
        heading.addWidget(self.label_10)
        heading.addWidget(self.flag_selec)
        layout.addLayout(heading, 0)
        self.widget.setMinimumHeight(380)
        self.widget.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Expanding)
        self.widget.canvas.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Expanding)
        self.widget.layout().setStretch(0, 0)
        self.widget.layout().setStretch(1, 1)
        layout.addWidget(self.widget, 1)

        self.verticalLayout_2.insertWidget(0, card, 2)
        self.plot_card = card

    def _build_control_workspace(self):
        self.widget_2.setObjectName("workspacePanel")
        self.control_grid = QVBoxLayout(self.widget_2)
        self.control_grid.setContentsMargins(0, 0, 0, 0)
        self.control_grid.setSpacing(8)

        def group(parent, *widgets):
            panel = QWidget(parent)
            panel.setSizePolicy(QSizePolicy.Fixed, QSizePolicy.Fixed)
            panel.setObjectName("controlGroup")
            panel.setStyleSheet("QWidget#controlGroup, QWidget#controlGroup QLabel { background: transparent; }")
            row = QHBoxLayout(panel)
            row.setContentsMargins(0, 0, 0, 0)
            row.setSpacing(8)
            for widget in widgets:
                row.addWidget(widget)
            return panel

        def label(text, parent):
            widget = QLabel(text, parent)
            widget.setProperty("role", "field")
            return widget

        def button(text, parent):
            widget = QPushButton(text, parent)
            widget.setProperty("compact", True)
            widget.setFixedHeight(32)
            return widget

        self.fit_result_card = QFrame(self.widget_2)
        self.fit_result_card.setObjectName("resultCard")
        self.fit_result_card.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Maximum)
        result_layout = QHBoxLayout(self.fit_result_card)
        result_layout.setContentsMargins(12, 9, 12, 9)
        result_layout.setSpacing(18)

        def metric_tile(title_text, value_label):
            tile = QWidget(self.fit_result_card)
            tile.setObjectName("resultSection")
            tile_layout = QVBoxLayout(tile)
            tile_layout.setContentsMargins(0, 0, 0, 0)
            tile_layout.setSpacing(3)
            metric_title = QLabel(title_text, tile)
            metric_title.setProperty("role", "field")
            tile_layout.addWidget(metric_title)
            value_row = QHBoxLayout()
            value_row.setContentsMargins(0, 0, 0, 0)
            value_row.setSpacing(6)
            value_row.addWidget(value_label)
            value_row.addWidget(label("mm", tile))
            value_row.addStretch(1)
            tile_layout.addLayout(value_row)
            return tile

        # Keep existing update paths while presenting values as compact metrics.
        self.lineEdit_5.hide()
        self.lineEdit_6.hide()
        self.lineEdit_5 = QLabel("--", self.fit_result_card)
        self.lineEdit_6 = QLabel("--", self.fit_result_card)
        self.size_pv_sigx_label = QLabel("--", self.fit_result_card)
        self.size_pv_sigy_label = QLabel("--", self.fit_result_card)
        for value in (self.lineEdit_5, self.lineEdit_6,
                      self.size_pv_sigx_label, self.size_pv_sigy_label):
            value.setProperty("role", "metricValue")
            value.setTextInteractionFlags(Qt.TextSelectableByMouse)
            value.setMinimumWidth(48)
        for value in (self.lineEdit_5, self.lineEdit_6):
            value.setProperty("tone", "active")
        published_tip = (
            "Optional sigx/sigy channel values. Their calculation and background "
            "treatment are determined by the data provider."
        )
        analyzed_tip = "Beam size calculated with the selected analysis method."
        metric_specs = (
            ("ANALYZED · σx", self.lineEdit_5, analyzed_tip),
            ("ANALYZED · σy", self.lineEdit_6, analyzed_tip),
            ("PUBLISHED · σx", self.size_pv_sigx_label, published_tip),
            ("PUBLISHED · σy", self.size_pv_sigy_label, published_tip),
        )
        for index, (metric_title, value_label, tooltip) in enumerate(metric_specs):
            if index == 2:
                divider = QFrame(self.fit_result_card)
                divider.setObjectName("resultDivider")
                divider.setFrameShape(QFrame.VLine)
                result_layout.addWidget(divider)
            tile = metric_tile(metric_title, value_label)
            tile.setToolTip(tooltip)
            result_layout.addWidget(tile, 1)

        self.settings_toggle_button = QToolButton(self.fit_result_card)
        self.settings_toggle_button.setObjectName("settingsToggleButton")
        self.settings_toggle_button.setText("Settings")
        self.settings_toggle_button.setToolButtonStyle(Qt.ToolButtonTextBesideIcon)
        self.settings_toggle_button.setCheckable(True)
        self.settings_toggle_button.setChecked(False)
        self.settings_toggle_button.setArrowType(Qt.RightArrow)
        self.settings_toggle_button.setToolTip("Show settings")
        self.settings_toggle_button.setAccessibleName("Show settings")
        self.settings_toggle_button.toggled.connect(self._set_settings_expanded)
        result_layout.addWidget(self.settings_toggle_button, 0, Qt.AlignVCenter)
        self.control_grid.addWidget(self.fit_result_card)

        self.controls_card = QFrame(self.widget_2)
        self.controls_card.setObjectName("controlCard")
        self.controls_card.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Maximum)
        self.control_grid.addWidget(self.controls_card)
        outer = QVBoxLayout(self.controls_card)
        outer.setContentsMargins(12, 10, 12, 10)
        outer.setSpacing(0)

        self.settings_content = QWidget(self.controls_card)
        self.settings_content.setProperty("role", "controlSection")
        settings_content_layout = QVBoxLayout(self.settings_content)
        settings_content_layout.setContentsMargins(0, 2, 0, 0)
        settings_content_layout.setSpacing(0)
        outer.addWidget(self.settings_content)

        self.profile_method_combo = QComboBox(self.settings_content)
        self.profile_method_combo.setObjectName("profileMethodComboBox")
        self.profile_method_combo.addItems(("Gaussian fit", "RMS moments"))
        configured_method = str(
            self.beam_monitor_config.get("profile_method", "Gaussian fit")
        ).strip()
        method_index = self.profile_method_combo.findText(configured_method)
        if method_index < 0:
            raise MachineProfileError(
                f"Unsupported beam monitor profile_method: {configured_method!r}."
            )
        self.profile_method_combo.setCurrentIndex(method_index)
        self.profile_method_combo.setFixedWidth(150)
        self.profile_method_combo.setToolTip(
            "Changes beam-size analysis. Gaussian fit reports the fitted core width; "
            "RMS moments reports the intensity-weighted second central moment."
        )

        self.label_10.setText("Flag")
        self.label.setText("Exposure (s)")
        self.label_9.setText("Refresh (s)")
        for field_label in (self.label_10, self.label, self.label_9):
            field_label.setProperty("role", "field")
        self.flag_selec.clear()
        self.flag_selec.addItems(self.flag_ids)
        self.flag_selec.setFixedWidth(120)
        self.lineEdit.setFixedWidth(72)
        self.lineEdit_9.setFixedWidth(60)
        self.monitor_toggle_button = self.pushButton
        self.monitor_toggle_button.setObjectName("monitorToggleButton")
        self.monitor_toggle_button.setFixedWidth(90)
        self.monitor_toggle_button.setProperty("compact", True)
        self.pushButton_2.hide()
        self._sync_monitor_toggle_button()
        self.roi_status_label = label("Full image", self.settings_content)
        self.roi_button = button("Edit…", self.settings_content)
        self.background_subtract_checkbox = QCheckBox(
            "Apply background subtraction", self.settings_content
        )
        self.background_subtract_checkbox.setObjectName("subtractBackgroundCheckBox")
        self.background_subtract_checkbox.setToolTip(
            "Subtract the current flag's saved background before display and analysis."
        )
        self.background_subtract_checkbox.hide()
        self.background_status_label = label("No background loaded", self.settings_content)
        self.background_button = button("Manage…", self.settings_content)
        self.background_button.setObjectName("backgroundButton")
        self.display_settings_button = button("Display settings…", self.settings_content)
        self.display_settings_button.setToolTip(
            "Set colormap, intensity limits, and display options."
        )
        self.reset_view_button = button("Full image", self.settings_content)
        self.reset_view_button.setObjectName("fullImageButton")
        self.reset_view_button.setToolTip("Restore the full physical image extent for the selected flag.")
        self.save_raw_frame_button = button("Save raw frame…", self.settings_content)
        self.save_raw_frame_button.setObjectName("saveRawFrameButton")
        self.save_raw_frame_button.setToolTip(
            "Save the displayed frame as a full NumPy array (.npy) before flipping, "
            "background subtraction or ROI cropping."
        )
        toolbar = self.widget.layout().itemAt(0).widget()
        toolbar.addSeparator()
        toolbar.addWidget(self.monitor_toggle_button)
        toolbar.addWidget(self.reset_view_button)
        toolbar.addWidget(self.save_raw_frame_button)

        self.comboBox_2.clear()
        self.comboBox_2.addItems(BEAM_IMAGE_COLORMAPS)
        self.comboBox_2.setCurrentText(DEFAULT_BEAM_IMAGE_COLORMAP)
        self.log_intensity_checkbox = QCheckBox("Log intensity", self.settings_content)
        self.log_intensity_checkbox.setToolTip("Change image colors without changing profile analysis.")
        self.log_intensity_checkbox.hide()
        for widget in (self.label_2, self.comboBox_2,
                       self.label_3, self.label_4, self.lineEdit_3, self.lineEdit_4,
                       self.pushButton_3, self.lineEdit_7, self.lineEdit_8,
                       self.label_5, self.label_6, self.label_7, self.label_8, self.textEdit):
            widget.hide()

        self.control_row_labels = tuple(
            label(text, self.settings_content) for text in ("Camera", "Analysis")
        )
        for row_label in self.control_row_labels:
            row_label.setFixedWidth(70)
        self.control_groups = (
            (group(self.settings_content, self.label, self.lineEdit),
             group(self.settings_content, self.label_9, self.lineEdit_9),
             group(self.settings_content, self.display_settings_button)),
            (group(self.settings_content, label("Method", self.settings_content),
                   self.profile_method_combo),
             group(self.settings_content, label("ROI:", self.settings_content),
                   self.roi_status_label, self.roi_button),
             group(self.settings_content, label("BG:", self.settings_content),
                   self.background_status_label, self.background_button)),
        )
        self.compact_control_grid = QGridLayout()
        self.compact_control_grid.setHorizontalSpacing(18)
        self.compact_control_grid.setVerticalSpacing(8)
        settings_content_layout.addLayout(self.compact_control_grid)
        for widget in (self.flag_selec, self.lineEdit, self.lineEdit_9,
                       self.monitor_toggle_button, self.profile_method_combo):
            widget.setFixedHeight(32)
        self._update_control_workspace_layout()
        self._set_settings_expanded(False)

    def _show_display_settings_dialog(self):
        if self.display_settings_dialog is None:
            dialog = QDialog(self)
            dialog.setWindowTitle("Image Display")
            dialog.setMinimumWidth(360)
            layout = QVBoxLayout(dialog)

            note = QLabel(
                "Leave either limit blank to use the current image minimum or maximum.",
                dialog,
            )
            note.setWordWrap(True)
            note.setProperty("role", "field")
            layout.addWidget(note)

            display_row = QHBoxLayout()
            display_row.addWidget(QLabel("Colormap", dialog))
            display_row.addWidget(self.comboBox_2, 1)
            self.comboBox_2.show()
            layout.addLayout(display_row)

            self.log_intensity_checkbox.setParent(dialog)
            self.log_intensity_checkbox.setChecked(self.log_intensity_enabled)
            self.log_intensity_checkbox.show()
            layout.addWidget(self.log_intensity_checkbox)

            self.show_colorbar_checkbox = QCheckBox("Show colorbar", dialog)
            self.show_colorbar_checkbox.setChecked(self.show_colorbar_enabled)
            self.show_colorbar_checkbox.setToolTip(
                "Show or hide the image intensity color scale without changing analysis."
            )
            self.show_colorbar_checkbox.toggled.connect(
                self._set_colorbar_visible
            )
            layout.addWidget(self.show_colorbar_checkbox)

            form = QGridLayout()
            self.label_3.setParent(dialog)
            self.label_4.setParent(dialog)
            self.lineEdit_4.setParent(dialog)
            self.lineEdit_3.setParent(dialog)
            self.label_3.setText("vmin")
            self.label_4.setText("vmax")
            self.label_3.setProperty("role", "field")
            self.label_4.setProperty("role", "field")
            self.lineEdit_4.setPlaceholderText("auto")
            self.lineEdit_3.setPlaceholderText("auto")
            for widget in (self.label_3, self.label_4, self.lineEdit_4, self.lineEdit_3):
                widget.show()
            form.addWidget(self.label_3, 0, 0)
            form.addWidget(self.lineEdit_4, 0, 1)
            form.addWidget(self.label_4, 1, 0)
            form.addWidget(self.lineEdit_3, 1, 1)
            form.setColumnStretch(1, 1)
            layout.addLayout(form)

            self.fit_intensity_checkbox = QCheckBox("Use vmin for fit", dialog)
            self.fit_intensity_checkbox.setChecked(self.fit_uses_vmin)
            self.fit_intensity_checkbox.setToolTip(
                "Remove pixels below Display vmin from projections before fitting. "
                "vmax only changes image colors."
            )
            self.fit_intensity_checkbox.toggled.connect(
                self._set_fit_uses_vmin
            )
            layout.addWidget(self.fit_intensity_checkbox)

            actions = QHBoxLayout()
            reset_button = QPushButton("Reset Auto", dialog)
            apply_button = QPushButton("Apply", dialog)
            close_button = QPushButton("Close", dialog)
            for button in (reset_button, apply_button, close_button):
                button.setProperty("compact", True)
            reset_button.clicked.connect(self._reset_intensity_limits)
            apply_button.clicked.connect(self.plot_beamprofile)
            close_button.clicked.connect(dialog.hide)
            self.lineEdit_4.returnPressed.connect(self.plot_beamprofile)
            self.lineEdit_3.returnPressed.connect(self.plot_beamprofile)
            actions.addWidget(reset_button)
            actions.addStretch(1)
            actions.addWidget(apply_button)
            actions.addWidget(close_button)
            layout.addLayout(actions)
            self.display_settings_dialog = dialog

        self.display_settings_dialog.show()
        self.display_settings_dialog.raise_()
        self.display_settings_dialog.activateWindow()

    def _reset_intensity_limits(self):
        self.lineEdit_4.clear()
        self.lineEdit_3.clear()
        self._disable_fit_vmin()
        self.plot_beamprofile()

    def _disable_fit_vmin(self):
        self.fit_uses_vmin = False
        if self.fit_intensity_checkbox is not None:
            blocked = self.fit_intensity_checkbox.blockSignals(True)
            self.fit_intensity_checkbox.setChecked(False)
            self.fit_intensity_checkbox.blockSignals(blocked)

    def _set_fit_uses_vmin(self, enabled):
        if enabled:
            vmin, _vmax = self._resolve_intensity_limits()
            if vmin is None:
                self._disable_fit_vmin()
                self._set_profile_status(
                    "Set vmin before using it for fit", "warning"
                )
                self._refresh_status()
                return
        self.fit_uses_vmin = bool(enabled)
        if self._pv_available:
            self.plot_beamprofile()

    def _set_log_intensity_enabled(self, enabled):
        self.log_intensity_enabled = bool(enabled)
        if self._pv_available:
            self.plot_beamprofile()

    def _set_colorbar_visible(self, visible):
        self.show_colorbar_enabled = bool(visible)
        if self._pv_available:
            self.plot_beamprofile()

    def _configure_default_state(self):
        self._sync_monitor_toggle_button()
        default_flag = self._pick_default_flag_id()
        if default_flag:
            self.flag_selec.setCurrentText(default_flag)
        elif self.flag_ids:
            self.flag_selec.setCurrentIndex(0)
        self.tmppv = self.flag_selec.currentText()
        self._configure_pixel_geometry(self.tmppv)
        self.lineEdit_4.clear()
        self.lineEdit_3.clear()
        self.lineEdit_9.setText("1")
        self.lineEdit_5.setText("--")
        self.lineEdit_6.setText("--")
        self._update_exposure_edit_hint()
        self._read_exposure_time()
        self._load_latest_background(silent=True)
        self._reconfigure_roi(self.tmppv)

    def _pick_default_flag_id(self):
        default_flag = str(self.beam_monitor_config.get("default_flag", "")).strip()
        if default_flag and default_flag in self.flag_ids:
            return default_flag
        return self.flag_ids[0] if self.flag_ids else ""

    def _resolve_optional_channel(self, element_id, logical_channel):
        try:
            return resolve_channel(self.app_context, element_id, logical_channel)
        except MachineProfileError:
            return None

    def _resolve_optional_write_target(self, element_id, logical_channel, unit):
        try:
            return resolve_write_target(
                self.app_context,
                element_id,
                logical_channel=logical_channel,
                unit=unit,
            )
        except MachineProfileError:
            return None

    def _connect_signals(self):
        self.monitor_toggle_button.clicked.connect(self._toggle_monitor)
        self.reset_view_button.clicked.connect(self.reset_view)
        self.save_raw_frame_button.clicked.connect(self._save_raw_frame)
        self.display_settings_button.clicked.connect(self._show_display_settings_dialog)
        self.log_intensity_checkbox.toggled.connect(
            self._set_log_intensity_enabled
        )
        self.roi_button.clicked.connect(self._show_roi_dialog)
        self.background_button.clicked.connect(self._show_background_dialog)
        self.background_subtract_checkbox.toggled.connect(
            self._set_background_subtraction
        )
        self.profile_method_combo.currentTextChanged.connect(
            self._handle_profile_method_changed
        )
        self.lineEdit.returnPressed.connect(self.setExpoTime)
        self.lineEdit_9.textChanged.connect(self.change_interval)
        self.flag_selec.currentTextChanged.connect(self._handle_flag_changed)

    def _handle_flag_changed(self, flag_id):
        self.tmppv = flag_id
        self._configure_pixel_geometry(flag_id)
        self._clear_background()
        self._update_exposure_edit_hint()
        self._read_exposure_time()
        self._load_latest_background(silent=True)
        self._reconfigure_roi(flag_id)
        if self.background_dialog is not None:
            self.background_dialog.setWindowTitle(f"Background Reference — {flag_id}")
        if self.roi_dialog is not None:
            self.roi_dialog.setWindowTitle(f"Software ROI — {flag_id}")
        self._draw_placeholder_plot("Beam Profile")
        self._refresh_status()

    def _roi_runtime_path(self, flag_id=None):
        paths = resolve_app_runtime_paths(APP_DIR, self.app_context)
        return paths["latest_dir"] / "roi" / f"{flag_id or self.tmppv}.json"

    def _reconfigure_roi(self, flag_id=None):
        geometry = resolve_element_image_geometry(
            self.app_context,
            flag_id or self.tmppv,
            self.control_backend,
        )
        if self.roi_control is None:
            self.roi_control = ROIControl(
                image_shape=(geometry.shape[1], geometry.shape[0]),
                runtime_path=self._roi_runtime_path(flag_id),
                configured=geometry.default_roi,
            )
            self.roi_control.warningRaised.connect(
                lambda message: self._set_profile_status(message, "warning")
            )
            self.roi_control.roiChanged.connect(self._update_roi_status)
        else:
            self.roi_control.reconfigure(
                image_shape=(geometry.shape[1], geometry.shape[0]),
                runtime_path=self._roi_runtime_path(flag_id),
                configured=geometry.default_roi,
            )
        self._update_roi_status()

    def _update_roi_status(self, *_args):
        if self.roi_status_label is None or self.roi_control is None:
            return
        roi = self.roi_control.roi()
        enabled = self.roi_control.use_roi.isChecked()
        text = f"Selected · {roi.width} × {roi.height} px" if enabled else "Full image"
        self.roi_status_label.setText(text)
        self.roi_status_label.setToolTip(
            f"X {roi.x} · Y {roi.y} · Width {roi.width} · Height {roi.height} px"
        )

    def _show_roi_dialog(self):
        if self.roi_control is None:
            self._reconfigure_roi(self.tmppv)
        if self.roi_dialog is None:
            self.roi_dialog = QDialog(self)
            self.roi_dialog.setWindowTitle(f"Software ROI — {self.tmppv}")
            self.roi_dialog.setMinimumWidth(340)
            layout = QVBoxLayout(self.roi_dialog)
            layout.addWidget(self.roi_control)
            close_button = QPushButton("Close", self.roi_dialog)
            close_button.setProperty("compact", True)
            close_button.clicked.connect(self.roi_dialog.hide)
            layout.addWidget(close_button)
        self.roi_dialog.show()
        self.roi_dialog.raise_()
        self.roi_dialog.activateWindow()

    def _handle_profile_method_changed(self, _method):
        self._set_profile_status(self.profile_method_combo.currentText(), "subtle")
        if self._pv_available:
            self.plot_beamprofile()

    def _background_paths(self, flag_id=None):
        return resolve_beam_monitor_background_paths(
            self.app_context,
            flag_id or self.tmppv,
        )

    def _current_exposure_value(self):
        try:
            value = float(self.lineEdit.text().strip())
        except (TypeError, ValueError):
            return None
        return value if math.isfinite(value) else None

    def _background_metadata(self, *, sample_count=None, sample_interval_s=None, source):
        metadata = {
            "machine_id": self.machine_profile.machine.id,
            "control_backend": self.control_backend,
            "flag_id": self.tmppv,
            "image_pv": getattr(self, "pv", None),
            "pixel_shape": [int(self.pixel[0]), int(self.pixel[1])],
            "exposure_s": self._current_exposure_value(),
            "source": source,
            "created_at": datetime.now().astimezone().isoformat(timespec="seconds"),
        }
        if sample_count is not None:
            metadata["sample_count"] = int(sample_count)
        if sample_interval_s is not None:
            metadata["sample_interval_s"] = float(sample_interval_s)
        return metadata

    def _validate_background_metadata(self, metadata):
        expected = {
            "machine_id": self.machine_profile.machine.id,
            "control_backend": self.control_backend,
            "flag_id": self.tmppv,
        }
        for key, expected_value in expected.items():
            actual = metadata.get(key)
            if actual is not None and str(actual) != str(expected_value):
                raise BackgroundStoreError(
                    f"Background {key} {actual!r} does not match current {expected_value!r}."
                )

    def _background_exposure_mismatch(self):
        current = self._current_exposure_value()
        saved = self.background_metadata.get("exposure_s")
        try:
            saved_value = float(saved)
        except (TypeError, ValueError):
            return False
        return current is not None and not math.isclose(
            current,
            saved_value,
            rel_tol=1e-6,
            abs_tol=1e-9,
        )

    def _update_background_status(self):
        if self.background_image is None:
            text = "No background loaded"
        else:
            sample_count = self.background_metadata.get("sample_count")
            sample_text = f" · {sample_count} frame" if sample_count == 1 else (
                f" · {sample_count} frames" if sample_count else ""
            )
            mismatch_text = " • exposure mismatch" if self._background_exposure_mismatch() else ""
            text = f"{self.background_flag_id}{sample_text}{mismatch_text}"
        self.background_subtract_checkbox.setEnabled(
            self.background_image is not None and not self._background_exposure_mismatch()
        )
        self.background_status_label.setText(text)
        if hasattr(self, "background_dialog_status_label"):
            self.background_dialog_status_label.setText(text)

    def _set_background_image(self, image, metadata, image_path):
        self._validate_background_metadata(metadata)
        self.background_image = np.asarray(image, dtype=float)
        self.background_metadata = dict(metadata)
        self.background_image_path = Path(image_path) if image_path is not None else None
        self.background_flag_id = self.tmppv
        self._update_background_status()
        self._refresh_background_preview()
        if self._background_exposure_mismatch():
            blocked = self.background_subtract_checkbox.blockSignals(True)
            self.background_subtract_checkbox.setChecked(False)
            self.background_subtract_checkbox.blockSignals(blocked)
            self.subtract_background_enabled = False
            self._notify(
                "Loaded background exposure differs from the current camera exposure; "
                "background subtraction remains disabled."
            )

    def _clear_background(self):
        self.background_image = None
        self.background_metadata = {}
        self.background_image_path = None
        self.background_flag_id = None
        self.subtract_background_enabled = False
        if hasattr(self, "background_subtract_checkbox"):
            blocked = self.background_subtract_checkbox.blockSignals(True)
            self.background_subtract_checkbox.setChecked(False)
            self.background_subtract_checkbox.blockSignals(blocked)
        if hasattr(self, "background_status_label"):
            self._update_background_status()
        self._refresh_background_preview()

    def _load_latest_background(self, *, silent=False):
        if not self.tmppv:
            return False
        paths = self._background_paths()
        image_path = paths["background_image_path"]
        if not image_path.is_file():
            if not silent:
                self._notify(f"No saved background is available for {self.tmppv}.")
            return False
        try:
            image, metadata = load_background(
                image_path,
                paths["background_metadata_path"],
                expected_shape=(self.pixel[1], self.pixel[0]),
            )
            self._set_background_image(image, metadata, image_path)
        except (BackgroundStoreError, OSError, ValueError) as exc:
            if not silent:
                self._notify(f"Could not load background: {exc}")
            else:
                print(f"Could not auto-load background for {self.tmppv}: {exc}")
            return False
        print(f"Background loaded for {self.tmppv} from {image_path}")
        return True

    def _set_background_subtraction(self, checked):
        if checked and (
            self.background_image is None or self._background_exposure_mismatch()
        ):
            blocked = self.background_subtract_checkbox.blockSignals(True)
            self.background_subtract_checkbox.setChecked(False)
            self.background_subtract_checkbox.blockSignals(blocked)
            self.subtract_background_enabled = False
            self._notify(
                "Load or sample a matching background before enabling subtraction."
            )
            return
        self.subtract_background_enabled = bool(checked)
        if self._pv_available:
            self.plot_beamprofile()

    def _build_background_dialog(self):
        dialog = QDialog(self)
        dialog.setObjectName("backgroundDialog")
        dialog.setWindowTitle("Background Reference")
        dialog.resize(720, 620)

        outer = QVBoxLayout(dialog)
        outer.setContentsMargins(14, 14, 14, 14)
        outer.setSpacing(10)

        warning = QLabel(
            "Sample only with beam absent and with the same camera exposure used for measurement.",
            dialog,
        )
        warning.setWordWrap(True)
        warning.setProperty("role", "field")
        outer.addWidget(warning)

        self.background_preview = MplWidget(dialog)
        self.background_preview.setMinimumHeight(300)
        outer.addWidget(self.background_preview, 1)

        controls = QGridLayout()
        controls.setHorizontalSpacing(10)
        controls.setVerticalSpacing(8)
        samples_label = QLabel("Samples", dialog)
        samples_label.setProperty("role", "field")
        interval_label = QLabel("Interval", dialog)
        interval_label.setProperty("role", "field")
        self.background_samples_spin = QSpinBox(dialog)
        self.background_samples_spin.setRange(1, 100)
        self.background_samples_spin.setValue(
            int(self.beam_monitor_config.get("background_sample_count", 5))
        )
        self.background_interval_spin = QDoubleSpinBox(dialog)
        self.background_interval_spin.setDecimals(2)
        self.background_interval_spin.setSingleStep(0.05)
        self.background_interval_spin.setRange(0.0, 60.0)
        self.background_interval_spin.setSuffix(" s")
        self.background_interval_spin.setValue(
            float(self.beam_monitor_config.get("background_sample_interval_s", 1.0))
        )
        controls.addWidget(samples_label, 0, 0)
        controls.addWidget(self.background_samples_spin, 0, 1)
        controls.addWidget(interval_label, 0, 2)
        controls.addWidget(self.background_interval_spin, 0, 3)
        controls.setColumnStretch(1, 1)
        controls.setColumnStretch(3, 1)
        outer.addLayout(controls)

        self.background_dialog_status_label = QLabel(dialog)
        self.background_dialog_status_label.setProperty("role", "field")
        self.background_dialog_status_label.setWordWrap(True)
        outer.addWidget(self.background_dialog_status_label)

        self.background_subtract_checkbox.setParent(dialog)
        self.background_subtract_checkbox.show()
        outer.addWidget(self.background_subtract_checkbox)

        action_row = QHBoxLayout()
        action_row.setSpacing(8)
        sample_button = QPushButton("Sample Background", dialog)
        load_latest_button = QPushButton("Load Latest", dialog)
        load_file_button = QPushButton("Load File", dialog)
        save_as_button = QPushButton("Save As", dialog)
        close_button = QPushButton("Close", dialog)
        for button in (
            sample_button,
            load_latest_button,
            load_file_button,
            save_as_button,
            close_button,
        ):
            button.setProperty("compact", True)
        sample_button.clicked.connect(self._sample_background)
        load_latest_button.clicked.connect(
            lambda: self._load_latest_background(silent=False)
        )
        load_file_button.clicked.connect(self._load_background_file)
        save_as_button.clicked.connect(self._save_background_as)
        close_button.clicked.connect(dialog.hide)
        action_row.addWidget(sample_button)
        action_row.addWidget(load_latest_button)
        action_row.addWidget(load_file_button)
        action_row.addWidget(save_as_button)
        action_row.addStretch(1)
        action_row.addWidget(close_button)
        outer.addLayout(action_row)

        self.background_dialog = dialog
        self._update_background_status()
        self._refresh_background_preview()

    def _show_background_dialog(self):
        if self.background_dialog is None:
            self._build_background_dialog()
        self.background_dialog.setWindowTitle(f"Background Reference — {self.tmppv}")
        self._update_background_status()
        self._refresh_background_preview()
        self.background_dialog.show()
        self.background_dialog.raise_()
        self.background_dialog.activateWindow()

    def _refresh_background_preview(self):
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
            axes.imshow(
                self._apply_image_orientation(self.background_image),
                cmap=self.comboBox_2.currentText(),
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

    def _sample_background(self):
        if not self.tmppv or not self._configure_active_channels():
            return
        if QMessageBox.question(
            self,
            "Sample Beam Background",
            "Confirm that the beam is absent. Sample and replace the saved background now?",
            QMessageBox.Yes | QMessageBox.Cancel,
            QMessageBox.Cancel,
        ) != QMessageBox.Yes:
            return
        sample_count = self.background_samples_spin.value()
        interval_s = self.background_interval_spin.value()
        expected_shape = (self.pixel[1], self.pixel[0])
        timer_was_active = self.timer.isActive()
        timer_interval = self.timer.interval()
        self.timer.stop()
        self._set_profile_status("Sampling background", "subtle")
        self._refresh_status()
        images = []
        try:
            for index in range(sample_count):
                if index > 0 and interval_s > 0:
                    time.sleep(interval_s)
                raw = self._latest_image_frame()
                if raw is None:
                    raise BackgroundStoreError(
                        f"{self.pv} returned no image data during background sampling."
                    )
                image = np.asarray(raw, dtype=float).reshape(expected_shape)
                if not np.all(np.isfinite(image)):
                    raise BackgroundStoreError("Sampled background contains non-finite values.")
                images.append(image)
        except (BackgroundStoreError, TypeError, ValueError) as exc:
            self._notify(f"Background sampling failed: {exc}")
            self._set_profile_status("Background failed", "warning")
            self._refresh_status()
            return
        finally:
            if timer_was_active:
                self.timer.start(max(timer_interval, 1))

        background = np.mean(images, axis=0)
        metadata = self._background_metadata(
            sample_count=sample_count,
            sample_interval_s=interval_s,
            source="sampled",
        )
        paths = self._background_paths()
        try:
            image_path, _metadata_path = save_background(
                background,
                paths["background_image_path"],
                paths["background_metadata_path"],
                metadata,
            )
            self._set_background_image(background, metadata, image_path)
        except (BackgroundStoreError, OSError, ValueError) as exc:
            self._notify(f"Could not save sampled background: {exc}")
            self._set_profile_status("Background save failed", "warning")
            return
        self._set_profile_status("Background sampled", "success")
        self._refresh_status()
        print(f"Background sampled for {self.tmppv} and saved to {image_path}")

    def _choose_image_file(self, *, save_as=None):
        raw = save_as == "raw"
        parent = self if raw else (self.background_dialog or self)
        dialog = QFileDialog(parent)
        dialog.setOption(QFileDialog.DontUseNativeDialog, True)
        dialog.setNameFilter("NumPy files (*.npy)")
        if save_as:
            runs_dir = resolve_app_runtime_paths(APP_DIR, self.app_context)["runs_dir"]
            runs_dir.mkdir(parents=True, exist_ok=True)
            timestamp = datetime.now().astimezone().strftime("%Y%m%d_%H%M%S")
            dialog.setWindowTitle("Save Raw Frame" if raw else "Save Beam Monitor Background")
            dialog.setAcceptMode(QFileDialog.AcceptSave)
            dialog.setDefaultSuffix("npy")
            dialog.setDirectory(str(runs_dir))
            dialog.selectFile(f"{self.tmppv}_{save_as}_{timestamp}.npy")
        else:
            paths = self._background_paths()
            dialog.setWindowTitle("Load Beam Monitor Background")
            dialog.setFileMode(QFileDialog.ExistingFile)
            initial = paths["background_image_path"]
            dialog.setDirectory(str(initial.parent if initial.parent.is_dir() else paths["latest_dir"]))
        selected = dialog.selectedFiles() if dialog.exec_() == QDialog.Accepted else []
        dialog.deleteLater()
        return Path(selected[0]) if selected else None

    def _save_raw_frame(self):
        # The refresh timer can replace the displayed frame while the dialog is open.
        frame = self._displayed_raw_frame
        if frame is None:
            return
        try:
            path = self._choose_image_file(save_as="raw")
            if path is None:
                return
            if path.suffix.lower() != ".npy":
                raise ValueError("Choose a filename ending in .npy.")
            # Replace an existing file only after the entire frame is on disk.
            with TemporaryDirectory(dir=path.parent) as directory:
                staged = Path(directory) / "frame.npy"
                np.save(staged, frame, allow_pickle=False)
                staged.replace(path)
        except (OSError, ValueError) as exc:
            QMessageBox.warning(self, "Save Raw Frame", f"Could not save raw frame: {exc}")
            return
        button = self.save_raw_frame_button
        QToolTip.showText(button.mapToGlobal(button.rect().bottomLeft()), f"Saved {path}", button)

    def _load_background_file(self):
        image_path = self._choose_image_file()
        if image_path is None:
            return
        try:
            image, metadata = load_background(
                image_path,
                image_path.with_suffix(".json"),
                expected_shape=(self.pixel[1], self.pixel[0]),
            )
            self._set_background_image(image, metadata, image_path)
        except (BackgroundStoreError, OSError, ValueError) as exc:
            self._notify(f"Could not load background: {exc}")
            return
        print(f"Background loaded for {self.tmppv} from {image_path}")

    def _save_background_as(self):
        if self.background_image is None:
            self._notify("No background is available to save.")
            return
        image_path = self._choose_image_file(save_as="background")
        if image_path is None:
            return
        metadata = dict(self.background_metadata)
        metadata.update(self._background_metadata(source="save_as"))
        try:
            save_background(
                self.background_image,
                image_path,
                image_path.with_suffix(".json"),
                metadata,
            )
        except (BackgroundStoreError, OSError, ValueError) as exc:
            self._notify(f"Could not save background: {exc}")
            return
        print(f"Background saved to {image_path}")

    def _apply_theme(self):
        palette = self._palette()
        self.setStyleSheet(build_beam_monitor_theme(palette))
        if hasattr(self, "status_panel"):
            self.status_panel.apply_theme(palette)
        if self.background_preview is not None:
            self._refresh_background_preview()
        self._update_theme_toggle_button()

    def _palette(self):
        return DARK_THEME if self.current_theme == "dark" else LIGHT_THEME

    def _update_theme_toggle_button(self):
        if not hasattr(self, "theme_toggle_button"):
            return
        if self.current_theme == "dark":
            self.theme_toggle_button.setText("\u2600")
            self.theme_toggle_button.setToolTip("Switch to light theme.")
        else:
            self.theme_toggle_button.setText("\u263D")
            self.theme_toggle_button.setToolTip("Switch to dark theme.")

    def _toggle_theme(self):
        self.current_theme = "light" if self.current_theme == "dark" else "dark"
        self._apply_theme()
        if self.h is None:
            self._draw_placeholder_plot("Beam Profile")
        else:
            self.plot_beamprofile()
        self._refresh_status()

    def _refresh_status(self):
        self.status_panel.set_item(
            "flag",
            self.flag_selec.currentText() or "--",
            "subtle" if self._pv_available else "warning",
        )
        if not self._pv_available:
            self.status_panel.set_item("acq", "Running shell" if self.is_timer_running else "Stopped shell", "warning")
            profile_text = self._profile_status_text if self._profile_status_text != "Waiting" else "Waiting for PV"
            self.status_panel.set_item("profile", profile_text, "warning")
            return

        self.status_panel.set_item("acq", "Running" if self.is_timer_running else "Stopped", "success" if self.is_timer_running else "subtle")

        if self.sigx is not None and self.sigy is not None:
            self.status_panel.set_item("profile", f"\u03c3x {self.sigx:.3f} / \u03c3y {self.sigy:.3f}", "success")
        else:
            self.status_panel.set_item("profile", self._profile_status_text, self._profile_status_tone)

    def _set_profile_status(self, text, tone="subtle"):
        self._profile_status_text = text
        self._profile_status_tone = tone

    def _set_settings_expanded(self, expanded):
        if not hasattr(self, "settings_content"):
            return
        expanded = bool(expanded)
        self.controls_card.setVisible(expanded)
        self.settings_content.setVisible(expanded)
        self.settings_toggle_button.blockSignals(True)
        self.settings_toggle_button.setChecked(expanded)
        self.settings_toggle_button.setArrowType(
            Qt.DownArrow if expanded else Qt.RightArrow
        )
        action = "Hide settings" if expanded else "Show settings"
        self.settings_toggle_button.setToolTip(action)
        self.settings_toggle_button.setAccessibleName(action)
        self.settings_toggle_button.blockSignals(False)
        self.controls_card.updateGeometry()
        self.widget_2.updateGeometry()

    def _update_control_workspace_layout(self):
        if not hasattr(self, "compact_control_grid"):
            return

        grid = self.compact_control_grid
        while grid.count():
            item = grid.takeAt(0)
            old_row = item.layout()
            if old_row is not None:
                while old_row.count():
                    old_row.takeAt(0)
                old_row.deleteLater()

        available = max(1, min(self.widget_2.width(), self.size().width() - 20) - 48 - 88)
        row_index = 0
        for row_label, groups in zip(self.control_row_labels, self.control_groups):
            grid.addWidget(row_label, row_index, 0, Qt.AlignVCenter)
            row = QHBoxLayout()
            row.setSpacing(18)
            used = 0
            for panel in groups:
                width = panel.sizeHint().width()
                if used and used + 18 + width > available:
                    row.addStretch(1)
                    grid.addLayout(row, row_index, 1)
                    row_index += 1
                    row = QHBoxLayout()
                    row.setSpacing(18)
                    used = 0
                row.addWidget(panel)
                used += width + (18 if used else 0)
            row.addStretch(1)
            grid.addLayout(row, row_index, 1)
            row_index += 1
        grid.invalidate()
        self.controls_card.layout().invalidate()
        self.controls_card.layout().activate()
        self.controls_card.updateGeometry()

    @staticmethod
    def _refresh_widget_style(widget):
        style = widget.style()
        style.unpolish(widget)
        style.polish(widget)
        widget.update()

    def _notify(self, message):
        print(message)

    def _warn_once(self, message):
        if message and message != self._profile_warning:
            print(message)
            self._profile_warning = message

    def _writes_allowed(self, operation):
        try:
            require_workflow_write_allowed(self.app_context, "beam_monitor", operation)
        except MachineProfileError as exc:
            message = str(exc)
            if message != self._write_block_notice:
                self._write_block_notice = message
                self._notify(message)
            return False
        return True

    def _update_exposure_edit_hint(self):
        if self._current_mode() == "vm":
            self.lineEdit.setReadOnly(True)
            self.lineEdit.setToolTip("Exposure time is not writable in VM mode.")
            return

        if self._resolve_optional_channel(self.tmppv, "exposure_time") is None:
            self.lineEdit.setReadOnly(True)
            self.lineEdit.setToolTip("The selected flag does not provide an exposure time PV.")
            return

        if not workflow_writes_allowed(self.app_context, "beam_monitor"):
            self.lineEdit.setReadOnly(True)
            self.lineEdit.setToolTip("Exposure time writes are blocked by the beam monitor workflow policy.")
            return

        self.lineEdit.setReadOnly(False)
        self.lineEdit.setToolTip("Press Enter to write exposure time to the selected flag camera.")

    def _draw_placeholder_plot(self, title):
        self._displayed_raw_frame = None
        self.save_raw_frame_button.setEnabled(False)
        palette = self._palette()
        self._clear_image_plot_state()
        self._clear_profile_stats()
        self.widget.axes.clear()
        self._style_plot_axes()
        self.widget.axes.set_title(title, color=palette["plot_text"], fontsize=11, fontweight="bold", loc="left")
        self.widget.axes.set_xlabel("x (mm)")
        self.widget.axes.set_ylabel("y (mm)")
        self.widget.axes.set_xlim(self.xlim)
        self.widget.axes.set_ylim(self.ylim)
        self.widget.canvas.draw()

    def _clear_image_plot_state(self):
        if self.colorbar is not None:
            try:
                self.colorbar.remove()
            except (AttributeError, KeyError, ValueError):
                pass
            self.colorbar = None
        self.h = None

    def _clear_profile_stats(self):
        self.sigx = None
        self.sigy = None
        self._set_profile_status("Waiting")
        if hasattr(self, "lineEdit_5"):
            self.lineEdit_5.setText("--")
        if hasattr(self, "lineEdit_6"):
            self.lineEdit_6.setText("--")

    def _clear_size_pv_stats(self):
        self.size_pv_sigx = None
        self.size_pv_sigy = None
        if hasattr(self, "size_pv_sigx_label"):
            self.size_pv_sigx_label.setText("--")
            self.size_pv_sigy_label.setText("--")

    def _active_image_axes(self):
        if self.h is None:
            return None
        axes = getattr(self.h, "axes", None)
        if axes is None:
            self.h = None
        return axes

    def _show_profile_placeholder(self, title, warning=None, status_text=None, status_tone="warning"):
        self._warn_once(warning)
        self._draw_placeholder_plot(title)
        if status_text:
            self._set_profile_status(status_text, status_tone)
        self._refresh_status()

    def _style_plot_axes(self):
        palette = self._palette()
        self.widget.fig.patch.set_facecolor(palette["plot_card_bg"])
        self.widget.axes.set_facecolor(palette["plot_bg"])
        self.widget.axes.tick_params(colors=palette["plot_text"], which="both", labelsize=9)
        self.widget.axes.xaxis.label.set_color(palette["plot_text"])
        self.widget.axes.yaxis.label.set_color(palette["plot_text"])
        for spine in self.widget.axes.spines.values():
            spine.set_edgecolor(palette["plot_spine"])
        self.widget.axes.grid(alpha=0.8, linestyle="--", color=palette["plot_grid"])

    def _mark_pv_available(self):
        self._pv_available = True
        self._pv_error = None

    def _mark_pv_unavailable(self, exc):
        self._pv_available = False
        error_text = str(exc)
        if error_text != self._pv_error:
            self._pv_error = error_text
            self._notify("PV connection unavailable. Beam Monitor is in offline shell mode.")

    def _current_mode(self):
        return self.control_backend

    def _configure_pixel_geometry(self, flag_id):
        geometry = resolve_element_image_geometry(
            self.app_context,
            flag_id,
            self.control_backend,
        )
        self._pixel_geometry_flag_id = flag_id
        self.pixel = geometry.shape
        self.image_flip_y = geometry.flip_y
        pixel_width = geometry.pixel_width_mm
        self.width = self.pixel[0] * pixel_width
        self.height = self.pixel[1] * pixel_width
        self._reset_view_limits()
        self._image_pv = None
        self._image_pv_name = None
        self._clear_image_cache()

    def _apply_image_orientation(self, image):
        if self.image_flip_y:
            return np.flipud(image)
        return image

    def _reset_view_limits(self):
        self.xlim = (-0.5 * self.width, 0.5 * self.width)
        self.ylim = (-0.5 * self.height, 0.5 * self.height)
        self.extent = self.xlim + self.ylim

    def _get_refresh_interval_ms(self):
        text = self.lineEdit_9.text().strip()
        if not text:
            return None
        try:
            interval_ms = round(float(text) * 1000)
        except ValueError:
            return None
        return interval_ms if interval_ms > 0 else None

    def _resolve_intensity_limits(self):
        def parse_limit(line_edit):
            text = line_edit.text().strip()
            if not text:
                return None
            try:
                value = float(text)
            except ValueError:
                line_edit.clear()
                return None
            if not math.isfinite(value):
                line_edit.clear()
                return None
            return value

        return parse_limit(self.lineEdit_4), parse_limit(self.lineEdit_3)

    def reset_view(self):
        self._reset_view_limits()
        self._set_profile_status("View reset", "subtle")

        axes = self._active_image_axes()
        if axes is not None:
            axes.set_xlim(self.xlim)
            axes.set_ylim(self.ylim)
            self.widget.canvas.draw()
        self._refresh_status()

    def _clear_image_cache(self):
        with self._image_cache_lock:
            self._image_cache_value = None
            self._image_cache_time = None
            self._image_cache_pv_name = None

    def _cache_image_frame(self, value=None, pvname=None, **_kwargs):
        if value is None:
            return
        if pvname is not None and pvname != self._image_pv_name:
            return
        try:
            frame = np.asarray(value).copy()
        except (TypeError, ValueError):
            return
        with self._image_cache_lock:
            self._image_cache_value = frame
            self._image_cache_time = time.monotonic()
            self._image_cache_pv_name = pvname or self._image_pv_name

    def _latest_image_frame(self):
        with self._image_cache_lock:
            cached = self._image_cache_value
            cached_pv = self._image_cache_pv_name
        if cached is not None and cached_pv == self._image_pv_name:
            return cached.copy()

        if self._image_pv is None:
            return None
        frame = self._image_pv.get(
            timeout=IMAGE_PV_GET_TIMEOUT_S,
            use_monitor=False,
        )
        if frame is not None:
            self._cache_image_frame(value=frame, pvname=self._image_pv_name)
        return frame

    def _configure_active_channels(self):
        mode = self._current_mode()
        self.pv = resolve_channel(self.app_context, self.tmppv, "image")
        self.exposure_target = self._resolve_optional_write_target(
            self.tmppv,
            "exposure_time",
            "s",
        )
        self.expoTimePV = (
            self.exposure_target.pv_name
            if self.exposure_target is not None
            else None
        )

        if mode not in ("real", "vm"):
            print("Error, usage: python main.py [real|vm]")
            return False
        if self.pv != self._image_pv_name:
            self._clear_image_cache()
            self._image_pv = PV(self.pv, auto_monitor=True)
            self._image_pv_name = self.pv
            self._image_pv.add_callback(self._cache_image_frame)
        size_names = (
            self._resolve_optional_channel(self.tmppv, "sigx"),
            self._resolve_optional_channel(self.tmppv, "sigy"),
        )
        if size_names != self._size_pv_names:
            self._size_pvs = tuple(PV(name) if name else None for name in size_names)
            self._size_pv_names = size_names
            self._clear_size_pv_stats()
        return True

    def _read_exposure_time(self):
        if not hasattr(self, "expoTimePV"):
            self._configure_active_channels()

        mode = self._current_mode()
        if mode == "vm":
            self.lineEdit.setText("VM")
            return

        if self.expoTimePV is None:
            self.lineEdit.setText("--")
            return

        if self.lineEdit.hasFocus():
            return

        try:
            expoTime = caget(self.expoTimePV)
            if expoTime is not None:
                self.lineEdit.setText(str(expoTime))
        except Exception as exc:
            self._mark_pv_unavailable(exc)

    def _read_size_pv(self):
        values = []
        for pv in self._size_pvs:
            if pv is None:
                values.append(None)
                continue
            try:
                value = float(pv.get(timeout=0.05))
            except Exception:
                value = None
            values.append(
                value if value is not None and math.isfinite(value) and value > 0 else None
            )
        self.size_pv_sigx, self.size_pv_sigy = values
        self.size_pv_sigx_label.setText(
            f"{self.size_pv_sigx:.3f}" if self.size_pv_sigx is not None else "--"
        )
        self.size_pv_sigy_label.setText(
            f"{self.size_pv_sigy:.3f}" if self.size_pv_sigy is not None else "--"
        )

    def start1_btn(self):
        freq = self._get_refresh_interval_ms()
        if freq is None:
            print("Refresh rate must be a positive number.")
            return

        self.timer.start(freq)
        self.is_timer_running = True
        self._sync_monitor_toggle_button()
        self._refresh_status()

    def stop1_btn(self):
        self.timer.stop()
        self.is_timer_running = False
        self._sync_monitor_toggle_button()
        self._refresh_status()

    def change_interval(self):
        interval_ms = self._get_refresh_interval_ms()
        if interval_ms is None:
            return
        self.timer.stop()
        self.timer.start(interval_ms)
        self.is_timer_running = True
        self._sync_monitor_toggle_button()
        self._refresh_status()

    def _toggle_monitor(self):
        if self.is_timer_running:
            self.stop1_btn()
        else:
            self.start1_btn()

    def _sync_monitor_toggle_button(self):
        if not hasattr(self, "monitor_toggle_button"):
            return
        running = self.is_timer_running
        icon = QStyle.SP_MediaPause if running else QStyle.SP_MediaPlay
        self.monitor_toggle_button.setIcon(self.style().standardIcon(icon))
        self.monitor_toggle_button.setText(
            "Pause" if running else "Resume"
        )
        self.monitor_toggle_button.setToolTip(
            "Pause image refresh." if running else "Resume image refresh."
        )

    def setExpoTime(self):
        mode = self._current_mode()
        if mode == "real" and self.expoTimePV is not None:
            if not self._writes_allowed("set beam monitor exposure time"):
                return
            try:
                expoTime = float(self.lineEdit.text())
            except ValueError:
                print("Exposure time must be numeric.")
                return
            if (
                self.exposure_target is not None
                and not self.exposure_target.machine_limit.contains(expoTime)
            ):
                print(
                    f"Exposure time {expoTime:g} s is outside machine limit "
                    f"{self.exposure_target.machine_limit.describe()}."
                )
                return
            try:
                caput(self.expoTimePV, expoTime)
                self._mark_pv_available()
                self.lineEdit.clearFocus()
                self._read_exposure_time()
            except Exception as exc:
                self._mark_pv_unavailable(exc)

        elif mode == "vm":
            self.lineEdit.setText("VM")

    def plot_beamprofile(self):
        self.tmppv = self.flag_selec.currentText()
        if self.tmppv != self._pixel_geometry_flag_id:
            self._configure_pixel_geometry(self.tmppv)
        if not self._configure_active_channels():
            return
        self._read_size_pv()

        try:
            tmp = self._latest_image_frame()
            self._mark_pv_available()
        except Exception as exc:
            self._mark_pv_unavailable(exc)
            self._show_profile_placeholder("Beam Profile / Offline", status_text="PV offline")
            return

        if tmp is None:
            self._show_profile_placeholder(
                f"{self.tmppv} / No Data",
                warning=f"Warning: {self.pv} has no image data.",
                status_text="No data",
            )
            return

        try:
            pixels = np.asarray(tmp).ravel()
            if pixels.dtype.kind not in "iuf":
                raise ValueError(f"unexpected pixel type {pixels.dtype}")
        except (TypeError, ValueError) as exc:
            self._show_profile_placeholder(
                f"{self.tmppv} / Invalid Data",
                warning=f"Warning: beam profile data is not numeric array-like data: {exc}",
                status_text="Invalid data",
            )
            return

        expected_size = self.pixel[0] * self.pixel[1]
        if pixels.size != expected_size:
            if pixels.size == 0:
                title = f"{self.tmppv} / Not In Active Usedline"
                warning = (
                    f"Warning: {self.tmppv} has no VM image data in the active usedline. "
                    "Switch to a usedline containing this flag, or select a published flag."
                )
            else:
                title = f"{self.tmppv} / Invalid Data"
                warning = (
                    f"Warning: beam profile data length mismatch for {self.tmppv}: "
                    f"got {pixels.size}, expected {expected_size}."
                )
            status_text = "No VM data" if pixels.size == 0 else "Invalid shape"
            self._show_profile_placeholder(title, warning=warning, status_text=status_text)
            return

        frame = pixels.reshape(self.pixel[1], self.pixel[0])
        raw_data = self._apply_image_orientation(frame.astype(float))
        self._profile_warning = None
        self._clear_profile_stats()

        axes = self._active_image_axes()
        if axes is not None:
            self.xlim = axes.get_xlim()
            self.ylim = axes.get_ylim()

        self._clear_image_plot_state()
        self.widget.axes.clear()
        self._style_plot_axes()

        if self.subtract_background_enabled and self._background_exposure_mismatch():
            self.subtract_background_enabled = False
            blocked = self.background_subtract_checkbox.blockSignals(True)
            self.background_subtract_checkbox.setChecked(False)
            self.background_subtract_checkbox.blockSignals(blocked)
            self._update_background_status()
            self._notify(
                "Camera exposure changed; background subtraction has been disabled."
            )

        vmin, vmax = self._resolve_intensity_limits()
        if self.fit_uses_vmin and vmin is None:
            self._disable_fit_vmin()

        try:
            active_roi = self.roi_control.active_roi()
            analysis_extent = (
                roi_extent(self.extent, active_roi, raw_data.shape)
                if active_roi is not None
                else self.extent
            )
            analysis_xlim = analysis_extent[:2] if active_roi is not None else self.xlim
            analysis_ylim = analysis_extent[2:] if active_roi is not None else self.ylim
            data, fit_result = analyze_beam_image(
                raw_data,
                extent=self.extent,
                background=(
                    self._apply_image_orientation(self.background_image)
                    if self.subtract_background_enabled
                    else None
                ),
                xlim=analysis_xlim,
                ylim=analysis_ylim,
                method=self.profile_method_combo.currentText(),
                roi=active_roi,
                fit_vmin=vmin if self.fit_uses_vmin else None,
            )
        except BackgroundStoreError as exc:
            self.subtract_background_enabled = False
            blocked = self.background_subtract_checkbox.blockSignals(True)
            self.background_subtract_checkbox.setChecked(False)
            self.background_subtract_checkbox.blockSignals(blocked)
            self._show_profile_placeholder(
                f"{self.tmppv} / Background Error",
                warning=f"Warning: background subtraction failed: {exc}",
                status_text="Background error",
            )
            return

        colormap = self.comboBox_2.currentText()

        display_data = raw_data if active_roi is not None else data
        display_extent = self.extent if active_roi is not None else analysis_extent
        display_data, vnorm, display_warning = resolve_image_display_scale(
            display_data,
            logarithmic=self.log_intensity_enabled,
            vmin=vmin,
            vmax=vmax,
        )
        if display_warning:
            if display_warning != self._image_display_warning:
                print(f"Warning: {display_warning}")
            self._set_profile_status("Display range adjusted", "warning")
            if vmin is not None or vmax is not None:
                self.lineEdit_4.clear()
                self.lineEdit_3.clear()
                self._disable_fit_vmin()
        self._image_display_warning = display_warning
        self.h = self.widget.axes.imshow(
            display_data,
            cmap=colormap,
            norm=vnorm,
            origin="lower",
            extent=display_extent,
            aspect="auto",
        )
        self._displayed_raw_frame = frame
        self.save_raw_frame_button.setEnabled(True)
        if self.show_colorbar_enabled:
            self.colorbar = self.widget.fig.colorbar(self.h)
            self.colorbar.ax.yaxis.set_tick_params(color=self._palette()["plot_text"])
            for tick in self.colorbar.ax.get_yticklabels():
                tick.set_color(self._palette()["plot_text"])

        profile_method = self.profile_method_combo.currentText()
        background_marker = " • BG" if self.subtract_background_enabled else ""
        fit_vmin_marker = " • vmin fit" if self.fit_uses_vmin else ""
        self.widget.axes.set_title(
            f"{self.tmppv} • {profile_method}{background_marker}{fit_vmin_marker}",
            color=self._palette()["plot_text"],
            fontsize=11,
            fontweight="bold",
            loc="left",
        )
        self.widget.axes.set_xlabel("x (mm)")
        self.widget.axes.set_ylabel("y (mm)")
        self.widget.axes.set_xlim(self.xlim if active_roi is not None else analysis_xlim)
        self.widget.axes.set_ylim(self.ylim if active_roi is not None else analysis_ylim)
        self.roi_control.attach_axes(self.widget.axes, extent=self.extent)

        display_xlim = self.widget.axes.get_xlim()
        display_ylim = self.widget.axes.get_ylim()
        display_height = abs(display_ylim[1] - display_ylim[0])
        display_width = abs(display_xlim[1] - display_xlim[0])
        projection_y_base = min(display_ylim) + display_height * 0.02
        projection_x_base = min(display_xlim) + display_width * 0.02
        projection_height = display_height * 0.3
        projection_width = display_width * 0.3

        if not fit_result.has_signal:
            self._set_profile_status("Low signal", "warning")
            self.widget.canvas.draw()
            self._refresh_status()
            return

        norm_denx = fit_result.x_projection.normalized_projection
        norm_deny = fit_result.y_projection.normalized_projection
        if norm_denx is not None and norm_deny is not None:
            denx = norm_denx * projection_height + projection_y_base
            deny = norm_deny * projection_width + projection_x_base
            self.widget.axes.plot(fit_result.x_axis, denx, "--c")
            self.widget.axes.plot(deny, fit_result.y_axis, "--c")

        if fit_result.valid:
            if fit_result.x_projection.fitted_projection is not None:
                fit_denx = (
                    fit_result.x_projection.fitted_projection * projection_height
                    + projection_y_base
                )
                self.widget.axes.plot(fit_result.x_axis, fit_denx, "--r")
            self.sigx = round(fit_result.sigx_mm, 3)
            self.lineEdit_5.setText(str(self.sigx))

            if fit_result.y_projection.fitted_projection is not None:
                fit_deny = (
                    fit_result.y_projection.fitted_projection * projection_width
                    + projection_x_base
                )
                self.widget.axes.plot(
                    fit_deny,
                    fit_result.y_axis,
                    "--r",
                    label="Gaussian fit",
                )
                self.widget.axes.legend()

            self.sigy = round(fit_result.sigy_mm, 3)
            self.lineEdit_6.setText(str(self.sigy))
        elif fit_result.status == "fit_failed":
            self._warn_once(
                f"Warning: beam profile {fit_result.method} analysis failed: "
                f"{fit_result.message}"
            )
            self._set_profile_status(f"{fit_result.method} failed", "warning")
            self.lineEdit_5.setText("--")
            self.lineEdit_6.setText("--")

        self.widget.canvas.draw()
        self._refresh_status()

    def resizeEvent(self, event):
        super().resizeEvent(event)
        self._update_control_workspace_layout()
        QTimer.singleShot(0, self._update_control_workspace_layout)

    def closeEvent(self, event):
        self.timer.stop()
        event.accept()


if __name__ == "__main__":
    app = QApplication(sys.argv)
    window = myWindow()
    window.show()
    sys.exit(app.exec_())
