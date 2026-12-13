import sys
import os
from datetime import datetime
from pathlib import Path

_REPO_BOOTSTRAP_ROOT = next(
    parent for parent in Path(__file__).resolve().parents if (parent / "repo_bootstrap.py").is_file()
)
if str(_REPO_BOOTSTRAP_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_BOOTSTRAP_ROOT))

from repo_bootstrap import ensure_repo_import_path

ensure_repo_import_path(__file__)

from PyQt5.QtCore import QSettings, Qt, QTimer
from PyQt5.QtGui import QColor, QIcon, QPainter, QPalette, QPixmap
from PyQt5.QtWidgets import (
    QApplication,
    QButtonGroup,
    QFrame,
    QGridLayout,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QMainWindow,
    QMessageBox,
    QPushButton,
    QScrollArea,
    QSizePolicy,
    QToolButton,
    QVBoxLayout,
    QWidget,
)

from half_linac.src.shared.machine_profile import (
    CONTROL_BACKEND_ENV,
    LEGACY_CONTROL_BACKEND_ENV,
    LEGACY_MACHINE_ID_ENV,
    MACHINE_ID_ENV,
    MachineProfileError,
    REAL_STATUS_NOT_SUPPORTED,
    REAL_STATUS_READ_ONLY,
    REAL_STATUS_WRITE_BLOCKED,
    describe_app_model_support,
    describe_app_support,
    load_profile,
    normalize_mode,
    real_commissioning_status,
    real_commissioning_status_label,
    resolve_machine_runtime,
)
from half_linac.src.shared.machine_profile.commissioning import (
    REAL_COMMISSIONING_WORKFLOWS_BY_APP,
)
from half_linac.src.shared.machine_profile.runtime_selector import (
    RuntimeSelectorWidget,
)
from half_linac.src.shared.app_theme import environment_with_initial_theme
from half_linac.src.shared.process_runtime import ManagedProcessGroup
from half_linac.src.shared.window_activation import (
    activate_window_for_pid,
    activate_windows_window_by_title,
    request_qt_window_raise,
)
from gui import Ui_MainWindow

ROOT = _REPO_BOOTSTRAP_ROOT
HEADER_ACTION_HEIGHT = 32
RUNTIME_SELECTION_KEY = "runtime/selection"


def build_launcher_icon() -> QIcon:
    logo_path = ROOT / "HALF_logo.png"
    icon = QIcon()
    if not logo_path.is_file():
        return icon

    pixmap = QPixmap(str(logo_path))
    if pixmap.isNull():
        return icon

    for size in (16, 24, 32, 48, 64, 128):
        icon.addPixmap(
            pixmap.scaled(size, size, Qt.KeepAspectRatio, Qt.SmoothTransformation)
        )
    return icon

DARK_THEME = {
    "window_bg": "#0f1519",
    "window_fg": "#e6edf2",
    "frame_bg": "#172027",
    "frame_border": "#1d2a32",
    "summary_panel_bg": "#1b262d",
    "summary_panel_border": "#2b3a45",
    "summary_card_bg": "#152028",
    "summary_card_border": "transparent",
    "status_strip_bg": "#131c22",
    "status_strip_border": "#2a3943",
    "status_separator": "#31424d",
    "status_item_idle_bar": "#4f6270",
    "status_title_fg": "#8ea0ad",
    "title_fg": "#f3efe3",
    "subtitle_fg": "#99a9b5",
    "metric_label_fg": "#8ea0ad",
    "metric_value_fg": "#f3efe3",
    "metric_active_fg": "#45d0bc",
    "metric_smoke_fg": "#60a5fa",
    "metric_warning_fg": "#e4b86f",
    "metric_idle_fg": "#c8d2da",
    "textedit_bg": "#10171c",
    "textedit_border": "#24343f",
    "textedit_fg": "#d7e2ea",
    "group_bg": "transparent",
    "group_border": "#20303a",
    "group_title_fg": "#e7edf1",
    "group_title_accent_fg": "#7dd7c5",
    "button_bg": "#22313a",
    "button_border": "#48606e",
    "button_fg": "#edf3f7",
    "button_hover_bg": "#2b3f4b",
    "button_pressed_bg": "#19262e",
    "button_running_bg": "#193238",
    "button_running_border": "#45d0bc",
    "button_running_fg": "#f3fbf8",
    "button_disabled_fg": "#6f7f89",
    "button_disabled_border": "#22313a",
    "button_disabled_bg": "#0f1519",
    "status_bg": "#11191f",
    "status_fg": "#c9d5dc",
    "toggle_bg": "#11191f",
    "toggle_border": "#2b3d48",
    "toggle_fg": "#edf3f7",
    "toggle_hover_bg": "#18242c",
    "toggle_pressed_bg": "#0c1217",
    "sidebar_bg": "#11191f",
    "sidebar_border": "#24343f",
    "nav_active_bg": "#22383d",
    "nav_active_fg": "#7dd7c5",
    "card_description_fg": "#99a9b5",
    "badge_bg": "#24343f",
    "badge_fg": "#c8d2da",
    "tooltip_bg": "#25343d",
    "tooltip_border": "#557080",
    "tooltip_fg": "#f3f7fa",
}

LIGHT_THEME = {
    "window_bg": "#f2ede5",
    "window_fg": "#2c3942",
    "frame_bg": "#faf7f1",
    "frame_border": "#d8d0c5",
    "summary_panel_bg": "#fcf9f3",
    "summary_panel_border": "#ddd4c8",
    "summary_card_bg": "#f1eadf",
    "summary_card_border": "transparent",
    "status_strip_bg": "#f7f1e8",
    "status_strip_border": "#ddd2c4",
    "status_separator": "#ddd4c7",
    "status_item_idle_bar": "#c8bfb3",
    "status_title_fg": "#7c7368",
    "title_fg": "#2d3940",
    "subtitle_fg": "#746c62",
    "metric_label_fg": "#7c7368",
    "metric_value_fg": "#2d3940",
    "metric_active_fg": "#2d7f6d",
    "metric_smoke_fg": "#2563eb",
    "metric_warning_fg": "#a97118",
    "metric_idle_fg": "#4e5a62",
    "textedit_bg": "#fffdf9",
    "textedit_border": "#ddd4c8",
    "textedit_fg": "#314049",
    "group_bg": "transparent",
    "group_border": "#ded6cc",
    "group_title_fg": "#2d3940",
    "group_title_accent_fg": "#2d7f6d",
    "button_bg": "#f8f3eb",
    "button_border": "#d9d0c3",
    "button_fg": "#2c3942",
    "button_hover_bg": "#efe6d9",
    "button_pressed_bg": "#e3d8c8",
    "button_running_bg": "#dcede3",
    "button_running_border": "#3f8a72",
    "button_running_fg": "#28483e",
    "button_disabled_fg": "#91897e",
    "button_disabled_border": "#ddd4c8",
    "button_disabled_bg": "#f1ece4",
    "status_bg": "#f3ede4",
    "status_fg": "#625b52",
    "toggle_bg": "#f8f3eb",
    "toggle_border": "#d9d0c3",
    "toggle_fg": "#2c3942",
    "toggle_hover_bg": "#efe6d9",
    "toggle_pressed_bg": "#e3d8c8",
    "sidebar_bg": "#f7f1e8",
    "sidebar_border": "#ddd2c4",
    "nav_active_bg": "#dcede3",
    "nav_active_fg": "#2d7f6d",
    "card_description_fg": "#746c62",
    "badge_bg": "#ece4d8",
    "badge_fg": "#625b52",
    "tooltip_bg": "#fffdf9",
    "tooltip_border": "#b9aea0",
    "tooltip_fg": "#25323a",
}


def build_launcher_theme(palette):
    theme_values = dict(palette, header_action_height=HEADER_ACTION_HEIGHT)
    return """
QMainWindow, QWidget#centralwidget {{
    background-color: {window_bg};
    color: {window_fg};
    font-family: "IBM Plex Sans", "Source Han Sans SC", "Segoe UI", sans-serif;
}}

QFrame {{
    background-color: {frame_bg};
    border: 1px solid {frame_border};
    border-radius: 10px;
}}

QFrame#frame {{
    background-color: {frame_bg};
    border: 1px solid {frame_border};
    border-radius: 10px;
}}

QFrame#frame_2 {{
    background: transparent;
    border: none;
    border-radius: 0px;
}}

QFrame#summaryPanel {{
    background-color: {summary_panel_bg};
    border: 1px solid {summary_panel_border};
    border-radius: 10px;
}}

QFrame#summaryCard {{
    background-color: {summary_card_bg};
    border: 1px solid {summary_card_border};
    border-radius: 12px;
}}

QLabel#summaryTitle {{
    background: transparent;
    border: none;
    color: {title_fg};
    font-size: 23px;
    font-weight: 700;
    letter-spacing: 0.3px;
}}

QLabel#summarySubtitle {{
    color: {subtitle_fg};
    font-size: 12px;
    line-height: 1.4;
}}

QLabel#summaryMetricLabel {{
    color: {metric_label_fg};
    font-size: 10px;
    font-weight: 600;
    text-transform: uppercase;
}}

QLabel#summaryMetricValue {{
    color: {metric_value_fg};
    font-size: 16px;
    font-weight: 700;
}}

QLabel#summaryMetricValue[state="active"] {{
    color: {metric_active_fg};
}}

QLabel#summaryMetricValue[state="warning"] {{
    color: {metric_warning_fg};
}}

QLabel#summaryMetricValue[state="idle"] {{
    color: {metric_idle_fg};
}}

QTextEdit#textEdit {{
    background-color: {textedit_bg};
    border: 1px solid {textedit_border};
    border-radius: 12px;
    padding: 12px;
    color: {textedit_fg};
    font-family: "JetBrains Mono", "Cascadia Mono", "Consolas", monospace;
    font-size: 12px;
}}

QPushButton {{
    background-color: {button_bg};
    border: 1px solid {button_border};
    border-radius: 12px;
    color: {button_fg};
    padding: 10px 12px;
    min-height: 52px;
    font-size: 12px;
    font-weight: 700;
    text-align: center;
}}

QPushButton[compact="true"] {{
    padding: 0px 12px;
    min-height: {header_action_height}px;
    max-height: {header_action_height}px;
    border-radius: 11px;
    font-size: 11px;
}}

QFrame#appBrowser {{
    background: transparent;
    border: none;
    border-radius: 0px;
}}

QWidget#appSidebar {{
    background-color: {sidebar_bg};
    border: 1px solid {sidebar_border};
    border-radius: 10px;
}}

QLabel#sidebarTitle, QLabel#browserTitle {{
    background: transparent;
    border: none;
    color: {title_fg};
    font-size: 15px;
    font-weight: 800;
}}

QLabel#resultCount {{
    background: transparent;
    border: none;
    color: {subtitle_fg};
    font-size: 11px;
    font-weight: 600;
}}

QPushButton[nav="true"] {{
    background: transparent;
    border: none;
    border-radius: 8px;
    color: {subtitle_fg};
    min-height: 36px;
    padding: 0px 10px;
    text-align: left;
    font-size: 12px;
    font-weight: 700;
}}

QPushButton[nav="true"]:hover {{
    background-color: {button_hover_bg};
}}

QPushButton[nav="true"]:checked {{
    background-color: {nav_active_bg};
    color: {nav_active_fg};
}}

QLineEdit#appSearch {{
    background-color: {textedit_bg};
    border: 1px solid {textedit_border};
    border-radius: 10px;
    color: {window_fg};
    min-height: 36px;
    padding: 0px 12px;
    font-size: 12px;
}}

QLineEdit#appSearch:focus {{
    border-color: {button_running_border};
}}

QToolTip {{
    background-color: {tooltip_bg};
    border: 1px solid {tooltip_border};
    border-radius: 5px;
    color: {tooltip_fg};
    padding: 5px 7px;
    font-size: 11px;
    font-weight: 500;
}}

QScrollArea#appScroll {{
    background-color: {window_bg};
    border: none;
}}

QWidget#appScrollViewport, QWidget#appGridHost {{
    background-color: {window_bg};
    border: none;
}}

QPushButton[appCard="true"] {{
    min-height: 104px;
    max-height: 104px;
    padding: 0px;
    text-align: left;
}}

QLabel[cardRole="title"] {{
    background: transparent;
    border: none;
    color: {button_fg};
    font-size: 13px;
    font-weight: 800;
}}

QLabel[cardRole="description"] {{
    background: transparent;
    border: none;
    color: {card_description_fg};
    font-size: 11px;
    font-weight: 500;
}}

QLabel[cardRole="badge"] {{
    background-color: {badge_bg};
    border: none;
    border-radius: 7px;
    color: {badge_fg};
    padding: 2px 7px;
    font-size: 9px;
    font-weight: 800;
}}

QLabel[cardRole="badge"][tone="running"] {{
    background-color: {button_running_bg};
    color: {metric_active_fg};
}}

QLabel[cardRole="badge"][tone="warning"] {{
    color: {metric_warning_fg};
}}

QPushButton[appCard="true"]:disabled QLabel[cardRole="title"],
QPushButton[appCard="true"]:disabled QLabel[cardRole="description"] {{
    color: {button_disabled_fg};
}}

QPushButton:hover {{
    background-color: {button_hover_bg};
}}

QPushButton:pressed {{
    background-color: {button_pressed_bg};
}}

QPushButton[running="true"] {{
    background-color: {button_running_bg};
    border-color: {button_running_border};
    color: {button_running_fg};
}}

QPushButton:disabled {{
    color: {button_disabled_fg};
    border-color: {button_disabled_border};
    background-color: {button_disabled_bg};
}}

QPushButton[realStatus="read_only"] {{
    border-color: {status_item_idle_bar};
}}

QPushButton[realStatus="write_blocked"] {{
    border-color: {metric_warning_fg};
}}

QPushButton[realStatus="write_smoke_passed"] {{
    border-color: {metric_smoke_fg};
}}

QPushButton[realStatus="commissioned"] {{
    border-color: {metric_active_fg};
}}

QPushButton#shutdownButton {{
    padding: 0px 12px;
    height: {header_action_height}px;
    min-height: {header_action_height}px;
    max-height: {header_action_height}px;
    border-radius: 11px;
    font-size: 11px;
}}

QComboBox {{
    background-color: {button_bg};
    border: 1px solid {button_border};
    border-radius: 11px;
    color: {button_fg};
    padding: 0px 10px;
    min-height: {header_action_height}px;
    max-height: {header_action_height}px;
    font-size: 11px;
    font-weight: 700;
}}

QComboBox:hover {{
    background-color: {button_hover_bg};
}}

QComboBox::drop-down {{
    border: none;
    width: 22px;
}}

QLabel[role="field"] {{
    color: {metric_label_fg};
    background: transparent;
    border: none;
    font-size: 10px;
    font-weight: 700;
    text-transform: uppercase;
}}

QMessageBox {{
    background-color: {frame_bg};
    color: {window_fg};
}}

QMessageBox QLabel {{
    color: {window_fg};
    background: transparent;
    border: none;
    font-size: 12px;
    font-weight: 600;
}}

QMessageBox QPushButton {{
    background-color: {button_bg};
    border: 1px solid {button_border};
    border-radius: 8px;
    color: {button_fg};
    min-width: 72px;
    min-height: 28px;
    padding: 4px 12px;
    font-weight: 700;
}}

QMessageBox QPushButton:hover {{
    background-color: {button_hover_bg};
}}

QToolButton#themeToggleButton {{
    background-color: {toggle_bg};
    border: 1px solid {toggle_border};
    border-radius: 11px;
    color: {toggle_fg};
    padding: 0px;
    min-width: {header_action_height}px;
    max-width: {header_action_height}px;
    min-height: {header_action_height}px;
    max-height: {header_action_height}px;
    font-size: 14px;
    font-weight: 700;
}}

QToolButton#themeToggleButton:hover {{
    background-color: {toggle_hover_bg};
}}

QToolButton#themeToggleButton:pressed {{
    background-color: {toggle_pressed_bg};
}}

QStatusBar {{
    background-color: {status_bg};
    color: {status_fg};
}}

""".format_map(theme_values)


def build_app_scrollbar_theme(palette):
    return """
QScrollBar:vertical {{
    background: {window_bg};
    border: none;
    width: 10px;
    margin: 0px;
}}

QScrollBar::handle:vertical {{
    background-color: {button_border};
    border: 2px solid {window_bg};
    border-radius: 5px;
    min-height: 44px;
}}

QScrollBar::handle:vertical:hover {{
    background-color: {button_running_border};
}}

QScrollBar::add-line:vertical,
QScrollBar::sub-line:vertical {{
    background: transparent;
    border: none;
    height: 0px;
}}

QScrollBar::add-page:vertical,
QScrollBar::sub-page:vertical {{
    background: transparent;
}}
""".format_map(palette)


def build_status_strip_theme(palette):
    theme_values = dict(
        palette,
        status_tone_info_bar="#60a5fa",
        status_tone_success_bar=palette["metric_active_fg"],
        status_tone_warning_bar=palette["metric_warning_fg"],
        status_tone_danger_bar="#f87171" if palette["window_bg"] != "#0f1519" else "#ef8a7e",
        status_tone_info_fg="#1d4ed8" if palette["window_bg"] != "#0f1519" else "#8bc5ff",
        status_tone_success_fg="#166534" if palette["window_bg"] != "#0f1519" else palette["metric_active_fg"],
        status_tone_warning_fg="#b45309" if palette["window_bg"] != "#0f1519" else palette["metric_warning_fg"],
        status_tone_danger_fg="#b91c1c" if palette["window_bg"] != "#0f1519" else "#ef8a7e",
        status_tone_subtle_fg="#475569" if palette["window_bg"] != "#0f1519" else palette["metric_idle_fg"],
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
QFrame#statusItem[tone="info"] {{
    border-left-color: {status_tone_info_bar};
}}
QFrame#statusItem[tone="success"] {{
    border-left-color: {status_tone_success_bar};
}}
QFrame#statusItem[tone="warning"] {{
    border-left-color: {status_tone_warning_bar};
}}
QFrame#statusItem[tone="danger"] {{
    border-left-color: {status_tone_danger_bar};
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
QLabel[role="value"][tone="info"] {{
    color: {status_tone_info_fg};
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
QLabel[role="value"][tone="danger"] {{
    color: {status_tone_danger_fg};
    background: transparent;
    border: none;
    font-size: 14px;
    font-weight: 700;
}}
""".format_map(theme_values)


class LauncherStatusStrip(QWidget):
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
        container.setMinimumWidth(102)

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
        return value_label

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
        if tooltip is not None:
            container.setToolTip(tooltip)
            value_label.setToolTip(tooltip)
        self._refresh_tone(container, value_label)

    @staticmethod
    def _refresh_tone(container, value_label):
        container.style().unpolish(container)
        container.style().polish(container)
        value_label.style().unpolish(value_label)
        value_label.style().polish(value_label)
        container.update()
        value_label.update()


class LauncherAppButton(QPushButton):
    """A launch button that keeps purpose and safety state visible."""

    def __init__(self, title, description, parent=None):
        super().__init__(parent)
        self.setProperty("appCard", True)
        self._palette = DARK_THEME
        self.setCursor(Qt.PointingHandCursor)
        self.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Fixed)
        self.setFixedHeight(104)

        outer = QVBoxLayout(self)
        outer.setContentsMargins(14, 12, 14, 11)
        outer.setSpacing(7)

        header = QHBoxLayout()
        header.setContentsMargins(0, 0, 0, 0)
        header.setSpacing(8)
        self.title_label = QLabel(title, self)
        self.title_label.setProperty("cardRole", "title")
        self.title_label.setAttribute(Qt.WA_TransparentForMouseEvents)
        header.addWidget(self.title_label, 1)

        self.badge_label = QLabel("READY", self)
        self.badge_label.setProperty("cardRole", "badge")
        self.badge_label.setProperty("tone", "neutral")
        self.badge_label.setAlignment(Qt.AlignCenter)
        self.badge_label.setAttribute(Qt.WA_TransparentForMouseEvents)
        header.addWidget(self.badge_label, 0, Qt.AlignTop)

        self.description_label = QLabel(description, self)
        self.description_label.setProperty("cardRole", "description")
        self.description_label.setWordWrap(True)
        self.description_label.setAlignment(Qt.AlignLeft | Qt.AlignTop)
        self.description_label.setAttribute(Qt.WA_TransparentForMouseEvents)

        outer.addLayout(header)
        outer.addWidget(self.description_label, 1)
        super().setText("")

    def setText(self, text):
        if hasattr(self, "title_label"):
            self.title_label.setText(text)
            return
        super().setText(text)

    def set_badge(self, text, tone="neutral"):
        self.badge_label.setText(text)
        self.badge_label.setProperty("tone", tone)
        self.badge_label.style().unpolish(self.badge_label)
        self.badge_label.style().polish(self.badge_label)
        self.badge_label.update()
        self.apply_palette(self._palette)

    def apply_palette(self, palette):
        self._palette = palette
        if not self.isEnabled():
            background = palette["button_disabled_bg"]
            border = palette["button_disabled_border"]
            title = palette["button_disabled_fg"]
            description = palette["button_disabled_fg"]
        elif self.property("running"):
            background = palette["button_running_bg"]
            border = palette["button_running_border"]
            title = palette["button_running_fg"]
            description = palette["card_description_fg"]
        else:
            background = palette["button_bg"]
            border = palette["button_border"]
            title = palette["button_fg"]
            description = palette["card_description_fg"]

        self.setStyleSheet(
            "QPushButton {"
            f"background-color: {background}; border: 1px solid {border};"
            "border-radius: 10px; padding: 0px; text-align: left;"
            "}"
            "QPushButton:hover {"
            f"background-color: {palette['button_hover_bg']};"
            "}"
            "QPushButton:pressed {"
            f"background-color: {palette['button_pressed_bg']};"
            "}"
        )
        self.title_label.setStyleSheet(
            f"background: transparent; border: none; color: {title};"
            "font-size: 13px; font-weight: 800;"
        )
        self.description_label.setStyleSheet(
            f"background: transparent; border: none; color: {description};"
            "font-size: 11px; font-weight: 500;"
        )
        badge_color = (
            palette["metric_active_fg"]
            if self.badge_label.property("tone") == "running"
            else palette["metric_warning_fg"]
            if self.badge_label.property("tone") == "warning"
            else palette["badge_fg"]
        )
        self.badge_label.setStyleSheet(
            f"background-color: {palette['badge_bg']}; color: {badge_color};"
            "border: none; border-radius: 7px; padding: 2px 7px;"
            "font-size: 9px; font-weight: 800;"
        )


class SidebarNavButton(QPushButton):
    """Sidebar filter with a stable, right-aligned running count."""

    def __init__(self, text, parent=None):
        super().__init__(parent)
        self._label = text
        self._running_count = 0
        self._show_running_count = False
        self._palette = DARK_THEME
        self.setProperty("nav", True)
        self.setCursor(Qt.PointingHandCursor)
        self.setAccessibleName(text)

    def set_running_count(self, count, *, always_show=False):
        self._running_count = int(count)
        self._show_running_count = always_show or count > 0
        self.update()

    def apply_palette(self, palette):
        self._palette = palette
        self.update()

    def paintEvent(self, event):
        super().paintEvent(event)
        painter = QPainter(self)
        painter.setFont(self.font())
        label_color = (
            self._palette["metric_active_fg"]
            if self.property("navRunning")
            else self._palette["nav_active_fg"]
            if self.isChecked()
            else self._palette["subtitle_fg"]
        )
        content_rect = self.rect().adjusted(10, 0, -10, 0)
        count_width = 26 if self._show_running_count else 0
        label_rect = content_rect.adjusted(0, 0, -count_width, 0)
        painter.setPen(QColor(label_color))
        painter.drawText(label_rect, Qt.AlignLeft | Qt.AlignVCenter, self._label)
        if self._show_running_count:
            count_rect = content_rect.adjusted(content_rect.width() - count_width, 0, 0, 0)
            painter.setPen(QColor(self._palette["metric_active_fg"]))
            painter.drawText(
                count_rect,
                Qt.AlignRight | Qt.AlignVCenter,
                str(self._running_count),
            )


APP_CATEGORIES = {
    "running": "Running Apps",
    "all": "All Apps",
    "monitoring": "Monitoring & Diagnostics",
    "measurement": "Measurement & Correction",
    "rf": "RF",
    "feedback": "Feedback",
    "simulation": "VA & Optimization",
    "tools": "Machine & Tools",
}

APP_CATEGORY_NAV_LABELS = {
    "running": "Running",
    "all": "All Apps",
    "monitoring": "Monitoring",
    "measurement": "Measurement",
    "rf": "RF",
    "feedback": "Feedback",
    "simulation": "VA & Optimization",
    "tools": "Machine & Tools",
}

APP_ACCESS_LABELS = {
    "read": "READ ONLY",
    "write": "WRITE",
    "tool": "TOOL",
}


APP_DEFINITIONS = {
    "startup_shutdown": {
        "button_name": "startup_shutdown_button",
        "category": "tools",
        "access": "write",
        "button_text": "Machine Start/Stop",
        "label": "Machine Start/Stop",
        "description": "Run the daily equipment startup and shutdown workflows.",
        "machine_ids": ("half",),
        "workflow_name": "startup_shutdown",
    },
    "magnet_cycle": {
        "button_name": "magnet_cycle_button",
        "category": "tools",
        "access": "write",
        "button_text": "Magnet Cycle",
        "label": "Magnet Cycle",
        "window_title_patterns": ("Magnet Cycle",),
        "description": "Cycle magnet currents within machine limits using the selected machine and control backend.",
        "workflow_name": "magnet_cycle",
        "cmd": ["python3", "main.py", "--epics"],
        "cwd": ROOT / "src/apps/magnet_cycle",
    },
    "energy_buttons": {
        "button_name": "energy_buttons_button",
        "category": "tools",
        "access": "write",
        "button_text": "Q Energy Reference",
        "label": "Q Energy Reference",
        "window_title_patterns": ("HALF · Q Energy Reference",),
        "description": "Adjust HALF L02–L18 energy references. Arrows write immediately and update quadrupole currents through the existing controls.",
        "machine_ids": ("half",),
        "workflow_name": "energy_buttons",
        "cmd": ["python3", "main.py", "--epics"],
        "cwd": ROOT / "src/apps/energy_buttons",
    },
    "pv_connection_check": {
        "button_name": "pv_connection_check_button",
        "category": "tools",
        "access": "read",
        "button_text": "PV Diagnostics",
        "label": "PV Diagnostics",
        "window_title_patterns": ("PV Diagnostics",),
        "description": "Inspect EPICS connectivity and setpoint/readback agreement without writing PVs.",
        "cmd": ["python3", "main.py"],
        "cwd": ROOT / "src/apps/pv_connection_check",
    },
    "vm_manager": {
        "button_name": "vmbtn",
        "category": "simulation",
        "access": "tool",
        "button_text": "Virtual Accelerator",
        "label": "Virtual Accelerator",
        "window_title_patterns": ("VM Control", "Virtual Machine"),
        "description": "Manage the virtual machine and softIOC workflow.",
        "cmd": ["python3", "mainVM.py"],
        "cwd": ROOT / "src/virtual_machine/half_elegant",
    },
    "setpoint_transfer": {
        "button_name": "setpoint_transfer_button",
        "category": "tools",
        "access": "write",
        "button_text": "Machine Setpoints",
        "label": "Machine Setpoints",
        "window_title_patterns": ("Machine Setpoints",),
        "description": "Compare design Quad K1 values with the VM control backend and apply them after confirmation.",
        "cmd": ["python3", "main.py"],
        "cwd": ROOT / "src/apps/setpoint_transfer",
    },
    "machine_snapshot": {
        "button_name": "machine_snapshot_button",
        "category": "tools",
        "access": "write",
        "button_text": "Machine Snapshot",
        "label": "Machine Snapshot",
        "window_title_patterns": ("Machine Snapshot",),
        "description": "Save, compare, and restore machine setpoints.",
        "cmd": ["python3", "main.py"],
        "cwd": ROOT / "src/apps/machine_snapshot",
    },
    "optimization": {
        "button_name": "online_opt",
        "category": "simulation",
        "access": "tool",
        "button_text": "Optimization",
        "label": "Optimization",
        "window_title_patterns": ("GOTAcc Studio", "Optimization"),
        "description": "Open the GOTAcc optimization workflow.",
        "cmd": ["python3", "mainOPT.py"],
        "cwd": ROOT / "src/optimization",
    },
    "orbitdisplay": {
        "button_name": "orbitdisplay",
        "category": "monitoring",
        "access": "read",
        "button_text": "Orbit Display",
        "label": "Orbit Display",
        "window_title_patterns": ("Orbit Display",),
        "description": "View BPM orbit readings for the selected machine/backend.",
        "cmd": ["python3", "main.py"],
        "cwd": ROOT / "src/apps/orbit_display",
    },
    "beammonitor": {
        "button_name": "beammonitor",
        "category": "monitoring",
        "access": "read",
        "button_text": "Beam Monitor",
        "label": "Beam Monitor",
        "window_title_patterns": ("Beam Monitor",),
        "description": "View beam images and monitor profile diagnostics.",
        "cmd": ["python3", "main.py"],
        "cwd": ROOT / "src/apps/beam_monitor",
    },
    "ct_monitor": {
        "button_name": "ct_monitor_button",
        "category": "monitoring",
        "access": "read",
        "button_text": "CT Monitor",
        "label": "CT Monitor",
        "window_title_patterns": ("CT Monitor", "CT Transmission Monitor"),
        "description": "Monitor CT signals and calculate ICT transmission efficiency.",
        "workflow_name": "ct_monitor",
        "cmd": ["python3", "main.py"],
        "cwd": ROOT / "src/apps/ct_monitor",
    },
    "jitter": {
        "button_name": "jitter_plot",
        "category": "simulation",
        "access": "write",
        "button_text": "Jitter Analysis",
        "label": "Jitter Analysis",
        "window_title_patterns": ("Jitter Analysis",),
        "description": "Analyze shot-to-shot beam and signal jitter.",
        "cmd": ["python3", "main.py"],
        "cwd": ROOT / "src/apps/jitter",
    },
    "energy_spectrum": {
        "button_name": "energy_spectrum",
        "category": "monitoring",
        "access": "write",
        "button_text": "Energy Spectrum",
        "label": "Energy Spectrum",
        "window_title_patterns": ("Energy Spectrum",),
        "description": "Analyze the ESA energy spectrum workflow.",
        "cmd": ["python3", "main.py"],
        "cwd": ROOT / "src/apps/energy_spectrum",
    },
    "rf_phase_scan": {
        "button_name": "rf_phase_scan_button",
        "category": "rf",
        "access": "write",
        "button_text": "RF Tuning",
        "label": "RF Tuning",
        "window_title_patterns": (
            "RF Tuning",
            "RF Phase Tuning",
            "RF Phase-Energy Gain Scan",
            "RF Phase–Energy Gain Scan",
            "RF Phase Scan",
        ),
        "description": "Power Scan of KLY forward power versus LLRF AMP. Phase Scan for Transmission Recovery with BPM SUM and Crest & Gain.",
        "workflow_name": "rf_phase_scan",
        "cmd": ["python3", "main.py"],
        "cwd": ROOT / "src/apps/rf_phase_scan",
    },
    "bba": {
        "button_name": "BBA",
        "category": "measurement",
        "access": "write",
        "button_text": "BBA",
        "label": "BBA",
        "window_title_patterns": ("BBA",),
        "description": "Run beam-based alignment scans and recalculation.",
        "cmd": ["python3", "main.py"],
        "cwd": ROOT / "src/apps/bba",
    },
    "orbit_correct": {
        "button_name": "orbit_correct",
        "category": "measurement",
        "access": "write",
        "button_text": "Orbit Correct",
        "label": "Orbit Correct",
        "window_title_patterns": ("Orbit Correction", "Orbit Correct"),
        "description": "Measure response matrices and apply orbit correction.",
        "cmd": ["python3", "mainOrbCor.py"],
        "cwd": ROOT / "src/apps/orbit_correct",
    },
    "solenoid_centering": {
        "button_name": "solenoid_centering_button",
        "category": "measurement",
        "access": "write",
        "button_text": "Solenoid Centering",
        "label": "Solenoid Centering",
        "window_title_patterns": ("Solenoid Centering",),
        "description": "Find corrector settings that minimize BPM sensitivity to solenoid scans.",
        "workflow_name": "solenoid_centering",
        "cmd": ["python3", "main.py"],
        "cwd": ROOT / "src/apps/solenoid_centering",
    },
    "solenoid_field_guide": {
        "button_name": "solenoid_field_guide_button",
        "category": "tools",
        "access": "tool",
        "button_text": "Solenoid Field Guide",
        "label": "Solenoid Field Guide",
        "window_title_patterns": ("Solenoid Field Guide",),
        "description": "Calculate HALF solenoid currents from measured field calibration.",
        "cmd": ["python3", "main.py"],
        "cwd": ROOT / "src/apps/solenoid_field_guide",
        "machine_ids": ("half",),
    },
    "symmetric_quad_adjust": {
        "button_name": "symmetric_quad_adjust_button",
        "category": "tools",
        "access": "write",
        "button_text": "Symmetric Quad Adjust",
        "label": "Symmetric Quad Adjust",
        "window_title_patterns": ("Symmetric Quadrupole Adjust",),
        "description": "Adjust configured mirror quadrupoles together in K1, or set one K1 directly.",
        "workflow_name": "symmetric_quad_adjust",
        "machine_ids": ("half",),
        "cmd": ["python3", "main.py"],
        "cwd": ROOT / "src/apps/symmetric_quad_adjust",
    },
    "emitmeasure": {
        "button_name": "emitmeasure",
        "category": "measurement",
        "access": "write",
        "button_text": "Emittance",
        "label": "Emittance",
        "window_title_patterns": ("Emittance Measurement", "Emittance & Twiss"),
        "description": "Run quadrupole-scan emittance measurement and Twiss analysis.",
        "cmd": ["python3", "main.py"],
        "cwd": ROOT / "src/apps/emit_measure",
    },
    "dispersion_correction": {
        "button_name": "dispersion_correction_button",
        "category": "measurement",
        "access": "write",
        "button_text": "Dispersion Correction",
        "label": "Dispersion Correction",
        "window_title_patterns": ("Dispersion Correction",),
        "description": "Measure and correct horizontal effective dispersion in an achromat section.",
        "workflow_name": "dispersion_correction",
        "cmd": ["python3", "main.py"],
        "cwd": ROOT / "src/apps/dispersion_correction",
    },
    "power_source_timing": {
        "button_name": "power_source_timing_button",
        "category": "rf",
        "access": "write",
        "button_text": "RF Power Source Timing",
        "label": "RF Power Source Timing",
        "window_title_patterns": ("RF Power Source Timing",),
        "description": "Adjust linked RF power-source timing channels together or individually.",
        "workflow_name": "power_source_timing",
        "cmd": ["python3", "main.py"],
        "cwd": ROOT / "src/apps/power_source_timing",
    },
    "llrf_control": {
        "button_name": "llrf_control_button",
        "category": "rf",
        "access": "write",
        "button_text": "LLRF Amplitude & Phase",
        "label": "LLRF Amplitude & Phase",
        "window_title_patterns": ("LLRF Amplitude & Phase",),
        "description": "Adjust the selected LLRF phase and amplitude setpoints.",
        "workflow_name": "llrf_control",
        "cmd": ["python3", "main.py"],
        "cwd": ROOT / "src/apps/llrf_control",
    },
    "energy_feedback": {
        "button_name": "energy_feedback_button",
        "category": "feedback",
        "access": "write",
        "button_text": "Energy Feedback",
        "label": "Energy Feedback",
        "window_title_patterns": ("Energy Stabilizer", "Energy Feedback"),
        "description": "Profile-driven energy feedback with verified actuator writes.",
        "workflow_name": "energy_feedback",
        "cmd": ["python3", "main.py"],
        "cwd": ROOT / "src/apps/energy_feedback",
    },
    "hv_control": {
        "button_name": "hv_control_button",
        "category": "rf",
        "access": "write",
        "button_text": "HV Modulator Control",
        "label": "HV Modulator Control",
        "window_title_patterns": ("HV Modulator Control",),
        "description": "View and set all modulator high-voltage channels and enable states.",
        "workflow_name": "hv_control",
        "machine_ids": ("half",),
        "cmd": ["python3", "main.py"],
        "cwd": ROOT / "src/apps/hv_control",
    },
    "hv_feedback": {
        "button_name": "hv_feedback_button",
        "category": "feedback",
        "access": "write",
        "button_text": "HV Feedback",
        "label": "HV Feedback",
        "window_title_patterns": ("HV Feedback",),
        "description": "Monitor and stabilize KLY1 amplitude with modulator high-voltage feedback.",
        "workflow_name": "hv_feedback",
        "cmd": ["python3", "main.py"],
        "cwd": ROOT / "src/apps/hv_feedback",
    },
}

PROFILE_MANAGED_APP_KEYS = {
    "startup_shutdown": "startup_shutdown",
    "magnet_cycle": "magnet_cycle",
    "orbitdisplay": "orbit_display",
    "beammonitor": "beam_monitor",
    "ct_monitor": "ct_monitor",
    "energy_spectrum": "energy_spectrum",
    "energy_feedback": "energy_feedback",
    "rf_phase_scan": "rf_phase_scan",
    "bba": "bba",
    "orbit_correct": "orbit_correct",
    "solenoid_centering": "solenoid_centering",
    "emitmeasure": "emit_measure",
    "dispersion_correction": "dispersion_correction",
    "hv_control": "hv_control",
    "hv_feedback": "hv_feedback",
    "power_source_timing": "power_source_timing",
    "llrf_control": "llrf_control",
    "symmetric_quad_adjust": "symmetric_quad_adjust",
}


class myWindow(QMainWindow, Ui_MainWindow):
    def __init__(self):
        super().__init__()
        self.setupUi(self)
        self._settings = QSettings(
            QSettings.IniFormat, QSettings.UserScope, "HALF Linac", "Control Room"
        )
        self._settings.setFallbacksEnabled(False)
        self._set_runtime(*self._load_initial_runtime())
        self.process_manager = ManagedProcessGroup(notify=self._notify)
        self.process_manager.install_signal_handlers()

        self.current_theme = "dark"
        self.startup_shutdown_window = None
        self.managed_buttons = {}
        self.app_support_status = {}
        self.app_real_status = {}
        self.current_app_category = "all"

        self._configure_window()
        self._build_summary_panel()
        self._build_app_browser()
        self._configure_app_buttons()
        self._refresh_machine_capabilities()
        self._configure_session_buttons()
        self._apply_theme()
        self._update_app_filter()
        self._reset_activity_log()

        self.refresh_timer = QTimer(self)
        self.refresh_timer.timeout.connect(self._refresh_process_state)
        self.refresh_timer.start(1000)
        self._refresh_process_state()

    def _load_initial_runtime(self):
        machine_id = os.environ.get(MACHINE_ID_ENV) or os.environ.get(LEGACY_MACHINE_ID_ENV)
        backend = os.environ.get(CONTROL_BACKEND_ENV) or os.environ.get(LEGACY_CONTROL_BACKEND_ENV)
        if not machine_id and not backend:
            saved_runtime = self._load_saved_runtime()
            if saved_runtime is not None:
                return saved_runtime

        profile = load_profile(machine_id)
        return profile, normalize_mode(backend or profile.machine.default_mode, "control_backend")

    def _load_saved_runtime(self):
        selection = self._settings.value(RUNTIME_SELECTION_KEY)
        if not isinstance(selection, list) or len(selection) != 2:
            return None
        machine_id, backend = selection
        if not isinstance(machine_id, str) or not machine_id.strip() or backend not in ("vm", "real"):
            return None
        try:
            profile = load_profile(machine_id)
        except MachineProfileError:
            return None
        if backend in profile.control_backends:
            return profile, backend
        return None

    def _set_runtime(self, profile, control_backend):
        self.machine_profile = profile
        self.control_backend = control_backend
        os.environ[MACHINE_ID_ENV] = profile.machine.id
        os.environ[LEGACY_MACHINE_ID_ENV] = profile.machine.id
        os.environ[CONTROL_BACKEND_ENV] = control_backend
        os.environ[LEGACY_CONTROL_BACKEND_ENV] = control_backend

    def _save_runtime_selection(self):
        self._settings.setValue(
            RUNTIME_SELECTION_KEY, [self.machine_profile.machine.id, self.control_backend]
        )
        self._settings.sync()
        if self._settings.status() != QSettings.NoError:
            self._notify("Could not save the runtime selection.")

    def _configure_window(self):
        self.setWindowTitle(f"{self.machine_profile.machine.display_name} Control Room")
        icon = build_launcher_icon()
        if not icon.isNull():
            self.setWindowIcon(icon)
        self.resize(1240, 800)
        self.setMinimumSize(760, 720)
        self._apply_theme()
        self.textEdit.hide()
        self.textEdit.setMaximumHeight(160)
        self.textEdit.setReadOnly(True)
        self.textEdit.setAcceptRichText(False)
        self.textEdit.setUndoRedoEnabled(False)
        self.statusBar().showMessage(
            f"Control Room ready for {self.machine_profile.machine.display_name} ({self.control_backend}).",
            5000,
        )

    def _refresh_window_identity(self):
        self.setWindowTitle(f"{self.machine_profile.machine.display_name} Control Room")
        if hasattr(self, "summary_title"):
            self.summary_title.setText(f"{self.machine_profile.machine.display_name} Control Room")
        self.statusBar().showMessage(
            f"Control Room ready for {self.machine_profile.machine.display_name} ({self.control_backend}).",
            5000,
        )

    def _build_summary_panel(self):
        panel = QFrame(self.frame)
        panel.setObjectName("summaryPanel")
        panel.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Maximum)

        outer_layout = QVBoxLayout(panel)
        outer_layout.setContentsMargins(14, 12, 14, 12)
        outer_layout.setSpacing(8)

        header_layout = QGridLayout()
        header_layout.setContentsMargins(0, 0, 0, 0)
        header_layout.setHorizontalSpacing(12)
        header_layout.setVerticalSpacing(8)
        self.summary_header_layout = header_layout

        self.summary_title = QLabel(f"{self.machine_profile.machine.display_name} Control Room", panel)
        self.summary_title.setObjectName("summaryTitle")
        self.summary_title.setAlignment(Qt.AlignLeft | Qt.AlignVCenter)

        self.runtime_selector = RuntimeSelectorWidget(
            current_machine_id=self.machine_profile.machine.id,
            current_control_backend=self.control_backend,
            control_height=HEADER_ACTION_HEIGHT,
            machine_width=132,
            backend_width=118,
            parent=panel,
        )
        self.runtime_selector.apply_requested.connect(self._apply_runtime_selection)

        self.theme_toggle_button = QToolButton(panel)
        self.theme_toggle_button.setObjectName("themeToggleButton")
        self.theme_toggle_button.setSizePolicy(QSizePolicy.Fixed, QSizePolicy.Fixed)
        self.theme_toggle_button.setFixedSize(HEADER_ACTION_HEIGHT, HEADER_ACTION_HEIGHT)
        self.theme_toggle_button.setToolButtonStyle(Qt.ToolButtonTextOnly)
        self.theme_toggle_button.clicked.connect(self._toggle_theme)

        self.logs_button = QPushButton("Logs", panel)
        self.logs_button.setObjectName("logToggleButton")
        self.logs_button.setCheckable(True)
        self.logs_button.setProperty("compact", True)
        self.logs_button.setSizePolicy(QSizePolicy.Fixed, QSizePolicy.Fixed)
        self.logs_button.setFixedSize(88, HEADER_ACTION_HEIGHT)
        self.logs_button.setToolTip("Show or hide the current launcher activity log.")
        self.logs_button.toggled.connect(self._toggle_activity_log)

        self.shutdown_button = QPushButton("Shutdown Apps", panel)
        self.shutdown_button.setObjectName("shutdownButton")
        self.shutdown_button.setSizePolicy(QSizePolicy.Maximum, QSizePolicy.Fixed)
        self.shutdown_button.setMinimumWidth(132)
        self.shutdown_button.setFixedHeight(HEADER_ACTION_HEIGHT)
        self._update_summary_layout()

        outer_layout.addLayout(header_layout)

        self.status_panel = LauncherStatusStrip(panel)
        self.status_panel.add_item("real_access", "REAL ACCESS", "--")
        self.status_panel.add_item("running", "RUNNING", "0 apps")
        self.status_panel.finish()
        self.status_panel.apply_theme(DARK_THEME if self.current_theme == "dark" else LIGHT_THEME)
        self.status_panel.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Maximum)
        self._update_theme_toggle_button()

        outer_layout.addWidget(self.status_panel)
        self.verticalLayout.insertWidget(1, panel)
        self.verticalLayout.removeWidget(self.textEdit)
        self.verticalLayout.insertWidget(1, self.textEdit)

    def _build_app_browser(self):
        old_panel = self.frame_2
        panel_index = self.verticalLayout.indexOf(old_panel)
        self.verticalLayout.removeWidget(old_panel)
        old_panel.hide()
        old_panel.deleteLater()

        self.app_browser = QFrame(self.frame)
        self.app_browser.setObjectName("appBrowser")
        self.app_browser.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Expanding)
        browser_layout = QHBoxLayout(self.app_browser)
        browser_layout.setContentsMargins(0, 4, 0, 0)
        browser_layout.setSpacing(12)

        self.app_sidebar = QWidget(self.app_browser)
        self.app_sidebar.setObjectName("appSidebar")
        self.app_sidebar.setFixedWidth(190)
        sidebar_layout = QVBoxLayout(self.app_sidebar)
        sidebar_layout.setContentsMargins(10, 12, 10, 12)
        sidebar_layout.setSpacing(4)

        sidebar_title = QLabel("Applications", self.app_sidebar)
        sidebar_title.setObjectName("sidebarTitle")
        sidebar_layout.addWidget(sidebar_title)
        sidebar_layout.addSpacing(6)

        self.category_button_group = QButtonGroup(self)
        self.category_button_group.setExclusive(True)
        self.category_buttons = {}
        for category in APP_CATEGORIES:
            nav_label = APP_CATEGORY_NAV_LABELS[category]
            button = SidebarNavButton(nav_label, self.app_sidebar)
            button.setCheckable(True)
            button.setProperty("navRunning", category == "running")
            button.clicked.connect(
                lambda _checked=False, selected=category: self._select_app_category(selected)
            )
            self.category_button_group.addButton(button)
            self.category_buttons[category] = button
            sidebar_layout.addWidget(button)
        self.category_buttons["all"].setChecked(True)
        sidebar_layout.addStretch(1)

        content = QWidget(self.app_browser)
        content_layout = QVBoxLayout(content)
        content_layout.setContentsMargins(0, 0, 0, 0)
        content_layout.setSpacing(10)

        browser_header = QHBoxLayout()
        browser_header.setContentsMargins(0, 0, 0, 0)
        self.browser_title = QLabel(APP_CATEGORIES["all"], content)
        self.browser_title.setObjectName("browserTitle")
        browser_header.addWidget(self.browser_title)
        self.result_count = QLabel("", content)
        self.result_count.setObjectName("resultCount")
        browser_header.addWidget(self.result_count)
        browser_header.addStretch(1)
        self.app_search = QLineEdit(content)
        self.app_search.setObjectName("appSearch")
        self.app_search.setPlaceholderText("Search applications...")
        self.app_search.setClearButtonEnabled(True)
        self.app_search.setMaximumWidth(310)
        self.app_search.textChanged.connect(self._update_app_filter)
        browser_header.addWidget(self.app_search)
        content_layout.addLayout(browser_header)

        self.app_scroll = QScrollArea(content)
        self.app_scroll.setObjectName("appScroll")
        self.app_scroll.setWidgetResizable(True)
        self.app_scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarAlwaysOff)
        self.app_scroll.viewport().setObjectName("appScrollViewport")
        self.app_scroll.viewport().setAttribute(Qt.WA_StyledBackground, True)
        self.app_grid_host = QWidget(self.app_scroll)
        self.app_grid_host.setObjectName("appGridHost")
        self.app_grid_host.setAttribute(Qt.WA_StyledBackground, True)
        self.app_grid = QGridLayout(self.app_grid_host)
        self.app_grid.setContentsMargins(0, 0, 8, 0)
        self.app_grid.setHorizontalSpacing(10)
        self.app_grid.setVerticalSpacing(10)
        self.app_grid.setAlignment(Qt.AlignTop)
        self.app_scroll.setWidget(self.app_grid_host)
        content_layout.addWidget(self.app_scroll, 1)

        browser_layout.addWidget(self.app_sidebar)
        browser_layout.addWidget(content, 1)
        self.verticalLayout.insertWidget(max(panel_index, 0), self.app_browser, 1)

    def _configure_app_buttons(self):
        for key, spec in APP_DEFINITIONS.items():
            button = LauncherAppButton(
                self._button_display_text(key),
                spec["description"],
                self.app_grid_host,
            )
            button.setObjectName(spec["button_name"])
            setattr(self, spec["button_name"], button)
            button.setToolTip(spec["description"])
            button.setProperty("category", spec["category"])
            button.setProperty("running", False)
            button.clicked.connect(lambda _checked=False, app_key=key: self._launch_app(app_key))
            self.managed_buttons[key] = button
            self._refresh_widget_style(button)

    def _refresh_machine_capabilities(self):
        self.app_support_status = {}
        self.app_real_status = {}
        for key, spec in APP_DEFINITIONS.items():
            button = self.managed_buttons.get(key)
            if button is None:
                continue

            tooltip = spec["description"]
            supported = True
            reason = None
            if spec.get("reserved"):
                supported = False
                reason = spec.get("reserved_reason", "This launcher entry is reserved for future implementation.")
                tooltip = f"{tooltip}\n\nReserved: {reason}"
            allowed_machines = spec.get("machine_ids")
            if supported and allowed_machines and self.machine_profile.machine.id not in allowed_machines:
                supported = False
                reason = (
                    f"{spec['label']} is available only for machine profiles: "
                    f"{', '.join(allowed_machines)}."
                )
                tooltip = f"{tooltip}\n\nUnavailable: {reason}"
            if key == "vm_manager":
                supported, reason = self._refresh_vm_manager_launch_spec(spec)
                if not supported and reason:
                    tooltip = (
                        f"{spec['description']}\n\n"
                        f"Unavailable for machine '{self.machine_profile.machine.id}': {reason}"
                    )
            profile_app_name = PROFILE_MANAGED_APP_KEYS.get(key)
            if supported and profile_app_name is not None:
                supported, reason = describe_app_support(
                    self.machine_profile.machine.id,
                    profile_app_name,
                )
                if not supported and reason:
                    tooltip = (
                        f"{spec['description']}\n\n"
                        f"Unavailable for machine '{self.machine_profile.machine.id}': {reason}"
                    )

            if supported and profile_app_name is not None:
                model_supported, model_reason = describe_app_model_support(
                    self.machine_profile.machine.id,
                    profile_app_name,
                )
                if not model_supported and model_reason:
                    tooltip = (
                        f"{tooltip}\n\n"
                        f"Model backend unavailable for machine '{self.machine_profile.machine.id}': {model_reason}"
                    )

            workflow_name = spec.get("workflow_name")
            if supported and workflow_name is not None:
                workflow = self.machine_profile.workflows.get(workflow_name, {})
                configured_backends = workflow.get("control_backends", ())
                if configured_backends and self.control_backend not in configured_backends:
                    supported = False
                    reason = (
                        f"{spec['label']} does not support backend {self.control_backend!r}; "
                        f"configured backends: {', '.join(configured_backends)}."
                    )
                    tooltip = f"{tooltip}\n\nUnavailable: {reason}"

            if supported and profile_app_name in REAL_COMMISSIONING_WORKFLOWS_BY_APP:
                tooltip = self._append_real_commissioning_tooltip(tooltip, profile_app_name)
                if self.machine_profile.machine.id == "irfel" and self.control_backend == "real":
                    try:
                        real_status = real_commissioning_status(self.machine_profile, profile_app_name)
                        self.app_real_status[key] = real_status
                    except MachineProfileError as exc:
                        supported = False
                        reason = f"IRFEL real commissioning status is invalid: {exc}"
                    else:
                        if real_status == REAL_STATUS_NOT_SUPPORTED:
                            supported = False
                            reason = f"{spec['label']} is not supported for IRFEL real mode."

            self.app_support_status[key] = (supported, reason)
            button.setEnabled(supported)
            button.setText(self._button_display_text(key))
            button.setProperty("realStatus", self.app_real_status.get(key, "none"))
            button.setToolTip(tooltip)
            self._refresh_app_badge(key)
            self._refresh_widget_style(button)

    def _append_real_commissioning_tooltip(self, tooltip, app_name):
        if self.machine_profile.machine.id != "irfel" or self.control_backend != "real":
            return tooltip

        try:
            status = real_commissioning_status(self.machine_profile, app_name)
            status_text = real_commissioning_status_label(status)
        except MachineProfileError as exc:
            status_text = f"CONFIG ERROR: {exc}"
        return f"{tooltip}\n\nIRFEL real status: {status_text}"

    def _refresh_vm_manager_launch_spec(self, spec):
        if "vm" not in self.machine_profile.control_backends:
            return False, "VM backend is not configured for this machine."
        try:
            runtime = resolve_machine_runtime(self.machine_profile)
        except MachineProfileError as exc:
            return False, str(exc)
        spec["cmd"] = ["python3", runtime.vm.ui_entrypoint.name]
        spec["cwd"] = runtime.vm.root
        return True, None

    def _button_display_text(self, key, running=False):
        spec = APP_DEFINITIONS[key]
        return spec["button_text"]

    def _refresh_app_badge(self, key):
        button = self.managed_buttons.get(key)
        if button is None:
            return
        spec = APP_DEFINITIONS[key]
        if self.process_manager.is_running(key):
            button.set_badge("RUNNING", "running")
            return
        if spec.get("reserved"):
            button.set_badge("PLANNED", "warning")
            return
        supported, _reason = self.app_support_status.get(key, (True, None))
        if not supported:
            button.set_badge("UNAVAILABLE", "warning")
            return
        real_status = self.app_real_status.get(key)
        if real_status:
            button.set_badge(real_commissioning_status_label(real_status).upper())
            return
        button.set_badge(APP_ACCESS_LABELS.get(spec.get("access"), "READY"))

    def _select_app_category(self, category):
        if category not in APP_CATEGORIES:
            return
        self.current_app_category = category
        self.browser_title.setText(APP_CATEGORIES[category])
        self._update_app_filter()

    def _update_app_filter(self, *_args):
        if not hasattr(self, "app_grid"):
            return

        query = self.app_search.text().strip().casefold()
        visible_keys = []
        for key, spec in APP_DEFINITIONS.items():
            in_category = (
                self.current_app_category == "all"
                or (
                    self.current_app_category == "running"
                    and self.process_manager.is_running(key)
                )
                or spec["category"] == self.current_app_category
            )
            searchable = " ".join(
                (key, spec["button_text"], spec["label"], spec["description"])
            ).casefold()
            visible = in_category and (not query or query in searchable)
            self.managed_buttons[key].setVisible(visible)
            if visible:
                visible_keys.append(key)

        if self.current_app_category == "rf":
            rf_app_priority = {"hv_control": -2, "llrf_control": -1, "rf_phase_scan": 1}
            visible_keys.sort(key=lambda key: rf_app_priority.get(key, 0))

        while self.app_grid.count():
            self.app_grid.takeAt(0)

        viewport_width = self.app_scroll.viewport().width()
        columns = 3 if viewport_width >= 880 else 2 if viewport_width >= 570 else 1
        for column in range(3):
            self.app_grid.setColumnStretch(column, int(column < columns))
        for index, key in enumerate(visible_keys):
            row, column = divmod(index, columns)
            self.app_grid.addWidget(self.managed_buttons[key], row, column)

        count_text = f"{len(visible_keys)} of {len(APP_DEFINITIONS)}" if query else str(len(visible_keys))
        self.result_count.setText(count_text)

    def _configure_session_buttons(self):
        self.shutdown_button.setText("Shutdown Apps")
        self.shutdown_button.setToolTip("Terminate all subprocesses started from this Control Room window.")
        self.shutdown_button.setProperty("category", "session")
        self.shutdown_button.clicked.connect(self._shutdown_all)
        self._refresh_widget_style(self.shutdown_button)

    def _apply_theme(self):
        palette = DARK_THEME if self.current_theme == "dark" else LIGHT_THEME
        self.setStyleSheet(build_launcher_theme(palette))
        if hasattr(self, "status_panel"):
            self.status_panel.apply_theme(palette)
        if hasattr(self, "app_scroll"):
            browser_background = palette["window_bg"]
            for widget in (self.app_scroll.viewport(), self.app_grid_host):
                widget_palette = widget.palette()
                widget_palette.setColor(QPalette.Window, QColor(browser_background))
                widget.setPalette(widget_palette)
                widget.setAutoFillBackground(True)
                widget.setStyleSheet(
                    f"background-color: {browser_background}; border: none;"
                )
            app_scrollbar = self.app_scroll.verticalScrollBar()
            app_scrollbar.setStyleSheet(build_app_scrollbar_theme(palette))
            self._refresh_widget_style(app_scrollbar)
        for button in getattr(self, "managed_buttons", {}).values():
            button.apply_palette(palette)
        for button in getattr(self, "category_buttons", {}).values():
            button.apply_palette(palette)
        if self.startup_shutdown_window is not None:
            self.startup_shutdown_window.apply_theme(palette)
        self._update_theme_toggle_button()

    def _update_theme_toggle_button(self):
        if not hasattr(self, "theme_toggle_button"):
            return

        if self.current_theme == "dark":
            self.theme_toggle_button.setText("\u2600")
            self.theme_toggle_button.setToolTip("Switch to light theme.")
        else:
            self.theme_toggle_button.setText("\u263D")
            self.theme_toggle_button.setToolTip("Switch to dark theme.")

        self._refresh_widget_style(self.theme_toggle_button)

    def _toggle_theme(self):
        self.current_theme = "light" if self.current_theme == "dark" else "dark"
        self._apply_theme()
        self._refresh_process_state()

    def _toggle_activity_log(self, visible):
        self.textEdit.setVisible(visible)
        self.logs_button.setText("Hide Logs" if visible else "Logs")
        if visible:
            scrollbar = self.textEdit.verticalScrollBar()
            scrollbar.setValue(scrollbar.maximum())

    def _append_log(self, message):
        timestamp = datetime.now().strftime("%H:%M:%S")
        line = f"[{timestamp}] {message}"
        print(line)
        self.textEdit.append(line)
        if self.textEdit.isVisible():
            scrollbar = self.textEdit.verticalScrollBar()
            scrollbar.setValue(scrollbar.maximum())

    def _notify(self, message):
        self._append_log(message)
        self.statusBar().showMessage(message, 5000)

    def _append_runtime_guidance(self):
        if self.control_backend == "vm":
            self._append_log(
                "Virtual Accelerator should be started before VM applications."
            )
            return
        self._append_log(
            "Real-machine mode active. Application write permissions follow commissioning policy."
        )

    def _reset_activity_log(self):
        self.textEdit.clear()
        self._append_log("Control Room ready.")
        self._append_log(
            f"Runtime: machine={self.machine_profile.machine.id}, backend={self.control_backend}."
        )
        self._append_runtime_guidance()

    def _launch_app(self, key):
        spec = APP_DEFINITIONS[key]
        if spec.get("reserved"):
            self._notify(f"{spec['label']} is reserved but not connected yet.")
            return
        supported, reason = self.app_support_status.get(key, (True, None))
        if not supported:
            message = reason or (
                f"{spec['label']} is not configured for machine {self.machine_profile.machine.id!r}."
            )
            self._notify(message)
            QMessageBox.warning(self, spec["label"], message)
            self._refresh_process_state()
            return
        if key == "startup_shutdown":
            self._open_startup_shutdown()
            return
        if self.process_manager.is_running(key):
            self._handle_running_app(key)
            self._refresh_process_state()
            return

        self._notify(f"Launching {spec['label']}.")
        child_environment = environment_with_initial_theme(self.current_theme)
        child_environment[MACHINE_ID_ENV] = self.machine_profile.machine.id
        child_environment[CONTROL_BACKEND_ENV] = self.control_backend
        child_environment[LEGACY_MACHINE_ID_ENV] = self.machine_profile.machine.id
        child_environment[LEGACY_CONTROL_BACKEND_ENV] = self.control_backend
        proc = self.process_manager.start_process(
            key=key,
            label=spec["label"],
            cmd=spec["cmd"],
            cwd=str(spec["cwd"]),
            env=child_environment,
        )
        if proc is not None:
            self._notify(f"{spec['label']} started.")
        self._refresh_process_state()

    def _handle_running_app(self, key):
        spec = APP_DEFINITIONS[key]
        prompt = QMessageBox(self)
        prompt.setIcon(QMessageBox.Question)
        prompt.setWindowTitle(spec["label"])
        prompt.setText(f"{spec['label']} is already running.")
        foreground_button = prompt.addButton("Bring to Front", QMessageBox.AcceptRole)
        stop_button = prompt.addButton("Stop", QMessageBox.DestructiveRole)
        cancel_button = prompt.addButton("Cancel", QMessageBox.RejectRole)
        prompt.setDefaultButton(foreground_button)
        prompt.setEscapeButton(cancel_button)
        prompt.exec_()

        clicked_button = prompt.clickedButton()
        if clicked_button is foreground_button:
            self._request_running_app_foreground(key)
            return
        if clicked_button is stop_button:
            self._stop_running_app(key)
            return

        self._notify(f"{spec['label']} is already running.")

    def _request_running_app_foreground(self, key):
        spec = APP_DEFINITIONS[key]
        proc = self.process_manager.processes.get(key)
        if proc is None:
            self._notify(f"{spec['label']} is already running, but its process was not found.")
            return

        qt_requested = request_qt_window_raise(proc.pid)
        x11_requested = activate_window_for_pid(proc.pid)
        title_requested = False
        if not qt_requested and not x11_requested:
            title_requested = activate_windows_window_by_title(
                spec.get("window_title_patterns", (spec["label"],))
            )
        if title_requested or x11_requested or qt_requested:
            self._notify(f"Bring-to-front requested for {spec['label']}.")
            return

        self._notify(
            f"{spec['label']} is already running, but its window could not be brought to front."
        )

    def _stop_running_app(self, key):
        spec = APP_DEFINITIONS[key]
        self._notify(f"Stopping {spec['label']}.")
        stopped = self.process_manager.stop_process(key)
        if stopped:
            self._notify(f"{spec['label']} stopped.")
        else:
            self._notify(f"{spec['label']} was not running.")

    def _open_startup_shutdown(self):
        if self.machine_profile.machine.id != "half":
            return
        if self.startup_shutdown_window is None:
            from half_linac.src.apps.startup_shutdown.profile_runtime import load_runtime
            from half_linac.src.apps.startup_shutdown.window import StartupShutdownWindow

            try:
                runtime = load_runtime(self.machine_profile.machine.id, self.control_backend)
            except (ValueError, TypeError) as exc:
                QMessageBox.warning(self, "Machine Start/Stop", str(exc))
                return
            palette = DARK_THEME if self.current_theme == "dark" else LIGHT_THEME
            self.startup_shutdown_window = StartupShutdownWindow(runtime, palette, self)
            self.startup_shutdown_window.busy_changed.connect(self.runtime_selector.setDisabled)
            self.startup_shutdown_window.open_app_requested.connect(self._launch_app)
        self.startup_shutdown_window.show()
        self.startup_shutdown_window.raise_()
        self.startup_shutdown_window.activateWindow()

    def _apply_runtime_selection(self, machine_id, control_backend):
        if self.startup_shutdown_window is not None and self.startup_shutdown_window.busy:
            self._notify("Wait for the active Machine Start/Stop workflow before switching runtime.")
            return

        self.process_manager.prune_finished_processes()
        if self.process_manager.processes:
            message = "Stop all managed subprocesses before switching machine or backend."
            self._notify(message)
            QMessageBox.warning(self, "Control Room", message)
            return

        normalized_backend = normalize_mode(control_backend, "control_backend")
        if machine_id == self.machine_profile.machine.id and normalized_backend == self.control_backend:
            self._notify("Runtime selection is already active.")
            self._save_runtime_selection()
            return

        try:
            next_profile = load_profile(machine_id)
        except MachineProfileError as exc:
            message = f"Failed to switch runtime: {exc}"
            self._notify(message)
            QMessageBox.warning(self, "Control Room", message)
            return

        if normalized_backend not in next_profile.control_backends:
            message = (
                f"Backend {normalized_backend!r} is not configured for "
                f"machine {next_profile.machine.id!r}."
            )
            self._notify(message)
            QMessageBox.warning(self, "Control Room", message)
            return

        self._set_runtime(next_profile, normalized_backend)
        if self.startup_shutdown_window is not None:
            self.startup_shutdown_window.close()
            self.startup_shutdown_window.deleteLater()
            self.startup_shutdown_window = None

        self._refresh_window_identity()
        self._refresh_machine_capabilities()
        self._reset_activity_log()
        self._refresh_process_state()
        self._notify(
            f"Runtime switched to machine={self.machine_profile.machine.id}, "
            f"backend={self.control_backend}."
        )
        self._save_runtime_selection()

    def _shutdown_all(self):
        self.process_manager.prune_finished_processes()
        if not self.process_manager.processes:
            self._notify("No managed subprocesses are running.")
            self._refresh_process_state()
            return

        self._notify("Stopping all managed subprocesses.")
        self.process_manager.stop_all()
        self._refresh_process_state()
        self._notify("All managed subprocesses have been stopped.")

    def _set_summary_value(self, key, text, state, tooltip=None):
        tone = {
            "idle": "subtle",
            "active": "success",
            "warning": "warning",
        }.get(state, "subtle")
        self.status_panel.set_item(key, text, tone=tone, tooltip=tooltip)

    def _real_commissioning_summary(self):
        if self.control_backend != "real":
            return "--", "idle"
        if self.machine_profile.machine.id != "irfel":
            return "Untracked", "idle"

        statuses = []
        for app_name in dict.fromkeys(PROFILE_MANAGED_APP_KEYS.values()):
            if app_name not in REAL_COMMISSIONING_WORKFLOWS_BY_APP:
                continue
            try:
                statuses.append(real_commissioning_status(self.machine_profile, app_name))
            except MachineProfileError:
                return "Config error", "warning"

        blocked = sum(status == REAL_STATUS_WRITE_BLOCKED for status in statuses)
        readonly = sum(status == REAL_STATUS_READ_ONLY for status in statuses)
        unsupported = sum(status == REAL_STATUS_NOT_SUPPORTED for status in statuses)
        if blocked or unsupported:
            parts = []
            if blocked:
                parts.append(f"{blocked} blocked")
            if readonly:
                parts.append(f"{readonly} read")
            if unsupported:
                parts.append(f"{unsupported} off")
            return " / ".join(parts), "warning"
        if readonly:
            return f"{readonly} read", "idle"
        return "Commissioned", "active"

    def _refresh_process_state(self):
        self.process_manager.prune_finished_processes()
        running_keys = [
            key for key in APP_DEFINITIONS
            if self.process_manager.is_running(key)
        ]

        for key, button in self.managed_buttons.items():
            running = self.process_manager.is_running(key)
            button.setProperty("running", running)
            button.setProperty("realStatus", self.app_real_status.get(key, "none"))
            button.setText(self._button_display_text(key, running=running))
            self._refresh_app_badge(key)
            self._refresh_widget_style(button)

        active_count = len(running_keys)
        self.category_buttons["running"].set_running_count(
            active_count,
            always_show=True,
        )
        for category, button in self.category_buttons.items():
            if category in {"running", "all"}:
                continue
            running_count = sum(
                key in running_keys
                for key, spec in APP_DEFINITIONS.items()
                if spec["category"] == category
            )
            button.set_running_count(running_count)

        if self.current_app_category == "running":
            self._update_app_filter()
        self._set_summary_value(
            "running",
            f"{active_count} apps" if active_count else "0 apps",
            "active" if active_count else "idle",
        )

        real_status_text, real_status_state = self._real_commissioning_summary()
        self._set_summary_value("real_access", real_status_text, real_status_state)

        has_running_processes = active_count > 0
        self.shutdown_button.setEnabled(has_running_processes)
        self.shutdown_button.setProperty("running", has_running_processes)
        self._refresh_widget_style(self.shutdown_button)

    @staticmethod
    def _refresh_widget_style(widget):
        style = widget.style()
        style.unpolish(widget)
        style.polish(widget)
        widget.update()

    def resizeEvent(self, event):
        super().resizeEvent(event)
        self._update_summary_layout()
        QTimer.singleShot(0, self._update_app_filter)

    def _update_summary_layout(self):
        if not hasattr(self, "summary_header_layout"):
            return

        layout = self.summary_header_layout
        while layout.count():
            layout.takeAt(0)
        for column in range(5):
            layout.setColumnStretch(column, 0)

        if self.width() < 1240:
            for label in self.runtime_selector.findChildren(QLabel):
                if label.property("role") == "field":
                    label.hide()
            layout.addWidget(self.summary_title, 0, 0, 1, 3)
            layout.addWidget(self.theme_toggle_button, 0, 3, Qt.AlignRight)
            layout.addWidget(self.runtime_selector, 1, 0, Qt.AlignLeft)
            layout.setColumnStretch(1, 1)
            layout.addWidget(self.logs_button, 1, 2)
            layout.addWidget(self.shutdown_button, 1, 3)
            return

        for label in self.runtime_selector.findChildren(QLabel):
            if label.property("role") == "field":
                label.show()
                self._refresh_widget_style(label)
        layout.addWidget(self.summary_title, 0, 0)
        layout.setColumnStretch(0, 1)
        layout.addWidget(self.runtime_selector, 0, 1)
        layout.addWidget(self.logs_button, 0, 2)
        layout.addWidget(self.shutdown_button, 0, 3)
        layout.addWidget(self.theme_toggle_button, 0, 4)

    def closeEvent(self, event):
        if self.startup_shutdown_window is not None and self.startup_shutdown_window.busy:
            self._open_startup_shutdown()
            self._notify("Cancel or finish the Machine Start/Stop workflow before closing Control Room.")
            event.ignore()
            return
        self.process_manager.shutdown()
        event.accept()


if __name__ == '__main__':
    app = QApplication(sys.argv)
    icon = build_launcher_icon()
    if not icon.isNull():
        app.setWindowIcon(icon)
    window = myWindow()
    window.show()
    sys.exit(app.exec_())
