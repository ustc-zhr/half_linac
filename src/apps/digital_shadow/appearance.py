"""Window-local colors and artwork for the Digital Shadow workbench."""
import math
from typing import NamedTuple

from PyQt5.QtCore import QPointF, Qt
from PyQt5.QtGui import QColor, QFont, QPainter, QPainterPath, QPalette, QPen, QRadialGradient
from PyQt5.QtWidgets import QLabel, QWidget


class Colors(NamedTuple):
    window: str
    surface: str
    field: str
    alternate: str
    line: str
    text: str
    muted: str
    disabled: str
    primary: str
    on_primary: str
    tint: str
    model: str
    observed: str
    warning: str


DARK = Colors("#101420", "#191f2e", "#121826", "#1d2536", "#344058", "#edf0fa", "#abb6cd",
              "#77839b", "#b7a8ff", "#21193b", "#302d4c", "#86cfc7", "#f3b984", "#ffcb88")
LIGHT = Colors("#f0f2f7", "#ffffff", "#f7f8fc", "#f4f5fa", "#d5dbe7", "#20283b", "#53617a",
               "#68748b", "#5b47ae", "#ffffff", "#ede9fc", "#137d79", "#a7541a", "#965409")


def text_label(text, name, parent=None):
    widget = QLabel(text, parent)
    widget.setObjectName(name)
    widget.setTextFormat(Qt.PlainText)
    return widget


def style_window(window, c):
    font = window.font()
    font.setStyleStrategy(font.styleStrategy() | QFont.PreferAntialias | QFont.NoSubpixelAntialias)
    window.setFont(font)
    palette = window.palette()
    for role, value in ((QPalette.Window, c.window), (QPalette.WindowText, c.text),
                        (QPalette.Base, c.field), (QPalette.AlternateBase, c.alternate),
                        (QPalette.Text, c.text), (QPalette.Button, c.surface),
                        (QPalette.ButtonText, c.text), (QPalette.Highlight, c.primary),
                        (QPalette.HighlightedText, c.on_primary), (QPalette.PlaceholderText, c.muted)):
        palette.setColor(role, QColor(value))
    for role in (QPalette.Text, QPalette.ButtonText, QPalette.WindowText):
        palette.setColor(QPalette.Disabled, role, QColor(c.disabled))
    window.setPalette(palette)
    window.setStyleSheet(f"""
        QWidget {{ color:{c.text}; font-family:"Inter","DejaVu Sans",sans-serif; font-size:12px;
            selection-background-color:{c.primary}; selection-color:{c.on_primary}; }}
        QWidget#shell, QWidget#page {{ background:{c.window}; }}
        QWidget#panel, QScrollArea, QWidget#surface {{ background:{c.surface}; }}
        QWidget#panel {{ border:1px solid {c.line}; border-radius:9px; }}
        QScrollArea, QTabWidget::pane {{ border:0; }}
        QTabBar {{ font-weight:bold; }}
        QTabBar::tab {{ color:{c.muted}; background:transparent; padding:10px 15px; border-bottom:2px solid transparent; }}
        QTabBar::tab:selected {{ color:{c.primary}; border-bottom-color:{c.primary}; }}
        QTabBar::tab:hover:!selected {{ color:{c.text}; background:{c.alternate}; }}
        QTabWidget#navigation::pane {{ border-top:1px solid {c.line}; }}
        QTabWidget#setupTabs::pane {{ border-top:1px solid {c.line}; }}
        QLabel#brand {{ font-size:21px; font-weight:bold; }}
        QLabel#section {{ font-size:17px; font-weight:bold; }}
        QLabel#metric {{ font-size:23px; font-weight:bold; color:{c.model}; }}
        QWidget#endpoint {{ background:{c.field}; border:1px solid {c.line}; border-radius:7px; }}
        QLabel#emptyTitle {{ font-size:23px; font-weight:bold; }}
        QLabel#caption {{ color:{c.muted}; }}
        QLabel#context {{ color:{c.primary}; background:{c.tint}; padding:5px 10px; border-radius:5px; font-weight:bold; }}
        QLabel#context[live="true"] {{ color:{c.warning}; background:{c.surface}; border:1px solid {c.warning}; }}
        QLabel#banner {{ color:{c.muted}; }}
        QLabel#hint {{ color:{c.warning}; }}
        QLabel#caption[error="true"] {{ color:{c.warning}; font-weight:bold; }}
        QPlainTextEdit {{ font-family:"DejaVu Sans Mono",monospace; }}
        QGroupBox {{ font-size:13px; font-weight:bold; border:0; border-top:1px solid {c.line}; margin-top:9px; padding:10px 0 0 0; }}
        QGroupBox::title {{ subcontrol-origin:margin; left:0; padding-right:7px; background:{c.surface}; }}
        QGroupBox QLabel {{ font-weight:bold; }}
        QGroupBox QLabel#caption {{ font-weight:normal; }}
        QLineEdit, QComboBox, QDoubleSpinBox, QPlainTextEdit {{
            background:{c.field}; border:1px solid {c.line}; border-radius:4px; padding:4px 6px;
        }}
        QLineEdit, QComboBox, QDoubleSpinBox {{ min-height:17px; }}
        QComboBox {{ padding-right:6px; }}
        QDialog {{ color:{c.text}; background:{c.window}; }}
        QComboBox QAbstractItemView, QMenu, QFileDialog QAbstractItemView {{
            color:{c.text}; background:{c.surface}; alternate-background-color:{c.alternate};
            selection-background-color:{c.primary}; selection-color:{c.on_primary}; border:1px solid {c.line};
        }}
        QComboBox QAbstractItemView::item:selected, QMenu::item:selected, QFileDialog QAbstractItemView::item:selected {{
            color:{c.on_primary}; background:{c.primary};
        }}
        QMenu::item {{ padding:6px 18px; }}
        QMenu::item:disabled {{ color:{c.disabled}; }}
        QPushButton, QToolButton {{ background:{c.surface}; border:1px solid {c.line};
            border-radius:5px; padding:6px 10px; }}
        QPushButton[popup="true"] {{ padding-right:21px; }}
        QFileDialog QToolButton {{ padding:2px; }}
        QPushButton::menu-indicator {{ subcontrol-origin:padding; subcontrol-position:center right; right:4px; }}
        QPushButton:hover, QToolButton:hover, QComboBox:hover {{ border-color:{c.primary}; }}
        QPushButton#primary {{ background:{c.primary}; color:{c.on_primary}; font-weight:bold; border-color:{c.primary}; padding:7px 16px; }}
        QPushButton#primary:hover {{ border-color:{c.text}; }}
        QToolButton:checked {{ background:{c.tint}; color:{c.primary}; }}
        QPushButton:disabled, QToolButton:disabled, QComboBox:disabled, QCheckBox:disabled,
        QDoubleSpinBox:disabled {{ color:{c.disabled}; }}
        QPushButton#primary:disabled {{ background:{c.field}; color:{c.disabled}; border-color:{c.line}; }}
        QLineEdit:focus, QComboBox:focus, QPlainTextEdit:focus, QPushButton:focus, QToolButton:focus {{
            border-color:{c.primary}; }}
        QTableWidget, QListWidget {{ background:{c.surface}; alternate-background-color:{c.alternate};
            border:1px solid {c.line}; border-radius:4px; selection-background-color:{c.tint}; selection-color:{c.text}; }}
        QHeaderView::section {{ color:{c.muted}; background:{c.field}; font-size:11px; font-weight:bold;
            border:0; border-bottom:1px solid {c.line}; padding:6px 4px; }}
        QTableCornerButton::section {{ background:{c.field}; border:0; }}
        QTableWidget::item {{ padding:0 4px; }}
        QListWidget::item {{ padding:9px 7px; border-bottom:1px solid {c.line}; }}
        QSplitter::handle {{ background:transparent; }}
        QSplitter::handle:hover {{ background:{c.line}; }}
        QScrollBar:vertical {{ background:{c.surface}; width:9px; margin:0; }}
        QScrollBar::handle:vertical {{ background:{c.line}; min-height:24px; border-radius:4px; }}
        QScrollBar::add-line:vertical, QScrollBar::sub-line:vertical {{ height:0; }}
        QScrollBar::add-page:vertical, QScrollBar::sub-page:vertical {{ background:transparent; }}
        QScrollBar:horizontal {{ background:{c.surface}; height:9px; margin:0; }}
        QScrollBar::handle:horizontal {{ background:{c.line}; min-width:24px; border-radius:4px; }}
        QScrollBar::add-line:horizontal, QScrollBar::sub-line:horizontal {{ width:0; }}
        QScrollBar::add-page:horizontal, QScrollBar::sub-page:horizontal {{ background:transparent; }}
        QToolTip {{ background:{c.surface}; color:{c.text}; border:1px solid {c.line}; padding:4px; }}
    """)


class BeamMotif(QWidget):
    """A schematic focusing envelope, separate from the measurement canvas."""
    def __init__(self, colors, *, compact=False):
        super().__init__()
        self.colors = colors
        self.compact = compact
        if compact:
            self.setFixedSize(39, 36)
        else:
            self.setFixedHeight(160)
        self.setAttribute(Qt.WA_TransparentForMouseEvents)

    def paintEvent(self, event):
        painter = QPainter(self)
        painter.setRenderHint(QPainter.Antialiasing)
        painter.translate(self.rect().center())
        c = self.colors
        if self.compact:
            painter.scale(.27, .27)
        else:
            painter.scale(1.95, 1.95)
            glow = QRadialGradient(0, 0, 84)
            glow.setColorAt(0, QColor(c.tint))
            glow.setColorAt(1, QColor(c.surface))
            painter.save()
            painter.scale(1.8, .52)
            painter.setPen(Qt.NoPen)
            painter.setBrush(glow)
            painter.drawEllipse(QPointF(0, 0), 84, 84)
            painter.restore()
            painter.setPen(QPen(QColor(c.line), .9))
            for x in range(-96, 97, 10):
                for y in range(-30, 31, 10):
                    painter.drawPoint(QPointF(x, y))
        painter.rotate(-12)

        def point(x, angle):
            radius = 8 + 18 * (x / 54) ** 2
            return QPointF(x + .32 * radius * math.cos(angle), radius * math.sin(angle))

        pen_width = 4 if self.compact else .85
        angles = (0, math.pi / 2, 1.5 * math.pi) if self.compact else (n * math.tau / 8 for n in range(8))
        for angle in angles:
            painter.setPen(QPen(QColor(c.primary), pen_width))
            path = QPainterPath(point(-54, angle))
            for x in range(-52, 55, 2):
                path.lineTo(point(x, angle))
            painter.drawPath(path)
        for x in ((-54, 0, 54) if self.compact else (-54, -36, -18, 0, 18, 36, 54)):
            painter.setPen(QPen(QColor(c.model if x >= 0 else c.primary), pen_width))
            path = QPainterPath(point(x, 0))
            for step in range(1, 49):
                path.lineTo(point(x, math.tau * step / 48))
            painter.drawPath(path)
