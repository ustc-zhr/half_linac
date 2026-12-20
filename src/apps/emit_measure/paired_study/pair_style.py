"""Fusion palette and scoped HALF styles for the offline study window."""
from PyQt5.QtGui import QColor, QPalette


def apply_theme(widget, dark):
    if dark:
        bg, panel, border, field = "#0f1519", "#172027", "#30414a", "#10171c"
        text, muted, accent, warning, danger = "#e6edf2", "#a4b6bf", "#45d0bc", "#edc579", "#ff8b85"
        on_accent, selected = "#082e29", "#213d3b"
    else:
        bg, panel, border, field = "#f2ede5", "#fffdf9", "#d7cfc2", "#fffaf3"
        text, muted, accent, warning, danger = "#102033", "#6f6253", "#216e60", "#915d0c", "#983d2b"
        on_accent, selected = "#ffffff", "#e1f0e9"
    palette = QPalette()
    for role, value in ((QPalette.Window, bg), (QPalette.WindowText, text), (QPalette.Text, text),
                        (QPalette.Base, field), (QPalette.AlternateBase, panel),
                        (QPalette.Button, panel), (QPalette.ButtonText, text),
                        (QPalette.Highlight, accent), (QPalette.HighlightedText, on_accent),
                        (QPalette.ToolTipBase, field), (QPalette.ToolTipText, text)):
        palette.setColor(role, QColor(value))
    for role in (QPalette.Text, QPalette.WindowText, QPalette.ButtonText):
        palette.setColor(QPalette.Disabled, role, QColor(muted))
    widget.setPalette(palette)
    widget.setStyleSheet(f"""
        QWidget#pairConsole {{ background:{bg}; color:{text}; }}
        QWidget {{ font-family:"IBM Plex Sans","Segoe UI","DejaVu Sans"; font-size:13px; }}
        QFrame[card="true"] {{background:{panel}; border:1px solid {border}; border-radius:14px;}}
        QLabel {{ color:{text}; background:transparent; }}
        QLabel#appTitle {{ font-size:22px; font-weight:700; }}
        QLabel[role="heading"] {{ font-size:15px; font-weight:700; }}
        QLabel[role="muted"] {{ color:{muted}; font-size:12px; }}
        QLabel[role="caption"] {{ color:{muted}; font-size:10px; font-weight:700; }}
        QLabel[role="value"] {{ color:{text}; font-size:16px; font-weight:700; }}
        QLabel[role="warn"] {{color:{warning}; font-weight:600;}}
        QLabel[role="error"] {{color:{danger}; font-weight:600;}}
        QLabel[role="ok"] {{color:{accent}; font-weight:600;}}
        QFrame#signal {{ background:{accent}; border:0; }}
        QFrame#rule {{ background:{border}; border:0; }}
        QPushButton {{ min-height:32px; padding:0 12px; color:{text}; background:{panel};
                       border:1px solid {border}; border-radius:10px; font-weight:600; }}
        QPushButton:hover {{border-color:{accent};background:{selected};}}
        QPushButton[role="control"]:enabled {{color:{on_accent};background:{accent};border-color:{accent};}}
        QPushButton[role="danger"]:enabled {{color:{danger};border-color:{danger};}}
        QPushButton:disabled {{color:{muted};background:{bg};border-color:{border};}}
        QPushButton:focus,QLineEdit:focus,QComboBox:focus,QDoubleSpinBox:focus {{border:1px solid {accent};}}
        QLineEdit,QComboBox,QDoubleSpinBox {{ color:{text}; background:{field}; min-height:30px;
                border:1px solid {border};border-radius:7px;padding:0 6px; }}
        QComboBox QAbstractItemView,QFileDialog,QFileDialog QAbstractItemView,QFileDialog QToolButton {{
                background:{panel};color:{text};selection-background-color:{accent};
                selection-color:{on_accent}; }}
        QFileDialog QToolButton:disabled {{color:{muted};}}
        QLineEdit:disabled,QComboBox:disabled,QDoubleSpinBox:disabled {{color:{muted};background:{bg};}}
        QProgressBar {{border:0; background:{border};border-radius:3px;}}
        QProgressBar::chunk {{background:{accent};border-radius:3px;}}
        QTableWidget {{border:0;background:{panel};color:{text};gridline-color:{border};}}
        QTableWidget::item {{border-bottom:1px solid {border};padding:0px 6px;}}
        QHeaderView::section {{background:{field};color:{muted};border:0;padding:8px 6px;font-weight:600;}}
        QPlainTextEdit {{background:{field};color:{text};border:1px solid {border};border-radius:8px;
                         font-family:"Cascadia Mono","Consolas","DejaVu Sans Mono";font-size:12px;padding:8px;}}
        QSplitter::handle {{background:transparent;}}
    """)
