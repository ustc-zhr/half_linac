"""VM-local styling aligned with the Digital Shadow workspace."""
from PyQt5.QtGui import QColor, QPalette


def palette_for(base, dark):
    window, surface, field, border, text, muted, accent, tint, on_accent = (
        ('#101420', '#191f2e', '#121826', '#344058', '#edf0fa', '#abb6cd', '#b7a8ff', '#302d4c', '#21193b')
        if dark else
        ('#f0f2f7', '#ffffff', '#f7f8fc', '#d5dbe7', '#20283b', '#53617a', '#5b47ae', '#ede9fc', '#ffffff'))
    p = dict(base)
    for key in ('window_bg', 'button_disabled_bg'):
        p[key] = window
    for key in ('frame_bg', 'summary_panel_bg', 'status_strip_bg', 'group_bg', 'button_bg', 'toggle_bg'):
        p[key] = surface
    for key in ('input_bg', 'textedit_bg', 'status_bg'):
        p[key] = field
    for key in ('frame_border', 'summary_panel_border', 'status_strip_border', 'status_separator',
                'textedit_border', 'group_border', 'button_border', 'input_border', 'toggle_border'):
        p[key] = border
    for key in ('window_fg', 'title_fg', 'metric_value_fg', 'metric_idle_fg', 'textedit_fg',
                'group_title_fg', 'button_fg', 'input_fg', 'status_fg', 'toggle_fg'):
        p[key] = text
    for key in ('status_title_fg', 'metric_label_fg', 'field_fg'):
        p[key] = muted
    p.update(input_selection_bg=tint, button_hover_bg=tint, toggle_hover_bg=tint,
             error_fg='#ef8a7e' if dark else '#b91c1c',
             button_disabled_fg='#77839b' if dark else '#68748b',
             button_running_bg=accent, button_running_border=accent, button_running_fg=on_accent)
    return p


def apply_palette(window, p):
    palette = window.palette()
    for role, color in ((QPalette.Window, p['window_bg']), (QPalette.WindowText, p['window_fg']),
                        (QPalette.Base, p['input_bg']), (QPalette.AlternateBase, p['frame_bg']),
                        (QPalette.Text, p['window_fg']), (QPalette.Button, p['button_bg']),
                        (QPalette.ButtonText, p['button_fg']), (QPalette.Highlight, p['input_selection_bg']),
                        (QPalette.HighlightedText, p['window_fg']), (QPalette.PlaceholderText, p['field_fg'])):
        palette.setColor(role, QColor(color))
    for role in (QPalette.Text, QPalette.ButtonText, QPalette.WindowText):
        palette.setColor(QPalette.Disabled, role, QColor(p['button_disabled_fg']))
    window.setPalette(palette)


def stylesheet(p):
    return """
QWidget { font-family: "Inter", "DejaVu Sans", sans-serif; font-size: 12px; }
QWidget#vmWorkspace { background: %(window_bg)s; }
QLabel { border: none; background: transparent; font-size: 12px; }
QLabel#summaryTitle { font-size: 19px; font-weight: 600; letter-spacing: 0px; }
QFrame#summaryPanel { border: none; border-radius: 6px; }
QWidget#trackingStatus { background: transparent; }
QWidget#trackingStatus QLabel { color: %(field_fg)s; font-weight: normal; }
QPushButton, QToolButton { min-height: 22px; border-radius: 5px; padding: 4px 10px; font-weight: 500; }
QPushButton[nextAction="true"]:enabled {
    background: %(button_running_bg)s; border: 1px solid %(button_running_border)s;
    color: %(button_running_fg)s; font-weight: bold;
}
QPushButton:focus, QToolButton:focus, QLineEdit:focus, QComboBox:focus { border-color: %(button_running_border)s; }
QTreeWidget, QPlainTextEdit {
    background: %(input_bg)s; color: %(input_fg)s; border: 1px solid %(input_border)s; border-radius: 5px;
}
QTreeWidget { alternate-background-color: %(frame_bg)s; }
QLineEdit { color: %(input_fg)s; }
QLineEdit[draftChanged="true"] { border: 1px solid %(button_running_border)s; }
QLabel#curveReadout { background: %(frame_bg)s; color: %(window_fg)s; border: 1px solid %(frame_border)s; border-radius: 4px; padding: 6px; font-size: 11px; }
QHeaderView::section {
    background: %(input_bg)s; color: %(field_fg)s; padding: 7px 5px; border: none; font-size: 11px;
}
QTreeWidget::item { min-height: 27px; padding: 1px 5px; }
QTreeWidget::item:selected { background: %(input_selection_bg)s; color: %(window_fg)s; }
QFrame#workbenchCard, QTabWidget::pane {
    background: %(frame_bg)s; border: 1px solid %(frame_border)s; border-radius: 6px;
}
QTabBar::tab {
    background: transparent; color: %(field_fg)s; padding: 9px 9px;
    border-bottom: 2px solid transparent; font-size: 12px;
}
QTabBar::tab:selected { color: %(button_running_border)s; border-bottom-color: %(button_running_border)s; }
QTabBar::tab:hover { background: %(input_selection_bg)s; }
QLabel[role="cardTitle"] { font-size: 14px; font-weight: 600; }
QLabel[role="field"] { color: %(field_fg)s; font-size: 11px; font-weight: normal; }
QLabel[role="field"][warning="true"] { color: %(error_fg)s; }
QLabel[role="field"][tone="warning"] { color: %(metric_warning_fg)s; }
QLabel#deviceSummary { color: %(button_running_border)s; }
QLabel#draftSummary { color: %(button_running_border)s; font-size: 11px; }
QWidget#baselineBar { background: %(frame_bg)s; border-radius: 5px; }
QLabel#screenComparison { font-size: 11px; color: %(window_fg)s; }
QWidget#deviceInspector { background: %(frame_bg)s; }
QWidget#beamActions { background: %(frame_bg)s; border-top: 1px solid %(frame_border)s; }
QWidget#beamActions QLabel { border: none; }
QLabel#plotPlaceholder { color: %(field_fg)s; font-size: 14px; padding: 24px; }
QLabel#resultStatus { color: %(window_fg)s; font-size: 13px; font-weight: 600; padding: 3px 8px; border-left: 3px solid %(frame_border)s; border-radius: 0px; }
QLabel#resultStatus[tone="success"] { border-left-color: %(metric_active_fg)s; }
QLabel#resultStatus[tone="info"] { border-left-color: %(button_running_border)s; }
QLabel#resultStatus[tone="warning"] { border-left-color: %(metric_warning_fg)s; }
QLabel#resultIdentity { color: %(field_fg)s; font-size: 11px; }
QLabel#resultNotice { color: %(field_fg)s; font-size: 11px; }
QLabel#resultNotice[tone="warning"] { color: %(metric_warning_fg)s; }
QLabel#resultNotice[tone="info"] { color: %(button_running_border)s; }
QLabel#frameError { color: %(error_fg)s; }
QFrame#screenReadout { background: transparent; border: none; border-radius: 0px; }
QLabel#screenValue { color: %(window_fg)s; font-size: 18px; font-weight: 600; }
QSplitter::handle { background: transparent; }
QSplitter::handle:hover { background: %(frame_border)s; }
QScrollArea { border: none; }
QTabWidget#configurationTabs QStackedWidget { background: %(frame_bg)s; border: none; border-radius: 0px; }
QTabWidget#configurationTabs QGroupBox#configurationPage { border: none; background: transparent; padding: 0px; margin: 0px; }
QTabWidget#configurationTabs QGroupBox { border: none; border-top: 1px solid %(frame_border)s; border-radius: 0px; padding-top: 26px; font-size: 12px; }
QTabWidget#configurationTabs QGroupBox::title { left: 0px; top: 7px; }
QLineEdit, QComboBox { min-height: 24px; padding: 3px 8px; border-radius: 5px; }
QTabWidget#configurationTabs QPushButton { min-height: 27px; padding: 3px 8px; }
QTabWidget#configurationTabs QToolButton {
    background: transparent; color: %(window_fg)s; border: none; padding: 5px 0px;
}
QTabWidget#configurationTabs QToolButton:disabled { color: %(button_disabled_fg)s; }
QComboBox QAbstractItemView, QMenu {
    color: %(window_fg)s; background: %(frame_bg)s;
    selection-background-color: %(input_selection_bg)s; selection-color: %(window_fg)s;
}
QScrollBar:vertical { width: 9px; background: %(frame_bg)s; margin: 0px; }
QScrollBar::handle:vertical { background: %(input_border)s; border-radius: 4px; min-height: 28px; }
QScrollBar::add-line:vertical, QScrollBar::sub-line:vertical { height: 0px; }
QToolTip { color: %(window_fg)s; background: %(frame_bg)s; border: 1px solid %(frame_border)s; padding: 5px; }
""" % p


def status_stylesheet():
    """Flatten the VM's process strip without changing other operator apps."""
    return """
QWidget#statusStrip { background: transparent; border: none; border-radius: 0px; }
QFrame#statusItem { border-left-width: 2px; }
QLabel[role="title"] { font-size: 10px; font-weight: 500; }
QLabel[role="value"] { font-size: 12px; font-weight: 600; }
"""
