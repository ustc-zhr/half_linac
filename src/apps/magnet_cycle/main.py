from __future__ import annotations

import argparse
from dataclasses import asdict, dataclass, replace
import json
from pathlib import Path
import sys
import threading
import time
from uuid import uuid4

ROOT = next(p for p in Path(__file__).resolve().parents if (p / 'repo_bootstrap.py').is_file())
sys.path.insert(0, str(ROOT))
from repo_bootstrap import ensure_repo_import_path
ensure_repo_import_path(__file__)

from PyQt5.QtCore import QSignalBlocker, Qt, QThread, pyqtSignal
from PyQt5.QtGui import QColor, QPalette
from PyQt5.QtWidgets import (
    QApplication, QComboBox, QDialog, QDialogButtonBox, QDoubleSpinBox, QFileDialog, QFrame,
    QGridLayout, QHBoxLayout, QHeaderView, QLabel, QLineEdit, QMainWindow,
    QMessageBox, QPlainTextEdit, QPushButton, QSpinBox, QTableWidget,
    QTableWidgetItem, QToolButton, QVBoxLayout, QWidget,
)
from half_linac.src.shared.app_theme import resolve_initial_theme
from half_linac.src.shared.runtime_state import read_runtime_state, write_runtime_state
from half_linac.src.shared.machine_profile import (
    RuntimeContextWidget, load_app_context, require_workflow_write_allowed,
)
from half_linac.src.shared.machine_profile.control_lock import EnergyControlLock
from half_linac.src.shared.machine_profile.app_runtime import new_app_run_dir
from half_linac.src.shared.window_activation import install_qt_window_raise_handler
from half_linac.src.apps.magnet_cycle.model import (
    COMPLETE, DIRECT_SETPOINT, READY, STEP_RAMP, Parameters,
)
from half_linac.src.apps.magnet_cycle.profile_runtime import KINDS, Magnet, group_magnets, load_magnets
from half_linac.src.apps.magnet_cycle.runner import Simulator, EpicsIO, RestoreRequest, Stopped, run_cycles


LOWER_COLUMN = 2
UPPER_COLUMN = 3
STATUS_COLUMN = 7
ENDPOINT_COLUMNS = {LOWER_COLUMN: 'lower', UPPER_COLUMN: 'upper'}
EMPTY = '—'
HEADER_ACTION_HEIGHT = 32
CURRENT_MODES = {STEP_RAMP: 'Step Ramp', DIRECT_SETPOINT: 'Direct Setpoint'}

THEMES = {
    'dark': {
        'window': '#0f1519', 'panel': '#172027', 'base': '#10171c',
        'border': '#24333d', 'text': '#e6edf2', 'title': '#f3efe3', 'muted': '#90a1ad',
        'summary': '#1b262d', 'summary_border': '#2b3a45',
        'status_bar': '#4f6270',
        'button': '#11191f', 'button_border': '#2b3d48', 'button_hover': '#18242c',
        'input_border': '#31424d', 'disabled': '#6f7f89',
        'accent': '#45d0bc', 'action_hover': '#7be3d4', 'action_text': '#10171c',
        'selection': '#23504b', 'warning': '#e4b86f',
    },
    'light': {
        'window': '#f2ede5', 'panel': '#fffdf9', 'base': '#fffdf9',
        'border': '#d7cec1', 'text': '#2c3942', 'title': '#2d3940', 'muted': '#7c7368',
        'summary': '#fcf9f3', 'summary_border': '#ddd4c8',
        'status_bar': '#c8bfb3',
        'button': '#f8f3eb', 'button_border': '#d9d0c3', 'button_hover': '#efe6d9',
        'input_border': '#d9d0c3', 'disabled': '#91897e',
        'accent': '#246957', 'action_hover': '#1b5143', 'action_text': '#fffdf9',
        'selection': '#d5e9e1', 'warning': '#875513',
    },
}


@dataclass(frozen=True)
class PendingRestore:
    magnets: tuple[Magnet, ...]
    initial: float
    parameters: Parameters


class RestorePreview(QThread):
    def __init__(self, pending, simulator):
        super().__init__()
        self.pending = pending
        self.simulator = simulator
        self.readings = {}
        self.errors = {}

    def run(self):
        io = None
        try:
            io = self.simulator or EpicsIO()
            for pv, supply in self.pending.items():
                if self.isInterruptionRequested():
                    break
                try:
                    self.readings[pv] = io.read(supply.magnets[0])
                except Exception as exc:
                    self.errors[pv] = str(exc)
        except Exception as exc:
            self.errors.update(dict.fromkeys(self.pending, str(exc)))
        finally:
            if io is not None:
                try:
                    io.close()
                except Exception as exc:
                    self.readings.clear()
                    self.errors.update(dict.fromkeys(self.pending, f'Connection cleanup failed: {exc}'))


class Worker(QThread):
    progress = pyqtSignal(str, float, float, float, str)
    outcome = pyqtSignal(str)
    supply_failed = pyqtSignal(str, str)

    def __init__(self, context, magnets, parameters, simulate, *, simulator=None, restore=None):
        super().__init__()
        self.context, self.magnets, self.parameters, self.simulate = context, magnets, parameters, simulate
        self.simulator = simulator
        self.restore = restore
        self.initials = {}
        self.attempted = set()
        self.completed = set()
        self.failures = {}
        self.stop = threading.Event()

    def run(self):
        io = None
        lock = None
        log_path = None
        operation = 'Cycle' if self.restore is None else 'Restore'
        try:
            mode = self.context.control_backend.name
            if not self.simulate:
                require_workflow_write_allowed(self.context, 'magnet_cycle', 'Magnet Cycle')
                lock = EnergyControlLock(Path('/tmp') / f'half_linac_{self.context.machine.id}_{mode}_magnet_cycle.lock', {'app': 'magnet_cycle'})
                lock.acquire()
            kind = 'simulation' if self.simulate else operation.lower()
            folder = new_app_run_dir(Path(__file__).parent, self.context, kind=kind, suffix=uuid4().hex[:8])
            folder.mkdir(parents=True, exist_ok=False)
            with (folder / 'events.jsonl').open('w', encoding='utf-8') as stream:
                log_path = stream.name
                def record(event):
                    stream.write(json.dumps({'time': time.time(), **event}, ensure_ascii=False) + '\n')
                    stream.flush()
                    pv = event.get('set_pv')
                    if event['event'] == 'initial':
                        self.initials[pv] = event['initial']
                    elif event['event'] == 'first_write_attempt':
                        self.attempted.add(pv)
                    elif event['event'] == 'supply_complete':
                        self.completed.add(pv)
                    elif event['event'] == 'supply_failed':
                        self.failures[pv] = event['status']
                        for name in event['magnets']:
                            self.supply_failed.emit(name, f"{event['status']} · {event['reason']}")

                record(dict(event='start', simulation=self.simulate, backend=mode,
                            machine=self.context.machine.id, operation=operation, parameters=asdict(self.parameters)))
                if self.restore is not None:
                    record(dict(event='restore_requested', supplies={pv: asdict(req) for pv, req in self.restore.items()}))
                try:
                    io = (self.simulator or Simulator(self.magnets)) if self.simulate else EpicsIO()
                    run_cycles(self.magnets, self.parameters, io, self.stop, self.progress.emit, record,
                               isolate_failures=True, restore=self.restore)
                except Exception as exc:
                    record(dict(event='stopped' if isinstance(exc, Stopped) else 'error', reason=str(exc)))
                    raise
                if self.failures:
                    result = 'partial' if self.completed else 'failed'
                    summary = ['Partially complete' if self.completed else f'{operation} failed',
                               f'{len(self.completed)} restored']
                    for status in ('Cycle failed', 'Restore failed'):
                        count = list(self.failures.values()).count(status)
                        if count:
                            summary.append(f'{count} {status.lower()}')
                    message = ' · '.join(summary)
                else:
                    result = 'complete'
                    message = f'{operation} complete. Initial setpoints restored.'
                record(dict(event=result, completed=sorted(self.completed), failures=self.failures))
        except Stopped as exc:
            message = 'Simulation stopped.' if self.simulate else str(exc)
        except Exception as exc:
            message = f'{operation} stopped. {exc}'
        finally:
            if log_path is not None:
                message += f'\nLog: {log_path}'
            try:
                if io is not None:
                    io.close()
            except Exception as exc:
                message += f'\nConnection cleanup failed: {exc}'
            finally:
                try:
                    if lock is not None:
                        lock.release()
                except Exception as exc:
                    message += f'\nControl lock release failed: {exc}'
                self.outcome.emit(message)


class CycleWindow(QMainWindow):
    def __init__(self, context, simulate=True):
        super().__init__()
        self.context, self.simulate = context, simulate
        self.worker = None
        self.magnets = load_magnets(context, simulate=simulate)
        self.simulator = Simulator([m for m in self.magnets if not m.error]) if simulate else None
        self.pending = {}
        self.preview_worker = None
        self.rows = {m.name: i for i, m in enumerate(self.magnets)}
        self.preset_dir = Path(__file__).parent / 'runtime' / context.machine.id / 'presets'
        live = context.control_backend.name == 'real'
        self.mode = 'Offline Simulation' if simulate else ('Real Machine · EPICS' if live else 'VM · EPICS')
        self.current_theme = resolve_initial_theme()
        self.setWindowTitle('Magnet Cycle')
        self.resize(1120, 720)
        root = QWidget()
        root.setObjectName('cycleRoot')
        self.setCentralWidget(root)
        layout = QVBoxLayout(root)
        layout.setContentsMargins(10, 10, 10, 10)
        layout.setSpacing(12)
        layout.addWidget(self.build_summary())
        layout.addWidget(self.build_magnet_panel(), 1)
        layout.addWidget(self.build_settings())

        self.search.textChanged.connect(self.filter_rows)
        self.filter.currentIndexChanged.connect(self.filter_rows)
        self.table.itemChanged.connect(self.selection_changed)
        self.refresh_selection()
        self.apply_appearance()

    def build_summary(self):
        panel = QFrame()
        panel.setObjectName('summaryPanel')
        layout = QVBoxLayout(panel)
        layout.setContentsMargins(12, 10, 12, 10)
        layout.setSpacing(6)
        header = QHBoxLayout()
        header.setSpacing(12)
        title = QLabel('Magnet Cycle')
        title.setObjectName('summaryTitle')
        header.addWidget(title)
        header.addStretch(1)
        machine = self.context.machine
        if self.simulate:
            machine_label = QLabel(f'Machine: {machine.display_name}')
            machine_label.setProperty('role', 'field')
            machine_label.setToolTip(f'Machine profile: {machine.id}')
            header.addWidget(machine_label)
            mode_label = QLabel(self.mode)
            mode_label.setObjectName('simulationLabel')
            header.addWidget(mode_label)
        else:
            header.addWidget(RuntimeContextWidget(
                machine_id=machine.id, machine_display_name=machine.display_name,
                control_backend=self.context.control_backend.name,
            ))
        self.theme_toggle_button = QToolButton()
        self.theme_toggle_button.setObjectName('themeToggleButton')
        self.theme_toggle_button.setFixedSize(HEADER_ACTION_HEIGHT, HEADER_ACTION_HEIGHT)
        self.theme_toggle_button.clicked.connect(self.toggle_theme)
        header.addWidget(self.theme_toggle_button)
        layout.addLayout(header)

        status_layout = QHBoxLayout()
        status_layout.setContentsMargins(8, 4, 8, 4)
        status_layout.setSpacing(12)
        self.selection_label = QLabel()
        status_layout.addWidget(self.status_item('Selection', self.selection_label))
        status = READY if any(not m.error for m in self.magnets) else (
            'No magnets are available in this mode. Hover over a Status cell for details.'
        )
        self.status = QLabel(status)
        self.status.setWordWrap(True)
        self.status.setTextFormat(Qt.PlainText)
        self.status.setTextInteractionFlags(Qt.TextSelectableByMouse)
        status_layout.addWidget(self.status_item('Cycle', self.status), 1)
        layout.addLayout(status_layout)
        return panel

    @staticmethod
    def status_item(title, value):
        item = QFrame()
        item.setObjectName('statusItem')
        layout = QVBoxLayout(item)
        layout.setContentsMargins(8, 1, 4, 1)
        layout.setSpacing(1)
        label = QLabel(title)
        label.setProperty('role', 'statusTitle')
        value.setProperty('role', 'statusValue')
        layout.addWidget(label)
        layout.addWidget(value)
        return item

    def build_magnet_panel(self):
        panel = QFrame()
        panel.setObjectName('magnetPanel')
        layout = QVBoxLayout(panel)
        layout.setContentsMargins(10, 10, 10, 10)
        layout.setSpacing(8)
        controls = QHBoxLayout()
        controls.setSpacing(8)
        self.search = QLineEdit()
        self.search.setPlaceholderText('Search magnets by name')
        self.search.setAccessibleName('Search magnets by name')
        self.search.setClearButtonEnabled(True)
        controls.addWidget(self.search, 1)
        self.filter = QComboBox()
        self.filter.setAccessibleName('Magnet type')
        self.filter.addItem('All types', '')
        for kind, label in KINDS.items():
            self.filter.addItem(label, kind)
        controls.addWidget(self.filter)
        self.select = QPushButton('Select Visible')
        self.select.clicked.connect(lambda: self.select_visible(True))
        controls.addWidget(self.select)
        self.clear = QPushButton('Clear Selection')
        self.clear.clicked.connect(lambda: self.select_visible(False, all_rows=True))
        controls.addWidget(self.clear)
        layout.addLayout(controls)

        self.build_table()
        layout.addWidget(self.table, 1)
        return panel

    def build_table(self):
        self.table = QTableWidget(len(self.magnets), 8)
        self.table.setHorizontalHeaderLabels(
            ['Magnet', 'Type', 'Lower (A)', 'Upper (A)', 'Initial (A)', 'Setpoint (A)', 'Readback (A)', 'Status']
        )
        status_header = self.table.horizontalHeaderItem(STATUS_COLUMN)
        status_header.setTextAlignment(Qt.AlignLeft | Qt.AlignVCenter)
        status_header.setToolTip('Hover over a status to read the full message.')
        self.table.setEditTriggers(QTableWidget.NoEditTriggers)
        self.table.setAlternatingRowColors(True)
        self.table.setShowGrid(False)
        self.table.verticalHeader().hide()
        self.table.verticalHeader().setDefaultSectionSize(34)
        header = self.table.horizontalHeader()
        header.setSectionResizeMode(QHeaderView.ResizeToContents)
        header.setSectionResizeMode(STATUS_COLUMN, QHeaderView.Stretch)
        for col, endpoint in ENDPOINT_COLUMNS.items():
            header.setSectionResizeMode(col, QHeaderView.Interactive)
            self.table.setColumnWidth(col, 94)
            self.table.horizontalHeaderItem(col).setToolTip(f'Edit the {endpoint} endpoint for each magnet.')
        workflow = self.context.profile.workflows.get('magnet_cycle', {})
        amplitudes = workflow.get('default_amplitudes_a', {})
        for row, m in enumerate(self.magnets):
            status = 'Unavailable' if m.error else READY
            lower, upper = m.low, m.high
            if not m.error and m.name in amplitudes:
                upper = amplitudes[m.name]
                lower = -upper
            values = [m.name, KINDS[m.kind], lower, upper, None, None, None, status]
            for col, value in enumerate(values):
                if col in ENDPOINT_COLUMNS and not m.error:
                    editor = QLineEdit(str(value))
                    editor.setObjectName('cycleEndpoint')
                    editor.setAlignment(Qt.AlignRight)
                    editor.setAccessibleName(f'{m.name} {ENDPOINT_COLUMNS[col]} endpoint in amperes')
                    editor.setToolTip(
                        f'Configured range: {m.low} to {m.high} A. '
                        'The lower endpoint must be below the upper endpoint.'
                    )
                    self.table.setCellWidget(row, col, editor)
                    continue
                item = QTableWidgetItem(EMPTY if value is None else str(value))
                item.setFlags(Qt.ItemIsEnabled | Qt.ItemIsSelectable)
                if col == 0:
                    if not m.error:
                        item.setFlags(item.flags() | Qt.ItemIsUserCheckable)
                        item.setCheckState(Qt.Unchecked)
                if LOWER_COLUMN <= col < STATUS_COLUMN:
                    item.setTextAlignment(Qt.AlignRight | Qt.AlignVCenter)
                item.setToolTip(m.error or f'Setpoint PV: {m.set_pv}\nReadback PV: {m.read_pv}')
                if col == STATUS_COLUMN and m.error:
                    item.setData(Qt.AccessibleDescriptionRole, m.error)
                self.table.setItem(row, col, item)

    def build_settings(self):
        panel = QFrame()
        panel.setObjectName('controlCard')
        layout = QVBoxLayout(panel)
        layout.setContentsMargins(10, 10, 10, 10)
        layout.setSpacing(8)
        header = QHBoxLayout()
        header.setSpacing(12)
        title = QLabel('Cycle Settings')
        title.setObjectName('panelTitle')
        header.addWidget(title)
        sequence = QLabel('Lower → [Upper → Lower] × cycles → Initial setpoint')
        sequence.setProperty('role', 'field')
        sequence.setWordWrap(True)
        header.addWidget(sequence, 1)
        self.load_preset_button = QPushButton('Load Preset…')
        self.load_preset_button.clicked.connect(lambda: self.choose_preset(saving=False))
        self.save_preset_button = QPushButton('Save Preset…')
        self.save_preset_button.clicked.connect(lambda: self.choose_preset(saving=True))
        header.addWidget(self.load_preset_button)
        header.addWidget(self.save_preset_button)
        self.toggle = QPushButton('Advanced Settings')
        self.toggle.setCheckable(True)
        header.addWidget(self.toggle)
        layout.addLayout(header)

        self.parameters = QWidget()
        self.current_mode = QComboBox()
        for mode, label in CURRENT_MODES.items():
            self.current_mode.addItem(label, mode)
        self.current_mode.setCurrentIndex(self.current_mode.findData(Parameters().mode))
        self.cycles = QSpinBox()
        self.cycles.setRange(1, 100)
        self.cycles.setValue(3)
        self.rate = self.spin(1, 0.001, 10000)
        self.rate.setToolTip('Used in Step Ramp mode.')
        self.current_mode.currentIndexChanged.connect(
            lambda: self.rate.setEnabled(self.current_mode.currentData() == STEP_RAMP)
        )
        self.rate.setEnabled(self.current_mode.currentData() == STEP_RAMP)
        self.hold = self.spin(2, 0.01, 3600)
        self.build_parameter_fields(self.parameters, [
            ('Current mode', self.current_mode), ('Cycles', self.cycles),
            ('Ramp rate (A/s)', self.rate), ('Endpoint hold (s)', self.hold),
        ])
        actions = QHBoxLayout()
        actions.addWidget(self.parameters)
        actions.addStretch(1)
        self.start = QPushButton('Start Simulation' if self.simulate else 'Start Cycle')
        self.start.setProperty('role', 'primary')
        self.start.clicked.connect(self.start_cycle)
        self.stop = QPushButton('Stop')
        self.stop.setProperty('role', 'danger')
        self.stop.setEnabled(False)
        self.stop.clicked.connect(self.stop_cycle)
        actions.addWidget(self.start, 0, Qt.AlignBottom)
        actions.addWidget(self.stop, 0, Qt.AlignBottom)
        self.restore_button = QPushButton('Restore Initial Setpoints…')
        self.restore_button.clicked.connect(self.preview_restore)
        actions.addWidget(self.restore_button, 0, Qt.AlignBottom)
        layout.addLayout(actions)

        self.advanced = QWidget()
        self.tolerance = self.spin(0.05, 0.000001, 100, 6)
        self.stable = self.spin(1, 0.01, 3600)
        self.timeout = self.spin(30, 0.1, 10000)
        self.parameter_inputs = {
            'cycles': self.cycles, 'rate': self.rate, 'hold': self.hold,
            'tolerance': self.tolerance, 'stable': self.stable, 'timeout': self.timeout,
        }
        self.build_parameter_fields(self.advanced, [
            ('Readback tolerance (A)', self.tolerance), ('Stable time (s)', self.stable), ('Timeout (s)', self.timeout),
        ])
        self.advanced.hide()
        self.toggle.toggled.connect(self.advanced.setVisible)
        layout.addWidget(self.advanced, 0, Qt.AlignLeft)
        if not self.simulate:
            stop_note = QLabel(
                'Stop halts further writes and leaves the last commanded setpoints in place. '
                'Supplies may still move toward those setpoints.'
            )
            stop_note.setProperty('role', 'field')
            stop_note.setWordWrap(True)
            layout.addWidget(stop_note)
        return panel

    @staticmethod
    def build_parameter_fields(parent, fields):
        layout = QGridLayout(parent)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setHorizontalSpacing(12)
        layout.setVerticalSpacing(4)
        for col, (name, widget) in enumerate(fields):
            label = QLabel(name)
            label.setProperty('role', 'field')
            label.setBuddy(widget)
            widget.setAccessibleName(name)
            layout.addWidget(label, 0, col)
            layout.addWidget(widget, 1, col)

    def toggle_theme(self):
        self.current_theme = 'light' if self.current_theme == 'dark' else 'dark'
        self.apply_appearance()

    def apply_appearance(self):
        colors = THEMES[self.current_theme]
        dark = self.current_theme == 'dark'
        self.theme_toggle_button.setText('☀' if dark else '☽')
        theme_action = 'Switch to light theme' if dark else 'Switch to dark theme'
        self.theme_toggle_button.setToolTip(theme_action)
        self.theme_toggle_button.setAccessibleName(theme_action)
        palette = QPalette(self.palette())
        for role, name in (
            (QPalette.Window, 'window'), (QPalette.Base, 'base'), (QPalette.AlternateBase, 'panel'),
            (QPalette.Button, 'button'), (QPalette.WindowText, 'text'), (QPalette.Text, 'text'),
            (QPalette.ButtonText, 'text'), (QPalette.PlaceholderText, 'muted'),
            (QPalette.Highlight, 'selection'), (QPalette.HighlightedText, 'text'),
            (QPalette.ToolTipBase, 'panel'), (QPalette.ToolTipText, 'text'),
        ):
            palette.setColor(role, QColor(colors[name]))
        for role in (QPalette.WindowText, QPalette.Text, QPalette.ButtonText):
            palette.setColor(QPalette.Disabled, role, QColor(colors['disabled']))
        self.setPalette(palette)
        self.setStyleSheet(f"""
            QWidget {{ font-family: "IBM Plex Sans", "Source Han Sans SC", "Segoe UI", sans-serif; }}
            QWidget#cycleRoot, QDialog#cycleConfirmation, QFileDialog, QMessageBox {{
                background: {colors['window']}; color: {colors['text']};
            }}
            QFileDialog QLabel, QMessageBox QLabel {{ color: {colors['text']}; }}
            QFileDialog QAbstractItemView, QFileDialog QComboBox {{
                background: {colors['base']}; color: {colors['text']};
                selection-background-color: {colors['selection']}; selection-color: {colors['text']};
            }}
            QFrame#summaryPanel {{
                background: {colors['summary']}; border: 1px solid {colors['summary_border']};
                border-radius: 14px;
            }}
            QFrame#magnetPanel, QFrame#controlCard {{
                background: {colors['panel']}; border: 1px solid {colors['border']};
                border-radius: 14px;
            }}
            QFrame#statusItem {{ background: transparent; border-left: 4px solid {colors['status_bar']}; }}
            QLabel {{ font-size: 12px; font-weight: 600; }}
            QLabel#summaryTitle {{ color: {colors['title']}; font-size: 22px; font-weight: 700; }}
            QLabel#panelTitle {{ color: {colors['title']}; font-size: 15px; font-weight: 700; }}
            QLabel[role="field"] {{ color: {colors['muted']}; font-size: 11px; }}
            QLabel[role="statusTitle"] {{
                color: {colors['muted']}; font-size: 10px; font-weight: 700; letter-spacing: 0.4px;
            }}
            QLabel[role="statusValue"] {{ font-size: 13px; font-weight: 700; }}
            QLabel#simulationLabel {{
                color: {colors['accent']}; border: 1px solid {colors['accent']};
                border-radius: 6px; padding: 3px 8px; font-weight: 700;
            }}
            QTableWidget {{
                background: {colors['base']}; alternate-background-color: {colors['summary']};
                border: 1px solid {colors['border']}; font-size: 13px;
            }}
            QTableWidget::item {{ padding: 0 4px; }}
            QTableWidget::indicator:unchecked {{
                width: 12px; height: 12px; border: 1px solid {colors['muted']};
                border-radius: 3px; background: {colors['base']}; margin-left: 3px;
            }}
            QHeaderView::section {{
                background: {colors['summary']}; color: {colors['title']};
                border: none; border-bottom: 1px solid {colors['border']};
                padding: 7px; font-size: 12px; font-weight: 700;
            }}
            QLineEdit, QPlainTextEdit {{
                background: {colors['base']}; color: {colors['text']};
                border: 1px solid {colors['input_border']}; border-radius: 10px;
                min-height: 18px; padding: 5px 9px; font-size: 12px;
            }}
            QLineEdit:focus, QPlainTextEdit:focus {{
                border-color: {colors['accent']};
            }}
            QPlainTextEdit {{ font-family: monospace; }}
            QComboBox, QSpinBox, QDoubleSpinBox {{ min-height: 28px; font-size: 12px; }}
            QComboBox QAbstractItemView {{
                background: {colors['base']}; color: {colors['text']};
                border: 1px solid {colors['input_border']};
                selection-background-color: {colors['selection']}; selection-color: {colors['text']};
            }}
            QLineEdit#cycleEndpoint {{
                border-radius: 6px; margin: 3px 6px; padding: 1px 6px; font-size: 13px;
            }}
            QLineEdit#cycleEndpoint:read-only {{ color: {colors['muted']}; border-color: transparent; }}
            QPushButton, QToolButton#themeToggleButton {{
                background: {colors['button']}; color: {colors['text']};
                border: 1px solid {colors['button_border']}; border-radius: 10px;
                font-size: 12px; font-weight: 700;
            }}
            QPushButton {{ min-height: 20px; padding: 5px 12px; }}
            QToolButton#themeToggleButton {{ font-size: 14px; }}
            QPushButton:hover, QPushButton:checked, QToolButton#themeToggleButton:hover {{
                background: {colors['button_hover']};
            }}
            QPushButton:focus, QToolButton#themeToggleButton:focus {{ border-color: {colors['accent']}; }}
            QPushButton[role="primary"]:enabled {{
                background: {colors['accent']}; border-color: {colors['accent']}; color: {colors['action_text']};
            }}
            QPushButton[role="primary"]:enabled:hover {{ background: {colors['action_hover']}; }}
            QPushButton[role="primary"]:enabled:focus {{ border-color: {colors['title']}; }}
            QPushButton[role="danger"]:enabled {{ color: {colors['warning']}; border-color: {colors['warning']}; }}
            QPushButton:disabled {{ background: {colors['panel']}; color: {colors['disabled']}; }}
        """)

    @staticmethod
    def spin(value, low, high, decimals=3):
        widget = QDoubleSpinBox()
        widget.setDecimals(decimals)
        widget.setRange(low, high)
        widget.setValue(value)
        return widget

    def filter_rows(self):
        kind = self.filter.currentData()
        query = self.search.text().strip().casefold()
        for row, magnet in enumerate(self.magnets):
            matches = (not kind or kind == magnet.kind) and query in magnet.name.casefold()
            self.table.setRowHidden(row, not matches)
        self.refresh_selection()

    def select_visible(self, checked, all_rows=False):
        with QSignalBlocker(self.table):
            for row, magnet in enumerate(self.magnets):
                if not magnet.error and (all_rows or not self.table.isRowHidden(row)):
                    self.table.item(row, 0).setCheckState(Qt.Checked if checked else Qt.Unchecked)
        self.refresh_selection()

    def checked_magnets(self):
        return [
            magnet for row, magnet in enumerate(self.magnets)
            if not magnet.error and self.table.item(row, 0).checkState() == Qt.Checked
        ]

    def selection_changed(self, item):
        if item.column() == 0:
            self.refresh_selection()

    def refresh_selection(self):
        selected = self.checked_magnets()
        hidden = sum(self.table.isRowHidden(self.rows[magnet.name]) for magnet in selected)
        visible = [magnet for row, magnet in enumerate(self.magnets) if not self.table.isRowHidden(row)]
        summary = f'{len(selected)} selected'
        if hidden:
            summary += f' · {hidden} hidden'
        if not visible and self.magnets:
            summary += ' · No matches'
        self.selection_label.setText(summary)
        self.selection_label.setToolTip('Every selected magnet is included, even when a filter hides it.')
        idle = self.worker is None and self.preview_worker is None
        self.restore_button.setEnabled(idle and bool(self.pending))
        self.start.setEnabled(idle and bool(selected))
        self.save_preset_button.setEnabled(idle and bool(selected))
        self.load_preset_button.setEnabled(idle)
        self.clear.setEnabled(idle and bool(selected))
        self.select.setEnabled(idle and any(not magnet.error for magnet in visible))

    def configured_magnets(self, endpoints):
        if not isinstance(endpoints, dict) or not endpoints:
            raise ValueError('Select at least one magnet with cycle endpoints.')
        originals, configured = [], []
        for name, limits in endpoints.items():
            if name not in self.rows:
                raise ValueError(f'{name} is not a magnet in this machine.')
            magnet = self.magnets[self.rows[name]]
            if magnet.error:
                raise ValueError(f'{name} is unavailable: {magnet.error}')
            if not isinstance(limits, dict) or not {'lower_a', 'upper_a'} <= limits.keys():
                raise ValueError(f'{name} requires lower_a and upper_a.')
            originals.append(magnet)
            configured.append(magnet.with_endpoints(limits['lower_a'], limits['upper_a']))
        group_magnets(originals)
        group_magnets(configured)
        return configured

    def current_configuration(self):
        endpoints = {}
        for magnet in self.checked_magnets():
            row = self.rows[magnet.name]
            endpoints[magnet.name] = {
                'lower_a': self.table.cellWidget(row, LOWER_COLUMN).text(),
                'upper_a': self.table.cellWidget(row, UPPER_COLUMN).text(),
            }
        inputs = {name: widget.value() for name, widget in self.parameter_inputs.items()}
        parameters = Parameters(mode=self.current_mode.currentData(), **inputs)
        return self.configured_magnets(endpoints), parameters

    def choose_preset(self, *, saving):
        if self.worker is not None:
            return
        title = 'Save Magnet Cycle Preset' if saving else 'Load Magnet Cycle Preset'
        try:
            self.preset_dir.mkdir(parents=True, exist_ok=True)
        except OSError:
            # Allow choosing another directory on a read-only installation.
            pass
        dialog = QFileDialog(self, title, str(self.preset_dir), 'Magnet Cycle presets (*.json)')
        dialog.setAttribute(Qt.WA_WindowPropagation)
        dialog.setAcceptMode(QFileDialog.AcceptSave if saving else QFileDialog.AcceptOpen)
        dialog.setFileMode(QFileDialog.AnyFile if saving else QFileDialog.ExistingFile)
        dialog.setDefaultSuffix('json')
        try:
            if dialog.exec_() == QDialog.Accepted:
                path = Path(dialog.selectedFiles()[0])
                if saving:
                    self.save_preset(path)
                else:
                    self.load_preset(path)
                self.preset_dir = path.parent
        except (ValueError, OSError, TypeError) as exc:
            QMessageBox.warning(self, title, str(exc))
        finally:
            dialog.deleteLater()

    def save_preset(self, path):
        magnets, parameters = self.current_configuration()
        values = {name: getattr(parameters, name) for name in self.parameter_inputs}
        write_runtime_state(path, {
            'schema_version': 'magnet_cycle_preset_v1',
            'machine_id': self.context.machine.id,
            'magnets': {m.name: {'lower_a': m.low, 'upper_a': m.high} for m in magnets},
            'parameters': dict(values, mode=parameters.mode),
        })
        self.status.setText(f'Saved preset · {path.stem}')

    def load_preset(self, path):
        data = read_runtime_state(path)
        if not isinstance(data, dict) or data.get('schema_version') != 'magnet_cycle_preset_v1':
            raise ValueError('Select a Magnet Cycle preset JSON file.')
        if data.get('machine_id') != self.context.machine.id:
            raise ValueError(f'This preset is for a different machine ({data.get("machine_id")}).')
        magnets = self.configured_magnets(data.get('magnets'))
        values = data.get('parameters')
        if not isinstance(values, dict) or set(values) != {'mode', *self.parameter_inputs}:
            raise ValueError('The preset must include the current mode and all cycle parameters.')
        for name, widget in self.parameter_inputs.items():
            value = values[name]
            if type(value) not in (int, float) or not widget.minimum() <= value <= widget.maximum():
                raise ValueError(f'{name} must be within [{widget.minimum()}, {widget.maximum()}].')
            if isinstance(widget, QDoubleSpinBox) and round(value, widget.decimals()) != value:
                raise ValueError(f'{name} supports at most {widget.decimals()} decimal places.')
        parameters = Parameters(**values)

        # Apply only after every magnet and parameter has passed validation.
        names = {m.name for m in magnets}
        with QSignalBlocker(self.table):
            for row, magnet in enumerate(self.magnets):
                if not magnet.error:
                    self.table.item(row, 0).setCheckState(Qt.Checked if magnet.name in names else Qt.Unchecked)
            for magnet in magnets:
                row = self.rows[magnet.name]
                self.table.cellWidget(row, LOWER_COLUMN).setText(str(magnet.low))
                self.table.cellWidget(row, UPPER_COLUMN).setText(str(magnet.high))
        self.current_mode.setCurrentIndex(self.current_mode.findData(parameters.mode))
        for name, widget in self.parameter_inputs.items():
            widget.setValue(getattr(parameters, name))
        self.refresh_selection()
        self.status.setText(f'Loaded preset · {path.stem} · {len(magnets)} selected')

    def confirm_cycle(self, magnets, parameters):
        dialog = QDialog(self)
        dialog.setAttribute(Qt.WA_WindowPropagation)
        dialog.setObjectName('cycleConfirmation')
        dialog.setWindowTitle('Confirm Magnet Cycle')
        dialog.resize(540, 310)
        layout = QVBoxLayout(dialog)
        layout.addWidget(QLabel(f'{self.context.machine.display_name} · {self.mode}'))
        p = parameters
        mode = CURRENT_MODES[p.mode]
        if p.mode == STEP_RAMP:
            mode += f' · Ramp rate {p.rate:g} A/s'
        settings = QLabel(
            f'{mode}\n'
            f'{p.cycles} cycles · Endpoint hold {p.hold:g} s\n'
            f'Tolerance {p.tolerance:g} A · Stable time {p.stable:g} s · Timeout {p.timeout:g} s'
        )
        settings.setWordWrap(True)
        layout.addWidget(settings)
        endpoints = QPlainTextEdit()
        endpoints.setReadOnly(True)
        endpoints.setLineWrapMode(QPlainTextEdit.NoWrap)
        endpoints.setAccessibleName('Selected magnets and cycle endpoints')
        endpoints.setPlainText('\n'.join(f'{m.name}: {m.low} → {m.high} A' for m in magnets))
        layout.addWidget(endpoints, 1)
        mode_note = (
            'Each target is sent once. The supply controls how the current moves.'
            if p.mode == DIRECT_SETPOINT else 'Check the rate and tolerance for these supplies.'
        )
        note = QLabel(f'{mode_note} A complete cycle restores the initial setpoints.')
        note.setWordWrap(True)
        layout.addWidget(note)
        buttons = QDialogButtonBox(QDialogButtonBox.Cancel)
        begin = buttons.addButton('Start Cycle', QDialogButtonBox.AcceptRole)
        begin.setProperty('role', 'primary')
        begin.setAutoDefault(False)
        cancel = buttons.button(QDialogButtonBox.Cancel)
        cancel.setDefault(True)
        cancel.setFocus()
        buttons.accepted.connect(dialog.accept)
        buttons.rejected.connect(dialog.reject)
        layout.addWidget(buttons)
        confirmed = dialog.exec_() == QDialog.Accepted
        dialog.deleteLater()
        return confirmed

    def start_cycle(self):
        try:
            selected, p = self.current_configuration()
            if p.mode == DIRECT_SETPOINT:
                p = replace(p, rate=None)
            if not self.simulate:
                require_workflow_write_allowed(self.context, 'magnet_cycle', 'Magnet Cycle')
                if not self.confirm_cycle(selected, p):
                    return
            replacing = [m.name for m in selected if m.set_pv in self.pending]
            if replacing and QMessageBox.question(
                self, 'New Cycle Initial Values',
                'Use fresh initial values for a new cycle on ' + ', '.join(replacing) +
                '? The new cycle will replace their previous restore targets when it writes.',
                QMessageBox.Yes | QMessageBox.No, QMessageBox.No,
            ) != QMessageBox.Yes:
                return
            for m in selected:
                row = self.rows[m.name]
                for col in range(UPPER_COLUMN + 1, STATUS_COLUMN):
                    self.table.item(row, col).setText(EMPTY)
                self.set_row_status(row, 'Checking initial setpoint')
            self.launch_worker(selected, p)
        except Exception as exc:
            QMessageBox.warning(self, 'Could Not Start', str(exc))

    def launch_worker(self, magnets, parameters, restore=None):
        self.worker = Worker(self.context, magnets, parameters, self.simulate,
                             simulator=self.simulator, restore=restore)
        self.worker.progress.connect(self.update_row)
        self.worker.supply_failed.connect(self.show_supply_failure)
        self.worker.outcome.connect(self.finished_message)
        self.worker.finished.connect(self.worker_finished)
        self.set_running(True)
        self.status.setText('Restoring initial setpoints…' if restore else 'Cycling selected supplies…')
        self.worker.start()

    def show_supply_failure(self, name, message):
        self.set_row_status(self.rows[name], message)

    def preview_restore(self):
        if self.worker or self.preview_worker or not self.pending:
            return
        self.preview_worker = RestorePreview(dict(self.pending), self.simulator)
        self.preview_worker.finished.connect(self.review_restore)
        self.refresh_selection()
        self.status.setText('Reading current setpoints and readbacks…')
        self.preview_worker.start()

    def review_restore(self):
        preview = self.preview_worker
        try:
            if preview.isInterruptionRequested():
                return
            selected = self.confirm_restore(preview)
            if selected:
                requests = {}
                magnets = []
                for pv in selected:
                    supply = preview.pending[pv]
                    magnets.extend(supply.magnets)
                    requests[pv] = RestoreRequest(supply.initial, preview.readings[pv][0], supply.parameters)
                parameters = min((r.parameters for r in requests.values()), key=lambda p: p.period)
                self.launch_worker(magnets, parameters, requests)
            else:
                self.status.setText('Restore cancelled.')
        finally:
            self.preview_worker = None
            preview.deleteLater()
            self.refresh_selection()

    def confirm_restore(self, preview):
        dialog = QDialog(self)
        dialog.setAttribute(Qt.WA_WindowPropagation)
        dialog.setObjectName('cycleConfirmation')
        dialog.setWindowTitle('Restore Initial Setpoints')
        layout = QVBoxLayout(dialog)
        layout.addWidget(QLabel(f'{self.context.machine.display_name} · {self.mode}'))
        table = QTableWidget(len(preview.pending), 5, dialog)
        table.setHorizontalHeaderLabels(('Supply', 'Initial (A)', 'Setpoint (A)', 'Readback (A)', 'Status'))
        table.setEditTriggers(QTableWidget.NoEditTriggers)
        table.verticalHeader().hide()
        table.horizontalHeader().setSectionResizeMode(QHeaderView.ResizeToContents)
        table.horizontalHeader().setSectionResizeMode(4, QHeaderView.Stretch)
        layout.addWidget(table)
        buttons = QDialogButtonBox(QDialogButtonBox.Cancel, parent=dialog)
        apply = buttons.addButton('Restore Selected', QDialogButtonBox.AcceptRole)
        apply.setEnabled(False)
        apply.setAutoDefault(False)
        buttons.button(QDialogButtonBox.Cancel).setDefault(True)
        buttons.rejected.connect(dialog.reject)
        buttons.accepted.connect(dialog.accept)
        candidates = {}
        for row, (pv, supply) in enumerate(preview.pending.items()):
            names = [m.name for m in supply.magnets]
            item = QTableWidgetItem(', '.join(names))
            item.setFlags(Qt.ItemIsEnabled | Qt.ItemIsSelectable)
            reading = preview.readings.get(pv)
            status = self.table.item(self.rows[names[0]], STATUS_COLUMN).toolTip()
            if reading is not None:
                item.setFlags(item.flags() | Qt.ItemIsUserCheckable)
                item.setCheckState(Qt.Unchecked)
                candidates[pv] = item
            else:
                status = preview.errors.get(pv, 'Readback unavailable')
            table.setItem(row, 0, item)
            values = [f'{supply.initial:.9g}', EMPTY, EMPTY]
            if reading is not None:
                values[1:] = [f'{v:.9g}' for v in reading]
            for column, value in enumerate([*values, status], 1):
                cell = QTableWidgetItem(value)
                cell.setToolTip(value)
                table.setItem(row, column, cell)
        table.itemChanged.connect(lambda: apply.setEnabled(
            any(item.checkState() == Qt.Checked for item in candidates.values())))
        layout.addWidget(buttons)
        dialog.resize(850, 340)
        accepted = dialog.exec_() == QDialog.Accepted
        selected = [pv for pv, item in candidates.items() if item.checkState() == Qt.Checked]
        dialog.deleteLater()
        return selected if accepted else []

    def set_running(self, running):
        self.parameters.setEnabled(not running)
        self.advanced.setEnabled(not running)
        self.toggle.setEnabled(not running)
        with QSignalBlocker(self.table):
            for row, magnet in enumerate(self.magnets):
                if magnet.error:
                    continue
                item = self.table.item(row, 0)
                flags = item.flags()
                item.setFlags(flags & ~Qt.ItemIsUserCheckable if running else flags | Qt.ItemIsUserCheckable)
                for col in ENDPOINT_COLUMNS:
                    self.table.cellWidget(row, col).setReadOnly(running)
        self.refresh_selection()
        self.stop.setEnabled(running)

    def set_row_status(self, row, status):
        item = self.table.item(row, STATUS_COLUMN)
        item.setText(status)
        item.setToolTip(status)

    def update_row(self, name, initial, setpoint, readback, status):
        row = self.rows[name]
        if self.worker is not None and self.worker.restore is not None:
            initial = self.worker.restore[self.magnets[row].set_pv].initial
            if status == COMPLETE:
                status = 'Restored manually'
        elif status == COMPLETE:
            status = 'Complete · restored'
        for col, value in enumerate((initial, setpoint, readback), UPPER_COLUMN + 1):
            self.table.item(row, col).setText(f'{value:.6g}')
        self.set_row_status(row, status)

    def stop_cycle(self):
        if self.worker:
            self.worker.stop.set()
            self.stop.setEnabled(False)
            self.status.setText('Stopping after the current operation returns…')

    def finished_message(self, message):
        self.status.setText(message)
        for m in self.worker.magnets:
            row = self.rows[m.name]
            if m.set_pv not in self.worker.completed and m.set_pv not in self.worker.failures:
                self.set_row_status(row, 'Stopped')

    def worker_finished(self):
        worker = self.worker
        for group in group_magnets(worker.magnets):
            pv = group[0].set_pv
            if worker.restore is None and pv in worker.attempted:
                self.pending[pv] = PendingRestore(tuple(group), worker.initials[pv], worker.parameters)
            if pv in worker.completed and (worker.restore is not None or pv in worker.attempted):
                self.pending.pop(pv, None)
        worker.deleteLater()
        self.worker = None
        self.set_running(False)

    def closeEvent(self, event):
        if self.worker is not None:
            self.stop_cycle()
            event.ignore()
            self.status.setText('Stopping. Close the window once the run has stopped.')
        elif self.preview_worker is not None:
            self.preview_worker.requestInterruption()
            event.ignore()
        else:
            event.accept()


def main():
    parser = argparse.ArgumentParser(description='Cycle magnet currents. Defaults to offline simulation.')
    parser.add_argument('--machine')
    parser.add_argument('--backend', choices=['vm', 'real'], help='EPICS: inherit Control Room/environment/profile; simulation: default vm')
    parser.add_argument('--epics', action='store_true', help='Enable actual PV connections and writes for the selected backend')
    args = parser.parse_args()
    app = QApplication(sys.argv[:1])
    app.setAttribute(Qt.AA_UseStyleSheetPropagationInWidgetStyles)
    app.setStyle('Fusion')
    try:
        context = load_app_context('magnet_cycle', machine_id=args.machine, control_backend=args.backend or (None if args.epics else "vm"))
        window = CycleWindow(context, simulate=not args.epics)
    except Exception as exc:
        QMessageBox.critical(None, 'Magnet Cycle', str(exc))
        return 1
    install_qt_window_raise_handler(window)
    window.show()
    return app.exec_()


if __name__ == '__main__':
    raise SystemExit(main())
