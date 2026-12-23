"""Qt bridge: the worker requests scans, the GUI owns each scan QThread."""
from __future__ import annotations

from copy import deepcopy
import math
from pathlib import Path
from threading import Event

from PyQt5 import sip
from PyQt5.QtCore import QEvent, Qt, QThread, QTimer, pyqtSignal
from PyQt5.QtGui import QColor, QPalette
from PyQt5.QtWidgets import (
    QAbstractButton, QAbstractItemView, QCheckBox, QComboBox, QDialog, QDoubleSpinBox,
    QFileDialog, QFrame, QGridLayout, QHBoxLayout, QHeaderView, QLabel, QLineEdit, QMessageBox, QPushButton,
    QProgressBar, QScrollArea, QSizePolicy, QSplitter, QTabWidget,
    QSpinBox, QTableWidget, QTableWidgetItem, QToolButton, QVBoxLayout, QWidget,
)
from matplotlib.figure import Figure
from matplotlib.backends.backend_qt5agg import FigureCanvasQTAgg

from half_linac.src.shared.machine_profile import (
    LimitRange, RuntimeContextWidget, load_app_context, resolve_channel, resolve_app_runtime_paths,
    resolve_ct_monitor_workflow,
)
from .run_archives import CONVENTIONAL, history_dir, new_run
from .optimization import (
    OptimizationConfig, OptimizationVariable, OptimizationSession,
    EpicsVariableGroup, reference_scan_counts,
)
from .charge_limit_control import ChargeLimitControl, format_charge_limit
from .optimization_diagnostics import (
    load_measurement_diagnostics,
    load_optimization_run,
    plane_metric,
)

ICT2_ELEMENT_ID = 'ICT02'


class OptimizationWorker(QThread):
    requested = pyqtSignal(object)
    cancel_scan = pyqtSignal()
    progress = pyqtSignal(dict)
    failed = pyqtSignal(str)

    def __init__(self, session, parent=None, *, action=None, selected_index=None, acknowledge_limits=False):
        super().__init__(parent)
        self.session, self.action = session, action
        self.selected_index, self.acknowledge_limits = selected_index, acknowledge_limits
        self.session.measure = self.measure
        self.session.progress = self.progress.emit
        self.paras = getattr(parent, "paras", None)
        if getattr(self.paras, "defer_measurement_prepare", False) is True:
            from .measurement_service import prepare_measurement
            def prepare():
                prepare_measurement(self.paras)
                self.session.summary["measurement"].update(self.paras.scan_metadata)
            self.session.prepare = prepare

    def measure(self, path, checkpoint):
        request = {'path': path, 'done': Event(), 'result': None}
        self.requested.emit(request)
        pending_error = None
        while not request['done'].wait(0.05):
            if pending_error is None:
                try:
                    checkpoint()
                except Exception as exc:
                    pending_error = exc
                    self.cancel_scan.emit()
        result = request['result']
        # Return the final result even on cancellation so the controller archives it.
        # Its checkpoint handles stop/time, and restoration failure takes precedence.
        return result

    def run(self):
        try:
            if self.action is None:
                self.session.run()
            elif self.action == 'selected' and self.selected_index is not None:
                self.session.manual_move(selected_index=self.selected_index,
                                         acknowledge_limits=self.acknowledge_limits)
            elif self.action in ('best', 'initial'):
                self.session.manual_move(best=self.action == 'best')
            else:
                raise ValueError('Missing or invalid manual action.')
        except Exception as exc:
            self.failed.emit(str(exc))


class CurrentReadWorker(QThread):
    completed = pyqtSignal(dict)
    failed = pyqtSignal(str)

    def __init__(self, context, names, parent=None):
        super().__init__(parent)
        self.context, self.names = context, names

    def run(self):
        import epics
        import math
        values = {}
        try:
            for name in self.names:
                if self.isInterruptionRequested():
                    return
                pv = resolve_channel(self.context, name, 'current_set')
                value = epics.caget(pv, timeout=2, use_monitor=False)
                if value is None or not math.isfinite(float(value)):
                    raise ValueError(f'{name}: current setpoint unavailable.')
                values[name] = float(value)
            self.completed.emit(values)
        except Exception as exc:
            self.failed.emit(str(exc))


def _format_number(value, precision=4):
    try:
        number = float(value)
    except (TypeError, ValueError):
        return '—'
    return f'{number:.{precision}g}' if math.isfinite(number) else '—'


def _charge_label(element_id):
    return 'ICT2' if element_id == ICT2_ELEMENT_ID else element_id


def _record_charges(record):
    charges = {}
    if record.get('charge') is not None:
        primary = (record.get('charge_summary') or {}).get('element_id', 'ICT01')
        charges[primary] = record['charge']
    charges.update((element_id, summary['value'])
                   for element_id, summary in record.get('additional_charge_summaries', {}).items()
                   if summary.get('value') is not None)
    return charges


def _record_cells(record, charge_channels=()):
    values = record.get('values', {})
    if record.get('valid'):
        failures = record.get('constraint_failures', ())
        if len(failures) > 1:
            state = 'Multiple constraints exceeded'
        elif not record.get('feasible') and 'charge_limit' in failures:
            primary = (record.get('charge_summary') or {}).get('element_id', 'ICT01')
            state = f'{_charge_label(primary)} charge limit exceeded'
        elif failures and failures[0].startswith('charge_limit:'):
            state = f'{_charge_label(failures[0].partition(":")[2])} charge limit exceeded'
        elif record.get('feasible'):
            state = ('Valid' if record.get('other_plane_constraint_enabled', True)
                     else 'Valid · other plane not limited')
        else:
            state = 'Other-plane limit exceeded'
    else:
        state = record.get('error', 'Invalid' if record.get('finished_at') else 'Measuring')
    currents = record.get('currents', {})
    current_text = ' · '.join(f'{name}={_format_number(value, 5)}' for name, value in currents.items())
    cells = [
        f"{record.get('index', '—')} / {record.get('stage', '—')}",
        current_text or '—',
        _format_number(values.get('x')),
        _format_number(values.get('y')),
    ]
    charges = _record_charges(record)
    cells.extend(_format_number(charges.get(element_id)) for element_id in charge_channels)
    cells.extend((str(state), Path(record.get('archive', '')).name or '—'))
    return cells


def _populate_record_table(table, records):
    charge_channels = dict.fromkeys(element_id for record in records for element_id in _record_charges(record))
    headers = ['Scan / Stage', 'Currents (A)', 'εnx', 'εny']
    headers.extend(f'{_charge_label(element_id)} (nC)' for element_id in charge_channels)
    headers.extend(['Status', 'Archive'])
    table.setColumnCount(len(headers))
    table.setHorizontalHeaderLabels(headers)
    table.setRowCount(len(records))
    for row, record in enumerate(records):
        for column, value in enumerate(_record_cells(record, charge_channels)):
            item = QTableWidgetItem(value)
            if column == 0:
                item.setData(Qt.UserRole, record.get('index'))
            if column == len(headers) - 1:
                item.setToolTip(str(record.get('archive', '')))
            elif column == len(headers) - 2 and record.get('finished_at'):
                item.setToolTip('Double-click this row to inspect the archived fit diagnostics.')
            else:
                item.setToolTip(value)
            if 1 <= column < len(headers) - 2:
                item.setTextAlignment(Qt.AlignRight | Qt.AlignVCenter)
            table.setItem(row, column, item)


def _plot_charge_history(axes, records, limits):
    charge_series = {}
    for record in records:
        for element_id, value in _record_charges(record).items():
            charge_series.setdefault(element_id, []).append((record['index'], value))
    if not charge_series:
        return None

    charge_axes = axes.twinx()
    for index, (element_id, series) in enumerate(charge_series.items()):
        scans, charges = zip(*series)
        label = _charge_label(element_id)
        color = '#f0b45a' if index == 0 else f'C{index + 1}'
        charge_axes.plot(scans, charges, '.-', color=color, label=label)
        minimum = limits.get(element_id, {}).get('minimum')
        if minimum is not None:
            charge_axes.axhline(minimum, color=color, linestyle='--', linewidth=1,
                               label=f'{label} minimum')
    first_element = next(iter(charge_series))
    unit = limits.get(first_element, {}).get('unit', 'nC')
    label = _charge_label(first_element) if len(charge_series) == 1 else 'Charge'
    charge_axes.set_ylabel(f'{label} ({unit})')
    return charge_axes


def _style_emittance_plot(axes, charge_axes, palette):
    axes.figure.set_facecolor(palette['plot_card_bg'])
    axes.set_facecolor(palette['plot_bg'])
    axes.tick_params(colors=palette['plot_text'], labelsize=8)
    for spine in axes.spines.values():
        spine.set_color(palette['plot_spine'])
    axes.set_xlabel('Measurement', color=palette['plot_text'])
    axes.set_ylabel('εn (mm·mrad)', color=palette['plot_text'])
    colors = {'X': palette['plot_point'], 'Y': palette['metric_warning_fg']}
    for line in axes.lines:
        line.set_color(colors[line.get_label()])
    for text in axes.texts:
        text.set_color(palette['muted_fg'])
    axes.grid(axis='y', color=palette['plot_grid'], alpha=0.5)
    axes.set_axisbelow(True)
    if charge_axes is not None:
        color = palette['plot_text']
        for line in charge_axes.lines:
            line.set_color(palette['plot_error' if line.get_label().startswith('ICT01') else 'plot_fit'])
        charge_axes.tick_params(colors=color, labelsize=8)
        charge_axes.yaxis.label.set_color(color)
    lines = list(axes.lines)
    if charge_axes is not None:
        lines.extend(charge_axes.lines)
    if lines:
        axes.legend(lines, [line.get_label() for line in lines], loc='best',
                         facecolor=palette['plot_bg'], edgecolor=palette['plot_spine'],
                         labelcolor=palette['plot_text'], fontsize=8, ncol=2)


class MeasurementDiagnosticsDialog(QDialog):
    """Read-only evidence behind one optimization measurement result."""
    def __init__(self, record, *, run_dir=None, parent=None):
        super().__init__(parent)
        self.diagnostics = load_measurement_diagnostics(record, run_dir=run_dir)
        self.setWindowTitle(f"Measurement Diagnostics · Scan {record.get('index', '—')}")
        self.resize(980, 680)
        layout = QVBoxLayout(self)
        layout.setContentsMargins(16, 14, 16, 14)
        layout.setSpacing(10)

        rating = self.diagnostics['rating']
        heading = QLabel(f"{rating} · {record.get('stage', 'Measurement')}", self)
        heading.setStyleSheet('font-size: 17px; font-weight: bold;')
        layout.addWidget(heading)
        reason = QLabel(' '.join(self.diagnostics['reasons']), self)
        reason.setWordWrap(True)
        layout.addWidget(reason)

        if not record.get('other_plane_constraint_enabled', True):
            constraint = 'Not enabled'
        else:
            constraint = (
                ('Satisfied' if record.get('feasible') else 'Exceeded')
                if record.get('valid') else 'Not evaluated'
            )
        path = self.diagnostics.get('results_path') or self.diagnostics['archive']
        context = QLabel(
            f"Other-plane constraint: {constraint} · Archive: {path}", self)
        context.setWordWrap(True)
        context.setTextInteractionFlags(Qt.TextSelectableByMouse)
        layout.addWidget(context)

        self.metrics = QTableWidget(0, 3, self)
        self.metrics.setHorizontalHeaderLabels(['Diagnostic', 'X', 'Y'])
        self.metrics.verticalHeader().hide()
        self.metrics.setEditTriggers(QAbstractItemView.NoEditTriggers)
        self.metrics.horizontalHeader().setSectionResizeMode(QHeaderView.Interactive)
        self.metrics.horizontalHeader().setDefaultSectionSize(240)
        rows = (
            ('Reconstruction', 'status'),
            ('Adaptive validation', 'validation_status'),
            ('Normalized emittance (mm·mrad)', 'exn'),
            ('Beta', 'beta'),
            ('Alpha', 'alpha'),
            ('Rank', 'rank'),
            ('Condition number', 'condition_number'),
            ('Residual RMS', 'residual_rms'),
            ('Points used / total', 'fit_selection'),
            ('Coverage left / right', 'coverage'),
            ('Low / high growth ratio', 'growth'),
        )
        self.metrics.setRowCount(len(rows))
        for row, (label, key) in enumerate(rows):
            self.metrics.setItem(row, 0, QTableWidgetItem(label))
            for column, plane_name in enumerate(('x', 'y'), 1):
                plane = self.diagnostics['planes'][plane_name]
                self.metrics.setItem(row, column, QTableWidgetItem(self._metric_text(plane, key)))
        self.metrics.resizeRowsToContents()
        self.metrics.setMaximumHeight(min(330, self.metrics.sizeHint().height() + 50))
        layout.addWidget(self.metrics)

        figure = Figure(figsize=(8, 3), tight_layout=True)
        canvas = FigureCanvasQTAgg(figure)
        axes = figure.subplots(1, 2)
        self._draw_plane(axes[0], 'x', 1)
        self._draw_plane(axes[1], 'y', 2)
        layout.addWidget(canvas, 1)

        note = QLabel(
            'Diagnostics are read-only and do not change optimization acceptance. '
            'Raw PRF images are not stored in this archive.', self)
        note.setWordWrap(True)
        layout.addWidget(note)
        close_button = QPushButton('Close', self)
        close_button.clicked.connect(self.accept)
        row = QHBoxLayout()
        row.addStretch()
        row.addWidget(close_button)
        layout.addLayout(row)

    @staticmethod
    def _metric_text(plane, key):
        if key == 'exn':
            return _format_number(plane_metric(plane, 'exn'))
        if key == 'fit_selection':
            selection = plane.get('fit_selection', {})
            if not isinstance(selection, dict):
                return '—'
            return f"{selection.get('points_used', '—')} / {selection.get('points_total', '—')} ({selection.get('status', '—')})"
        if key == 'coverage':
            return f"{plane.get('left_points', '—')} / {plane.get('right_points', '—')}"
        if key == 'growth':
            return f"{_format_number(plane.get('low_growth_ratio'), 3)} / {_format_number(plane.get('high_growth_ratio'), 3)}"
        value = plane.get(key)
        if key in {'condition_number', 'residual_rms', 'beta', 'alpha'}:
            return _format_number(value)
        return str(value) if value is not None else '—'

    def _draw_plane(self, axes, plane, sigma_column):
        points = self.diagnostics['points']
        axes.set_title(f'{plane.upper()} scan evidence')
        axes.set_xlabel('K1 (m⁻²)')
        axes.set_ylabel(f'σ{plane} (mm)')
        axes.grid(alpha=.25)
        if not len(points):
            axes.text(.5, .5, 'Scan points unavailable', ha='center', va='center', transform=axes.transAxes)
            return
        summary = self.diagnostics['planes'][plane]
        selection = summary.get('fit_selection', {})
        selected_k1 = selection.get('selected_k1', []) if isinstance(selection, dict) else []
        accepted_x, accepted_y, excluded_x, excluded_y = [], [], [], []
        for index, point in enumerate(points):
            quality = self.diagnostics['point_quality'][index][plane]
            usable = not quality or bool(quality.get('usable'))
            selected = not selected_k1 or any(math.isclose(float(point[0]), float(value), rel_tol=0, abs_tol=1e-10)
                                              for value in selected_k1)
            target = (accepted_x, accepted_y) if usable and selected else (excluded_x, excluded_y)
            target[0].append(float(point[0]))
            target[1].append(float(point[sigma_column]))
        if accepted_x:
            axes.plot(accepted_x, accepted_y, 'o', markersize=4, label='Used')
        if excluded_x:
            axes.plot(excluded_x, excluded_y, 'x', markersize=5, label='Rejected / excluded')
        if accepted_x or excluded_x:
            axes.legend(frameon=False, fontsize=8)


class OptimizationRunReviewDialog(QDialog):
    """Read-only browser for a completed optimization.json archive."""
    def __init__(self, payload, run_dir, parent=None):
        super().__init__(parent)
        self.payload, self.run_dir = payload, Path(run_dir)
        self.records = list(payload.get('records', ()))
        self.setWindowTitle(f'Optimization Run Review · {self.run_dir.name}')
        self.resize(980, 780)
        layout = QVBoxLayout(self)
        layout.setContentsMargins(16, 14, 16, 14)
        heading = QLabel('Emittance Optimization Run', self)
        heading.setStyleSheet('font-size: 17px; font-weight: bold;')
        layout.addWidget(heading)
        summary = payload.get('status', 'unknown')
        confirmed = 'verified improvement' if payload.get('confirmed') else 'no verified improvement'
        label = QLabel(f"{summary} · {confirmed} · {len(self.records)} measurements\n{self.run_dir}", self)
        label.setWordWrap(True)
        label.setTextInteractionFlags(Qt.TextSelectableByMouse)
        layout.addWidget(label)
        self.figure = Figure(figsize=(8, 3), tight_layout=True)
        self.canvas = FigureCanvasQTAgg(self.figure)
        self.axes = self.figure.add_subplot(111)
        valid = [record for record in self.records if record.get('valid')]
        if valid:
            for plane in ('x', 'y'):
                available = [record for record in valid
                             if record.get('values', {}).get(plane) is not None]
                if available:
                    self.axes.plot([record['index'] for record in available],
                                   [record['values'][plane] for record in available],
                                   '.-', label=plane.upper())
        else:
            self.axes.text(.5, .5, 'No valid measurements in this archive',
                           ha='center', va='center', transform=self.axes.transAxes)
            self.axes.set_xticks([])
            self.axes.set_yticks([])
        self.axes.set_xlabel('Measurement')
        self.axes.set_ylabel('εn (mm·mrad)')
        self.axes.grid(axis='y', alpha=.25)
        primary = payload.get('charge_constraint', {})
        limits = {primary.get('element_id', 'ICT01'): primary,
                  **payload.get('additional_charge_constraints', {})}
        self.charge_axes = _plot_charge_history(self.axes, valid, limits)
        if parent is not None and hasattr(parent, 'host'):
            _style_emittance_plot(self.axes, self.charge_axes, parent.host._palette())
        elif self.axes.lines:
            lines = list(self.axes.lines)
            if self.charge_axes is not None:
                lines.extend(self.charge_axes.lines)
            self.axes.legend(lines, [line.get_label() for line in lines], loc='upper right')
        self.canvas.setMinimumHeight(220)
        layout.addWidget(self.canvas, 1)
        self.table = QTableWidget(0, 6, self)
        self.table.setHorizontalHeaderLabels(['Scan / Stage', 'Currents (A)', 'εnx', 'εny', 'Status', 'Archive'])
        self.table.verticalHeader().hide()
        self.table.setEditTriggers(QAbstractItemView.NoEditTriggers)
        self.table.setSelectionBehavior(QAbstractItemView.SelectRows)
        self.table.setAlternatingRowColors(True)
        self.table.horizontalHeader().setSectionResizeMode(QHeaderView.Interactive)
        self.table.horizontalHeader().setDefaultSectionSize(160)
        _populate_record_table(self.table, self.records)
        self.table.cellDoubleClicked.connect(self.open_diagnostics)
        layout.addWidget(self.table, 1)
        note = QLabel('Double-click a completed measurement to inspect its archived fit evidence.', self)
        layout.addWidget(note)
        close_button = QPushButton('Close', self)
        close_button.clicked.connect(self.accept)
        buttons = QHBoxLayout()
        buttons.addStretch()
        buttons.addWidget(close_button)
        layout.addLayout(buttons)

    def open_diagnostics(self, row, _column=0):
        if row < 0 or row >= len(self.records):
            return
        record = self.records[row]
        if not record.get('finished_at'):
            return
        MeasurementDiagnosticsDialog(record, run_dir=self.run_dir, parent=self).exec_()


class ApplySelectedDialog(QDialog):
    def __init__(self, session, record, parent):
        super().__init__(parent)
        self.setWindowTitle(f"Apply Selected — Scan #{record['index']}")
        layout = QVBoxLayout(self)
        layout.setSpacing(12)
        layout.setContentsMargins(20, 18, 20, 18)
        layout.addWidget(QLabel(f"Scan #{record['index']} · {record['stage']}", self))
        currents = session.config.named(record['point'])
        layout.addWidget(QLabel('Target currents\n' + '\n'.join(
            f'{name}    {value:.10g} A' for name, value in currents.items()), self))
        readings = [f'εn{plane}    {value:.6g} mm·mrad' for plane, value in record['values'].items()]
        charges = _record_charges(record)
        readings.extend(f'{_charge_label(name)}    {value:.6g} nC' for name, value in charges.items())
        layout.addWidget(QLabel('Measured values\n' + '\n'.join(readings), self))
        verification = 'No completed verification for this point'
        if ('verification_mean' in session.summary and session.best['point'] == record['point']):
            verification = 'Verified improvement' if session.confirmed else 'Retested without verified improvement'
        layout.addWidget(QLabel(verification, self))

        failures = record['constraint_failures']
        self.acknowledge = None
        if failures:
            violations = []
            if 'other_plane_limit' in failures:
                other = 'y' if session.config.plane == 'x' else 'x'
                violations.append(f"εn{other}    {record['values'][other]:.8g} > {session.config.other_limit:.8g} mm·mrad")
            for name, limit in session.charge_limits.items():
                if charges[name] < limit['minimum']:
                    violations.append(f"{_charge_label(name)}    {charges[name]:.8g} < {limit['minimum']:.8g} nC")
            warning = QLabel('Constraint violations\n' + '\n'.join(violations), self)
            warning.setObjectName('optViolations')
            layout.addWidget(warning)
            self.acknowledge = QCheckBox('I acknowledge the constraint violations.', self)
            layout.addWidget(self.acknowledge)

        buttons = QHBoxLayout()
        buttons.addStretch()
        cancel = QPushButton('Cancel', self)
        cancel.clicked.connect(self.reject)
        cancel.setDefault(True)
        cancel.setFocus()
        buttons.addWidget(cancel)
        apply = QPushButton('Apply Anyway' if failures else 'Apply Selected', self)
        apply.setAutoDefault(False)
        apply.setEnabled(not failures)
        if self.acknowledge is not None:
            self.acknowledge.toggled.connect(apply.setEnabled)
        apply.clicked.connect(self.accept)
        buttons.addWidget(apply)
        layout.addLayout(buttons)


class OptimizationDialog(QDialog):
    def __init__(self, host):
        super().__init__(host)
        self.host = host
        self.worker = self.scan = self.session = None
        self.reader = None
        self.request = None
        self.fault = False
        self.worker_error = None
        self.close_pending = False
        self._visible_records = []
        self.locked_widgets = []
        self.locked_tables = []
        self.locked_items = []
        self.stopped_timers = []
        self.setWindowTitle('Emittance Optimization · HALF')
        self.setObjectName('emitOptimization')
        self.setMinimumSize(800, 720)
        screen = host.screen().availableGeometry()
        self.resize(min(1200, screen.width() - 32), min(900, screen.height() - 56))
        outer_layout = QVBoxLayout(self)
        outer_layout.setContentsMargins(12, 12, 12, 12)
        outer_layout.setSpacing(9)

        header = QFrame(self)
        header.setObjectName('summaryPanel')
        header_layout = QVBoxLayout(header)
        header_layout.setContentsMargins(12, 8, 12, 8)
        header_layout.setSpacing(4)
        identity = QHBoxLayout()
        identity.setSpacing(12)
        title = QLabel('Emittance Optimization', header)
        title.setObjectName('optTitle')
        identity.addWidget(title, 1)
        machine = host.machine_profile.machine
        identity.addWidget(RuntimeContextWidget(
            machine_id=machine.id,
            machine_display_name=machine.display_name,
            control_backend=host.machine_type,
            parent=header,
        ))
        self.theme_button = QToolButton(header)
        self.theme_button.setObjectName('themeToggleButton')
        self.theme_button.setFixedSize(host.theme_toggle_button.size())
        self.theme_button.clicked.connect(host._toggle_theme)
        identity.addWidget(self.theme_button)
        header_layout.addLayout(identity)

        controls = QHBoxLayout()
        self.context_label = QLabel(header)
        self.context_label.setProperty('role', 'caption')
        self.context_label.setWordWrap(True)
        controls.addWidget(self.context_label, 1)
        self.energy = QLabel(header)
        self.energy.setToolTip('Energy from the main measurement window.')
        controls.addWidget(self.energy)
        controls.addWidget(QLabel('MeV', header))
        controls.addSpacing(12)
        self.setup_button = QPushButton('Hide setup', header)
        self.setup_button.setCheckable(True)
        self.setup_button.setToolTip('Expand the results area or bring back the search controls.')
        controls.addWidget(self.setup_button)
        self.open_run_button = QPushButton('Open Run…', header)
        controls.addWidget(self.open_run_button)
        header_layout.addLayout(controls)
        outer_layout.addWidget(header)
        self.apply_theme()

        workspace = QSplitter(Qt.Horizontal, self)
        workspace.setChildrenCollapsible(False)
        workspace.setHandleWidth(10)
        outer_layout.addWidget(workspace, 1)
        self.scroll_area = QScrollArea(workspace)
        self.setup_button.toggled.connect(self.toggle_setup)
        self.scroll_area.setWidgetResizable(True)
        self.scroll_area.setFrameShape(QFrame.NoFrame)
        self.scroll_area.setHorizontalScrollBarPolicy(Qt.ScrollBarAlwaysOff)
        self.scroll_area.setMinimumWidth(415)
        self.scroll_content = QWidget()
        self.scroll_content.setObjectName('optScrollContent')
        setup_layout = QVBoxLayout(self.scroll_content)
        setup_layout.setContentsMargins(10, 10, 10, 10)
        setup_layout.setSpacing(10)
        self.scroll_area.setWidget(self.scroll_content)
        self.settings = QWidget(self.scroll_content)
        self.settings.setObjectName('optSettings')
        settings_layout = QVBoxLayout(self.settings)
        settings_layout.setContentsMargins(0, 0, 0, 0)
        settings_layout.setSpacing(10)
        self.variables = QTableWidget(0, 5, self.settings)
        self.variables.setObjectName('optVariables')
        self.variables.setHorizontalHeaderLabels(['Use', 'Element', 'Initial', 'Lower', 'Upper'])
        self.variables.verticalHeader().hide()
        self.variables.verticalHeader().setMinimumSectionSize(24)
        self.variables.verticalHeader().setDefaultSectionSize(26)
        header = self.variables.horizontalHeader()
        header.setSectionResizeMode(QHeaderView.Stretch)
        header.setSectionResizeMode(0, QHeaderView.Fixed)
        header.resizeSection(0, 42)
        self.variables.setSelectionBehavior(QAbstractItemView.SelectRows)
        self.variables.setAlternatingRowColors(True)
        self.variables.setShowGrid(False)
        self.variables.setToolTip('Select solenoids upstream of the scan quadrupole. Edit Lower and Upper in amperes.')
        self.variable_rows = {}
        default_selected = False
        for element in host.machine_profile.elements:
            if element.kind != 'solenoid':
                continue
            error = None
            try:
                for channel in ('current_set', 'current_readback'):
                    resolve_channel(host.app_context, element.id, channel)
            except Exception as exc:
                error = str(exc)
            row = self.variables.rowCount()
            self.variables.insertRow(row)
            self.variable_rows[element.id] = row
            for column, text in enumerate(('', element.id, '—', '', '')):
                item = QTableWidgetItem(text)
                item.setTextAlignment(Qt.AlignCenter)
                if column < 3:
                    item.setFlags(item.flags() & ~Qt.ItemIsEditable)
                if error:
                    item.setFlags(item.flags() & ~Qt.ItemIsEnabled & ~Qt.ItemIsEditable)
                    item.setToolTip(error)
                self.variables.setItem(row, column, item)
            use = self.variables.item(row, 0)
            if not error:
                use.setFlags(use.flags() | Qt.ItemIsUserCheckable)
            checked = not error and not default_selected
            use.setCheckState(Qt.Checked if checked else Qt.Unchecked)
            default_selected = default_selected or checked
            limit = element.limits.get('current_set')
            if limit is not None and not error:
                limit = LimitRange.from_mapping(limit)
                for column in (3, 4):
                    self.variables.item(row, column).setToolTip(f'Absolute current in A. Machine range: {limit.describe()}')
        self.variables.horizontalHeader().setFixedHeight(28)
        self.variables.setFixedHeight(30 + 26 * min(5, self.variables.rowCount()))
        self.variable_panel = QWidget(self.settings)
        self.variable_panel.setObjectName('optVariablePanel')
        variable_layout = QVBoxLayout(self.variable_panel)
        variable_layout.setContentsMargins(0, 0, 0, 0)
        variable_layout.setSpacing(6)
        self.read_button = QPushButton('Read Currents', self.settings)
        self.read_button.setToolTip('Read selected setpoints only. Initial values are captured again at run start.')
        self.read_button.clicked.connect(self.read_currents)
        self.budget_note = QLabel(self.settings)
        self.budget_note.setProperty('role', 'caption')
        self.budget_note.setWordWrap(True)
        variable_actions = QHBoxLayout()
        variable_heading = QLabel('Solenoid currents (A)', self.settings)
        variable_heading.setProperty('role', 'cardTitle')
        variable_actions.addWidget(variable_heading)
        variable_actions.addStretch()
        variable_actions.addWidget(self.read_button)
        variable_layout.addLayout(variable_actions)
        variable_layout.addWidget(self.variables)
        settings_layout.addWidget(self.variable_panel)
        self.setup_heading = QLabel('Search settings', self.settings)
        self.setup_heading.setProperty('role', 'cardTitle')
        settings_layout.addWidget(self.setup_heading)

        self.options_panel = QWidget(self.settings)
        self.options_panel.setObjectName('optOptionsPanel')
        options_grid = QGridLayout(self.options_panel)
        options_grid.setContentsMargins(0, 0, 0, 0)
        options_grid.setHorizontalSpacing(14)
        options_grid.setVerticalSpacing(4)
        options_grid.setAlignment(Qt.AlignTop)
        self.plane = QComboBox(self.settings)
        self.plane.addItem('X (horizontal)', 'x')
        self.plane.addItem('Y (vertical)', 'y')
        self.algorithm = QComboBox(self.settings)
        self.algorithm.addItem('RCDS', 'rcds')
        self.algorithm.addItem('BO', 'bo')
        self.algorithm.setToolTip(
            'RCDS performs a local search. BO uses constrained EI when any limit is enabled.')
        self.other_limit_enabled = QCheckBox('Limit other plane', self.settings)
        self.other_limit_enabled.setChecked(True)
        self.other_limit_enabled.setToolTip(
            'When disabled, only the minimized plane must reconstruct successfully. '
            'The other plane is recorded when available but is not constrained.')
        self.other_limit = QLineEdit(self.settings)
        self.other_limit.setPlaceholderText('Required')
        self.other_limit.setToolTip('Upper limit for the other plane, in mm·mrad.')
        self.count = QSpinBox(self.settings)
        self.count.setRange(5, 1000)
        self.count.setValue(20)
        self.count.setToolTip('Includes baseline scans, retries, and best-point verification scans.')
        self.minutes = QDoubleSpinBox(self.settings)
        self.minutes.setRange(1, 1440)
        self.minutes.setDecimals(1)
        self.minutes.setValue(120)
        self.solenoid_settle = QDoubleSpinBox(self.settings)
        self.solenoid_settle.setRange(0, 3600)
        self.solenoid_settle.setDecimals(1)
        self.solenoid_settle.setValue(OptimizationConfig.__dataclass_fields__['settle_time'].default)
        self.solenoid_settle.setToolTip('Wait after all selected solenoids reach their targets, then verify again. Independent of the main-window scan quadrupole settle time.')
        fields = (
            ('Algorithm', self.algorithm), ('Minimize', self.plane),
            ('Max. scans', self.count), ('Time budget (min)', self.minutes),
            ('Solenoid settle (s)', self.solenoid_settle),
        )
        self._option_fields = []
        self.options_grid = options_grid
        for text, control in fields:
            label = QLabel(text, self.settings)
            label.setProperty('role', 'caption')
            label.setBuddy(control)
            label.setWordWrap(True)
            self._option_fields.append((label, control))
            control.setMinimumWidth(0)
            control.setFixedHeight(32)
            control.setSizePolicy(QSizePolicy.Ignored, QSizePolicy.Fixed)
        options_grid.setColumnStretch(0, 1)
        options_grid.setColumnStretch(1, 1)
        self.other_limit_enabled.setProperty('role', 'limit')
        self.other_limit.setFixedHeight(32)
        self.other_limit.setSizePolicy(QSizePolicy.Ignored, QSizePolicy.Fixed)
        settings_layout.addWidget(self.options_panel)
        setup_layout.addWidget(self.settings)

        self.algorithm_settings = QWidget(self)
        self.algorithm_settings.setObjectName('optAlgorithmSettings')
        algorithm_layout = QVBoxLayout(self.algorithm_settings)
        algorithm_layout.setContentsMargins(0, 0, 0, 0)
        algorithm_layout.setSpacing(10)
        self.rcds_settings = QWidget(self.algorithm_settings)
        self.rcds_settings.setObjectName('optRcdsSettings')
        rcds_layout = QGridLayout(self.rcds_settings)
        rcds_layout.setContentsMargins(0, 0, 0, 0)
        rcds_layout.setHorizontalSpacing(14)
        rcds_layout.setVerticalSpacing(4)
        rcds_label = QLabel('Initial step fraction', self.rcds_settings)
        rcds_label.setProperty('role', 'caption')
        self.rcds_step = QDoubleSpinBox(self.rcds_settings)
        self.rcds_step.setRange(0.01, 1.0)
        self.rcds_step.setSingleStep(0.05)
        self.rcds_step.setDecimals(2)
        self.rcds_step.setValue(OptimizationConfig.__dataclass_fields__['rcds_initial_step'].default)
        self.rcds_step.setFixedHeight(32)
        self.rcds_step.setToolTip('Initial RCDS step as a fraction of each variable range.')
        rcds_layout.addWidget(rcds_label, 0, 0)
        rcds_layout.addWidget(self.rcds_step, 1, 0)
        noise_label = QLabel('Noise', self.rcds_settings)
        noise_label.setProperty('role', 'caption')
        self.rcds_noise = QDoubleSpinBox(self.rcds_settings)
        self.rcds_noise.setDecimals(4)
        self.rcds_noise.setRange(0.0, 1.0)
        self.rcds_noise.setSingleStep(0.001)
        self.rcds_noise.setValue(OptimizationConfig.__dataclass_fields__['rcds_noise'].default)
        self.rcds_noise.setFixedHeight(32)
        self.rcds_noise.setToolTip(
            'Noise amplitude of the normalized objective: emittance / (emittance + baseline). '
            'Default 0. Near baseline, 2% emittance variation corresponds to about 0.005.')
        rcds_layout.addWidget(noise_label, 0, 1)
        rcds_layout.addWidget(self.rcds_noise, 1, 1)
        rcds_layout.setColumnStretch(0, 1)
        rcds_layout.setColumnStretch(1, 1)

        self.bo_settings = QWidget(self.algorithm_settings)
        self.bo_settings.setObjectName('optBoSettings')
        bo_layout = QGridLayout(self.bo_settings)
        bo_layout.setContentsMargins(0, 0, 0, 0)
        bo_layout.setHorizontalSpacing(14)
        bo_layout.setVerticalSpacing(4)
        initial_label = QLabel('Initial samples', self.bo_settings)
        initial_label.setProperty('role', 'caption')
        self.bo_initial_samples = QSpinBox(self.bo_settings)
        self.bo_initial_samples.setRange(3, self.count.maximum() - 1)
        self.bo_initial_samples.setFixedHeight(32)
        self.bo_acquisition_label = QLabel('Acquisition', self.bo_settings)
        self.bo_acquisition_label.setProperty('role', 'caption')
        self.bo_acquisition = QComboBox(self.bo_settings)
        self.bo_acquisition.addItem('EI', 'ei')
        self.bo_acquisition.addItem('LCB', 'lcb')
        self.bo_acquisition.setSizeAdjustPolicy(QComboBox.AdjustToMinimumContentsLengthWithIcon)
        self.bo_acquisition.setMinimumContentsLength(4)
        self.bo_acquisition.setFixedHeight(32)
        self.bo_acquisition.setToolTip('EI uses expected improvement; LCB uses mean minus κ times uncertainty.')
        self.bo_exploration_label = QLabel('Exploration ξ', self.bo_settings)
        self.bo_exploration_label.setProperty('role', 'caption')
        self.bo_exploration = QDoubleSpinBox(self.bo_settings)
        self.bo_exploration.setRange(0, 10)
        self.bo_exploration.setSingleStep(0.01)
        self.bo_exploration.setDecimals(3)
        self.bo_exploration.setValue(OptimizationConfig.__dataclass_fields__['bo_exploration'].default)
        self.bo_exploration.setFixedHeight(32)
        self.bo_exploration.setToolTip('Expected Improvement exploration offset. Larger values favor less-sampled regions.')
        self.bo_kappa_label = QLabel('Exploration κ', self.bo_settings)
        self.bo_kappa_label.setProperty('role', 'caption')
        self.bo_kappa = QDoubleSpinBox(self.bo_settings)
        self.bo_kappa.setRange(0, 10)
        self.bo_kappa.setSingleStep(0.25)
        self.bo_kappa.setDecimals(2)
        self.bo_kappa.setValue(OptimizationConfig.__dataclass_fields__['bo_kappa'].default)
        self.bo_kappa.setFixedHeight(32)
        self.bo_kappa.setToolTip('LCB exploration weight. Larger values favor uncertain regions.')
        for column, (label, control) in enumerate((
                (initial_label, self.bo_initial_samples),
                (self.bo_acquisition_label, self.bo_acquisition),
        )):
            bo_layout.addWidget(label, 0, column)
            bo_layout.addWidget(control, 1, column)
            bo_layout.setColumnStretch(column, 1)

        self.constrained_ei = QLabel('Constrained EI', self.bo_settings)
        self.constrained_ei.setToolTip('EI weighted by the probability of satisfying all enabled limits.')
        bo_layout.addWidget(self.constrained_ei, 1, 1)
        bo_layout.addWidget(self.bo_exploration_label, 2, 0, 1, 2)
        bo_layout.addWidget(self.bo_exploration, 3, 0, 1, 2)
        bo_layout.addWidget(self.bo_kappa_label, 2, 0, 1, 2)
        bo_layout.addWidget(self.bo_kappa, 3, 0, 1, 2)
        self.advanced_button = QToolButton(self.algorithm_settings)
        self.advanced_button.setObjectName('optAdvanced')
        self.advanced_button.setText('Advanced')
        self.advanced_button.setCheckable(True)
        self.advanced_button.setArrowType(Qt.RightArrow)
        self.advanced_button.setToolButtonStyle(Qt.ToolButtonTextBesideIcon)
        self.advanced_button.setFixedHeight(26)
        self.bo_advanced = QWidget(self.algorithm_settings)
        self.bo_advanced.setObjectName('optBoAdvanced')
        advanced_layout = QHBoxLayout(self.bo_advanced)
        advanced_layout.setContentsMargins(0, 0, 0, 0)
        seed_label = QLabel('Random seed', self.bo_advanced)
        seed_label.setProperty('role', 'caption')
        self.bo_seed = QSpinBox(self.bo_advanced)
        self.bo_seed.setRange(0, 2147483647)
        self.bo_seed.setFixedHeight(32)
        self.bo_seed.setValue(OptimizationConfig.__dataclass_fields__['bo_random_seed'].default)
        self.bo_seed.setToolTip('Controls repeatable initial and candidate sampling.')
        advanced_layout.addWidget(seed_label)
        advanced_layout.addWidget(self.bo_seed)
        self.charge_settings = QWidget(self.options_panel)
        self.charge_settings.setObjectName('optChargeSettings')
        charge_layout = QGridLayout(self.charge_settings)
        charge_layout.setContentsMargins(0, 0, 0, 0)
        charge_layout.setHorizontalSpacing(14)
        charge_monitor_label = QLabel('Charge monitor', self.charge_settings)
        charge_monitor_label.setProperty('role', 'caption')
        self.ict1_enabled = QCheckBox('ICT1', self.charge_settings)
        self.ict1_enabled.setFixedHeight(32)
        self.ict2_enabled = QCheckBox('ICT2', self.charge_settings)
        self.ict2_enabled.setFixedHeight(32)
        self.ict1_limit = ChargeLimitControl(parent=self.charge_settings)
        self.ict2_limit = ChargeLimitControl(ICT2_ELEMENT_ID, self.charge_settings)
        limit_label = QLabel('Charge limit', self.charge_settings)
        limit_label.setProperty('role', 'caption')
        charge_layout.addWidget(charge_monitor_label, 0, 0)
        charge_layout.addWidget(self.ict1_enabled, 1, 0)
        charge_layout.addWidget(limit_label, 0, 1)
        charge_layout.addWidget(self.ict1_limit, 1, 1)
        charge_layout.addWidget(self.ict2_enabled, 2, 0)
        charge_layout.addWidget(self.ict2_limit, 2, 1)
        charge_layout.setColumnStretch(1, 1)
        algorithm_layout.addWidget(self.rcds_settings)
        algorithm_layout.addWidget(self.bo_settings)
        algorithm_layout.addWidget(self.advanced_button, alignment=Qt.AlignLeft)
        algorithm_layout.addWidget(self.bo_advanced)
        setup_layout.addWidget(self.algorithm_settings)
        self.measurement_note = QLabel(self)
        self.measurement_note.setProperty('role', 'caption')
        self.measurement_note.setWordWrap(True)

        run_card = QFrame(self)
        run_card.setObjectName('optRun')
        run_layout = QVBoxLayout(run_card)
        run_layout.setContentsMargins(12, 9, 12, 10)
        run_layout.setSpacing(8)
        buttons = QHBoxLayout()
        buttons.setSpacing(8)
        self.start_button = QPushButton('Start Optimization', self)
        self.start_button.setObjectName('optStart')
        self.stop_button = QPushButton('Stop and Restore', self)
        self.apply_button = QPushButton('Apply Best', self)
        self.apply_selected_button = QPushButton('Apply Selected', self)
        self.apply_selected_button.setToolTip('Apply the currents from a completed, valid scan in this run.')
        self.restore_button = QPushButton('Restore Initial', self)
        self.pause_button = QPushButton('Pause and Restore', self)
        self.pause_button.hide()
        self.stop_button.setObjectName('optStop')
        for button in (self.start_button, self.stop_button, self.pause_button):
            buttons.addWidget(button)
        buttons.addStretch()
        for button in (self.apply_button, self.apply_selected_button, self.restore_button):
            buttons.addWidget(button)
        self.status = QLabel('Ready. The run restores initial currents. Apply Best requires a verified improvement.', self)
        self.status.setWordWrap(True)
        self.status.setObjectName('optStatus')
        self.status.setTextInteractionFlags(Qt.TextSelectableByMouse)
        run_layout.addWidget(self.status)
        self.progress_bar = QProgressBar(self)
        self.progress_bar.setRange(0, self.count.value())
        self.progress_bar.setValue(0)
        self.progress_bar.setFormat('0 / %m scans')
        run_layout.addWidget(self.progress_bar)
        run_layout.addLayout(buttons)
        outer_layout.addWidget(run_card)

        self._active_tab = 0
        self.tabs = QTabWidget(workspace)
        self.tabs.setObjectName('optModes')
        self.tabs.setMinimumWidth(350)
        self.tabs.setElideMode(Qt.ElideNone)
        self.tabs.setUsesScrollButtons(True)
        workspace.setStretchFactor(0, 0)
        workspace.setStretchFactor(1, 1)
        workspace.setSizes([440, 730])
        conventional = QWidget()
        results_layout = QVBoxLayout(conventional)
        results_layout.setContentsMargins(12, 12, 12, 12)
        results_layout.setSpacing(8)
        heading = QLabel('Normalized emittance (mm·mrad)', conventional)
        heading.setProperty('role', 'cardTitle')
        results_layout.addWidget(heading)
        metrics = QGridLayout()
        metrics.setVerticalSpacing(3)
        self.baseline_value = QLabel('—')
        self.candidate_value = QLabel('—')
        self.verification_value = QLabel('—')
        for column, (title, value) in enumerate((
                ('Baseline', self.baseline_value), ('Best candidate', self.candidate_value),
                ('Verification', self.verification_value))):
            caption = QLabel(title)
            caption.setProperty('role', 'caption')
            caption.setWordWrap(True)
            value.setProperty('role', 'metric')
            value.setWordWrap(True)
            value.setTextInteractionFlags(Qt.TextSelectableByMouse)
            metrics.addWidget(caption, 0, column)
            metrics.addWidget(value, 1, column, Qt.AlignTop)
            metrics.setColumnStretch(column, 1)
        results_layout.addLayout(metrics)
        self.results = QLabel(conventional)
        self.results.setProperty('role', 'caption')
        self.results.hide()
        self.results.setWordWrap(True)
        self.results.setTextInteractionFlags(Qt.TextSelectableByMouse)
        results_layout.addWidget(self.results)

        splitter = QSplitter(Qt.Vertical, self)
        splitter.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Ignored)
        splitter.setMinimumHeight(250)
        splitter.setChildrenCollapsible(False)
        splitter.setHandleWidth(7)
        self.figure = Figure(figsize=(7, 3), tight_layout=True)
        self.canvas = FigureCanvasQTAgg(self.figure)
        self.canvas.setMinimumHeight(140)
        self.axes = self.figure.add_subplot(111)
        self.charge_axes = None
        self.style_plot()
        self.draw_empty_plot()
        splitter.addWidget(self.canvas)
        self.table = QTableWidget(0, 6, self)
        self.table.setMinimumHeight(110)
        self.table.setHorizontalHeaderLabels(['Scan / Stage', 'Currents (A)', 'εnx', 'εny', 'Status', 'Archive'])
        self.table.setEditTriggers(QAbstractItemView.NoEditTriggers)
        self.table.setSelectionBehavior(QAbstractItemView.SelectRows)
        self.table.setSelectionMode(QAbstractItemView.SingleSelection)
        self.table.setAlternatingRowColors(True)
        self.table.setWordWrap(False)
        self.table.verticalHeader().hide()
        self.table.verticalHeader().setDefaultSectionSize(30)
        self.table.horizontalHeader().setSectionResizeMode(QHeaderView.Interactive)
        self.table.horizontalHeader().setDefaultSectionSize(104)
        self.table.horizontalHeader().setStretchLastSection(True)
        for column, width in enumerate((110, 164, 64, 64, 112)):
            self.table.setColumnWidth(column, width)
        self.table.setToolTip('Select a row to apply its currents. Double-click for fit diagnostics.')
        history = QWidget()
        history_layout = QVBoxLayout(history)
        history_layout.setContentsMargins(0, 4, 0, 0)
        history_heading = QHBoxLayout()
        history_title = QLabel('Scan history')
        history_title.setProperty('role', 'cardTitle')
        history_heading.addWidget(history_title)
        hint = QLabel('Double-click for diagnostics')
        hint.setProperty('role', 'caption')
        hint.setAlignment(Qt.AlignRight | Qt.AlignVCenter)
        history_heading.addWidget(hint, 1)
        history_layout.addLayout(history_heading)
        history_layout.addWidget(self.table)
        splitter.addWidget(history)
        splitter.setStretchFactor(0, 3)
        splitter.setStretchFactor(1, 2)
        splitter.setSizes([320, 240])
        results_layout.addWidget(splitter, 1)
        self.start_button.clicked.connect(self.start)
        self.stop_button.clicked.connect(self.stop)
        self.apply_button.clicked.connect(lambda: self.manual('best'))
        self.apply_selected_button.clicked.connect(lambda: self.manual('selected'))
        self.table.itemSelectionChanged.connect(self.update_selection_button)
        self.restore_button.clicked.connect(lambda: self.manual('initial'))
        self.open_run_button.clicked.connect(self.open_run_archive)
        self.table.cellDoubleClicked.connect(self.open_current_diagnostics)
        for edit in (self.other_limit,):
            edit.textChanged.connect(self.settings_changed)
        self.other_limit_enabled.toggled.connect(self.other_limit_toggled)
        self.algorithm.currentIndexChanged.connect(self.algorithm_changed)
        self.plane.currentIndexChanged.connect(self.settings_changed)
        self.variables.itemChanged.connect(self.settings_changed)
        self.count.valueChanged.connect(self.settings_changed)
        self.minutes.valueChanged.connect(self.settings_changed)
        self.solenoid_settle.valueChanged.connect(self.settings_changed)
        self.rcds_step.valueChanged.connect(self.settings_changed)
        self.rcds_noise.valueChanged.connect(self.settings_changed)
        self.bo_initial_samples.valueChanged.connect(self.bo_initial_samples_changed)
        self.bo_exploration.valueChanged.connect(self.settings_changed)
        self.bo_seed.valueChanged.connect(self.settings_changed)
        self.bo_acquisition.currentIndexChanged.connect(self.bo_acquisition_changed)
        for enabled, limit in ((self.ict1_enabled, self.ict1_limit), (self.ict2_enabled, self.ict2_limit)):
            limit.setEnabled(enabled.isChecked())
            enabled.toggled.connect(limit.setEnabled)
            enabled.toggled.connect(self.charge_settings_changed)
            limit.changed.connect(self.charge_settings_changed)
        self.bo_kappa.valueChanged.connect(self.settings_changed)
        self.advanced_button.toggled.connect(self.advanced_changed)
        self._bo_initial_samples_custom = False
        for widget in host.findChildren(QWidget):
            if self.isAncestorOf(widget):
                continue
            if isinstance(widget, QLineEdit):
                widget.textChanged.connect(self.measurement_changed)
            elif isinstance(widget, QComboBox):
                widget.currentIndexChanged.connect(self.measurement_changed)
            elif isinstance(widget, QAbstractButton) and widget.isCheckable():
                widget.toggled.connect(self.measurement_changed)
        from .infobax_page import InfoBAXPage
        from .multipoint_page import MultipointPage
        self.tabs.addTab(conventional, "Conventional")
        self.tabs.setTabToolTip(0, "RCDS and BO with optional constraints")
        self.infobax_page = InfoBAXPage(self)
        self.tabs.addTab(self.infobax_page, "InfoBAX")
        self.multipoint_page = MultipointPage(self)
        self.tabs.addTab(self.multipoint_page, "Continuous BAX")
        for page in (self.infobax_page, self.multipoint_page):
            setup_layout.addWidget(page.controls)
            page.controls.hide()
        setup_layout.addWidget(self.budget_note)
        setup_layout.addWidget(self.measurement_note)
        setup_layout.addStretch()
        for button in self.findChildren(QPushButton):
            button.setAutoDefault(False)
        for field in self.scroll_content.findChildren((QComboBox, QSpinBox, QDoubleSpinBox)):
            field.installEventFilter(self)
        self.style_placeholders()
        self.pause_button.clicked.connect(lambda: self.tabs.currentWidget().stop(pause=True))
        self.tabs.currentChanged.connect(self.optimization_tab_changed)
        self.update_search_options()
        self.refresh_note()
        self.update_algorithm_settings()
        self.update_budget_note()
        self.update_buttons()

    def toggle_setup(self, hidden):
        self.scroll_area.setVisible(not hidden)
        self.setup_button.setText('Show setup' if hidden else 'Hide setup')

    def eventFilter(self, obj, event):
        # A wheel gesture in the settings column should scroll, never edit a setpoint.
        if event.type() == QEvent.Wheel and isinstance(obj, (QComboBox, QSpinBox, QDoubleSpinBox)):
            event.ignore()
            return True
        return super().eventFilter(obj, event)

    def apply_theme(self):
        palette = self.host._palette()
        self.theme_button.setText(self.host.theme_toggle_button.text())
        self.theme_button.setToolTip(self.host.theme_toggle_button.toolTip())
        icons = (Path(__file__).resolve().parent / 'icons').as_posix()
        accent = palette['metric_active_fg']
        warning = palette['metric_warning_fg']
        self.setStyleSheet(f"""
            QDialog#emitOptimization, QDialog#emitOptimization QDialog {{
                background: {palette['window_bg']}; color: {palette['window_fg']};
            }}
            QDialog#emitOptimization QLabel {{
                background: transparent; color: {palette['window_fg']}; font-weight: normal;
            }}
            QDialog#emitOptimization QLabel[role="caption"] {{ color: {palette['muted_fg']}; }}
            QDialog#emitOptimization QLabel#optViolations {{ color: {warning}; font-weight: bold; }}
            QDialog#emitOptimization QLabel#optTitle {{ font-size: 21px; font-weight: bold; }}
            QDialog#emitOptimization QWidget#runtimeContext QLabel[role="field"] {{
                color: {palette['muted_fg']}; font-weight: 600;
            }}
            QDialog#emitOptimization QLabel#optStatus {{
                border-left: 4px solid {palette['status_item_idle_bar']}; padding-left: 9px; font-weight: 600;
            }}
            QDialog#emitOptimization QLabel[role="metric"] {{
                color: {palette['metric_idle_fg']}; font-size: 14px; font-weight: bold;
            }}
            QDialog#emitOptimization QLabel[role="cardTitle"] {{
                color: {palette['summary_title_fg']}; font-size: 15px; font-weight: bold;
            }}
            QDialog#emitOptimization QPushButton {{
                min-height: 22px; max-height: 22px; padding: 3px 10px; border-radius: 9px;
            }}
            QDialog#emitOptimization QPushButton#optStart:enabled {{
                background: {accent}; color: {palette['window_bg']}; border-color: {accent};
            }}
            QDialog#emitOptimization QPushButton#optStop:enabled {{
                color: {warning}; border-color: {warning};
            }}
            QDialog#emitOptimization QToolButton#optAdvanced {{
                background: transparent; color: {accent}; border: none; font-size: 12px;
            }}
            QDialog#emitOptimization QFrame#optRun, QWidget#optScrollContent {{
                background: {palette['panel_bg']}; border: 1px solid {palette['panel_border']};
                border-radius: 12px;
            }}
            QDialog#emitOptimization QSplitter::handle {{ background: {palette['window_bg']}; }}
            QDialog#emitOptimization QSplitter::handle:vertical {{ background: {palette['panel_border']}; }}
            QDialog#emitOptimization QSplitter::handle:hover {{ background: {palette['input_border']}; }}
            QTabWidget#optModes::pane {{ background: {palette['panel_bg']}; border: none; }}
            /* Qt measures tabs with the tab bar's font. Match the tab label font. */
            QTabWidget#optModes QTabBar {{ font-size: 12px; font-weight: 700; }}
            QTabWidget#optModes QTabBar::tab {{ min-width: 0; padding: 8px 9px; margin-right: 3px; }}
            QTabWidget#optModes QTabBar::tab:selected {{
                color: {accent}; border-top: 2px solid {accent}; background: {palette['panel_bg']};
            }}
            QWidget#optScrollContent .QWidget, QTabWidget#optModes .QWidget,
            QWidget#optScrollContent QStackedWidget, QTabWidget#optModes QStackedWidget,
            QTabWidget#optModes QSplitter, QTabWidget#optModes QScrollArea {{
                background-color: transparent;
            }}
            QDialog#emitOptimization QTableWidget, QDialog#emitOptimization QAbstractItemView,
            QDialog#emitOptimization QComboBox, QDialog#emitOptimization QLineEdit,
            QDialog#emitOptimization QAbstractSpinBox {{
                background: {palette['input_bg']}; color: {palette['input_fg']}; font-size: 13px;
                selection-background-color: {palette['input_border']}; selection-color: {palette['window_fg']};
            }}
            QDialog#emitOptimization QAbstractSpinBox {{
                border: 1px solid {palette['input_border']}; border-radius: 8px;
                min-height: 22px; padding: 3px 6px;
            }}
            QDialog#emitOptimization QAbstractSpinBox::up-button,
            QDialog#emitOptimization QAbstractSpinBox::down-button {{
                width: 20px; border: none; background: transparent;
            }}
            QDialog#emitOptimization QAbstractSpinBox::up-button:hover,
            QDialog#emitOptimization QAbstractSpinBox::down-button:hover {{
                background: {palette['button_hover_bg']};
            }}
            QDialog#emitOptimization QAbstractSpinBox::up-arrow {{
                image: url("{icons}/step-up.svg"); width: 10px; height: 7px;
            }}
            QDialog#emitOptimization QAbstractSpinBox::down-arrow,
            QDialog#emitOptimization QComboBox::down-arrow {{
                image: url("{icons}/step-down.svg"); width: 10px; height: 7px;
            }}
            QDialog#emitOptimization QCheckBox[role="limit"] {{
                spacing: 4px; font-weight: normal;
            }}
            QDialog#emitOptimization QCheckBox[role="limit"]::indicator {{
                width: 12px; height: 12px; border-radius: 4px;
            }}
            QDialog#emitOptimization QAbstractSpinBox:focus, QDialog#emitOptimization QComboBox:focus,
            QDialog#emitOptimization QLineEdit:focus {{ border-color: {accent}; }}
            QDialog#emitOptimization QAbstractSpinBox:disabled, QDialog#emitOptimization QComboBox:disabled,
            QDialog#emitOptimization QLineEdit:disabled, QDialog#emitOptimization QCheckBox:disabled {{
                color: {palette['button_disabled_fg']};
            }}
            QDialog#emitOptimization QTableWidget {{ font-size: 12px; }}
            QDialog#emitOptimization QTableWidget::item {{ padding: 2px 4px; }}
            QDialog#emitOptimization QTableWidget::item:disabled {{ color: {palette['muted_fg']}; }}
            QTableWidget#optVariables::indicator {{
                width: 16px; height: 16px; margin-left: 7px;
                border: 1px solid {palette['panel_border']}; border-radius: 8px;
                background: {palette['input_bg']};
            }}
            QTableWidget#optVariables::indicator:checked {{
                background: {accent}; border: 2px solid {palette['window_fg']};
            }}
            QTableWidget#optVariables::indicator:disabled {{
                background: {palette['button_disabled_bg']};
            }}
            QTableWidget#optVariables::indicator:checked:disabled {{
                background: {palette['button_disabled_fg']}; border-color: {palette['panel_border']};
            }}
            QDialog#emitOptimization QHeaderView::section {{ padding: 5px 3px; font-size: 11px; }}
            QDialog#emitOptimization QProgressBar {{
                min-height: 18px; max-height: 18px; font-size: 12px; border-radius: 6px;
            }}
            QDialog#emitOptimization QProgressBar::chunk {{
                background: {palette['input_border']}; border-radius: 5px;
            }}
            QDialog#emitOptimization QScrollBar:horizontal {{
                background: {palette['panel_bg']}; height: 10px; margin: 0;
            }}
            QDialog#emitOptimization QScrollBar::handle:horizontal {{
                background: {palette['plot_spine']}; min-width: 26px; border-radius: 5px;
            }}
            QDialog#emitOptimization QScrollBar::add-line:horizontal,
            QDialog#emitOptimization QScrollBar::sub-line:horizontal {{ width: 0; }}
            QDialog#emitOptimization QScrollBar:vertical {{
                background: {palette['panel_bg']}; width: 10px; margin: 0;
            }}
            QDialog#emitOptimization QScrollBar::handle:vertical {{
                background: {palette['plot_spine']}; min-height: 26px; border-radius: 5px;
            }}
            QDialog#emitOptimization QScrollBar::add-line:vertical,
            QDialog#emitOptimization QScrollBar::sub-line:vertical {{ height: 0; }}
            QDialog#emitOptimization QScrollBar::add-page:horizontal,
            QDialog#emitOptimization QScrollBar::sub-page:horizontal,
            QDialog#emitOptimization QScrollBar::add-page:vertical,
            QDialog#emitOptimization QScrollBar::sub-page:vertical {{ background: none; }}
        """)
        if hasattr(self, 'infobax_page'):
            self.style_placeholders()
            self.style_plot()
            self.canvas.draw_idle()
            self.infobax_page.style_plot()
            self.infobax_page.canvas.draw_idle()

    def style_placeholders(self):
        palette = self.host._palette()
        for edit in self.scroll_content.findChildren(QLineEdit):
            colors = edit.palette()
            colors.setColor(QPalette.PlaceholderText, QColor(palette['muted_fg']))
            edit.setPalette(colors)

    def info_active(self):
        return hasattr(self, "tabs") and self.tabs.currentIndex() == 1

    def multipoint_active(self):
        return hasattr(self, "tabs") and self.tabs.currentIndex() == 2

    def update_search_options(self):
        while self.options_grid.count():
            self.options_grid.takeAt(0)
        conventional = not (self.info_active() or self.multipoint_active())
        self.algorithm_settings.setVisible(conventional)
        self.infobax_page.controls.setVisible(self.info_active())
        self.multipoint_page.controls.setVisible(self.multipoint_active())
        self.setup_heading.setText(('Search settings', 'InfoBAX settings', 'Continuous BAX settings')[self.tabs.currentIndex()])
        self.open_run_button.setToolTip('Review an optimization.json archive.' if conventional
                                       else 'Load an archived run for the selected mode.')
        conventional_only = (self.algorithm, self.count)
        visible = []
        for label, control in self._option_fields:
            show = conventional or control not in conventional_only
            if self.multipoint_active() and control is self.plane:
                show = False
            label.setVisible(show)
            control.setVisible(show)
            if show:
                visible.append((label, control))
        for index, (label, control) in enumerate(visible):
            row, column = divmod(index, 2)
            self.options_grid.addWidget(label, row * 2, column, alignment=Qt.AlignBottom)
            self.options_grid.addWidget(control, row * 2 + 1, column, alignment=Qt.AlignTop)
        charge_row = 2 * ((len(visible) + 1) // 2)
        for widget in (self.other_limit, self.other_limit_enabled):
            widget.setVisible(conventional)
        if conventional:
            self.options_grid.addWidget(self.other_limit_enabled, charge_row - 2, 1)
            self.options_grid.addWidget(self.other_limit, charge_row - 1, 1)
            self.options_grid.addWidget(self.charge_settings, charge_row, 0, 1, 2)

    def optimization_tab_changed(self, index):
        if (self.busy() or self.fault) and index != self._active_tab:
            blocked=self.tabs.blockSignals(True)
            self.tabs.setCurrentIndex(self._active_tab)
            self.tabs.blockSignals(blocked)
            return
        self._active_tab = index
        self.apply_selected_button.setVisible(index == 0)
        self.setup_button.setChecked(False)
        self.scroll_area.verticalScrollBar().setValue(0)
        self.update_search_options()
        self.update_algorithm_settings()
        # Recalculate the shared controls before the scroll area sizes the new tab.
        self.options_grid.activate()
        self.settings.layout().activate()
        self.budget_note.setVisible(index == 0)
        self.pause_button.setVisible(index in (1, 2))
        if index == 2:
            self.multipoint_page.refresh_note()
            self.multipoint_page.render()
            if self.multipoint_page.state() is None:
                self.status.setText("Continuous BAX ready. Select solenoids and configure the main-window measurement.")
                self.progress_bar.setRange(0, 1); self.progress_bar.setValue(0)
                self.progress_bar.setFormat("0 point attempts")
        elif index == 1:
            self.infobax_page.refresh_note()
            self.infobax_page.render()
            if self.infobax_page.state() is None:
                self.status.setText("InfoBAX ready. Select solenoids and configure the main-window measurement.")
                self.progress_bar.setRange(0,1);self.progress_bar.setValue(0)
                self.progress_bar.setFormat("0 point observations")
        else:
            self.refresh_note()
            self.progress_bar.setRange(0,self.count.value())
            self.progress_bar.setValue(len(self.session.records) if self.session else 0)
            self.progress_bar.setFormat("%v / %m scans")
            if self.session:
                self.show_results()
                self.status.setText(self.session_status())
            else:
                self.status.setText("Ready. Start a conventional optimization run.")
        self.update_buttons()

    def busy(self):
        return bool((hasattr(self, "multipoint_page") and self.multipoint_page.busy()) or
                    (hasattr(self, "infobax_page") and self.infobax_page.busy()) or (self.worker is not None and self.worker.isRunning()) or
                    (self.reader is not None and self.reader.isRunning()))

    def settings_changed(self, *_args):
        if not self._bo_initial_samples_custom:
            default = max(3, 2 * len(self.selected_names()) + 1)
            blocked = self.bo_initial_samples.blockSignals(True)
            self.bo_initial_samples.setValue(default)
            self.bo_initial_samples.blockSignals(blocked)
        self.update_budget_note()
        self.invalidate_conventional_result()
        if hasattr(self, "infobax_page"):
            self.infobax_page.settings_changed()
        self.update_buttons()

    def invalidate_conventional_result(self):
        if self.session and (self.session.confirmed or self.session.selection_available) and not self.busy():
            self.session.confirmed = False
            self.session.selection_available = False
            self.status.setText('Settings changed. Run optimization again before applying a point. Restore Initial remains available.')

    def charge_settings_changed(self, *_args):
        self.update_bo_acquisition_settings()
        self.invalidate_conventional_result()
        self.update_buttons()

    def algorithm_changed(self, *_args):
        self.update_algorithm_settings()
        self.settings_changed()

    def other_limit_toggled(self, enabled):
        self.other_limit.setEnabled(enabled)
        self.other_limit.setPlaceholderText(
            'Required' if enabled else 'Not limited')
        self.update_bo_acquisition_settings()
        self.settings_changed()

    def update_algorithm_settings(self):
        is_bo = self.algorithm.currentData() == 'bo'
        show_charge = is_bo and not (self.info_active() or self.multipoint_active())
        self.rcds_settings.setVisible(not is_bo)
        self.bo_settings.setVisible(is_bo)
        self.charge_settings.setVisible(show_charge)
        self.advanced_button.setVisible(is_bo)
        self.bo_advanced.setVisible(is_bo and self.advanced_button.isChecked())
        self.update_bo_acquisition_settings()
        if show_charge:
            QTimer.singleShot(0, self.reveal_bo_constraints)

    def reveal_bo_constraints(self):
        if self.charge_settings.isVisible():
            self.scroll_area.ensureWidgetVisible(self.other_limit_enabled, 0, 24)
            self.scroll_area.ensureWidgetVisible(self.charge_settings, 0, 8)

    def bo_acquisition_changed(self, *_args):
        self.update_bo_acquisition_settings()
        self.settings_changed()

    def bo_has_constraints(self):
        return self.algorithm.currentData() == 'bo' and any(
            field.isChecked() for field in (self.other_limit_enabled, self.ict1_enabled, self.ict2_enabled)
        )

    def update_bo_acquisition_settings(self):
        is_bo = self.algorithm.currentData() == 'bo'
        constrained = self.bo_has_constraints()
        use_lcb = is_bo and not constrained and self.bo_acquisition.currentData() == 'lcb'
        self.bo_acquisition_label.setVisible(is_bo)
        self.bo_acquisition.setVisible(is_bo and not constrained)
        self.constrained_ei.setVisible(constrained)
        show_exploration = is_bo and not use_lcb
        self.bo_exploration_label.setVisible(show_exploration)
        self.bo_exploration.setVisible(show_exploration)
        self.bo_kappa_label.setVisible(use_lcb)
        self.bo_kappa.setVisible(use_lcb)

    def advanced_changed(self, checked):
        self.advanced_button.setArrowType(Qt.DownArrow if checked else Qt.RightArrow)
        self.bo_advanced.setVisible(bool(checked) and self.algorithm.currentData() == 'bo')

    def bo_initial_samples_changed(self, *_args):
        self._bo_initial_samples_custom = True
        self.settings_changed()

    @staticmethod
    def format_currents(values):
        return ' · '.join(f'{name}={value:.5g}' for name, value in values.items())

    def selected_names(self):
        return [name for name, row in self.variable_rows.items()
                if self.variables.item(row, 0).checkState() == Qt.Checked
                and self.variables.item(row, 0).flags() & Qt.ItemIsEnabled]

    def selected_variables(self):
        variables = []
        for name in self.selected_names():
            row = self.variable_rows[name]
            try:
                low, high = (float(self.variables.item(row, column).text()) for column in (3, 4))
            except ValueError as exc:
                raise ValueError(f'{name}: enter both current bounds in A.') from exc
            variable = OptimizationVariable(name, low, high)
            variable.validate()
            variables.append(variable)
        return tuple(variables)

    def update_budget_note(self):
        other = 'y' if self.plane.currentData() == 'x' else 'x'
        self.other_limit_enabled.setText(f'Limit εn{other} (mm·mrad)')
        if not self.session and not self.info_active() and not self.multipoint_active():
            self.progress_bar.setMaximum(self.count.value())
        n = len(self.selected_names())
        algorithm = self.algorithm.currentData()
        baseline, verify = reference_scan_counts(algorithm)
        search = max(0, self.count.value() - baseline - verify)
        maximum = search + 1
        self.bo_initial_samples.setToolTip(
            f'Includes the baseline. Maximum for this budget is {maximum}.')
        bo_note = (f' · {self.bo_initial_samples.value()} initial samples'
                   if algorithm == 'bo' else '')
        invalid_note = (' Initial samples exceed the search budget.'
                        if algorithm == 'bo' and self.bo_initial_samples.value() > maximum else '')
        algorithm_name = 'Bayesian Optimization' if algorithm == 'bo' else 'RCDS'
        self.budget_note.setText(f'{n} selected · {algorithm_name}{bo_note} · '
                                f'{baseline} baseline + {search} search scans + {verify} verification.'
                                + invalid_note
                                + (' More variables usually need more scans.' if n > 1 else ''))

    def display_initial(self, values):
        blocked = self.variables.blockSignals(True)
        try:
            for name, value in values.items():
                self.variables.item(self.variable_rows[name], 2).setText(f'{value:.6g}')
        finally:
            self.variables.blockSignals(blocked)

    def read_currents(self):
        if self.busy() or self.fault or self.host.machine_type != 'real':
            return
        names = self.selected_names()
        if not names:
            return
        self.invalidate_conventional_result()
        self.reader = CurrentReadWorker(self.host.app_context, names, self)
        self.reader.completed.connect(self.currents_read)
        self.reader.failed.connect(self.status.setText)
        self.reader.finished.connect(self.read_finished)
        self.status.setText('Reading selected setpoints…')
        self.reader.start()
        self.update_buttons()

    def currents_read(self, values):
        self.display_initial(values)
        self.status.setText('Setpoints read. Run start captures initial currents again; enter bounds for every selected row.')

    def read_finished(self):
        self.reader.wait()
        self.update_buttons()
        if self.close_pending:
            self.close()

    def measurement_changed(self, *_args):
        if not self.busy() and not self.fault:
            self.refresh_note()
            self.settings_changed()

    def refresh_note(self):
        if self.busy() or self.fault:
            return
        quad, screen = self.host.comboBox.currentText(), self.host.comboBox_4.currentText()
        strategy = self.host.scan_strategy_combo.currentText()
        self.setWindowTitle(f'Emittance Optimization · HALF · {quad} → {screen}')
        self.context_label.setText(f'{quad} → {screen}   ·   {strategy}   ·   Local fit   ·   {self.host._beam_width_method()}')
        self.energy.setText(self.host.lineEdit_2.text())
        if self.info_active():
            self.infobax_page.refresh_note()
            return
        if self.multipoint_active():
            self.multipoint_page.refresh_note()
            return
        self.measurement_note.setText(
            'Scan mode, sampling, energy, ROI and background are fixed at start. '
            'Select solenoids upstream of the scan quadrupole.')

    def style_plot(self):
        palette = self.host._palette()
        _style_emittance_plot(self.axes, self.charge_axes, palette)

    def draw_empty_plot(self):
        self.axes.text(
            0.5, 0.5, 'Waiting for the first valid scan',
            ha='center', va='center', transform=self.axes.transAxes,
            color=self.host._palette()['muted_fg'], fontsize=10,
        )
        self.axes.set_xticks([])
        self.axes.set_yticks([])

    def selected_index(self):
        rows = self.table.selectionModel().selectedRows()
        return rows[0].data(Qt.UserRole) if len(rows) == 1 else None

    def update_selection_button(self):
        enabled = False
        if (self.session and self.tabs.currentIndex() == 0 and not self.busy() and not self.fault
                and self.host.machine_type == 'real' and self.session.selection_available
                and getattr(self.session.device, 'context', None) is self.host.app_context):
            try:
                self.session.selected_record(self.selected_index())
                enabled = True
            except ValueError:
                pass
        self.apply_selected_button.setEnabled(enabled)

    def update_buttons(self):
        busy = self.busy()
        self.update_selection_button()
        if hasattr(self, "tabs"):
            self.tabs.tabBar().setEnabled(not busy and not self.fault)
        if self.multipoint_active():
            return self.multipoint_page.update_buttons()
        if self.info_active():
            page = self.infobax_page
            state = page.state()
            self.settings.setEnabled(not busy and not self.fault)
            page.model.setEnabled(not busy and not self.fault)
            page.active.setEnabled(not busy and not self.fault)
            page.current_candidate_count.setEnabled(not busy and not self.fault)
            page.initial_points_per_end.setEnabled(not busy and not self.fault)
            page.raw_frame_policy.setEnabled(not busy and not self.fault and not page.read_only and
                (not state or state['status'] not in {'paused', 'recovery_required', 'restore_failed'}))
            page.ict1_enabled.setEnabled(not busy and not self.fault and not page.read_only)
            page.ict1_limit.setEnabled(page.ict1_enabled.isEnabled() and page.ict1_enabled.isChecked())
            page.ict2_enabled.setEnabled(page.ict1_enabled.isEnabled() and page.ict1_enabled.isChecked())
            page.ict2_limit.setEnabled(page.ict2_enabled.isEnabled() and page.ict2_enabled.isChecked())
            recovery_needed=bool(state and state.get("restoration_status") in {"failed","pending"})
            runnable = not busy and not self.fault and self.host.machine_type == "real" and not page.read_only and not recovery_needed
            page.clear_button.setEnabled(not busy and not self.fault)
            self.start_button.setEnabled(runnable)
            self.start_button.setText("Continue InfoBAX" if state and state["status"] == "paused" else "Start InfoBAX")
            self.stop_button.setEnabled(bool(page.busy() and page.worker.action == "run"))
            self.pause_button.setEnabled(self.stop_button.isEnabled())
            self.apply_button.setEnabled(bool(not busy and not self.fault and page.workflow and page.workflow.confirmed
                                              and page.workflow.restoration_status == "succeeded"))
            self.restore_button.setEnabled(bool(not busy and state and state.get("initial") and not page.read_only))
            self.open_run_button.setEnabled(not busy and not self.fault)
            self.read_button.setEnabled(not busy and not self.fault and self.host.machine_type == "real")
            if self.host.machine_type != 'real' and not state:
                self.status.setText('Unavailable in VM: solenoid current channels are not configured.')
            return
        self.start_button.setText("Start Optimization")
        self.settings.setEnabled(not busy and not self.fault)
        self.algorithm_settings.setEnabled(not busy and not self.fault)
        self.start_button.setEnabled(not busy and not self.fault and self.host.machine_type == 'real')
        self.stop_button.setEnabled(bool(self.worker and self.worker.isRunning() and self.worker.action is None))
        self.read_button.setEnabled(not busy and not self.fault and self.host.machine_type == 'real' and bool(self.selected_names()))
        self.apply_button.setEnabled(not busy and not self.fault and bool(self.session and self.session.confirmed))
        self.restore_button.setEnabled(not busy and bool(self.session and self.session.initial is not None))
        self.open_run_button.setEnabled(not busy)
        if self.host.machine_type != 'real' and not self.session:
            self.status.setText('Unavailable in VM: solenoid current channels are not configured.')

    def error(self, text):
        self.setup_button.setChecked(False)
        self.status.setText(str(text))
        QMessageBox.warning(self, 'Emittance Optimization', str(text))

    def check_idle(self):
        host = self.host
        matching = getattr(host, 'matching_workspace', None)
        if host._scan_is_running() or host._twiss_is_running() or (
            matching and matching.worker and matching.worker.isRunning()
        ):
            raise ValueError('Finish the current scan, Twiss calculation, or matching task first.')

    def lock_host(self):
        if self.locked_widgets:
            return
        host = self.host
        host._optimization_locked = True
        for timer in host.findChildren(QTimer):
            if timer not in self.findChildren(QTimer) and timer.isActive():
                self.stopped_timers.append((timer, timer.interval()))
                timer.stop()
        for widget in host.findChildren(QWidget):
            if not isinstance(widget, (QAbstractButton, QLineEdit, QComboBox, QSpinBox, QDoubleSpinBox)):
                continue
            if self.isAncestorOf(widget) or widget is host.optimization_button:
                continue
            self.locked_widgets.append((widget, widget.isEnabled()))
        for widget, _enabled in self.locked_widgets:
            widget.setEnabled(False)
        for table in host.findChildren(QTableWidget):
            if self.isAncestorOf(table):
                continue
            self.locked_tables.append((table, table.editTriggers()))
            table.setEditTriggers(QAbstractItemView.NoEditTriggers)
            for row in range(table.rowCount()):
                for column in range(table.columnCount()):
                    item = table.item(row, column)
                    if item is not None:
                        self.locked_items.append((table, item, item.flags()))
                        blocked = table.blockSignals(True)
                        item.setFlags(item.flags() & ~Qt.ItemIsUserCheckable & ~Qt.ItemIsEditable)
                        table.blockSignals(blocked)

    def unlock_host(self):
        self.host._optimization_locked = False
        for widget, enabled in self.locked_widgets:
            if not sip.isdeleted(widget):
                widget.setEnabled(enabled)
        for table, triggers in self.locked_tables:
            if not sip.isdeleted(table):
                table.setEditTriggers(triggers)
        for table, item, flags in self.locked_items:
            # Scan refreshes can delete cached items while the host is locked.
            if sip.isdeleted(table) or sip.isdeleted(item):
                continue
            blocked = table.blockSignals(True)
            try:
                item.setFlags(flags)
            finally:
                table.blockSignals(blocked)
        for timer, interval in self.stopped_timers:
            if not sip.isdeleted(timer):
                timer.start(interval)
        self.locked_widgets.clear()
        self.locked_tables.clear()
        self.locked_items.clear()
        self.stopped_timers.clear()

    def start(self):
        if self.busy() or self.fault:
            return
        if self.multipoint_active():
            return self.multipoint_page.start()
        if self.info_active():
            return self.infobax_page.start()
        try:
            self.check_idle()
            other_limit = None
            if self.other_limit_enabled.isChecked():
                try:
                    other_limit = float(self.other_limit.text().strip())
                    if not math.isfinite(other_limit) or other_limit <= 0:
                        raise ValueError
                except ValueError:
                    self.other_limit.setFocus()
                    self.other_limit.selectAll()
                    other_plane = 'Y' if self.plane.currentData() == 'x' else 'X'
                    raise ValueError(
                        f'Enter a positive Other-plane limit (mm·mrad) for the {other_plane} plane '
                        'or disable the other-plane constraint before starting optimization.'
                    ) from None
            charges = ()
            if self.algorithm.currentData() == 'bo':
                charges = tuple(limit.constraint() for enabled, limit in (
                    (self.ict1_enabled, self.ict1_limit), (self.ict2_enabled, self.ict2_limit)
                ) if enabled.isChecked())
            config = OptimizationConfig(
                self.selected_variables(), self.plane.currentData(), other_limit,
                self.count.value(), self.minutes.value(), settle_time=self.solenoid_settle.value(),
                algorithm=self.algorithm.currentData(), rcds_initial_step=self.rcds_step.value(),
                rcds_noise=self.rcds_noise.value(),
                bo_initial_samples=self.bo_initial_samples.value(),
                bo_acquisition='ei' if self.bo_has_constraints() else self.bo_acquisition.currentData(),
                bo_exploration=self.bo_exploration.value(), bo_kappa=self.bo_kappa.value(),
                bo_random_seed=self.bo_seed.value(),
                charge_constraint=charges[0] if charges else None,
                additional_charge_constraints=charges[1:])
            config.validate()
            self.paras = self.host.optimization_parameters(config.variables, defer_io=True)
            if charges:
                backend = self.host.app_context.control_backend.name
                ct_context = load_app_context(
                    'ct_monitor', machine_id=self.host.machine_profile.machine.id,
                    control_backend=backend,
                )
                workflow = resolve_ct_monitor_workflow(ct_context.profile)
                monitors = [{
                    'element_id': constraint.element_id,
                    'channel': constraint.channel,
                    'pv': resolve_channel(self.host.app_context, constraint.element_id, constraint.channel),
                    'unit': workflow['measurement_unit'],
                    'scale': float(workflow['scale_to_display_unit'][backend]),
                    'stale_timeout_s': workflow['stale_timeout_s'][backend],
                    'trim_fraction': constraint.trim_fraction,
                } for constraint in config.charge_constraints]
                self.paras.charge_monitor, *additional_monitors = monitors
                if additional_monitors:
                    self.paras.additional_charge_monitors = tuple(additional_monitors)
            root = resolve_app_runtime_paths(Path(__file__).parent, self.host.app_context)['runs_dir']
            run_dir = new_run(root, CONVENTIONAL)
            self.session = OptimizationSession(config, EpicsVariableGroup(self.host.app_context, config),
                                               None, run_dir, metadata=self.paras.scan_metadata,
                                               background=self.paras.background_image,
                                               recover_quad=lambda: self.paras.restore_quad(self.paras.restore_quad.initial_k1))
            self.table.setRowCount(0)
            self._visible_records = []
            self.progress_bar.setRange(0, config.max_measurements)
            self.progress_bar.setValue(0)
            self.show_results()
            if self.charge_axes is not None:
                self.charge_axes.remove()
                self.charge_axes = None
            self.axes.clear()
            self.draw_empty_plot()
            self.style_plot()
            self.refresh_note()
            self.launch()
        except Exception as exc:
            self.error(exc)

    def launch(self, action=None, **selection):
        self.lock_host()
        self.worker_error = None
        self.worker = OptimizationWorker(self.session, self, action=action, **selection)
        self.worker.requested.connect(self.start_measurement)
        self.worker.cancel_scan.connect(self.cancel_measurement)
        self.worker.progress.connect(self.show_progress)
        self.worker.failed.connect(self.worker_failed)
        self.worker.finished.connect(self.finished)
        self.worker.start()
        self.update_buttons()

    def worker_failed(self, message):
        self.worker_error = message
        self.status.setText(message)
        # File errors must not silently enable a potentially unverified application.
        self.session.confirmed = False
        self.session.selection_available = False

    def start_measurement(self, request):
        self.request = request
        try:
            if self.session.cancelled.is_set():
                request['result'] = {'restored': True, 'error': 'Stopped before measurement.'}
                request['done'].set()
                self.request = None
                return
            from .main import scanThread
            paras = deepcopy(self.paras)
            paras.control_lease = getattr(self.session, 'control_lease', None)
            # Capture live scan state only under the outer hardware lease.
            paras.scan_latest_dir = request['path'] / 'latest'
            paras.scan_archive_dir = request['path'] / 'runs'
            # Reuse the ordinary main-window presentation while keeping the
            # optimization scan and its private archive independently owned.
            # The ordinary _on_scan_finished callback is deliberately not
            # connected, so a completed optimization measurement cannot
            # trigger the automatic switch to the Analysis tab.
            self.host.display({'clear': True, 'preserve_beam_image': True})
            if getattr(paras, 'scan_strategy', None):
                self.host._begin_scan_progress(paras)
            self.scan = scanThread(paras)
            self.scan.trigger.connect(self.scan_progress)
            self.scan.finished.connect(self.measurement_finished)
            self.scan.start()
        except Exception as exc:
            request['result'] = {'restored': True, 'error': str(exc)}
            request['done'].set()
            self.request = None

    def scan_progress(self, payload):
        if payload.get('error'):
            self.status.setText(str(payload['error']))
        elif payload.get('scan_progress'):
            progress = payload['scan_progress']
            self.status.setText(f"Scan {len(self.session.records)} · {progress.get('stage', '')} · "
                                f"{progress.get('completed_points', 0)} scan points")
        elif 'charge_sample' in payload or 'additional_charge_samples' in payload:
            samples = {self.session.config.charge_constraint.element_id: payload.get('charge_sample', {}),
                       **payload.get('additional_charge_samples', {})}
            readings = [f"{_charge_label(element_id)}={sample['value']:.4g} nC"
                        for element_id, sample in samples.items() if sample.get('status') == 'valid']
            if readings:
                self.status.setText(' · '.join([f'Scan {len(self.session.records)}', *readings]))
        self.host.display(payload)

    def measurement_finished(self):
        # QThread.finished can precede native thread-local cleanup; join before release.
        self.scan.wait()
        result = self.scan.terminal_result
        self.request['result'] = result
        if result.get('restored') and not result.get('error'):
            self.host._finish_scan_progress('complete')
            points = self.host._scan_points_counts()[1]
            self.host.scan_strategy_status_label.setText(
                f'Optimization measurement complete · {points} points')
            self.host.scan_strategy_status_label.setToolTip(
                'Displayed from the current optimization measurement. '
                'The ordinary latest scan archive was not changed.')
        else:
            self.host._finish_scan_progress(
                'stopped' if result.get('error') == 'Scan stopped.' else 'failed')
        self.request['done'].set()
        self.scan.deleteLater()
        self.scan = self.request = None

    def cancel_measurement(self):
        if self.scan is not None:
            self.scan.stop()

    def stop(self):
        if self.multipoint_active():
            return self.multipoint_page.stop()
        if self.info_active():
            return self.infobax_page.stop()
        if self.session and self.busy():
            self.session.cancelled.set()
            self.cancel_measurement()
            self.status.setText('Stopping. Waiting for the scan quadrupole and all selected solenoids to restore.')

    def show_progress(self, payload):
        status = f"{payload['stage']} · {payload['count']}/{self.session.config.max_measurements}"
        record = payload.get('record')
        if isinstance(record, dict):
            for element_id, charge in _record_charges(record).items():
                status += f' · {_charge_label(element_id)}={charge:.4g} nC'
                limit = self.session.charge_limits.get(element_id)
                if limit is not None:
                    status += f" (minimum {limit['minimum']:.4g})"
        self.status.setText(status)
        self.progress_bar.setRange(0, self.session.config.max_measurements)
        self.progress_bar.setValue(payload['count'])
        self.progress_bar.setFormat('%v / %m scans')
        records = payload.get('records', [])
        self._visible_records = list(records)
        scroll = self.table.verticalScrollBar()
        follow = scroll.value() == scroll.maximum()
        _populate_record_table(self.table, self._visible_records)
        if follow:
            self.table.scrollToBottom()
        valid = [r for r in records if r.get('valid')]
        if self.charge_axes is not None:
            self.charge_axes.remove()
            self.charge_axes = None
        self.axes.clear()
        for plane in ('x', 'y'):
            available = [record for record in valid
                         if record.get('values', {}).get(plane) is not None]
            if available:
                self.axes.plot([record['index'] for record in available],
                               [record['values'][plane] for record in available],
                               '.-', label=plane.upper())
        self.charge_axes = _plot_charge_history(self.axes, valid, self.session.charge_limits)
        if not valid:
            self.draw_empty_plot()
        self.style_plot()
        self.canvas.draw_idle()
        self.show_results()

    def open_current_diagnostics(self, row, _column=0):
        if row < 0 or row >= len(self._visible_records):
            return
        record = self._visible_records[row]
        if not record.get('finished_at'):
            self.status.setText('Diagnostics are available after the current measurement completes.')
            return
        run_dir = self.session.run_dir if self.session is not None else None
        try:
            MeasurementDiagnosticsDialog(record, run_dir=run_dir, parent=self).exec_()
        except ValueError as exc:
            self.error(exc)

    def open_run_archive(self):
        if self.multipoint_active():
            return self.multipoint_page.load_run()
        if self.info_active():
            return self.infobax_page.load_run()
        root = resolve_app_runtime_paths(Path(__file__).parent, self.host.app_context)['runs_dir']
        path, _selected_filter = QFileDialog.getOpenFileName(
            self,
            'Open Emittance Optimization Run',
            str(history_dir(root, CONVENTIONAL)),
            'Emittance optimization (optimization.json);;JSON files (*.json)',
        )
        if not path:
            return
        try:
            payload, run_dir = load_optimization_run(path)
        except ValueError as exc:
            self.error(exc)
            return
        OptimizationRunReviewDialog(payload, run_dir, self).exec_()

    def show_results(self):
        s = self.session
        baseline = s.baseline
        best = s.best
        initial = s.config.named(s.initial) if s.initial is not None else {}
        self.display_initial(initial)

        def emittance(values):
            return '   '.join(f'{plane.upper()}\u00a0{values[plane]:.4g}'
                              for plane in ('x', 'y') if plane in values) or '—'

        self.baseline_value.setText(emittance(baseline or {}))
        self.candidate_value.setText(emittance(best['values'] if best else {}))
        mean = s.summary.get('verification_mean')
        self.verification_value.setText(f'{s.config.plane.upper()}\u00a0{mean:.4g}' if mean is not None else '—')
        details = []
        if initial:
            details.append(f'Initial: {self.format_currents(initial)} A')
        for element_id, limit in s.charge_limits.items():
            details.append(format_charge_limit(_charge_label(element_id), limit['baseline'], limit['minimum']))
        if best:
            details.append(f'Candidate: {self.format_currents(best["currents"])} A')
            for element_id, charge in _record_charges(best).items():
                details.append(f'{_charge_label(element_id)}={charge:.4g} nC')
        self.results.setText('  ·  '.join(details))
        self.results.setVisible(bool(details))

    def session_status(self):
        summary = self.session.summary
        status = summary['status']
        if status == 'selected_applied':
            return f"Applied selected scan #{summary['applied_index']}"
        if status == 'best_applied':
            return f"Applied verified best · Scan #{summary['applied_index']}"
        if status == 'initial_restored':
            return 'Initial currents restored'
        state = 'Initial currents restored' if summary.get('restored') and not self.fault else 'Check device state'
        best = 'Verified improvement available' if self.session.confirmed else 'No verified improvement'
        return f'{status} · {state} · {best}'

    def finished(self):
        self.worker.wait()
        summary = self.session.summary
        self.show_results()
        self.fault = summary.get('status') == 'restore_failed' or bool(summary.get('quad_restore_error'))
        detail = self.worker_error or summary.get('restore_error') or summary.get('quad_restore_error') or summary.get('error', '')
        self.status.setText(f'{self.session_status()} {detail}'.strip())
        self.status.setToolTip(f'Run archive: {self.session.run_dir}')
        if not self.fault:
            self.unlock_host()
        self.update_buttons()
        if self.close_pending and not self.fault:
            self.close()

    def manual(self, action):
        if self.busy():
            return
        if action == 'selected' and (self.fault or self.tabs.currentIndex() != 0 or self.host.machine_type != 'real'):
            return
        if self.multipoint_active():
            return self.multipoint_page.manual(action)
        if self.info_active():
            return self.infobax_page.manual(action)
        try:
            self.check_idle()
            if self.session.device.context is not self.host.app_context:
                raise ValueError('Runtime context changed; the previous result cannot be applied.')
            if action == 'selected':
                session = self.session
                index = self.selected_index()
                record = session.selected_record(index)
                dialog = ApplySelectedDialog(session, record, self)
                try:
                    if dialog.exec_() != QDialog.Accepted:
                        return
                    acknowledged = dialog.acknowledge is not None and dialog.acknowledge.isChecked()
                finally:
                    dialog.deleteLater()
                self.check_idle()
                if (self.busy() or self.fault or self.session is not session or
                        session.device.context is not self.host.app_context or self.tabs.currentIndex() != 0
                        or self.host.machine_type != 'real' or not session.selection_available):
                    raise ValueError('Run or device state changed. Select the point again.')
                self.status.setText(f'Applying selected scan #{index}…')
                self.launch(action, selected_index=index, acknowledge_limits=acknowledged)
            else:
                self.launch(action)
        except Exception as exc:
            self.error(exc)

    def shutdown(self):
        if self.reader and self.reader.isRunning():
            self.close_pending = True
            self.reader.requestInterruption()
            return False
        if self.busy():
            self.close_pending = True
            self.stop()
            return False
        return not self.fault

    def closeEvent(self, event):
        if not self.shutdown():
            event.ignore()
        else:
            event.accept()

    def reject(self):
        self.close()
