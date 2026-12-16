"""Operator page for continuous width-GP BAX, separate from legacy InfoBAX."""
from datetime import datetime
import json
from pathlib import Path
from threading import Event
from uuid import uuid4

from PyQt5.QtCore import Qt, QThread, pyqtSignal
from PyQt5.QtWidgets import (QAbstractItemView, QCheckBox, QComboBox, QDoubleSpinBox,
    QDialog, QDialogButtonBox, QFileDialog, QFormLayout, QGridLayout, QHBoxLayout, QHeaderView,
    QLabel, QLineEdit, QMessageBox, QPushButton,
    QSpinBox, QTableWidget, QTableWidgetItem, QVBoxLayout, QWidget)

from half_linac.src.shared.machine_profile import resolve_app_runtime_paths
from .algorithms.multipoint_bax import load_physics_prior
from .algorithms.multipoint_bax.profiles import experiment_config
from .charge_limit_control import ChargeLimitControl
from .control import emittance_lock
from .frame_archive import DEFAULT_FRAME_POLICY, archived_frame_policy, frame_policy_selector
from .multipoint_conditions import SCHEMA as CONDITIONS_SCHEMA, validate_conditions
from .multipoint_framework import build_multipoint_experiment, build_noise_capture, load_multipoint_experiment, read_contract
from .multipoint_workflow import MultipointExperiment
from .multipoint_noise import validate_noise_calibration


QUERY_STRATEGIES = {
    'A': ('A · Original', 1., False),
    'D': ('D · ICT weight floor 15%', .15, True),
    'E': ('E · ICT weight floor 1%', .01, True),
}


def archived_query_strategy(cfg):
    weights = (cfg.get('feasibility_weight_floor', 1.), cfg.get('penalize_repeats', False))
    for key, (label, floor, repeats) in QUERY_STRATEGIES.items():
        if weights == (floor, repeats):
            return key, label
    return 'custom', f"Custom · floor {weights[0]:g} · repeat penalty {'on' if weights[1] else 'off'}"


class MultipointWorker(QThread):
    ready = pyqtSignal(object)
    progress = pyqtSignal(dict)
    failed = pyqtSignal(str)
    frame = pyqtSignal(dict)

    def __init__(self, context, directory, *, action='run', paras=None, variables=(), arguments=None,
                 resume=False, parent=None):
        super().__init__(parent)
        self.context, self.directory, self.action = context, Path(directory), action
        self.paras, self.variables, self.arguments = paras, variables, arguments or {}
        self.resume, self.workflow = resume, None
        self.abort, self.pause = Event(), False

    def stop(self, pause=False):
        self.pause = pause
        self.abort.set()
        if self.workflow is not None:
            self.workflow.request_pause() if pause else self.workflow.request_cancel()

    def run(self):
        try:
            with emittance_lock(self.context.profile.machine.id, self.context.control_backend.name) as lease:
                if self.abort.is_set():
                    return
                if self.resume or self.action != 'run':
                    self.workflow = load_multipoint_experiment(self.context, self.directory,
                        recovery_only=self.action == 'restore', progress=self.progress.emit, lease=lease)
                else:
                    self.workflow = build_multipoint_experiment(self.paras, self.variables, self.directory,
                        **self.arguments, progress=self.progress.emit, lease=lease, check=self.check_preparation)
                if self.abort.is_set():
                    self.stop(self.pause)
                self.workflow.machine.frame_progress = self.frame.emit
                self.ready.emit(self.workflow)
                if self.action == 'run':
                    self.workflow.run()
                else:
                    self.workflow.manual_move(apply_verified=self.action == 'apply')
        except Exception as error:
            self.failed.emit(str(error))
        finally:
            if self.workflow is not None:
                self.workflow.control_lease = None

    def check_preparation(self):
        if self.abort.is_set():
            raise RuntimeError('Preparation interrupted before device motion; Start can prepare a new run')


class NoiseWorker(QThread):
    progress = pyqtSignal(dict)
    failed = pyqtSignal(str)
    frame = pyqtSignal(dict)
    action = 'noise'

    def __init__(self, context, directory, paras, variables, *, arguments=None, parent=None):
        super().__init__(parent)
        self.context, self.directory, self.paras = context, Path(directory), paras
        self.variables, self.arguments = variables, arguments or {}
        self.abort = Event()
        self.capture = self.result = None

    def stop(self, pause=False):
        self.abort.set()
        if self.capture is not None:
            self.capture.request_cancel()

    def check(self):
        if self.abort.is_set():
            raise RuntimeError('Noise preparation cancelled')

    def run(self):
        try:
            with emittance_lock(self.context.profile.machine.id, self.context.control_backend.name) as lease:
                self.check()
                self.capture = build_noise_capture(self.paras, self.variables, self.directory,
                    **self.arguments, lease=lease, progress=self.progress.emit,
                    frame_progress=self.frame.emit, check=self.check)
                if self.abort.is_set():
                    self.capture.request_cancel()
                self.result = self.capture.run()
        except Exception as error:
            self.failed.emit(str(error))
        finally:
            if self.capture is not None:
                self.capture.lease = None


class MultipointPage(QWidget):
    def __init__(self, dialog):
        super().__init__(dialog)
        self.dialog = dialog
        self.worker = self.workflow = self.saved = self.directory = None
        self.error = None
        self.noise_calibration = None
        self.unbound_prior = False
        self.variable_names = []
        layout = QVBoxLayout(self)
        layout.setContentsMargins(12, 12, 12, 12)
        self.controls = QWidget(self)
        grid = QGridLayout(self.controls)
        grid.setContentsMargins(0, 0, 0, 0)
        self.model = QComboBox()
        self.model.addItem('Ordinary width GP', 'ordinary')
        self.model.addItem('Physics mean + residual GP', 'physics_mean')
        self.target = QComboBox()
        for label, target in (('X', 'x'), ('Y', 'y'), ('√(εnx · εny)', 'xy')):
            self.target.addItem(label, target)
        self.budget = QSpinBox(); self.budget.setRange(16, 100000); self.budget.setValue(200)
        self.budget.setToolTip('Total point attempts, including baseline, initialization, failed points and independent verification.')
        self.noise = QDoubleSpinBox(); self.noise.setDecimals(4); self.noise.setRange(.0001, 10.); self.noise.setValue(.01)
        self.noise.setSuffix(' mm'); self.noise.setToolTip('Floor for the uncertainty of each mean beam width.')
        noise_actions = QHBoxLayout()
        self.noise_button = QPushButton('Load noise…'); self.noise_button.clicked.connect(self.choose_noise)
        self.measure_noise_button = QPushButton('Measure noise…'); self.measure_noise_button.clicked.connect(self.measure_noise)
        self.measure_noise_button.setToolTip('Repeat image and enabled ICT windows at the current currents and K1.')
        noise_actions.addWidget(self.noise_button); noise_actions.addWidget(self.measure_noise_button)
        self.seed = QSpinBox(); self.seed.setRange(0, 2**31-1)
        self.protocol = QComboBox()
        self.protocol.addItem('Local fixed-scan comparison', 'local_fixed')
        self.protocol.addItem('Paper v5 (fixed verification)', 'paper_v5_adapted')
        self.protocol.addItem('Paper v5 (matched scans)', 'paper_v5_matched')
        self.protocol.setToolTip('Paper-adapted: 10 uniform random initial queries, fixed GP width noise, '
            '10+10 adaptive virtual scans and 70% fit-error cutoff. Matched scans also use the same '
            'adaptive rule for baseline and verification. Local MI/search approximations remain.')
        self.query_strategy = QComboBox()
        for key, preset in QUERY_STRATEGIES.items():
            self.query_strategy.addItem(preset[0], key)
        self.query_strategy.setToolTip(
            'A ranks points by information gain. D and E discourage repeated currents and K1. '
            'E gives less weight than D to points unlikely to meet enabled ICT limits. '
            'The floor affects exploration only. Final verification stays the same.')
        for row, (label, control) in enumerate((('Posterior', self.model), ('Target', self.target),
                ('Point budget', self.budget), ('Seed', self.seed), ('Protocol', self.protocol),
                ('Query strategy', self.query_strategy), ('Width noise', self.noise))):
            caption = QLabel(label)
            caption.setProperty('role', 'caption')
            caption.setBuddy(control)
            grid.addWidget(caption, row, 0)
            grid.addWidget(control, row, 1)
        grid.setColumnStretch(1, 1)
        grid.addLayout(noise_actions, 7, 0, 1, 2)
        self.prior_path = QLineEdit(); self.prior_path.setClearButtonEnabled(True)
        self.prior_button = QPushButton('Load prior…'); self.prior_button.clicked.connect(self.choose_prior)
        prior = QHBoxLayout()
        prior.addWidget(self.prior_path, 1)
        prior.addWidget(self.prior_button)
        grid.addLayout(prior, 8, 0, 1, 2)
        self.ict1_enabled = QCheckBox('ICT1 constraint'); self.ict1_limit = ChargeLimitControl(parent=self)
        self.ict2_enabled = QCheckBox('ICT2 constraint'); self.ict2_limit = ChargeLimitControl('ICT02', self)
        grid.addWidget(self.ict1_enabled, 9, 0)
        grid.addWidget(self.ict1_limit, 9, 1)
        grid.addWidget(self.ict2_enabled, 10, 0)
        grid.addWidget(self.ict2_limit, 10, 1)
        self.raw_frame_policy = frame_policy_selector()
        caption = QLabel('Raw frames')
        caption.setProperty('role', 'caption')
        caption.setBuddy(self.raw_frame_policy)
        grid.addWidget(caption, 11, 0)
        grid.addWidget(self.raw_frame_policy, 11, 1)
        self.recommendation_review = QCheckBox('Independent model review')
        self.recommendation_review.setToolTip('Check the selected candidate with independent posterior samples before '
            'measurement verification. Adds computation, no beam measurements. A failed review stops the run and restores initial settings.')
        grid.addWidget(self.recommendation_review, 12, 0, 1, 2)
        heading = QHBoxLayout()
        title = QLabel('Point history')
        title.setProperty('role', 'cardTitle')
        heading.addWidget(title)
        heading.addStretch()
        self.clear_button = QPushButton('Clear run / archive')
        self.clear_button.clicked.connect(self.clear_archive)
        heading.addWidget(self.clear_button)
        layout.addLayout(heading)
        self.note = QLabel(); self.note.setWordWrap(True); layout.addWidget(self.note)
        self.note.setProperty('role', 'caption')
        self.summary = QLabel('Baseline → continuous queries → independent verification → restore initial')
        self.summary.setWordWrap(True); self.summary.setTextInteractionFlags(Qt.TextSelectableByMouse)
        layout.addWidget(self.summary)
        self.table = QTableWidget(0, 7)
        self.table.setHorizontalHeaderLabels(['Stage', 'Current (A)', 'K1', 'Width (mm)', 'ICT1 (nC)', 'ICT2 (nC)', 'State'])
        self.table.setEditTriggers(QAbstractItemView.NoEditTriggers)
        self.table.horizontalHeader().setSectionResizeMode(QHeaderView.Interactive)
        self.table.horizontalHeader().setStretchLastSection(True)
        self.table.cellDoubleClicked.connect(self.diagnostics)
        layout.addWidget(self.table, 1)
        self.table.setAlternatingRowColors(True)
        self.table.setSelectionBehavior(QAbstractItemView.SelectRows)
        for column, width in enumerate((98, 118, 64, 116, 80, 80)):
            self.table.setColumnWidth(column, width)
        for signal in (self.model.currentIndexChanged, self.ict1_enabled.toggled, self.ict2_enabled.toggled,
                       self.protocol.currentIndexChanged, self.query_strategy.currentIndexChanged):
            signal.connect(self.settings_changed)
        self.settings_changed()

    def active(self):
        return hasattr(self.dialog, 'tabs') and self.dialog.tabs.currentWidget() is self

    def busy(self):
        return self.worker is not None and self.worker.isRunning()

    def state(self):
        return self.saved

    def settings_changed(self, *_):
        if not self.ict1_enabled.isChecked():
            self.ict2_enabled.setChecked(False)
        self.ict1_limit.setEnabled(self.ict1_enabled.isChecked())
        self.ict2_enabled.setEnabled(self.ict1_enabled.isChecked())
        self.ict2_limit.setEnabled(self.ict2_enabled.isChecked())
        physics = self.model.currentData() == 'physics_mean'
        self.prior_path.setPlaceholderText('Frozen transport prior JSON' if physics else 'Optional operating conditions or prior JSON')
        self.prior_button.setText('Load prior…' if physics else 'Load conditions…')
        self.prior_button.setToolTip('Load the frozen beam-width prior and its fixed operating conditions.' if physics
                                     else 'Use a fixed operating-conditions file or the conditions from a frozen prior.')
        self.prior_path.setToolTip(self.prior_button.toolTip())
        self.refresh_note()

    def refresh_note(self):
        paper = self.protocol.currentData() in ('paper_v5_adapted','paper_v5_matched')
        scan = '10+10 adaptive virtual reconstruction scans' if paper else 'fixed virtual reconstruction scan'
        if self.protocol.currentData()=='paper_v5_matched':
            scan='matching adaptive virtual, baseline and verification scans (up to 20 points per scan; 30 for X/Y)'
        self.noise.setToolTip('Fixed GP likelihood standard deviation; estimate offline from repeated widths.' if paper
                             else 'Floor for each measured mean-width error; per-point SEM enters the GP.')
        strategy = self.query_strategy.currentData()
        guidance = ''
        if self.ict1_enabled.isChecked():
            if strategy in ('D', 'E'):
                channels = 'ICT1 and ICT2' if self.ict2_enabled.isChecked() else 'ICT1'
                guidance = f'{strategy} favors points likely to meet {channels} limits and discourages repeats. '
            guidance += 'Recommendations must meet ICT limits. Exploratory points may fall below them. '
        elif strategy in ('D', 'E'):
            guidance = f'ICT constraints are off. {strategy} only discourages repeats of the same currents and K1. '
        self.note.setText(('Resume uses frozen archived settings. ' if self.saved else '') +
            f'Continuous current / K1 queries · {scan}. {guidance}'
            'At least 3 frames per point. Timed frames are not guaranteed independent.')
        if self.active():
            self.dialog.measurement_note.setText('New runs freeze main-window scan bounds, point count, image settings and energy. '
                'Resume uses the archived settings. Ordinary GP is the current approximate paper baseline.')

    def scan_needs_restart(self):
        state=self.saved
        return bool(state and state['config'].get('measurement_scan','fixed')=='adaptive_pyemittance'
                    and any(r['phase']!='search' and r['state']!='observed' for r in state['records']))

    def update_buttons(self):
        d = self.dialog
        busy, state = d.busy(), self.saved
        recovery = bool(state and state['restoration_status'] in ('pending', 'failed', 'not_at_initial'))
        editable = not busy and not d.fault and state is None
        d.settings.setEnabled(editable)
        self.controls.setEnabled(editable)
        self.clear_button.setEnabled(not busy and not d.fault and not recovery)
        d.start_button.setText('Continue Continuous BAX' if state else 'Start Continuous BAX')
        d.start_button.setEnabled(not busy and not d.fault and not recovery and d.host.machine_type == 'real'
                                  and not self.unbound_prior
                                  and not self.scan_needs_restart()
                                  and (state is None or state['status'] in ('paused', 'ready')))
        sampling = self.busy() and self.worker.action == 'noise'
        d.stop_button.setText('Stop sampling' if sampling else 'Stop and Restore')
        d.stop_button.setEnabled(bool(self.busy() and self.worker.action in ('run', 'noise')))
        d.pause_button.setEnabled(bool(self.busy() and self.worker.action == 'run'))
        self.measure_noise_button.setEnabled(editable and d.host.machine_type == 'real')
        d.apply_button.setEnabled(bool(not busy and not d.fault and state and state['confirmed_improvement']
                                       and not self.unbound_prior
                                       and state['restoration_status'] == 'succeeded'))
        d.restore_button.setEnabled(bool(not busy and state and state['initial']))
        d.open_run_button.setEnabled(not busy and not d.fault and not recovery)
        d.read_button.setEnabled(editable and d.host.machine_type == 'real')
        if d.host.machine_type != 'real' and state is None:
            d.status.setText('Unavailable in VM: solenoid current channels are not configured.')
        if not busy and self.scan_needs_restart():
            self.note.setText('An independent scan measurement failed or has an unknown result. '
                'Restore initial settings if needed, then clear this run to start a new experiment. '
                'Previous attempts remain recorded and are not retried automatically.')

    def start(self):
        d = self.dialog
        try:
            d.check_idle()
            if d.busy() or d.fault:
                return
            if self.saved is not None:
                if self.scan_needs_restart():
                    raise ValueError('This independent scan cannot resume. Restore initial settings if needed, then clear this run.')
                if self.saved['status'] not in ('paused', 'ready'):
                    raise ValueError('Restore or clear this run before starting another experiment')
                worker = MultipointWorker(d.host.app_context, self.directory, resume=True, parent=self)
            else:
                variables = d.selected_variables()
                if not variables:
                    raise ValueError('Select at least one upstream solenoid and its current bounds')
                self.variable_names = [v.element_id for v in variables]
                paras = d.host.optimization_parameters(variables, defer_io=True)
                if paras.samples < 3:
                    raise ValueError('Set at least three frames per point in the main window')
                matched=self.protocol.currentData()=='paper_v5_matched'
                _, floor, repeats = QUERY_STRATEGIES[self.query_strategy.currentData()]
                numerical = experiment_config('paper_v5_adapted' if matched else self.protocol.currentData(), seed=self.seed.value(), query_budget=self.budget.value(),
                                    noise_std_mm=self.noise.value(), model_mode=self.model.currentData(),
                                    feasibility_weight_floor=floor, penalize_repeats=repeats,
                                    recommendation_review_samples=256 if self.recommendation_review.isChecked() else 0,
                                    recommendation_review_features=2048 if self.recommendation_review.isChecked() else 0)
                scan_points=paras.k1_steps
                if matched:
                    from .algorithms.multipoint_bax.adaptive_scan import COARSE_POINTS,FINE_POINTS
                    scan_points=COARSE_POINTS+FINE_POINTS*len(self.target.currentData())
                minimum_budget=2*scan_points+numerical.initial_queries
                if numerical.query_budget < minimum_budget:
                    raise ValueError(f'Total budget must be at least {minimum_budget} points')
                prior, conditions = self.selected_operating_input()
                physics = numerical.model_mode == 'physics_mean'
                self.directory = self.root()/('multipoint_bax_'+datetime.now().strftime('%Y%m%d_%H%M%S')+'_'+uuid4().hex[:8])
                worker = MultipointWorker(d.host.app_context, self.directory, paras=paras, variables=variables,
                    arguments=dict(numerical=numerical, target=self.target.currentData(), max_minutes=d.minutes.value(),
                        solenoid_settle=d.solenoid_settle.value(), physics_prior=prior if physics else None,
                        conditions_prior=None if physics else prior, operating_conditions=conditions,
                        measurement_scan='adaptive_pyemittance' if matched else 'fixed',
                        raw_frame_policy=self.raw_frame_policy.currentData(),
                        noise_calibration=self.noise_calibration,
                        ict1_constraint=self.ict1_limit.constraint() if self.ict1_enabled.isChecked() else None,
                        ict2_constraint=self.ict2_limit.constraint() if self.ict2_enabled.isChecked() else None), parent=self)
            self.launch(worker)
        except Exception as error:
            self.show_error(str(error))

    def launch(self, worker):
        self.error, self.worker = None, worker
        self.dialog.lock_host()
        if worker.action == 'noise':
            self.dialog.status.setText('Preparing repeat windows at the current setting…')
            worker.progress.connect(self.show_noise_progress)
        else:
            self.dialog.status.setText('Preparing frozen experiment/model…' if worker.action == 'run' else 'Checking archived device state…')
            worker.ready.connect(self.ready); worker.progress.connect(self.show_progress)
        worker.frame.connect(self.show_frame)
        worker.failed.connect(self.failed); worker.finished.connect(self.finished)
        worker.start(); self.dialog.update_buttons()

    def ready(self, workflow):
        self.workflow = workflow
        self.directory = workflow.run_dir

    def show_frame(self, payload):
        if payload.get('error'):
            self.dialog.status.setText(str(payload['error']))
        else:
            self.dialog.host.display(payload)

    def show_progress(self, state):
        self.saved = state
        self.render()

    def failed(self, message):
        self.error = message

    def finished(self):
        if self.worker.action == 'noise':
            if self.worker.result and self.worker.result['status'] == 'completed':
                self.set_noise_calibration(self.worker.capture.calibration)
                self.dialog.status.setText(f'Noise calibration loaded: {self.worker.directory/"noise_calibration.json"}')
            self.dialog.unlock_host()
            if self.error:
                self.dialog.status.setText(self.error)
            self.dialog.update_buttons()
            if self.dialog.close_pending:
                self.dialog.close()
            return
        if self.worker.workflow is not None:
            self.workflow = self.worker.workflow
            self.saved = self.workflow.payload()
        self.render()
        self.dialog.fault = bool(self.saved and self.saved['restoration_status'] in ('pending', 'failed'))
        if not self.dialog.fault:
            self.dialog.unlock_host()
        if self.error:
            self.dialog.status.setText(self.error)
        self.dialog.update_buttons()
        if self.dialog.close_pending and not self.dialog.fault:
            self.dialog.close()

    def stop(self, pause=False):
        if self.busy():
            self.worker.stop(pause)

    def manual(self, action):
        try:
            self.dialog.check_idle()
            if self.busy() or self.directory is None:
                return
            if action == 'best':
                box = self.message('Apply verified result', 'Apply the independently verified improvement?')
                box.setStandardButtons(QMessageBox.Yes | QMessageBox.Cancel)
                box.setDefaultButton(QMessageBox.Cancel)
                if box.exec_() != QMessageBox.Yes:
                    return
            self.launch(MultipointWorker(self.dialog.host.app_context, self.directory,
                                         action='apply' if action == 'best' else 'restore', parent=self))
        except Exception as error:
            self.show_error(str(error))

    def render(self):
        state = self.saved
        if state is None:
            return
        records = state['records']
        self.table.setRowCount(len(records))
        for i, r in enumerate(records):
            m = r.get('measurement') or {}
            charges = r.get('charge', {})
            current = ', '.join(f'{name}={v:.5g}' for name, v in zip(self.variable_names, r['current_a']))
            values = [r['phase'], current or str(r['current_a']), f"{r['k1']:.5g}",
                      ', '.join(f'{p}: {v:.5g}' for p, v in m.get('widths_mm', {}).items()) or '—']
            values.extend(str(charges.get(name, {}).get('value', '—')) for name in ('ict1', 'ict2'))
            values.append(r['state'])
            for j, value in enumerate(values):
                self.table.setItem(i, j, QTableWidgetItem(str(value)))
        def number(v):
            return '—' if v is None else f'{v:.5g}'
        cfg = state['config']['numerical']
        _, strategy_label = archived_query_strategy(cfg)
        self.summary.setText(f"{cfg['model_mode']} · {state['domain']['target']} · {cfg['scan_backend']} · {strategy_label} · "
            f"baseline εn={number(state['baseline_fit'])} → verified εn={number(state['verification_fit'])} mm·mrad · "
            f"{'Verified improvement' if state['confirmed_improvement'] else 'No verified improvement to apply'}\n{self.directory}")
        charge_text = []
        resolved = (state.get('core') or {}).get('config', {})
        verified_limits = {}
        for name, baseline in state['baseline_charge'].items():
            limit = (resolved.get(name) or {}).get('minimum_nc')
            verification = state['verification_charge'].get(name, {})
            charge_text.append(f"{name.upper()}: baseline {number(baseline.get('value'))}, "
                f"minimum {number(limit)}, verification scan mean {number(verification.get('value'))} nC"
                + (f" ({'pass' if verification['passed'] else 'FAIL'})" if 'passed' in verification else ''))
            if 'passed' in verification and limit is not None:
                verified_limits[name] = limit
        if charge_text:
            self.summary.setText(self.summary.text()+'\n'+' · '.join(charge_text))
        if verified_limits and verified_limits.keys() == state['baseline_charge'].keys():
            windows = [r.get('charge', {}) for r in records
                       if r['phase'] == 'verification' and r['state'] == 'observed']
            valid = [w for w in windows if all(w.get(name, {}).get('status') == 'valid'
                                              and w[name].get('value') is not None for name in verified_limits)]
            if valid:
                below = sum(any(w[name]['value'] < limit for name, limit in verified_limits.items()) for w in valid)
                self.summary.setText(self.summary.text()
                    + f"\nVerification windows below any ICT minimum: {below}/{len(valid)}")
        review = (state.get('recommendation') or {}).get('review')
        if review is not None:
            self.summary.setText(self.summary.text()+f"\nModel review: {'passed' if review['passed'] else 'rejected'} · "
                f"{review['valid_count']}/{review['samples']} valid samples "
                f"({review['valid_fraction']:.1%}; required {review['minimum_valid_fraction']:.0%})")
        d = self.dialog
        d.progress_bar.setRange(0, state['cost']['total_budget'])
        d.progress_bar.setValue(state['cost']['attempted_points'])
        d.progress_bar.setFormat('%v / %m point attempts (all stages)')
        d.status.setText(f"Continuous BAX · {state['status']} · {state['phase']} · restore={state['restoration_status']}"
                         + (f" · {state['error']}" if state['error'] else ''))

    def root(self):
        return resolve_app_runtime_paths(Path(__file__).parent, self.dialog.host.app_context)['runs_dir']

    def popup_style(self, widget):
        p = self.dialog.host._palette()
        widget.setStyleSheet(f'''QDialog, QMessageBox {{ background: {p['plot_card_bg']}; color: {p['plot_text']}; }}
            QLabel {{ color: {p['plot_text']}; }}
            QAbstractItemView, QLineEdit, QComboBox {{ background: {p['plot_bg']}; color: {p['plot_text']};
                selection-background-color: {p['plot_grid']}; selection-color: {p['plot_text']}; }}''')

    def choose_file(self, title, pattern):
        box = QFileDialog(self, title, str(self.root()), pattern)
        box.setOption(QFileDialog.DontUseNativeDialog, True)
        box.setFileMode(QFileDialog.ExistingFile)
        self.popup_style(box)
        return box.selectedFiles()[0] if box.exec_() == QFileDialog.Accepted else None

    def choose_prior(self):
        physics = self.model.currentData() == 'physics_mean'
        title = 'Load frozen transport prior' if physics else 'Load fixed operating conditions'
        pattern = 'Physics prior (*.json)' if physics else 'Operating conditions or prior (*.json)'
        path = self.choose_file(title, pattern)
        if path:
            self.prior_path.setText(path)

    def selected_operating_input(self):
        path = self.prior_path.text().strip()
        physics = self.model.currentData() == 'physics_mean'
        if path:
            data = json.loads(Path(path).read_text())
            if isinstance(data, dict) and data.get('schema') == CONDITIONS_SCHEMA:
                if physics:
                    raise ValueError('Load a frozen transport prior for the physics-mean model')
                return None, validate_conditions(data)
            return load_physics_prior(data), None
        if physics:
            raise ValueError('Load a frozen transport prior for the physics-mean model')
        return None, None

    def set_noise_calibration(self, calibration):
        sigma = None if calibration is None else validate_noise_calibration(calibration)
        self.noise_calibration = calibration
        if sigma is not None:
            self.noise.setDecimals(8)
            self.noise.setRange(min(.0001, sigma), max(10., sigma))
            self.noise.setValue(sigma)
        self.noise.setEnabled(calibration is None)
        self.noise_button.setText('Use manual' if calibration else 'Load noise…')
        charge_std = '' if calibration is None else '\n'.join(
            f'{name.upper()} repeat-window SD: {sd*1000:.3g} pC'
            for name, sd in calibration['report'].get('charge_window_std_nc', {}).items())
        self.noise_button.setToolTip('Load an offline repeat-window noise calibration.' if calibration is None else
            f'{calibration["export"]["source"]}\n{sigma:.8g} mm; settings checked before measurement. '
            'The full precision value and source windows are archived.'
            + (f'\n{charge_std}\nUsed as noise floors for matching enabled ICT channels.' if charge_std else ''))

    def choose_noise(self):
        if self.noise_calibration is not None:
            self.set_noise_calibration(None)
            return
        path = self.choose_file('Load noise calibration', 'Noise calibration (*.json)')
        if path:
            try:
                self.set_noise_calibration(json.loads(Path(path).read_text()))
            except Exception as error:
                self.show_error(str(error))

    def measure_noise(self):
        box = QDialog(self); box.setWindowTitle('Measure noise')
        layout = QFormLayout(box)
        note = QLabel('Repeat full image windows at the current currents and K1.\n'
                      'Capture charge windows for each enabled ICT.\n'
                      'No device motion. Stops if settings change.\n'
                      'Uses main-window image settings and the experiment time limit.\n'
                      'Timed frames are not guaranteed independent.')
        note.setWordWrap(True); layout.addRow(note)
        count = QSpinBox(); count.setRange(10, 1000); count.setValue(20)
        gap = QDoubleSpinBox(); gap.setRange(.1, 60.); gap.setValue(1.); gap.setSuffix(' s')
        layout.addRow('Complete windows', count); layout.addRow('Gap between windows', gap)
        buttons = QDialogButtonBox(QDialogButtonBox.Ok | QDialogButtonBox.Cancel, parent=box)
        buttons.button(QDialogButtonBox.Ok).setText('Start sampling')
        buttons.accepted.connect(box.accept); buttons.rejected.connect(box.reject)
        layout.addRow(buttons); self.popup_style(box)
        if box.exec_() == QDialog.Accepted:
            self.start_noise(windows=count.value(), interval_s=gap.value())

    def start_noise(self, *, windows=20, interval_s=1.):
        d = self.dialog
        try:
            d.check_idle()
            if d.busy() or d.fault or self.saved is not None:
                raise ValueError('Finish, restore and clear the current experiment before noise sampling')
            if d.host.machine_type != 'real':
                raise ValueError('Noise sampling needs configured current readbacks; this VM has none')
            variables = d.selected_variables()
            if not variables:
                raise ValueError('Select tuning currents and bounds before noise sampling')
            paras = d.host.optimization_parameters(variables, defer_io=True)
            if paras.samples < 3:
                raise ValueError('Set at least three frames per point in the main window')
            self.variable_names = [v.element_id for v in variables]
            prior, conditions = self.selected_operating_input()
            directory = self.root()/('multipoint_noise_'+datetime.now().strftime('%Y%m%d_%H%M%S')+'_'+uuid4().hex[:8])
            self.launch(NoiseWorker(d.host.app_context, directory, paras, variables,
                arguments=dict(target=self.target.currentData(), solenoid_settle=d.solenoid_settle.value(),
                    physics_prior=prior, operating_conditions=conditions, noise_calibration=self.noise_calibration,
                    ict1_enabled=self.ict1_enabled.isChecked(), ict2_enabled=self.ict2_enabled.isChecked(),
                    windows=windows, interval_s=interval_s, max_minutes=d.minutes.value()), parent=self))
        except Exception as error:
            self.show_error(str(error))

    def show_noise_progress(self, state):
        rows = state['records']; initial = state['initial'] or {}
        self.table.setRowCount(len(rows))
        current = ', '.join(f'{n}={v:.5g}' for n, v in zip(self.variable_names, initial.get('current_a', [])))
        for i, row in enumerate(rows):
            charge = row.get('charge', {})
            charge_values = [f'{charge[p]["value"]:.6g}' if charge.get(p, {}).get('status') == 'valid' else '—'
                             for p in ('ict1', 'ict2')]
            values = ['Noise', current, str(initial.get('scan_k1', '—')),
                      ', '.join(f'{p}: {v:.6g}' for p, v in row.get('widths_mm', {}).items()), *charge_values, row['state']]
            for j, value in enumerate(values):
                self.table.setItem(i, j, QTableWidgetItem(value))
        count = sum(r['state'] == 'observed' for r in rows)
        self.dialog.progress_bar.setRange(0, state['requested_windows'])
        self.dialog.progress_bar.setValue(count)
        self.dialog.progress_bar.setFormat('%v / %m complete noise windows')
        self.summary.setText(f'Noise at {current}, K1={initial.get("scan_k1", "—")} · no device motion\n{self.worker.directory}')
        self.dialog.status.setText(f'Noise sampling · {state["status"]}' + (f' · {state["error"]}' if state['error'] else ''))

    def load_run(self):
        path = self.choose_file('Open continuous BAX run', 'Continuous BAX (multipoint_experiment.json)')
        if path:
            try:
                self.open_archive(path)
            except Exception as error:
                self.show_error(str(error))

    def restore_query_strategy(self, cfg):
        # Other numerical combinations may appear in offline archives. Show them
        # read-only without adding extra choices to the next new experiment.
        key, label = archived_query_strategy(cfg)
        custom = self.query_strategy.findData('custom')
        if custom >= 0:
            self.query_strategy.removeItem(custom)
        if key == 'custom':
            self.query_strategy.addItem(label, key)
        self.query_strategy.setCurrentIndex(self.query_strategy.findData(key))

    def open_archive(self, path):
        if self.busy() or self.dialog.fault:
            raise ValueError('Finish or recover the current experiment first')
        directory = Path(path).parent
        data = json.loads(Path(path).read_text())
        contract = read_contract(directory)
        if data.get('schema') != MultipointExperiment.schema:
            raise ValueError('Unsupported continuous BAX archive')
        # Validate content offline; no device I/O is performed by the loader.
        workflow = load_multipoint_experiment(self.dialog.host.app_context, directory, recovery_only=True)
        self.directory, self.workflow, self.saved = directory, None, workflow.payload()
        cfg = data['config']['numerical']
        self.unbound_prior = cfg['model_mode'] == 'physics_mean' and 'operating_conditions' not in contract
        paper = (cfg['initial_design'] == 'random' and cfg['scan_backend'] == 'adaptive_pyemittance'
                 and cfg.get('width_noise_mode') == 'fixed' and cfg.get('max_relative_emittance_error') == .7)
        self.protocol.setCurrentIndex(2 if data['config'].get('measurement_scan')=='adaptive_pyemittance' else 1 if paper else 0)
        self.restore_query_strategy(cfg)
        self.raw_frame_policy.setCurrentIndex(self.raw_frame_policy.findData(archived_frame_policy(data['config'])))
        self.model.setCurrentIndex(self.model.findData(cfg['model_mode']))
        self.target.setCurrentIndex(self.target.findData(data['domain']['target']))
        self.budget.setValue(cfg['query_budget']); self.noise.setValue(cfg['noise_std_mm']); self.seed.setValue(cfg['seed'])
        self.recommendation_review.setChecked(bool(cfg.get('recommendation_review_samples', 0)))
        self.set_noise_calibration(contract.get('noise_calibration'))
        charges = json.loads(data['config']['charge_settings_json'])
        for name in ('ict1', 'ict2'):
            getattr(self, name+'_enabled').setChecked(name in charges)
            if name in charges:
                getattr(self, name+'_limit').load_settings(charges[name])
        names = ', '.join(v['element_id'] for v in contract['variables'])
        self.variable_names = [v['element_id'] for v in contract['variables']]
        self.note.setText(f'Archived settings: {names} · {contract["measurement_contract"]["quad"]} → '
                          f'{contract["measurement_contract"]["screen"]}. Resume uses the frozen archive; '
                          'restore initial first if recovery is required.')
        if self.unbound_prior:
            self.note.setText('Legacy physics archive: view and restore only. Export a new prior with fixed operating conditions before another run.')
        self.dialog.fault = self.saved['restoration_status'] in ('pending', 'failed')
        if self.dialog.fault:
            self.dialog.lock_host()
        self.render(); self.dialog.update_buttons()

    def clear_archive(self):
        if self.busy() or self.dialog.fault or (self.saved and self.saved['restoration_status'] == 'not_at_initial'):
            return
        self.saved = self.workflow = self.directory = None
        self.unbound_prior = False
        self.restore_query_strategy({})
        self.raw_frame_policy.setCurrentIndex(self.raw_frame_policy.findData(DEFAULT_FRAME_POLICY))
        self.recommendation_review.setChecked(False)
        self.table.setRowCount(0)
        self.summary.setText('Baseline → continuous queries → independent verification → restore initial')
        self.dialog.progress_bar.setRange(0, 1); self.dialog.progress_bar.setValue(0)
        self.dialog.status.setText('Continuous BAX ready.')
        self.refresh_note(); self.dialog.update_buttons()

    def message(self, title, text):
        box = QMessageBox(self); box.setWindowTitle(title); box.setText(text)
        self.popup_style(box)
        return box

    def show_error(self, text):
        self.dialog.status.setText(text)
        box = self.message('Continuous BAX', text); box.setIcon(QMessageBox.Warning); box.exec_()

    def diagnostics(self, row, column):
        if self.saved and 0 <= row < len(self.saved['records']):
            box = self.message('Point diagnostics', f'Measurement {row+1}')
            box.setDetailedText(json.dumps(self.saved['records'][row], indent=2, ensure_ascii=False))
            box.exec_()
