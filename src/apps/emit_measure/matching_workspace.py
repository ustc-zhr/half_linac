"""Matching suggestions, explicit K1 application/restoration and remeasurement."""
from copy import deepcopy
from dataclasses import asdict
import json
import math
import tempfile
from threading import Event
import uuid
from pathlib import Path

from PyQt5.QtCore import Qt, QThread, QTimer, pyqtSignal
from PyQt5.QtWidgets import (QWidget, QVBoxLayout, QHBoxLayout, QGridLayout, QLabel, QCheckBox,
    QLineEdit, QComboBox, QPushButton, QTableWidget, QTableWidgetItem,
    QFileDialog, QMessageBox, QMenu, QDialog, QDialogButtonBox, QSplitter, QHeaderView, QScrollArea, QFrame, QTabWidget, QSizePolicy, QAbstractItemView)
from matplotlib.backends.backend_qt5agg import FigureCanvasQTAgg
from matplotlib.figure import Figure

from half_linac.src.shared.machine_profile import (
    build_model_backend, build_model_snapshot, model_snapshot_lattice_overrides,
    resolve_app_runtime_paths, resolve_write_target, resolve_channel, require_workflow_write_allowed,
)
from .matching import (Point, Twiss, TwissTarget, MeasurementBaseline, MagnetLimit, MatchingRequest, Cancelled,
                       IterationReference, check_combination,
                       solve_matching, compare_measurement, save_result, save_failure, load_result, export_csv)
from . import matching_archive
from .run_archives import new_run, history_dir
from .matching_model import ElegantMatchingModel
from .matching_progress import MatchingProgress, TargetOpticsTable, compact_result_table
from .matching_tracking import optimize_tracking, verify_tracking
from .matching_blackbox_panel import BlackBoxPanel
from . import matching_prfd as prfd
from . import matching_dual_state as dual
from .algorithms.matching_blackbox import SearchOptions
from .matching_tracking_panel import TrackingPanel
from .matching_import import NoValidMeasurement, measurement_from_dict
from .matching_execution import K1Execution, save_execution
from .matching_combine import combination_label, import_scan_baseline, manual_k1, refine_manual_k1
from .matching_combine_workspace import CombineWorkspace


class MatchingWorker(QThread):
    completed = pyqtSignal(object)
    failed = pyqtSignal(object)

    def __init__(self, operation, parent):
        super().__init__(parent)
        self.operation = operation

    def run(self):
        try:
            result = self.operation(self.isInterruptionRequested)
            if not self.isInterruptionRequested():
                self.completed.emit(result)
            else:
                self.failed.emit({"message": "Cancelled", "exception_type": "Cancelled",
                                  "cancelled": True})
        except Exception as exc:
            self.failed.emit({"message": str(exc), "exception_type": type(exc).__name__,
                              "cancelled": isinstance(exc, Cancelled)})


class MatchingWorkspace(QWidget):
    def __init__(self, context, parent=None):
        super().__init__(parent)
        self.context = context
        workflow = context.emit_measure_workflow
        self.owner = parent
        self.worker = None
        self.operation_buttons = []
        self.execution = None
        self.standard_rounds = matching_archive.StandardRounds()
        self.archive_path = None
        self.archive_execution = None
        self.active_execution_record = None
        self.precision_record = None
        self.manual_quads = set()
        self.active_matching_request = None
        self.result = None
        self.previous = None
        self.measured_text = {}
        self.comparison = None
        self.stale = True
        self.provenance = {"kind": "manual"}
        self.loaded_measurement = None
        self.extra_overrides = {}
        self.model = None
        self.design_rows = None
        self.revision = 0
        self.updating = False
        layout = QVBoxLayout(self)
        layout.setContentsMargins(10, 8, 10, 10)
        layout.setSpacing(8)
        self.status = QLabel("Load both planes or use Combine X/Y for separate measurements.")
        self.status.setObjectName("twissStatus")
        self.status.setWordWrap(True)
        layout.addWidget(self.status)
        split = QSplitter(Qt.Horizontal)
        layout.addWidget(split, 1)
        scroll = QScrollArea()
        self.measurement_scroll = scroll
        scroll.setWidgetResizable(True)
        scroll.setFrameShape(QFrame.NoFrame)
        panel = QWidget()
        scroll.setWidget(panel)
        self.input_tabs = QTabWidget()
        self.input_tabs.setMinimumWidth(500)
        self.input_tabs.addTab(scroll, "Measurement")
        self.input_tabs.setTabToolTip(0, "Measurement input and matching target")
        split.addWidget(self.input_tabs)
        left = QVBoxLayout(panel)
        left.setContentsMargins(0, 0, 6, 0)
        left.setSpacing(12)
        self.input_panel = self.input_tabs
        measurement_card = self._card(left, "Measurement input")
        mode_row = QHBoxLayout()
        self.match_mode = QComboBox()
        self.match_mode.addItems(["New match", "Iterative match"])
        mode_row.addWidget(QLabel("Mode"))
        mode_row.addWidget(self.match_mode, 1)
        self.load_previous = QPushButton("Load previous match…")
        self.load_previous.setProperty("compact", "true")
        self.load_previous.clicked.connect(lambda: self.open_archive(as_previous=True))
        mode_row.addWidget(self.load_previous)
        measurement_card.addLayout(mode_row)
        previous_row = QHBoxLayout()
        self.previous_label = QLabel()
        self.previous_label.setWordWrap(True)
        previous_row.addWidget(self.previous_label, 1)
        self.next_round = QPushButton("Next round")
        self.next_round.setProperty("compact", "true")
        self.next_round.setToolTip("Use this result as the previous match and clear measurement and K1 inputs.")
        self.next_round.clicked.connect(self.start_next_round)
        previous_row.addWidget(self.next_round)
        measurement_card.addLayout(previous_row)
        measurement_actions = QHBoxLayout()
        measurement_card.addLayout(measurement_actions)
        load_button = QPushButton("Load Measurement…")
        load_button.clicked.connect(self.load_measurement)
        self.use_result_button = QPushButton("Use Result")
        self.use_result_button.setToolTip("Use valid measurements. Iterative matches can inherit a missing plane.")
        self.use_result_menu = QMenu(self.use_result_button)
        self.use_quad_scan_result_action = self.use_result_menu.addAction("Quad-Scan Result")
        self.use_multi_screen_result_action = self.use_result_menu.addAction("Multi-Screen Result")
        self.use_result_menu.addSeparator()
        self.use_result_menu.addAction("Clear for manual input", self.new_manual_input)
        self.use_quad_scan_result_action.triggered.connect(self.latest_scan)
        self.use_multi_screen_result_action.triggered.connect(self.latest_multi)
        self.use_result_button.setMenu(self.use_result_menu)
        for button in (load_button, self.use_result_button):
            button.setProperty("role", "diagnostic")
            button.setProperty("compact", "true")
            button.setMinimumHeight(30)
            measurement_actions.addWidget(button)
            self.operation_buttons.append(button)
        grid = QGridLayout()
        measurement_card.addLayout(grid)
        target_card = self._card(left, "Matching target")
        target_grid = QGridLayout()
        target_card.addLayout(target_grid)
        self.line = QComboBox()
        self.source = QComboBox()
        self.target = QComboBox()
        for combo in (self.source, self.target):
            combo.setSizePolicy(QSizePolicy.Ignored, QSizePolicy.Fixed)
        self.source_edge = QComboBox(); self.source_edge.addItems(["entrance", "exit"])
        self.target_edge = QComboBox(); self.target_edge.addItems(["exit", "entrance"])
        self.energy = QLineEdit()
        self.tolerance = QLineEdit(str(
            workflow.matching_default_tolerance if workflow else 0.01
        ))
        self.acceptance = QLineEdit(str(
            workflow.matching_remeasurement_tolerance if workflow else 0.01
        ))
        self.edits = {}
        for i, (label, widget) in enumerate([
            ("Model line", self.line), ("Energy [MeV]", self.energy),
            ("Mismatch tolerance (Bmag − 1)", self.tolerance),
        ]):
            field_grid = grid if i < 2 else target_grid
            field_grid.addWidget(QLabel(label), i, 0)
            field_grid.addWidget(widget, i, 1)
        reference_row = QHBoxLayout()
        reference_row.addWidget(QLabel("Measurement"))
        reference_row.addWidget(self.source, 1)
        reference_row.addWidget(QLabel("Boundary"))
        reference_row.addWidget(self.source_edge)
        grid.addLayout(reference_row, 2, 0, 1, 2)
        target_row = QHBoxLayout()
        target_row.addWidget(QLabel("Target"))
        target_row.addWidget(self.target, 1)
        target_row.addWidget(QLabel("Boundary"))
        target_row.addWidget(self.target_edge)
        target_grid.addLayout(target_row, 0, 0, 1, 2)
        target_optics = QGridLayout()
        target_grid.addLayout(target_optics, 1, 0, 1, 2)
        self.target_mode = QComboBox()
        self.target_mode.addItems(["Design", "Custom"])
        self.target_mode.setToolTip("Custom starts with the design values at this boundary.")
        target_optics.addWidget(QLabel("Target Twiss"), 0, 0)
        target_optics.addWidget(self.target_mode, 1, 0, 2, 1)
        self.target_edits = {}
        for column, (key, heading) in enumerate((("beta", "β [m]"), ("alpha", "α")), 2):
            target_optics.addWidget(QLabel(heading), 0, column)
            target_optics.setColumnStretch(column, 1)
            for row, plane in enumerate(("x", "y"), 1):
                if column == 2:
                    target_optics.addWidget(QLabel(plane.upper()), row, 1)
                edit = QLineEdit()
                edit.setMinimumWidth(0)
                edit.setAlignment(Qt.AlignRight)
                edit.setAccessibleName(f"Target {plane.upper()} {heading}")
                edit.setStyleSheet("font-size: 13px; padding: 4px;")
                edit.setReadOnly(True)
                edit.textChanged.connect(self.invalidate)
                edit.textChanged.connect(self.preview_target)
                self.target_edits[plane, key] = edit
                target_optics.addWidget(edit, row, column)
        twiss_grid = QGridLayout()
        grid.addLayout(twiss_grid, 3, 0, 1, 2)
        self.plane_sources = {}
        self.source_heading = QLabel("Source")
        twiss_grid.addWidget(self.source_heading, 0, 1)
        for column, label in ((0, "Plane"), (2, "β [m]"), (3, "α"), (4, "ε [mm mrad]")):
            heading = QLabel(label)
            heading.setProperty("role", "field")
            twiss_grid.addWidget(heading, 0, column)
        for row, plane in enumerate(("x", "y"), 1):
            twiss_grid.addWidget(QLabel(plane.upper()), row, 0)
            combo = QComboBox()
            combo.addItems(["Measured", "Previous"])
            combo.setAccessibleName(plane.upper() + " input source")
            self.plane_sources[plane] = combo
            twiss_grid.addWidget(combo, row, 1)
            combo.currentIndexChanged.connect(self.sources_changed)
            for column, field in enumerate(("beta", "alpha", "emittance"), 2):
                edit = QLineEdit()
                edit.setMinimumWidth(0)
                edit.setSizePolicy(QSizePolicy.Ignored, QSizePolicy.Fixed)
                edit.setAlignment(Qt.AlignRight)
                edit.setStyleSheet("font-size: 13px; padding: 4px;")
                edit.setToolTip(f"{plane.upper()} · " + ("β [m]" if field == "beta" else
                                "α" if field == "alpha" else "Geometric ε [mm mrad]"))
                self.edits[plane, field] = edit
                twiss_grid.addWidget(edit, row, column)
                twiss_grid.setColumnStretch(column, 1)
        self.reference_label = QLabel()
        self.reference_label.setWordWrap(True)
        measurement_card.addWidget(self.reference_label)
        self.upstream_confirmed = QCheckBox("Upstream beam conditions are unchanged")
        self.upstream_confirmed.toggled.connect(self.invalidate)
        measurement_card.addWidget(self.upstream_confirmed)
        self.match_mode.currentIndexChanged.connect(self.mode_changed)
        self.update_iteration_controls()
        self.envelopes = {}
        self.envelope_button = QPushButton("Beam size limits… · None")
        self.envelope_button.setProperty("role", "diagnostic")
        self.envelope_button.setProperty("compact", "true")
        self.envelope_button.clicked.connect(self.edit_envelope_limits)
        target_grid.addWidget(self.envelope_button, 3, 0, 1, 2)
        for plane in ("x", "y"):
            default_mm = (
                workflow.matching_default_envelope_mm.get(plane) if workflow else None
            )
            edit = QLineEdit("" if default_mm is None else str(default_mm), self)
            edit.hide()
            edit.textChanged.connect(self.update_envelope_summary)
            self.envelopes[plane] = edit
        left.addStretch()
        magnet_scroll = QScrollArea()
        magnet_scroll.setWidgetResizable(True)
        magnet_scroll.setFrameShape(QFrame.NoFrame)
        self.input_scroll = magnet_scroll
        magnet_panel = QWidget()
        magnet_scroll.setWidget(magnet_panel)
        magnet_layout = QVBoxLayout(magnet_panel)
        magnet_layout.setContentsMargins(0, 0, 6, 0)
        self.input_tabs.addTab(magnet_scroll, "Magnets && limits")
        self.combine = CombineWorkspace(self)
        self.input_tabs.addTab(self.combine, "Combine X/Y")
        magnet_card = self._card(magnet_layout, "Magnet snapshot & limits",
                                 "K1 [m⁻²] · Set device bounds and max |ΔK1|; scan limits are not used.")
        self._buttons(magnet_card, [("Read current K1 snapshot", self.current_snapshot)])
        self.snapshot_button = self.operation_buttons[-1]
        self.scan_k1_hint = QLabel()
        self.scan_k1_hint.setWordWrap(True)
        self.scan_k1_hint.hide()
        magnet_card.addWidget(self.scan_k1_hint)
        preset_row = QHBoxLayout(); magnet_card.addLayout(preset_row)
        self.presets = QComboBox(); preset_row.addWidget(self.presets, 1)
        preset = QPushButton("Select group"); preset.setProperty("compact", "true"); preset.clicked.connect(self.select_group); preset_row.addWidget(preset)
        self.table = QTableWidget(0, 6)
        self.table.setHorizontalHeaderLabels(["Use", "Quad", "Working K1", "Lower", "Upper", "Max |Δ|"])
        self.table.horizontalHeader().setSectionResizeMode(QHeaderView.Stretch)
        self.table.setMinimumHeight(230)
        self.table.verticalHeader().hide()
        self.table.horizontalHeader().setSectionResizeMode(0, QHeaderView.ResizeToContents)
        self.table.horizontalHeader().setSectionResizeMode(1, QHeaderView.ResizeToContents)
        self.table.setSelectionBehavior(QAbstractItemView.SelectItems)
        self.table.setAlternatingRowColors(True)
        self.table.horizontalHeaderItem(5).setText("Max |ΔK1|")
        magnet_card.addWidget(self.table, 1)
        self.calculate = QPushButton("Calculate suggestion")
        self.calculate.setProperty("role", "primary")
        self.calculate.clicked.connect(self.calculate_match)
        self.result_tabs = QTabWidget()
        split.addWidget(self.result_tabs)
        right = QWidget()
        self.result_tabs.addTab(right, "Matching result")
        right_layout = QVBoxLayout(right)
        right_layout.setContentsMargins(6, 0, 0, 0)
        right_layout.setSpacing(8)
        self.target_heading = QLabel("Target Twiss")
        self.target_settings = QPushButton("Target settings…")
        self.target_settings.setProperty("compact", "true")
        self.target_settings.setToolTip("Go to Measurement to select Design or enter a Custom target.")
        self.target_settings.clicked.connect(self.open_target_settings)
        self.operation_buttons.append(self.target_settings)
        optics_card = self._card(right_layout, self.target_heading, action=self.target_settings)
        optics_card.setSpacing(6)
        self.target_table = TargetOpticsTable()
        optics_card.addWidget(self.target_table)
        self.figure = Figure(figsize=(7, 3.5), tight_layout={"pad": 0.65, "rect": (0, 0, 1, 0.89)})
        self.canvas = FigureCanvasQTAgg(self.figure)
        self.canvas.setMinimumHeight(200)
        self.canvas.setSizePolicy(QSizePolicy.Ignored, QSizePolicy.Expanding)
        optics_card.addWidget(self.canvas, 1)
        self.results_table = QTableWidget(0, 4)
        self.results_table.setHorizontalHeaderLabels(["Quad", "Working K1", "Suggested K1", "ΔK1"])
        compact_result_table(self.results_table)
        self.results_table.setMinimumHeight(120)
        self.results_table.setMaximumHeight(160)
        self.results_table.setToolTip("K1 and ΔK1 in m⁻²")
        optics_card.addWidget(self.results_table)
        self._buttons(optics_card, [("Save JSON", self.save), ("Export K1 CSV", self.export),
                                     ("Open matching archive", self.open_archive)])
        execution_scroll = QScrollArea()
        execution_scroll.setWidgetResizable(True)
        execution_scroll.setFrameShape(QFrame.NoFrame)
        execution_panel = QWidget()
        execution_scroll.setWidget(execution_panel)
        execution_layout = QVBoxLayout(execution_panel)
        execution_layout.setContentsMargins(6, 0, 0, 0)
        execution_layout.setSpacing(10)
        self.result_tabs.addTab(execution_scroll, "Apply && verify")
        self.tracking_panel = None
        self.blackbox_panel = None
        self.vm_snapshot = None
        self.vm_copy = self.vm_folder = None
        self.vm_applied = False
        self.vm_paused = Event()
        self.optimizing = False
        self.tracking_active = False
        if context.machine.id == "half" and context.control_backend.name == "vm":
            self.tracking_panel = TrackingPanel()
            self.result_tabs.addTab(self.tracking_panel, "VM Tracking")
            self.blackbox_panel = BlackBoxPanel()
            self.blackbox_panel.run.clicked.connect(self.optimize_suggestion)
            self.blackbox_panel.feedback.currentIndexChanged.connect(self.switch_feedback)
            self.blackbox_panel.load_vm.clicked.connect(self.load_vm_qt)
            self.blackbox_panel.pause.clicked.connect(self.pause_vm)
            self.blackbox_panel.stop.clicked.connect(self.stop)
            self.blackbox_panel.apply_best.clicked.connect(lambda: self.replay_vm(True))
            self.blackbox_panel.restore.clicked.connect(lambda: self.replay_vm(False))
            for spin in (self.blackbox_panel.radius, self.blackbox_panel.margin, self.blackbox_panel.budget):
                spin.valueChanged.connect(self.vm_options_changed)
            self.result_tabs.addTab(self.blackbox_panel, "Black box")
        self.progress = MatchingProgress()
        self.result_tabs.addTab(self.progress, "Progress")
        for tabs in (self.input_tabs, self.result_tabs):
            tabs.setElideMode(Qt.ElideNone)
            tabs.setUsesScrollButtons(True)
            tabs.tabBar().setExpanding(False)
        execution_card = self._card(execution_layout, "Apply & restore",
                                    "Apply writes K1 to the displayed backend. Energy settings remain unchanged.")
        self.input_summary = QLabel()
        self.input_summary.setWordWrap(True)
        self.input_summary.hide()
        execution_card.addWidget(self.input_summary)
        self.step_summary = QLabel()
        self.step_summary.setWordWrap(True)
        execution_card.addWidget(self.step_summary)
        self.consistency_button = QPushButton("Entrance consistency")
        self.consistency_button.setCheckable(True)
        self.consistency_button.hide()
        execution_card.addWidget(self.consistency_button)
        self.consistency_label = QLabel()
        self.consistency_label.setWordWrap(True)
        self.consistency_label.hide()
        self.consistency_button.toggled.connect(self.consistency_label.setVisible)
        execution_card.addWidget(self.consistency_label)
        execution_row = QHBoxLayout(); execution_card.addLayout(execution_row)
        self.apply_button = QPushButton("Apply suggested K1")
        self.restore_button = QPushButton("Restore previous K1")
        self.apply_button.setProperty("role", "control")
        self.restore_button.setProperty("role", "danger")
        self.apply_button.clicked.connect(self.apply_suggestion)
        self.restore_button.clicked.connect(self.restore_previous)
        execution_row.addWidget(self.apply_button); execution_row.addWidget(self.restore_button)
        self.execution_label = QLabel("No K1 application. Energy settings remain unchanged.")
        self.execution_label.setWordWrap(True); execution_card.addWidget(self.execution_label)
        self.precision_button = QPushButton("Recalculate with readbacks")
        self.precision_button.setToolTip("Recompute the suggestion using the displayed K1 readings. No writes.")
        self.precision_button.hide()
        self.precision_button.clicked.connect(self.recalculate_with_readbacks)
        execution_card.addWidget(self.precision_button)
        comparison_card = self._card(execution_layout, "Verify with remeasurement",
                                     "Requires a calibrated model. Twiss does not certify orbit, losses, dispersion or coupling.")
        acceptance_row = QHBoxLayout(); comparison_card.addLayout(acceptance_row)
        acceptance_row.addWidget(QLabel("Remeasurement Bmag − 1 tolerance")); acceptance_row.addWidget(self.acceptance)
        self._buttons(comparison_card, [("Compare measurement JSON", self.compare_file),
                                     ("Compare edited inputs", self.compare_inputs)])
        self.comparison_label = QLabel("No remeasurement. Acceptance tolerance is user-defined.")
        self.comparison_label.setWordWrap(True); comparison_card.addWidget(self.comparison_label)
        self.optics_comparison = TargetOpticsTable()
        self.optics_comparison.hide()
        comparison_card.addWidget(self.optics_comparison)
        self.scan_details = QCheckBox("Show A scan optics")
        self.scan_comparison = QLabel()
        self.scan_comparison.setWordWrap(True)
        self.scan_details.toggled.connect(self.scan_comparison.setVisible)
        self.scan_details.hide()
        self.scan_comparison.hide()
        comparison_card.addWidget(self.scan_details)
        comparison_card.addWidget(self.scan_comparison)
        execution_layout.addStretch()
        split.setChildrenCollapsible(False)
        split.setStretchFactor(0, 2)
        split.setStretchFactor(1, 3)
        split.setSizes([560, 840])
        self.cancel = QPushButton("Cancel calculation")
        self.cancel.setProperty("role", "danger")
        self.cancel.clicked.connect(self.stop); self.cancel.setEnabled(False)
        actions = QHBoxLayout()
        self.step_fraction = QComboBox()
        for fraction in (1., .5, .25):
            self.step_fraction.addItem(f"{fraction:.0%}", fraction)
        self.step_fraction.setToolTip("Fraction of each optimized ΔK1. Recalculate to update optics and K1.")
        self.step_fraction.currentIndexChanged.connect(self.invalidate)
        actions.addStretch()
        self.step_label = QLabel("Step fraction")
        actions.addWidget(self.step_label)
        actions.addWidget(self.step_fraction)
        actions.addWidget(self.calculate)
        if self.tracking_panel:
            self.verify_button = QPushButton("Verify Tracking")
            self.verify_button.setToolTip("Replay the matching snapshot and suggestion with HALF VM particles. No PV access.")
            self.verify_button.clicked.connect(self.verify_suggestion)
            actions.addWidget(self.verify_button)
        actions.addWidget(self.cancel)
        actions.setContentsMargins(0, 0, 0, 0)
        layout.addLayout(actions)
        self.line.currentIndexChanged.connect(self.change_line)
        if self.blackbox_panel:
            self.result_tabs.currentChanged.connect(self.update_vm_layout)
        for widget in (self.source, self.source_edge):
            widget.currentIndexChanged.connect(self.sources_changed)
        for widget in (self.target, self.target_edge):
            widget.currentIndexChanged.connect(self.target_changed)
        self.target_mode.currentIndexChanged.connect(self.target_mode_changed)
        for edit in [self.energy, self.tolerance, *self.edits.values(), *self.envelopes.values()]:
            edit.textChanged.connect(self.invalidate)
        self.table.itemChanged.connect(self.magnet_edited)
        try:
            backend = build_model_backend(context)
            self.line.blockSignals(True)
            for line in backend.get_model_lines():
                self.line.addItem(line.name, line.name)
            default = self.line.findData(backend.line_name)
            self.line.setCurrentIndex(max(0, default))
            self.line.blockSignals(False)
            self.change_line()
        except Exception as exc:
            self.status.setText("Model unavailable: " + str(exc)); self.calculate.setEnabled(False)
        self.timer = QTimer(self); self.timer.setInterval(3000)
        self.timer.timeout.connect(self.check_model); self.timer.start()
        self.plot_palette = {"plot_bg": "#ffffff", "plot_card_bg": "#ffffff",
                             "plot_text": "#333333", "plot_grid": "#dddddd"}
        self.apply_theme(self.plot_palette)
        paths = resolve_app_runtime_paths(Path(__file__).resolve().parent, self.context)
        self.execution_runs = paths["runs_dir"]
        self.execution_latest = self.execution_runs.parent / "matching_execution_latest.json"
        if self.execution_latest.exists():
            try:
                self.execution = json.loads(self.execution_latest.read_text())
                self.validate_execution_identity(self.execution)
                self.execution_label.setText("Previous K1 operation: " + self.execution["status"])
            except Exception as exc:
                self.execution = None
                self.execution_label.setText("Could not load previous K1 operation: " + str(exc))
        self.update_execution_buttons()

    def apply_theme(self, palette):
        self.plot_palette = palette
        if self.tracking_panel:
            self.tracking_panel.apply_theme(palette)
            self.blackbox_panel.apply_theme(palette)
        self.figure.patch.set_facecolor(palette["plot_card_bg"])
        if not self.figure.axes:
            axes = self.figure.add_subplot(111)
            axes.set_axis_off()
            axes.text(0.5, 0.5, "Calculate a suggestion to compare optics",
                      ha="center", va="center", transform=axes.transAxes)
        for axes in self.figure.axes:
            axes.set_facecolor(palette["plot_bg"])
            axes.tick_params(colors=palette["plot_text"], labelsize=8)
            axes.xaxis.label.set_color(palette["plot_text"])
            axes.yaxis.label.set_color(palette["plot_text"])
            for text in axes.texts: text.set_color(palette["plot_text"])
            for spine in axes.spines.values(): spine.set_color(palette["plot_grid"])
            legend = axes.get_legend()
            if legend:
                legend.get_frame().set_facecolor(palette["plot_bg"])
                for text in legend.get_texts(): text.set_color(palette["plot_text"])
        self.canvas.draw_idle()

    def _card(self, layout, title, description=None, *, action=None):
        card = QFrame(self)
        card.setObjectName("plotCard")
        content = QVBoxLayout(card)
        content.setContentsMargins(12, 10, 12, 12)
        content.setSpacing(8)
        heading = title if isinstance(title, QLabel) else QLabel(title)
        heading.setObjectName("panelTitle")
        font = heading.font()
        font.setBold(True)
        font.setPointSize(font.pointSize() + 1)
        heading.setFont(font)
        if action is None:
            content.addWidget(heading)
        else:
            row = QHBoxLayout()
            row.addWidget(heading, 1)
            row.addWidget(action)
            content.addLayout(row)
        if description:
            hint = QLabel(description)
            hint.setProperty("role", "field")
            hint.setWordWrap(True)
            content.addWidget(hint)
        layout.addWidget(card)
        return content

    def _buttons(self, layout, buttons):
        row = QHBoxLayout(); layout.addLayout(row)
        for text, callback in buttons:
            button = QPushButton(text)
            button.setProperty("role", "diagnostic")
            button.setProperty("compact", "true")
            button.setMinimumHeight(30)
            button.clicked.connect(callback); row.addWidget(button)
            self.operation_buttons.append(button)

    def update_envelope_summary(self):
        limits = [f"{plane.upper()} ≤ {edit.text().strip()} mm"
                  for plane, edit in self.envelopes.items() if edit.text().strip()]
        summary = ", ".join(limits) if limits else "None"
        self.envelope_button.setText("Beam size limits… · " + summary)
        self.envelope_button.setToolTip("Optional RMS (1σ) limits along the matching path. " + summary)

    def edit_envelope_limits(self):
        dialog = QDialog(self)
        dialog.setWindowTitle("Beam size limits")
        layout = QVBoxLayout(dialog)
        note = QLabel("Optional RMS (1σ) limits along the matching path. Leave blank for no limit.")
        note.setWordWrap(True)
        layout.addWidget(note)
        grid = QGridLayout()
        layout.addLayout(grid)
        edits = {}
        for row, (plane, current) in enumerate(self.envelopes.items()):
            edit = QLineEdit(current.text())
            edit.setPlaceholderText("No limit")
            edits[plane] = edit
            grid.addWidget(QLabel(plane.upper() + " max RMS [mm]"), row, 0)
            grid.addWidget(edit, row, 1)
        buttons = QDialogButtonBox(QDialogButtonBox.Ok | QDialogButtonBox.Cancel)
        layout.addWidget(buttons)

        def accept():
            for plane, edit in edits.items():
                raw = edit.text().strip()
                if not raw:
                    continue
                try:
                    value = float(raw)
                    if not math.isfinite(value) or value <= 0:
                        raise ValueError
                except ValueError:
                    QMessageBox.warning(dialog, "Beam size limits",
                                        f"{plane.upper()} max RMS must be a positive finite number, or blank.")
                    edit.setFocus()
                    edit.selectAll()
                    return
            dialog.accept()

        buttons.accepted.connect(accept)
        buttons.rejected.connect(dialog.reject)
        if dialog.exec_() == QDialog.Accepted:
            for plane, edit in edits.items():
                self.envelopes[plane].setText(edit.text().strip())
        dialog.deleteLater()

    def error(self, message):
        self.status.setText(str(message))
        QMessageBox.warning(self, "Twiss Matching", str(message))

    def magnet_edited(self, item):
        if not self.updating and item.column() == 2:
            self.manual_quads.add(self.table.item(item.row(), 1).text())
            if self.combine.result:
                self.combine.update_working()
        self.invalidate()

    def invalidate(self, *_):
        if self.updating:
            return
        if self.precision_record:
            self.execution_label.setText("Inputs changed. Calculate a new suggestion.")
        self.precision_record = None
        self.precision_button.hide()
        self.revision += 1
        self.stale = True
        if self.tracking_panel:
            self.release_vm()
            self.tracking_panel.clear()
            self.blackbox_panel.clear("VM snapshot loaded · Check QT06 exit and selected QT limits."
                                      if self.blackbox_panel.prfd and self.vm_snapshot else None)
        self.update_execution_buttons()
        if self.result:
            self.set_result_heading()
            self.status.setText("Suggestion is stale: inputs changed. Recalculate before exporting K1.")

    def check_model(self):
        if self.worker and self.worker.isRunning():
            return
        if self.model and self.result and not self.stale:
            try:
                self.model.assert_unchanged(self.result.model["fingerprint"])
            except Exception as exc:
                self.invalidate(); self.status.setText(str(exc))

    def showEvent(self, event):
        super().showEvent(event)
        self.preview_design()

    def preview_design(self):
        if self.model is None or self.design_rows is not None or not self.isVisible():
            return
        if self.worker and self.worker.isRunning():
            return

        def loaded(rows):
            self.design_rows = rows
            if self.target_mode.currentText() == "Design":
                self.fill_target()

        def failed(failure):
            self.status.setText("Design preview unavailable. " + failure["message"])
            for edit in self.target_edits.values():
                edit.setPlaceholderText("Unavailable")

        for edit in self.target_edits.values():
            edit.setPlaceholderText("Loading…")
        self.run_task(lambda cancel: self.model.design_boundaries(), loaded, failed)

    def fill_target(self, values=None):
        if values is None and self.design_rows is not None:
            point = Point(self.target.currentText(), self.target_edge.currentText())
            values = self.design_rows[self.model.position(point)]
        for (plane, key), edit in self.target_edits.items():
            edit.blockSignals(True)
            edit.setText("" if values is None else f"{getattr(values[plane], key):.12g}")
            edit.setCursorPosition(0)
            edit.setPlaceholderText("Unavailable" if edit.isReadOnly() else "Required")
            edit.blockSignals(False)
        self.preview_target()

    def open_target_settings(self):
        self.input_tabs.setCurrentWidget(self.measurement_scroll)
        self.target_mode.setFocus()
        self.measurement_scroll.ensureWidgetVisible(self.target_mode, 0, 90)

    def preview_target(self):
        values = {}
        for field, edit in self.target_edits.items():
            try:
                value = float(edit.text())
                values[field] = value if math.isfinite(value) and (field[1] != "beta" or value > 0) else None
            except ValueError:
                values[field] = None
        # Combine shows the pending settings even while the previous result is displayed.
        self.combine.update_target(values)
        if self.result:
            return
        self.target_heading.setText(
            f"Target Twiss · {self.target.currentText()} {self.target_edge.currentText()} · {self.line.currentText()}")
        self.target_table.preview(self.target_mode.currentText(), values)

    def set_result_heading(self):
        target = self.result.request["target"]
        line = self.result.request["measurement"]["line"]
        prefix = "Previous result" if self.stale else "Target Twiss"
        heading = f"{prefix} · {target['element']} {target['edge']} · {line}"
        if self.comparison and self.comparison.get("basis") == "working":
            heading += " · Execution unverified"
        self.target_heading.setText(heading)

    def target_changed(self):
        if self.updating:
            return
        if self.target_mode.currentText() == "Design":
            self.fill_target()
            self.invalidate()
        else:
            self.target_mode.setCurrentText("Design")

    def target_mode_changed(self):
        design = self.target_mode.currentText() == "Design"
        for edit in self.target_edits.values():
            edit.setReadOnly(design)
            edit.setPlaceholderText("Unavailable" if design else "Required")
        if design:
            self.fill_target()
        else:
            self.preview_target()
        self.invalidate()

    def custom_target(self):
        if self.target_mode.currentText() == "Design":
            return None
        targets = {}
        for plane in ("x", "y"):
            values = {}
            for key, label in (("beta", "β [m]"), ("alpha", "α")):
                edit = self.target_edits[plane, key]
                try:
                    value = float(edit.text())
                    if not math.isfinite(value) or (key == "beta" and value <= 0):
                        raise ValueError
                except ValueError:
                    self.input_tabs.setCurrentIndex(0)
                    edit.setFocus()
                    edit.selectAll()
                    required = "a positive finite number" if key == "beta" else "a finite number"
                    raise ValueError(f"Target {plane.upper()} {label} must be {required}.") from None
                values[key] = value
            targets[plane] = TwissTarget(**values)
        return targets

    def change_line(self):
        self.vm_snapshot = None
        try:
            model = ElegantMatchingModel(build_model_backend(self.context, line_name=self.line.currentData()))
            self.model = model
            self.combine.reset()
            self.design_rows = None
            self.extra_overrides = {}
            self.updating = True
            self.previous = None
            self.match_mode.setCurrentIndex(0)
            self.clear_measurement()
            for combo in (self.source, self.target):
                combo.clear(); combo.addItems([n for n in model.names if model.names.count(n) == 1])
            quads = [n for n in model.names if model.elements[n]["TYPE"].upper() == "QUAD"]
            self.table.setRowCount(len(quads))
            for r, name in enumerate(quads):
                check = QTableWidgetItem(); check.setCheckState(Qt.Unchecked)
                self.table.setItem(r, 0, check)
                item = QTableWidgetItem(name); item.setFlags(item.flags() & ~Qt.ItemIsEditable)
                self.table.setItem(r, 1, item)
                for c in range(2, 6): self.table.setItem(r, c, QTableWidgetItem(""))
                element = next((e for e in self.context.profile.elements if e.id == name), None)
                # Only explicitly named K1 bounds, never scan presets or current limits.
                k1 = dict(element.limits_for("K1")) if element else {}
                if isinstance(k1, dict):
                    for c, key, alias in ((3, "lower", "low"), (4, "upper", "high"), (5, "max_change", "max_change")):
                        value = k1.get(key, k1.get(alias))
                        if value is not None: self.table.item(r, c).setText(str(value))
            self.presets.clear()
            workflow = self.context.emit_measure_workflow
            groups = (
                workflow.matching_magnet_groups
                if workflow and workflow.matching_magnet_groups
                else (
                    tuple(f"QL{i:02d}" for i in range(7, 13)),
                    tuple(f"QT{i:02d}" for i in range(1, 7)),
                )
            )
            for names in groups:
                if set(names) <= set(quads): self.presets.addItem(names[0] + "–" + names[-1], names)
            self.updating = False
            self.update_iteration_controls()
            self.target_changed()
            self.preview_design()
        except Exception as exc:
            self.updating = False; self.model = None; self.status.setText(str(exc))

    def select_group(self):
        names = self.presets.currentData()
        if not names: return
        for r in range(self.table.rowCount()):
            self.table.item(r, 0).setCheckState(Qt.Checked if self.table.item(r, 1).text() in names else Qt.Unchecked)
        self.target.setCurrentText(names[-1]); self.target_edge.setCurrentText("exit")
        row = next(r for r in range(self.table.rowCount()) if self.table.item(r, 1).text() == names[0])
        self.table.scrollToItem(self.table.item(row, 1))

    def overrides(self):
        result = deepcopy(self.extra_overrides)
        for r in range(self.table.rowCount()):
            text = self.table.item(r, 2).text().strip()
            if text: result.setdefault(self.table.item(r, 1).text(), {})["K1"] = float(text)
        return result

    @property
    def iterative(self):
        return self.match_mode.currentIndex() == 1

    def clear_measurement(self):
        self.manual_quads.clear()
        self.provenance = {"kind": "manual"}
        self.scan_k1_hint.hide()
        self.loaded_measurement = None
        self.extra_overrides = {}
        self.measured_text.clear()
        self.upstream_confirmed.setChecked(False)
        for combo in self.plane_sources.values():
            combo.setCurrentIndex(0)
        for edit in self.edits.values():
            edit.setReadOnly(False)
            edit.clear()
        for row in range(self.table.rowCount()):
            self.table.item(row, 2).setText("")

    def new_manual_input(self):
        self.updating = True
        self.clear_measurement()
        self.energy.clear()
        self.updating = False
        self.sources_changed()
        self.status.setText("Enter a reference, kinetic energy, Twiss values and the corresponding K1.")

    def mode_changed(self):
        if self.updating:
            return
        if self.iterative:
            self.begin_iteration()
        else:
            self.previous = None
            if self.combine.round:
                self.combine.reset()
            for combo in self.plane_sources.values():
                combo.setCurrentIndex(0)
            self.sources_changed()

    def start_next_round(self):
        if self.iterative:
            self.begin_iteration()
        else:
            self.match_mode.setCurrentIndex(1)

    def begin_iteration(self, *, restore=True):
        """Use the displayed result as parent, without reusing its measurement or K1."""
        self.invalidate()
        self.previous = None
        self.updating = True
        try:
            self.clear_measurement()
            if self.result is None:
                self.status.setText("Load a previous match to begin an iteration.")
                return
            ref = IterationReference.from_result(self.result, self.comparison)
            if (ref.machine, ref.backend, ref.line) != (
                    self.context.profile.machine.id, self.context.control_backend.name, self.line.currentData()):
                raise ValueError("Previous match machine/backend/line differs from this workspace")
            self.model.assert_unchanged(ref.fingerprint)
            if restore:
                self.restore_settings(self.result)
            point = self.result.request["measurement"]["point"]
            self.source.setCurrentText(point["element"])
            self.source_edge.setCurrentText(point["edge"])
            self.energy.clear()
            self.previous = ref
            self.status.setText("Load a new measurement and supply its actual K1 snapshot.")
        except Exception as exc:
            self.status.setText(str(exc))
        finally:
            self.updating = False
            self.update_iteration_controls()
        if self.previous and self.combine.round:
            self.combine.begin_round()
            self.input_tabs.setCurrentWidget(self.combine)

    def update_iteration_controls(self):
        ref = self.previous
        combination = self.provenance.get("combination")
        for widget in (self.load_previous, self.previous_label, self.source_heading,
                       self.reference_label, *self.plane_sources.values()):
            widget.setVisible(self.iterative)
        self.next_round.setVisible(bool(self.result and
                                        (not ref or ref.record_id != self.result.record_id)))
        if not self.iterative and self.result:
            self.previous_label.show()
            self.previous_label.setText(f"Round {self.result.round_number} · {self.result.start['element']} entrance")
        else:
            self.previous_label.setText(
                f"Previous · Round {ref.round_number} · {ref.start.element} entrance"
                if ref else "No previous match selected")
        self.previous_label.setToolTip(ref.record_id if ref else "")
        descriptions = []
        inherited = False
        for p, combo in self.plane_sources.items():
            reconstructed = combination and p != combination["output"]
            combo.setItemText(0, "Reconstructed" if reconstructed else "Measured")
            combo.model().item(1).setEnabled(ref is not None and not combination)
            if ref and combo.currentIndex() == 1:
                inherited = True
                origin = ref.sources[p]
                kind = origin.get("origin_source", origin["source"])
                detail = "reconstructed, " if kind == "reconstructed" else ""
                descriptions.append(f"{p.upper()} · {ref.start.element} entrance · inherited from "
                                    f"round {origin['round_number']} ({detail}{origin['measured_at'] or 'time unknown'})")
            else:
                descriptions.append(f"{p.upper()} · {self.source.currentText()} {self.source_edge.currentText()} · "
                                    + combo.itemText(0).lower())
        if combination:
            descriptions = [combination_label(combination)]
            self.reference_label.show()
        self.reference_label.setText("\n".join(descriptions))
        self.upstream_confirmed.setVisible(inherited)
        if ref:
            self.upstream_confirmed.setText(f"Beam entering {ref.start.element} is unchanged")

    def sources_changed(self):
        if self.updating:
            return
        self.updating = True
        self.upstream_confirmed.setChecked(False)
        for (p, key), edit in self.edits.items():
            inherit = self.iterative and self.previous is not None and self.plane_sources[p].currentIndex() == 1
            if inherit and not edit.isReadOnly():
                self.measured_text[p, key] = edit.text()
                edit.setText(self.twiss_text(self.previous.planes[p], key))
            elif not inherit and edit.isReadOnly():
                edit.setText(self.measured_text.pop((p, key), ""))
            edit.setReadOnly(inherit)
            edit.setCursorPosition(0)
        self.updating = False
        self.update_iteration_controls()
        self.invalidate()

    @staticmethod
    def twiss_text(twiss, key):
        value = getattr(twiss, key) * (1e6 if key == "emittance" else 1)
        return f"{value:.6g}"

    def measurement(self, *, plane=None):
        model = self.model
        if model is None: raise ValueError("Model unavailable")
        planes = {}
        loaded = self.loaded_measurement
        edited = set()
        for p, combo in self.plane_sources.items():
            if plane and plane != p:
                continue
            if self.iterative and combo.currentIndex() == 1:
                continue
            try:
                # Compact display must not round the beam matrix used by the solver.
                original = loaded.planes.get(p) if loaded else None
                values = {}
                for key in ("beta", "alpha", "emittance"):
                    text = self.edits[p, key].text()
                    if original and text == self.twiss_text(original, key):
                        values[key] = getattr(original, key)
                    else:
                        values[key] = float(text) * (1e-6 if key == "emittance" else 1)
                        edited.add(p)
                planes[p] = Twiss(**values)
            except ValueError as exc:
                raise ValueError(f"Enter valid measured β, α and ε for {p.upper()}.") from exc
        if not planes:
            raise ValueError("At least one newly measured plane is required")
        provenance = deepcopy(self.provenance)
        provenance.pop("declaration_at", None)
        provenance["state_assumption"] = ("selected_combined_optics" if provenance.get("combination")
                                          else "matching_immediately_after_measurement")
        provenance["entered_values"] = {p: asdict(t) for p, t in planes.items()}
        if edited:
            provenance["kind"] = "manual_or_edited"
            provenance["edited_planes"] = sorted(edited)
        uncertainty = provenance.pop("uncertainty", None)
        if uncertainty and not edited:
            provenance["uncertainty"] = {p: uncertainty[p] for p in planes if p in uncertainty}
        overrides = self.overrides()
        if self.manual_quads or "manual_k1" in provenance or provenance.get("combination"):
            provenance["manual_k1"] = {q: fields["K1"] for q, fields in overrides.items()
                                       if q in self.manual_quads and "K1" in fields}
        if (self.combine.round and self.combine.result
                and provenance.get("dual_state", {}).get("id") == self.combine.round.id):
            provenance["working_point"] = self.combine.current_point()
        value = MeasurementBaseline(Point(self.source.currentText(), self.source_edge.currentText()),
            float(self.energy.text()), planes, self.context.profile.machine.id,
            self.context.control_backend.name, self.line.currentData(), overrides, provenance,
            # Keep the archive/solver field compatible; the GUI assumes matching
            # follows measurement, rather than requesting a manual declaration.
            same_state_declared=True)
        value.validate(allow_partial=self.iterative or bool(plane))
        check_combination(model, value)
        return value

    def populate(self, measurement, *, same_round=False):
        check_combination(self.model, measurement)
        if measurement.machine != self.context.profile.machine.id or measurement.backend != self.context.control_backend.name:
            raise ValueError("Measurement machine/control backend differs from this workspace")
        if self.source.findText(measurement.point.element) < 0:
            raise ValueError("Measurement reference is not on this line")
        if len(measurement.planes) < 2 and not (self.iterative and self.previous):
            raise ValueError("Load a previous match before using a single-plane measurement")
        if (not same_round and self.iterative and self.result and self.previous
                and self.previous.record_id != self.result.record_id):
            self.begin_iteration(restore=False)
            if not self.previous:
                raise ValueError("Cannot use this result as the next iteration reference")
        self.updating = True
        self.clear_measurement()
        self.source.setCurrentText(measurement.point.element); self.source_edge.setCurrentText(measurement.point.edge)
        self.energy.setText(str(measurement.energy_mev))
        for p, combo in self.plane_sources.items():
            if p not in measurement.planes:
                combo.setCurrentIndex(1)
                continue
            for key in ("beta", "alpha", "emittance"):
                self.edits[p, key].setText(self.twiss_text(measurement.planes[p], key))
        self.provenance = deepcopy(measurement.provenance)
        self.manual_quads = set(manual_k1(measurement))
        self.loaded_measurement = deepcopy(measurement)
        if self.provenance.get("dual_state") and self.provenance.get("combination"):
            name = measurement.point.element
            reference = self.provenance["combination"]["inputs"]["x"]
            scan_k1 = reference["overrides"].get(name, {}).get("K1")
            if scan_k1 is not None:
                self.scan_k1_hint.setText(
                    f"{name} · A pre-scan K1 {scan_k1} m⁻². Matching uses Working K1 ± Max |ΔK1| "
                    "within Lower / Upper.")
                self.scan_k1_hint.show()
        self.extra_overrides = {name: {k: v for k, v in fields.items() if k != "K1"}
                                for name, fields in measurement.overrides.items()}
        for r in range(self.table.rowCount()):
            k1 = measurement.overrides.get(self.table.item(r, 1).text(), {}).get("K1")
            self.table.item(r, 2).setText("" if k1 is None else str(k1))
        self.updating = False
        self.sources_changed()
        if self.provenance.get("combination"):
            self.status.setText(combination_label(self.provenance["combination"]) +
                                ". Verify the selected optics before matching. No K1 changed.")
        elif self.provenance.get("k1_supplements"):
            self.status.setText("Measurement and archived K1 snapshot loaded. Verify the selected optics.")
        else:
            self.status.setText("Measurement loaded. Supply any missing K1 from the same measurement state.")

    def import_inputs(self, payload, *, comparison=False):
        if (self.iterative or comparison) and payload.get("schema") == "emit_matching_v1":
            raise ValueError("Load matching archives as previous matches. Supply a new scan or measurement here.")
        try:
            if self.model is None:
                raise ValueError("Select a model line before importing a measurement")
            measurement = import_scan_baseline(self.model, payload, allow_partial=self.iterative or comparison)
        except NoValidMeasurement:
            # Do not leave a preceding scan in the form as apparent new feedback.
            self.updating = True
            self.clear_measurement()
            self.updating = False
            self.sources_changed()
            raise
        if comparison and len(measurement.planes) == 1 and not self.iterative:
            self.match_mode.setCurrentIndex(1)
        self.populate(measurement)

    def load_measurement(self):
        path, _ = QFileDialog.getOpenFileName(self, "Measurement / scan metadata JSON", str(self.execution_runs), "JSON (*.json)")
        if path:
            try: self.import_inputs(json.loads(Path(path).read_text()))
            except Exception as exc: self.error(exc)

    def scan_payload(self):
        parent = self.owner
        metadata = deepcopy(parent.loaded_scan_metadata or parent.pending_scan_metadata or {})
        metadata["fit_summary"] = deepcopy(parent.latest_emit_fit_summary or {})
        metadata["quad"] = parent._latest_fit_source_quad()
        return metadata

    def multi_payload(self):
        from .multi_screen import measurement_archive_payload
        workspace = self.owner.multi_screen_workspace
        return measurement_archive_payload(workspace.session, reconstruction=workspace.reconstruction)

    def latest_scan(self):
        try:
            self.import_inputs(self.scan_payload())
        except Exception as exc: self.error(exc)

    def latest_multi(self):
        try:
            self.import_inputs(self.multi_payload())
        except Exception as exc: self.error(exc)

    def apply_snapshot(self, metadata):
        if metadata.get("machine_id") != self.context.profile.machine.id or metadata.get("control_backend") != self.context.control_backend.name:
            self.error("Snapshot machine/control backend differs from this workspace")
            return
        overrides = model_snapshot_lattice_overrides(metadata)
        if not overrides:
            self.error("Snapshot contains no usable K1 values")
            return
        self.provenance["supplemental_snapshot"] = deepcopy(metadata)
        self.updating = True
        for r in range(self.table.rowCount()):
            name = self.table.item(r, 1).text()
            value = overrides.get(name, {}).get("K1")
            if value is not None:
                self.table.item(r, 2).setText(str(value))
                self.manual_quads.discard(name)
        self.updating = False
        self.invalidate()
        self.combine.update_working()
        self.status.setText("Current K1 snapshot loaded.")

    def current_snapshot(self):
        if not self.model: return
        self.read_snapshot([self.table.item(r, 1).text() for r in range(self.table.rowCount())], self.apply_snapshot)

    def read_snapshot(self, names, completed):
        fields = [(q, "K1") for q in names]
        def read_snapshot(cancel):
            from epics import caget

            def read(pv):
                if cancel():
                    raise Cancelled("Snapshot read cancelled")
                return caget(pv, timeout=2.0)

            return build_model_snapshot(
                self.context, fields, source="live_from_" + self.context.control_backend.name,
                pv_reader=read,
            ).as_metadata()

        self.run_task(read_snapshot, completed)

    def run_task(self, operation, completed, failed=None):
        if self.worker and self.worker.isRunning():
            self.error("A matching operation is already running"); return
        self.input_panel.setEnabled(False)
        self.step_fraction.setEnabled(False)
        self.apply_button.setEnabled(False)
        self.precision_button.setEnabled(False)
        self.restore_button.setEnabled(False)
        self.calculate.setEnabled(False)
        if self.tracking_panel:
            self.verify_button.setEnabled(False)
            self.blackbox_panel.controls.setEnabled(False)
            self.vm_buttons(busy=True)
            if self.stale:
                self.tracking_panel.clear()
                if not self.blackbox_panel.prfd:
                    self.blackbox_panel.clear()
        self.cancel.setEnabled(True)
        for button in self.operation_buttons: button.setEnabled(False)
        self.worker = MatchingWorker(operation, self)
        self.worker.completed.connect(completed)
        self.worker.failed.connect(failed or self.task_failed)
        self.worker.finished.connect(self.task_finished)
        self.worker.start()

    def task_failed(self, failure):
        self.status.setText(failure["message"])

    def task_finished(self):
        self.tracking_active = False
        self.optimizing = False
        self.vm_paused.clear()
        self.cancel.setEnabled(False)
        self.input_panel.setEnabled(True)
        self.step_fraction.setEnabled(True)
        self.calculate.setEnabled(self.model is not None)
        for button in self.operation_buttons: button.setEnabled(True)
        if self.active_execution_record is not None and self.worker.isInterruptionRequested():
            self.execution_finished(self.active_execution_record)
        self.active_execution_record = None
        self.update_execution_buttons()

    def selected_magnet_limits(self, *, vm_radius=None):
        magnets = {}
        problems = []
        first_invalid = None
        labels = {2: "Working K1", 3: "Lower", 4: "Upper", 5: "Max |ΔK1|"}
        for row in range(self.table.rowCount()):
            if self.table.item(row, 0).checkState() != Qt.Checked:
                continue
            name = self.table.item(row, 1).text()
            if vm_radius is not None and all(not self.table.item(row, c).text().strip() for c in (3, 4, 5)):
                current = float(self.table.item(row, 2).text())
                magnets[name] = MagnetLimit(current-vm_radius, current+vm_radius, vm_radius)
                continue
            values = {}
            for column, label in labels.items():
                item = self.table.item(row, column)
                raw = item.text().strip()
                try:
                    value = float(raw)
                    if not math.isfinite(value):
                        raise ValueError()
                    values[column] = value
                except ValueError:
                    problems.append(f"{name}: {label} — " + ("required" if not raw else "enter a finite number"))
                    if first_invalid is None:
                        first_invalid = item
            if len(values) == 4:
                limit = MagnetLimit(values[3], values[4], values[5])
                try:
                    limit.bounds(values[2])
                except ValueError as exc:
                    problems.append(f"{name}: {exc}")
                    if first_invalid is None:
                        first_invalid = self.table.item(row, 3)
                magnets[name] = limit
        if problems:
            self.input_tabs.setCurrentIndex(1)
            self.input_scroll.ensureWidgetVisible(self.table)
            self.table.setCurrentItem(first_invalid)
            self.table.scrollToItem(first_invalid)
            self.table.setFocus()
            shown = problems[:12]
            if len(problems) > 12:
                shown.append(f"… and {len(problems) - 12} more fields.")
            raise ValueError("Complete the selected quadrupole settings [K1: m⁻²]:\n" +
                             "\n".join(shown) +
                             "\nLower / Upper bound K1; Max |ΔK1| limits the change from Working K1.")
        if not magnets:
            raise ValueError("Select at least one matching quadrupole.")
        return magnets

    def recalculate_with_readbacks(self):
        record = self.precision_record
        if not record or not self.result or record["record_id"] != self.result.record_id:
            return
        self.calculate_match(readbacks=record["precision_updates"])

    def calculate_match(self, *, readbacks=None):
        try:
            if self.combine.round:
                self.combine.check_ready()
            if self.iterative and not self.previous:
                raise ValueError("Select a compatible previous match before iterating.")
            if self.iterative and any(c.currentIndex() == 1 for c in self.plane_sources.values()):
                if all(c.currentIndex() == 1 for c in self.plane_sources.values()):
                    raise ValueError("At least one newly measured plane is required")
                if not self.upstream_confirmed.isChecked():
                    self.input_tabs.setCurrentIndex(0)
                    self.upstream_confirmed.setFocus()
                    raise ValueError("Confirm stable upstream conditions before inheriting a plane.")
            targets = self.custom_target()
            magnets = self.selected_magnet_limits()
            measurement = self.measurement()
            if self.combine.round:
                self.combine.round.save_point(measurement.provenance["working_point"])
            envelope = {p: float(edit.text()) * 1e-3 if edit.text().strip() else None for p, edit in self.envelopes.items()}
            workflow = self.context.emit_measure_workflow
            initial_evaluations = (
                workflow.matching_initial_evaluations if workflow else 100
            )
            max_evaluations = workflow.matching_max_evaluations if workflow else 100
            request = MatchingRequest(
                measurement,
                Point(self.target.currentText(), self.target_edge.currentText()),
                magnets,
                float(self.tolerance.text()),
                envelope,
                initial_evaluations=initial_evaluations,
                max_evaluations=max_evaluations,
                target_twiss=targets,
                previous=self.previous if self.iterative else None,
                upstream_confirmed=self.upstream_confirmed.isChecked(),
                step_fraction=self.step_fraction.currentData(),
            )
            self.model.assert_unchanged(self.model.fingerprint)
            self.precision_record = None
            self.precision_button.hide()
            self.active_matching_request = request
            self.stale = True
            if self.tracking_panel and self.result_tabs.currentWidget() is self.tracking_panel:
                self.result_tabs.setCurrentIndex(0)
            self.status.setText(
                "Calculating fixed-boundary dual-plane match "
                f"(adaptive budget {initial_evaluations}→{max_evaluations})…"
            )
            def solve(cancel):
                if readbacks:
                    request.measurement = refine_manual_k1(
                        self.model, measurement, readbacks, request.previous, cancel)
                return solve_matching(self.model, request, cancel)

            def completed(result):
                if readbacks:
                    self.populate(request.measurement, same_round=True)
                    if self.combine.round:
                        self.combine.display_readbacks(request.measurement)
                    self.upstream_confirmed.setChecked(request.upstream_confirmed)
                    self.execution_label.setText(
                        "Recalculated with full K1 readbacks. No writes. Review the new suggestion before applying.")
                    self.result_tabs.setCurrentIndex(0)
                self.show_result(result)

            self.run_task(solve, completed, self.matching_failed)
        except Exception as exc: self.error(exc)

    def show_result(self, result):
        self.result = result; self.comparison = None; self.stale = False
        self.archive_execution = None
        self.optics_comparison.hide()
        self.scan_details.setChecked(False)
        self.scan_details.hide()
        self.archive_path = None
        if self.tracking_panel:
            self.release_vm()
            self.blackbox_panel.feedback.setCurrentIndex(0)
            self.tracking_panel.clear()
            self.blackbox_panel.clear("Ready to refine the linear suggestion with VM tracking."
                                      if result.status in ("model_target_met", "model_improved")
                                      else "No usable linear suggestion. Review Matching result.")
        self.update_iteration_controls()
        if result.request.get("target_twiss") is None:
            self.fill_target(result.target_twiss)
        self.comparison_label.setText("Not yet remeasured")
        self.draw_result()
        self.combine.update_round()
        if self.combine.solved():
            self.result_tabs.setCurrentIndex(0)
        self.update_execution_buttons()
        self.archive()
        self.active_matching_request = None

    def matching_failed(self, failure):
        request = self.active_matching_request
        self.active_matching_request = None
        if request is None:
            self.task_failed(failure)
            return
        record = dict(failure)
        message = failure["message"]
        record["termination_reason"] = (
            "cancelled" if failure.get("cancelled") else "solver_exception"
        )
        try:
            paths = resolve_app_runtime_paths(Path(__file__).resolve().parent, self.context)
            self.failure_archive_path = new_run(paths["runs_dir"], "matching/failures") / "failure.json"
            save_failure(
                self.failure_archive_path,
                request,
                self.model.snapshot if self.model else {},
                record,
            )
            self.status.setText(
                f"{message} · Failure diagnostic archived."
            )
        except Exception as exc:
            self.status.setText(
                f"{message} · Failure archive failed: {exc}"
            )

    def show_entrance(self, result):
        previous = result.request.get("previous")
        combination = result.request["measurement"].get("provenance", {}).get("combination")
        label = combination_label(combination) if combination else ""
        self.input_summary.setVisible(bool(previous or combination))
        self.consistency_button.setVisible(bool(previous))
        self.consistency_button.setChecked(False)
        if not previous:
            self.input_summary.setText(label)
            return label + "\n" if label else ""
        start = result.start["element"]
        names = []
        lines = [f"{start} entrance · Previous → Updated"]
        for p, source in result.plane_sources.items():
            label = p.upper()
            if source["source"] == "previous":
                detail = "reconstructed, " if source.get("origin_source") == "reconstructed" else ""
                names.append(f"{label} inherited from round {source['round_number']} "
                             f"({detail}{source['measured_at'] or 'time unknown'})")
            else:
                names.append(f"{label} {source['source']}")
            bmag = result.diagnostics["entrance_bmag"][p]
            lines.append(f"{label} · " + ("Inherited · Bmag —" if bmag is None else f"Bmag {bmag:.7g}"))
            old, new = previous["planes"][p], result.initial["planes"][p]
            for key, title in (("beta", "β [m]"), ("alpha", "α"), ("emittance", "ε [mm mrad]")):
                scale = 1e6 if key == "emittance" else 1
                lines.append(f"{title}   {old[key]*scale:.6g} → {new[key]*scale:.6g}")
        lines.append("Agreement in one plane cannot verify the other plane.")
        self.consistency_label.setText("\n".join(lines))
        summary = f"Round {result.round_number} · " + " · ".join(names)
        if combination:
            summary += "\n" + combination_label(combination)
        self.input_summary.setText(summary)
        return summary + "\n"

    def refresh_progress(self):
        self.set_result_heading()
        advice = self.progress.display(self.result, self.comparison)
        self.target_table.display(self.result, self.progress.rows[-1], self.comparison)
        if self.comparison and self.comparison.get("scan_optics"):
            self.optics_comparison.display(self.result, self.progress.rows[-1], self.comparison)
        return advice

    def draw_result(self):
        result = self.result
        fraction = result.request.get("step_fraction", 1.)
        advice = self.refresh_progress()
        self.step_summary.setText(f"Step {fraction:.0%} · {advice}")
        self.apply_button.setText(f"Apply suggested K1 ({fraction:.0%})")
        custom = result.request.get("target_twiss") is not None
        targets = result.target_twiss
        labels = {"model_target_met": "Model target met", "model_improved": "Model improved; target not met",
                  "no_usable_suggestion": "No usable suggestion"}
        diagnostics = result.diagnostics
        attempts = diagnostics.get("attempts", ())
        active_bounds = [
            f"{name}={bound}"
            for name, bound in diagnostics.get("active_bounds", {}).items()
            if bound
        ]
        self.status.setText(self.show_entrance(result) +
            f"Step {fraction:.0%} · {labels[result.status]} · {'Custom' if custom else 'Design'} target · Bmag X/Y: "
            f"{diagnostics['after_bmag']['x']:.5g} / {diagnostics['after_bmag']['y']:.5g} · "
            f"response rank {diagnostics['rank']}/4\n"
            f"Diagnosis: {diagnostics.get('outcome_reason', 'legacy_result')} · "
            f"optimizer: {diagnostics.get('termination_reason', 'legacy_result')} · "
            f"evaluations {diagnostics.get('evaluations', '?')}/"
            f"{result.request.get('max_evaluations', '?')} in {len(attempts) or 1} attempt(s) · "
            f"active bounds: {', '.join(active_bounds) if active_bounds else 'none'} · "
            f"{diagnostics['solver_message']}\n"
            "Envelope: quadrupole extrema + boundaries; RF/other interiors are not certified. Design RMS uses input normalized emittance.")
        self.figure.clear()
        axes = self.figure.subplots(3, 2, sharex="col")
        for col, p in enumerate(("x", "y")):
            for label, profiles in (("Current", result.current), ("Design", result.design), ("Candidate", result.candidate)):
                rows = profiles[p]
                for row, key in enumerate(("beta", "alpha", "sigma_m")):
                    axes[row, col].plot([v["s_m"] for v in rows],
                        [v[key] * (1e3 if key == "sigma_m" else 1) for v in rows], label=label)
                    unit = {"beta": "β [m]", "alpha": "α", "sigma_m": "σ [mm]"}[key]
                    axes[row, col].set_ylabel(f"{p.upper()} {unit}", fontsize=8)
                    axes[row, col].grid(alpha=0.2)
            if custom:
                for row, value in enumerate((targets[p].beta, targets[p].alpha)):
                    axes[row, col].plot(result.candidate[p][-1]["s_m"], value, marker="D",
                                        markerfacecolor="none", markersize=7, markeredgewidth=1.5,
                                        linestyle="none", label="Custom target")
            axes[2, col].set_xlabel("s from match entrance [m]", fontsize=8)
        legend = axes[0, 0].legend(loc="upper center", bbox_to_anchor=(0.5, 1), ncol=4,
                                   bbox_transform=self.figure.transFigure, columnspacing=1.2,
                                   fontsize=8, frameon=False)
        legend.set_in_layout(False)
        self.apply_theme(self.plot_palette)
        self.results_table.setRowCount(len(result.magnets))
        for r, (q, value) in enumerate(result.magnets.items()):
            for c, text in enumerate((q, value["current"], value["suggested"], value["change"])):
                item = QTableWidgetItem(f"{text:.8g}" if c else str(text))
                item.setTextAlignment(Qt.AlignCenter)
                item.setToolTip(str(text))
                item.setFlags(item.flags() & ~Qt.ItemIsEditable)
                self.results_table.setItem(r, c, item)

    def archive(self):
        try:
            if not self.archive_path:
                if self.combine.solved():
                    folder = self.combine.round.folder
                else:
                    runs = resolve_app_runtime_paths(Path(__file__).resolve().parent, self.context)["runs_dir"]
                    folder = self.standard_rounds.for_result(runs, self.result)
                self.archive_path = matching_archive.suggestion_path(folder)
            save_result(self.archive_path, self.result, self.comparison)
            matching_archive.summarize_result(self.archive_path, self.result, self.comparison)
        except Exception as exc: self.status.setText("Result available; archive failed: " + str(exc))

    def verify_suggestion(self):
        if not self.tracking_panel or not self.verify_button.isEnabled():
            return
        result, model, revision = self.result, self.model, self.revision
        self.result_tabs.setCurrentWidget(self.tracking_panel)
        self.tracking_panel.clear("Tracking the original VM particles before and after matching…")
        self.tracking_active = True

        def completed(report):
            if self.revision == revision and self.result is result and not self.stale:
                if result.tracking:
                    # A later VM observation may have different particles or RF.
                    # Leave the earlier verification available for comparison.
                    self.archive_path = None
                result.tracking = report
                self.archive()
                self.tracking_panel.display(result, self.comparison)

        def failed(failure):
            if self.revision == revision and self.result is result and not self.stale:
                message = "Tracking cancelled." if failure["cancelled"] else "Tracking unavailable. " + failure["message"]
                if result.tracking:
                    self.tracking_panel.display(result, self.comparison, historical=True)
                    self.tracking_panel.summary.setText(message + " Showing the previous verification.")
                else:
                    self.tracking_panel.clear(message)

        self.run_task(lambda cancel: verify_tracking(self.context, model, result, cancel), completed, failed)

    def release_vm(self):
        if self.vm_copy is not None:
            self.vm_copy.restore()
            self.vm_copy = None
        if self.vm_folder is not None:
            self.vm_folder.cleanup()
            self.vm_folder = None
        self.vm_applied = False

    def vm_buttons(self, busy):
        panel = self.blackbox_panel
        if not panel.prfd:
            return
        panel.load_vm.setEnabled(not busy and self.model is not None)
        panel.run.setEnabled(not busy and self.model is not None and self.vm_snapshot is not None)
        panel.pause.setEnabled(busy and self.optimizing)
        panel.pause.setText("Resume" if self.vm_paused.is_set() else "Pause")
        panel.stop.setEnabled(busy and self.optimizing)
        ready = not busy and self.vm_copy is not None and panel.report is not None
        panel.apply_best.setEnabled(ready and not self.vm_applied and panel.report["outcome"] != "hold")
        panel.restore.setEnabled(ready and self.vm_applied)

    def update_vm_layout(self):
        measuring = self.blackbox_panel.prfd and self.result_tabs.currentWidget() is self.blackbox_panel
        for widget in (self.step_label, self.step_fraction, self.calculate, self.verify_button, self.snapshot_button):
            widget.setVisible(not measuring)

    def switch_feedback(self):
        self.release_vm()
        panel = self.blackbox_panel
        panel.switch_feedback()
        self.update_vm_layout()
        if panel.prfd:
            self.vm_snapshot = None
            self.status.setText("PRFD · Load the VM workpoint and select QT magnets. No entrance Twiss required.")
        elif self.result and self.result.blackbox:
            panel.display(self.result.blackbox, historical=True)
        elif self.result and not self.stale:
            panel.clear("Ready to refine the linear suggestion with VM tracking.")
        if not panel.prfd:
            self.status.setText("Tracking · Use a current linear suggestion to optimize.")
        self.update_execution_buttons()

    def vm_options_changed(self):
        if self.blackbox_panel.prfd and self.vm_copy is not None:
            self.release_vm()
            self.blackbox_panel.clear("VM settings changed · Run a new search.")
            self.vm_buttons(False)

    def load_vm_qt(self):
        panel = self.blackbox_panel
        self.release_vm()
        self.vm_snapshot = None
        try:
            run, values = prfd.snapshot(self.context)
            if not set(prfd.QT).issubset(self.model.names):
                raise ValueError("Select a line containing QT01–QT06")
            self.updating = True
            for i in range(self.table.rowCount()):
                q = self.table.item(i, 1).text()
                self.table.item(i, 0).setCheckState(Qt.Checked if q in prfd.QT else Qt.Unchecked)
                if q in prfd.QT:
                    self.table.item(i, 2).setText(str(values[q]))
                    self.manual_quads.discard(q)
            self.updating = False
            self.target.setCurrentText("QT06")
            self.target_edge.setCurrentText("exit")
            self.vm_snapshot = (run["input_version"], values)
            self.invalidate()
            self.input_tabs.setCurrentIndex(1)
            for index in range(self.presets.count()):
                if tuple(self.presets.itemData(index)) == prfd.QT:
                    self.presets.setCurrentIndex(index)
            first = next(self.table.item(i, 1) for i in range(self.table.rowCount())
                         if self.table.item(i, 1).text() == "QT01")
            self.table.scrollToItem(first, QAbstractItemView.PositionAtTop)
            self.status.setText("PRFD · Choose adjustable QT magnets here. Edit QT06 exit targets in Measurement.")
            panel.clear(f"VM #{run['calculation']} · QT06 exit · Empty limit rows use ±K₁ in this copy only.")
        except Exception as exc:
            panel.clear(str(exc))
        finally:
            self.updating = False
            self.update_execution_buttons()

    def pause_vm(self):
        if self.vm_paused.is_set():
            self.vm_paused.clear()
            self.blackbox_panel.detail.clear()
        else:
            self.vm_paused.set()
            self.blackbox_panel.detail.setText("Pausing at the next scan boundary…")
        self.vm_buttons(True)

    def start_vm(self):
        panel = self.blackbox_panel
        self.release_vm()
        try:
            if (self.target.currentText(), self.target_edge.currentText()) != ("QT06", "exit"):
                raise ValueError("PRFD calibration requires QT06 exit")
            target = self.custom_target()
            if target is None:
                if self.design_rows is None:
                    raise ValueError("Wait for the design preview or enter custom targets")
                target = self.design_rows[self.model.position(Point("QT06", "exit"))]
            version, values = self.vm_snapshot
            options = SearchOptions("BO", panel.budget.value()-2, panel.radius.value(), panel.margin.value()/100)
            current = self.overrides()
            if any(current.get(q, {}).get("K1") != values[q] for q in prfd.QT):
                raise ValueError("QT baseline changed. Reload the VM snapshot.")
            magnets = self.selected_magnet_limits(vm_radius=options.radius)
            if not set(magnets) <= set(prfd.QT):
                raise ValueError("Only QT01–QT06 may be selected")
            tolerance = float(self.tolerance.text())
            envelope = {p: float(e.text())*1e-3 for p, e in self.envelopes.items() if e.text().strip()}
            model, revision = self.model, self.revision
            self.vm_folder = tempfile.TemporaryDirectory(prefix="matching_prfd_")
            folder = Path(self.vm_folder.name)
        except Exception as exc:
            panel.clear(str(exc))
            self.vm_buttons(False)
            return
        self.optimizing = True
        panel.clear("Freezing the HALF VM beam at QT01…")
        self.status.setText("Optimizing PRFD feedback in a private VM copy…")

        def execute(cancel):
            import time

            def checkpoint():
                if self.vm_paused.is_set():
                    panel.progress.emit(dict(paused=True))
                while self.vm_paused.is_set() and not cancel():
                    time.sleep(.05)
                if cancel():
                    raise Cancelled("VM search cancelled")

            model.assert_unchanged(model.fingerprint)
            try:
                vm = prfd.DumpVM(self.context, folder, version, cancel)
                report = prfd.optimize(vm, target, magnets, options, tolerance, envelope, panel.progress.emit, checkpoint)
            except InterruptedError as exc:
                raise Cancelled("VM search cancelled") from exc
            model.assert_unchanged(model.fingerprint)
            return vm, report

        def done(pair):
            if self.revision != revision or self.vm_folder is None:
                self.release_vm()
                return
            self.vm_copy, report = pair
            panel.display_prfd(report)
            try:
                paths = resolve_app_runtime_paths(Path(__file__).resolve().parent, self.context)
                path = new_run(paths["runs_dir"], "matching/prfd") / "prfd.json"
                save_execution(path, report)
                panel.detail.setToolTip(str(path))
                self.status.setText(f"VM search complete · {path.name} saved in {path.parent.name}")
            except Exception as exc:
                self.status.setText("VM result available, archive failed · "+str(exc))

        def failed(failure):
            self.release_vm()
            panel.clear(("Cancelled" if failure["cancelled"] else failure["message"])+" · VM copy discarded")
            self.status.setText(panel.summary.text())

        self.run_task(execute, done, failed)

    def replay_vm(self, best):
        panel, vm = self.blackbox_panel, self.vm_copy
        if not vm or not (panel.apply_best if best else panel.restore).isEnabled():
            return
        report = panel.report
        panel.summary.setText("Verifying VM copy…")

        def execute(cancel):
            vm.cancelled = cancel
            vm.replay(report, best=best)

        def done(_):
            self.vm_applied = best
            panel.summary.setText("Candidate applied and verified in VM copy" if best
                                  else "Original QT and QDU settings restored and verified in VM copy")

        def failed(failure):
            self.release_vm()
            panel.clear(failure["message"]+" · VM copy discarded")

        self.run_task(execute, done, failed)

    def optimize_suggestion(self):
        panel = self.blackbox_panel
        if not panel or not panel.run.isEnabled():
            return
        if panel.prfd:
            self.start_vm()
            return
        result, model, revision = self.result, self.model, self.revision
        options = panel.options()
        self.optimizing = True
        panel.clear("Tracking the current snapshot and linear seed…")

        def completed(report):
            if self.revision == revision and self.result is result and not self.stale:
                if result.blackbox:
                    self.archive_path = None
                result.blackbox = report
                self.archive()
                panel.display(report)

        def failed(failure):
            if self.revision == revision and self.result is result and not self.stale:
                message = "Optimization cancelled." if failure["cancelled"] else failure["message"]
                if result.blackbox:
                    panel.display(result.blackbox, historical=True)
                    panel.summary.setText(message + " Showing the previous search.")
                else:
                    panel.clear(message)

        self.run_task(lambda cancel: optimize_tracking(self.context, model, result, options,
                                                      cancel, panel.progress.emit), completed, failed)

    def update_execution_buttons(self):
        if not hasattr(self, "apply_button"):
            return
        busy = bool(self.worker and self.worker.isRunning())
        pending = self.execution and self.execution.get("attempted") and self.execution.get("status") not in ("applied", "restored")
        usable = bool(self.result and not self.stale and not busy and
                      self.result.status in ("model_target_met", "model_improved"))
        if self.tracking_panel:
            self.verify_button.setEnabled(usable and self.model is not None)
            self.blackbox_panel.controls.setEnabled(not busy)
            if self.blackbox_panel.prfd:
                self.vm_buttons(busy)
            else:
                self.blackbox_panel.run.setEnabled(usable and self.model is not None)
        self.apply_button.setEnabled(usable and not pending)
        self.precision_button.setEnabled(not busy and not pending)
        self.restore_button.setEnabled(bool(self.execution and self.execution.get("attempted") and
            self.execution.get("status") != "restored" and not busy))

    def validate_execution_identity(self, record):
        if record.get("machine") != self.context.profile.machine.id or record.get("backend") != self.context.control_backend.name:
            raise ValueError("Saved K1 operation belongs to a different machine/backend")
        uuid.UUID(hex=record["execution_id"])
        for name, target in record["targets"].items():
            expected = resolve_write_target(self.context, name, quantity="K1").pv_name
            if target["pv"] != expected:
                raise ValueError(f"{name}: K1 channel mapping changed; cannot restore automatically")

    def applied_point(self):
        """An archive can supply comparison evidence, never a device restore operation."""
        record = self.execution
        if not record or record.get("record_id") != self.result.record_id:
            record = self.archive_execution
        if not record:
            return None
        try:
            self.validate_execution_identity(record)
            # Restore can happen after Next round, when the old round copy is no longer updated.
            journal = matching_archive.journal_path(self.execution_runs, record["execution_id"], reading=True)
            if journal.is_file():
                latest = json.loads(journal.read_text())
                if latest.get("execution_id") != record["execution_id"]:
                    return None
                self.validate_execution_identity(latest)
                record = latest
            return dual.applied_point(self.model, self.result, record)
        except (OSError, ValueError, TypeError, KeyError, AttributeError):
            return None

    def clear_dual_comparison(self):
        if not self.comparison or not self.previous or self.previous.record_id != self.result.record_id:
            return
        self.comparison = None
        self.previous = IterationReference.from_result(self.result)
        self.refresh_progress()
        self.comparison_label.setText("Reconstruct this pair to compare with the previous round.")
        self.optics_comparison.hide()
        self.scan_details.setChecked(False)
        self.scan_details.hide()

    def persist_execution(self, record):
        path = matching_archive.journal_path(self.execution_runs, record["execution_id"])
        save_execution(path, record)
        if record.get("attempted"):
            save_execution(self.execution_latest, record)
            self.execution = record

    def execution_allowed(self):
        require_workflow_write_allowed(self.context, "emit_measure", "Matching K1 application/restoration")

    def execution_io(self, cancel):
        from epics import caget, caput
        return K1Execution(lambda pv: caget(pv, timeout=2.0),
                           lambda pv, value: caput(pv, value, wait=True, timeout=5.0),
                           self.persist_execution, self.execution_allowed, cancel)

    def check_other_operations(self):
        if self.worker and self.worker.isRunning():
            raise ValueError("Wait for the current matching operation")
        if self.owner and hasattr(self.owner, "_scan_is_running") and self.owner._scan_is_running():
            raise ValueError("Stop the emittance scan before applying or restoring K1")

    def apply_suggestion(self):
        try:
            self.check_other_operations()
            self.execution_allowed()
            if not self.result or self.stale or self.result.status not in ("model_target_met", "model_improved"):
                raise ValueError("Calculate a current, usable suggestion first")
            if self.execution and self.execution.get("attempted") and self.execution["status"] not in ("applied", "restored"):
                raise ValueError("Restore the incomplete K1 operation before applying another suggestion")
            self.model.assert_unchanged(self.result.model["fingerprint"])
            measurement = self.result.request["measurement"]
            if measurement["machine"] != self.context.profile.machine.id or measurement["backend"] != self.context.control_backend.name:
                raise ValueError("Suggestion machine/backend does not match this workspace")
            targets = {}
            for name, values in self.result.magnets.items():
                target = resolve_write_target(self.context, name, quantity="K1")
                value = values["suggested"]
                limit = MagnetLimit(**self.result.request["magnets"][name])
                lower, upper = limit.bounds(values["current"])
                if not lower <= value <= upper or not target.machine_limit.contains(value):
                    raise ValueError(f"{name}: suggested K1 violates configured limits")
                targets[name] = {"pv": target.pv_name, **values}
            points = [Point(**measurement["point"]), Point(**self.result.start), Point(**self.result.request["target"])]
            combination = measurement.get("provenance", {}).get("combination")
            if combination:
                check_combination(self.model, measurement_from_dict(measurement))
                points.append(Point(**combination["common"]))
            expected = {}
            baseline_names = {}
            from half_linac.src.shared.machine_profile.model_snapshot import resolve_model_snapshot_field_spec
            for name in self.model.required_quads(points):
                spec = resolve_model_snapshot_field_spec(self.context, name, "K1")
                if spec.get("conversion", {}).get("type", "direct") != "direct":
                    raise ValueError(f"{name}: automatic application requires a direct K1 mapping")
                pv = resolve_channel(self.context, name, spec["logical_channel"])
                if name in targets and pv != targets[name]["pv"]:
                    raise ValueError(f"{name}: model K1 and writable K1 use different channels; automatic application is unavailable")
                expected[pv] = measurement["overrides"][name]["K1"]
                baseline_names[pv] = name
            record = {"schema": "matching_k1_execution_v1", "execution_id": uuid.uuid4().hex,
                      "baseline_names": baseline_names, "manual_k1": measurement["provenance"].get("manual_k1", {}),
                      "machine": self.context.profile.machine.id, "backend": self.context.control_backend.name,
                      "record_id": self.result.record_id,
                      "step_fraction": self.result.request.get("step_fraction", 1.),
                      "suggestion_created_at": self.result.created_at,
                      "model_fingerprint": self.result.model["fingerprint"],
                      "measurement_energy_mev": measurement["energy_mev"]}
            root = self.execution_runs / "matching"
            if self.archive_path and self.archive_path.is_relative_to(root):
                record["matching_file"] = self.archive_path.relative_to(root).as_posix()
            self.stale = True
            self.active_execution_record = record
            self.execution_label.setText("Applying K1 to " + self.context.control_backend.name + "…")
            self.run_task(lambda cancel: self.execution_io(cancel).apply(record, targets, expected), self.execution_finished)
        except Exception as exc:
            self.error(exc)

    def restore_previous(self):
        try:
            self.check_other_operations()
            self.execution_allowed()
            if not self.execution or not self.execution.get("attempted") or self.execution["status"] == "restored":
                raise ValueError("No previous K1 application to restore")
            self.validate_execution_identity(self.execution)
            for name in self.execution["attempted"]:
                target = resolve_write_target(self.context, name, quantity="K1")
                if not target.machine_limit.contains(self.execution["original"][name]):
                    raise ValueError(f"{name}: saved K1 is outside current device limits")
            record = self.execution
            self.stale = True
            self.active_execution_record = record
            self.execution_label.setText("Restoring saved K1 to " + self.context.control_backend.name + "…")
            self.run_task(lambda cancel: self.execution_io(cancel).restore(record), self.execution_finished)
        except Exception as exc:
            self.error(exc)

    def execution_finished(self, record):
        self.invalidate()
        labels = {"applied": "Suggested K1 applied and PV values verified; remeasure the beam.",
                  "restored": "Previous K1 restored and PV values verified.",
                  "apply_failed": "Application stopped. Restore remains available for attempted magnets.",
                  "restore_failed": "Restoration incomplete; retry Restore previous K1."}
        message = labels.get(record["status"], record["status"])
        if record["status"] == "recalculate" and self.result and record["record_id"] == self.result.record_id:
            self.precision_record = record
            self.precision_button.show()
            details = [f"{q} · entered {v['entered']} · readback {v['readback']} · |ΔK1| {v['difference']:.8g}"
                       for q, v in record["precision_updates"].items()]
            message = "Possible manual K1 rounding · No writes. Verify the working point before recalculating.\n" + "\n".join(details)
        if record["status"] == "apply_failed" and not record.get("attempted"):
            message = "Preflight failed; no K1 writes were attempted."
        if record.get("errors"):
            message += "\n" + "\n".join(record["errors"])
        try:
            current = self.archive_path if self.result and record.get("record_id") == self.result.record_id else None
            matching_archive.record_execution(self.execution_runs, record, current)
        except (OSError, ValueError, KeyError, TypeError) as exc:
            message += f"\nRound copy failed · {exc}"
        active = self.combine.round
        if (active and active.applied and record.get("execution_id") == active.applied["execution_id"]
                and record["status"] != "applied"):
            active.applied = None
            self.combine.refresh()
            message += "\nExecution no longer active. Recheck the working point and reconstruct."
        self.execution_label.setText(message)
        self.status.setText(message)
        self.update_execution_buttons()

    def save(self):
        if not self.result: return
        path, _ = QFileDialog.getSaveFileName(self, "Save matching result", "matching.json", "JSON (*.json)")
        if path:
            try: save_result(path, self.result, self.comparison)
            except Exception as exc: self.error(exc)

    def export(self):
        try:
            if not self.result or self.stale: raise ValueError("Calculate a current suggestion before exporting K1")
            self.model.assert_unchanged(self.result.model["fingerprint"])
            path, _ = QFileDialog.getSaveFileName(self, "Export K1 suggestion", "matching_k1.csv", "CSV (*.csv)")
            if path: export_csv(path, self.result)
        except Exception as exc: self.error(exc)

    def restore_settings(self, result):
        target = result.request["target"]
        if self.target.findText(target["element"]) < 0:
            raise ValueError("Archive target is unavailable on this line")
        self.target.setCurrentText(target["element"]); self.target_edge.setCurrentText(target["edge"])
        self.target_mode.setCurrentText("Custom" if result.request.get("target_twiss") is not None else "Design")
        self.fill_target(result.target_twiss)
        self.tolerance.setText(str(result.request["tolerance"]))
        self.step_fraction.setCurrentIndex(self.step_fraction.findData(result.request.get("step_fraction", 1.)))
        for p, value in result.request["envelope_m"].items():
            self.envelopes[p].setText("" if value is None else str(value * 1e3))
        for r in range(self.table.rowCount()):
            limit = result.request["magnets"].get(self.table.item(r, 1).text())
            self.table.item(r, 0).setCheckState(Qt.Checked if limit else Qt.Unchecked)
            if limit:
                for c, key in ((3, "lower"), (4, "upper"), (5, "max_change")):
                    self.table.item(r, c).setText(str(limit[key]))

    def open_archive(self, as_previous=False):
        path, _ = QFileDialog.getOpenFileName(self, "Matching archive", str(history_dir(self.execution_runs, "matching")), "JSON (*.json)")
        if not path: return
        try:
            path = matching_archive.resolve_suggestion(path)
            result, comparison = load_result(path)
            measurement = measurement_from_dict(result.request["measurement"])
            if (measurement.machine, measurement.backend) != (
                    self.context.profile.machine.id, self.context.control_backend.name):
                raise ValueError("Archive machine/backend differs from this workspace")
            line_index = self.line.findData(measurement.line)
            if line_index < 0: raise ValueError("Archive line is unavailable")
            self.invalidate()
            if self.combine.round:
                self.combine.reset()
            self.line.setCurrentIndex(line_index)
            # Iterative archives are history and can seed a fresh round. Never
            # re-import their inherited plane or K1 settings as new measurements.
            iterate = bool(as_previous or result.request.get("previous"))
            self.updating = True
            self.previous = None
            self.match_mode.setCurrentIndex(int(iterate))
            self.restore_settings(result)
            self.updating = False
            self.standard_rounds = matching_archive.StandardRounds()
            self.result = result
            self.comparison = comparison
            self.archive_execution = None
            sibling = Path(path).with_name("execution.json")
            if sibling.is_file():
                try:
                    record = json.loads(sibling.read_text())
                    if isinstance(record, dict) and record.get("record_id") == result.record_id:
                        self.archive_execution = record
                except (OSError, ValueError):
                    pass  # A match without usable execution evidence remains loadable.
            self.scan_details.setChecked(False)
            self.scan_details.hide()
            self.optics_comparison.hide()
            self.archive_path = None
            self.draw_result()
            if iterate:
                self.begin_iteration(restore=False)
            else:
                self.populate(measurement)
                self.status.setText("Archived suggestion (historical): recalculate before exporting K1.")
            if comparison:
                self.show_comparison(comparison, persist=False)
            else:
                self.comparison_label.setText("Not yet remeasured")
                if self.tracking_panel and result.tracking:
                    self.tracking_panel.display(result, historical=True)
            if self.blackbox_panel and result.blackbox:
                self.blackbox_panel.feedback.setCurrentIndex(0)
                self.blackbox_panel.display(result.blackbox, historical=True)
        except Exception as exc:
            self.updating = False; self.error(exc)

    def compare_file(self):
        if not self.result: return
        path, _ = QFileDialog.getOpenFileName(self, "Remeasurement JSON", str(self.execution_runs), "JSON (*.json)")
        if not path: return
        try:
            self.import_inputs(json.loads(Path(path).read_text()), comparison=True)
            self.status.setText("Remeasurement loaded: supply actual executed K1, then Compare edited inputs.")
        except Exception as exc: self.error(exc)

    def compare_inputs(self):
        try:
            if not self.result: raise ValueError("Load or calculate a matching result first")
            if self.combine.round:
                self.combine.check_ready(comparison=True)
            measurement = self.measurement()
            tolerance = float(self.acceptance.text())
            if self.combine.round:
                applied = self.combine.round.applied
                self.run_task(lambda cancel: dual.compare_optics(self.model, self.result, measurement,
                                                                applied, tolerance), self.show_comparison)
            else:
                self.run_task(lambda cancel: compare_measurement(self.model, self.result, measurement, tolerance), self.show_comparison)
        except Exception as exc: self.error(exc)

    def show_comparison(self, comparison, persist=True):
        self.comparison = comparison
        self.refresh_progress()
        if self.previous and self.previous.record_id == self.result.record_id:
            self.previous = IterationReference.from_result(self.result, comparison)
        lines = ["Direct remeasurement" if comparison["kind"] == "measured" else "Remeasurement transported using executed snapshot"]
        if comparison["kind"] == "combined_transport":
            lines = [combination_label(comparison["measurement"]["provenance"]["combination"])]
        scan = comparison.get("scan_optics")
        self.optics_comparison.setVisible(bool(scan))
        self.scan_details.setChecked(False)
        self.scan_details.setVisible(bool(scan))
        if scan:
            label = "Verified execution" if comparison["basis"] == "applied" else "Working point · Execution unverified"
            lines.append(f"{label} · QT02 K1 {comparison['reference_k1']['QT02']:.9g}")
            self.scan_comparison.setText(f"A pre-scan QT02 K1 {scan['qt02']:.9g}\n" + " · ".join(
                f"{p.upper()} Bmag {row['bmag']:.6g}" for p, row in scan["planes"].items()))
        target = comparison["target"]
        mode = "Custom" if self.result.request.get("target_twiss") is not None else "Design"
        lines.append(f"{mode} target at {target['element']} {target['edge']} · " + " · ".join(
            f"{p.upper()} β={t.beta:.6g} m, α={t.alpha:.6g}" for p, t in self.result.target_twiss.items()))
        for p, v in comparison["planes"].items():
            measured = v["measured"]
            if scan:
                state = "within tolerance" if v["within_tolerance"] else "outside tolerance"
                lines.append(f"{p.upper()} · {state} · Bmag improvement {v['improvement']:+.5g} · "
                             f"Δβ {v['prediction_error']['beta']:+.4g} m · Δα {v['prediction_error']['alpha']:+.4g}")
                continue
            if measured is None:
                lines.append(f"{p.upper()}: Not measured")
                continue
            lines.append(f"{p.upper()}: β={measured['beta']:.5g}, α={measured['alpha']:.5g}, "
                         f"ε={measured['emittance']*1e6:.5g} mm mrad; Bmag={v['bmag']:.5g}; "
                         f"improvement={v['improvement']:.5g}; within user tolerance={v['within_tolerance']}; "
                         f"prediction Δβ={v['prediction_error']['beta']:.4g}, Δα={v['prediction_error']['alpha']:.4g}")
        if comparison["kind"] == "combined_transport":
            lines.append("Model reconstruction only · Dual-plane verification incomplete")
        elif all(v["measured"] is not None for v in comparison["planes"].values()):
            lines.append("Both planes within tolerance" if all(
                v["within_tolerance"] for v in comparison["planes"].values()) else "Outside tolerance")
        else:
            lines.append("Partial remeasurement · Dual-plane verification incomplete")
        lines.append(comparison["note"])
        if comparison.get("uncertainty"):
            lines.append("Imported fit quality / uncertainty available in tooltip and archive.")
            self.comparison_label.setToolTip(json.dumps(comparison["uncertainty"], indent=2))
        else:
            self.comparison_label.setToolTip("")
        if comparison.get("executed_minus_suggested"):
            differences = comparison["executed_minus_suggested"]
            lines.append("Executed − suggested K1: " + ", ".join(f"{q} {v:+.3g}" for q, v in differences.items()))
        self.comparison_label.setText("\n".join(lines))
        if persist:
            if not scan or getattr(self, "archive_path", None):
                self.archive()
            if scan and self.combine.round:
                try:
                    self.combine.round.save("comparison.json", comparison)
                except OSError as exc:
                    self.status.setText(f"Could not save round comparison · {exc}")
        if self.tracking_panel and self.result.tracking:
            self.tracking_panel.display(self.result, comparison, historical=self.stale)

    def stop(self):
        if self.worker and self.worker.isRunning():
            self.worker.requestInterruption()
            if self.tracking_active:
                self.tracking_panel.summary.setText("Cancelling tracking…")
                return
            elif self.optimizing:
                self.blackbox_panel.summary.setText("Cancelling optimization…")
                return
            self.status.setText("Cancelling after the current model call…")

    def shutdown(self):
        self.stop()
        done = not self.worker or not self.worker.isRunning() or self.worker.wait(100)
        if done:
            self.release_vm()
        return done
