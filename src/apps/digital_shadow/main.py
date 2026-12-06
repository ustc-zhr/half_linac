from __future__ import annotations

import argparse
import json
import math
import os
from pathlib import Path
import shutil
import signal
import sys
import uuid
from dataclasses import replace
from datetime import datetime, timezone
from time import time

ROOT = next(parent for parent in Path(__file__).resolve().parents if (parent / "repo_bootstrap.py").is_file())
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
from repo_bootstrap import ensure_repo_import_path
ensure_repo_import_path(__file__)

from PyQt5.QtCore import Qt, QTimer, QUrl
from PyQt5.QtGui import QColor, QDesktopServices
from PyQt5.QtWidgets import (
    QApplication, QCheckBox, QComboBox, QDoubleSpinBox, QFileDialog, QFormLayout, QGroupBox, QHBoxLayout, QHeaderView,
    QLabel, QLineEdit, QListWidget, QListWidgetItem, QMainWindow, QMenu, QPlainTextEdit,
    QPushButton, QScrollArea, QSizePolicy, QSplitter, QTableWidget, QTableWidgetItem,
    QTabWidget, QToolButton, QVBoxLayout, QWidget, QDialog,
)
from matplotlib.backends.backend_qt5agg import FigureCanvasQTAgg
from matplotlib.figure import Figure
from matplotlib.ticker import MaxNLocator
from half_linac.src.shared.tracking.view import TrackingView
from half_linac.src.shared.tracking.export_button import ExportRunButton

from half_linac.src.apps.digital_shadow.appearance import BeamMotif, DARK, LIGHT, text_label, style_window
from half_linac.src.apps.digital_shadow.forms import RequestForm
from half_linac.src.apps.digital_shadow.jobs import read_archive, read_object, ShadowJobController
from half_linac.src.apps.digital_shadow.profile_view import PAIRING_LABELS, ProfileReplayView
from half_linac.src.shared.app_theme import resolve_initial_theme
from half_linac.src.shared.digital_shadow.example import write_example
from half_linac.src.shared.digital_shadow.gun_voltage import GUN_CAPTURE, GUN_KEY, gun_readback_kv
from half_linac.src.shared.digital_shadow.impact_model import IMPACT_NOMINAL, IMPACT_SNAPSHOT, IMPACT_SOLENOIDS, IMPACT_VARIANT_LABELS
from half_linac.src.shared.digital_shadow.coupled_capture import COUPLED_SCHEMA, field_points, site_field_mapping
from half_linac.src.shared.digital_shadow.models import ShadowRequest, timestamp
from half_linac.src.shared.digital_shadow.particle_capture import CAPTURE_COMMAND, CAPTURE_SOURCES, EVIDENCE_FILE, FOLLOW_COMMAND
from half_linac.src.shared.digital_shadow.particle_model import (
    DEFAULT_COUPLED_ELEGANT_TIMEOUT_S, DEFAULT_IMPACT_TIMEOUT_S, PARTICLE_REQUEST_SCHEMA, PARTICLE_RUN_KIND,
    SOURCE_LABELS, ParticleModelRequest,
)
from half_linac.src.shared.digital_shadow.pipeline import prepare_model
from half_linac.src.shared.digital_shadow.profile_images import COMMAND as IMAGE_IMPORT_COMMAND, KIND as IMAGE_IMPORT_KIND
from half_linac.src.shared.digital_shadow.profile_replay import KIND as PROFILE_KIND
from half_linac.src.shared.digital_shadow.what_if import (
    FrozenHorizontalBeam, REPLAY_DECKS, WHAT_IF_COMMAND, WHAT_IF_KIND, WHAT_IF_SCHEMA, WhatIfRequest,
)
from half_linac.src.shared.digital_shadow.what_if_archive import (
    ARCHIVE_COMMANDS, ARCHIVE_KINDS, COMPARE_COMMAND, COMPARE_KIND, REPLAY_COMMAND, REPLAY_KIND, archive_directory,
)
from half_linac.src.shared.digital_shadow.vm_capture import build_vm_capture_plan
from half_linac.src.shared.digital_shadow.real_capture import build_real_capture_plan, verify_real_evidence
from half_linac.src.shared.digital_shadow.real_demo import demo_request
from half_linac.src.shared.digital_shadow.solenoid_map import COILS
from half_linac.src.shared.digital_shadow.image_store import store_usage
from half_linac.src.shared.machine_profile.models import ControlBackendConfig
from half_linac.src.shared.machine_profile.loader import load_model_context
from half_linac.src.shared.machine_state import load_snapshot, snapshot_from_dict
from half_linac.src.shared.runtime_state import read_runtime_state, write_runtime_state
from half_linac.src.shared.window_activation import install_qt_window_raise_handler


IMPACT_STATISTICS = (
    ("Forward particles", "forward_particles", "particles"),
    ("Selected particles", "particles", "particles"),
    ("Selected charge", "charge_pc", "pC"),
    ("Reference momentum", "p_ref_mev_c", "MeV/c"),
    ("Mean kinetic energy", "mean_kinetic_mev", "MeV"),
    ("RMS energy spread", "rms_energy_kev", "keV"),
    ("Horizontal RMS", "sigma_x_mm", "mm"),
    ("Vertical RMS", "sigma_y_mm", "mm"),
    ("RMS duration", "sigma_t_ps", "ps"),
    ("Horizontal normalized emittance", "emit_nx_mm_mrad", "mm·mrad"),
    ("Vertical normalized emittance", "emit_ny_mm_mrad", "mm·mrad"),
)


class DigitalShadowWindow(QMainWindow):
    def __init__(self, *, output_root=None, parent=None):
        super().__init__(parent)
        self.context = load_model_context("half")  # Model-only; never inherits a live real connection.
        self.current_archive = None
        self._close_pending = False
        self._imported_archives = set()
        self._particle_evidence_selection = (None, None)
        self._follow_state = None
        self._displayed_follow_run = None
        self._what_if_beam = None
        self.colors = DARK if resolve_initial_theme() == "dark" else LIGHT
        self.setWindowTitle("HALF · Digital Shadow")
        self.setMinimumSize(980, 640)
        screen = self.screen().availableGeometry()
        self.resize(min(1360, screen.width() - 16), min(900, screen.height() - 48))
        self.controller = ShadowJobController(ROOT, self)
        self.controller.message.connect(self._append_log)
        self.controller.state_changed.connect(self._job_state)
        self.controller.completed.connect(self._job_completed)
        self.controller.follow_update.connect(self._show_follow_update)
        self._follow_timer = QTimer(self)
        self._follow_timer.timeout.connect(self._update_follow_status)

        central = QWidget(self)
        central.setObjectName("shell")
        self.setCentralWidget(central)
        layout = QVBoxLayout(central)
        layout.setContentsMargins(18, 10, 18, 8)
        layout.setSpacing(6)
        self.tabs = QTabWidget(central)
        self.tabs.setObjectName("navigation")
        brand = QWidget(self.tabs)
        header = QHBoxLayout(brand)
        header.setContentsMargins(0, 0, 28, 4)
        header.addWidget(BeamMotif(self.colors, compact=True))
        header.addWidget(text_label("Digital Shadow", "brand"))
        self.tabs.setCornerWidget(brand, Qt.TopLeftCorner)
        self.context_label = text_label("", "context")
        self.tabs.setCornerWidget(self.context_label, Qt.TopRightCorner)
        layout.addWidget(self.tabs, 1)
        self._build_run_page(output_root or ROOT / "runs/digital_shadow_gui/half")
        self._build_history_page()
        footer = QHBoxLayout()
        self.status_label = text_label("Ready · no PV reads until a live capture is explicitly started", "caption", central)
        self.status_label.setWordWrap(True)
        self.controller.progress.connect(self._set_status)
        self.log_toggle = QToolButton(central)
        self.log_toggle.setText("Show log")
        self.log_toggle.setCheckable(True)
        footer.addWidget(self.status_label, 1)
        footer.addWidget(self.log_toggle)
        layout.addLayout(footer)
        self.log = QPlainTextEdit(central)
        self.log.setReadOnly(True)
        self.log.document().setMaximumBlockCount(1500)
        self.log.setMaximumHeight(160)
        self.log.hide()
        self.log_toggle.toggled.connect(self.log.setVisible)
        self.log_toggle.toggled.connect(lambda shown: self.log_toggle.setText("Hide log" if shown else "Show log"))
        layout.addWidget(self.log)
        for table in (self.form.diagnostics, self.results, self.image_results):
            table.setShowGrid(False)
            table.setAlternatingRowColors(True)
            table.setSelectionBehavior(QTableWidget.SelectRows)
            table.verticalHeader().setDefaultSectionSize(30)
        style_window(self, self.colors)
        self._mode_changed()
        self.refresh_history()

    def _build_run_page(self, output_root):
        page = QWidget(self)
        page.setObjectName("page")
        page_layout = QVBoxLayout(page)
        page_layout.setContentsMargins(0, 12, 0, 3)
        page_layout.setSpacing(12)
        toolbar = QHBoxLayout()
        toolbar.addWidget(text_label("Mode", "caption"))
        self.mode = QComboBox(page)
        self.mode.addItem("Offline snapshot replay", "replay")
        self.mode.addItem("VM · capture once and predict", "run-vm")
        self.mode.addItem("Offline real capture demo · NO PV", "demo-real")
        self.mode.addItem("Real · capture once · READ ONLY", "run-real")
        self.mode.addItem("Offline particle model", "run-model")
        self.mode.addItem("Offline what-if · QT02 → PRF08", WHAT_IF_COMMAND)
        self.import_button = QPushButton("Import request…", page)
        self.export_button = QPushButton("Export request…", page)
        self.example_button = QPushButton("Load VM example", page)
        self.run_button = QPushButton("Run replay", page)
        self.run_button.setObjectName("primary")
        self.stop_button = QPushButton("Stop", page)
        self.stop_button.setEnabled(False)
        for widget in (self.mode, self.example_button):
            toolbar.addWidget(widget)
        toolbar.addStretch()
        toolbar.addWidget(self.stop_button)
        toolbar.addWidget(self.run_button)
        page_layout.addLayout(toolbar)

        splitter = QSplitter(Qt.Horizontal, page)
        splitter.setHandleWidth(10)
        splitter.setChildrenCollapsible(False)
        setup = QWidget()
        setup.setObjectName("panel")
        setup_layout = QVBoxLayout(setup)
        setup_layout.setContentsMargins(12, 12, 12, 10)
        setup_layout.addWidget(text_label("Draft for next run", "section"))
        self.setup_tabs = QTabWidget(setup)
        self.setup_tabs.setObjectName("setupTabs")
        setup_layout.addWidget(self.setup_tabs, 1)
        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        input_panel = QWidget()
        input_panel.setObjectName("surface")
        input_layout = QVBoxLayout(input_panel)
        input_layout.setContentsMargins(1, 8, 6, 6)
        input_layout.setAlignment(Qt.AlignTop)
        input_layout.setSpacing(12)
        scroll.setWidget(input_panel)
        self.setup_tabs.addTab(scroll, "Inputs")
        self.path_panel = QGroupBox("Source files", input_panel)
        paths = QFormLayout(self.path_panel)
        input_layout.addWidget(self.path_panel)
        self.snapshot_edit = QLineEdit(page)
        self.snapshot_edit.setPlaceholderText("Choose a machine snapshot")
        self.evidence_edit = QLineEdit(page)
        self.evidence_edit.setPlaceholderText("Choose capture evidence")
        self.evidence_edit.setToolTip("Required for real snapshot replay. VM snapshots can be replayed without capture evidence.")
        self.runtime_edit = QLineEdit(page)
        self.runtime_edit.setPlaceholderText("Default: this checkout's VM runtime; browse for another VM instance")
        self.output_edit = QLineEdit(str(Path(output_root)), page)
        self.snapshot_row = self._path_row(self.snapshot_edit, lambda: self._choose_file(self.snapshot_edit))
        self.evidence_row = self._path_row(self.evidence_edit, lambda: self._choose_file(self.evidence_edit))
        self.runtime_row = self._path_row(self.runtime_edit, lambda: self._choose_file(self.runtime_edit))
        self.snapshot_label = QLabel("Snapshot JSON", page)
        self.evidence_label = QLabel("Evidence JSON", page)
        self.runtime_label = QLabel("VM runtime JSON", page)
        paths.addRow(self.snapshot_label, self.snapshot_row)
        paths.addRow(self.evidence_label, self.evidence_row)
        paths.addRow(self.runtime_label, self.runtime_row)
        self.storage_panel = QWidget()
        self.storage_panel.setObjectName("surface")
        storage = QVBoxLayout(self.storage_panel)
        storage.setAlignment(Qt.AlignTop)
        storage.addWidget(text_label("Output directory", "section"))
        storage.addWidget(self._path_row(self.output_edit, self._choose_output))
        self.setup_tabs.addTab(self.storage_panel, "Output && storage")
        image_row = QWidget(page)
        image_layout = QVBoxLayout(image_row)
        image_layout.setContentsMargins(0, 0, 0, 0)
        self.save_images = QCheckBox("Save one original frame per screen", page)
        self.save_images.setToolTip("Optional lossless archive; no continuous recording. Replay reuses existing image objects.")
        self.image_limit = QDoubleSpinBox(page)
        self.image_limit.setRange(.01, 10000)
        self.image_limit.setValue(10)
        self.image_limit.setSuffix(" GiB limit")
        self.image_usage = QLabel(page)
        self.image_usage.setWordWrap(True)
        image_layout.addWidget(self.save_images)
        image_layout.addWidget(self.image_limit, 0, Qt.AlignLeft)
        image_layout.addWidget(self.image_usage)
        self.image_label = text_label("Image archive", "section")
        storage.addSpacing(12)
        storage.addWidget(self.image_label)
        storage.addWidget(image_row)
        self.image_row = image_row
        self.background_edit = QLineEdit(page)
        self.background_edit.setPlaceholderText("Optional per-screen background path/provenance JSON; native camera orientation")
        self.background_row = self._path_row(self.background_edit, lambda: self._choose_file(self.background_edit))
        self.background_label = QLabel("Backgrounds JSON", page)
        storage.addWidget(self.background_label)
        storage.addWidget(self.background_row)
        self.save_images.toggled.connect(self._image_options_changed)
        self.image_limit.valueChanged.connect(self._update_image_usage)
        self.output_edit.editingFinished.connect(self._update_image_usage)
        self.form = RequestForm(self.context)
        input_layout.addWidget(self.form)
        self._build_particle_form(input_layout)
        self._build_what_if_form(input_layout)
        request_actions = QHBoxLayout()
        request_actions.addWidget(self.import_button)
        request_actions.addWidget(self.export_button)
        request_actions.addStretch()
        setup_layout.addLayout(request_actions)
        splitter.addWidget(setup)

        result_scroll = QScrollArea()
        result_scroll.setObjectName("panel")
        result_scroll.setWidgetResizable(True)
        splitter.addWidget(result_scroll)
        result_panel = QWidget()
        result_panel.setObjectName("surface")
        result_layout = QVBoxLayout(result_panel)
        result_layout.setContentsMargins(17, 14, 17, 14)
        result_layout.setSpacing(8)
        result_scroll.setWidget(result_panel)
        result_header = QHBoxLayout()
        result_header.addWidget(text_label("Results", "section"))
        result_header.addStretch()
        self.result_title = text_label("", "caption")
        result_header.addWidget(self.result_title)
        result_layout.addLayout(result_header)
        self.archive_identity = QLabel("No archived run selected", result_panel)
        self.archive_identity.setTextFormat(Qt.PlainText)
        self.archive_identity.setWordWrap(True)
        self.archive_identity.setTextInteractionFlags(Qt.TextSelectableByMouse)
        result_layout.addWidget(self.archive_identity)
        self.load_result_inputs = QPushButton("Load displayed inputs as draft", result_panel)
        self.load_result_inputs.setEnabled(False)
        self.load_result_inputs.clicked.connect(self._use_archive_inputs)
        archive_actions = QHBoxLayout()
        archive_actions.addWidget(self.load_result_inputs)
        self.evolution_button = QPushButton("Beam evolution…", result_panel)
        self.evolution_button.setEnabled(False)
        self.evolution_button.clicked.connect(self._show_evolution)
        archive_actions.addWidget(self.evolution_button)
        self.profile_replay_button = QPushButton("Compare profiles…", result_panel)
        self.profile_replay_button.clicked.connect(self._start_profile_replay)
        self.profile_replay_button.hide()
        archive_actions.addWidget(self.profile_replay_button)
        self.export_run_button = ExportRunButton(lambda: (self.current_archive or {}).get("run_dir"), result_panel)
        archive_actions.addWidget(self.export_run_button)
        archive_actions.addStretch()
        result_layout.addLayout(archive_actions)
        self.result_banner = QLabel(result_panel)
        self.result_banner.setObjectName("banner")
        self.result_banner.setTextFormat(Qt.PlainText)
        self.result_banner.setWordWrap(True)
        result_layout.addWidget(self.result_banner)
        self.empty_result = QWidget()
        empty = QVBoxLayout(self.empty_result)
        empty.setAlignment(Qt.AlignVCenter)
        empty.addWidget(BeamMotif(self.colors))
        self.empty_title = text_label("Awaiting a result", "emptyTitle")
        self.empty_hint = text_label("", "caption")
        self.empty_hint.setWordWrap(True)
        for widget in (self.empty_title, self.empty_hint):
            widget.setAlignment(Qt.AlignCenter)
            empty.addWidget(widget)
        self.empty_open = self._archive_picker("Open archive…", self._open_archive_dialog, self.empty_result)
        empty.addSpacing(8)
        empty.addWidget(self.empty_open, 0, Qt.AlignHCenter)
        result_layout.addWidget(self.empty_result, 1)
        self.what_if_readouts = QWidget()
        readouts = QHBoxLayout(self.what_if_readouts)
        readouts.setContentsMargins(0, 5, 0, 5)
        self.what_if_values = {}
        for case in ("current", "candidate"):
            card = QWidget()
            card.setObjectName("endpoint")
            fields = QVBoxLayout(card)
            fields.setContentsMargins(14, 12, 14, 12)
            fields.addWidget(text_label(case.capitalize(), "caption"))
            width = text_label("", "metric")
            strength = text_label("", "caption")
            fields.addWidget(width)
            fields.addWidget(strength)
            self.what_if_values[case] = (width, strength)
            readouts.addWidget(card, 1)
        result_layout.addWidget(self.what_if_readouts)
        self.figure = Figure(figsize=(6, 2.8), tight_layout=True)
        self.canvas = FigureCanvasQTAgg(self.figure)
        self.canvas.setSizePolicy(QSizePolicy.Ignored, QSizePolicy.Ignored)
        self.canvas.setMinimumHeight(195)
        result_layout.addWidget(self.canvas, 1)
        table_header = QHBoxLayout()
        self.table_title = text_label("Diagnostics", "section")
        table_header.addWidget(self.table_title)
        table_header.addStretch()
        self.comparison_source = QComboBox(result_panel)
        self.comparison_source.addItem("SIZE / scalar diagnostics", "scalar")
        self.comparison_source.addItem("Image ROI RMS", "image")
        self.comparison_source.setToolTip("Image RMS comparisons retain their own source, ROI and background. SIZE values keep their original definitions.")
        table_header.addWidget(self.comparison_source)
        result_layout.addLayout(table_header)
        self.comparison_hint = QLabel(result_panel)
        self.comparison_hint.setObjectName("hint")
        self.comparison_hint.setWordWrap(True)
        self.comparison_hint.hide()
        result_layout.addWidget(self.comparison_hint)
        self.results = QTableWidget(0, 7, result_panel)
        self.results.setHorizontalHeaderLabels(["Diagnostic", "Predicted RMS", "Observed width", "Residual", "Unit", "Status", "Reason"])
        self.results.setEditTriggers(QTableWidget.NoEditTriggers)
        self.results.horizontalHeader().setSectionResizeMode(QHeaderView.ResizeToContents)
        self.results.horizontalHeader().setSectionResizeMode(6, QHeaderView.Stretch)
        self.results.verticalHeader().hide()
        self.results.setMinimumHeight(136)
        result_layout.addWidget(self.results, 1)
        self.details_toggle = QToolButton(result_panel)
        self.details_toggle.setText("Snapshot, request and result details")
        self.details_toggle.setCheckable(True)
        self.details = QPlainTextEdit(result_panel)
        self.details.setReadOnly(True)
        self.details.setMaximumHeight(190)
        self.details.hide()
        self.details_toggle.toggled.connect(self.details.setVisible)
        disclosures = QHBoxLayout()
        disclosures.addWidget(self.details_toggle)
        self.images_toggle = QToolButton(result_panel)
        self.images_toggle.setText("Saved images · ROI RMS [mm]")
        self.images_toggle.setCheckable(True)
        self.images_toggle.hide()
        self.image_results = QTableWidget(0, 6, result_panel)
        self.image_results.setHorizontalHeaderLabels(["Screen", "Original dtype", "Stored KiB", "RMS X", "RMS Y", "Status / reason"])
        self.image_results.setEditTriggers(QTableWidget.NoEditTriggers)
        self.image_results.horizontalHeader().setSectionResizeMode(QHeaderView.ResizeToContents)
        self.image_results.horizontalHeader().setSectionResizeMode(5, QHeaderView.Stretch)
        self.image_results.verticalHeader().hide()
        self.image_results.setMaximumHeight(155)
        self.image_results.hide()
        self.images_toggle.toggled.connect(self.image_results.setVisible)
        disclosures.addWidget(self.images_toggle)
        disclosures.addStretch()
        result_layout.addLayout(disclosures)
        result_layout.addWidget(self.details)
        result_layout.addWidget(self.image_results)
        self.what_if_spacer = QWidget(result_panel)
        self.what_if_spacer.hide()
        result_layout.addWidget(self.what_if_spacer, 1)
        self.comparison_source.currentIndexChanged.connect(self._show_comparison_rows)
        splitter.setSizes([400, 890])
        splitter.setStretchFactor(0, 0)
        splitter.setStretchFactor(1, 1)
        page_layout.addWidget(splitter, 1)
        self.tabs.addTab(page, "Workspace")
        self.mode.currentIndexChanged.connect(self._mode_changed)
        self.import_button.clicked.connect(self._import_request_dialog)
        self.export_button.clicked.connect(self._export_request_dialog)
        self.example_button.clicked.connect(self.load_example)
        self.run_button.clicked.connect(self.run_task)
        self.stop_button.clicked.connect(self.controller.stop)

    def _build_what_if_form(self, parent_layout):
        self.what_if_form = QGroupBox("QT02 → PRF08", self)
        fields = QFormLayout(self.what_if_form)
        self.what_if_source = QLabel("Choose frozen_fit.json from a QT02 → PRF08 run", self.what_if_form)
        self.what_if_source.setObjectName("caption")
        self.what_if_source.setTextFormat(Qt.PlainText)
        self.what_if_source.setWordWrap(True)
        choose = QPushButton("Load frozen fit…", self.what_if_form)
        choose.clicked.connect(self._choose_what_if_fit)
        choose.setSizePolicy(QSizePolicy.Maximum, QSizePolicy.Fixed)
        fields.addRow(choose)
        fields.addRow(self.what_if_source)
        self.current_k1 = QLineEdit(self.what_if_form)
        self.candidate_k1 = QLineEdit(self.what_if_form)
        fields.addRow("Current K₁ [m⁻²]", self.current_k1)
        fields.addRow("Candidate K₁ [m⁻²]", self.candidate_k1)
        parent_layout.addWidget(self.what_if_form, alignment=Qt.AlignTop)

    def _choose_what_if_fit(self):
        archive_root = ROOT / "runs/qt02_prf08_validation"
        path, _ = QFileDialog.getOpenFileName(self, "Load QT02 → PRF08 frozen fit",
            str(archive_root if archive_root.is_dir() else ROOT / "runs"), "JSON files (*.json)")
        if path:
            try:
                self._set_what_if_beam(FrozenHorizontalBeam.load(path))
            except (ValueError, KeyError, TypeError, OSError) as error:
                self._error(error)

    def _set_what_if_beam(self, beam):
        self._what_if_beam = beam
        lower, upper = beam.scan_k1_range
        self.what_if_source.setText(f"{beam.scan}\n{beam.energy_mev:g} MeV · archived K₁ {lower:g}–{upper:g} m⁻²")
        self.what_if_source.setToolTip(self.what_if_source.text())

    def _build_particle_form(self, parent_layout):
        self.particle_form = QGroupBox("Particle model", self)
        form = QFormLayout(self.particle_form)
        self.particle_scope = QComboBox(self.particle_form)
        for label, value in (("Downstream only", "downstream"), ("Pre-injector only", "preinjector"),
                             ("Coupled", "coupled")):
            self.particle_scope.addItem(label, value)
        self.particle_source = QComboBox(self.particle_form)
        for value, label in SOURCE_LABELS.items():
            self.particle_source.addItem(label, value)
        self.particle_parameter_source = QComboBox(self.particle_form)
        self.particle_parameter_source.addItem("Design", "design")
        self.particle_parameter_source.addItem("Saved quadrupole snapshot", "snapshot")
        self.particle_path = QLineEdit(self.particle_form)
        self.particle_path_row = self._path_row(self.particle_path, self._choose_particle_file)
        self.particle_snapshot = QLineEdit(self.particle_form)
        self.particle_snapshot_row = self._path_row(self.particle_snapshot, lambda: self._choose_file(self.particle_snapshot))
        self.particle_capture_controls = QWidget(self.particle_form)
        actions = QVBoxLayout(self.particle_capture_controls)
        actions.setContentsMargins(0, 0, 0, 0)
        self.particle_capture_source = QComboBox(self.particle_capture_controls)
        for value, label in CAPTURE_SOURCES.items():
            self.particle_capture_source.addItem(label, value)
        self.capture_particle_button = QPushButton("Capture snapshot", self.particle_capture_controls)
        self.follow_particle_button = QPushButton("Follow", self.particle_capture_controls)
        actions.addWidget(self.particle_capture_source)
        buttons = QHBoxLayout()
        buttons.addWidget(self.capture_particle_button)
        buttons.addWidget(self.follow_particle_button)
        buttons.addStretch()
        actions.addLayout(buttons)
        self.capture_particle_button.clicked.connect(lambda: self._start_particle_capture(CAPTURE_COMMAND))
        self.follow_particle_button.clicked.connect(lambda: self._start_particle_capture(FOLLOW_COMMAND))
        self.particle_handoff = QLineEdit(self.particle_form)
        self.particle_handoff.setPlaceholderText("Optional")
        self.particle_handoff_row = self._path_row(self.particle_handoff, lambda: self._choose_file(self.particle_handoff))
        self.impact_benchmark = QLineEdit(os.environ.get("HALF_IMPACT_BENCHMARK", ""), self.particle_form)
        self.impact_library = QLineEdit(os.environ.get("HALF_IMPACT_LIB_DIR", ""), self.particle_form)
        self.impact_variant = QComboBox(self.particle_form)
        self.impact_variant.setSizeAdjustPolicy(QComboBox.AdjustToMinimumContentsLengthWithIcon)
        self.impact_variant.setMinimumContentsLength(12)
        self.impact_variant.currentTextChanged.connect(self.impact_variant.setToolTip)
        for value, label in IMPACT_VARIANT_LABELS.items():
            self.impact_variant.addItem(label, value)
        self.coupled_actions = QWidget(self.particle_form)
        coupled_layout = QHBoxLayout(self.coupled_actions)
        coupled_layout.setContentsMargins(0, 0, 0, 0)
        self.prepare_coupled = QPushButton("Prepare inputs", self.coupled_actions)
        self.capture_coupled = QPushButton("Capture real and run", self.coupled_actions)
        for button in (self.prepare_coupled, self.capture_coupled):
            coupled_layout.addWidget(button)
        self.prepare_coupled.clicked.connect(lambda: self._start_coupled_action(live=False))
        self.capture_coupled.clicked.connect(lambda: self._start_coupled_action(live=True))
        self.gun_voltage_row = QWidget(self.particle_form)
        gun_layout = QHBoxLayout(self.gun_voltage_row)
        gun_layout.setContentsMargins(0, 0, 0, 0)
        self.gun_voltage = QLineEdit(self.gun_voltage_row)
        self.gun_voltage.setPlaceholderText("P0 nominal")
        self._gun_edited()
        self.gun_voltage.textChanged.connect(self._gun_edited)
        gun_layout.addWidget(self.gun_voltage, 1)
        self.read_gun_button = QPushButton("Read real PV", self.gun_voltage_row)
        self.read_gun_button.setToolTip("Capture the HALF DC gun voltage readback once")
        self.read_gun_button.clicked.connect(self._read_gun_voltage)
        gun_layout.addWidget(self.read_gun_button)
        self.solenoid_row = QWidget(self.particle_form)
        solenoids = QFormLayout(self.solenoid_row)
        solenoids.setContentsMargins(0, 0, 0, 0)
        self.solenoid_currents = {}
        for name in COILS:
            field = QLineEdit(self.solenoid_row)
            solenoids.addRow(name, field)
            self.solenoid_currents[name] = field
        self.impact_benchmark_row = self._path_row(self.impact_benchmark, lambda: self._choose_directory(self.impact_benchmark))
        self.impact_library_row = self._path_row(self.impact_library, lambda: self._choose_directory(self.impact_library))
        self.particle_timeout_s = ParticleModelRequest().model_timeout_s
        self.impact_timeout_s = DEFAULT_IMPACT_TIMEOUT_S
        self.coupled_impact_timeout_s = DEFAULT_IMPACT_TIMEOUT_S
        self.coupled_elegant_timeout_s = DEFAULT_COUPLED_ELEGANT_TIMEOUT_S
        self.particle_hint = QLabel(self.particle_form)
        self.particle_hint.setObjectName("caption")
        self.particle_hint.setWordWrap(True)
        form.addRow("Scope", self.particle_scope)
        form.addRow("Beam source", self.particle_source)
        form.addRow("Beam file", self.particle_path_row)
        form.addRow("Model parameters", self.particle_parameter_source)
        form.addRow("Snapshot JSON", self.particle_snapshot_row)
        form.addRow("Capture source", self.particle_capture_controls)
        form.addRow("IMPACT-T handoff JSON", self.particle_handoff_row)
        form.addRow("Upstream case", self.impact_variant)
        form.addRow(self.coupled_actions)
        form.addRow("DC gun HV [kV]", self.gun_voltage_row)
        form.addRow("Coil currents [A]", self.solenoid_row)
        form.addRow("P0 benchmark directory", self.impact_benchmark_row)
        form.addRow("IMPACT-T library directory", self.impact_library_row)
        form.addRow(self.particle_hint)
        for field in (self.particle_scope, self.particle_source, self.particle_parameter_source, self.particle_capture_source,
                      self.impact_variant):
            field.currentIndexChanged.connect(self._particle_options_changed)
        parent_layout.addWidget(self.particle_form)

    def _choose_particle_file(self):
        file_filter = ("Saved beam JSON (*.json)" if self.particle_source.currentData() == "archived"
                       else "SDDS particle files (*.sdds *.bun *.dat);;All files (*)")
        filename, _ = QFileDialog.getOpenFileName(self, "Select particle input", self.particle_path.text(), file_filter)
        if filename:
            self.particle_path.setText(filename)

    def _particle_options_changed(self, *args):
        if self.mode.currentData() != "run-model":
            return
        scope = self.particle_scope.currentData()
        active = scope == "downstream"
        preinjector = scope == "preinjector"
        coupled = scope == "coupled"
        form = self.particle_form.layout()
        for field in (self.particle_source, self.particle_parameter_source, self.particle_path_row):
            visible = active and (field is not self.particle_path_row or self.particle_source.currentData() != "generated")
            field.setVisible(visible)
            form.labelForField(field).setVisible(visible)
        full_line = (preinjector or coupled) and self.impact_variant.currentData() == IMPACT_SNAPSHOT
        snapshot = coupled or full_line or (active and self.particle_parameter_source.currentData() == "snapshot")
        snapshot_label = form.labelForField(self.particle_snapshot_row)
        snapshot_label.setText("Full-line snapshot" if full_line else "VM snapshot JSON" if coupled else "Snapshot JSON")
        snapshot_label.setVisible(snapshot)
        self.particle_snapshot_row.setVisible(snapshot)
        handoff = active and snapshot and self.particle_source.currentData() == "archived"
        form.labelForField(self.particle_handoff_row).setVisible(handoff)
        self.particle_handoff_row.setVisible(handoff)
        live_controls = active and snapshot
        form.labelForField(self.particle_capture_controls).setVisible(live_controls)
        self.particle_capture_controls.setVisible(live_controls)
        self.follow_particle_button.setEnabled(handoff)
        show_runtime = live_controls and self.particle_capture_source.currentData() == "vm"
        self.runtime_label.setVisible(show_runtime)
        self.runtime_row.setVisible(show_runtime)
        self.path_panel.setVisible(show_runtime)
        for row in (self.impact_variant, self.gun_voltage_row, self.impact_benchmark_row, self.impact_library_row):
            form.labelForField(row).setVisible(preinjector or coupled)
            row.setVisible(preinjector or coupled)
        if full_line:
            self.gun_voltage_row.hide()
            form.labelForField(self.gun_voltage_row).hide()
        self.coupled_actions.setVisible(full_line and coupled)
        mapping_error = ""
        if full_line and coupled:
            try:
                field_points(self.context.profile, site_field_mapping())
            except (KeyError, ValueError, OSError) as error:
                mapping_error = str(error)
            self.capture_coupled.setEnabled(not mapping_error)
            self.capture_coupled.setToolTip(mapping_error or "Read all model inputs once, then track IMPACT-T → ELEGANT")
        solenoids = (preinjector or coupled) and self.impact_variant.currentData() == IMPACT_SOLENOIDS
        self.solenoid_row.setVisible(solenoids)
        form.labelForField(self.solenoid_row).setVisible(solenoids)
        hint = "ALL_MAIN · C#1 entrance · ELEGANT tracking"
        if snapshot:
            hint += "\nUses all required snapshot quadrupoles. Other settings come from the design model."
        if self.particle_source.currentData() == "generated":
            hint += "\nUses the tracking template's bunch, reference momentum and seed."
        elif self.particle_source.currentData() == "archived":
            hint += "\nRequires a particle archive for this entrance. RF settings come from the design model."
        if preinjector:
            hint = "Native screen at z = 9.2994809 m\nAllow about 1–1.5 hours for tracking."
        if coupled:
            hint = "ALL_MAIN · C#1 entrance\n0 mm nominal handoff"
        if full_line:
            hint = "Frozen gun HV and K1 readbacks · five B setpoints [G] · P0 RF and emission"
            if mapping_error:
                hint += f"\nReal capture unavailable · {mapping_error}"
        engine = {"preinjector": "IMPACT-T", "coupled": "IMPACT-T → ELEGANT", "downstream": "ELEGANT"}[scope]
        mode_label = "Full-line snapshot" if coupled and full_line else "Offline particle model"
        self.context_label.setText(f"HALF · {engine} · {mode_label} · READ ONLY")
        self.particle_hint.setText(hint)
        self.run_button.setText({"preinjector": "Run IMPACT-T", "coupled": "Run coupled model",
                                 "downstream": "Run particle model"}[scope])
        self.run_button.setEnabled(not self.controller.busy)

    def _current_request(self):
        mode = self.mode.currentData()
        if mode == WHAT_IF_COMMAND:
            if self._what_if_beam is None:
                raise ValueError("Load a frozen QT02 → PRF08 fit")
            return WhatIfRequest(self._what_if_beam, self.current_k1.text(), self.candidate_k1.text())
        if mode != "run-model":
            if not self.form.provenance.text().strip():
                self.setup_tabs.setCurrentIndex(0)
            return self.form.request()
        scope = self.particle_scope.currentData()
        if scope in ("preinjector", "coupled"):
            values = {
                "schema": PARTICLE_REQUEST_SCHEMA, "scope": scope,
                "impact_benchmark_dir": self.impact_benchmark.text(),
                "impact_library_dir": self.impact_library.text(),
                "impact_variant": self.impact_variant.currentData(),
                "model_timeout_s": self.impact_timeout_s,
            }
            if values["impact_variant"] == IMPACT_SNAPSHOT:
                path = self.particle_snapshot.text().strip()
                selected, evidence = self._particle_evidence_selection
                if (selected != path or not evidence) and path:
                    evidence = str(Path(path).parent / EVIDENCE_FILE)
                values.update(parameter_source="snapshot", snapshot_path=path, capture_evidence_path=evidence)
            elif self.gun_voltage.text().strip():
                try:
                    values["gun_voltage_kv"] = float(self.gun_voltage.text())
                except ValueError:
                    raise ValueError("Enter the DC gun voltage magnitude in kV") from None
                values["gun_voltage_snapshot"] = self._gun_snapshot
            if values["impact_variant"] == IMPACT_SOLENOIDS:
                currents = {}
                for name, field in self.solenoid_currents.items():
                    try:
                        currents[name] = float(field.text())
                    except ValueError:
                        raise ValueError(f"Enter {name} current in A") from None
                values["solenoid_currents_a"] = currents
            if scope == "coupled":
                values.update(parameter_source="snapshot", snapshot_path=self.particle_snapshot.text(),
                              model_timeout_s=self.coupled_impact_timeout_s, elegant_timeout_s=self.coupled_elegant_timeout_s)
            return ParticleModelRequest.from_dict(values, base=Path.cwd())
        source = self.particle_source.currentData()
        parameters = self.particle_parameter_source.currentData()
        handoff_path = None
        if source == "archived" and parameters == "snapshot":
            handoff_path = self.particle_handoff.text().strip() or None
        snapshot_path = self.particle_snapshot.text().strip() if parameters == "snapshot" else None
        evidence_path = None
        if snapshot_path:
            snapshot_file = Path(snapshot_path).expanduser().resolve()
            selected, evidence = self._particle_evidence_selection
            sidecar = snapshot_file.parent / EVIDENCE_FILE
            evidence_path = evidence if str(snapshot_file) == selected else str(sidecar) if sidecar.is_file() else None
        return ParticleModelRequest.from_dict({
            "schema": PARTICLE_REQUEST_SCHEMA, "scope": scope,
            "beam_source": source, "beam_path": self.particle_path.text() if source != "generated" else None,
            "parameter_source": parameters, "snapshot_path": snapshot_path,
            "handoff_path": handoff_path, "capture_evidence_path": evidence_path,
            "model_timeout_s": self.particle_timeout_s,
        }, base=Path.cwd())

    def _build_history_page(self):
        page = QWidget(self)
        page.setObjectName("page")
        layout = QVBoxLayout(page)
        layout.setContentsMargins(0, 12, 0, 3)
        layout.setSpacing(12)
        toolbar = QHBoxLayout()
        for label, action in (("Refresh", self.refresh_history),
                              ("Open snapshot…", self._open_snapshot_dialog), ("Open directory", self.open_directory)):
            button = QPushButton(label, page)
            button.clicked.connect(action)
            toolbar.addWidget(button)
        archives = self._archive_picker("Open archive…", self._open_archive_dialog, page)
        self.import_profile_images_action = archives.menu().addAction("Import screen images…", self._import_profile_images)
        toolbar.insertWidget(1, archives)
        toolbar.addStretch()
        self.use_inputs_button = QPushButton("Use archived inputs for replay", page)
        self.use_inputs_button.setEnabled(False)
        self.use_inputs_button.clicked.connect(self._use_archive_inputs)
        toolbar.addWidget(self.use_inputs_button)
        layout.addLayout(toolbar)
        splitter = QSplitter(page)
        splitter.setHandleWidth(10)
        splitter.setChildrenCollapsible(False)
        library = QWidget()
        library.setObjectName("panel")
        library_layout = QVBoxLayout(library)
        library_layout.addWidget(text_label("Run archive", "section"))
        self.history = QListWidget()
        self.history.setAlternatingRowColors(True)
        library_layout.addWidget(self.history)
        splitter.addWidget(library)
        inspector = QWidget()
        inspector.setObjectName("panel")
        inspector_layout = QVBoxLayout(inspector)
        inspector_layout.addWidget(text_label("Archive details", "section"))
        self.history_details = QPlainTextEdit()
        self.history_details.setPlaceholderText("Select a run to inspect its inputs and results.")
        self.history_details.setReadOnly(True)
        inspector_layout.addWidget(self.history_details, 1)
        archive_actions = QHBoxLayout()
        self.import_scan_button = self._archive_picker("Import Emittance scan…", self._import_measurement, page)
        self.replay_prediction_button = QPushButton("Replay archived prediction", page)
        self.replay_prediction_button.clicked.connect(self._replay_prediction)
        for button in (self.import_scan_button, self.replay_prediction_button):
            button.setEnabled(False)
            archive_actions.addWidget(button)
        archive_actions.addStretch()
        inspector_layout.addLayout(archive_actions)
        splitter.addWidget(inspector)
        self.history.currentItemChanged.connect(self._history_selected)
        splitter.setSizes([380, 820])
        layout.addWidget(splitter, 1)
        self.tabs.addTab(page, "History")

    @staticmethod
    def _archive_picker(label, action, parent):
        button = QPushButton(label, parent)
        button.setProperty("popup", True)
        menu = QMenu(button)
        menu.addAction("Directory…", lambda: action(False))
        menu.addAction("ZIP…", lambda: action(True))
        button.setMenu(menu)
        return button

    def _path_row(self, edit, action):
        widget = QWidget(self)
        layout = QHBoxLayout(widget)
        layout.setContentsMargins(0, 0, 0, 0)
        button = QToolButton(widget)
        button.setText("…")
        button.setAccessibleName("Browse")
        button.setToolTip("Browse…")
        button.clicked.connect(action)
        layout.addWidget(edit, 1)
        layout.addWidget(button)
        return widget

    def _mode_changed(self, *args):
        mode = self.mode.currentData()
        particle = mode == "run-model"
        what_if = mode == WHAT_IF_COMMAND
        self.form.setVisible(not (particle or what_if))
        self.particle_form.setVisible(particle)
        self.what_if_form.setVisible(what_if)
        self.path_panel.setVisible(mode in ("replay", "run-vm"))
        self.setup_tabs.setCurrentIndex(0)
        self.form.set_diagnostic_backend("real" if mode in {"demo-real", "run-real"} else "vm")
        for widget in (self.snapshot_label, self.snapshot_row, self.evidence_label, self.evidence_row):
            widget.setVisible(mode == "replay")
        self.runtime_label.setVisible(mode == "run-vm")
        self.runtime_row.setVisible(mode == "run-vm")
        self.run_button.setText({"run-vm": "Capture VM & predict", "run-real": "Read real PVs & predict",
                                 "demo-real": "Run offline real demo", "replay": "Run replay",
                                 "run-model": "Run particle model", WHAT_IF_COMMAND: "Predict change"}[mode])
        self.run_button.setEnabled(not self.controller.busy)
        self.example_button.setVisible(not (particle or what_if))
        self.example_button.setText("Load real demo" if mode in {"demo-real", "run-real"} else "Load VM example")
        label = {"run-vm": "VM capture", "run-real": "REAL PV READS · explicit action", "demo-real": "SYNTHETIC · NO PV",
                 "replay": "Offline replay", "run-model": "Offline particle model",
                 WHAT_IF_COMMAND: "Offline QT02 → PRF08"}[mode]
        self.context_label.setText("Draft · HALF · " + label)
        self.context_label.setProperty("live", mode == "run-real")
        self.context_label.style().unpolish(self.context_label)
        self.context_label.style().polish(self.context_label)
        self._image_options_changed()
        self._particle_options_changed()
        if self.current_archive is None:
            self.result_banner.clear()
            self._show_comparison_rows()

    def _image_options_changed(self, *args):
        mode = self.mode.currentData()
        show_images = mode not in ("run-model", WHAT_IF_COMMAND)
        capture = show_images and mode != "replay"
        self.image_label.setVisible(show_images)
        self.image_row.setVisible(show_images)
        self.save_images.setEnabled(capture)
        self.image_limit.setEnabled(capture and self.save_images.isChecked())
        show_background = capture and self.save_images.isChecked()
        self.background_label.setVisible(show_background)
        self.background_row.setVisible(show_background)
        self._update_image_usage()

    def _update_image_usage(self, *args):
        try:
            usage = store_usage(Path(self.output_edit.text()).expanduser() / "image_store")
            used, limit = usage["used_bytes"] / 1024**3, self.image_limit.value()
            warning = " · near/full limit" if used >= limit * .8 else ""
            self.image_usage.setText(f"Images {used*1024:.1f} MiB / {limit:g} GiB · disk free {usage['free_bytes']/1024**3:.1f} GiB{warning}")
        except OSError as error:
            self.image_usage.setText(f"Storage unavailable: {error}")

    def _choose_file(self, edit):
        path, _ = QFileDialog.getOpenFileName(self, "Select JSON", edit.text(), "JSON files (*.json)")
        if path:
            edit.setText(path)

    def _choose_directory(self, edit):
        path = QFileDialog.getExistingDirectory(self, "Select directory", edit.text())
        if path:
            edit.setText(path)

    def _choose_output(self):
        path = QFileDialog.getExistingDirectory(self, "Output directory", self.output_edit.text())
        if path:
            self.output_edit.setText(path)
            self._update_image_usage()
            self.refresh_history()

    def _set_status(self, message, *, error=False):
        if bool(self.status_label.property("error")) != error:
            self.status_label.setProperty("error", error)
            self.status_label.style().unpolish(self.status_label)
            self.status_label.style().polish(self.status_label)
        self.status_label.setText(message)

    def _error(self, error):
        self._set_status(f"Error: {error}", error=True)
        self._append_log(f"Error: {error}\n")

    def _append_log(self, text):
        self.log.moveCursor(self.log.textCursor().End)
        self.log.insertPlainText(text)
        self.log.moveCursor(self.log.textCursor().End)

    def load_request_file(self, path):
        data = read_object(path)
        if data.get("schema") == WHAT_IF_SCHEMA:
            request = WhatIfRequest.from_dict(data)
            self._set_what_if_beam(request.beam)
            self.current_k1.setText(str(request.current_k1))
            self.candidate_k1.setText(str(request.candidate_k1))
            self.mode.setCurrentIndex(self.mode.findData(WHAT_IF_COMMAND))
            self._set_status("Offline what-if request loaded")
            return
        if data.get("schema") == PARTICLE_REQUEST_SCHEMA:
            request = ParticleModelRequest.from_file(path)
            self.mode.setCurrentIndex(self.mode.findData("run-model"))
            for widget, value in ((self.particle_scope, request.scope), (self.particle_source, request.beam_source),
                                  (self.particle_parameter_source, request.parameter_source)):
                widget.setCurrentIndex(widget.findData(value))
            self.particle_path.setText(request.beam_path or "")
            self.particle_snapshot.setText(request.snapshot_path or "")
            self.particle_handoff.setText(request.handoff_path or "")
            self._particle_evidence_selection = (request.snapshot_path, request.capture_evidence_path)
            self._set_gun_voltage(request.gun_voltage_kv, request.gun_voltage_snapshot)
            if request.scope in ("preinjector", "coupled"):
                self.impact_variant.setCurrentIndex(self.impact_variant.findData(request.impact_variant))
                if request.solenoid_currents_a is not None:
                    for name, current in request.solenoid_currents_a.items():
                        self.solenoid_currents[name].setText(str(current))
                self.impact_benchmark.setText(request.impact_benchmark_dir)
                self.impact_library.setText(request.impact_library_dir)
                if request.scope == "coupled":
                    self.coupled_impact_timeout_s = request.model_timeout_s
                    self.coupled_elegant_timeout_s = request.elegant_timeout_s
                else:
                    self.impact_timeout_s = request.model_timeout_s
            else:
                self.particle_timeout_s = request.model_timeout_s
            self._set_status("Offline particle request loaded")
            return
        request = ShadowRequest.from_dict(data)
        if self.mode.currentData() in {"run-model", WHAT_IF_COMMAND}:
            self.mode.setCurrentIndex(self.mode.findData("replay"))
        self.form.load_request(request)
        self._set_status(f"Request loaded · {request.beam_basis} · {request.beam_provenance}")

    def _import_request_dialog(self):
        path, _ = QFileDialog.getOpenFileName(self, "Import shadow request", "", "JSON files (*.json)")
        if path:
            try:
                self.load_request_file(path)
            except (ValueError, KeyError, TypeError, OSError) as error:
                self._error(error)

    def _export_request_dialog(self):
        try:
            request = self._current_request()
            path, _ = QFileDialog.getSaveFileName(self, "Export shadow request", "request.json", "JSON files (*.json)")
            if path:
                write_runtime_state(path, request.as_metadata())
                self._set_status("Request exported")
        except (ValueError, KeyError, TypeError, OSError) as error:
            self._error(error)

    def load_example(self):
        try:
            if self.mode.currentData() in {"demo-real", "run-real"}:
                self.form.load_request(demo_request())
                self.mode.setCurrentIndex(self.mode.findData("demo-real"))
                self.snapshot_edit.clear()
                self.evidence_edit.clear()
                self._set_status("SYNTHETIC real-capture demo loaded · fabricated beam and observations · NO PV")
                return
            directory = Path(self.output_edit.text()).expanduser().resolve() / "examples" / f"example_{uuid.uuid4().hex}"
            write_example(directory, vm=True)
            self.load_request_file(directory / "request.json")
            self.snapshot_edit.setText(str(directory / "machine_snapshot.json"))
            self.evidence_edit.clear()
            self.mode.setCurrentIndex(0)
            self._set_status("SYNTHETIC VM example loaded · assumed beam · no PV access")
            if self.current_archive is None:
                self.empty_hint.setText("The synthetic VM example is ready. Select Run replay to compare its diagnostics.")
                self.result_banner.setText("SYNTHETIC inputs · assumed entrance beam")
        except (ValueError, KeyError, TypeError, OSError) as error:
            self._error(error)

    def run_task(self):
        if self.controller.busy:
            return
        try:
            mode = self.mode.currentData()
            request = self._current_request()
            if mode not in {"run-model", WHAT_IF_COMMAND}:
                prepare_model(self.context, request)
            if mode == "run-vm":
                build_vm_capture_plan(self.context, request)
            elif mode in {"demo-real", "run-real"}:
                real_context = replace(self.context, control_backend=ControlBackendConfig("real"))
                build_real_capture_plan(real_context, request)
                if mode == "run-real" and "SYNTHETIC" in request.beam_provenance.upper():
                    raise ValueError("Replace the synthetic demo beam/source before live real capture")
            elif mode == "replay":
                snapshot = load_snapshot(self.snapshot_edit.text())
                if snapshot.machine_id != "half" or snapshot.backend not in {"vm", "real"} or (snapshot.backend == "real" and not self.evidence_edit.text().strip()):
                    raise ValueError("Real or non-HALF snapshots are view-only; no model replay is started")
                if snapshot.backend == "real":
                    verify_real_evidence(replace(self.context, control_backend=ControlBackendConfig("real")), snapshot,
                                         request, read_object(self.evidence_edit.text()))
            if not self.output_edit.text().strip():
                raise ValueError("Select an output directory")
            self.log.clear()
            self.results.setRowCount(0)
            self.images_toggle.setChecked(False)
            self.images_toggle.hide()
            self.image_results.hide()
            self.image_results.setRowCount(0)
            self.details.clear()
            self.current_archive = None
            self.comparison_hint.hide()
            self._show_comparison_rows()
            self.result_title.setText("Running · result pending")
            self.result_title.setToolTip("")
            if mode == "run-model":
                engine = {"preinjector": "IMPACT-T", "coupled": "IMPACT-T → ELEGANT"}.get(request.scope)
                banner = (f"{engine} · {IMPACT_VARIANT_LABELS[request.impact_variant]}" if engine
                          else SOURCE_LABELS[request.beam_source])
            elif mode == WHAT_IF_COMMAND:
                banner = f"Frozen horizontal entrance beam · {request.beam.scan}"
            else:
                banner = f"{request.beam_basis} entrance beam · {request.beam_provenance}\nCompletion describes calculation and data alignment, not physical accuracy."
            self.result_banner.setText(banner)
            self.controller.start(request, Path(self.output_edit.text()).expanduser(), mode=mode,
                snapshot_path=self.snapshot_edit.text(), evidence_path=self.evidence_edit.text().strip() or None,
                runtime_json=self.runtime_edit.text().strip() or None,
                save_images=mode not in ("replay", "run-model", WHAT_IF_COMMAND) and self.save_images.isChecked(),
                image_limit_gib=self.image_limit.value(),
                image_backgrounds=self.background_edit.text().strip() or None)
        except (ValueError, KeyError, TypeError, OSError) as error:
            self._error(error)

    def _gun_edited(self):
        self._gun_snapshot = None
        self.gun_voltage.setToolTip("Voltage magnitude in kV. Leave empty for the original P0 gun field.")

    def _set_gun_voltage(self, value, snapshot):
        self.gun_voltage.setText("" if value is None else str(value))
        self._gun_edited()
        if snapshot is not None:
            self._gun_snapshot = snapshot
            self.gun_voltage.setToolTip(f"Saved readback · {snapshot['snapshot_id']} · {snapshot['capture']['finished_at']}")

    def _use_gun_snapshot(self, archive):
        snapshot = archive["snapshot"]
        voltage = gun_readback_kv(snapshot_from_dict(snapshot))
        self.mode.setCurrentIndex(self.mode.findData("run-model"))
        if self.particle_scope.currentData() == "downstream":
            self.particle_scope.setCurrentIndex(self.particle_scope.findData("preinjector"))
        self._set_gun_voltage(voltage, snapshot)
        self._set_status(f"Loaded DC gun readback · {voltage:g} kV")

    def _start_coupled_action(self, *, live):
        try:
            output = self.output_edit.text().strip()
            benchmark, library = self.impact_benchmark.text().strip(), self.impact_library.text().strip()
            if not output or not benchmark or not library:
                raise ValueError("Select the output, benchmark and IMPACT-T library directories")
            if live:
                field_points(self.context.profile, site_field_mapping())
            request = None if live else self._current_request()
            self.controller.start_coupled_action(Path(output).expanduser(), benchmark=benchmark, library=library,
                impact_timeout=self.coupled_impact_timeout_s, elegant_timeout=self.coupled_elegant_timeout_s, request=request)
            self.current_archive = None
            self.results.setRowCount(0)
            self.details.clear()
            self.image_results.hide()
            self.images_toggle.hide()
            self._show_comparison_rows()
            self.result_title.setText("Capturing real working point" if live else "Preparing coupled inputs")
            self.result_banner.setText("Gun HV · five solenoid B setpoints · ALL_MAIN quadrupoles")
        except (ValueError, TypeError, KeyError, OSError) as error:
            self._error(error)

    def _read_gun_voltage(self):
        try:
            output = self.output_edit.text().strip()
            if not output:
                raise ValueError("Select an output directory")
            self.controller.start_gun_capture(Path(output).expanduser())
        except (ValueError, OSError) as error:
            self._error(error)

    def _start_particle_capture(self, mode):
        if self.controller.busy:
            return
        try:
            output = self.output_edit.text().strip()
            if not output:
                raise ValueError("Select an output directory")
            self.log.clear()
            self._follow_state = self._displayed_follow_run = None
            self.controller.start(None, Path(output).expanduser(), mode=mode,
                capture_source=self.particle_capture_source.currentData(), runtime_json=self.runtime_edit.text().strip(),
                beam_path=self.particle_path.text().strip(), handoff_path=self.particle_handoff.text().strip(),
                model_timeout=self.particle_timeout_s)
            if mode == FOLLOW_COMMAND:
                self.current_archive = None
                self.results.setRowCount(0)
                self._show_comparison_rows()
                self.details.clear()
                self.images_toggle.hide()
                self.image_results.hide()
                self.result_title.setText("Follow · waiting for first result")
                self.result_banner.setText("Saved six-dimensional particles · " + Path(self.particle_path.text()).name)
                self._follow_timer.start(1000)
        except (ValueError, KeyError, TypeError, OSError) as error:
            self._error(error)

    def _show_follow_update(self, event):
        self._follow_state = event
        result = event.get("result")
        if result and result["run_dir"] != self._displayed_follow_run:
            try:
                self.show_archive(result["run_dir"])
                self._displayed_follow_run = result["run_dir"]
                displayed = datetime.now(timezone.utc)
                write_runtime_state(Path(result["run_dir"]).parent / "presentation.json", {
                    "snapshot_id": result["snapshot_id"], "displayed_at": displayed.isoformat(),
                    "capture_to_display_s": max(0.0, displayed.timestamp() - timestamp(result["capture_finished_at"])),
                })
            except (ValueError, KeyError, TypeError, OSError) as error:
                self._append_log(f"Cannot display Follow result: {error}\n")
        self._update_follow_status()

    def _update_follow_status(self):
        event = self._follow_state
        if not event or not self.controller.busy:
            return
        parts = [CAPTURE_SOURCES[event["source"]], f"Follow {event['state']}"]
        if result := event.get("result"):
            age = max(0.0, time() - timestamp(result["capture_finished_at"]))
            freshness = "previous result" if event.get("result_stale") else "result"
            parts.append(f"{freshness} age {age:.1f} s · calculation {result['calculation_s']:.2f} s")
            if result.get("vm_calculation") is not None:
                parts.append(f"VM calculation {result['vm_calculation']}")
        if event.get("pending_snapshot_id") or (result and event.get("result_stale") and event.get("active_snapshot_id")):
            parts.append("newer working point in progress")
        if event.get("error"):
            parts.append(event["error"])
        self._set_status(" · ".join(parts))

    def _use_particle_snapshot(self, archive):
        full_line = read_object(archive["particle_evidence_path"]).get("schema") == COUPLED_SCHEMA
        self.mode.setCurrentIndex(self.mode.findData("run-model"))
        self.particle_scope.setCurrentIndex(self.particle_scope.findData("coupled" if full_line else "downstream"))
        if full_line:
            self.impact_variant.setCurrentIndex(self.impact_variant.findData(IMPACT_SNAPSHOT))
        self.particle_parameter_source.setCurrentIndex(self.particle_parameter_source.findData("snapshot"))
        self._particle_evidence_selection = (archive["snapshot_path"], archive["particle_evidence_path"])
        self.particle_snapshot.setText(archive["snapshot_path"])
        self._set_status("Full-line snapshot loaded")

    def _job_state(self, state):
        busy = self.controller.busy
        self.comparison_source.setEnabled(not busy)
        self.profile_replay_button.setEnabled(not busy)
        self.import_profile_images_action.setEnabled(not busy)
        for widget in (self.form, self.particle_form, self.what_if_form, self.path_panel, self.storage_panel, self.mode, self.import_button,
                       self.export_button, self.example_button, self.run_button):
            widget.setEnabled(not busy)
        self._particle_options_changed()
        self.stop_button.setEnabled(busy and state != "Stopping")
        self.load_result_inputs.setEnabled(not busy and self._can_use_archive_inputs(self.current_archive))
        if busy:
            if self.current_archive is None:
                self.empty_title.setText("Run in progress")
                self.empty_hint.setText("Progress appears in the status bar and log.")
                self.empty_open.hide()
            self.use_inputs_button.setEnabled(False)
            self.import_scan_button.setEnabled(False)
            self.replay_prediction_button.setEnabled(False)
        self._set_status(state)

    def _job_completed(self, record):
        self._follow_timer.stop()
        self._job_state(record["status"].title())
        self.refresh_history()
        self._update_image_usage()
        try:
            archive = self.show_archive(record["job_dir"])
            if record["mode"] == CAPTURE_COMMAND and record["status"] == "complete":
                self._use_particle_snapshot(archive)
            elif record["mode"] == GUN_CAPTURE and record["status"] == "complete":
                self._use_gun_snapshot(archive)
            elif record["mode"] == IMAGE_IMPORT_COMMAND and record["status"] in {"complete", "partial"}:
                self.tabs.setCurrentIndex(0)
            elif record["mode"] in ARCHIVE_COMMANDS:
                self._select_history(record["job_dir"])
        except (ValueError, KeyError, TypeError, OSError) as error:
            self._error(error)
        if record.get("error") and record["status"] == "failed":
            error = record["error"].strip()
            if record["mode"] == CAPTURE_COMMAND:
                error += " · Check the working point and capture again."
            if record["mode"] == GUN_CAPTURE:
                error += " · No new gun voltage was loaded."
            self._error(error)
        if self._close_pending:
            self.close()

    @staticmethod
    def _format(value):
        return format(value, ".8g") if isinstance(value, (int, float)) and math.isfinite(value) else ""

    def _start_profile_replay(self):
        archive = self.current_archive or {}
        if not archive.get("image_index") or self.controller.busy:
            return
        selected = QFileDialog.getExistingDirectory(self, "Choose an archived particle run", self.output_edit.text())
        if selected:
            try:
                self.controller.start_profile_replay(self.output_edit.text(), particle_run=selected,
                                                     image_run=archive["run_dir"])
            except (ValueError, OSError) as error:
                self._error(error)

    def _show_evolution(self):
        archive = self.current_archive or {}
        view = archive.get("tracking_view")
        profile = (archive.get("manifest") or {}).get("kind") == PROFILE_KIND
        if not (view or profile):
            return
        dialog = QDialog(self)
        dialog.setAttribute(Qt.WA_DeleteOnClose)
        dialog.setWindowTitle(("Screen profiles · " if profile else "Beam evolution · ") + Path(archive["run_dir"]).name)
        layout = QVBoxLayout(dialog)
        identity = QLabel(self.archive_identity.text())
        identity.setTextFormat(Qt.PlainText)
        identity.setWordWrap(True)
        layout.addWidget(identity)
        viewer = (ProfileReplayView(archive["result"], dark=self.colors == DARK) if profile
                  else TrackingView(view, dark=self.colors == DARK))
        layout.addWidget(viewer, 1)
        dialog.resize(1100, 650)
        dialog.show()

    def show_archive(self, directory):
        archive = read_archive(directory)
        self.current_archive = archive
        result, snapshot = archive.get("result") or {}, archive.get("snapshot") or {}
        manifest = archive.get("manifest") or {}
        profile = manifest.get("kind") == PROFILE_KIND
        self.evolution_button.setText("Screen profiles…" if profile else "Beam evolution…")
        self.evolution_button.setEnabled(profile or bool(archive.get("tracking_view")))
        self.profile_replay_button.setVisible(bool(archive.get("image_index")) and not profile)
        self.profile_replay_button.setEnabled(not self.controller.busy)
        run_id = result.get("run_id") or manifest.get("run_id") or Path(archive.get("run_dir", directory)).name
        timestamp = manifest.get("finished_at") or manifest.get("started_at") or snapshot.get("capture_finished_at")
        identity = [f"Displayed run · {run_id}"]
        if timestamp:
            identity.append(f"Recorded · {timestamp}")
        snapshot_id = manifest.get("snapshot_id") or snapshot.get("snapshot_id")
        if snapshot_id:
            identity.append(f"Snapshot · {snapshot_id}")
        self.archive_identity.setText("\n".join(identity))
        self.archive_identity.setToolTip(str(Path(directory).resolve()))
        self.load_result_inputs.setEnabled(not self.controller.busy and self._can_use_archive_inputs(archive))
        backend = archive["backend"]
        source_label = _archive_source(archive).upper()
        self.result_title.setText(f"{source_label} · {archive['status'].capitalize()}")
        self.result_title.setToolTip(str(directory))
        if profile:
            self.result_title.setText("Screen profile comparison")
            count = sum(row["status"] == "fitted" for row in result["screens"])
            self.result_banner.setText(f"{PAIRING_LABELS[result['pairing']]} · {count}/{len(result['screens'])} screens with usable fits\n"
                                       f"Particles · {result['model_run']}\nImage · {result['image_run']}")
            self.result_banner.setToolTip(result["processing"])
            self.images_toggle.hide()
            self.image_results.hide()
            self._show_comparison_rows()
            self.details.setPlainText(json.dumps(manifest, indent=2, ensure_ascii=False))
            self._set_status("Archive loaded · " + archive["status"])
            return archive
        if _is_what_if(archive):
            self.result_title.setText(f"QT02 → PRF08 · {archive['status']}")
            summary = manifest.get("error", {}).get("message", "")
            if archive["status"] == "complete" and result:
                for case, (width, strength) in self.what_if_values.items():
                    endpoint = result["cases"][case]
                    width.setText(f"{endpoint['sigma_x_mm']:.5f} mm")
                    strength.setText(f"QT02 K₁   {endpoint['k1_m2']:g} m⁻²")
                summary = f"Predicted change in PRF08 horizontal RMS   {result['delta_sigma_x_um']:+.1f} µm"
            self.result_banner.setText(summary)
            self.result_banner.setToolTip("")
            self.images_toggle.hide()
            self.image_results.hide()
            self._show_comparison_rows()
            self.details.setPlainText(json.dumps(archive, indent=2, ensure_ascii=False))
            self._set_status("Archive loaded · " + archive["status"])
            return archive
        if manifest.get("kind") in ARCHIVE_KINDS or (archive.get("job") or {}).get("mode") in ARCHIVE_COMMANDS:
            self.result_title.setText(f"QT02 → PRF08 · {archive['status']}")
            self.result_banner.setText(_what_if_archive_summary(result))
            self.result_banner.setToolTip("")
            self.images_toggle.hide()
            self.image_results.hide()
            self._show_comparison_rows()
            self.details.setPlainText(json.dumps(archive, indent=2, ensure_ascii=False))
            self._set_status("Archive loaded · " + archive["status"])
            return archive
        if manifest.get("kind") == PARTICLE_RUN_KIND or (archive.get("job") or {}).get("mode") == "run-model":
            request = archive.get("request") or {}
            source = SOURCE_LABELS.get(request.get("beam_source"), "Particle input")
            if manifest.get("beam_file"):
                source += f" ({manifest['beam_file']})"
            parameters = ("Saved quadrupoles and design settings" if request.get("parameter_source") == "snapshot"
                          else "Design settings")
            lines = [manifest.get("error", {}).get("message") or f"{source} · {parameters} · Predictions only"]
            handoff = manifest.get("impact_handoff")
            variant = manifest.get("impact_variant", request.get("impact_variant", IMPACT_NOMINAL))
            case_label = IMPACT_VARIANT_LABELS.get(variant, variant)
            if request.get("gun_voltage_kv") is not None:
                source = "saved readback" if request.get("gun_voltage_snapshot") else "manual"
                case_label += f" · DC gun {request['gun_voltage_kv']:g} kV ({source})"
            if _is_preinjector(archive) and not manifest.get("error"):
                lines = [f"IMPACT-T · {case_label}"]
                if handoff:
                    lines.append(f"Native screen {handoff['physical_screen_id']} · z = {handoff['native_z_m']} m")
            if manifest.get("scope") == "coupled":
                if not manifest.get("error"):
                    lines = [f"IMPACT-T → ELEGANT · {case_label}"]
                for name, label in (("upstream", "IMPACT-T"), ("downstream", "ELEGANT")):
                    status = manifest.get("stages", {}).get(name, {}).get("status", "pending")
                    if status != "complete":
                        lines.append(f"{label} · {status}")
                if (count := (manifest.get("beam_statistics") or {}).get("particles")) is not None:
                    lines.append(f"Handoff particles {count:,}")
            if (count := result.get("end_particles")) is not None:
                lines.append(f"End particles {count:,}")
            if manifest.get("capture_source") == "demo-real":
                lines.insert(0, "SYNTHETIC · Real readbacks · NO PV")
            if manifest.get("capture_source") in ("real", "synthetic"):
                lines.insert(0, f"{manifest['capture_source'].upper()} · {manifest.get('captured_at', '')}")
            if archive["status"] == "prepared":
                lines.append("Prepared inputs · see input_diff.json for changes against P0 and the design lattice")
            if manifest.get("capture_source") and (beam_hash := (manifest.get("particle_input") or {}).get("source_npz_sha256")):
                lines.append(f"Entrance beam SHA-256 {beam_hash[:12]}…")
            if isinstance(handoff, dict) and handoff.get("extra_drift_m") == 0:
                lines.append("IMPACT-T · 0 mm nominal handoff")
            snapshot_id = manifest.get("snapshot_id") or snapshot.get("snapshot_id")
            if snapshot_id:
                label = "VM snapshot ID" if snapshot.get("machine", {}).get("control_backend") == "vm" else "Snapshot ID"
                lines.append(f"{label} {snapshot_id}")
            self.result_banner.setText("\n".join(lines))
            self.result_banner.setToolTip("")
            self.images_toggle.hide()
            self.image_results.hide()
            self._show_comparison_rows()
            self.details.setPlainText(json.dumps(archive, indent=2, ensure_ascii=False))
            self._set_status("Archive loaded · " + archive["status"])
            return archive
        if (archive.get("job") or {}).get("mode") == GUN_CAPTURE:
            self.images_toggle.hide()
            self.image_results.hide()
            message = archive["job"].get("error") or archive["status"]
            if snapshot:
                saved = snapshot_from_dict(snapshot)
                magnitude = gun_readback_kv(saved)
                entry = next(item for item in saved.entries if item.key == GUN_KEY)
                message = f"Readback {entry.value:g} kV · model {magnitude:g} kV · {saved.capture_finished_at}"
            self.result_banner.setText(message)
            self.details.setPlainText(json.dumps(archive, indent=2, ensure_ascii=False))
            self._show_comparison_rows()
            return archive
        if archive.get("particle_evidence_path") and not result and not manifest:
            evidence = read_object(archive["particle_evidence_path"])
            source = evidence["source"]
            label = source.upper() if evidence.get("schema") == COUPLED_SCHEMA else CAPTURE_SOURCES[source]
            self.images_toggle.hide()
            self.image_results.hide()
            self.result_banner.setText(f"{label} · full-line snapshot · {snapshot['snapshot_id']}")
            self.details.setPlainText(json.dumps(archive, indent=2, ensure_ascii=False))
            self._show_comparison_rows()
            return archive
        beam = result.get("beam_basis", (archive.get("request") or {}).get("beam", {}).get("basis", "unknown"))
        provenance = result.get("beam_provenance", (archive.get("request") or {}).get("beam", {}).get("provenance", ""))
        synthetic = snapshot.get("snapshot_id", "").startswith("synthetic_")
        real_hint = "Real archive: view only. Gaussian SIZE values are not certified RMS."
        if archive.get("real_evidence_path"):
            real_hint = ("Prediction complete. " if result.get("prediction_status") == "complete" else "Prediction unavailable. ") + "Gaussian/unknown widths have no RMS accuracy residual."
        self.result_banner.setText(("SYNTHETIC · " if synthetic else "") + f"{beam.replace('_', ' ')} entrance beam · {provenance}\n" +
                                  (real_hint if backend == "real" else "Completion is not a physics accuracy certificate."))
        images = archive.get("image_index")
        if manifest.get("kind") == IMAGE_IMPORT_KIND:
            origin = "SYNTHETIC" if images.get("source") == "synthetic" else "Recorded camera files"
            self.result_title.setText("Imported screen images")
            self.result_banner.setText(f"{origin} · {images['snapshot_id']}\nChoose Compare profiles… to select the particle run.")
            self.images_toggle.setChecked(True)
        self.images_toggle.setVisible(bool(images))
        self.image_results.setVisible(bool(images) and self.images_toggle.isChecked())
        self.image_results.setRowCount(len(images["frames"]) if images else 0)
        if images:
            summary = images["summary"]
            hint = f"Images saved {summary['saved']}/{summary['requested']} · {summary['status']} · ROI RMS kept separately from SIZE."
            self.result_banner.setText(self.result_banner.text() + "\n" + hint)
            self.result_banner.setToolTip("\n".join(summary["warnings"]))
            if "image_comparisons" in result:
                count = sum(row["status"] == "compared" for row in result["image_comparisons"])
                self.result_banner.setText(self.result_banner.text() + f" Image comparison {count}/{len(result['image_comparisons'])} usable.")
            for index, frame in enumerate(images["frames"]):
                obj, rms = frame.get("object", {}), frame.get("derived_rms", {})
                values = [frame["screen"], obj.get("dtype", ""), self._format(obj.get("stored_bytes", 0)/1024),
                          self._format(rms.get("sigx_mm")), self._format(rms.get("sigy_mm")),
                          frame.get("detail") or rms.get("status", frame["quality"])]
                for column, value in enumerate(values):
                    item = QTableWidgetItem(str(value))
                    item.setToolTip(json.dumps(frame, indent=2))
                    self.image_results.setItem(index, column, item)
        else:
            self.result_banner.setToolTip("")
        self.comparison_source.setEnabled(not self.controller.busy)
        self._show_comparison_rows()
        self.details.setPlainText(json.dumps(archive, indent=2, ensure_ascii=False))
        self._set_status("Archive loaded · " + archive["status"])
        return archive

    def _show_comparison_rows(self, *args):
        archive = self.current_archive or {}
        images_only = (archive.get("manifest") or {}).get("kind") in {PROFILE_KIND, IMAGE_IMPORT_KIND}
        what_if = (_is_what_if(archive) or (archive.get("manifest") or {}).get("kind") in ARCHIVE_KINDS
                   or (archive.get("job") or {}).get("mode") in ARCHIVE_COMMANDS
                   or (not archive and self.mode.currentData() == WHAT_IF_COMMAND))
        result = archive.get("result") or {}
        preinjector = _is_preinjector(archive)
        particle = ((archive.get("manifest") or {}).get("kind") == PARTICLE_RUN_KIND
                    or (archive.get("job") or {}).get("mode") == "run-model")
        self.what_if_readouts.setVisible(_is_what_if(archive) and archive.get("status") == "complete" and bool(result))
        self.empty_result.setVisible(not archive)
        self.empty_open.setVisible(not self.controller.busy)
        self.results.setVisible(bool(archive) and not (what_if or images_only))
        self.table_title.setVisible(bool(archive) and not (what_if or images_only))
        self.table_title.setText("Beam statistics" if preinjector else "Diagnostics")
        self.canvas.hide()
        self.what_if_spacer.setVisible(bool(archive) and (what_if or images_only))
        self.details_toggle.setVisible(bool(archive))
        self.details.setVisible(bool(archive) and self.details_toggle.isChecked())
        self.details_toggle.setText("Request and result details" if preinjector or what_if else "Snapshot, request and result details")
        self.comparison_source.setVisible(bool(archive) and not (particle or what_if or images_only))
        if not archive:
            self.empty_title.setText("Run in progress" if self.controller.busy else "Awaiting a result")
            instructions = {
                "replay": "Load a VM example or configure a snapshot, then select Run replay.",
                "run-vm": "Configure the beam and diagnostics, then start a VM capture.",
                "demo-real": "Load the real demo to compare synthetic observations offline.",
                "run-real": "Reading real PVs requires an explicit capture with a sourced entrance beam.",
                "run-model": "Configure the particle model, then run the selected scope.",
                WHAT_IF_COMMAND: "Load a frozen fit and enter two QT02 strengths to predict the change at PRF08.",
            }
            self.empty_hint.setText("Progress appears in the status bar and log." if self.controller.busy
                                    else instructions[self.mode.currentData()])
            self.comparison_hint.hide()
            return
        if what_if or images_only:
            self.comparison_hint.hide()
            return
        for column in (2, 3):
            self.results.setColumnHidden(column, particle)
        for column in (5, 6):
            self.results.setColumnHidden(column, preinjector)
        self.results.horizontalHeaderItem(0).setText("Quantity" if preinjector else "Diagnostic")
        self.results.horizontalHeaderItem(1).setText("Value" if preinjector else "Predicted RMS")
        if preinjector:
            self.comparison_hint.hide()
            stats = result.get("beam_statistics", {}) if archive["status"] == "complete" else {}
            self.results.setRowCount(len(IMPACT_STATISTICS) if stats else 0)
            for row, (label, key, unit) in enumerate(IMPACT_STATISTICS if stats else ()):
                for column, value in ((0, label), (1, self._format(stats.get(key))), (4, unit)):
                    self.results.setItem(row, column, QTableWidgetItem(value))
            return
        field = "predictions" if particle else (
            "image_comparisons" if self.comparison_source.currentData() == "image" else "comparisons"
        )
        hint = ""
        if field == "image_comparisons":
            if not result:
                hint = "No completed result loaded. Open an archive in History or run a capture with saved images."
            elif "image_comparisons" not in result:
                if archive.get("image_index"):
                    hint = "This archive has saved images but no image comparisons. In History, use archived inputs for replay, then Run replay."
                else:
                    hint = "This result has no saved images. Capture with 'Save one original frame per screen', or open an image archive in History. Replaying this snapshot cannot add missing images."
        self.comparison_hint.setText(hint)
        self.comparison_hint.setVisible(bool(hint))
        rows = result.get(field, []) if archive.get("status") in {"complete", "partial"} else []
        self.results.setRowCount(len(rows))
        for row, data in enumerate(rows):
            if not isinstance(data, dict):
                raise ValueError("Malformed diagnostic comparison")
            values = [data.get("key", ""), self._format(data.get("predicted")), self._format(data.get("measured")),
                      self._format(data.get("residual")) if data.get("status") == "compared" else "",
                      data.get("unit", ""), data.get("status", ""), data.get("detail", "")]
            for column, value in enumerate(values):
                item = QTableWidgetItem(str(value))
                item.setToolTip(json.dumps(data, indent=2))
                if column in (1, 2, 3):
                    item.setTextAlignment(Qt.AlignRight | Qt.AlignVCenter)
                if column == 5:
                    item.setForeground(QColor(self.colors.model if value == "compared" else self.colors.text))
                self.results.setItem(row, column, item)
        if rows:
            self.canvas.show()
            self._plot(rows)
        elif not hint:
            self.table_title.setText("Diagnostics · no values")

    def _plot(self, rows):
        self.figure.clear()
        c = self.colors
        self.figure.set_facecolor(c.surface)
        axes = self.figure.subplots(1, 2)
        for axis, plane in zip(axes, ("sigx", "sigy")):
            axis.set_facecolor(c.surface)
            axis.set_axisbelow(True)
            axis.grid(axis="y", color=c.line, linewidth=.65)
            axis.yaxis.set_major_locator(MaxNLocator(nbins=5))
            data = [row for row in rows if isinstance(row, dict) and str(row.get("prediction_key", row.get("key", ""))).endswith("/" + plane)]
            for index, row in enumerate(data):
                scale = 1000 if row.get("unit") == "m" else 1
                for key, marker, label in (("predicted", "o", "Predicted"), ("measured", "x", "Measured")):
                    value = row.get(key)
                    if isinstance(value, (int, float)) and math.isfinite(value) and (key == "predicted" or row.get("status") in {"compared", "incompatible", "unverified", "limited"}):
                        label = "Predicted RMS" if key == "predicted" else "Observed " + row.get("measured_width_definition", "rms")
                        if row.get("measured_width_definition") == "image_roi_projection_rms":
                            label = "Model RMS" if key == "predicted" else "Image ROI RMS"
                        axis.plot(index, value * scale, marker, markersize=8, markeredgewidth=1.6,
                                  markerfacecolor="none", color=c.model if key == "predicted" else c.observed, label=label)
            axis.set_xticks(range(len(data)))
            axis.set_xticklabels([str(row.get("key", "")).split("/")[0] for row in data], rotation=30 if len(data) > 5 else 0)
            axis.set_title("Horizontal · X" if plane == "sigx" else "Vertical · Y", color=c.text,
                           loc="left", fontsize=11, fontweight="bold", pad=10)
            axis.set_ylabel("Width [mm]" if any(row.get("status") == "incompatible" for row in data) else "RMS [mm]",
                            color=c.muted, fontsize=9)
            axis.tick_params(colors=c.muted, labelsize=8, length=0, pad=5)
            axis.spines["left"].set_visible(False)
            axis.spines["top"].set_visible(False)
            axis.spines["right"].set_visible(False)
            axis.spines["bottom"].set_color(c.line)
            handles, labels = axis.get_legend_handles_labels()
            if handles:
                unique = dict(zip(labels, handles))
                axis.legend(unique.values(), unique.keys(), facecolor=c.surface, edgecolor="none",
                            labelcolor=c.text, fontsize=8)
            elif not data:
                axis.set_yticks([])
                axis.text(.5, .5, "No diagnostics", ha="center", va="center", transform=axis.transAxes,
                          color=c.muted, fontsize=9)
        self.canvas.draw_idle()

    def refresh_history(self):
        if not hasattr(self, "history"):
            return
        root = Path(self.output_edit.text()).expanduser()
        paths = set(root.glob("job_*/job.json")) | set(root.glob("shadow_*/manifest.json")) if root.is_dir() else set()
        if root.is_dir():
            paths.update(root.glob("job_*/cycles/cycle_*/shadow_model/manifest.json"))
            paths.update(root.glob("import_*/job.json"))
            paths.update(root.glob("import_*/manifest.json"))
        directories = {path.parent for path in paths} | self._imported_archives
        self.history.clear()
        for directory in sorted(directories, key=lambda path: str(path), reverse=True):
            try:
                archive = read_archive(directory)
                name = directory.name if directory.name != "shadow_model" else f"{directory.parents[2].name}/{directory.parent.name}"
                source = _archive_source(archive)
                kind = (archive.get("manifest") or {}).get("kind")
                source = {WHAT_IF_KIND: "QT02 → PRF08 prediction", COMPARE_KIND: "QT02 → PRF08 comparison",
                          REPLAY_KIND: "QT02 → PRF08 replay", IMAGE_IMPORT_KIND: "Imported screen images",
                          PROFILE_KIND: "Screen profile comparison"}.get(kind, source)
                label = f"{archive['status']} · {source}\n{name}"
            except (ValueError, KeyError, TypeError, OSError) as error:
                label = f"Unreadable · {directory.name}\n{error}"
            item = QListWidgetItem(label)
            item.setData(Qt.UserRole, str(directory))
            self.history.addItem(item)

    def _history_selected(self, item, previous=None):
        self.use_inputs_button.setEnabled(False)
        self.import_scan_button.setEnabled(False)
        self.replay_prediction_button.setEnabled(False)
        self.replay_prediction_button.setToolTip("")
        if not item:
            self.history_details.clear()
            return
        try:
            archive = self.show_archive(item.data(Qt.UserRole))
            result = archive.get("result") or {}
            summary = _what_if_archive_summary(result)
            self.history_details.setPlainText(summary or json.dumps(archive, indent=2, ensure_ascii=False))
            kind = (archive.get("manifest") or {}).get("kind")
            self.use_inputs_button.setEnabled(not self.controller.busy and self._can_use_archive_inputs(archive))
            if not self.controller.busy and archive["status"] == "complete" and result:
                self.import_scan_button.setEnabled(kind == WHAT_IF_KIND)
                if kind in {WHAT_IF_KIND, *ARCHIVE_KINDS}:
                    run = Path(archive["run_dir"])
                    prediction = run if kind == WHAT_IF_KIND else run / "prediction"
                    has_decks = all((prediction / name).is_file() for name in REPLAY_DECKS)
                    self.replay_prediction_button.setEnabled(has_decks)
                    if not has_decks:
                        self.replay_prediction_button.setToolTip("This archive is missing its ELEGANT input files")
        except (ValueError, KeyError, TypeError, OSError) as error:
            self.history_details.setPlainText(f"Cannot read archive: {error}")
            self._error(error)

    def _select_archive_source(self, zip_file, title):
        if zip_file:
            path, _ = QFileDialog.getOpenFileName(self, title, self.output_edit.text(), "ZIP archives (*.zip)")
            return path
        return QFileDialog.getExistingDirectory(self, title, self.output_edit.text())

    def _open_archive_dialog(self, zip_file=False):
        source = self._select_archive_source(zip_file, "Open shadow archive")
        if source:
            self._open_saved(source)

    def _import_profile_images(self):
        if self.controller.busy:
            return
        path, _ = QFileDialog.getOpenFileName(self, "Import screen image manifest", self.output_edit.text(), "JSON files (*.json)")
        if path:
            try:
                self.controller.start_profile_image_import(self.output_edit.text(), path)
            except (ValueError, OSError) as error:
                self._error(error)

    def _import_measurement(self, zip_file=False):
        if not self.import_scan_button.isEnabled():
            return
        source = self._select_archive_source(zip_file, "Import archived Emittance scan")
        if source:
            self._start_archive_action(COMPARE_COMMAND, scan=source)

    def _replay_prediction(self):
        if self.replay_prediction_button.isEnabled():
            self._start_archive_action(REPLAY_COMMAND)

    def _start_archive_action(self, mode, *, scan=None):
        try:
            self.controller.start_archive_action(self.output_edit.text(), mode=mode,
                                                 prediction=self.current_archive["directory"], scan=scan)
        except (ValueError, KeyError, TypeError, OSError) as error:
            self._error(error)

    def _open_snapshot_dialog(self):
        filename, _ = QFileDialog.getOpenFileName(self, "View machine snapshot", "", "JSON files (*.json)")
        if filename:
            try:
                snapshot = load_snapshot(filename)
                self.history.setCurrentItem(None)
                snapshot_details = json.dumps(read_runtime_state(filename), indent=2)
                self.history_details.setPlainText(snapshot_details)
                self.use_inputs_button.setEnabled(False)
                self.import_scan_button.setEnabled(False)
                self.replay_prediction_button.setEnabled(False)
                self.current_archive = {"directory": str(Path(filename).parent), "snapshot_path": filename, "backend": snapshot.backend}
                self.result_title.setText(f"{snapshot.backend.upper()} · Snapshot")
                self.result_title.setToolTip(filename)
                self.result_banner.setText(f"{snapshot.name} · view only")
                self.result_banner.setToolTip("")
                self.details.setPlainText(snapshot_details)
                self.images_toggle.hide()
                self.image_results.hide()
                self._show_comparison_rows()
                self._set_status(f"{snapshot.backend.upper()} snapshot · view only · {snapshot.name}")
            except (ValueError, KeyError, TypeError, OSError) as error:
                self._error(error)

    def _open_saved(self, directory):
        try:
            path = Path(directory).resolve()
            if path.is_file() and path.suffix.lower() == ".zip":
                with archive_directory(path) as extracted:
                    read_archive(extracted)
                    path = Path(self.output_edit.text()).expanduser().resolve() / f"import_{uuid.uuid4().hex}"
                    shutil.copytree(extracted, path)
            directory = path
            self.show_archive(directory)
            self._imported_archives.add(directory)
            self.refresh_history()
            self._select_history(directory, navigate=False)
        except (ValueError, KeyError, TypeError, OSError) as error:
            self._error(error)

    def _select_history(self, directory, *, navigate=True):
        directory = Path(directory).resolve()
        for row in range(self.history.count()):
            if Path(self.history.item(row).data(Qt.UserRole)).resolve() == directory:
                self.history.setCurrentRow(row)
                if navigate:
                    self.tabs.setCurrentIndex(1)
                break

    @staticmethod
    def _can_use_archive_inputs(archive):
        if not archive:
            return False
        if archive.get("particle_evidence_path") and not archive.get("manifest"):
            return True
        if (archive.get("job") or {}).get("mode") == GUN_CAPTURE:
            return bool(archive.get("snapshot"))
        if not archive.get("request"):
            return False
        if (archive.get("manifest") or {}).get("kind") == PARTICLE_RUN_KIND or _is_what_if(archive):
            return archive["status"] in ("complete", "partial", "prepared")
        return bool(archive.get("snapshot_path")) and (archive["backend"] == "vm" or bool(archive.get("real_evidence_path")))

    def _use_archive_inputs(self):
        archive = self.current_archive
        if not archive or self.controller.busy:
            return
        try:
            if (archive.get("job") or {}).get("mode") == GUN_CAPTURE and archive.get("snapshot"):
                self._use_gun_snapshot(archive)
                self.tabs.setCurrentIndex(0)
                return
            if archive.get("particle_evidence_path") and not archive.get("manifest"):
                if (archive.get("request") or {}).get("schema") == PARTICLE_REQUEST_SCHEMA:
                    self.load_request_file(Path(archive["run_dir"]) / "request.json")
                else:
                    self._use_particle_snapshot(archive)
                self.tabs.setCurrentIndex(0)
                return
            if not archive.get("request"):
                return
            if _is_what_if(archive):
                self.load_request_file(Path(archive["run_dir"]) / "request.json")
                self.tabs.setCurrentIndex(0)
                return
            if (archive.get("manifest") or {}).get("kind") == PARTICLE_RUN_KIND:
                if _is_preinjector(archive) and archive["status"] not in ("complete", "prepared"):
                    return
                read_archive(archive["run_dir"], verify_particle_inputs=True)
                self.load_request_file(Path(archive["run_dir"]) / "request.json")
                self.tabs.setCurrentIndex(0)
                return
            if archive["backend"] != "vm" and not archive.get("real_evidence_path"):
                return
            self.snapshot_edit.setText(archive["snapshot_path"])
            evidence = Path(archive["snapshot_path"]).parent / ("real_capture_evidence.json" if archive["backend"] == "real" else "vm_capture_evidence.json")
            self.evidence_edit.setText(str(evidence) if evidence.exists() else "")
            self.mode.setCurrentIndex(0)
            self.form.set_diagnostic_backend(archive["backend"])
            self.form.load_request(ShadowRequest.from_dict(archive["request"]))
            self.tabs.setCurrentIndex(0)
            self._set_status("Archived inputs loaded for offline replay; no live reconnection")
        except (ValueError, KeyError, TypeError, OSError) as error:
            self._error(error)

    def open_directory(self):
        path = (self.current_archive or {}).get("directory", self.output_edit.text())
        QDesktopServices.openUrl(QUrl.fromLocalFile(str(Path(path).resolve())))

    def closeEvent(self, event):
        if self.controller.busy:
            self._close_pending = True
            self.controller.stop()
            event.ignore()
        else:
            event.accept()


def _what_if_archive_summary(result):
    kind = result.get("kind")
    if kind == COMPARE_KIND:
        measurement = result["measurement"]
        beam = result["prediction"]["beam"]
        order = {"before_scan": "Prediction archived before the scan",
                 "not_before_scan": "Prediction time is at or after scan start",
                 "unverified": "Prediction time unavailable"}[result["prediction_order"]]
        energy = measurement["energy_setting_mev"]
        scan_energy = f" · {energy:g} MeV scan setting" if energy is not None else ""
        lines = [
            f"Emittance real · {measurement['scan']} · {len(measurement['points'])} points · "
            f"{measurement['frame_count']} raw frames · {measurement['valid_frames']}/{measurement['sample_count']} usable"
            f"{scan_energy}",
            f"ELEGANT prediction {result['prediction']['run_id']} · {order}",
            f"Frozen entrance beam  {beam['scan']} · {beam['energy_mev']:g} MeV",
            f"Prediction time  {result['prediction']['finished_at'] or 'Unavailable'}",
            f"Scan time  {measurement['started_at']} to {measurement['finished_at']}",
            measurement["method"],
            measurement["strength_basis"],
        ]
        for case, label in (("current", "Current"), ("candidate", "Candidate")):
            row = result["cases"][case]
            lines.append(f"{label}   ELEGANT K₁ {row['predicted_k1_m2']:g} m⁻²   σx {row['predicted_sigma_x_mm']:.5f} mm")
            if row["status"] == "unmatched":
                lines.append(f"  Unmatched · {row['reason']}")
            else:
                measured = (f"σx {row['measured_sigma_x_mm']:.5f} ± {row['measured_sem_mm']:.5f} mm SEM"
                            if row["measured_sigma_x_mm"] is not None else row["reason"])
                lines.append(f"  Measured K₁ {row['measured_k1_m2']:g} m⁻² · {row['status']} · "
                             f"{measured} · {row['valid_frames']} valid frames")
        lines.append(f"Predicted change  {result['predicted_delta_mm']:+.5f} mm")
        if result["measured_delta_mm"] is None:
            lines.append(f"Measured change unavailable · {result['reason']}")
        else:
            lines.append(f"Measured change  {result['measured_delta_mm']:+.5f} ± {result['measured_delta_sem_mm']:.5f} mm SEM")
        labels = {"same": "Same direction", "opposite": "Opposite directions",
                  "unresolved": "Direction unresolved", "unavailable": "Direction unavailable"}
        lines.append(labels[result["direction"]])
        return "\n".join(lines)
    if kind == REPLAY_KIND:
        lines = [f"Replayed original ELEGANT prediction {result['prediction']['run_id']}"]
        for case, label in (("current", "Current"), ("candidate", "Candidate")):
            row = result["cases"][case]
            lines.append(f"{label} K₁ {row['k1_m2']:g} m⁻²   Original {row['original_sigma_x_mm']:.8f} mm   "
                         f"Replay {row['sigma_x_mm']:.8f} mm   Difference {row['difference_mm']:+.3g} mm")
        lines.append(f"ELEGANT SHA-256  {result['engine_sha256']}")
        return "\n".join(lines)
    return ""


def _is_preinjector(archive):
    return ((archive.get("manifest") or {}).get("scope") == "preinjector"
            or (archive.get("job") or {}).get("scope") == "preinjector")


def _is_what_if(archive):
    return ((archive.get("manifest") or {}).get("kind") == WHAT_IF_KIND
            or (archive.get("job") or {}).get("mode") == WHAT_IF_COMMAND)


def _archive_source(archive):
    snapshot_id = (archive.get("snapshot") or {}).get("snapshot_id", "")
    if snapshot_id.startswith("synthetic_real_particle_"):
        return "simulated Real"
    if snapshot_id.startswith("synthetic_coupled_"):
        return "synthetic capture"
    if snapshot_id.startswith("real_coupled_"):
        return "real capture"
    return archive["backend"]


def main(argv=None):
    parser = argparse.ArgumentParser(description="HALF digital shadow GUI · offline demos and explicit read-only capture")
    parser.add_argument("--machine", choices=("half",), default=os.environ.get("HALF_LINAC_MACHINE_ID") or os.environ.get("HALF_MACHINE_ID") or "half")
    args = parser.parse_args(argv)
    if args.machine != "half":
        parser.error("Digital Shadow v1 supports HALF only")
    QApplication.setAttribute(Qt.AA_DontUseNativeDialogs)
    app = QApplication(sys.argv[:1])
    window = DigitalShadowWindow()
    install_qt_window_raise_handler(window)
    app.aboutToQuit.connect(window.controller.shutdown_now)
    for number in (signal.SIGTERM, signal.SIGINT):
        signal.signal(number, lambda signum, frame: window.close())
    heartbeat = QTimer(window)
    heartbeat.timeout.connect(lambda: None)  # Keep Python signal handling responsive in Qt's event loop.
    heartbeat.start(100)
    window.show()
    return app.exec_()


if __name__ == "__main__":
    raise SystemExit(main())
