"""English VM observation workbench; configuration actions remain in mainVM."""
from __future__ import annotations

import json
import math
import os
import queue
import signal
import subprocess
import sys
import threading
import time
import uuid
from collections import Counter
from concurrent.futures import ThreadPoolExecutor

from PyQt5.QtCore import Qt, QTimer, QPoint
from PyQt5.QtGui import QColor, QIcon, QPainter, QPixmap, QPolygon
from PyQt5.QtWidgets import (QWidget, QVBoxLayout, QHBoxLayout, QSplitter, QTabWidget,
    QScrollArea, QTreeWidget, QTreeWidgetItem, QLineEdit, QLabel, QComboBox, QPlainTextEdit,
    QToolButton, QSizePolicy, QPushButton, QGroupBox, QBoxLayout, QFrame, QHeaderView, QAbstractItemView,
    QCheckBox, QLayout)
from half_linac.src.shared.tracking.view import (
    Plot, PROFILE_AXES, PROJECTIONS, draw_curve, draw_screen, screen_summary,
)
from half_linac.src.shared.tracking.export_button import ExportRunButton

from half_linac.src.shared.elegant_backend import build_vm_publish_plan
from half_linac.src.shared.runtime_state import read_runtime_state
from half_linac.src.virtual_machine.beam_source import bootstrap_runtime_state
from half_linac.src.virtual_machine.magnet_panel import MagnetPanel
from half_linac.src.virtual_machine.workbench_preferences import ViewPreferencesMixin
from half_linac.src.virtual_machine.workbench_stages import StageViewMixin
from half_linac.src.virtual_machine.curve_readout import CurveReadout
from half_linac.src.virtual_machine.beamline_view import BeamlineView
from half_linac.src.virtual_machine.lattice_usedline import format_usedline_context, infer_usedline_context
from half_linac.src.virtual_machine.workbench_data import (
    display_result, input_version, observation_dir, occurrences, format_timestamp as _format_completed_at,
    format_number, gaussian_width_summary,
)


def load_observation(runtime_json, initial_state=None):
    try:
        state = read_runtime_state(runtime_json)
    except FileNotFoundError:
        if initial_state is None:
            raise
        state = initial_state()
    directory = observation_dir(runtime_json)
    try:
        status = read_runtime_state(directory / 'status.json')
    except (OSError, ValueError):
        status = {}
    return state, input_version(state), status, display_result(directory, status)


def frame_source(frame):
    state = frame.get('input_state') or {}
    active = state.get('tracking_beam')
    if active:
        names = {'impact_t': 'IMPACT-T', 'elegant': 'ELEGANT'}
        engines = ' → '.join(names.get(stage['name'], stage['name']) for stage in frame.get('stages', []))
        return f"{engines or 'Tracking beam'} · {active['id'][:8]}"
    control = state.get('control', {})
    if 'sdds_beam' in control:
        return 'SDDS beam → ELEGANT'
    if 'bunched_beam' in control:
        return 'Generated bunch → ELEGANT'
    return 'Source unknown'


class WorkbenchPlot(Plot):
    def __init__(self):
        super().__init__()
        self.canvas.setMinimumHeight(160)
        self.figure.set_layout_engine('tight', pad=.6)
        self.placeholder = QLabel()
        self.placeholder.setObjectName('plotPlaceholder')
        self.placeholder.setAlignment(Qt.AlignCenter)
        self.placeholder.setWordWrap(True)
        self.layout().addWidget(self.placeholder, 1)
        self._view_identity = None
        self._home_view = None
        self._held_view = None
        self._has_data = False
        for action in self.toolbar.actions():
            if action.text() == 'Home':
                action.setToolTip('Fit the latest data to the full view')

    def begin_draw(self, identity):
        if hasattr(self, 'readout'):
            self.readout.clear()
        if identity != self._view_identity:
            self._held_view = None
        elif self._has_data:
            view = (self.ax.get_xlim(), self.ax.get_ylim())
            at_home = all(math.isclose(a, b, rel_tol=1e-9, abs_tol=1e-12)
                          for limits, home in zip(view, self._home_view)
                          for a, b in zip(limits, home))
            self._held_view = None if at_home else view
        self._view_identity = identity
        self._has_data = False
        self.ax.clear()

    def snapshot_view(self):
        held = self._held_view
        if self._has_data:
            view = (self.ax.get_xlim(), self.ax.get_ylim())
            at_home = all(math.isclose(a, b, rel_tol=1e-9, abs_tol=1e-12)
                          for limits, home in zip(view, self._home_view) for a, b in zip(limits, home))
            held = None if at_home else view
        return self._view_identity, held

    def restore_view(self, snapshot):
        self._view_identity, self._held_view = snapshot or (None, None)
        self._has_data = False

    def finish_draw(self):
        # Home always refers to the current data, even while a user-selected
        # view survives a refresh. Rebuild toolbar history with that full view.
        self._home_view = (self.ax.get_xlim(), self.ax.get_ylim())
        self.toolbar.update()
        self.toolbar.push_current()
        if self._held_view is not None:
            self.ax.set_xlim(self._held_view[0])
            self.ax.set_ylim(self._held_view[1])
            self.toolbar.push_current()
        self._has_data = True

    def set_empty(self, message):
        self.placeholder.setText(message)
        self.placeholder.setVisible(bool(message))
        self.toolbar.setVisible(not message)
        self.canvas.setVisible(not message)
        self._fit_minimum_height()

    def _fit_minimum_height(self):
        # Splitters can otherwise shrink the wrapper below its canvas + toolbar,
        # letting the readout footer cover axis labels when the log is expanded.
        self.layout().invalidate()
        self.setMinimumHeight(self.layout().minimumSize().height())

    def theme(self, dark):
        super().theme(dark)
        bg, fg = ('#191f2e', '#edf0fa') if dark else ('#ffffff', '#20283b')
        muted = '#abb6cd' if dark else '#53617a'
        border = '#45516a' if dark else '#d5dbe7'
        self.figure.set_facecolor(bg)
        self.ax.set_facecolor(bg)
        self.ax.tick_params(colors=muted, labelsize=9, width=.6)
        for spine in self.ax.spines.values():
            spine.set_color(border)
            spine.set_linewidth(.6)
        for line in self.ax.get_lines():
            if line.get_label().endswith(' baseline'):
                line.set_alpha(.5)
                line.set_linewidth(1.2)
        legend = self.ax.get_legend()
        if legend:
            legend.get_frame().set_facecolor(bg)
            legend.get_frame().set_edgecolor(border)
            for label in legend.get_texts():
                label.set_color(fg)
            for handle, label in zip(legend.get_lines(), legend.get_texts()):
                if label.get_text().endswith(' baseline'):
                    handle.set_alpha(.5)
                    handle.set_linewidth(1.2)
        for grid in (*self.ax.get_xgridlines(), *self.ax.get_ygridlines()):
            grid.set_color(muted)
            grid.set_alpha(.16)
        self.toolbar.setStyleSheet(
            f'QToolBar {{ background: {bg}; border: none; spacing: 2px; }}'
            f'QToolButton {{ color: {muted}; background: transparent; border: none; padding: 3px 8px; font-weight: normal; }}'
            'QToolButton:checked { background: #5b47ae; color: white; }')
        self._fit_minimum_height()
        self.canvas.draw_idle()


class WorkbenchMixin(ViewPreferencesMixin, StageViewMixin):
    @staticmethod
    def _workbench_card():
        card = QFrame()
        card.setObjectName('workbenchCard')
        layout = QVBoxLayout(card)
        layout.setSizeConstraint(QLayout.SetMinimumSize)
        layout.setContentsMargins(10, 10, 10, 10)
        layout.setSpacing(8)
        return card, layout

    def _build_workbench(self):
        self._messages = queue.Queue()
        self._executor = ThreadPoolExecutor(max_workers=1, thread_name_prefix='vm-observation')
        self._read_future = None
        self._session = None
        self._observation = {}
        self._result = None
        self._version = None
        self._elements = []
        self._model_state = None
        self._selected_index = None
        self._stopping = False
        self._process_failures = {}
        self._close_pending = False
        self._last_error = None
        self._read_error = None
        self.textEdit.document().setMaximumBlockCount(1500)
        # Reparent the existing controls before retiring their old layout.
        central = QWidget(self)
        central.setObjectName('vmWorkspace')
        outer = QVBoxLayout(central)
        outer.setSizeConstraint(QLayout.SetMinimumSize)
        outer.setContentsMargins(16, 12, 16, 10)
        outer.setSpacing(10)
        summary = QFrame()
        summary.setObjectName('summaryPanel')
        summary_layout = QVBoxLayout(summary)
        summary_layout.setContentsMargins(14, 10, 14, 10)
        summary_layout.setSpacing(6)
        header = QHBoxLayout()
        header.setSpacing(12)
        title = QLabel(f'{self.machine_profile.machine.display_name} · Virtual accelerator')
        title.setObjectName('summaryTitle')
        header.addWidget(title, 1)
        for widget in (self.start_ioc, self.start_vm, self.shutdown_VM, self.theme_toggle_button):
            widget.setMinimumWidth(0)
            if widget is not self.theme_toggle_button:
                widget.setStyleSheet('min-height: 26px; padding: 3px 10px;')
            header.addWidget(widget)
        summary_layout.addLayout(header)
        self.status_panel._items['connection'][0].findChildren(QLabel)[0].setText('IOC')
        self.status_panel._items['mode'][0].findChildren(QLabel)[0].setText('VM')
        self.status_panel._items['config'][0].findChildren(QLabel)[0].setText('LATTICE')
        # Result time belongs with the displayed frame, not the process state.
        self.status_panel._items['current'][0].hide()
        for key in ('connection', 'mode', 'config'):
            item = self.status_panel._items[key][0]
            item.layout().setDirection(QBoxLayout.LeftToRight)
            item.layout().setSpacing(8)
        self.status_panel.setMinimumHeight(30)
        self.status_panel.setMaximumHeight(40)
        summary_layout.addWidget(self.status_panel)
        if self.tracking_panel:
            self.tracking_panel.form.removeWidget(self.tracking_panel.status_widget)
            summary_layout.addWidget(self.tracking_panel.status_widget)
        if not self.tracking_panel:
            self.source_summary = QLabel('Configured source')
            summary_layout.addWidget(self.source_summary)
        outer.addWidget(summary)
        self.workspace_splitter = QSplitter(Qt.Horizontal)
        self.workspace_splitter.setHandleWidth(12)
        self.workspace_splitter.setChildrenCollapsible(False)
        self.body_splitter = QSplitter(Qt.Vertical)
        self.body_splitter.setHandleWidth(8)
        self.body_splitter.setChildrenCollapsible(False)
        injector = ()
        if self.tracking_panel and any(stage['kind'] == 'impact_t' for stage in self.tracking_panel.config['stages']):
            from .impact_layout import p0_layout
            injector = p0_layout()
        self.beamline = BeamlineView(self._beamline_select, injector=injector)
        beamline_card, beamline_layout = self._workbench_card()
        beamline_layout.setContentsMargins(8, 3, 8, 3)
        beamline_layout.addWidget(self.beamline)
        self.body_splitter.addWidget(beamline_card)
        self.main_splitter = QSplitter(Qt.Horizontal)
        self.main_splitter.setHandleWidth(8)
        self.main_splitter.setChildrenCollapsible(False)
        self.tabs = QTabWidget()
        self.tabs.setObjectName('configurationTabs')
        self.tabs.setDocumentMode(True)
        self.tabs.setMinimumWidth(355)
        self.tabs.tabBar().setExpanding(True)
        device_page = QWidget()
        dl = QVBoxLayout(device_page)
        dl.setContentsMargins(10, 10, 10, 10)
        dl.setSpacing(8)
        self.device_scope = QComboBox()
        self.device_scope.addItems(['Adjustable', 'Diagnostics', 'All elements'])
        self.device_scope.setToolTip('Filter lattice elements by VM capability')
        self._adjustable_names = set()
        plan = build_vm_publish_plan(self.machine_profile)
        self._diagnostic_names = {spec.element_id for spec in plan.bpm_specs}
        for spec in (*plan.watch_image_specs, *plan.watch_rms_specs, *plan.watch_scalar_specs):
            self._diagnostic_names.add(spec.source_watch_id)
            if hasattr(spec, 'target_element_id'):
                self._diagnostic_names.add(spec.target_element_id)
        self.device_search = QLineEdit()
        self.device_search.setPlaceholderText('Search name or type…')
        self.device_search.setClearButtonEnabled(True)
        self.devices = QTreeWidget()
        self.devices.setHeaderLabels(['Element', 'Type', 's (m)'])
        self.devices.setRootIsDecorated(False)
        self.devices.setUniformRowHeights(True)
        self.devices.setAlternatingRowColors(True)
        self.devices.setSelectionMode(QAbstractItemView.SingleSelection)
        self.devices.setSelectionBehavior(QAbstractItemView.SelectRows)
        self.devices.header().setSectionResizeMode(0, QHeaderView.Stretch)
        self.devices.header().setSectionResizeMode(1, QHeaderView.ResizeToContents)
        self.devices.header().setSectionResizeMode(2, QHeaderView.ResizeToContents)
        self.device_count = QLabel('No devices loaded')
        self.device_count.setProperty('role', 'field')
        self.device_empty = QLabel()
        self.device_empty.setWordWrap(True)
        self.device_empty.setProperty('role', 'field')
        self.device_empty.hide()
        self._device_draft_signature = None
        self.details = QPlainTextEdit()
        self.details.setReadOnly(True)
        self.details.setMaximumHeight(150)
        search_row = QHBoxLayout()
        search_row.addWidget(self.device_scope)
        search_row.addWidget(self.device_search, 1)
        dl.addLayout(search_row)
        dl.addWidget(self.device_count)
        dl.addWidget(self.device_empty)
        self.device_splitter = QSplitter(Qt.Vertical)
        self.device_splitter.setChildrenCollapsible(False)
        self.device_splitter.setHandleWidth(6)
        self.devices.setMinimumHeight(110)
        self.device_splitter.addWidget(self.devices)
        self.device_inspector = QScrollArea()
        self.device_inspector.setWidgetResizable(True)
        self.device_inspector.setFrameShape(QFrame.NoFrame)
        self.device_inspector.setHorizontalScrollBarPolicy(Qt.ScrollBarAlwaysOff)
        self.device_inspector.setMinimumHeight(160)
        inspector = QWidget()
        inspector.setObjectName('deviceInspector')
        inspector_layout = QVBoxLayout(inspector)
        inspector_layout.setContentsMargins(0, 4, 6, 0)
        inspector_layout.setSpacing(5)
        self.device_summary = QLabel('Device inspector')
        self.device_summary.setObjectName('deviceSummary')
        self.device_summary.setWordWrap(True)
        self.device_summary.setProperty('role', 'cardTitle')
        inspector_layout.addWidget(self.device_summary)
        self.magnet_panel = MagnetPanel(self)
        inspector_layout.addWidget(self.magnet_panel)
        self.details.setMaximumHeight(140)
        self.details.hide()
        details_toggle = QToolButton()
        details_toggle.setText('Model parameters')
        details_toggle.setToolButtonStyle(Qt.ToolButtonTextBesideIcon)
        details_toggle.setArrowType(Qt.RightArrow)
        details_toggle.setEnabled(False)
        self.details_toggle = details_toggle
        details_toggle.setCheckable(True)
        details_toggle.toggled.connect(self.details.setVisible)
        details_toggle.toggled.connect(lambda opened: details_toggle.setArrowType(Qt.DownArrow if opened else Qt.RightArrow))
        inspector_layout.addWidget(details_toggle)
        inspector_layout.addWidget(self.details)
        inspector_layout.addStretch(1)
        self.device_inspector.setWidget(inspector)
        self.device_splitter.addWidget(self.device_inspector)
        self.device_splitter.setSizes([350, 170])
        self.device_splitter.setStretchFactor(0, 1)
        self.device_splitter.setStretchFactor(1, 0)
        self._device_split_adjusted = False
        self.device_splitter.splitterMoved.connect(self._remember_device_split)
        dl.addWidget(self.device_splitter, 1)
        self.tabs.addTab(device_page, 'Devices')
        for widget, label in ((self.beam_source_group, 'Beam Source'),
                              (self.groupBox_2, 'Lattice'), (self.groupBox_3, 'Errors')):
            scroll = QScrollArea()
            scroll.setWidgetResizable(True)
            scroll.setFrameShape(QFrame.NoFrame)
            scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarAlwaysOff)
            container = QWidget()
            form = QVBoxLayout(container)
            form.setContentsMargins(12, 12, 12, 12)
            form.addWidget(widget)
            form.addStretch(1)
            widget.setTitle('')
            widget.setObjectName('configurationPage')
            scroll.setWidget(container)
            if widget is self.beam_source_group:
                beam_page = QWidget()
                beam_page_layout = QVBoxLayout(beam_page)
                beam_page_layout.setContentsMargins(0, 0, 0, 0)
                beam_page_layout.addWidget(scroll, 1)
                self.tabs.addTab(beam_page, label)
            else:
                self.tabs.addTab(scroll, label)
        # Preserve each field/label pairing while adapting the old wide forms.
        grid = self.bunched_page.layout()
        pairs = []
        for i in range(grid.count()):
            row, column, _, _ = grid.getItemPosition(i)
            if column % 2 == 0:
                pairs.append((row, column, grid.itemAt(i).widget(),
                              grid.itemAtPosition(row, column + 1).widget()))
        while grid.count():
            grid.takeAt(0)
        for column in range(8):
            grid.setColumnStretch(column, 0)
        for row, (_, _, label, field) in enumerate(sorted(pairs, key=lambda v: (v[0], v[1]))):
            label.setWordWrap(True)
            grid.addWidget(label, row, 0)
            grid.addWidget(field, row, 1)
        grid = self.sdds_page.layout()
        labels = [grid.itemAtPosition(1, column).widget() for column in (0, 2, 4)]
        input_label = grid.itemAtPosition(0, 0).widget()
        while grid.count():
            grid.takeAt(0)
        for column in range(8):
            grid.setColumnStretch(column, 0)
        grid.addWidget(input_label, 0, 0, 1, 2)
        grid.addWidget(self.sdds_input_edit, 1, 0, 1, 2)
        grid.addWidget(self.sdds_browse_button, 2, 0, 1, 2)
        for row, (label, key) in enumerate(zip(labels, ('sample_interval', 'p_lower', 'p_upper')), 3):
            grid.addWidget(label, row, 0)
            grid.addWidget(self.sdds_fields[key], row, 1)
        grid.addWidget(self.center_arrival_check, 6, 0, 1, 2)
        grid.addWidget(self.reuse_bunch_check, 7, 0, 1, 2)
        beam_header = self.beam_source_group.layout().itemAt(0).layout()
        source_label = beam_header.itemAt(0).widget()
        while beam_header.count():
            beam_header.takeAt(0)
        from PyQt5.QtWidgets import QGridLayout
        bg = QGridLayout()
        bg.addWidget(source_label, 0, 0)
        bg.addWidget(self.beam_source_combo, 0, 1)
        bg.addWidget(self.beam_source_status, 1, 0, 1, 2)
        bg.addWidget(self.reference_label, 2, 0, 1, 2)
        bg.addWidget(self.reference_edit, 3, 0, 1, 2)
        beam_actions = QWidget()
        beam_actions.setObjectName('beamActions')
        actions_layout = QVBoxLayout(beam_actions)
        actions_layout.setContentsMargins(12, 8, 12, 10)
        actions_layout.setSpacing(6)
        self.beam_apply_hint = QLabel()
        self.beam_apply_hint.setWordWrap(True)
        self.beam_apply_hint.setProperty('role', 'field')
        actions_layout.addWidget(self.beam_apply_hint)
        actions_layout.addWidget(self.apply_beam_source_button)
        self.apply_beam_source_button.setProperty('nextAction', True)
        beam_page_layout.addWidget(beam_actions)
        self.beam_source_group.layout().insertLayout(0, bg)
        self._compact_configuration_pages()
        self._beam_source_mode_changed()
        self.workspace_splitter.addWidget(self.tabs)
        curve_page, cl = self._workbench_card()
        self.curve_page = curve_page
        self.curve_choice = QComboBox()
        self.curve_choice.addItems(['Orbit', 'Twiss', 'Tracked Twiss', 'Dispersion', 'Beam Size',
                                   'Emittance', 'Kinetic Energy', 'RMS Bunch Length',
                                   'Relative Momentum Spread', 'Transmission',
                                   'RMS Divergence', 'Orbit Angle'])
        self.curve_plot = WorkbenchPlot()
        self.curve_plot.readout = CurveReadout(self.curve_plot)
        curve_header = QHBoxLayout()
        curve_title = QLabel('Beam Parameters')
        curve_title.setProperty('role', 'cardTitle')
        curve_header.addWidget(curve_title)
        cl.addLayout(curve_header)
        cl.addWidget(self.curve_choice)
        emittance_options = QHBoxLayout()
        self.emittance_type = QComboBox()
        self.emittance_type.addItems(['Normalized', 'Geometric'])
        self.emittance_corrected = QCheckBox('Remove dispersion')
        self.emittance_corrected.setToolTip('Remove the dispersion contribution from projected RMS emittance')
        emittance_options.addWidget(self.emittance_type)
        emittance_options.addWidget(self.emittance_corrected)
        emittance_options.addStretch()
        cl.addWidget(self.curve_plot, 1)
        cl.addLayout(emittance_options)
        self.main_splitter.addWidget(curve_page)
        screen_page, sl = self._workbench_card()
        self.screen_page = screen_page
        screen_title = QLabel('Screen diagnostics')
        screen_title.setProperty('role', 'cardTitle')
        sl.addWidget(screen_title)
        self.screen_choice = QComboBox()
        self.screen_plot = WorkbenchPlot()
        self.screen_metrics = QLabel('Unavailable: no simulation result')
        self.screen_metrics.setWordWrap(True)
        self.screen_metrics.setProperty('role', 'field')
        screen_header = QHBoxLayout()
        self.screen_projection = QComboBox()
        for projection in PROJECTIONS:
            self.screen_projection.addItem('X–Y' if projection == 'Screen' else projection, projection)
        self.screen_heading = QLabel('Choose a screen after the first calculation')
        self.screen_heading.setWordWrap(True)
        self.screen_heading.setMinimumHeight(32)
        self.screen_heading.setProperty('role', 'field')
        self.screen_separator = QLabel('·')
        screen_header.addWidget(self.screen_heading)

        self.screen_choice.setToolTip('Screen / diagnostic location')
        for combo, length in ((self.screen_choice, 5), (self.screen_projection, 10)):
            combo.setMinimumContentsLength(length)
            combo.setSizeAdjustPolicy(QComboBox.AdjustToMinimumContentsLengthWithIcon)
        screen_header.addWidget(self.screen_choice, 1)
        screen_header.addWidget(self.screen_separator)
        screen_header.addWidget(self.screen_projection, 1)
        sl.addLayout(screen_header)
        self.screen_readouts = QWidget()
        readouts = QHBoxLayout(self.screen_readouts)
        readouts.setContentsMargins(0, 2, 0, 2)
        self.screen_widths = {}
        for key, label in (('sx', 'RMS X · mm'), ('sy', 'RMS Y · mm')):
            card = QFrame()
            card.setObjectName('screenReadout')
            layout = QVBoxLayout(card)
            layout.setContentsMargins(6, 3, 6, 3)
            layout.setSpacing(2)
            caption = QLabel(label)
            caption.setProperty('role', 'field')
            value = QLabel('—')
            value.setObjectName('screenValue')
            value.setAlignment(Qt.AlignRight | Qt.AlignVCenter)
            value.setTextInteractionFlags(Qt.TextSelectableByMouse)
            layout.addWidget(caption)
            layout.addWidget(value)
            self.screen_widths[key] = value
            readouts.addWidget(card, 1)
        self.screen_readouts.hide()
        self.screen_statistics_note = QLabel('Readouts below: X–Y screen statistics')
        self.screen_statistics_note.setProperty('role', 'field')
        self.screen_statistics_note.setWordWrap(True)
        self.screen_statistics_note.setToolTip(
            'RMS, centroids and Gaussian widths describe the saved X–Y screen from this run, '
            'independently of the selected projection. They are not phase-space or energy widths.')
        self.screen_statistics_note.hide()
        sl.addWidget(self.screen_plot, 1)
        sl.addWidget(self.screen_statistics_note)
        sl.addWidget(self.screen_readouts)
        self.screen_comparison = QLabel()
        self.screen_comparison.setObjectName('screenComparison')
        self.screen_comparison.setTextFormat(Qt.RichText)
        self.screen_comparison.setWordWrap(False)
        self.screen_comparison.setTextInteractionFlags(Qt.TextSelectableByMouse)
        self.screen_comparison.hide()
        sl.addWidget(self.screen_comparison)
        sl.addWidget(self.screen_metrics)
        self.main_splitter.addWidget(screen_page)
        self.main_splitter.setSizes([570, 430])
        results_area = QWidget()
        results_layout = QVBoxLayout(results_area)
        results_layout.setSizeConstraint(QLayout.SetMinimumSize)
        results_layout.setContentsMargins(0, 0, 0, 0)
        self.result_status = QLabel()
        self.result_status.setWordWrap(True)
        self.result_status.setObjectName('resultStatus')
        self.result_status.setTextInteractionFlags(Qt.TextSelectableByMouse)
        results_header = QHBoxLayout()
        results_header.addWidget(self.result_status, 1)
        self.plot_layout = QComboBox()
        self.plot_layout.addItems(['Both plots', 'Beam parameters', 'Screen'])
        self.plot_layout.setToolTip('Choose which diagnostics to give more space')
        self.plot_layout.setAccessibleName('Diagnostic layout')
        self.plot_layout.currentIndexChanged.connect(self._set_plot_layout)
        results_header.addWidget(self.plot_layout)
        self.export_run_button = ExportRunButton(lambda: (self._result or {}).get('archive'))
        results_header.addWidget(self.export_run_button)
        results_layout.addLayout(results_header)
        results_layout.setSpacing(5)
        self.result_metadata = QLabel()
        self.result_metadata.setObjectName('resultIdentity')
        self.result_metadata.setWordWrap(True)
        self.result_metadata.setTextFormat(Qt.PlainText)
        self.result_metadata.setTextInteractionFlags(Qt.TextSelectableByMouse)
        results_layout.addWidget(self.result_metadata)
        self.result_notice = QLabel()
        self.result_notice.setObjectName('resultNotice')
        self.result_notice.setWordWrap(True)
        self.result_notice.setTextFormat(Qt.PlainText)
        self.result_notice.hide()
        results_layout.addWidget(self.result_notice)
        results_layout.addWidget(self.main_splitter, 1)
        self.body_splitter.addWidget(results_area)
        self._compact_beamline_fraction = .20
        self.body_splitter.setStretchFactor(0, 1)
        self.body_splitter.setStretchFactor(1, 1)
        self.body_splitter.setSizes([200, 800])
        self.beamline.expand_button.toggled.connect(self._expand_beamline)
        outer.addWidget(self.magnet_panel.baseline_bar)
        self.workspace_splitter.addWidget(self.body_splitter)
        self.workspace_splitter.setStretchFactor(0, 0)
        self.workspace_splitter.setStretchFactor(1, 1)
        self.workspace_splitter.setSizes([355, 1100])
        outer.addWidget(self.workspace_splitter, 1)
        self.frame_error = QLabel()
        self.frame_error.setWordWrap(True)
        self.frame_error.setObjectName('frameError')
        result_row = QHBoxLayout()
        result_row.addWidget(self.frame_error, 1)
        self.session_hint = QLabel()
        self.session_hint.setProperty('role', 'field')
        result_row.addWidget(self.session_hint, 1)
        result_row.addStretch()
        self.log_toggle = QToolButton()
        self.log_toggle.setText('Show Log')
        self.log_toggle.setCheckable(True)
        self.log_toggle.toggled.connect(self._toggle_log)
        result_row.addWidget(self.log_toggle)
        outer.addLayout(result_row)
        self.textEdit.setMaximumHeight(140)
        self.textEdit.setMinimumHeight(52)
        outer.addWidget(self.textEdit)
        self.textEdit.hide()
        old = self.takeCentralWidget()
        self.setCentralWidget(central)
        self.statusBar().hide()
        old.hide()
        old.deleteLater()
        self.setMinimumSize(1050, 680)
        width, height = 1600, 960
        screen = self.screen()
        if screen is not None:
            available = screen.availableGeometry()
            width = min(width, int(available.width() * 0.95))
            height = min(height, int(available.height() * 0.90))
        self.resize(width, height)
        self.setWindowTitle(f'{self.machine_profile.machine.display_name} VM Workbench')
        self.device_scope.currentTextChanged.connect(self._filter_devices)
        self.device_search.textChanged.connect(self._filter_devices)
        self.devices.currentItemChanged.connect(self._select_device)
        self.curve_choice.currentTextChanged.connect(self._draw_curve)
        self.emittance_type.currentTextChanged.connect(self._draw_curve)
        self.emittance_corrected.toggled.connect(self._draw_curve)
        self.screen_choice.currentIndexChanged.connect(self._draw_screen)
        self.screen_projection.currentIndexChanged.connect(self._draw_screen)
        self._build_stage_view(cl, results_layout)
        self._restore_view_preferences()
        self._apply_theme()
        self._draw_curve()
        self._draw_screen()

    def _set_plot_layout(self, index):
        if not self.curve_page.isHidden() and not self.screen_page.isHidden():
            self._both_plot_sizes = self.main_splitter.sizes()
        self.curve_page.setVisible(index != 2)
        self.screen_page.setVisible(index != 1)
        if index == 0:
            self.main_splitter.setSizes(getattr(self, '_both_plot_sizes', [570, 430]))

    def _expand_beamline(self, expanded):
        upper, lower = self.body_splitter.sizes()
        total = upper + lower
        if expanded and total:
            self._compact_beamline_fraction = upper / total
        fraction = max(.44, self._compact_beamline_fraction) if expanded else self._compact_beamline_fraction
        height = round(total * fraction)
        self.body_splitter.setSizes([height, total - height])
        self.beamline.expand_button.setText('Compact' if expanded else 'Expand')

    def _compact_configuration_pages(self):
        for page in (self.beam_source_group, self.groupBox_2, self.groupBox_3):
            page.setMinimumSize(0, 0)
            page.layout().setAlignment(Qt.AlignTop)
            page.layout().setContentsMargins(0, 0, 0, 0)
            page.layout().setSpacing(8)
            for field in page.findChildren(QWidget):
                if isinstance(field, (QLineEdit, QComboBox, QPushButton)):
                    field.setMinimumWidth(0)
                    field.setMaximumWidth(16777215)
                    field.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Fixed)
                elif isinstance(field, QLabel):
                    field.setWordWrap(True)
                    field.setSizePolicy(QSizePolicy.Preferred, QSizePolicy.Maximum)
        # Put unused height below the error form, not between its actions and fields.
        self.groupBox_3.layout().setAlignment(Qt.Alignment())
        self.groupBox_3.layout().removeItem(self.gridLayout_2)
        self.groupBox_3.layout().addLayout(self.gridLayout_2)
        self.horizontalLayout_2.setDirection(QBoxLayout.TopToBottom)
        for group, grid in ((self.groupBox_4, self.gridLayout),
                            (self.groupBox_5, self.gridLayout_7)):
            group.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Maximum)
            group.layout().setContentsMargins(8, 4, 8, 8)
            grid.setHorizontalSpacing(6)
            for column in range(3):
                grid.setColumnMinimumWidth(column, 0)
                grid.setColumnStretch(column, 1 if column == 1 else 0)
        for page in (self.bunched_page, self.sdds_page):
            page.layout().setContentsMargins(0, 0, 0, 0)
            page.layout().setHorizontalSpacing(8)
            page.layout().setVerticalSpacing(8)
            page.layout().setColumnStretch(1, 1)
        self.reference_edit.setMaximumWidth(16777215)
        self.route_labels = [QLabel(text, self.groupBox_2) for text in
                             ('Full line', 'Local segment', 'Start element', 'End element')]
        for label in self.route_labels[:2]:
            label.setProperty('role', 'cardTitle')
        self.lattice_note = QLabel('Reload restores runtime settings from the initial templates.')
        self.lattice_note.setWordWrap(True)

    def _toggle_log(self, checked):
        self.textEdit.setVisible(checked)
        self.log_toggle.setText('Hide Log' if checked else 'Show Log')

    def _filter_devices(self):
        text = self.device_search.text().strip().casefold()
        names = {'Adjustable': self._adjustable_names, 'Diagnostics': self._diagnostic_names}.get(self.device_scope.currentText())
        visible = 0
        for i in range(self.devices.topLevelItemCount()):
            item = self.devices.topLevelItem(i)
            category_matches = names is None or item.text(0) in names
            item.setHidden(not category_matches or text not in (item.text(0) + ' ' + item.text(1)).casefold())
            visible += not item.isHidden()
        total = self.devices.topLevelItemCount()
        if self.devices.currentItem() and self.devices.currentItem().isHidden():
            self.devices.setCurrentItem(None)
        self.device_count.setText(f'{visible} shown / {total} lattice elements')
        self.device_empty.setText('No matching devices. Clear the search or choose another filter.'
                                  if total else 'Devices will appear when the lattice is available.')
        self.device_empty.setVisible(not visible)

    def _refresh_device_drafts(self):
        panel = getattr(self, 'magnet_panel', None)
        if panel is None:
            return
        states = {m.element_id: ('conflict' if panel.drafts[m.pv]['conflict'] else 'draft')
                  for m in panel.magnets if m.pv in panel.drafts}
        signature = (tuple(sorted(states.items())), self.current_theme, self.devices.topLevelItemCount())
        if signature == self._device_draft_signature:
            return
        self._device_draft_signature = signature
        icons = {}
        for state, color in (('draft', '#b7a8ff' if self.current_theme == 'dark' else '#5b47ae'),
                             ('conflict', '#ef8a7e' if self.current_theme == 'dark' else '#b91c1c')):
            pixmap = QPixmap(12, 12)
            pixmap.fill(Qt.transparent)
            painter = QPainter(pixmap)
            painter.setRenderHint(QPainter.Antialiasing)
            painter.setPen(Qt.NoPen)
            painter.setBrush(QColor(color))
            if state == 'conflict':
                painter.drawPolygon(QPolygon([QPoint(6, 0), QPoint(12, 6), QPoint(6, 12), QPoint(0, 6)]))
            else:
                painter.drawEllipse(3, 3, 6, 6)
            painter.end()
            icons[state] = QIcon(pixmap)
        for index in range(self.devices.topLevelItemCount()):
            item = self.devices.topLevelItem(index)
            state = states.get(item.text(0), '')
            description = {'draft': 'Not applied', 'conflict': 'External change · review and discard to reload'}.get(state, '')
            item.setData(0, Qt.UserRole + 2, state)
            item.setIcon(0, icons.get(state, QIcon()))
            item.setToolTip(0, item.text(0) + (' · ' + description if description else ''))
            item.setData(0, Qt.AccessibleDescriptionRole, description)

    def _select_device(self, current, previous=None):
        if current is None:
            self._selected_index = None
            self.device_summary.setText('Device inspector')
            self.magnet_panel.select(None)
            self._draw_curve()
            self._draw_beamline()
            self.details.clear()
            self.details_toggle.setChecked(False)
            self.details_toggle.setEnabled(False)
            return
        self.details_toggle.setEnabled(True)
        self._selected_index = current.data(0, Qt.UserRole)
        element = self._elements[self._selected_index]
        self.device_summary.setText(f"{element['name']} · {element['kind']} · s = {element['s']:.3f} m")
        self.details.setPlainText(json.dumps(element['parameters'], indent=2))
        self.magnet_panel.select(element)
        if self.magnet_panel.selected and not self._device_split_adjusted:
            QTimer.singleShot(0, self._reveal_device_editor)
        self._draw_curve()
        self._draw_beamline()

    def _reveal_device_editor(self):
        if not self.magnet_panel.selected or self._device_split_adjusted:
            return
        total = sum(self.device_splitter.sizes())
        self.magnet_panel.layout().activate()
        self.device_inspector.widget().layout().activate()
        needed = self.device_inspector.widget().sizeHint().height() + 8
        # Keep several device rows available; longer inspectors remain scrollable.
        height = min(needed, max(160, total * .62), total - self.devices.minimumHeight())
        height = max(0, round(height))
        self.device_splitter.setSizes([total - height, height])
        self._device_split_adjusted = True

    def _remember_device_split(self, *args):
        self._device_split_adjusted = True

    def _beamline_select(self, index):
        item = self.devices.topLevelItem(index)
        if item.isHidden():
            self.device_scope.setCurrentText('All elements')
            if item.isHidden():
                self.device_search.clear()
        self.devices.setCurrentItem(item)
        self.devices.scrollToItem(item)

    def _draw_beamline(self):
        self.beamline.update_line(self._elements, self._selected_index,
                                 self.current_theme == 'dark',
                                 reset=not getattr(self, '_preserve_beamline', False))
        self._preserve_beamline = True

    def _draw_curve(self, *args):
        ax = self.curve_plot.ax
        if hasattr(self, 'exit_summary') and self._show_exit_summary():
            return
        frame = self._plot_result()
        upstream = getattr(self, '_display_kind', 'elegant') == 'impact_t'
        name = self.curve_choice.currentText()
        emittance = name == 'Emittance'
        self.emittance_type.setVisible(emittance and bool(self._result))
        self.emittance_corrected.setVisible(emittance and bool(self._result))
        if emittance:
            name = self.emittance_type.currentText() + ' Emittance'
            if self.emittance_corrected.isChecked():
                name += ' (corrected)'
        tooltip = {
            'Kinetic Energy': 'Electron kinetic energy at the mean momentum, including the centroid momentum offset. Approximates mean kinetic energy for a narrow momentum distribution.',
            'RMS Bunch Length': 'RMS bunch duration σt in ps.',
            'Relative Momentum Spread': 'RMS momentum spread divided by the local mean momentum, σp/〈p〉. This is not an exact relative energy spread.',
            'Transmission': 'Surviving macroparticles relative to the first recorded position. Losses reflect the configured simulation model.',
            'RMS Divergence': 'RMS angular spread about the centroid in each transverse plane.',
            'Orbit Angle': 'Mean trajectory angles in the X and Y planes.',
        }.get(name, '')
        if emittance:
            tooltip = 'Projected RMS emittance; ' + (
                'dispersion contribution removed.' if self.emittance_corrected.isChecked()
                else 'includes dispersion contribution.')
        if upstream:
            tooltip = ('Mean kinetic energy of the native statistical ensemble.' if name == 'Kinetic Energy'
                       else 'Native ensemble statistics, before the exit phase gate.')
        self.curve_choice.setToolTip(tooltip)
        self.curve_plot.setToolTip(tooltip)

        data = frame.get('curves', {}).get(name, {'error': frame.get('error') or f'No saved {name} for this run'})
        if hasattr(self, 'curve_population'):
            self.curve_population.setText('Native statistical ensemble · Before exit phase gate' if upstream else '')
        route = tuple((element['name'], element['s']) for element in frame.get('elements', []))
        self.curve_plot.begin_draw((getattr(self, '_display_kind', 'elegant'), name, data.get('unit'), route))
        empty = ('Waiting for first simulation' if not self._result else
                 'Unavailable: ' + data['error'] if 'error' in data else '')
        self.curve_plot.set_empty(empty)
        if empty:
            return
        draw_curve(ax, name, data)
        if not upstream and self._selected_index is not None and self._selected_index < len(self._elements):
            name_at_selection = self._elements[self._selected_index]['name']
            ordinal = sum(element['name'] == name_at_selection for element in self._elements[:self._selected_index])
            positions = [element['s'] for element in self._result.get('elements', [])
                         if element['name'] == name_at_selection]
            if ordinal < len(positions):
                ax.axvline(positions[ordinal], color='#b7a8ff' if self.current_theme == 'dark' else '#5b47ae',
                           linestyle=':', linewidth=1)
        if not upstream and hasattr(self, 'magnet_panel'):
            baseline = self.magnet_panel.baseline_curve(name)
            if baseline and 'error' not in baseline:
                draw_curve(ax, name, baseline, baseline=True)
        ax.set_xlabel(frame.get('axis_label', 's (m)'))
        handles, labels = ax.get_legend_handles_labels()
        if handles:
            ax.legend(handles, labels, loc='lower left', bbox_to_anchor=(0, 1.01),
                      ncol=1 if any(len(label) > 16 for label in labels) else 2,
                      fontsize=8, frameon=False,
                      borderaxespad=0, handlelength=2, columnspacing=1)
        self.curve_plot.finish_draw()
        self.curve_plot.readout.set_curve(data, '⟨z⟩' if upstream else 's')
        self.curve_plot.theme(self.current_theme == 'dark')

    def _set_result_screens(self, result):
        # Result keys are lattice indices. An inserted element can move a screen to another key.
        previous = self.screen_choice.currentData(Qt.UserRole + 1) or self._preferred_screen
        screens = result['screens']
        occurrences_by_key = {}
        counts = Counter()
        for element in result.get('elements', []):
            name = element['name']
            counts[name] += 1
            occurrences_by_key[str(element['index'])] = counts[name]
        fallback_counts = Counter()
        self.screen_choice.blockSignals(True)
        self.screen_choice.clear()
        preferred = available = -1
        for index, (key, screen) in enumerate(screens.items()):
            name = screen['name']
            fallback_counts[name] += 1
            occurrence = occurrences_by_key.get(key, fallback_counts[name])
            label = f'{name} #{occurrence}' if counts[name] > 1 or occurrence > 1 else name
            self.screen_choice.addItem(label, key)
            identity = (name, occurrence)
            self.screen_choice.setItemData(index, identity, Qt.UserRole + 1)
            self.screen_choice.setItemData(index, f"{label} · {screen['s']:.3f} m", Qt.ToolTipRole)
            if identity == previous:
                preferred = index
            if available < 0 and 'image' in screen:
                available = index
        self.screen_choice.setCurrentIndex(preferred if preferred >= 0 else max(available, 0))
        self.screen_choice.blockSignals(False)
        if screens:
            self._preferred_screen = None
            if self._restore_projection_pending:
                self._restore_projection_pending = False
                screen = screens.get(self.screen_choice.currentData(), {})
                projection = self.screen_projection.currentData()
                available = (projection == 'Screen' or
                    PROFILE_AXES.get(projection) in screen.get('beam_profiles', {}) or
                    projection in screen.get('projections', {}))
                if not available:
                    self.screen_projection.setCurrentIndex(0)

    def _draw_screen(self, *args):
        ax = self.screen_plot.ax
        frame = self._plot_result()
        upstream = getattr(self, '_display_kind', 'elegant') == 'impact_t'
        screen = frame.get('screens', {}).get(self.screen_choice.currentData(), {})
        has_screens = self.screen_choice.count() > 0
        self.screen_heading.setVisible(not has_screens)
        for widget in (self.screen_choice, self.screen_separator, self.screen_projection):
            widget.setVisible(has_screens)
        projection = self.screen_projection.currentData()
        identity = self.screen_choice.currentData(Qt.UserRole + 1) or self.screen_choice.currentData()
        axes = screen.get('axes', ('x (mm)', 'y (mm)')) if projection == 'Screen' else screen.get('projections', {}).get(projection, {}).get('axes')
        self.screen_plot.begin_draw((getattr(self, '_display_kind', 'elegant'), identity, screen.get('s'), projection, tuple(axes or ())))
        if projection in PROFILE_AXES:
            available = PROFILE_AXES[projection] in screen.get('beam_profiles', {})
            reason = screen.get('error') or f'No saved {projection} for this run'
        else:
            data = screen if projection == 'Screen' else screen.get('projections', {}).get(projection, {})
            available = 'image' in data
            reason = data.get('error') or screen.get('error') or (
                'No X–Y image saved for this run' if projection == 'Screen' else
                f'No projection output: {projection} was not saved for this run')
        empty = ('Waiting for first simulation' if not self._result else
                 '' if available else reason if screen else frame.get('error', 'No screen output for this run'))
        self.screen_plot.set_empty(empty)
        if not empty:
            draw_screen(ax, screen, projection)
            if projection in PROFILE_AXES:
                color = '#45bfa9' if PROFILE_AXES[projection] == 'x' else '#609fea'
                for patch in ax.patches:
                    if patch.get_label() == 'Particle counts':
                        patch.set_edgecolor(color)
                ax.legend(fontsize=8)
        summary = screen_summary(screen)
        finite = lambda key: isinstance(screen.get(key), (float, int)) and math.isfinite(screen[key])
        has_image = 'image' in screen
        self.screen_readouts.setVisible(has_image)
        for key, label in self.screen_widths.items():
            label.setText(format_number(screen.get(key)) if has_image else '—')
            label.setToolTip(repr(screen[key]) + ' mm' if has_image and finite(key) else 'Unavailable')
        if has_image:
            values = [format_number(screen.get(key)) for key in ('cx', 'cy')]
            centroid = f'Centroid · X {values[0]} · Y {values[1]} mm'
            summary = '\n'.join(filter(None, (centroid, gaussian_width_summary(screen))))
            missing = [plane for key, plane in (('sx', 'X'), ('sy', 'Y')) if not finite(key)]
            if missing:
                summary += '\nRMS unavailable: ' + ', '.join(missing) + ' statistics were not saved or are non-finite'
        comparison = self.magnet_panel.screen_comparison(self.screen_choice.currentData(), screen)
        self.screen_comparison.setText(comparison or '')
        self.screen_comparison.setVisible(bool(comparison))
        if comparison:
            self.screen_readouts.hide()
            summary = gaussian_width_summary(screen)
        self.screen_metrics.setText(summary)
        exact_statistics = [f'{key}: {screen[key]!r} mm' for key in ('cx', 'cy', 'sx', 'sy') if finite(key)]
        for plane, profile in screen.get('beam_profiles', {}).items():
            if profile.get('status') == 'fitted':
                exact_statistics.append(f"Gaussian σ {plane.upper()}: {profile['sigma_mm']!r} mm")
        self.screen_metrics.setToolTip('\n'.join(exact_statistics))
        self.screen_metrics.setVisible(bool(summary and screen and ('image' in screen or comparison)))
        self.screen_statistics_note.setVisible(
            (upstream or projection != 'Screen') and bool('image' in screen or comparison))
        self.screen_statistics_note.setText('Phase-gated handoff bunch · X–Y screen statistics' if upstream
                                           else 'Readouts below: X–Y screen statistics')
        if empty:
            return
        self.screen_plot.finish_draw()
        self.screen_plot.theme(self.current_theme == 'dark')

    def _refresh_process_state(self):
        if not hasattr(self, '_messages'):
            return
        while True:
            try:
                self._append_log(self._messages.get_nowait())
            except queue.Empty:
                break
        self._prune_finished_processes()
        if self._stopping:
            if time.monotonic() > self._stop_deadline:
                for proc in self.processes.values():
                    self._signal_process_group(proc, signal.SIGKILL)
            if not self.processes:
                self._stopping = False
                if self._close_pending:
                    self.close()
                    return
        if self._read_future is not None and self._read_future.done():
            try:
                state, version, status, result = self._read_future.result()
                self._read_error = None
                self._model_state = state
                if version != self._version:
                    self._version = version
                    self.lattice_editor.set_runtime_state(state)
                    elements = occurrences(state)
                    topology = lambda values: [(v['name'], v['kind'], v['s'], v['length']) for v in values]
                    if topology(elements) != topology(self._elements):
                        self._selected_index = None
                        self.magnet_panel.selected = None
                        self._elements = elements
                        self.devices.clear()
                        self._device_draft_signature = None
                        self.device_summary.setText('Device inspector')
                        for element in elements:
                            item = QTreeWidgetItem([element['name'], element['kind'], f"{element['s']:.3f}"])
                            item.setData(0, Qt.UserRole, element['index'])
                            item.setTextAlignment(2, Qt.AlignRight | Qt.AlignVCenter)
                            item.setToolTip(0, element['name'])
                            self.devices.addTopLevelItem(item)
                        self._filter_devices()
                        self._preserve_beamline = False
                        self._draw_beamline()
                    else:
                        self._elements = elements
                        if self._selected_index is not None:
                            self.details.setPlainText(json.dumps(elements[self._selected_index]['parameters'], indent=2))
                self._observation = status if status.get('session') == self._session and self._session else {}
                if result is not None and result != self._result:
                    self._result = result
                    self._update_stage_result()
            except Exception as exc:
                self._read_error = str(exc)
                self._version = None
            self._read_future = None
        if self._read_future is None:
            self._read_future = self._executor.submit(load_observation, self.runtime.vm.runtime_json,
                                                       lambda: bootstrap_runtime_state(self.runtime))
        ioc = self._is_running('softioc')
        vm = self._is_running('vm')
        busy = self._is_running('vm_config') or self._stopping or self.magnet_panel.busy
        status = self._observation
        phase = status.get('phase', 'Starting') if vm else ('Failed' if 'vm' in self._process_failures else 'Stopped')
        if phase == 'Ready' and status.get('result_version') != self._version:
            phase = 'Pending'
        self.start_ioc.setEnabled(not ioc and not busy)
        self.start_vm.setEnabled(ioc and not vm and not busy)
        for button in (self.start_ioc, self.start_vm):
            preferred = button.isEnabled()
            if button.property('nextAction') != preferred:
                button.setProperty('nextAction', preferred)
                self._refresh_widget_style(button)
        self.shutdown_VM.setEnabled(bool(self.processes) and not self._stopping)
        for button in (self.pushButton_ESAline, self.pushButton_simply_VM, self.pushButton_FULLline,
                       self.static_err, self.err_off):
            button.setEnabled(vm and phase != 'Starting' and not busy)
        self._refresh_beam_source_availability(config_running=busy)
        self.lattice_editor.set_editor_enabled(not busy and not self._read_error)
        self.status_panel.set_item('connection', 'Process Running' if ioc else ('Failed' if 'softioc' in self._process_failures else 'Stopped'), 'info' if ioc else 'subtle')
        self.status_panel.set_item('mode', 'Stopping' if self._stopping else phase,
                                   'danger' if phase == 'Failed' else 'success' if phase == 'Ready' else
                                   'info' if vm else 'subtle')
        line = (format_usedline_context(infer_usedline_context(self.runtime, self._model_state))
                if self._model_state else 'Loading lattice')
        self.status_panel.set_item('config', line if vm else f'Lattice preview · {line}')
        if not self.tracking_panel:
            source_state = self._model_state or {}
            live_frame = self._result and vm and self._session and self._result.get('session') == self._session
            source = frame_source(self._result if live_frame else {'input_state': source_state})
            self.source_summary.setText(f"{'Active beam' if live_frame else 'Configured source'} · {source}")
        result = self._result or {}
        completed = _format_completed_at(result.get('completed_at'))
        self.status_panel.set_item('current', completed or ('Time unknown' if result else '—'))
        notices = []
        tone = 'normal'
        if result:
            fresh = (vm and phase == 'Ready' and result.get('input_version') == self._version
                     and result.get('session') == self._session and result.get('calculation') == status.get('calculation'))
            self.result_status.setText('Latest Result' if fresh else 'Last Successful Result')
            if self._stopping:
                notices.append('Stopping VM · displayed result retained')
            elif not fresh and vm and phase in ('Calculating', 'Pending'):
                notices.append('Out of Date · ' + (
                    'Computing new settings; displaying previous result' if phase == 'Calculating'
                    else 'Settings changed; waiting for calculation'))
            elif not fresh and phase == 'Failed':
                notices.append('Calculation failed · previous result retained')
            elif not vm:
                notices.append('VM stopped · displaying saved result')
            elif not fresh:
                notices.append('Waiting for a result matching the current session and settings')
            identity = []
            if result.get('calculation') is not None:
                identity.append(f"Run {result['calculation']}")
            identity.extend((completed or 'Time unknown', f'Displayed beam: {frame_source(result)}'))
            self.result_metadata.setText(' · '.join(identity))
            failed = [key for key, ok in result.get('publication', status.get('publication', {}) if fresh else {}).items() if not ok]
            if failed:
                notices.append('Publication incomplete: ' + ', '.join(failed))
            tone = 'warning' if failed or (vm and not fresh) else 'success' if fresh else 'normal'
        else:
            self.result_status.setText('Waiting for First Result')
            self.result_metadata.clear()
            if vm:
                notices.append(phase)
                tone = 'warning' if phase == 'Failed' else 'info'
        pending = (self._model_state or {}).get('tracking_request')
        if vm and pending:
            notices.append(f"Upstream job {pending['id'][:8]} pending · not active in the displayed result")
            if tone != 'warning':
                tone = 'info'
        self.result_metadata.setVisible(bool(result))
        self.result_notice.setText('\n'.join(notices))
        self.result_notice.setVisible(bool(notices))
        for label in (self.result_status, self.result_notice):
            if label.property('tone') != tone:
                label.setProperty('tone', tone)
                self._refresh_widget_style(label)
        self.export_run_button.setEnabled(bool(result.get('archive')) and self.export_run_button.future is None)
        if self._model_state is not None:
            self.magnet_panel.refresh(self._model_state, status, self._result,
                ioc and vm and bool(self._session) and status.get('session') == self._session
                and not self._stopping and not self._is_running('vm_config') and not self._read_error)
            adjustable = {magnet.element_id for magnet in self.magnet_panel.magnets}
            if adjustable != self._adjustable_names:
                self._adjustable_names = adjustable
                self._filter_devices()
        error = self._read_error or status.get('error') or self._process_failures.get('vm') or self._process_failures.get('softioc')
        self.frame_error.setText(str(error or ''))
        self.frame_error.setVisible(bool(error))
        self.session_hint.setVisible(not error and not result)
        self.session_hint.setText(
            'Start softIOC, then start VM Runtime to calculate beam diagnostics.' if not ioc and not vm else
            'Start VM Runtime to calculate beam diagnostics.' if not vm else
            'Open Beam Source and compute the upstream beam.' if phase == 'Waiting for entrance beam' else
            f'{phase} · Waiting for the first result')
        if error and error != self._last_error:
            self._notify(str(error))
            self.log_toggle.setChecked(True)
        self._last_error = error

    def _prune_finished_processes(self):
        for key, proc in list(self.processes.items()):
            code = proc.poll()
            if code is None:
                continue
            self.processes.pop(key)
            self.process_start_times.pop(key, None)
            self._notify(f'{key} exited (code {code}).')
            if code and not self._stopping:
                self._process_failures[key] = f'Exit code {code}'
                self.log_toggle.setChecked(True)
            if key == 'vm_config':
                self._vm_config_label = None
                self._load_beam_source_fields()

    def _start_process(self, key, label, cmd, cwd, expect_running):
        if self._is_running(key) or self._stopping:
            return None
        self._process_failures.pop(key, None)
        env = dict(os.environ, PYTHONUNBUFFERED='1')
        if key == 'vm':
            self._session = uuid.uuid4().hex
            env['HALF_VM_SESSION'] = self._session
            self._observation = {}
        cmd = [sys.executable if cmd[0] == 'python3' else cmd[0], *cmd[1:]]
        try:
            proc = subprocess.Popen(cmd, cwd=cwd, env=env, start_new_session=True,
                                    stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True,
                                    errors='replace', bufsize=1)
        except OSError as exc:
            self._process_failures[key] = str(exc)
            self._notify(f'Failed to start {label}: {exc}')
            self.log_toggle.setChecked(True)
            return None
        self.processes[key] = proc
        self.process_start_times[key] = time.monotonic()
        messages = self._messages
        def consume():
            with proc.stdout:
                for line in proc.stdout:
                    messages.put(f'{label}: {line.rstrip()}')
        threading.Thread(target=consume, daemon=True).start()
        return proc

    def _stop_subpro(self):
        self.magnet_panel.controller.cancel.set()
        self._stopping = True
        self._stop_deadline = time.monotonic() + 3
        for proc in self.processes.values():
            self._signal_process_group(proc, signal.SIGTERM)

    def closeEvent(self, event):
        self.magnet_panel.controller.cancel.set()
        if self.magnet_panel.busy:
            QTimer.singleShot(100, self.close)
            event.ignore()
            return
        if any(proc.poll() is None for proc in self.processes.values()):
            self._close_pending = True
            if not self._stopping:
                self._stop_subpro()
            event.ignore()
            return
        if not self.magnet_panel.controller.closed:
            self.magnet_panel.controller.close()
        self.process_timer.stop()
        self._executor.shutdown(wait=False, cancel_futures=True)
        self._save_view_preferences()
        event.accept()

    def _handle_shutdown_signal(self, signum, frame):
        self.close()

    def _refresh_dynamic_layouts(self):
        # The workbench uses splitters and persistent layouts, not rebuild-on-resize.
        if hasattr(self, 'tabs'):
            self.beam_source_stack.setFixedHeight(self.beam_source_stack.currentWidget().sizeHint().height())
            self._update_routing_layout()
            self._update_error_action_layout()
            # QMainWindow's explicit minimum otherwise lets its central widget
            # extend below the window when wrapped content needs more space.
            central = self.centralWidget()
            central.layout().activate()
            self.setMinimumHeight(max(680, central.minimumSizeHint().height()))

    def _toggle_theme(self):
        self.current_theme = 'light' if self.current_theme == 'dark' else 'dark'
        self._apply_theme()
        self._draw_curve()
        self._draw_screen()
