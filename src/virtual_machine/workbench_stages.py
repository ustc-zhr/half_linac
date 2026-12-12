"""Stage selection changes display state, never the active machine input."""
from PyQt5.QtCore import Qt
from PyQt5.QtWidgets import QWidget, QGridLayout, QLabel, QVBoxLayout

from half_linac.src.shared.tracking.impact import EXIT_CHOICE
from half_linac.src.virtual_machine.workbench_data import format_number, format_timestamp


SUMMARY_FIELDS = (
    ('particles', 'Macroparticles', ''), ('charge_pc', '|Charge|', 'pC'),
    ('p_ref_mev_c', 'Reference momentum', 'MeV/c'), ('mean_kinetic_mev', 'Mean kinetic energy', 'MeV'),
    ('rms_energy_kev', 'RMS energy spread', 'keV'), ('sigma_x_mm', 'RMS X', 'mm'),
    ('sigma_y_mm', 'RMS Y', 'mm'), ('sigma_t_ps', 'RMS bunch duration', 'ps'),
    ('emit_nx_mm_mrad', 'Normalized εx', 'mm·mrad'), ('emit_ny_mm_mrad', 'Normalized εy', 'mm·mrad'),
)


class StageViewMixin:
    def _build_stage_view(self, curve_layout, results_layout):
        self._display_kind = 'elegant'
        self._stage_choices = {}
        self._stage_views = {}
        self._pending_stage_curve = {}
        self._changing_stage = False
        self._elegant_curve_choices = [self.curve_choice.itemText(i) for i in range(self.curve_choice.count())]
        self.exit_summary = QWidget()
        layout = QVBoxLayout(self.exit_summary)
        layout.setContentsMargins(0, 4, 0, 4)
        self.exit_context = QLabel()
        self.exit_context.setWordWrap(True)
        self.exit_context.setTextFormat(Qt.PlainText)
        self.exit_context.setProperty('role', 'field')
        layout.addWidget(self.exit_context)
        grid = QGridLayout()
        grid.setHorizontalSpacing(8)
        grid.setVerticalSpacing(5)
        self.exit_values = {}
        for row, (key, name, unit) in enumerate(SUMMARY_FIELDS):
            label, value, units = QLabel(name), QLabel('—'), QLabel(unit)
            label.setWordWrap(True)
            units.setProperty('role', 'field')
            value.setAlignment(Qt.AlignRight | Qt.AlignVCenter)
            value.setTextInteractionFlags(Qt.TextSelectableByMouse)
            grid.addWidget(label, row, 0)
            grid.addWidget(value, row, 1)
            grid.addWidget(units, row, 2)
            self.exit_values[key] = value
        layout.addLayout(grid)
        layout.addStretch(1)
        curve_layout.addWidget(self.exit_summary, 1)
        self.exit_summary.hide()
        self.curve_population = QLabel()
        self.curve_population.setWordWrap(True)
        self.curve_population.setProperty('role', 'field')
        curve_layout.addWidget(self.curve_population)
        self.curve_population.hide()
        self.stage_identity = QLabel()
        self.stage_identity.setWordWrap(True)
        self.stage_identity.setTextFormat(Qt.PlainText)
        self.stage_identity.setProperty('role', 'field')
        results_layout.insertWidget(results_layout.indexOf(self.result_metadata) + 1, self.stage_identity)
        self.stage_identity.hide()
        if self.beamline.stage_tabs:
            self.beamline.stage_tabs.currentChanged.connect(self._select_stage)
        self.tabs.currentChanged.connect(self._stage_configuration_tab)

    def _plot_result(self):
        if getattr(self, '_display_kind', 'elegant') == 'elegant':
            return self._result or {}
        frame = self._result or {}
        active = frame.get('input_state', {}).get('tracking_beam')
        if active:
            for stage in frame.get('stage_results', []):
                if stage.get('kind') == 'impact_t' and stage.get('upstream_id') == active.get('id'):
                    entries = active.get('stages', [active])
                    index = stage.get('index', 0)
                    if isinstance(index, int) and 0 <= index < len(entries):
                        checksum = entries[index].get('manifest_sha256')
                        if not checksum or checksum == stage.get('source_manifest_sha256'):
                            return stage
        return dict(curves={}, screens={}, summary={}, error='No IMPACT-T diagnostics for the displayed chain')

    def _remember_stage_choices(self):
        kind = self._display_kind
        self._stage_choices[kind] = dict(curve=self.curve_choice.currentText(),
            projection=self.screen_projection.currentData(),
            screen=self.screen_choice.currentData(Qt.UserRole + 1))
        self._stage_views[kind] = [plot.snapshot_view() for plot in (self.curve_plot, self.screen_plot)]

    def _select_stage(self, index):
        if self._changing_stage:
            return
        kind = 'impact_t' if index == 0 else 'elegant'
        if kind == self._display_kind:
            return
        self._remember_stage_choices()
        self._display_kind = kind
        self._changing_stage = True
        try:
            if kind == 'impact_t':
                self._downstream_tab = self.tabs.currentIndex()
                self.tabs.setCurrentIndex(1)
            else:
                self.tabs.setCurrentIndex(getattr(self, '_downstream_tab', 0))
            self._update_stage_result(restore=True)
        finally:
            self._changing_stage = False
        self.magnet_panel._render()

    def _stage_configuration_tab(self, index):
        if index == 0 and self._display_kind == 'impact_t' and not self._changing_stage:
            self._downstream_tab = 0
            self.beamline.stage_tabs.setCurrentIndex(1)

    def _update_stage_result(self, restore=False):
        frame = self._plot_result()
        choices = (self._elegant_curve_choices if self._display_kind == 'elegant'
                   else list(frame.get('curves', {})) + [EXIT_CHOICE])
        previous = self.curve_choice.currentText()
        saved = self._stage_choices.get(self._display_kind, {}) if restore else {}
        preferred = saved.get('curve', 'Beam Size' if restore else previous)
        if not restore and self._result:
            preferred = self._pending_stage_curve.pop(self._display_kind, preferred)
        self.curve_choice.blockSignals(True)
        self.curve_choice.clear()
        self.curve_choice.addItems(choices)
        index = self.curve_choice.findText(preferred)
        if index < 0:
            if restore and not self._result:
                self._pending_stage_curve[self._display_kind] = preferred
            index = max(0, self.curve_choice.findText('Beam Size'))
        self.curve_choice.setCurrentIndex(index)
        self.curve_choice.blockSignals(False)
        if restore:
            self.screen_choice.blockSignals(True)
            self.screen_choice.clear()
            self.screen_choice.blockSignals(False)
            screen = saved.get('screen')
            self._preferred_screen = tuple(screen) if screen else None
            index = self.screen_projection.findData(saved.get('projection', 'Screen'))
            self.screen_projection.blockSignals(True)
            self.screen_projection.setCurrentIndex(max(0, index))
            self.screen_projection.blockSignals(False)
            for plot, snapshot in zip((self.curve_plot, self.screen_plot),
                                      self._stage_views.get(self._display_kind, [None, None])):
                plot.restore_view(snapshot)
        self._set_result_screens(dict(frame, screens=frame.get('screens', {})))
        self._refresh_stage_identity()
        self._draw_curve()
        self._draw_screen()

    def _refresh_stage_identity(self):
        upstream = self._display_kind == 'impact_t'
        frame = self._plot_result()
        text = frame.get('error', '')
        if upstream and not text:
            prepared = {'cached': 'from cache', 'computed': 'newly computed'}.get(frame.get('preparation'), '')
            text = ' · '.join(filter(None, ('IMPACT-T', 'Upstream ' + frame.get('upstream_id', '')[:8],
                format_timestamp(frame.get('completed_at')) or 'Completion time unavailable', prepared)))
            if frame.get('curve_errors'):
                text += ' · ' + ('Some native curves unavailable' if frame.get('curves') else 'Native curves unavailable')
        self.stage_identity.setText(text if upstream else '')
        self.stage_identity.setToolTip('\n'.join(f'{name}: {reason}' for name, reason in frame.get('curve_errors', {}).items()))
        self.stage_identity.setVisible(upstream)
        handoff = frame.get('handoff', {})
        context = frame.get('error') or (
            f"Phase-gated handoff bunch · Plane {handoff.get('physical_screen_id', '?')}\n"
            f"z = {format_number(handoff.get('native_z_m'))} m from cathode · "
            f"Phase gate {handoff.get('gate_phase_deg', [])}°")
        self.exit_context.setText(context)
        for key, label in self.exit_values.items():
            value = frame.get('summary', {}).get(key)
            label.setText(format_number(value))
            label.setToolTip(repr(value) if value is not None else 'Unavailable')

    def _show_exit_summary(self):
        show = self._display_kind == 'impact_t' and self.curve_choice.currentText() == EXIT_CHOICE
        self.exit_summary.setVisible(show)
        self.curve_plot.setVisible(not show)
        self.curve_population.setVisible(not show and self._display_kind == 'impact_t')
        if show:
            self.emittance_type.hide()
            self.emittance_corrected.hide()
            self.curve_choice.setToolTip('Statistics of the phase-gated bunch handed to ELEGANT.')
        return show
