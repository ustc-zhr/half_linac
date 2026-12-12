"""Local display preferences, separate from VM inputs and magnet drafts."""
import json
from PyQt5.QtCore import QByteArray, QSettings, Qt

from half_linac.src.virtual_machine.workbench_data import observation_dir


def view_settings(runtime):
    return QSettings(str(observation_dir(runtime.vm.runtime_json) / 'view.ini'), QSettings.IniFormat)


class ViewPreferencesMixin:
    def _restore_view_preferences(self):
        self._view_settings = settings = view_settings(self.runtime)
        theme = settings.value('theme')
        if theme in ('light', 'dark'):
            self.current_theme = theme
        geometry = settings.value('geometry')
        if isinstance(geometry, QByteArray):
            self.restoreGeometry(geometry)
        for name in ('workspace_splitter', 'body_splitter', 'device_splitter'):
            state = settings.value(name)
            if isinstance(state, QByteArray):
                restored = getattr(self, name).restoreState(state)
                if name == 'device_splitter' and restored:
                    self._device_split_adjusted = True
        try:
            sizes = [int(n) for n in settings.value('plot_sizes', [])]
        except (TypeError, ValueError):
            sizes = []
        if len(sizes) == 2 and all(n > 0 for n in sizes):
            self._both_plot_sizes = sizes
            self.main_splitter.setSizes(sizes)
        for name in ('curve_choice', 'emittance_type', 'screen_projection', 'plot_layout'):
            combo = getattr(self, name)
            value = settings.value(name, '')
            index = combo.findText(value) if isinstance(value, str) else -1
            if index >= 0:
                combo.setCurrentIndex(index)
        self.emittance_corrected.setChecked(settings.value('emittance_corrected', False, type=bool))
        # A hidden window has not received its final layout geometry yet. Keep
        # the saved ratio rather than the temporary sizes captured by the toggle.
        if len(sizes) == 2 and all(n > 0 for n in sizes):
            self._both_plot_sizes = sizes
        identity = settings.value('screen_identity')
        self._preferred_screen = None
        if isinstance(identity, (list, tuple)) and len(identity) == 2:
            try:
                self._preferred_screen = (str(identity[0]), int(identity[1]))
            except (ValueError, TypeError):
                pass
        self._restore_projection_pending = True
        expanded = settings.value('beamline_expanded', False, type=bool)
        self.beamline.expand_button.blockSignals(True)
        self.beamline.expand_button.setChecked(expanded)
        self.beamline.expand_button.setText('Compact' if expanded else 'Expand')
        self.beamline.expand_button.blockSignals(False)
        try:
            fraction = float(settings.value('compact_beamline_fraction', .20))
            if 0 < fraction < 1:
                self._compact_beamline_fraction = fraction
        except (TypeError, ValueError):
            pass

        try:
            choices = json.loads(settings.value('stage_choices', '{}'))
            if isinstance(choices, dict):
                self._stage_choices = {key: value for key, value in choices.items()
                                       if key in ('elegant', 'impact_t') and isinstance(value, dict)}
        except (TypeError, ValueError):
            pass
        if self.beamline.stage_tabs and settings.value('display_stage') == 'impact_t':
            # Do not let the initial ELEGANT widgets overwrite its stored choices.
            saved = dict(self._stage_choices)
            self.beamline.stage_tabs.setCurrentIndex(0)
            if 'elegant' in saved:
                self._stage_choices['elegant'] = saved['elegant']

    def _save_view_preferences(self):
        settings = self._view_settings
        self._remember_stage_choices()
        settings.setValue('stage_choices', json.dumps(self._stage_choices))
        settings.setValue('display_stage', self._display_kind)
        settings.setValue('geometry', self.saveGeometry())
        settings.setValue('theme', self.current_theme)
        for name in ('workspace_splitter', 'body_splitter', 'device_splitter'):
            settings.setValue(name, getattr(self, name).saveState())
        sizes = (self.main_splitter.sizes() if self.plot_layout.currentIndex() == 0
                 else getattr(self, '_both_plot_sizes', [570, 430]))
        settings.setValue('plot_sizes', sizes)
        for name in ('curve_choice', 'emittance_type', 'screen_projection', 'plot_layout'):
            settings.setValue(name, getattr(self, name).currentText())
        settings.setValue('emittance_corrected', self.emittance_corrected.isChecked())
        identity = self.screen_choice.currentData(Qt.UserRole + 1) or self._preferred_screen
        if identity:
            settings.setValue('screen_identity', list(identity))
        settings.setValue('beamline_expanded', self.beamline.expand_button.isChecked())
        settings.setValue('compact_beamline_fraction', self._compact_beamline_fraction)
        settings.sync()
        if settings.status() != QSettings.NoError:
            self._append_log('Display preferences could not be saved.')
