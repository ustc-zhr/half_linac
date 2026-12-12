"""Offscreen workbench checks; no IOC, Elegant or PV operations."""
import os
import sys
import time
import tempfile
from itertools import count
from dataclasses import replace
import unittest
from concurrent.futures import Future
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

os.environ.setdefault('QT_QPA_PLATFORM', 'offscreen')
os.environ.setdefault('MPLCONFIGDIR', '/tmp/vm-workbench-test-mpl')
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from PyQt5.QtCore import QLibraryInfo, QSettings, Qt
from PyQt5.QtGui import QPalette
from PyQt5.QtWidgets import QApplication, QTreeWidgetItem
from half_linac.src.virtual_machine.common.mainVM import myWindow
from half_linac.src.virtual_machine.workbench_ui import load_observation
from half_linac.src.virtual_machine.workbench_preferences import view_settings
from half_linac.src.virtual_machine.workbench_data import observation_dir, save_observation


class WorkbenchGuiTests(unittest.TestCase):
    def setUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        sequence = count()
        factory = patch('half_linac.src.virtual_machine.workbench_preferences.view_settings',
            side_effect=lambda runtime: QSettings(str(Path(directory.name) / f'{next(sequence)}.ini'), QSettings.IniFormat))
        factory.start()
        self.addCleanup(factory.stop)

    @classmethod
    def setUpClass(cls):
        plugin = Path(QLibraryInfo.location(QLibraryInfo.PluginsPath))/'platforms/libqoffscreen.so'
        if not plugin.is_file():
            raise unittest.SkipTest('Use the half_linac Python environment for Qt offscreen tests')
        cls.app = QApplication.instance() or QApplication([])

    def make_window(self, machine='half'):
        with patch.dict(os.environ, HALF_LINAC_MACHINE_ID=machine, HALF_LINAC_CONTROL_BACKEND='vm'):
            window = myWindow()
        window.show()
        self.app.processEvents()
        window.process_timer.stop()
        self.addCleanup(window.close)
        self.addCleanup(self.app.processEvents)
        return window

    def offline_observations(self, window):
        window._executor.shutdown(wait=True)
        window._executor = Mock()
        window._executor.submit.return_value = Future()
        self.addCleanup(window.processes.clear)

        def refresh(state, version, status, result):
            window._read_future = Future()
            window._read_future.set_result((state, version, status, result))
            window._refresh_process_state()
            self.assertIsNone(window._read_error)
        return refresh

    def test_both_machines_layout_themes_and_handoff(self):
        for machine in ('half', 'irfel'):
            window = self.make_window(machine)
            if machine == 'half':
                mode = window.beam_source_combo.currentData()
                window.beamline.stage_tabs.setCurrentIndex(0)
                self.assertEqual(window.beam_source_combo.currentData(), mode)
                self.assertIn('Plane 264', window.beamline.hint.text())
                window.beamline.stage_tabs.setCurrentIndex(1)
            else:
                self.assertIsNone(window.beamline.stage_tabs)
            window.resize(1366, 768)
            self.app.processEvents()
            self.assertEqual((window.width(), window.height()), (1366, 768))
            self.assertEqual([window.tabs.tabText(i) for i in range(4)],
                             ['Devices', 'Beam Source', 'Lattice', 'Errors'])
            for index in range(4):
                window.tabs.setCurrentIndex(index)
                self.app.processEvents()
            for theme in ('light', 'dark'):
                window.current_theme = theme
                window._apply_theme()
                window._draw_curve()
                window._draw_screen()
            with patch.object(window, '_beam_source_is_segment_handoff', return_value=True):
                window._refresh_beam_source_availability()
                self.assertFalse(window.apply_beam_source_button.isEnabled())
            window.log_toggle.setChecked(True)
            self.assertFalse(window.textEdit.isHidden())
            window.close()

    def test_device_sidebar_uses_theme_on_first_show(self):
        from half_linac.src.virtual_machine.workbench_style import palette_for

        for theme in ('dark', 'light'):
            with self.subTest(theme=theme), patch(
                    'half_linac.src.virtual_machine.common.mainVM.resolve_initial_theme',
                    return_value=theme):
                window = self.make_window()
                self.offline_observations(window)
                window.devices.clear()
                for name in ('XC03', 'YC03'):
                    window.devices.addTopLevelItem(QTreeWidgetItem([name, 'KICK', '0.250']))
                self.app.processEvents()

                # Inspect the first paint, without reapplying the theme: widgets
                # reparented from the generated UI can retain its legacy style.
                colors = palette_for({}, theme == 'dark')
                image = window.devices.viewport().grab().toImage()
                for row, key in enumerate(('input_bg', 'frame_bg')):
                    rect = window.devices.visualItemRect(window.devices.topLevelItem(row))
                    self.assertGreaterEqual(rect.height(), 27)
                    self.assertEqual(image.pixelColor(10, rect.bottom() - 2).name(), colors[key])
                self.assertEqual(window.devices.palette().color(QPalette.Text).name(), colors['window_fg'])
                self.assertGreaterEqual(window.device_search.height(), 30)
                window.close()

    def test_tracking_controls_draft_manual_submit_and_cancel(self):
        from half_linac.src.shared.runtime_state import read_runtime_state, write_runtime_state
        from half_linac.src.virtual_machine.beam_source import bootstrap_runtime_state
        from half_linac.src.virtual_machine.tracking.panel import TrackingPanel

        window = self.make_window()
        window.beam_source_combo.setCurrentIndex(window.beam_source_combo.findData("tracking"))
        self.assertEqual(window.apply_beam_source_button.text(), "Compute upstream")
        self.assertIs(window.beam_source_stack.currentWidget(), window.tracking_panel)
        self.assertFalse(window.reference_edit.isVisible())
        self.assertFalse(window.beam_source_group.isAncestorOf(window.apply_beam_source_button))
        with tempfile.TemporaryDirectory() as tmp:
            live = Path(tmp) / "runtime.json"
            runtime = replace(window.runtime, vm=replace(window.runtime.vm, runtime_json=live))
            state = bootstrap_runtime_state(runtime)
            write_runtime_state(live, state)
            panel = TrackingPanel(runtime)
            self.addCleanup(panel.close)
            self.assertTrue(panel.edits['0', 'gun_kv'].isHidden())
            self.assertTrue(panel.resources_toggle.isChecked())
            panel.edits["0", "benchmark"].setText(tmp)
            panel.edits["0", "library"].setText(tmp)
            count = panel.edits["0", "macroparticles"]
            self.assertEqual(count.text(), "40000")
            self.assertTrue(count.isEnabled())
            self.assertEqual(count.parentWidget().title(), "Numerical settings")
            count.setText("5000")
            token = panel.submit_job()
            pending = read_runtime_state(live)["tracking_request"]["settings"]["0"]
            self.assertEqual(pending["macroparticles"], "5000")
            self.assertNotIn("gun_kv", pending)
            panel.refresh(read_runtime_state(live))
            panel.cancel_job()
            panel.overrides["0"].setChecked(True)
            self.assertFalse(panel.edits['0', 'gun_kv'].isHidden())
            panel.edits["0", "gun_kv"].setText("120")
            panel.save_draft()
            self.assertNotIn("tracking_request", read_runtime_state(live))
            token = panel.submit_job()
            frozen = read_runtime_state(live)
            self.assertEqual(frozen["tracking_request"]["settings"]["0"]["gun_kv"], "120")
            self.assertEqual(frozen["tracking_request"]["settings"]["0"]["macroparticles"], "5000")
            self.assertFalse(panel.refresh(frozen))
            self.assertIn(token[:8], panel.pending.text())
            panel.cancel_job()
            self.assertTrue(panel.refresh(read_runtime_state(live)))
            restored = TrackingPanel(runtime)
            self.addCleanup(restored.close)
            self.assertEqual(restored.edits["0", "gun_kv"].text(), "120")
            self.assertEqual(restored.edits["0", "macroparticles"].text(), "5000")
            restored.overrides["0"].setChecked(False)
            self.assertNotIn("gun_kv", restored.settings()["0"])
            self.assertEqual(restored.settings()["0"]["macroparticles"], "5000")
            restored.edits["0", "macroparticles"].setText("3.5")
            with self.assertRaisesRegex(ValueError, 'macroparticles must be an integer'):
                restored.submit_job()
            self.assertNotIn("tracking_request", read_runtime_state(live))
            self.assertTrue(restored.edits['0', 'gun_kv'].isHidden())
        other = self.make_window("irfel")
        self.assertEqual(other.beam_source_combo.findData("tracking"), -1)

    def test_upstream_status_updates_while_other_source_is_selected(self):
        window = self.make_window()
        panel = window.tracking_panel
        window._model_state = {'control': {}, 'tracking_beam': {'id': 'active1234', 'settings': {}},
                               'tracking_request': {'id': 'pending5678', 'settings': {'0': {'gun_kv': '80'}}}}
        window.tabs.setCurrentIndex(0)
        window._refresh_beam_source_availability()
        self.app.processEvents()
        self.assertIn('active12', panel.active.text())
        self.assertIn('IMPACT-T → ELEGANT', panel.active.text())
        self.assertNotIn('RMS', panel.active.text())   # Earlier active records have no handoff summary.
        self.assertIn('pending5', panel.pending.text())
        self.assertIn('Gun 80 kV', panel.pending.text())
        self.assertTrue(panel.active.isVisible())
        self.assertEqual(panel.source_label.text(), 'Configured source')
        self.assertTrue(panel.cancel.isHidden())
        window.processes['vm'] = Mock(poll=Mock(return_value=None))
        self.addCleanup(window.processes.clear)
        window._session = 'live'
        window._observation = {'session': 'live'}
        window._result = {'session': 'live', 'input_state': window._model_state}
        window._refresh_beam_source_availability()
        self.assertEqual(panel.source_label.text(), 'Active beam')
        self.assertTrue(panel.cancel.isEnabled())

        window._model_state['tracking_beam']['stages'] = [{
            'kind': 'impact_t', 'preparation': 'cached',
            'handoff': {'boundary': 'ELEGANT_ENTRANCE', 'p_ref_mev_c': 112.2,
                        'charge_magnitude_pc': 400., 'sigma_x_mm': 2.75, 'sigma_y_mm': 3.,
                        'macroparticles': 30000},
        }]
        window._refresh_beam_source_availability()
        self.assertIn('ELEGANT_ENTRANCE (from cache)', panel.active.text())
        self.assertIn('RMS x/y 2.75 / 3 mm', panel.active.text())
        self.assertIn('30,000', panel.active.toolTip())
        self.assertNotIn('ELEGANT_ENTRANCE', panel.pending.text())
        window.resize(1366, 768)
        for theme in ('dark', 'light'):
            window.current_theme = theme
            window._apply_theme()
            self.app.processEvents()
            self.assertGreaterEqual(panel.active.height(), panel.active.heightForWidth(panel.active.width()))

        panel.refresh({'control': {'sdds_beam': {}}})
        self.assertEqual(panel.active.text(), 'SDDS beam → ELEGANT')
        self.assertEqual(panel.active.toolTip(), '')

    def test_compact_layout_and_waiting_plots(self):
        for machine in ('half', 'irfel'):
            w = self.make_window(machine)
            for width, height in ((1366, 768), (1920, 1080)):
                w.resize(width, height)
                for theme in ('light', 'dark'):
                    w.current_theme = theme
                    w._apply_theme()
                    self.app.processEvents()
                    compact, lower = w.body_splitter.sizes()
                    self.assertLess(compact / (compact + lower), .27)
                    for plot in (w.curve_plot, w.screen_plot):
                        self.assertTrue(plot.canvas.isHidden() and plot.toolbar.isHidden())
                        self.assertEqual(plot.placeholder.text(), 'Waiting for first simulation')
                    w.beamline.expand_button.click()
                    self.assertGreater(w.body_splitter.sizes()[0], compact)
                    w.beamline.expand_button.click()
                    self.assertAlmostEqual(w.body_splitter.sizes()[0], compact, delta=2)
                    self.assertTrue(w.magnet_panel.baseline_bar.isHidden())
            w.close()

    def test_parameter_selection_scalar_baseline_and_emittance_modes(self):
        window = self.make_window()
        scalar = dict(s=[0, 1], x=[5, 10], unit='MeV', labels=['Kinetic Energy'])
        transverse = dict(s=[0, 1], x=[1, 2], y=[2, 3], unit='mm·mrad')
        window._result = dict(curves={'Kinetic Energy': scalar,
            'Geometric Emittance (corrected)': transverse})
        with patch.object(window.magnet_panel, 'baseline_curve', return_value=scalar):
            window.curve_choice.setCurrentText('Kinetic Energy')
            self.assertEqual(len(window.curve_plot.ax.lines), 2)
            self.assertTrue(window.emittance_type.isHidden())
            self.assertIn('MeV', window.curve_plot.ax.get_ylabel())
        window.curve_choice.setCurrentText('Emittance')
        self.assertFalse(window.emittance_type.isHidden())
        window.emittance_type.setCurrentText('Geometric')
        window.emittance_corrected.setChecked(True)
        self.assertEqual(len(window.curve_plot.ax.lines), 2)
        self.assertIn('Geometric Emittance (corrected)', window.curve_plot.ax.get_ylabel())
        window.curve_choice.setCurrentText('Transmission')
        self.assertIn('Unavailable', window.curve_plot.placeholder.text())
        self.assertTrue(window.curve_plot.canvas.isHidden())

    def test_curve_zoom_survives_refresh_theme_and_baseline_home_fits_latest_data(self):
        w = self.make_window()
        self.offline_observations(w)
        w._result = dict(curves={'Orbit': dict(s=[0, 1], x=[0, 1], y=[0, 2], unit='mm'),
                                'Twiss': dict(s=[0, 1], x=[10, 20], y=[20, 30], unit='m')})
        w.curve_choice.setCurrentText('Orbit')
        w._draw_curve()
        ax = w.curve_plot.ax
        ax.set_xlim(.2, .6)
        ax.set_ylim(.1, .8)
        view = (ax.get_xlim(), ax.get_ylim())
        w._result['curves']['Orbit'].update(s=[0, 2], x=[0, 3], y=[0, 4])
        w._draw_curve()
        self.assertEqual((ax.get_xlim(), ax.get_ylim()), view)
        w._toggle_theme()
        self.assertEqual((ax.get_xlim(), ax.get_ylim()), view)
        baseline = dict(s=[0, 4], x=[0, 100], y=[0, 200], unit='mm')
        with patch.object(w.magnet_panel, 'baseline_curve', return_value=baseline):
            w._draw_curve()
            self.assertEqual((ax.get_xlim(), ax.get_ylim()), view)
            w.curve_plot.toolbar.home()
            self.assertGreaterEqual(ax.get_xlim()[1], 4)
            self.assertGreaterEqual(ax.get_ylim()[1], 200)
        w._draw_curve()
        self.assertLess(ax.get_ylim()[1], 10)
        w.curve_choice.setCurrentText('Twiss')
        self.assertGreaterEqual(ax.get_ylim()[1], 30)
        self.assertNotEqual(ax.get_xlim(), view[0])

    def test_screen_zoom_tracks_identity_and_resets_for_projection_or_location(self):
        w = self.make_window()
        self.offline_observations(w)
        w._result = dict(curves={}, screens={
            '3': dict(name='A', s=1, image=[[1]], extent=[-1, 1, -1, 1],
                      projections={'X phase space': dict(image=[[1]], extent=[-3, 3, -4, 4], axes=['x (mm)', "x′ (mrad)"])}),
            '7': dict(name='B', s=2, image=[[1]], extent=[-5, 5, -5, 5])})
        w._set_result_screens(w._result)
        w._draw_screen()
        ax = w.screen_plot.ax
        ax.set_xlim(-.2, .3)
        ax.set_ylim(-.4, .5)
        view = (ax.get_xlim(), ax.get_ylim())
        w._result['screens']['3']['extent'] = [-2, 2, -2, 2]
        w._draw_screen()
        self.assertEqual((ax.get_xlim(), ax.get_ylim()), view)
        w.screen_plot.toolbar.home()
        self.assertEqual(ax.get_xlim(), (-2, 2))
        w.screen_projection.setCurrentText('X phase space')
        self.assertEqual(ax.get_ylim(), (-4, 4))
        w.screen_projection.setCurrentIndex(0)
        w.screen_choice.setCurrentIndex(1)
        self.assertEqual(ax.get_xlim(), (-5, 5))

    def test_plot_focus_preserves_screen_and_handles_missing_widths(self):
        w = self.make_window()
        w.resize(1366, 768)
        w._result = dict(curves={}, screens={
            '3': dict(name='PRF08', s=2, image=[[0]], extent=[-1, 1, -1, 1],
                      cx=0, cy=0, sx=0, sy=.25)})
        w._set_result_screens(w._result)
        w._draw_screen()
        self.app.processEvents()
        self.assertEqual(w.screen_widths['sx'].text(), '0')
        self.assertEqual(w.screen_widths['sy'].text(), '0.25')
        self.assertTrue(w.screen_readouts.isVisible())
        widths = w.main_splitter.sizes()
        for index in (1, 2, 0):
            w.plot_layout.setCurrentIndex(index)
            self.app.processEvents()
            self.assertEqual(w.curve_page.isHidden(), index == 2)
            self.assertEqual(w.screen_page.isHidden(), index == 1)
            self.assertEqual(w.screen_choice.currentData(), '3')
            self.assertEqual(w.screen_projection.currentData(), 'Screen')
            self.assertTrue(w.tabs.isVisible())
        for actual, previous in zip(w.main_splitter.sizes(), widths):
            self.assertAlmostEqual(actual, previous, delta=2)
        w._result['screens']['3']['projections'] = {'Time–energy': dict(
            image=[[1]], extent=[-2, 2, -1, 1], axes=['t (ps)', 'ΔE (MeV)'])}
        w.screen_projection.setCurrentText('Time–energy')
        self.assertEqual(w.screen_plot.ax.get_xlabel(), 't (ps)')
        self.assertEqual(w.screen_plot.ax.get_ylabel(), 'ΔE (MeV)')
        self.assertTrue(w.screen_statistics_note.isVisible())
        self.assertIn('X–Y screen statistics', w.screen_statistics_note.text())
        self.assertEqual(w.screen_widths['sy'].text(), '0.25')
        w.screen_projection.setCurrentText('Y profile')
        self.assertIn('No saved Y profile', w.screen_plot.placeholder.text())
        self.assertTrue(w.screen_statistics_note.isVisible())
        from matplotlib.colors import to_rgba
        w._result['screens']['3']['beam_profiles'] = {
            plane: dict(bin_edges_mm=[-1, 0, 1], counts=[1, 2], status='fit_failed', error='Too few particles')
            for plane in ('x', 'y')}
        for projection, color in (('X profile', '#45bfa9'), ('Y profile', '#609fea')):
            w.screen_projection.setCurrentText(projection)
            self.assertEqual(w.screen_plot.ax.patches[0].get_edgecolor(), to_rgba(color))
        w.screen_projection.setCurrentIndex(0)
        self.assertTrue(w.screen_statistics_note.isHidden())

        w._result['screens']['3']['sy'] = float('nan')
        w._draw_screen()
        self.assertEqual(w.screen_widths['sx'].text(), '0')
        self.assertEqual(w.screen_widths['sy'].text(), '—')
        self.assertIn('RMS unavailable: Y', w.screen_metrics.text())
        w._result['screens']['3'] = dict(name='PRF08', s=2, error='Disabled')
        w._draw_screen()
        self.assertTrue(w.screen_readouts.isHidden())
        self.assertTrue(w.screen_plot.canvas.isHidden())
        self.assertEqual(w.screen_widths['sx'].text(), '—')
        self.assertTrue(w.screen_statistics_note.isHidden())

    def test_display_preferences_reopen_and_missing_diagnostic_fallback(self):
        window = self.make_window()
        self.offline_observations(window)
        settings = window._view_settings
        window.resize(1366, 768)
        window.current_theme = 'dark'
        window.emittance_type.setCurrentText('Geometric')
        window.emittance_corrected.setChecked(True)
        window.workspace_splitter.setSizes([410, 900])
        window.device_splitter.setSizes([180, 280])
        window.main_splitter.setSizes([460, 360])
        window._result = dict(curves={}, screens={
            '3': dict(name='PRF08', s=2, image=[[1]], extent=[-1, 1, -1, 1]),
            '7': dict(name='PRF09', s=3, image=[[1]], extent=[-1, 1, -1, 1])})
        window._set_result_screens(window._result)
        window.screen_choice.setCurrentIndex(1)
        window.screen_projection.setCurrentText('Time–energy')
        self.app.processEvents()
        widths = window.main_splitter.sizes()
        sidebar = window.workspace_splitter.sizes()[0]
        inspector = window.device_splitter.sizes()
        window.plot_layout.setCurrentIndex(2)
        window.close()
        with patch('half_linac.src.virtual_machine.workbench_preferences.view_settings', return_value=settings):
            restored = self.make_window()
        self.offline_observations(restored)
        self.assertEqual(restored.current_theme, 'dark')
        self.assertEqual(restored.emittance_type.currentText(), 'Geometric')
        self.assertTrue(restored.emittance_corrected.isChecked())
        self.assertEqual((restored.width(), restored.height()), (1366, 768))
        self.assertEqual(restored.plot_layout.currentIndex(), 2)
        self.assertAlmostEqual(restored.workspace_splitter.sizes()[0], sidebar, delta=3)
        restored._result = dict(curves={}, screens={
            '13': window._result['screens']['3'], '17': window._result['screens']['7']})
        restored._set_result_screens(restored._result)
        self.assertEqual(restored.screen_choice.currentData(), '17')
        self.assertEqual(restored.screen_projection.currentData(), 'Screen')
        restored.plot_layout.setCurrentIndex(0)
        self.app.processEvents()
        for actual, expected in zip(restored.main_splitter.sizes(), widths):
            self.assertAlmostEqual(actual, expected, delta=3)
        self.assertTrue(restored._device_split_adjusted)
        self.assertAlmostEqual(restored.device_splitter.sizes()[0] / sum(restored.device_splitter.sizes()),
                               inspector[0] / sum(inspector), delta=.02)
        restored._set_result_screens(dict(screens={'9': dict(name='NEW', s=1, image=[[1]])}))
        self.assertEqual(restored.screen_choice.currentData(), '9')
        self.assertFalse(restored.magnet_panel.drafts)

    def test_view_settings_are_separate_for_machine_runtime_directories(self):
        with tempfile.TemporaryDirectory() as tmp:
            def runtime(machine):
                return SimpleNamespace(vm=SimpleNamespace(runtime_json=Path(tmp) / machine / 'runtime.json'))
            half = view_settings(runtime('half'))
            half.setValue('theme', 'dark')
            half.sync()
            irfel = view_settings(runtime('irfel'))
            self.assertIsNone(irfel.value('theme'))
            self.assertEqual(view_settings(runtime('half')).value('theme'), 'dark')

    def test_result_freshness_selection_and_publication_warning(self):
        window = self.make_window()
        window._executor.shutdown(wait=True)
        window._executor = Mock()
        window._executor.submit.return_value = Future()
        state = dict(lattice={'Q': dict(TYPE='QUAD', L='1')}, usedline=['Q', 'Q'])
        result = dict(session='new', calculation=1, input_version='a', curves={},
                      screens={'0': dict(name='Disabled', s=0, error='WATCH is disabled'),
                               '1': dict(name='W', s=2, image=[[1]], extent=[0,1,0,1],
                                         cx=.5, cy=.5, sx=.1, sy=.1)})
        status = dict(session='new', calculation=1, phase='Ready', result_version='a', publication={'bpm': False})
        window._session = 'new'
        window.processes['vm'] = Mock(poll=Mock(return_value=None))
        def refresh(version='a', current_status=status):
            future = Future()
            future.set_result((state, version, current_status, result))
            window._read_future = future
            window._refresh_process_state()
        refresh()
        self.assertIn('Latest Result', window.result_status.text())
        self.assertIn('Publication incomplete', window.result_notice.text())
        self.assertEqual(window.screen_choice.currentData(), '1')
        window.screen_choice.setCurrentIndex(0)
        selection = window.screen_choice.currentData()
        window.devices.setCurrentItem(window.devices.topLevelItem(1))
        self.assertEqual(window._selected_index, 1)
        self.assertEqual(window.screen_choice.currentData(), selection)
        result = dict(result, calculation=2)
        refresh('b')
        self.assertEqual(window.screen_choice.currentData(), selection)
        self.assertIn('Out of Date', window.result_notice.text())
        refresh('a', dict(status, session='old'))
        self.assertNotIn('Latest Result', window.result_status.text())
        refresh('a', dict(status, phase='Failed', error='Elegant failed'))
        self.assertIn('Last Successful Result', window.result_status.text())
        self.assertTrue(window.log_toggle.isChecked())
        window.processes.clear()

    def test_filter_adjust_qt02_and_keep_screen_across_lattice_changes(self):
        from half_linac.src.virtual_machine.beam_source import bootstrap_runtime_state
        from half_linac.src.virtual_machine.workbench_data import input_version, occurrences

        window = self.make_window()
        refresh = self.offline_observations(window)
        state = bootstrap_runtime_state(window.runtime)
        state['usedline'] = ['W00', 'QT02', 'L2', 'L2', 'PRF08', 'PRF08']
        def frame(number):
            elements = occurrences(state)
            screens = {str(e['index']): dict(name=e['name'], s=e['s'], image=[[0]],
                                               extent=[-1, 1, -1, 1], sx=0, sy=0, cx=0, cy=0)
                       for e in elements if e['kind'] == 'WATCH'}
            return dict(session='offline', calculation=number, input_version=input_version(state),
                        elements=elements, curves={}, screens=screens)

        refresh(state, input_version(state), {}, frame(1))
        self.assertEqual(window.device_scope.currentText(), 'Adjustable')
        self.assertFalse(window.devices.topLevelItem(1).isHidden())
        self.assertTrue(window.devices.topLevelItem(4).isHidden())
        window.device_scope.setCurrentText('Diagnostics')
        window.device_search.setText('prf08')
        self.assertTrue(window.devices.topLevelItem(1).isHidden())
        self.assertFalse(window.devices.topLevelItem(4).isHidden())
        self.assertEqual(window.device_count.text(), '2 shown / 6 lattice elements')
        window.screen_choice.setCurrentIndex(window.screen_choice.findText('PRF08 #2'))
        window._beamline_select(1)
        self.assertEqual(window.magnet_panel.selected.element_id, 'QT02')
        self.assertEqual(window.curve_choice.currentText(), 'Twiss')
        self.assertEqual(window.screen_choice.currentText(), 'PRF08 #2')
        self.assertEqual(window.screen_projection.currentText(), 'X–Y')
        self.assertFalse(window.screen_plot.canvas.isHidden())
        self.assertIn('X 0 · Y 0', window.screen_metrics.text())
        window.beamline.zoom_selection()
        limits = window.beamline.ax.get_xlim()
        state['lattice']['QT02']['K1'] = '1.1'
        refresh(state, input_version(state), {}, frame(2))
        self.assertEqual(window._selected_index, 1)
        self.assertEqual(window.beamline.ax.get_xlim(), limits)
        self.assertEqual(window.screen_choice.currentData(), '5')
        window.device_scope.setCurrentText('Diagnostics')
        self.assertIsNone(window.magnet_panel.selected)
        window._beamline_select(3)
        self.assertEqual(window.device_scope.currentText(), 'All elements')
        self.assertEqual(window._selected_index, 3)
        self.assertEqual(window.devices.currentItem().text(0), 'L2')

        window.screen_projection.setCurrentText('Time–energy')
        state['usedline'].insert(0, 'QT02')
        refresh(state, input_version(state), {}, frame(3))
        self.assertEqual(window.screen_choice.currentText(), 'PRF08 #2')
        self.assertEqual(window.screen_choice.currentData(), '6')
        self.assertEqual(window.screen_projection.currentText(), 'Time–energy')
        self.assertTrue(window.screen_plot.canvas.isHidden())
        self.assertIn('No projection output', window.screen_plot.placeholder.text())
        state['usedline'].pop()
        replacement = frame(4)
        replacement['screens']['1'] = dict(name='W00', s=0, error='Disabled')
        refresh(state, input_version(state), {}, replacement)
        self.assertEqual(window.screen_choice.currentText(), 'PRF08')
        self.assertEqual(window.screen_projection.currentText(), 'Time–energy')

    def test_staged_job_and_archived_frame_have_independent_identities(self):
        window = self.make_window()
        refresh = self.offline_observations(window)
        # This scenario starts from a generated source, regardless of the machine default.
        window.beam_source_combo.setCurrentIndex(window.beam_source_combo.findData('bunched_beam'))
        state = dict(lattice={}, usedline=[], control={'bunched_beam': {}})
        old = dict(session='previous', calculation=4, input_version='old', curves={}, screens={},
                   completed_at='2026-12-01T19:00:00Z', input_state={'control': {'sdds_beam': {}}})
        refresh(state, 'a', {}, old)
        self.assertIn('Last Successful Result', window.result_status.text())
        self.assertIn('2026-12-02 03:00:00 BJT', window.result_metadata.text())
        self.assertIn('SDDS beam', window.result_metadata.text())
        self.assertEqual(window.tracking_panel.source_label.text(), 'Configured source')
        self.assertIn('Generated bunch', window.tracking_panel.active.text())
        self.assertTrue(window.magnet_panel.baseline_bar.isHidden())

        window._session = 'live'
        window.processes['vm'] = Mock(poll=Mock(return_value=None))
        status = dict(session='live', calculation=1, phase='Ready', result_version='a')
        first = dict(old, session='live', calculation=1, input_version='a', input_state=state)
        candidate = dict(id='candidate123', settings={})
        refresh(dict(state, tracking_request=candidate), 'a', status, first)
        self.assertEqual(window.result_status.text(), 'Latest Result')
        self.assertIn('Upstream job candidat pending', window.result_notice.text())
        self.assertIn('Displayed beam: Generated bunch', window.result_metadata.text())
        panel = window.tracking_panel
        self.assertIn('Generated bunch', panel.active.text())
        self.assertIn('candidat', panel.pending.text())
        for phase in ('Failed', 'Cancelled'):
            with patch('half_linac.src.virtual_machine.tracking.panel._read',
                       return_value=dict(id=candidate['id'], phase=phase, message='Upstream ended')):
                refresh(state, 'a', status, first)
                self.assertIn(phase, panel.pending.text())
                self.assertIn('Generated bunch', panel.active.text())
                self.assertIn('Run 1', window.result_metadata.text())
                self.assertTrue(panel.cancel.isHidden())

        active = dict(state, tracking_beam=candidate)
        second = dict(first, calculation=2, input_version='b', input_state=active,
                      stages=[{'name': 'impact_t'}, {'name': 'elegant'}], publication={'screens': True})
        refresh(active, 'b', dict(status, phase='Calculating'), first)
        self.assertIn('Generated bunch', panel.active.text())
        refresh(active, 'b', dict(status, calculation=2, result_version='b'), second)
        self.assertIn('candidat', panel.active.text())
        self.assertTrue(panel.pending.isHidden())
        self.assertIn('Latest Result', window.result_status.text())
        self.assertIn('IMPACT-T → ELEGANT · candidat', window.result_metadata.text())
        self.assertNotIn('Publication incomplete', window.result_notice.text())
        self.assertTrue(window.result_notice.isHidden())

    def test_refresh_does_not_reenable_an_export_in_progress(self):
        window = self.make_window()
        refresh = self.offline_observations(window)
        state = dict(lattice={}, usedline=[], control={})
        result = dict(session='old', calculation=1, curves={}, screens={}, archive='/tmp/saved-run')
        refresh(state, 'a', {}, result)
        button = window.export_run_button
        self.assertTrue(button.isEnabled())
        button.future = Future()
        refresh(state, 'a', {}, result)
        self.assertFalse(button.isEnabled())
        button.future.set_result('/tmp/export.zip')
        refresh(state, 'a', {}, result)
        self.assertFalse(button.isEnabled())
        button.future = None
        refresh(state, 'a', {}, result)
        self.assertTrue(button.isEnabled())

    def test_process_start_failure_exit_and_stop_timeout(self):
        window = self.make_window()
        with patch('half_linac.src.virtual_machine.workbench_ui.subprocess.Popen', side_effect=OSError('missing executable')):
            self.assertIsNone(window._start_process('vm', 'VM', ['missing'], '/tmp', True))
            self.assertTrue(window.log_toggle.isChecked())
        proc = window._start_process('vm', 'Test child', [sys.executable, '-c', 'print("child output")'], '/tmp', True)
        deadline = time.monotonic() + 3
        while proc.poll() is None and time.monotonic() < deadline:
            self.app.processEvents()
            time.sleep(.01)
        window._refresh_process_state()
        self.assertNotIn('vm', window.processes)
        stubborn = Mock(poll=Mock(return_value=None))
        window.processes['vm'] = stubborn
        with patch.object(window, '_signal_process_group') as send:
            window._stop_subpro()
            self.assertTrue(window._stopping)
            window._stop_deadline = 0
            window._refresh_process_state()
            self.assertEqual(send.call_count, 2)
        window.processes.clear()

    def test_reopen_verified_history_and_recover_previous_complete_run(self):
        import hashlib
        with tempfile.TemporaryDirectory() as temp:
            runtime = Path(temp) / 'runtime.json'
            save_observation(runtime, dict(lattice={}, usedline=[]))
            workbench = observation_dir(runtime)
            save_observation(workbench / 'status.json', dict(session='new', phase='Starting'))
            for index in (1, 2):
                archive = workbench / 'runs' / str(index)
                result = dict(archive=str(archive), session='previous', calculation=index, input_version=str(index),
                              input_state={'control': {'sdds_beam': {}}}, curves={}, screens={})
                save_observation(archive / 'result.json', result)
                checksum = hashlib.sha256((archive / 'result.json').read_bytes()).hexdigest()
                save_observation(archive / 'manifest.json', {
                    'status': 'complete', 'input_version': str(index), 'finished_at': f'2026-12-0{index}T19:00:00Z',
                    'publication': {'screens': index == 1}, 'artifacts': {'result.json': checksum},
                })
            save_observation(workbench / 'result.json', result)
            history = load_observation(runtime)[3]
            self.assertEqual(history['session'], 'previous')
            self.assertEqual(history['completed_at'], '2026-12-02T19:00:00Z')
            self.assertFalse(history['publication']['screens'])
            (workbench / 'result.json').unlink()
            self.assertEqual(load_observation(runtime)[3], history)
            (archive / 'result.json').write_text('{}')
            self.assertEqual(load_observation(runtime)[3]['calculation'], 1)

    def test_result_and_status_must_match(self):
        with tempfile.TemporaryDirectory() as temp:
            runtime = Path(temp)/'runtime.json'
            save_observation(runtime, dict(lattice={}, usedline=[]))
            directory = observation_dir(runtime)
            save_observation(directory/'status.json', dict(session='new', result='result.json',
                             result_version='a', calculation=1))
            save_observation(directory/'result.json', dict(session='old', input_version='a', calculation=1))
            self.assertIsNone(load_observation(runtime)[3])


if __name__ == '__main__':
    unittest.main()
