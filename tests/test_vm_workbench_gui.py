"""Offscreen workbench checks; no IOC, Elegant or PV operations."""
import os
import sys
import time
import tempfile
from dataclasses import replace
import unittest
from concurrent.futures import Future
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

os.environ.setdefault('QT_QPA_PLATFORM', 'offscreen')
os.environ.setdefault('MPLCONFIGDIR', '/tmp/vm-workbench-test-mpl')
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from PyQt5.QtCore import QLibraryInfo
from PyQt5.QtWidgets import QApplication
from half_linac.src.virtual_machine.common.mainVM import myWindow
from half_linac.src.virtual_machine.workbench_ui import load_observation
from half_linac.src.virtual_machine.workbench_data import observation_dir, save_observation


class WorkbenchGuiTests(unittest.TestCase):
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

    def test_both_machines_layout_themes_and_handoff(self):
        for machine in ('half', 'irfel'):
            window = self.make_window(machine)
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
            panel.overrides["0"].setChecked(True)
            self.assertFalse(panel.edits['0', 'gun_kv'].isHidden())
            panel.edits["0", "gun_kv"].setText("120")
            panel.save_draft()
            self.assertNotIn("tracking_request", read_runtime_state(live))
            token = panel.submit_job()
            frozen = read_runtime_state(live)
            self.assertEqual(frozen["tracking_request"]["settings"]["0"]["gun_kv"], "120")
            self.assertFalse(panel.refresh(frozen))
            self.assertIn(token[:8], panel.pending.text())
            panel.cancel_job()
            self.assertTrue(panel.refresh(read_runtime_state(live)))
            restored = TrackingPanel(runtime)
            self.addCleanup(restored.close)
            self.assertEqual(restored.edits["0", "gun_kv"].text(), "120")
            restored.overrides["0"].setChecked(False)
            self.assertNotIn("gun_kv", restored.settings()["0"])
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
        self.assertIn('Publication incomplete', window.result_status.text())
        self.assertEqual(window.screen_choice.currentData(), '1')
        window.screen_choice.setCurrentIndex(0)
        selection = window.screen_choice.currentData()
        window.devices.setCurrentItem(window.devices.topLevelItem(1))
        self.assertEqual(window._selected_index, 1)
        self.assertEqual(window.screen_choice.currentData(), selection)
        result = dict(result, calculation=2)
        refresh('b')
        self.assertEqual(window.screen_choice.currentData(), selection)
        self.assertIn('Out of Date', window.result_status.text())
        refresh('a', dict(status, session='old'))
        self.assertNotIn('Latest Result', window.result_status.text())
        refresh('a', dict(status, phase='Failed', error='Elegant failed'))
        self.assertIn('Last Successful Result', window.result_status.text())
        self.assertTrue(window.log_toggle.isChecked())
        window.processes.clear()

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
