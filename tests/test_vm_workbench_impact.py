"""Stage-specific diagnostics in the existing VM workbench, offscreen."""
from copy import deepcopy
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import test_vm_workbench_gui as helpers
from PyQt5.QtCore import QSettings


class ImpactWorkbenchTests(unittest.TestCase):
    setUpClass = classmethod(helpers.WorkbenchGuiTests.setUpClass.__func__)
    setUp = helpers.WorkbenchGuiTests.setUp
    make_window = helpers.WorkbenchGuiTests.make_window
    offline_observations = helpers.WorkbenchGuiTests.offline_observations

    def frame(self):
        screen = dict(name='Plane 264', s=9.2994809, image=[[1, 2], [3, 4]], extent=[-2, 2, -2, 2],
            sx=1., sy=1., cx=0., cy=0., projections={
                'X phase space': dict(image=[[1, 2], [3, 4]], extent=[-2, 2, -3, 3],
                                      axes=['x (mm)', 'x′ (mrad)'])})
        stage = dict(kind='impact_t', upstream_id='old-chain', source_manifest_sha256='sealed',
            index=0, preparation='cached', completed_at='2026-12-01T00:00:00Z', curves={},
            screens={'plane-264': screen}, summary={'particles': 10, 'charge_pc': 2.},
            handoff=dict(physical_screen_id=264, native_z_m=9.2994809, gate_phase_deg=[-50, 10]))
        return dict(session='old', calculation=1, input_version='old',
            input_state=dict(tracking_beam=dict(id='old-chain', stages=[{'manifest_sha256': 'sealed'}])),
            stage_results=[stage], curves={'Beam Size': dict(s=[0, 1], x=[1, 2], y=[2, 3], unit='mm')},
            screens={'0': dict(screen, name='PRF08', s=2)}, elements=[])

    def show_frame(self, window, result=None):
        refresh = self.offline_observations(window)
        state = dict(lattice={}, usedline=[], control={})
        refresh(state, 'new', {}, result or self.frame())
        return refresh, state

    def test_stage_switch_retains_frame_choices_zoom_and_device_drafts(self):
        window = self.make_window()
        self.show_frame(window)
        frame = window._result
        drafts = {'offline:magnet': dict(anchor=0., text='0.0123456789', conflict=False)}
        window.magnet_panel.drafts = deepcopy(drafts)
        window.curve_choice.setCurrentText('Beam Size')
        window.screen_plot.ax.set_xlim(-.5, .5)
        window.screen_plot.ax.set_ylim(-.6, .6)
        # Switching views must not call apply or draft-discard paths.
        with patch.object(window.magnet_panel, '_render', wraps=window.magnet_panel._render):
            window.beamline.stage_tabs.setCurrentIndex(0)
        self.assertIs(window._result, frame)
        self.assertEqual(window.tabs.currentIndex(), 1)
        self.assertFalse(window.exit_summary.isHidden())
        self.assertEqual(window.exit_values['particles'].text(), '10')
        self.assertEqual(window.screen_choice.currentText(), 'Plane 264')
        self.assertIn('Phase-gated', window.screen_statistics_note.text())
        self.assertTrue(window.magnet_panel.baseline_bar.isHidden())
        window.screen_projection.setCurrentText('X phase space')
        window.screen_plot.ax.set_xlim(-.8, .8)
        window.screen_plot.ax.set_ylim(-.9, .9)
        window.tabs.setCurrentIndex(0)
        self.assertEqual(window._display_kind, 'elegant')
        self.assertEqual(window.screen_choice.currentText(), 'PRF08')
        self.assertEqual(window.screen_projection.currentData(), 'Screen')
        self.assertEqual(window.screen_plot.ax.get_xlim(), (-.5, .5))
        self.assertEqual(window.screen_plot.ax.get_ylim(), (-.6, .6))
        window.beamline.stage_tabs.setCurrentIndex(0)
        self.assertEqual(window.screen_projection.currentText(), 'X phase space')
        self.assertEqual(window.screen_plot.ax.get_xlim(), (-.8, .8))
        self.assertEqual(window.screen_plot.ax.get_ylim(), (-.9, .9))
        self.assertEqual(window.magnet_panel.drafts, drafts)

    def test_pending_failure_and_identity_mismatch_do_not_mix_chains(self):
        window = self.make_window()
        refresh, state = self.show_frame(window)
        window.beamline.stage_tabs.setCurrentIndex(0)
        retained = window._result
        for phase in ('Preparing upstream', 'Failed', 'Cancelled'):
            pending = dict(state, tracking_request={'id': 'new-chain', 'settings': {}},
                           tracking_beam={'id': 'different-active', 'settings': {}})
            refresh(pending, 'new', {'phase': phase}, retained)
            self.assertEqual(window._plot_result()['upstream_id'], 'old-chain')
            self.assertEqual(window.exit_values['particles'].text(), '10')
        mismatched = deepcopy(retained)
        mismatched['stage_results'][0]['source_manifest_sha256'] = 'wrong'
        refresh(state, 'new', {}, mismatched)
        self.assertIn('No IMPACT-T diagnostics', window.stage_identity.text())
        self.assertEqual(window.exit_values['particles'].text(), '—')
        self.assertEqual(window.screen_choice.count(), 0)

    def test_per_stage_preferences_survive_reopening(self):
        with tempfile.TemporaryDirectory() as tmp, patch(
                'half_linac.src.virtual_machine.workbench_preferences.view_settings',
                side_effect=lambda runtime: QSettings(str(Path(tmp) / 'view.ini'), QSettings.IniFormat)):
            first = self.make_window()
            self.show_frame(first)
            first.curve_choice.setCurrentText('Orbit')
            first.beamline.stage_tabs.setCurrentIndex(0)
            first.screen_projection.setCurrentText('X phase space')
            first._save_view_preferences()
            second = self.make_window()
            self.show_frame(second)
            self.assertEqual(second._display_kind, 'impact_t')
            self.assertEqual(second.screen_projection.currentText(), 'X phase space')
            second.beamline.stage_tabs.setCurrentIndex(1)
            self.assertEqual(second.curve_choice.currentText(), 'Orbit')
            self.assertEqual(second.screen_projection.currentData(), 'Screen')


if __name__ == '__main__':
    unittest.main()
