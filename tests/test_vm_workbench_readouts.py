"""Draft/result separation and transient nearest-sample curve readouts."""
from copy import deepcopy
from io import BytesIO
from dataclasses import replace
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import test_vm_workbench_gui as helpers
from PyQt5.QtCore import QRectF, Qt
from matplotlib.backend_bases import MouseEvent

from half_linac.src.shared.machine_profile import resolve_machine_runtime
from half_linac.src.shared.runtime_state import read_runtime_state, write_runtime_state
from half_linac.src.virtual_machine.tracking.panel import TrackingPanel
from half_linac.src.virtual_machine.workbench_ui import WorkbenchPlot
from half_linac.src.virtual_machine.curve_readout import CurveReadout
from half_linac.src.shared.tracking.view import draw_curve


class WorkbenchReadoutTests(unittest.TestCase):
    setUpClass = classmethod(helpers.WorkbenchGuiTests.setUpClass.__func__)

    def make_panel(self):
        directory = TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        runtime = resolve_machine_runtime('half')
        runtime = replace(runtime, vm=replace(runtime.vm, runtime_json=Path(directory.name) / 'runtime.json'))
        panel = TrackingPanel(runtime)
        self.addCleanup(panel.close)
        panel.show()
        self.app.processEvents()
        return panel

    def record(self, panel, **settings):
        return dict(id='active123', chain=panel.signature, settings={'0': settings})

    def test_draft_markers_and_explicit_load_never_submit_or_mutate_active_job(self):
        panel = self.make_panel()
        record = self.record(panel, macroparticles='5000', gun_kv='80', SS01=0)
        state = dict(tracking_beam=record, tracking_request=dict(id='pending123', settings={'0': {'macroparticles': '20000'}}))
        write_runtime_state(panel.runtime.vm.runtime_json, state)
        original = deepcopy(state)
        panel.refresh(state, running=True, frame_state={'tracking_beam': record})
        self.assertFalse(panel.draft_row.isHidden())
        self.assertIn('Not applied', panel.draft_status.text())
        self.assertTrue(panel.edits['0', 'macroparticles'].property('draftChanged'))
        self.assertIn('current 5000', panel.edits['0', 'macroparticles'].toolTip())
        with patch('half_linac.src.virtual_machine.tracking.panel.submit') as submit:
            panel.load_current.click()
        submit.assert_not_called()
        self.assertEqual(read_runtime_state(panel.runtime.vm.runtime_json), original)
        self.assertEqual(state, original)
        self.assertEqual(panel.edits['0', 'macroparticles'].text(), '5000')
        self.assertEqual(panel.edits['0', 'SS01'].text(), '0')
        self.assertTrue(panel.overrides['0'].isChecked())
        self.assertTrue(panel.draft_row.isHidden())
        saved = read_runtime_state(panel.root / 'draft.json')
        self.assertEqual(saved['0']['macroparticles'], '5000')
        self.assertTrue(saved['0']['_custom'])
        panel.edits['0', 'macroparticles'].setText('10000')
        self.assertIn('current 5000', panel.draft_status.text())
        panel.refresh(state, running=True, frame_state={'tracking_beam': record})
        self.assertEqual(panel.edits['0', 'macroparticles'].text(), '10000')
        self.assertEqual(read_runtime_state(panel.runtime.vm.runtime_json), original)

    def test_comparison_uses_committed_frame_not_pending_and_load_handles_nominal(self):
        panel = self.make_panel()
        old = self.record(panel, macroparticles='5000')
        candidate = self.record(panel, macroparticles='20000')
        panel.refresh(dict(tracking_beam=candidate, tracking_request=candidate),
                      running=True, frame_state={'tracking_beam': old})
        self.assertIn('current 5000', panel.draft_status.text())
        panel.overrides['0'].setChecked(True)
        panel.edits['0', 'gun_kv'].setText('80')
        panel.load_current.click()
        self.assertFalse(panel.overrides['0'].isChecked())
        self.assertEqual(panel.edits['0', 'gun_kv'].text(), '')
        self.assertEqual(panel.edits['0', 'macroparticles'].text(), '5000')
        panel.refresh({'tracking_beam': candidate}, running=True, frame_state={'tracking_beam': candidate})
        self.assertIn('current 20000', panel.draft_status.text())
        self.assertEqual(panel.edits['0', 'macroparticles'].text(), '5000')
        panel.refresh({'control': {}}, running=False)
        self.assertTrue(panel.draft_row.isHidden())
        self.assertFalse(panel.edits['0', 'macroparticles'].property('draftChanged'))

    def test_semantic_defaults_numeric_format_resources_and_incompatible_chain(self):
        panel = self.make_panel()
        legacy = self.record(panel)
        panel.refresh({'tracking_beam': legacy}, running=False)
        self.assertTrue(panel.draft_row.isHidden())
        panel.edits['0', 'macroparticles'].setText('')  # Empty means the existing 40,000 default.
        self.assertTrue(panel.draft_row.isHidden())
        panel.edits['0', 'macroparticles'].setText('40000.0')  # Invalid integer syntax is not silently equivalent.
        self.assertFalse(panel.draft_row.isHidden())
        current = self.record(panel, macroparticles=5000, gun_kv='80.0', benchmark=str(Path.cwd()))
        panel.edits['0', 'macroparticles'].setText('005000')
        panel.overrides['0'].setChecked(True)
        panel.edits['0', 'gun_kv'].setText('8e1')
        panel.edits['0', 'benchmark'].setText('.')
        panel.refresh({'tracking_beam': current}, running=False)
        self.assertTrue(panel.draft_row.isHidden())
        panel.edits['0', 'gun_kv'].setText('nan')
        self.assertTrue(panel.edits['0', 'gun_kv'].property('draftChanged'))
        panel.refresh({'tracking_beam': dict(current, chain='different machine')}, running=False)
        self.assertTrue(panel.draft_row.isHidden())
        with patch.object(panel, 'save_draft') as save:
            panel.load_current_settings()
        save.assert_not_called()
        self.assertEqual(panel.edits['0', 'gun_kv'].text(), 'nan')

    def make_plot(self, data, coordinate='s'):
        plot = WorkbenchPlot()
        plot.readout = CurveReadout(plot)
        self.addCleanup(plot.close)
        plot.resize(500, 350)
        plot.show()
        plot.begin_draw('test')
        plot.set_empty('')
        draw_curve(plot.ax, 'Orbit', data)
        plot.finish_draw()
        plot.readout.set_curve(data, coordinate)
        self.app.processEvents()
        plot.canvas.draw()
        return plot

    def test_emitted_charge_is_independent_of_custom_gun_and_tracks_draft(self):
        from half_linac.src.virtual_machine.tracking import impact_t
        panel = self.make_panel()
        charge = panel.edits['0', 'charge_pc']
        self.assertFalse(panel.overrides['0'].isChecked())
        self.assertTrue(charge.isEnabled())
        self.assertEqual(charge.text(), '')
        self.assertIn('P0', charge.placeholderText())
        charge.setText('250')
        panel.save_draft()
        reopened = TrackingPanel(panel.runtime)
        self.addCleanup(reopened.close)
        self.assertEqual(reopened.edits['0', 'charge_pc'].text(), '250')
        for key in ('benchmark', 'library'):
            panel.edits['0', key].setText(str(panel.runtime.vm.runtime_json.parent))
        self.assertEqual(impact_t.request(panel.settings()['0']).impact_charge_pc, 250)
        self.assertNotIn('gun_kv', panel.settings()['0'])
        current = self.record(panel, charge_pc='300')
        panel.refresh({'tracking_beam': current}, running=False)
        self.assertTrue(charge.property('draftChanged'))
        self.assertIn('current 300', charge.toolTip())
        panel.load_current.click()
        self.assertEqual(charge.text(), '300')
        self.assertFalse(panel.overrides['0'].isChecked())
        self.assertTrue(panel.draft_row.isHidden())
        panel.refresh({'tracking_beam': self.record(panel)}, running=False)
        panel.load_current.click()
        self.assertEqual(charge.text(), '')
        self.assertIsNone(impact_t.request(panel.settings()['0']).impact_charge_pc)
        for bad in ('0', '-5', 'nan', 'inf', 'abc'):
            charge.setText(bad)
            with self.assertRaisesRegex(ValueError, 'emitted charge'):
                panel.submit_job()

    def hover(self, plot, x, y):
        px, py = plot.ax.transData.transform((x, y))
        event = MouseEvent('motion_notify_event', plot.canvas, px, py)
        plot.canvas.callbacks.process('motion_notify_event', event)
        return event

    def test_hover_snaps_to_actual_sample_keeps_both_planes_and_does_not_change_plot(self):
        data = dict(s=[0., 1., 2.], x=[0., 2., 4.], y=[1., 3., 5.], unit='mm')
        plot = self.make_plot(data)
        before = (plot.ax.get_xlim(), plot.ax.get_ylim(), len(plot.ax.get_children()))
        self.hover(plot, 1.4, 2.6)
        self.assertTrue(plot.readout.label.isVisible())
        self.assertIn('s = 1 m', plot.readout.label.text())
        self.assertIn('X: 2 mm', plot.readout.label.text())
        self.assertIn('Y: 3 mm', plot.readout.label.text())
        self.assertTrue(plot.readout.label.testAttribute(Qt.WA_TransparentForMouseEvents))
        self.assertEqual(before, (plot.ax.get_xlim(), plot.ax.get_ylim(), len(plot.ax.get_children())))
        self.assertTrue(plot.canvas.rect().contains(plot.readout.label.geometry()))
        overlay = plot.readout.overlay
        self.assertTrue(overlay.isVisible())
        self.assertTrue(overlay.testAttribute(Qt.WA_TransparentForMouseEvents))
        ratio = plot.canvas.devicePixelRatioF()
        self.assertAlmostEqual(overlay.sample_x, plot.ax.transData.transform((1., 2.))[0] / ratio)
        self.assertEqual(len(overlay.points), 2)
        for (point, color), value, line in zip(overlay.points, (2., 3.), plot.ax.lines):
            px, py = plot.ax.transData.transform((1., value))
            self.assertAlmostEqual(point.x(), px / ratio)
            self.assertAlmostEqual(point.y(), plot.canvas.height() - py / ratio)
            self.assertEqual(color.name(), line.get_color())
            self.assertFalse(QRectF(plot.readout.label.geometry()).adjusted(-4, -4, 4, 4).contains(point))
        plot.canvas.callbacks.process('figure_leave_event', SimpleNamespace())
        self.assertTrue(plot.readout.label.isHidden())
        self.assertTrue(overlay.isHidden())

    def test_markers_exclude_baseline_clip_to_view_and_never_enter_export(self):
        data = dict(s=[0., 1., 2.], x=[0., 2., 4.], y=[1., 3., 5.], unit='mm')
        plot = self.make_plot(data)
        draw_curve(plot.ax, 'Orbit', dict(data, x=[20., 22., 24.], y=[30., 33., 35.]), baseline=True)
        plot.ax.set_ylim(1.5, 2.5)
        plot.canvas.draw()
        plot.figure.set_layout_engine(None)  # Freeze layout to compare exported pixels.
        before, after = BytesIO(), BytesIO()
        plot.figure.savefig(before, format='png')
        self.hover(plot, 1.1, 2.2)
        overlay = plot.readout.overlay
        self.assertEqual(len(overlay.points), 1)  # Y is outside the view; baseline is excluded.
        self.assertTrue(overlay.clip.contains(overlay.points[0][0]))
        self.assertTrue(overlay.isVisible())
        plot.figure.savefig(after, format='png')
        self.assertEqual(before.getvalue(), after.getvalue())
        self.assertTrue(overlay.isHidden())
        self.assertTrue(plot.readout.label.isHidden())

    def test_duplicate_positions_missing_values_and_pan_zoom_hide_readout(self):
        data = dict(s=[0., 1., 1., 2.], x=[0., 2., 20., float('nan')], y=[1., 3., 30., 5.], unit='mm')
        plot = self.make_plot(data)
        self.hover(plot, 1., 25.)
        self.assertIn('X: 20 mm', plot.readout.label.text())
        self.assertIn('Y: 30 mm', plot.readout.label.text())
        self.hover(plot, 2., 5.)
        self.assertIn('X: — mm', plot.readout.label.text())
        self.assertEqual(len(plot.readout.overlay.points), 1)
        plot.toolbar.pan()
        self.hover(plot, 1., 25.)
        self.assertTrue(plot.readout.label.isHidden())
        self.assertTrue(plot.readout.overlay.isHidden())
        plot.toolbar.pan()
        self.hover(plot, 1., 25.)
        self.assertFalse(plot.readout.label.isHidden())
        plot.ax.set_xlim(.3, .6)  # No recorded samples inside this zoomed interval.
        self.hover(plot, .5, 3.)
        self.assertTrue(plot.readout.label.isHidden())

    def test_stage_coordinate_scalar_labels_and_refresh_do_not_leave_stale_values(self):
        data = dict(s=[0, 1], x=[100, 110], unit='MeV', labels=['Mean kinetic energy'])
        plot = self.make_plot(data, '⟨z⟩')
        self.hover(plot, .9, 110)
        self.assertIn('⟨z⟩ = 1 m', plot.readout.label.text())
        self.assertIn('Mean kinetic energy: 110 MeV', plot.readout.label.text())
        self.assertNotIn('Y:', plot.readout.label.text())
        plot.begin_draw('new result')
        self.assertTrue(plot.readout.label.isHidden())
        self.assertEqual(len(plot.readout.positions), 0)
        plot.readout.set_curve({'error': 'Missing output'}, 's')
        self.hover(plot, .5, .5)
        self.assertTrue(plot.readout.label.isHidden())


if __name__ == '__main__':
    unittest.main()
