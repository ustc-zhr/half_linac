"""Offline Qt integration: all PV reads/subscriptions are replaced with a fake."""
import copy
import os
import sys
import unittest
import tempfile
from itertools import count
from pathlib import Path
from unittest.mock import patch

os.environ.setdefault('QT_QPA_PLATFORM', 'offscreen')
os.environ.setdefault('MPLCONFIGDIR', '/tmp/vm-v2-test-mpl')
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from repo_bootstrap import ensure_repo_import_path
ensure_repo_import_path(__file__)

from PyQt5.QtCore import QLibraryInfo, Qt, QSettings
from PyQt5.QtGui import QTextDocument
from PyQt5.QtWidgets import QApplication, QDialog, QTableWidget, QDialogButtonBox, QTreeWidgetItem
from half_linac.src.virtual_machine.common.mainVM import myWindow
from half_linac.src.virtual_machine.beam_source import bootstrap_runtime_state
from half_linac.src.virtual_machine.workbench_data import occurrences, input_version
from half_linac.src.virtual_machine.magnet_control import model_value, capture_baseline


class FakeClient:
    def __init__(self, notify):
        self.notify = notify
        self.values = {}
    def subscribe(self, magnets):
        for magnet in magnets:
            self.notify(magnet.pv, self.values.get(magnet.pv))
    def read(self, magnet):
        return self.values[magnet.pv]
    def close(self):
        pass


class GuiTests(unittest.TestCase):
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
            raise unittest.SkipTest('Qt offscreen plugin unavailable')
        cls.app = QApplication.instance() or QApplication([])

    def window(self, machine='half'):
        with (patch.dict(os.environ, HALF_LINAC_MACHINE_ID=machine, HALF_LINAC_CONTROL_BACKEND='vm'),
              patch('half_linac.src.virtual_machine.magnet_panel.VmClient', FakeClient)):
            w = myWindow()
        w.process_timer.stop()
        w.show()
        self.app.processEvents()
        self.addCleanup(w.close)
        s = bootstrap_runtime_state(w.runtime)
        p = w.magnet_panel
        w._elements = occurrences(s)
        p.refresh(s, {}, None, False)
        p.enabled_session = True
        for magnet in p.magnets:
            value = model_value(s, magnet)
            p.controller.client.values[magnet.pv] = value
            p._pv_changed(magnet.pv, value)
        return w, p, s

    def choose(self, w, p, magnet):
        occurrence = next(e for e in w._elements if e['name'] == magnet.element_id)
        p.select(occurrence)

    def test_both_editors_units_curves_drafts_and_disconnect(self):
        for machine in ('half', 'irfel'):
            w, p, s = self.window(machine)
            w.resize(1366, 768)
            self.app.processEvents()
            self.assertEqual((w.width(), w.height()), (1366, 768))
            q = next(m for m in p.magnets if m.kind == 'quad')
            c = next(m for m in p.magnets if m.kind == 'corr')
            w.screen_choice.addItem('Keep this screen', 'screen')
            self.choose(w, p, q)
            self.assertEqual(w.curve_choice.currentText(), 'Twiss')
            p._edit(str(model_value(s, q) + .01))
            draft_text = p.value_edit.text()
            self.assertTrue(p.apply_button.isEnabled())
            self.choose(w, p, c)
            self.assertEqual(w.curve_choice.currentText(), 'Orbit')
            self.assertIn('mrad', p.title.text())
            self.assertEqual(w.screen_choice.currentData(), 'screen')
            self.choose(w, p, q)
            self.assertEqual(p.value_edit.text(), draft_text)
            p._pv_changed(q.pv, model_value(s, q) + .02)
            self.assertIn('External Change', p.message.text())
            self.assertFalse(p.apply_button.isEnabled())
            p.discard()
            self.assertIsNone(p._draft())
            p._pv_changed(q.pv, None)
            self.assertFalse(p.value_edit.isEnabled())
            w.close()

    def test_baseline_overlay_metrics_invalidation_and_themes(self):
        w, p, state = self.window()
        version = input_version(state)
        result = dict(session='s', calculation=1, input_version=version, input_state=copy.deepcopy(state),
            curves={'Orbit': dict(s=[0, 1], x=[0, 1], y=[0, 2], unit='mm')},
            screens={'screen': dict(name='Screen', s=0, image=[[1]], extent=[-1, 1, -1, 1],
                                    cx=1., cy=2., sx=3., sy=4.)})
        status = dict(session='s', calculation=1, phase='Ready', result_version=version)
        p.baseline = capture_baseline(result, state, status, 's', p.magnets, p.profile_key, p.controller.client.read)
        p.compatible = True
        w._result = copy.deepcopy(result)
        w._result['screens']['screen']['cx'] = 1.5
        w.screen_choice.addItem('Screen', 'screen')
        p.show_baseline.setChecked(True)
        w._draw_curve()
        self.assertEqual(len(w.curve_plot.ax.lines), 4)
        w.curve_plot.canvas.draw()
        legend = w.curve_plot.ax.get_legend()
        renderer = w.curve_plot.canvas.get_renderer()
        self.assertGreaterEqual(legend.get_window_extent(renderer).y0, w.curve_plot.ax.get_window_extent(renderer).y1)
        self.assertLessEqual(legend.get_window_extent(renderer).y1, w.curve_plot.figure.bbox.y1)
        self.assertIn('+0.5', w.screen_comparison.text())
        for theme in ('light', 'dark'):
            w.current_theme = theme
            w._apply_theme()
            p.redraw()
        w._result['screens']['screen'].update(cx=-.123456789, sx=1.23456789e-12, sy=1.23456789e8)
        w.resize(1050, 768)
        p.redraw()
        self.app.processEvents()
        w.screen_plot.canvas.draw()
        self.app.processEvents()
        self.assertEqual(w.width(), 1050)
        self.assertGreaterEqual(w.screen_comparison.width(), w.screen_comparison.minimumSizeHint().width())
        plot_bottom = w.screen_plot.mapTo(w, w.screen_plot.rect().bottomLeft()).y()
        comparison_top = w.screen_comparison.mapTo(w, w.screen_comparison.rect().topLeft()).y()
        self.assertGreater(comparison_top, plot_bottom)
        renderer = w.screen_plot.canvas.get_renderer()
        self.assertGreaterEqual(w.screen_plot.ax.xaxis.label.get_window_extent(renderer).y0, 0)
        changed = copy.deepcopy(state)
        changed['control']['run_setup']['random_number_seed'] = '99999'
        p.refresh(changed, status, result, False)
        self.assertFalse(p.show_baseline.isChecked())
        self.assertFalse(p.restore_button.isEnabled())
        self.assertIn('Run 1', p.baseline_label.text())
        self.assertIn('Captured', p.baseline_label.text())
        self.assertIn('Simulation settings changed', p.baseline_note.text())
        self.assertIn('Capture a new baseline', p.baseline_note.text())
        w.close()

    def test_device_draft_markers_survive_selection_and_clear_after_apply(self):
        w, p, state = self.window()
        w.devices.clear()
        q, c = (next(m for m in p.magnets if m.kind == kind) for kind in ('quad', 'corr'))
        items = [QTreeWidgetItem([m.element_id, m.kind, '0']) for m in (q, c, q)]
        w.devices.addTopLevelItems(items)
        self.choose(w, p, q)
        p._edit(str(model_value(state, q) + .01))
        self.choose(w, p, c)
        for item in (items[0], items[2]):
            self.assertEqual(item.data(0, Qt.UserRole + 2), 'draft')
            self.assertFalse(item.icon(0).isNull())
            self.assertIn('Not applied', item.toolTip(0))
        p._pv_changed(q.pv, model_value(state, q) + .02)
        self.assertEqual(items[0].data(0, Qt.UserRole + 2), 'conflict')
        self.choose(w, p, q)
        p.discard()
        self.assertTrue(items[0].icon(0).isNull())
        p._edit(str(model_value(state, q) + .03))
        with patch.object(w, '_refresh_process_state'):
            p._event('operation', dict(phase='Applied', items=[dict(pv=q.pv, element=q.element_id, status='Applied')]))
        self.assertTrue(items[0].icon(0).isNull())
        w.device_scope.setCurrentText('All elements')
        w.device_search.setText('no_such_device')
        self.assertTrue(w.device_empty.isVisible())
        self.assertIn('No matching devices', w.device_empty.text())
        w.device_search.clear()
        self.assertTrue(w.device_empty.isHidden())

    def test_restore_confirmation_cannot_be_blocked_by_background_poll(self):
        w, p, state = self.window()
        version = input_version(state)
        result = dict(session='s', calculation=1, input_version=version,
                      input_state=copy.deepcopy(state), curves={}, screens={})
        status = dict(session='s', calculation=1, phase='Ready', result_version=version)
        p.baseline = capture_baseline(result, state, status, 's', p.magnets,
                                      p.profile_key, p.controller.client.read)
        p.compatible = True
        m = p.magnets[0]
        old = model_value(state, m)
        payload = dict(items=[(m, old, old + .001)], initial=state, session='s')

        def review():
            self.assertTrue(p.busy)
            # A timer refresh while the modal confirmation is open must not
            # occupy the single-worker controller needed by the confirmed write.
            p.refresh(state, status, result, True)
            self.assertFalse(p.controller.pending)
            return QDialog.Accepted

        with (patch('half_linac.src.virtual_machine.magnet_panel.QDialog.exec_', side_effect=review),
              patch.object(p, '_start') as start):
            p._confirm_restore(payload)
            start.assert_called_once()
            self.assertEqual(start.call_args.args[0], 'operation')
        with (patch('half_linac.src.virtual_machine.magnet_panel.QDialog.exec_', return_value=QDialog.Rejected),
              patch.object(p, '_start') as start):
            p._confirm_restore(payload)
            start.assert_not_called()
        self.assertFalse(p.busy)
        w.close()

    def test_comparison_preserves_missing_values_and_rejects_an_unrelated_frame(self):
        w, p, state = self.window()
        version = input_version(state)
        result = dict(session='s', calculation=7, input_version=version, input_state=copy.deepcopy(state),
                      curves={}, screens={'screen': dict(cx=0., cy=None, sx=float('nan'), sy=.1)})
        status = dict(session='s', calculation=7, phase='Ready', result_version=version)
        p.baseline = capture_baseline(result, state, status, 's', p.magnets, p.profile_key, p.controller.client.read)
        w._result = copy.deepcopy(result)
        p.compatible = True
        p.show_baseline.setChecked(True)
        document = QTextDocument()
        document.setHtml(p.screen_comparison('screen', dict(cx=0., cy=1., sx=2., sy=.2)))
        values = document.toPlainText().splitlines()
        self.assertEqual(values[values.index('Centroid X') + 1:values.index('Centroid X') + 4], ['0', '0', '0'])
        self.assertEqual(values[values.index('Centroid Y') + 1:values.index('Centroid Y') + 4], ['1', '—', '—'])
        self.assertEqual(values[values.index('RMS Y') + 1:values.index('RMS Y') + 4], ['0.2', '0.1', '+0.1'])
        self.assertNotIn('nan', document.toPlainText())
        unrelated = copy.deepcopy(result)
        unrelated['input_state']['control']['run_setup']['random_number_seed'] = '9999'
        w._result = unrelated
        self.assertIsNone(p.screen_comparison('screen', dict(cx=0)))
        self.assertIsNone(p.baseline_curve('Orbit'))

    def test_restore_review_shows_scaled_targets_and_cancel_writes_nothing(self):
        w, p, state = self.window()
        magnet = next(m for m in p.magnets if m.kind == 'corr')
        payload = dict(items=[(magnet, .001, .003)], initial=state, session='s',
                       baseline_identity='Baseline · Run 7 · Captured 2026-12-11 10:00:00 BJT')

        def review(dialog):
            table = dialog.findChild(QTableWidget, 'restorePreview')
            self.assertEqual([table.item(0, col).text() for col in range(6)],
                             [magnet.element_id, 'KICK', '1', '3', '+2', 'mrad'])
            self.assertFalse(table.item(0, 3).flags() & Qt.ItemIsEditable)
            self.assertTrue(dialog.findChild(QDialogButtonBox).button(QDialogButtonBox.Cancel).isDefault())
            return QDialog.Rejected

        with (patch('half_linac.src.virtual_machine.magnet_panel.QDialog.exec_', review),
              patch.object(p, '_start') as start):
            p._confirm_restore(payload)
            start.assert_not_called()
        self.assertFalse(p.busy)

    def test_compact_readouts_keep_full_input_and_submission_precision(self):
        w, p, state = self.window()
        magnet = next(m for m in p.magnets if m.kind == 'corr')
        self.choose(w, p, magnet)
        pv = .001234567891234567
        p._pv_changed(magnet.pv, pv)
        self.assertEqual(p.readbacks['PV'].text(), '1.23457')
        self.assertIn(repr(pv * magnet.scale), p.readbacks['PV'].toolTip())
        self.assertEqual(float(p.value_edit.text()), pv * magnet.scale)
        precise = '1.23456789123456789'
        p._edit(precise)
        self.assertEqual(p.value_edit.text(), precise)
        p._edit('2.23456789123456789')
        p.controller.pending = False
        p._render()
        with patch.object(p, '_start') as start:
            p.apply()
        with patch.object(p, '_operation') as operation:
            start.call_args.args[1]()
        self.assertEqual(operation.call_args.args[0][0][2], float('2.23456789123456789') / magnet.scale)
        p.discard()
        p._pv_changed(magnet.pv, None)
        self.assertEqual(p.readbacks['PV'].text(), '—')
        self.assertEqual(p.readbacks['PV'].toolTip(), 'Disconnected')

    def test_external_change_stays_visible_for_invalid_draft(self):
        w, p, state = self.window()
        m = p.magnets[0]
        self.choose(w, p, m)
        p._edit('-')
        p._pv_changed(m.pv, model_value(state, m) + .01)
        self.assertIn('External Change', p.message.text())
        self.assertFalse(p.apply_button.isEnabled())
        self.assertEqual(p.draft_summary.text(), 'Not applied')
        w.close()

    def test_step_only_changes_draft_and_details_do_not_force_curve_refresh(self):
        w, p, state = self.window()
        magnet = next(m for m in p.magnets if m.kind == 'corr')
        self.choose(w, p, magnet)
        p.step_edit.setText('0.02')
        p._step_changed('0.02')
        before = p.controller.client.values[magnet.pv]
        p._step(1)
        self.assertAlmostEqual(float(p.value_edit.text()), before*1000 + .02)
        self.assertIn('Δ +0.02 mrad', p.draft_summary.text())
        self.assertEqual(p.controller.client.values[magnet.pv], before)
        w.curve_choice.setCurrentText('Beam Size')
        p.refresh(state, {}, None, False)
        self.assertEqual(w.curve_choice.currentText(), 'Beam Size')
        self.assertEqual(p.step_edit.text(), '0.02')
        w.close()


if __name__ == '__main__':
    unittest.main()
