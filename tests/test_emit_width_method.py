"""Width-method selection and archive semantics; all PV access is mocked."""
import csv
import json
import os
import sys
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest.mock import Mock, patch

import numpy as np

os.environ.setdefault('QT_QPA_PLATFORM', 'offscreen')
os.environ.setdefault('MPLCONFIGDIR', '/tmp/emit-width-test-mpl')
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from PyQt5.QtWidgets import QApplication
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'src/apps/emit_measure'))
from half_linac.src.apps.emit_measure import main
from half_linac.src.apps.emit_measure.matching_import import import_measurement


class WidthMethodTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.app = QApplication.instance() or QApplication([])

    def setUp(self):
        settings_dir = TemporaryDirectory()
        self.addCleanup(settings_dir.cleanup)
        settings = main.QSettings(str(Path(settings_dir.name) / 'test.ini'), main.QSettings.IniFormat)
        patch.object(main, 'QSettings', return_value=settings).start()
        self.pv = patch.object(main.epics, 'caget', return_value=None).start()
        patch.object(main.epics, 'caput', return_value=1).start()
        self.addCleanup(patch.stopall)
        with patch.dict(os.environ, HALF_LINAC_MACHINE_ID='half', HALF_LINAC_CONTROL_BACKEND='vm'):
            self.window = main.myWindow()
        self.window.beam_image_timer.stop()
        self.window._beam_image_auto_refresh_ready = False
        self.addCleanup(self.window.close)

    def image(self, paras):
        width, height = paras.flag_pixel_shape
        x = np.linspace(-1, 1, width)
        y = np.linspace(-1, 1, height)
        # A narrow central distribution plus broad tails distinguishes the methods.
        px = np.exp(-x*x/.008) + .12*np.exp(-x*x/.15)
        py = np.exp(-y*y/.012) + .15*np.exp(-y*y/.2)
        return np.outer(py, px)

    def test_psf_opt_in_and_screen_specific_values(self):
        w = self.window
        self.assertFalse(w.psf_checkbox.isChecked())
        self.assertFalse(w.psf_fwhm.isEnabled())
        original = w.comboBox_4.currentText()
        w.psf_checkbox.click()
        w.psf_fwhm.setValue(50)
        w.comboBox_4.setCurrentText('PRF09')
        self.assertFalse(w.psf_checkbox.isChecked())
        self.assertEqual(w.psf_fwhm.value(), 0)  # VM has no physical PSF estimate.
        w.psf_checkbox.click()
        w.psf_fwhm.setValue(63)
        w.comboBox_4.setCurrentText(original)
        self.assertEqual(w.psf_fwhm.value(), 50)
        w.psf_checkbox.click()
        w.beam_width_method_combo.setCurrentIndex(1)
        self.assertFalse(w.psf_checkbox.isChecked())
        self.assertFalse(w.psf_checkbox.isEnabled())
        w.beam_width_method_combo.setCurrentIndex(0)
        self.assertTrue(w.psf_checkbox.isEnabled())
        w.beam_size_source_combo.setCurrentIndex(1)
        self.assertFalse(w.psf_checkbox.isEnabled())
        w.beam_size_source_combo.setCurrentIndex(0)
        self.assertFalse(w.psf_checkbox.isChecked())

    def test_psf_separate_archive_raw_fit_and_independent_planes(self):
        w = self.window
        paras = w.get_setting()
        paras.scan_strategy = 'grid'
        paras.model_snapshot_metadata = {'fields': []}
        paras.scan_metadata = w._scan_metadata_from_paras(paras)
        paras.recal = False
        paras.psf_fwhm_um = 63.
        k = np.arange(-2., 3.)
        blur2 = .063**2 / (8 * np.log(2))
        widths = np.sqrt(.01 + .04*k**2 + blur2)
        data = np.column_stack((k, widths, np.sqrt(.0004+.01*k**2)))
        with TemporaryDirectory() as directory:
            paras.scan_latest_dir = Path(directory)/'latest'
            paras.scan_archive_dir = Path(directory)/'runs'/'quad_scan'
            worker = main.scanThread(paras)
            worker.k1l, worker.sigxl, worker.sigyl = data.T
            def transfer_map(*args, k1, **kwargs):
                return np.array([[1,k1,0,0],[0,1,0,0],[0,0,1,k1],[0,0,0,1]])
            with patch.object(main, 'transfer') as model:
                model.return_value.get_map.side_effect = transfer_map
                x, y = worker.leastSquare()
            raw = main._method_fit_summary('leastSquares', x, y)
            worker._write_scan_results(data)
            worker._write_scan_fit_summary({'leastSquares': raw})
            for path in worker.scan_metadata_paths:
                saved = json.loads(path.read_text())
                self.assertEqual(Path(directory)/'runs'/saved['scan_archive'], worker.scan_metadata_paths[-1].parent)
                self.assertEqual(saved['fit_summary'], {'leastSquares': raw})
                fit = saved['psf_analysis']
                self.assertAlmostEqual(fit['sigma_um'], 26.75364, places=5)
                self.assertEqual(fit['xplane']['emittance'], .02)
                self.assertEqual(fit['xplane']['beta'], .5)
                self.assertEqual(fit['yplane']['status'], 'unresolved_width')
                self.assertEqual(y.status, 'valid')
                self.assertEqual(import_measurement(saved).planes, import_measurement(
                    {k: v for k, v in saved.items() if k != 'psf_analysis'}
                ).planes)
                np.testing.assert_array_equal(np.loadtxt(path.parent/'scanResults.txt'), data)
            w._load_scan_results_into_table(worker.scan_results_path)
            self.assertFalse(w.psf_checkbox.isChecked())
            w.psf_checkbox.click()
            self.assertEqual(w.psf_fwhm.value(), 63)
            self.assertEqual(w.psf_columns['xplane'][2][0].text(), '0.02')
            self.assertEqual(w.psf_columns['yplane'][2][0].text(), 'σ ≤ PSF')
            self.assertEqual(w.latest_emit_fit_summary, raw)
            self.assertEqual(w.lineEdit_4.text(), str(x.ex))
            w.psf_fwhm.setValue(10)
            self.assertIn('Recalculate', w.psf_notice.text())
            self.assertEqual(w.psf_columns['xplane'][2][0].text(), '—')
            self.assertEqual(w.latest_emit_fit_summary, raw)

    def test_psf_recalculate_from_legacy_archive_and_edit_without_rescan(self):
        w = self.window
        paras = w.get_setting()
        paras.scan_strategy = 'grid'
        paras.model_snapshot_metadata = {
            'fields': [{'element_id': paras.quad_name, 'field_name': 'L', 'value': .15}]
        }
        metadata = w._scan_metadata_from_paras(paras)
        with TemporaryDirectory() as directory:
            path = Path(directory)/'scanResults.txt'
            k = np.arange(-2., 3.)
            s = np.sqrt(.01+.001*k**2)
            np.savetxt(path, np.column_stack((k,s,2*s)))
            sidecar = w._metadata_path_for_results(path)
            sidecar.write_text(json.dumps(metadata))
            w._load_scan_results_into_table(path)
            w.psf_checkbox.click()
            w.psf_fwhm.setValue(63)
            def transfer_map(*args, k1=0, **kwargs):
                return np.array([[1-k1,1,0,0],[0,1,0,0],[0,0,1+k1,1],[0,0,0,1]])
            with (patch.object(w, '_require_model_backend_available', return_value=True),
                  patch.object(w, '_warn') as warn, patch.object(main.scanThread, 'start'),
                  patch.object(main.scanThread, '_sleep_or_stop', return_value=True),
                  patch.object(main, 'transfer') as model):
                model.return_value.get_lattice_float.return_value = .15
                model.return_value.get_map.side_effect = transfer_map
                w.recalculate()
                w.scan.run()
                w._on_scan_finished()
                warn.assert_not_called()
            fields = w.psf_columns['xplane'][2]
            raw = w.lineEdit_5.text()
            corrected = fields[1].text()
            self.assertLess(float(corrected), float(raw))
            w.psf_fwhm.setValue(30)
            self.assertGreater(float(fields[1].text()), float(corrected))
            self.assertEqual(raw, w.lineEdit_5.text())
            w.scan_points_table.item(0, 0).setCheckState(main.Qt.Unchecked)
            self.assertEqual(fields[1].text(), '—')
            w._restore_all_scan_points()
            self.assertNotEqual(fields[1].text(), '—')
            w.psf_checkbox.click()
            self.assertTrue(fields[1].isHidden())
            self.assertEqual(json.loads(sidecar.read_text()), metadata)

    def test_psf_only_uses_selected_rows_per_plane(self):
        paras = self.window.get_setting()
        paras.recal = True
        paras.scan_strategy = 'adaptive'
        paras.scan_metadata = {'adaptive_result': {'x_range': [-1, 1], 'y_range': [-2, 2]}}
        worker = main.scanThread(paras)
        worker.k1l = np.arange(-2., 3.)
        worker.sigxl = worker.sigyl = [.01, .2, .1, .2, .01]
        with patch.object(main, 'transfer') as model:
            model.return_value.get_map.side_effect = lambda *args, k1, **kwargs: np.array(
                [[1,k1,0,0],[0,1,0,0],[0,0,1,k1],[0,0,0,1]])
            x, y = worker.leastSquare()
        result = main._psf_analysis(worker.psf_inputs, 63)
        self.assertEqual(result['xplane']['status'], 'valid')
        self.assertEqual(result['yplane']['status'], 'unresolved_width')
        self.assertEqual(result['xplane']['fit_selection'], x.fit_selection)
        self.assertEqual(result['yplane']['fit_selection'], y.fit_selection)

    def test_hidden_quad_scan_does_not_refresh_previous_screen(self):
        w = self.window
        w._beam_image_auto_refresh_ready = True
        w.beam_image_auto_refresh_checkbox.setChecked(True)
        w.tabWidget.setCurrentWidget(w.multi_screen_workspace)
        with patch.object(w, 'refresh_current_beam_image_fit') as refresh:
            w._auto_refresh_beam_image_fit()
            refresh.assert_not_called()

    def test_quad_scan_views_keep_controls_and_pause_hidden_image(self):
        w = self.window
        self.assertEqual([w.tabWidget.tabText(i) for i in range(w.tabWidget.count())],
                         ['Quad-Scan', 'Multi-Screen', 'Twiss', 'Matching'])
        w._append_scan_point(1, .2, .3)
        w.lineEdit_4.setText('0.001')
        w.show()
        self.app.processEvents()
        self.assertTrue(w.beam_image_card.isVisible())
        left = w.scan_left_column.geometry()
        w.scan_view_group.button(1).click()
        self.app.processEvents()
        self.assertTrue(w.widget_2.isVisible() and w.widget_9.isVisible())
        self.assertTrue(w.scan_points_table.isVisible())
        self.assertEqual(w.scan_left_column.geometry(), left)
        self.assertFalse(w.beam_image_card.isVisible())
        w._beam_image_auto_refresh_ready = True
        with patch.object(w, 'refresh_current_beam_image_fit') as refresh:
            w._auto_refresh_beam_image_fit()
            refresh.assert_not_called()
            w.scan_view_group.button(0).click()
            w._auto_refresh_beam_image_fit()
            refresh.assert_called_once_with(show_warning=False)
        self.assertEqual(w.lineEdit_4.text(), '0.001')
        self.assertEqual(w._enabled_scan_points(), [(1, .2, .3)])

    def test_quad_scan_switch_stays_in_tab_bar_and_cards_align(self):
        w = self.window
        w._append_scan_point(1, .2, .3)
        w._fitted_rows = (0,)
        w.show()
        switch = w.tabWidget.cornerWidget(main.Qt.TopRightCorner)

        def origin(widget):
            return widget.mapTo(w, widget.rect().topLeft())

        for width, height in ((1600, 1020), (1320, 880)):
            w.resize(width, height)
            self.app.processEvents()
            scan_button = w.scan_view_group.button(0)
            position = origin(scan_button)
            self.assertTrue(switch.isVisible())
            self.assertGreater(switch.x(), w.tabWidget.tabBar().geometry().right())
            for index, checked in enumerate((main.Qt.Checked, main.Qt.Unchecked)):
                w.scan_view_group.button(index).click()
                w.scan_points_table.item(0, 0).setCheckState(checked)
                self.app.processEvents()
                right = w.beam_image_card if index == 0 else w._plot_wrappers[w.widget_2]
                self.assertEqual(origin(right).y(), origin(w.widget_4).y())
                self.assertEqual(origin(scan_button), position)
                self.assertLess(position.y() + scan_button.height(), origin(right).y())
                self.assertFalse(scan_button.geometry().intersects(w.scan_fit_notice.geometry()))
        # Switching pages for a layout check should not launch a design calculation.
        with patch.object(w.matching_workspace, 'preview_design'):
            for page in (w.multi_screen_workspace, w.twiss_tab, w.matching_workspace):
                w.tabWidget.setCurrentWidget(page)
                self.assertFalse(switch.isVisible())
        w.tabWidget.setCurrentWidget(w.X_Plane)
        self.assertTrue(switch.isVisible())
        self.assertIs(w.scan_views.currentWidget(), w.tab_2)

    def test_guided_scan_captures_extended_snapshot_and_only_imports_fresh_restored_fit(self):
        w = self.window
        c = w.matching_workspace.combine
        paras = w.get_setting()
        paras.quad_name, paras.flag_name = 'QT02', 'PRF09'
        c.scan_started(paras)
        self.assertNotIn('dual_state_id', w._scan_metadata_from_paras(paras))
        with (TemporaryDirectory() as directory,
              patch.object(w, 'get_setting', return_value=paras),
              patch.object(w, '_require_model_backend_available', return_value=True),
              patch.object(w, 'refresh_current_beam_image_fit', return_value=True),
              patch.object(main.twiss_snapshot, 'capture_baseline', return_value=None),
              patch.object(main.scanThread, 'start') as start,
              patch.object(w, '_warn') as warn,
              patch.object(main, 'build_model_snapshot') as snapshot,
              patch.object(w, '_read_scan_metadata') as read):
            w.matching_workspace.execution_runs = Path(directory)
            c.dual.click()
            w.startScan()
            self.assertIn('Measure X', warn.call_args.args[0])
            snapshot.assert_not_called()
            start.assert_not_called()
            names = ['QL27', 'QT01', 'QT02', 'QT03', 'QT04', 'QT05', 'QT06']
            for p, restored, fresh in (('x', True, True), ('y', True, True),
                                       ('y', False, True), ('y', True, False)):
                ql27 = -.58 if p == 'x' else -.21
                def capture(context, requests):
                    if requests == [('QT05', 'K1')]:
                        raise main.MachineProfileError("QT05 unavailable")
                    fields = [dict(element_id=q, field_name=k, value=ql27 if q == 'QL27' else -.5)
                              for q, k in requests]
                    return SimpleNamespace(as_metadata=lambda: dict(fields=fields))
                snapshot.reset_mock()
                snapshot.side_effect = capture
                c.capture_buttons[p].click()
                w.startScan()
                self.assertIsNone(c.capture_group.checkedButton())
                self.assertNotIn(p, c.inputs)
                self.assertEqual(w.pending_scan_metadata['dual_scan_plane'], p)
                requested = [q for call in snapshot.call_args_list for q, k in call.args[1]]
                self.assertEqual(requested, names if p == 'x' else names[:5])
                if p == 'x':
                    self.assertIn('QT05', w.pending_scan_metadata['model_snapshot']['optional_k1_errors'])
                c.capture_buttons['y' if p == 'x' else 'x'].click()
                data = dict(w.pending_scan_metadata, fit_summary={
                    axis+'plane': dict(status='valid', beta=3, alpha=1, emittance=.01) for axis in 'xy'})
                if not fresh:
                    data['dual_scan_id'] = 'another-scan'
                read.return_value = data
                w.scan.terminal_result['restored'] = restored
                w._scan_result_ready = True
                w._on_scan_finished()
                self.assertEqual(p in c.inputs, restored and fresh)
                self.assertEqual(c.inputs['x'].overrides['QL27']['K1'], -.58)
                self.assertNotIn('QT05', c.inputs['x'].overrides)
                self.assertIn('QT06', c.inputs['x'].overrides)
                if p in c.inputs:
                    self.assertEqual(c.inputs[p].overrides['QL27']['K1'], ql27)

    def test_optional_real_full_line_snapshot_precedes_scan_and_loads_into_matching(self):
        self.assertTrue(self.window.full_line_checkbox.isChecked())
        self.assertFalse(self.window.full_line_checkbox.isEnabled())
        with (patch.dict(os.environ, HALF_LINAC_MACHINE_ID='half', HALF_LINAC_CONTROL_BACKEND='real'),
              patch.object(main.epics.ca, 'use_initial_context') as attach,
              patch.object(main.epics, 'caget_many') as batch,
              patch.object(main.epics, 'PV'),
              patch.object(main, 'require_workflow_write_allowed'),
              patch.object(main.scanThread, 'start'),
              TemporaryDirectory() as directory):
            w = main.myWindow()
            self.addCleanup(w.close)
            w.beam_image_timer.stop()
            self.assertFalse(w.full_line_checkbox.isChecked())
            self.assertTrue(w.full_line_checkbox.isEnabled())
            w.comboBox_4.setCurrentText("PRF09")
            w.comboBox.setCurrentText("QT02")
            self.pv.return_value = .62
            w.refresh_current_beam_image_fit = Mock(return_value=True)
            w._scan_archive_dir = Mock(return_value=Path(directory))
            w._scan_latest_dir = Mock(return_value=Path(directory)/'latest')
            w._warn = Mock()
            w.startScan()
            w._warn.assert_not_called()
            self.assertIsNone(w.scan.capture_line)
            self.assertFalse(w.full_line_checkbox.isEnabled())
            w._on_scan_finished()
            batch.assert_not_called()
            w.full_line_checkbox.click()
            w.startScan()
            worker = w.scan
            self.assertEqual(worker.capture_line, "ALL_MAIN")
            local = worker.model_snapshot_metadata
            local_pvs = {f["source_pv"] for f in local["fields"]}
            self.assertEqual({f["element_id"] for f in local["fields"]}, {"QT02", "QT03", "QT04"})
            batch.assert_not_called()
            attach.assert_not_called()

            def extra(pvs, **kwargs):
                attach.assert_called_once_with()
                self.assertFalse(local_pvs.intersection(pvs))
                self.assertEqual(len(pvs), 60)
                return [None] + [-.5812314] * (len(pvs)-1)

            batch.side_effect = extra
            worker.scan_strategy = "grid"
            with patch.object(worker, "_run_grid_scan", side_effect=worker.stop) as scan:
                worker._run_scan_locked()
                scan.assert_called_once()
            batch.assert_called_once()
            w._warn.assert_not_called()
            data = json.loads((worker.scan_run_dir/'metadata.json').read_text())
            full = data["full_line_snapshot"]
            self.assertEqual(data["model_snapshot"], local)
            self.assertEqual(len(full["fields"]), 62)
            self.assertEqual(full["line"], "ALL_MAIN")
            self.assertIn("62/63", w.full_line_status.text())
            missing, = full["k1_errors"]
            self.assertIn(missing, w.full_line_status.toolTip())
            data["fit_summary"] = {p+"plane": dict(status="valid", beta=3, alpha=1, emittance=.01)
                                   for p in "xy"}
            self.pv.reset_mock()
            matching = w.matching_workspace
            matching.import_inputs(data)
            self.assertEqual(matching.overrides()["QL27"]["K1"], -.5812314)
            self.assertEqual(matching.overrides()["QT02"]["K1"], .62)
            self.assertNotIn("K1", matching.overrides().get(missing, {}))
            self.assertFalse(matching.manual_quads)
            matching.combine.set_source("x", data)
            self.assertEqual(matching.combine.inputs["x"].overrides["QL27"]["K1"], -.5812314)
            self.pv.assert_not_called()
            batch.assert_called_once()

    def test_scan_completion_respects_other_workspaces_and_stops(self):
        w = self.window
        with patch.object(w, '_read_scan_metadata', return_value={}):
            for mode, page, expected in (
                ('stopping', w.X_Plane, w.scan_view),
                ('scan', w.multi_screen_workspace, w.scan_view),
                ('scan', w.X_Plane, w.tab_2),
            ):
                w.tabWidget.setCurrentWidget(page)
                w.scan_mode = mode
                w._scan_result_ready = True
                w._on_scan_finished()
                self.app.processEvents()
                self.assertIs(w.tabWidget.currentWidget(), page)
                self.assertIs(w.scan_views.currentWidget(), expected)
                self.assertEqual(w.scan_view_group.checkedId(), w.scan_views.currentIndex())

    def test_open_archive_shows_saved_fit_without_reusing_previous_curves(self):
        w = self.window
        paras = w.get_setting()
        paras.scan_strategy = 'grid'
        paras.model_snapshot_metadata = {'fields': []}
        metadata = w._scan_metadata_from_paras(paras)
        plane = dict(status='valid', emittance=.002, normalized_emittance=7, beta=10, alpha=0, gamma=.1)
        metadata['fit_summary'] = {'leastSquares': dict(method='leastSquares', status='valid',
                                                       xplane=plane, yplane=plane)}
        w.widget_2.axes.plot([1, 2], [3, 4])
        w.lineEdit_11.setText('old')
        with TemporaryDirectory() as tmp:
            path = Path(tmp) / 'scanResults.txt'
            path.write_text('1 .2 .3\n2 .3 .4\n')
            w._metadata_path_for_results(path).write_text(json.dumps(metadata))
            with (patch.object(w, '_scan_archive_dir', return_value=path.parent),
                  patch.object(main.QFileDialog, 'getOpenFileName', return_value=(str(path), '')),
                  patch.object(main.scanThread, 'start') as start):
                w._load_scan_archive()
                start.assert_not_called()
        self.assertIs(w.scan_views.currentWidget(), w.tab_2)
        self.assertFalse(w.widget_2.axes.lines)
        self.assertEqual(w.lineEdit_11.text(), '')
        self.assertEqual(w.lineEdit_4.text(), '0.002')
        self.assertEqual(w.lineEdit_41.text(), '0.002')
        w.scan_points_table.item(0, 0).setCheckState(main.Qt.Unchecked)
        self.assertIn('Recalculate', w.scan_fit_notice.text())
        w._restore_all_scan_points()
        self.assertEqual(w.scan_fit_notice.text(), '')

    def test_enabling_auto_refresh_reads_immediately(self):
        w = self.window
        w.tabWidget.setCurrentWidget(w.X_Plane)
        w._beam_image_auto_refresh_ready = True
        w.beam_image_auto_refresh_checkbox.setChecked(False)
        with patch.object(w, 'refresh_current_beam_image_fit') as refresh:
            w.beam_image_auto_refresh_checkbox.setChecked(True)
            refresh.assert_called_once_with(show_warning=False)

    def test_default_and_rms_preview_and_scan_use_the_same_width(self):
        w = self.window
        self.assertEqual(w._beam_width_method(), 'Gaussian fit')
        gaussian_paras = w.get_setting()
        image = self.image(gaussian_paras)
        self.pv.side_effect = lambda pv, *args, **kwargs: image.ravel() if pv == gaussian_paras.flagImagePV else None
        self.assertTrue(w.refresh_current_beam_image_fit(gaussian_paras))
        gaussian = w.latest_beam_fit_result
        w.beam_width_method_combo.setCurrentIndex(1)
        paras = w.get_setting()
        self.assertEqual(paras.beam_width_method, 'RMS moments')
        w.beam_image_overlays = True
        self.assertTrue(w.refresh_current_beam_image_fit(paras))
        rms = w.latest_beam_fit_result
        self.assertGreater(rms.sigx_mm, gaussian.sigx_mm * 1.4)
        self.assertIn('RMS moments', w.beam_fit_summary_label.text())
        self.assertIsNone(rms.x_projection.fitted_projection)
        paras.recal = False
        paras.samples = 1
        paras.settle_time = paras.sample_interval = 0
        paras.scan_strategy = 'grid'
        worker = main.scanThread(paras)
        worker.k1l, worker.sigxl, worker.sigyl = [], [], []
        observation = worker._acquire_k1(0)
        self.assertAlmostEqual(observation.sigx, rms.sigx_mm)
        self.assertAlmostEqual(observation.sigy, rms.sigy_mm)
        self.assertEqual(w._scan_metadata_from_paras(paras)['beam_width_method'], 'RMS moments')

    def test_windowed_rms_preview_scan_and_restore(self):
        w = self.window
        method = 'Windowed RMS ±4σ'
        w.beam_image_vmin = .02
        w.fit_intensity_checkbox.setChecked(True)
        w.beam_width_method_combo.setCurrentIndex(w.beam_width_method_combo.findData(method))
        self.assertFalse(w.fit_intensity_checkbox.isEnabled())
        self.assertFalse(w.fit_intensity_checkbox.isChecked())
        paras = w.get_setting()
        self.assertIsNone(paras.fit_vmin)
        image = self.image(paras)
        self.pv.side_effect = lambda pv, *args, **kwargs: image.ravel() if pv == paras.flagImagePV else None
        self.assertTrue(w.refresh_current_beam_image_fit(paras))
        fit = w.latest_beam_fit_result
        self.assertTrue(fit.valid, fit.message)
        self.assertIn('Span X', w.beam_fit_summary_label.text())
        self.assertIn('±3 / 4 / 5 / 6', w.beam_fit_summary_label.toolTip())
        paras.recal = False
        paras.samples = 1
        paras.settle_time = paras.sample_interval = 0
        paras.scan_strategy = 'grid'
        paras.model_snapshot_metadata = {'fields': []}
        archive = TemporaryDirectory()
        self.addCleanup(archive.cleanup)
        paras.scan_archive_dir = Path(archive.name) / 'runs'
        paras.scan_latest_dir = Path(archive.name) / 'latest'
        paras.scan_metadata = w._scan_metadata_from_paras(paras)
        worker = main.scanThread(paras)
        worker.k1l, worker.sigxl, worker.sigyl = [], [], []
        observation = worker._acquire_k1(0)
        self.assertAlmostEqual(observation.sigx, fit.sigx_mm)
        self.assertAlmostEqual(observation.sigy, fit.sigy_mm)
        self.assertEqual(worker.point_quality[0]['y']['windowed_rms'], fit.y_projection.window_diagnostics)
        worker._write_scan_results([[0, observation.sigx, observation.sigy]])
        metadata = json.loads(worker.scan_metadata_paths[-1].read_text())
        self.assertEqual(metadata['point_quality'], worker.point_quality)
        w.beam_width_method_combo.setCurrentIndex(0)
        self.assertTrue(w.fit_intensity_checkbox.isEnabled())
        self.assertFalse(w.beam_fit_summary_label.toolTip())
        w._apply_scan_metadata_to_controls(metadata, 'test archive')
        self.assertEqual(w._beam_width_method(), method)
        self.assertFalse(w.fit_intensity_checkbox.isEnabled())

    def test_archives_restore_method_and_old_archives_default_to_gaussian(self):
        w = self.window
        paras = w.get_setting()
        paras.scan_strategy = 'grid'
        paras.model_snapshot_metadata = {'fields': []}
        metadata = w._scan_metadata_from_paras(paras)
        metadata['beam_width_method'] = 'RMS moments'
        w._apply_scan_metadata_to_controls(metadata, 'test archive')
        self.assertEqual(w._beam_width_method(), 'RMS moments')
        del metadata['beam_width_method']
        w._apply_scan_metadata_to_controls(metadata, 'legacy archive')
        self.assertEqual(w._beam_width_method(), 'Gaussian fit')
        w._validate_scan_metadata(metadata, metadata, 'legacy archive')
        expected = dict(metadata, beam_width_method='RMS moments')
        with self.assertRaisesRegex(RuntimeError, 'cannot be converted'):
            w._validate_scan_metadata(metadata, expected, 'legacy archive')

    def test_recalculate_redraws_both_error_bars_from_enabled_samples(self):
        w = self.window
        w.lineEdit_10.setText('3')
        paras = w.get_setting()
        paras.scan_strategy = 'grid'
        paras.model_snapshot_metadata = {
            'fields': [{'element_id': paras.quad_name, 'field_name': 'L', 'value': 1.0}]
        }
        w.loaded_scan_metadata = w._scan_metadata_from_paras(paras)
        for k1 in (-2, -1, 0, 1, 2):
            for width in (.10, .12, .40 if k1 == 0 else .11):
                sigma = width + np.sqrt(.11**2 + .01 * k1**2 + .003 * k1) - .11
                w._append_scan_point(k1, sigma, 2 * sigma)

        def transfer_map(*args, k1=0, **kwargs):
            matrix = np.eye(4)
            matrix[0, 0], matrix[2, 2] = 1 - k1, 1 + k1
            matrix[0, 1] = matrix[2, 3] = 1
            return matrix

        def recalculate():
            w.recalculate()
            w.scan.run()
            w._on_scan_finished()
            warn.assert_not_called()
            return [widget.axes.collections[0].get_segments() for widget in (w.widget_2, w.widget_9)]

        with (
            patch.object(w, '_require_model_backend_available', return_value=True),
            patch.object(w, '_warn') as warn,
            patch.object(main.scanThread, 'start'),
            patch.object(main.scanThread, '_sleep_or_stop', return_value=True),
            patch.object(main, 'transfer') as transfer,
        ):
            transfer.return_value.get_lattice_float.return_value = 1.0
            transfer.return_value.get_map.side_effect = transfer_map
            original = recalculate()
            self.app.processEvents()
            self.assertIs(w.scan_views.currentWidget(), w.tab_2)
            w.scan_points_table.selectRow(8)
            w._exclude_selected_scan_points()
            self.assertIn('Recalculate', w.scan_fit_notice.text())
            updated = recalculate()
            self.assertEqual(w.scan_fit_notice.text(), '')
            for before, after, scale in zip(original, updated, (1, 4)):
                self.assertEqual(len(after), 5)
                self.assertLess(np.ptp(after[2][:, 1]), np.ptp(before[2][:, 1]))
                # (.11 mm)² ± 2 × .11 mm × .01 mm, with double the width in Y.
                np.testing.assert_allclose(after[2][:, 1], scale * np.array([.0099, .0143]))
                np.testing.assert_allclose(after[3], before[3])
            w._restore_all_scan_points()
            np.testing.assert_allclose(recalculate(), original)

            # The middle sample is rejected in X only. Removing the first
            # sample must leave X with just the last sample, and Y with two.
            quality = [{'k1': k1, 'x': {'usable': i != 7}, 'y': {'usable': True}}
                       for i, (k1, _, _) in enumerate(w._enabled_scan_points())]
            w.loaded_scan_metadata.update(
                scan_strategy='adaptive_quality', point_quality=quality,
                adaptive_result={'x_range': [-2, 2], 'y_range': [-2, 2]},
            )
            w.scan_points_table.selectRow(6)
            w._exclude_selected_scan_points()
            x, y = recalculate()
            np.testing.assert_allclose(x[2][:, 1], [.40**2, .40**2])
            self.assertAlmostEqual(np.mean(y[2][:, 1]), (.12 + .40)**2)

    def test_save_raw_frames_retains_the_frame_that_aborts_a_grid_scan(self):
        w = self.window
        self.assertFalse(w.save_raw_frames_checkbox.isChecked())
        w.save_raw_frames_checkbox.setChecked(True)
        raw = np.full(np.prod(w.get_setting().flag_pixel_shape), 7, dtype=np.int16)

        with TemporaryDirectory() as directory:
            root = Path(directory)
            with (
                patch.object(w, '_scan_archive_dir', return_value=root / 'runs'),
                patch.object(w, '_scan_latest_dir', return_value=root / 'latest'),
                patch.object(w, '_require_model_backend_available', return_value=True),
                patch.object(w, '_prepare_emit_model_snapshot'),
                patch.object(w, 'refresh_current_beam_image_fit', return_value=True),
                patch.object(w, '_warn') as warn,
                patch.object(main.scanThread, 'start'),
            ):
                w.scan_view_group.button(1).click()
                w.startScan()
                self.assertIs(w.scan_views.currentWidget(), w.scan_view)
                worker = w.scan
                worker.settle_time = 0
                self.pv.side_effect = lambda pv, **kwargs: {
                    worker.quadPV: 0.0,
                    worker.flagImagePV: raw,
                }.get(pv)
                worker.run()
                w._on_scan_finished()

            self.assertIn('Flag image fit failed', warn.call_args.args[0])
            self.assertTrue(worker.terminal_result['restored'])
            self.assertFalse((root / 'latest' / 'scanResults.txt').exists())
            run_dir, = (root / 'runs' / 'quad_scan').iterdir()
            metadata = json.loads((run_dir / 'metadata.json').read_text())
            index = run_dir / metadata['raw_frame_index']
            record = json.loads(index.read_text())
            self.assertEqual((record['k1'], record['sample'], record['attempt']), (worker.k1_from, 1, 1))
            self.assertEqual(record['fit_status'], 'fit_failed')
            self.assertIn('beam contrast', record['fit_error_x'])
            with np.load(index.parent / record['file'], allow_pickle=False) as saved:
                np.testing.assert_array_equal(saved['raw'], raw, strict=True)
            with (run_dir / metadata['beam_sizes_file']).open(newline='') as handle:
                row, = csv.DictReader(handle)
            self.assertEqual(row['sample'], '1')
            self.assertEqual(row['local_sigx_mm'], '')
            self.assertIn(str(index.parent), w.scan_progress.toolTip())

    def test_scan_archives_both_size_sources_with_optional_pvs(self):
        plane = SimpleNamespace(status='valid', ex=0.1, exn=1.0, beta=1.0, alpha=0.0, gamma=1.0)
        for source in ('local_fit', 'published_size'):
            with self.subTest(source=source), TemporaryDirectory() as directory:
                root = Path(directory)
                paras = self.window.get_setting()
                paras.recal = False
                paras.beam_size_source = source
                paras.scan_strategy = 'grid'
                paras.k1_steps, paras.samples = 2, 2
                paras.settle_time = paras.sample_interval = 0
                paras.archive_beam_sizes = True
                paras.flagSigxPV = 'TEST:SIGX'
                paras.flagSigyPV = 'TEST:SIGY' if source == 'published_size' else None
                paras.scan_metadata = self.window._scan_metadata_from_paras(paras)
                paras.scan_archive_dir = root / 'runs'
                paras.scan_latest_dir = root / 'latest'
                raw = self.image(paras).ravel()
                x_values = iter(
                    (1.25, TimeoutError(), np.nan, 1.5) if source == 'local_fit' else (1.25,) * 4
                )

                def read(pv, **kwargs):
                    if pv == paras.flagSigxPV:
                        value = next(x_values)
                        if isinstance(value, TimeoutError):
                            raise value
                        return value
                    return {paras.quadPV: 0.0, paras.flagImagePV: raw, 'TEST:SIGY': 2.5}.get(pv)

                self.pv.side_effect = read
                worker = main.scanThread(paras)
                worker.skip_parabolic = True
                with patch.object(worker, 'leastSquare', return_value=(plane, plane)):
                    worker.run()
                self.assertNotIn('error', worker.terminal_result)

                run_dir, = (root / 'runs').iterdir()
                self.assertFalse((run_dir / 'frames').exists())
                metadata = json.loads((run_dir / 'metadata.json').read_text())
                self.assertEqual(metadata['beam_sizes_file'], 'beam_sizes.csv')
                self.assertEqual(metadata['beam_size_source'], source)
                with (run_dir / 'beam_sizes.csv').open(newline='') as handle:
                    rows = list(csv.DictReader(handle))
                self.assertEqual([row['sample'] for row in rows], ['1', '2', '1', '2'])
                if source == 'local_fit':
                    self.assertEqual([row['published_sigx_mm'] for row in rows], ['1.25', '', '', '1.5'])
                    self.assertEqual([row['published_sigy_mm'] for row in rows], [''] * 4)
                else:
                    self.assertEqual([row['published_sigx_mm'] for row in rows], ['1.25'] * 4)
                    self.assertEqual([row['published_sigy_mm'] for row in rows], ['2.5'] * 4)
                self.assertTrue(all(float(row['local_sigx_mm']) > 0 for row in rows))
                results = np.loadtxt(run_dir / 'scanResults.txt')
                self.assertEqual(results.shape, (4, 3))
                np.testing.assert_array_equal(results, np.loadtxt(root / 'latest' / 'scanResults.txt'))
                prefix = 'local' if source == 'local_fit' else 'published'
                columns = ('k1', f'{prefix}_sigx_mm', f'{prefix}_sigy_mm')
                np.testing.assert_array_equal(results, [
                    [float(row[column]) for column in columns] for row in rows
                ])

    def test_published_sizes_feed_scan_even_when_the_image_is_unavailable(self):
        w = self.window
        self.assertEqual(w._beam_size_source(), 'local_fit')
        w.beam_size_source_combo.setCurrentIndex(w.beam_size_source_combo.findData('published_size'))
        paras = w.get_setting()
        paras.recal = False
        paras.samples = 1
        paras.settle_time = paras.sample_interval = 0
        paras.scan_strategy = 'grid'
        paras.flagSigxPV, paras.flagSigyPV = 'TEST:SIGX', 'TEST:SIGY'
        values = {paras.flagSigxPV: 1.25, paras.flagSigyPV: 2.5,
                  paras.flagImagePV: self.image(paras).ravel()}
        self.pv.side_effect = lambda pv, **kwargs: values.get(pv)
        self.assertTrue(w.refresh_current_beam_image_fit(paras))
        self.assertNotAlmostEqual(w.latest_beam_fit_result.sigx_mm, 1.25)
        self.assertIn('Scan input', w.beam_size_pv_source_label.text())

        del values[paras.flagImagePV]
        self.assertTrue(w.refresh_current_beam_image_fit(paras))
        self.assertEqual(w.beam_size_pv_sigx_label.text(), '1.250')
        worker = main.scanThread(paras)
        worker.k1l, worker.sigxl, worker.sigyl = [], [], []
        observation = worker._acquire_k1(0)
        self.assertEqual((observation.sigx, observation.sigy), (1.25, 2.5))
        self.assertEqual((worker.sigxl, worker.sigyl), ([1.25], [2.5]))
        self.pv.assert_any_call(paras.flagSigxPV, timeout=0.05, use_monitor=False)

    def test_invalid_published_size_does_not_fall_back_to_local_fit(self):
        w = self.window
        w.beam_size_source_combo.setCurrentIndex(w.beam_size_source_combo.findData('published_size'))
        paras = w.get_setting()
        paras.recal = False
        paras.samples = 1
        paras.settle_time = paras.sample_interval = 0
        paras.scan_strategy = 'grid'
        paras.flagSigxPV, paras.flagSigyPV = 'TEST:SIGX', 'TEST:SIGY'
        values = {paras.flagSigxPV: 1.25, paras.flagSigyPV: np.nan,
                  paras.flagImagePV: self.image(paras).ravel()}
        self.pv.side_effect = lambda pv, **kwargs: values.get(pv)
        self.assertFalse(w.refresh_current_beam_image_fit(paras, show_warning=False))
        self.assertTrue(w.latest_beam_fit_result.valid)
        self.assertEqual(w.beam_size_pv_status_label.text(), 'Incomplete')
        worker = main.scanThread(paras)
        worker.k1l, worker.sigxl, worker.sigyl = [], [], []
        with self.assertRaisesRegex(RuntimeError, 'published size unavailable or invalid'):
            worker._acquire_k1(0)
        self.assertEqual(worker.k1l, [])

    def test_adaptive_scan_retries_an_invalid_published_size(self):
        paras = self.window.get_setting()
        paras.beam_size_source = 'published_size'
        paras.recal = False
        paras.samples = 1
        paras.settle_time = paras.sample_interval = 0
        paras.scan_strategy = 'adaptive'
        paras.adaptive_config = SimpleNamespace(max_retries=1)
        worker = main.scanThread(paras)
        worker.k1l, worker.sigxl, worker.sigyl = [], [], []
        with patch.object(main, '_read_optional_size_pvs', side_effect=[(None, 2.5), (1.25, 2.5)]) as read:
            observation = worker._acquire_k1(0, adaptive=True)
        self.assertEqual(read.call_count, 2)
        self.assertEqual((observation.sigx, observation.sigy), (1.25, 2.5))
        self.assertEqual(worker.k1l, [0])

    def test_archive_restores_size_source_and_legacy_archives_use_local_fit(self):
        w = self.window
        paras = w.get_setting()
        paras.scan_strategy = 'grid'
        paras.beam_size_source = 'published_size'
        paras.model_snapshot_metadata = {'fields': []}
        metadata = w._scan_metadata_from_paras(paras)
        self.assertEqual(metadata['beam_size_source'], 'published_size')
        w._apply_scan_metadata_to_controls(metadata, 'test archive')
        self.assertEqual(w.get_setting().beam_size_source, 'published_size')
        w._validate_scan_metadata(metadata, dict(metadata, beam_width_method='RMS moments'), 'test archive')
        legacy = {key: value for key, value in metadata.items() if key != 'beam_size_source'}
        with self.assertRaisesRegex(RuntimeError, 'size source'):
            w._validate_scan_metadata(legacy, metadata, 'legacy archive')
        w._apply_scan_metadata_to_controls(legacy, 'legacy archive')
        self.assertEqual(w.get_setting().beam_size_source, 'local_fit')

    def test_robust_rms_is_available_for_quad_scan(self):
        w = self.window
        index = w.beam_width_method_combo.findData('Robust RMS moments')
        self.assertGreaterEqual(index, 0)
        w.beam_width_method_combo.setCurrentIndex(index)
        paras = w.get_setting()
        self.assertEqual(paras.beam_width_method, 'Robust RMS moments')
        image = self.image(paras)
        image[5, 7] += 100.0
        self.pv.side_effect = (
            lambda pv, *args, **kwargs: image.ravel()
            if pv == paras.flagImagePV else None
        )
        self.assertTrue(w.refresh_current_beam_image_fit(paras))
        preview = w.latest_beam_fit_result
        self.assertGreater(np.count_nonzero(preview.x_projection.outlier_mask), 0)
        paras.recal = False
        paras.samples = 1
        paras.settle_time = paras.sample_interval = 0
        paras.scan_strategy = 'grid'
        worker = main.scanThread(paras)
        worker.k1l, worker.sigxl, worker.sigyl = [], [], []
        observation = worker._acquire_k1(0)
        self.assertAlmostEqual(observation.sigx, preview.sigx_mm)
        self.assertAlmostEqual(observation.sigy, preview.sigy_mm)
        self.assertEqual(
            w._scan_metadata_from_paras(paras)['beam_width_method'],
            'Robust RMS moments',
        )

    def test_display_limits_only_affect_fit_when_enabled(self):
        w = self.window
        paras = w.get_setting()
        image = self.image(paras)
        self.pv.side_effect = lambda pv, *args, **kwargs: image.ravel() if pv == paras.flagImagePV else None
        w.beam_width_method_combo.setCurrentIndex(1)
        w.beam_image_vmin = 0.04
        w.beam_image_vmax = 0.5
        self.assertTrue(w.refresh_current_beam_image_fit())
        full_width = w.latest_beam_fit_result.sigx_mm
        self.assertIsNone(w.get_setting().fit_vmin)
        w.fit_intensity_checkbox.setChecked(True)
        limited_paras = w.get_setting()
        self.assertEqual(limited_paras.fit_vmin, 0.04)
        self.assertTrue(w.refresh_current_beam_image_fit(limited_paras))
        self.assertLess(w.latest_beam_fit_result.sigx_mm, full_width)
        self.assertEqual(w._scan_metadata_from_paras(limited_paras)['fit_vmin'], 0.04)

    def test_vmin_updates_image_while_field_still_has_focus(self):
        w = self.window
        paras = w.get_setting()
        image = self.image(paras)
        self.pv.side_effect = lambda pv, *args, **kwargs: image.ravel() if pv == paras.flagImagePV else None
        self.assertTrue(w.refresh_current_beam_image_fit(paras))
        w._show_beam_image_display_dialog()
        w.beam_image_vmin_edit.setText('60')
        norm = w.beam_image_widget.axes.images[-1].norm
        self.assertEqual(norm.vmin, 60.0)
        self.assertGreater(norm.vmax, norm.vmin)
        self.assertFalse(w.fit_intensity_checkbox.isChecked())

    def test_background_apply_control_lives_in_manage_dialog(self):
        w = self.window
        w._show_background_dialog()
        self.assertIs(w.beam_image_background_checkbox.parentWidget(), w.background_dialog)
        self.assertIn('Apply background', w.beam_image_background_checkbox.text())
        w.background_dialog.hide()

    def test_display_colorbar_can_be_toggled_without_duplicate_axes(self):
        w = self.window
        paras = w.get_setting()
        image = self.image(paras)
        self.pv.side_effect = lambda pv, *args, **kwargs: image.ravel() if pv == paras.flagImagePV else None
        self.assertTrue(w.refresh_current_beam_image_fit(paras))
        self.assertEqual(len(w.beam_image_widget.fig.axes), 1)
        w._set_beam_image_colorbar_visible(True)
        self.assertEqual(len(w.beam_image_widget.fig.axes), 2)
        w._redraw_latest_beam_image()
        self.assertEqual(len(w.beam_image_widget.fig.axes), 2)
        w._set_beam_image_colorbar_visible(False)
        self.assertEqual(len(w.beam_image_widget.fig.axes), 1)

    def test_method_locked_during_scan_and_enabled_afterwards(self):
        w = self.window
        w.scan = Mock(isRunning=Mock(return_value=True))
        w.scan_mode = 'scan'
        w._update_scan_run_controls()
        self.assertFalse(w.beam_width_method_combo.isEnabled())
        self.assertFalse(w.beam_size_source_combo.isEnabled())
        self.assertFalse(w.save_raw_frames_checkbox.isEnabled())
        w.scan = None
        w.scan_mode = None
        w._update_scan_run_controls()
        self.assertTrue(w.beam_width_method_combo.isEnabled())
        self.assertTrue(w.beam_size_source_combo.isEnabled())
        self.assertTrue(w.save_raw_frames_checkbox.isEnabled())

    def test_sqrt_beta_view_uses_consistent_values_for_curves_marker_and_hover(self):
        w = self.window
        w.latest_twiss_profile = (
            {'element_name': 'QT02', 'distance_m': 1.0, 'element_length_m': 0.4, 'beta': 25.0},
            {'element_name': 'PRF08', 'distance_m': 3.0, 'beta': 36.0},
        )
        w.latest_twiss_design_profile = (
            {'distance_m': 1.0, 'beta': 16.0},
            {'distance_m': 3.0, 'beta': 9.0},
        )
        w.latest_twiss_summary = {'source_element': 'QT02', 'beta0': 100.0}
        axes = w.twiss_plot_widget.axes
        self.assertTrue(w.twiss_metric_buttons['beta'].isChecked())

        w.twiss_metric_buttons['sqrt_beta'].click()

        self.assertEqual(axes.get_ylabel(), '√β (m¹⁄²)')
        lines = {line.get_label(): line for line in axes.lines}
        np.testing.assert_allclose(lines['Current K₁ model'].get_ydata(), [5.0, 6.0])
        np.testing.assert_allclose(lines['Design lattice'].get_ydata(), [4.0, 3.0])
        marker = next(c for c in axes.collections if c.get_label() == 'Measurement: QT02')
        np.testing.assert_allclose(marker.get_offsets(), [[0.6, 10.0]])
        w._handle_twiss_plot_hover(SimpleNamespace(inaxes=axes, xdata=3.0))
        self.assertIn('PRF08 · 3.000 m · √β = 6 m¹⁄²', w.twiss_plot_cursor_label.text())

        w.twiss_metric_buttons['beta'].click()

        self.assertEqual(axes.get_ylabel(), 'β (m)')
        curve = next(line for line in axes.lines if line.get_label() == 'Current K₁ model')
        np.testing.assert_allclose(curve.get_ydata(), [25.0, 36.0])

    def test_quad_scan_diagnostics_buttons_show_key_existing_information(self):
        w = self.window
        self.assertEqual(w.quad_scan_diagnostics_button.text(), 'Diagnostics…')
        self.assertEqual(w.quad_scan_diagnostics_button_y.text(), 'Diagnostics…')

        w._append_scan_point(-1.0, 2.0, 1.0)
        w._append_scan_point(0.0, 1.0, 2.0)
        w._append_scan_point(1.0, 2.0, 3.0)
        w.loaded_scan_metadata = {
            'quad': 'QT03',
            'flag': 'PRF09',
            'model_line': 'ALL_MAIN',
            'model_snapshot': {
                'source': 'live_from_vm',
                'created_at': '2026-10-12T10:00:00+08:00',
                'fields': [
                    {'element_id': 'QT03', 'field_name': 'K1', 'value': -1.25},
                ],
            },
            'point_quality': [
                {
                    'k1': -1.0,
                    'x': {'status': 'usable', 'usable': True},
                    'y': {'status': 'usable', 'usable': True},
                },
                {
                    'k1': 0.0,
                    'x': {'status': 'clipped', 'usable': False},
                    'y': {'status': 'usable', 'usable': True},
                },
            ],
        }
        w.latest_emit_fit_summary = {
            'method': 'leastSquares',
            'status': 'partial',
            'xplane': {
                'status': 'valid',
                'condition_number': 12.0,
                'residual_rms': 0.02,
                'fit_selection': {'points_used': 3, 'points_total': 3},
            },
            'yplane': {
                'status': 'non_physical',
                'condition_number': 20.0,
                'residual_rms': 0.03,
            },
        }

        sections = dict(w._quad_scan_diagnostics_sections())
        self.assertIn('3/3 active samples', sections['Scan Coverage'])
        self.assertIn('X: sampled minimum interior', sections['Scan Coverage'])
        self.assertIn('Y: sampled minimum at scan edge', sections['Scan Coverage'])
        self.assertIn('Worst recorded quality: X · Beam image clipped', sections['Data Quality'])
        self.assertIn('X: Valid · fit points 3/3 · cond 12', sections['Fit Trust'])
        self.assertIn('ε uncertainty / χ²ν: unavailable', sections['Fit Trust'])
        self.assertIn('LIVE_FROM_VM', sections['Model Optics'])
        self.assertIn('QT03.K1=-1.25', sections['Model Optics'])

        with patch.object(main.QDialog, 'exec_', return_value=0) as execute:
            w.quad_scan_diagnostics_button.click()
            w.quad_scan_diagnostics_button_y.click()
        self.assertEqual(execute.call_count, 2)

    def test_optimization_header_button_uses_compact_height(self):
        button = self.window.optimization_button
        button.ensurePolished()
        self.assertTrue(button.property('headerAction'))
        self.assertLessEqual(button.sizeHint().height(), main.HEADER_ACTION_HEIGHT)


if __name__ == '__main__':
    unittest.main()
