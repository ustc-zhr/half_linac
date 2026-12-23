"""Offscreen GUI/scan bridge tests; EPICS is always mocked."""
import os
import sys
import time
from pathlib import Path
from tempfile import TemporaryDirectory
from threading import Event
import unittest
from unittest.mock import patch, Mock

os.environ.setdefault('QT_QPA_PLATFORM', 'offscreen')
os.environ.setdefault('MPLCONFIGDIR', '/tmp/emit-optimization-test-mpl')
from repo_bootstrap import ensure_repo_import_path
ensure_repo_import_path(__file__)
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'src/apps/emit_measure'))
from PyQt5.QtGui import QFont, QFontMetrics, QPalette, QWheelEvent
from PyQt5.QtCore import QPoint, QPointF, Qt, QThread, pyqtSignal, QTimer
from PyQt5.QtTest import QTest
from PyQt5.QtWidgets import QApplication, QLabel, QPushButton, QTableWidget, QTableWidgetItem
from half_linac.src.apps.emit_measure import main
from half_linac.src.apps.emit_measure.measurement_service import ScanChargeMonitor
from half_linac.src.apps.emit_measure.optimization_gui import (
    OptimizationDialog, OptimizationWorker, OptimizationRunReviewDialog,
)
from half_linac.src.apps.emit_measure.optimization import ChargeConstraint, OptimizationConfig, OptimizationSession
from half_linac.src.shared.machine_profile import RuntimeContextWidget, load_app_context
from test_emit_optimization import Device, charged_result, result, single_config


class FakeScan(QThread):
    trigger = pyqtSignal(dict)
    def __init__(self, paras):
        super().__init__()
        self.paras = paras
        self.stopped = False
        self.terminal_result = {'restored': False}
    def run(self):
        # Early fit must NOT release the request.
        self.trigger.emit({'method': 'leastSquares', **result(1)})
        time.sleep(.03)
        self.terminal_result = result(1)
        if self.stopped:
            self.terminal_result['error'] = 'Stopped'
    def stop(self):
        self.stopped = True


class LiveDisplayScan(FakeScan):
    def run(self):
        self.trigger.emit({'method': None, 'k1': 0.25, 'sigx': 1.2, 'sigy': 1.4})
        self.trigger.emit({'method': 'leastSquares', **result(1)})
        self.terminal_result = result(1)


class DialogTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.app = QApplication.instance() or QApplication([])

    def setUp(self):
        patch.object(main.epics, 'caget', return_value=None).start()
        patch.object(main.epics, 'caput', side_effect=AssertionError('Real write forbidden')).start()
        self.addCleanup(patch.stopall)
        with patch.dict(os.environ, HALF_LINAC_MACHINE_ID='half', HALF_LINAC_CONTROL_BACKEND='vm'):
            self.host = main.myWindow()
        self.host.beam_image_timer.stop()
        self.host._beam_image_auto_refresh_ready = False
        self.host._show_optimization()
        self.dialog = self.host.optimization_dialog
        self.addCleanup(self.cleanup)

    def cleanup(self):
        self.dialog.fault = False
        if self.dialog.busy():
            self.dialog.stop()
            self.pump(lambda: not self.dialog.busy())
        self.dialog.unlock_host()
        self.host.close()
        self.dialog.close()

    def pump(self, predicate):
        deadline = time.monotonic() + 5
        while not predicate() and time.monotonic() < deadline:
            self.app.processEvents()
            time.sleep(.005)
        self.app.processEvents()
        self.assertTrue(predicate(), str(self.dialog.session.summary if self.dialog.session else self.dialog.status.text()))

    def test_vm_panel_cannot_write_and_main_selection_unchanged(self):
        selected = self.host.comboBox_4.currentText()
        self.assertFalse(self.dialog.start_button.isEnabled())
        self.assertEqual(self.dialog.selected_names(), [])
        self.assertEqual(self.dialog.variables.rowCount(), 5)
        self.assertTrue(all(not (self.dialog.variables.item(i, 0).flags() & Qt.ItemIsEnabled) for i in range(5)))
        table = self.dialog.variables
        QTest.mouseClick(table.viewport(), Qt.LeftButton, pos=table.visualItemRect(table.item(0, 0)).center())
        self.assertEqual(table.item(0, 0).checkState(), Qt.Unchecked)
        self.dialog.close()
        self.assertEqual(self.host.comboBox_4.currentText(), selected)
        main.epics.caput.assert_not_called()

    def test_runtime_labels_match_measurement_header_in_both_themes(self):
        d = self.dialog
        d.resize(800, 720)
        source = self.host.optimization_button.parentWidget().findChild(RuntimeContextWidget)
        target = d.findChild(RuntimeContextWidget)
        for _ in range(2):
            self.app.processEvents()
            for original, label in ((source.machine_label, target.machine_label),
                                    (source.backend_label, target.backend_label)):
                self.assertEqual(label.text(), original.text())
                self.assertEqual(label.toolTip(), original.toolTip())
                self.assertEqual(label.palette().color(QPalette.WindowText),
                                 original.palette().color(QPalette.WindowText))
                self.assertGreaterEqual(label.width(), label.sizeHint().width())
            d.theme_button.click()

    def test_default_size_and_compact_command_buttons(self):
        d = self.dialog
        screen = self.host.screen().availableGeometry()
        self.assertLessEqual(d.width(), max(d.minimumWidth(), screen.width()))
        self.assertLessEqual(d.height(), max(d.minimumHeight(), screen.height()))
        self.assertTrue(d.other_limit_enabled.isChecked())
        self.assertTrue(d.other_limit.isEnabled())
        for button in (d.read_button, d.start_button, d.stop_button, d.apply_button,
                       d.apply_selected_button, d.restore_button, d.open_run_button):
            self.assertTrue(28 <= button.height() <= 38)
            self.assertFalse(button.autoDefault())
        self.assertEqual(d.advanced_button.height(), 26)

    def test_setup_scroll_keeps_results_and_run_controls_visible(self):
        d = self.dialog

        def rect(widget):
            return widget.rect().translated(widget.mapTo(d, QPoint(0, 0)))

        for size in ((1200, 900), (980, 800), (800, 720)):
            d.resize(*size)
            for index, (settings, table) in enumerate((
                    (d.algorithm_settings, d.table), (d.infobax_page.controls, d.infobax_page.table),
                    (d.multipoint_page.controls, d.multipoint_page.table))):
                with self.subTest(size=size, mode=index):
                    d.tabs.setCurrentIndex(index)
                    self.app.processEvents()
                    self.assertEqual((d.width(), d.height()), size)
                    self.assertEqual(d.apply_selected_button.isVisible(), index == 0)
                    self.assertTrue(settings.isVisible())
                    self.assertTrue(d.scroll_content.isAncestorOf(settings))
                    self.assertLessEqual(d.scroll_content.width(), d.scroll_area.viewport().width())
                    self.assertLess(rect(d.scroll_area).right(), rect(d.tabs).left())
                    self.assertLess(rect(d.tabs).bottom(), rect(d.status).top())
                    self.assertLess(rect(d.read_button).bottom(), rect(d.variables).top())
                    self.assertLess(rect(d.variables).bottom(), rect(d.setup_heading).top())
                    self.assertLess(rect(d.options_panel).bottom(), rect(settings).top())
                    self.assertEqual(d.variables.horizontalScrollBar().maximum(), 0)
                    self.assertEqual(d.variables.verticalScrollBar().maximum(), 0)
                    self.assertTrue(d.tabs.tabBar().rect().contains(d.tabs.tabBar().tabRect(2)))
                    before = [rect(w) for w in (table, d.status, d.start_button)]
                    self.assertTrue(all(d.rect().contains(r) for r in before))
                    scroll = d.scroll_area.verticalScrollBar()
                    if size == (800, 720):
                        self.assertGreater(scroll.maximum(), 0)
                    scroll.setValue(scroll.maximum())
                    self.app.processEvents()
                    self.assertEqual(before, [rect(w) for w in (table, d.status, d.start_button)])
                    for button in (d.start_button, d.stop_button, d.pause_button,
                                   d.apply_button, d.apply_selected_button, d.restore_button):
                        if button.isVisible():
                            self.assertGreaterEqual(button.width(), button.sizeHint().width())
        d.tabs.setCurrentIndex(0)
        d.algorithm.setCurrentIndex(d.algorithm.findData('bo'))
        d.advanced_button.setChecked(True)
        self.app.processEvents()
        self.assertLess(rect(d.bo_settings).bottom(), rect(d.advanced_button).top())
        self.assertLess(rect(d.advanced_button).bottom(), rect(d.bo_advanced).top())

    def test_mode_tabs_fit_their_labels_with_a_small_window_font(self):
        d = self.dialog
        font = d.font()
        font.setPointSize(8)
        d.setFont(font)
        d.resize(800, 720)
        d.tabs.setCurrentIndex(2)
        self.app.processEvents()

        tab_bar = d.tabs.tabBar()
        label_font = tab_bar.font()
        label_font.setPixelSize(12)
        label_font.setWeight(QFont.Bold)
        label_metrics = QFontMetrics(label_font)
        for index in range(tab_bar.count()):
            with self.subTest(label=tab_bar.tabText(index)):
                rect = tab_bar.tabRect(index)
                self.assertTrue(tab_bar.rect().contains(rect))
                self.assertGreater(rect.width(), label_metrics.horizontalAdvance(tab_bar.tabText(index)) + 12)

    def test_expand_results_preserves_settings_and_theme(self):
        d = self.dialog
        d.resize(800, 720)
        d.other_limit.setText('2.5')
        self.app.processEvents()
        width = d.table.width()
        d.setup_button.click()
        self.app.processEvents()
        self.assertFalse(d.scroll_area.isVisible())
        self.assertGreater(d.table.width(), width)
        self.assertTrue(d.status.isVisible())
        old_theme = self.host.current_theme
        d.theme_button.click()
        self.assertNotEqual(self.host.current_theme, old_theme)
        self.assertEqual(d.theme_button.text(), self.host.theme_toggle_button.text())
        d.tabs.setCurrentIndex(1)
        self.assertTrue(d.scroll_area.isVisible())
        d.tabs.setCurrentIndex(0)
        self.assertEqual(d.other_limit.text(), '2.5')
        main.epics.caput.assert_not_called()

    def test_wheel_does_not_edit_search_inputs(self):
        d = self.dialog
        for control, read in ((d.count, d.count.value), (d.minutes, d.minutes.value),
                              (d.algorithm, d.algorithm.currentIndex)):
            control.setFocus()
            before = read()
            event = QWheelEvent(QPointF(5, 5), QPointF(5, 5), QPoint(), QPoint(0, -120),
                                Qt.NoButton, Qt.NoModifier, Qt.NoScrollPhase, False)
            self.app.sendEvent(control, event)
            self.assertEqual(read(), before)
            self.assertFalse(event.isAccepted())
        d.plane.setCurrentIndex(1)
        self.assertIn('εnx', d.other_limit_enabled.text())
        d.count.setValue(30)
        self.assertEqual(d.progress_bar.maximum(), 30)

    def test_host_controls_and_timers_restored_exactly(self):
        button = self.host.pushButton
        before = button.isEnabled()
        self.dialog.lock_host()
        self.assertFalse(button.isEnabled())
        self.assertTrue(self.host.tabWidget.isEnabled())
        self.assertTrue(self.dialog.settings.isEnabled())
        self.dialog.unlock_host()
        self.assertEqual(button.isEnabled(), before)

    def test_unlock_after_scan_replaces_table_items(self):
        table = self.host.scan_points_table
        self.host._append_scan_point(0.1, 1.2, 1.4)
        surviving_table = QTableWidget(1, 1, self.host)
        surviving_item = QTableWidgetItem('Keep')
        surviving_table.setItem(0, 0, surviving_item)
        original_flags = surviving_item.flags()
        original_triggers = table.editTriggers()
        timer = QTimer(self.host)
        timer.start(60000)
        button_enabled = self.host.pushButton.isEnabled()

        self.dialog.lock_host()
        self.assertFalse(timer.isActive())
        self.assertFalse(surviving_item.flags() & Qt.ItemIsEditable)
        self.host._clear_scan_points()
        self.host._append_scan_point(0.2, 1.3, 1.5)
        replacement_flags = table.item(0, 0).flags()
        self.dialog.unlock_host()

        self.assertEqual(table.item(0, 0).flags(), replacement_flags)
        self.assertEqual(surviving_item.flags(), original_flags)
        self.assertEqual(table.editTriggers(), original_triggers)
        self.assertFalse(table.signalsBlocked())
        self.assertFalse(surviving_table.signalsBlocked())
        self.assertEqual(self.host.pushButton.isEnabled(), button_enabled)
        self.assertTrue(timer.isActive())
        self.assertEqual(timer.interval(), 60000)
        self.assertFalse(self.host._optimization_locked)
        for saved in (self.dialog.locked_items, self.dialog.locked_tables,
                      self.dialog.locked_widgets, self.dialog.stopped_timers):
            self.assertEqual(saved, [])
        self.dialog.unlock_host()
        main.epics.caput.assert_not_called()

    def test_real_variable_table_supports_independent_selected_bounds(self):
        ctx = load_app_context('emit_measure', machine_id='half', control_backend='real')
        self.dialog.close()
        self.host.app_context, self.host.machine_profile, self.host.machine_type = ctx, ctx.profile, 'real'
        self.dialog = OptimizationDialog(self.host)
        self.dialog.show()
        self.app.processEvents()
        runtime = self.dialog.findChild(RuntimeContextWidget)
        self.assertEqual(runtime.backend_label.text(), 'Backend: Real Machine')
        self.assertEqual(len(self.dialog.selected_names()), 1)
        self.assertNotIn('QL09', self.dialog.variable_rows)
        table = self.dialog.variables
        ss02 = table.item(self.dialog.variable_rows['SS02'], 0)
        QTest.mouseClick(table.viewport(), Qt.LeftButton, pos=table.visualItemRect(ss02).center())
        self.assertEqual(self.dialog.selected_names(), ['SS01', 'SS02'])
        for name, bounds in (('SS01', ('1', '9')), ('SS02', ('2', '10'))):
            row = self.dialog.variable_rows[name]
            for column, value in zip((3, 4), bounds):
                self.dialog.variables.item(row, column).setText(value)
        variables = {v.element_id: (v.low, v.high) for v in self.dialog.selected_variables()}
        self.assertEqual(variables, {'SS01': (1., 9.), 'SS02': (2., 10.)})
        self.assertIn('2 selected', self.dialog.budget_note.text())
        self.assertIn('More variables', self.dialog.budget_note.text())
        self.dialog.display_initial({'SS01': 5., 'SS02': 6.})
        self.assertEqual(self.dialog.variables.item(self.dialog.variable_rows['SS02'], 2).text(), '6')
        for index in (1, 2, 0):
            self.dialog.tabs.setCurrentIndex(index)
            self.assertEqual({v.element_id: (v.low, v.high) for v in self.dialog.selected_variables()}, variables)
        main.epics.caput.assert_not_called()

    def test_invalid_start_does_not_lock_existing_measurement(self):
        with patch.object(self.dialog, 'error') as error:
            self.dialog.start()
        error.assert_called_once()
        self.assertFalse(getattr(self.host, '_optimization_locked', False))

    def test_solenoid_settle_is_passed_to_session_independently(self):
        from half_linac.src.apps.emit_measure.optimization import OptimizationVariable
        self.assertEqual(self.dialog.solenoid_settle.value(), 2.)
        self.host.lineEdit_24.setText('8')
        self.dialog.solenoid_settle.setValue(6.5)
        self.dialog.algorithm.setCurrentIndex(self.dialog.algorithm.findData('bo'))
        self.dialog.other_limit_enabled.setChecked(False)
        self.dialog.bo_initial_samples.setValue(4)
        self.dialog.bo_acquisition.setCurrentIndex(self.dialog.bo_acquisition.findData('lcb'))
        self.dialog.bo_kappa.setValue(1.75)
        self.dialog.bo_exploration.setValue(.025)
        self.dialog.bo_seed.setValue(12)
        self.dialog.other_limit.setText('3')
        paras = Mock(scan_metadata={}, background_image=None)
        with patch.object(self.dialog, 'selected_variables', return_value=(OptimizationVariable('SS01', 1, 9),)), \
             patch.object(self.host, 'optimization_parameters', return_value=paras), \
             patch.object(self.dialog, 'launch'):
            self.dialog.start()
        self.assertEqual(self.dialog.session.run_dir.parent.parts[-2:], ("optimization", "conventional"))
        self.assertEqual(self.dialog.session.config.settle_time, 6.5)
        self.assertEqual(self.dialog.session.config.algorithm, 'bo')
        self.assertEqual(self.dialog.session.config.bo_initial_samples, 4)
        self.assertEqual(self.dialog.session.config.bo_exploration, .025)
        self.assertEqual(self.dialog.session.config.bo_acquisition, 'lcb')
        self.assertEqual(self.dialog.session.config.bo_kappa, 1.75)
        self.assertEqual(self.dialog.session.config.bo_random_seed, 12)
        self.assertNotIn('charge_monitor', paras.__dict__)
        self.assertIn('Bayesian Optimization', self.dialog.budget_note.text())
        self.assertEqual(self.host.lineEdit_24.text(), '8')
        self.dialog.session.confirmed = True
        self.dialog.solenoid_settle.setValue(7.)
        self.assertFalse(self.dialog.session.confirmed)
        self.assertEqual(self.dialog.session.config.settle_time, 6.5)
        main.epics.caput.assert_not_called()

    def test_other_plane_constraint_can_be_explicitly_disabled(self):
        from half_linac.src.apps.emit_measure.optimization import OptimizationVariable
        self.host.lineEdit_24.setText('8')
        self.dialog.other_limit.setText('')
        self.dialog.other_limit_enabled.setChecked(False)
        self.assertFalse(self.dialog.other_limit.isEnabled())
        self.assertEqual(self.dialog.other_limit.placeholderText(), 'Not limited')
        paras = Mock(scan_metadata={}, background_image=None)
        with patch.object(
                self.dialog, 'selected_variables',
                return_value=(OptimizationVariable('SS01', 1, 9),)), \
             patch.object(self.host, 'optimization_parameters', return_value=paras), \
             patch.object(self.dialog, 'launch'):
            self.dialog.start()
        self.assertIsNone(self.dialog.session.config.other_limit)
        self.assertFalse(
            self.dialog.session.summary['other_plane_constraint']['enabled'])
        main.epics.caput.assert_not_called()

    def test_algorithm_settings_are_dynamic_and_bo_default_tracks_variables(self):
        self.assertIn('2 baseline + 16 search scans + 2 verification', self.dialog.budget_note.text())
        self.assertFalse(self.dialog.rcds_settings.isHidden())
        self.assertTrue(self.dialog.bo_settings.isHidden())
        self.dialog.algorithm.setCurrentIndex(self.dialog.algorithm.findData('bo'))
        self.assertTrue(self.dialog.rcds_settings.isHidden())
        self.assertFalse(self.dialog.bo_settings.isHidden())
        self.assertEqual(self.dialog.bo_initial_samples.value(), 3)
        self.assertEqual(self.dialog.algorithm.count(), 2)
        self.assertTrue(self.dialog.constrained_ei.isVisible())
        self.dialog.other_limit_enabled.setChecked(False)
        self.dialog.advanced_button.setChecked(True)
        self.assertFalse(self.dialog.bo_acquisition.isHidden())
        self.assertFalse(self.dialog.bo_exploration.isHidden())
        self.assertTrue(self.dialog.bo_kappa.isHidden())
        self.dialog.bo_acquisition.setCurrentIndex(self.dialog.bo_acquisition.findData('lcb'))
        self.assertTrue(self.dialog.bo_exploration.isHidden())
        self.assertFalse(self.dialog.bo_kappa.isHidden())
        self.dialog.ict2_enabled.setChecked(True)
        self.assertIn('1 baseline + 18 search scans + 1 verification', self.dialog.budget_note.text())
        self.assertTrue(self.dialog.bo_acquisition.isHidden())
        self.assertFalse(self.dialog.bo_exploration.isHidden())
        self.assertFalse(self.dialog.bo_advanced.isHidden())
        self.assertTrue(self.dialog.constrained_ei.isVisible())
        self.dialog.ict2_enabled.setChecked(False)
        self.assertEqual(self.dialog.bo_acquisition.currentData(), 'lcb')
        self.assertTrue(self.dialog.bo_kappa.isVisible())
        self.dialog.bo_initial_samples.setValue(8)
        self.dialog.variables.item(0, 0).setCheckState(Qt.Unchecked)
        self.assertEqual(self.dialog.bo_initial_samples.value(), 8)
        self.dialog.count.setValue(7)
        self.assertIn('exceed the search budget', self.dialog.budget_note.text())
        self.dialog.bo_initial_samples.setValue(6)
        self.assertNotIn('exceed the search budget', self.dialog.budget_note.text())
        self.dialog.algorithm.setCurrentIndex(self.dialog.algorithm.findData('rcds'))
        self.assertFalse(self.dialog.rcds_settings.isHidden())
        self.assertTrue(self.dialog.bo_settings.isHidden())

    def test_switching_back_to_constrained_bo_reveals_both_constraints(self):
        dialog = self.dialog
        dialog.resize(800, 720)
        dialog.algorithm.setCurrentIndex(dialog.algorithm.findData('bo'))
        dialog.ict1_enabled.setChecked(True)
        dialog.other_limit.setText('3.5')
        dialog.ict1_limit.mode.setCurrentIndex(dialog.ict1_limit.mode.findData('retention'))
        dialog.ict1_limit.retention.setValue(93.)
        self.app.processEvents()

        dialog.tabs.setCurrentIndex(1)
        self.app.processEvents()
        self.assertFalse(dialog.other_limit.isVisible())
        self.assertFalse(dialog.ict1_limit.isVisible())
        scroll = dialog.scroll_area.verticalScrollBar()
        scroll.setValue(scroll.maximum())

        dialog.tabs.setCurrentIndex(0)
        self.app.processEvents()
        for control in (dialog.other_limit, dialog.ict1_limit, dialog.ict2_enabled, dialog.ict2_limit):
            self.assertEqual(control.visibleRegion().boundingRect().height(), control.height())
        self.assertEqual(dialog.other_limit.text(), '3.5')
        self.assertEqual(dialog.ict1_limit.retention.value(), 93.)

    def test_constrained_bo_settings_prepare_selected_monitors(self):
        from half_linac.src.apps.emit_measure.optimization import OptimizationVariable
        ctx = load_app_context('emit_measure', machine_id='half', control_backend='real')
        self.host.app_context, self.host.machine_profile, self.host.machine_type = ctx, ctx.profile, 'real'
        self.dialog.algorithm.setCurrentIndex(self.dialog.algorithm.findData('bo'))
        self.assertFalse(self.dialog.ict1_enabled.isChecked())
        self.assertFalse(self.dialog.ict1_limit.isEnabled())
        self.dialog.ict1_enabled.setChecked(True)
        self.assertEqual(self.dialog.ict1_limit.mode.currentData(), 'minimum_nc')
        self.assertFalse(self.dialog.ict1_limit.minimum.text())
        self.dialog.ict1_limit.minimum.setText('0.42')
        self.dialog.other_limit.setText('3')
        self.assertFalse(self.dialog.charge_settings.isHidden())
        self.assertFalse(self.dialog.bo_settings.isHidden())
        self.assertFalse(self.dialog.ict2_enabled.isChecked())
        self.assertFalse(self.dialog.ict2_limit.isEnabled())
        for enabled in (False, True):
            with self.subTest(ict2_enabled=enabled):
                self.dialog.ict2_enabled.setChecked(enabled)
                self.assertEqual(self.dialog.ict2_limit.isEnabled(), enabled)
                if enabled:
                    self.dialog.ict2_limit.mode.setCurrentIndex(self.dialog.ict2_limit.mode.findData('retention'))
                    self.dialog.ict2_limit.retention.setValue(91.)
                paras = Mock(scan_metadata={}, background_image=None)
                with patch.object(self.dialog, 'error') as error, \
                     patch.object(self.dialog, 'selected_variables',
                                  return_value=(OptimizationVariable('SS01', 1, 9),)), \
                     patch.object(self.host, 'optimization_parameters', return_value=paras), \
                     patch.object(self.dialog, 'launch'):
                    self.dialog.start()
                self.assertFalse(error.called, error.call_args)
                config = self.dialog.session.config
                self.assertEqual(config.algorithm, 'bo')
                self.assertTrue(config.constrained_bo)
                self.assertEqual(config.charge_constraint.minimum_nc, .42)
                self.assertEqual(paras.charge_monitor['element_id'], 'ICT01')
                self.assertEqual(paras.charge_monitor['pv'], 'IN:BD:ICT1:C')
                self.assertEqual(paras.charge_monitor['unit'], 'nC')
                self.assertEqual(paras.charge_monitor['trim_fraction'], .1)
                if enabled:
                    self.assertAlmostEqual(config.additional_charge_constraints[0].retention, .91)
                    (monitor,) = paras.additional_charge_monitors
                    self.assertEqual(monitor['element_id'], 'ICT02')
                    self.assertEqual(monitor['pv'], 'IN:BD:ICT2:C')
                    scan_paras = self.host.get_setting(show_warning=False)
                    scan_paras.recal = False
                    scan_paras.charge_monitor = paras.charge_monitor
                    scan_paras.additional_charge_monitors = paras.additional_charge_monitors
                    scan = main.scanThread(scan_paras)
                    pvs = {
                        pv: Mock(wait_for_connection=Mock(return_value=True),
                                 get_with_metadata=Mock(return_value={'value': value}))
                        for pv, value in (('IN:BD:ICT1:C', 1.), ('IN:BD:ICT2:C', 2.))
                    }
                    for charge_monitor in scan.charge_monitors:
                        charge_monitor.prepare(lambda pv, **_kwargs: pvs[pv])
                    samples = scan._read_charge_samples()
                    self.assertEqual(samples['charge_sample']['value'], 1.)
                    self.assertEqual(samples['additional_charge_samples']['ICT02']['value'], 2.)
                else:
                    self.assertFalse(config.additional_charge_constraints)
                    self.assertNotIn('additional_charge_monitors', vars(paras))
        main.epics.caput.assert_not_called()

    def test_bo_ict2_only_and_switch_to_rcds(self):
        from half_linac.src.apps.emit_measure.optimization import OptimizationVariable
        d = self.dialog
        d.algorithm.setCurrentIndex(d.algorithm.findData('bo'))
        d.other_limit_enabled.setChecked(False)
        d.bo_acquisition.setCurrentIndex(d.bo_acquisition.findData('lcb'))
        d.ict2_enabled.setChecked(True)
        d.ict2_limit.minimum.setText('0.41')
        ctx = load_app_context('emit_measure', machine_id='half', control_backend='real')
        self.host.app_context, self.host.machine_profile, self.host.machine_type = ctx, ctx.profile, 'real'
        with patch.object(d, 'selected_variables', return_value=(OptimizationVariable('SS01', 1, 9),)), \
             patch.object(self.host, 'optimization_parameters', side_effect=lambda *_a, **_kw: Mock(
                 scan_metadata={}, background_image=None)), patch.object(d, 'launch'), patch.object(d, 'error') as error:
            d.start()
            error.assert_not_called()
            self.assertEqual(d.session.config.bo_acquisition, 'ei')
            self.assertEqual(d.paras.charge_monitor['element_id'], 'ICT02')
            self.assertEqual(d.paras.charge_monitor['pv'], 'IN:BD:ICT2:C')
            self.assertNotIn('additional_charge_monitors', vars(d.paras))
            d.session.confirmed = True
            d.ict1_enabled.setChecked(True)
            self.assertFalse(d.session.confirmed)
            d.algorithm.setCurrentIndex(d.algorithm.findData('rcds'))
            d.start()
            error.assert_not_called()
            self.assertFalse(d.charge_settings.isVisible())
            self.assertFalse(d.session.config.charge_constraints)
            self.assertNotIn('charge_monitor', vars(d.paras))
        main.epics.caput.assert_not_called()

    def test_charge_summary_uses_trimmed_mean_and_rejects_low_coverage(self):
        monitor = ScanChargeMonitor({
            'element_id': 'ICT01', 'channel': 'charge', 'unit': 'nC',
            'trim_fraction': .1, 'minimum_samples': 3, 'minimum_valid_fraction': .8,
        })
        monitor.attempts = 10
        monitor.samples = [
            {'status': 'valid', 'value': value}
            for value in (.1, 1, 1, 1, 1, 1, 1, 1, 1, 10)
        ]
        summary = monitor.summary()
        self.assertEqual(summary['status'], 'valid')
        self.assertEqual(summary['trimmed_each_side'], 1)
        self.assertAlmostEqual(summary['value'], 1.)
        monitor.attempts = 4
        monitor.samples = [{'status': 'valid', 'value': 1.}] * 3
        self.assertEqual(monitor.summary()['status'], 'invalid')

    def test_charge_sampler_rejects_stale_and_nonpositive_values(self):
        monitor = ScanChargeMonitor({
            'element_id': 'ICT01', 'channel': 'charge', 'unit': 'nC',
            'scale': 1., 'stale_timeout_s': 3.,
        })
        monitor.pv = Mock()
        for metadata, error_text in (({'value': 1., 'timestamp': 1.}, 'stale'),
                                     ({'value': 0., 'timestamp': 10.}, 'positive')):
            monitor.pv.get_with_metadata.return_value = metadata
            with patch('half_linac.src.apps.emit_measure.measurement_service.time.time', return_value=10.):
                sample = monitor.read()
            self.assertEqual(sample['status'], 'invalid')
            self.assertIn(error_text, sample['error'])
        main.epics.caput.assert_not_called()

    def test_parameters_follow_main_selection_and_freeze_background(self):
        import numpy as np
        host = self.host
        ctx = load_app_context('emit_measure', machine_id='half', control_backend='real')
        host.app_context, host.machine_profile, host.machine_type = ctx, ctx.profile, 'real'
        host.beam_size_source_combo.setCurrentIndex(host.beam_size_source_combo.findData('published_size'))
        for preset_id in ('emit_ql09_prf03', 'emit_qt02_prf07', 'emit_qt23_prf12'):
            with self.subTest(preset=preset_id):
                preset = host._find_emit_preset(preset_id)
                host._apply_emit_preset(preset)
                host.scan_strategy_combo.setCurrentIndex(host.scan_strategy_combo.findData('adaptive_quality'))
                host.lineEdit_2.setText('123.45')
                host.lineEdit_10.setText('4')
                geometry = host._current_flag_pixel_geometry(preset.flag)
                host.background_image = np.zeros(geometry.shape)
                quad = Mock(initial_k1=0., initial_current=5., initial_readback=5.)
                with patch.object(host, '_prepare_emit_model_snapshot') as snapshot, \
                     patch('half_linac.src.apps.emit_measure.optimization.VerifiedQuadRestore', return_value=quad) as restore, \
                     patch.object(host, '_background_reference_is_usable', return_value=True), \
                     patch.object(host.beam_image_background_checkbox, 'isChecked', return_value=True), \
                     patch.object(main.epics, 'caget', return_value=np.zeros(geometry.shape)):
                    paras = host.optimization_parameters()
                self.assertEqual((paras.quad_name, paras.flag_name), (preset.quad, preset.flag))
                self.assertEqual(paras.scan_strategy, 'adaptive_quality')
                self.assertEqual(host._beam_size_source(), 'published_size')
                self.assertEqual(paras.beam_size_source, 'local_fit')
                self.assertEqual(paras.scan_metadata['beam_size_source'], 'local_fit')
                self.assertEqual(paras.EnergyMeV, 123.45)
                self.assertEqual(paras.samples, 4)
                self.assertEqual(paras.model_line, preset.model_line)
                self.assertEqual(host.comboBox_4.currentText(), preset.flag)
                self.assertEqual(host.comboBox.currentText(), preset.quad)
                self.assertEqual(paras.scan_metadata['initial_quad']['element'], preset.quad)
                restore.assert_called_once_with(ctx, preset.quad)
                snapshot.assert_called_once_with(paras)
                host.background_image[:] = 1
                self.assertTrue(np.all(paras.background_image == 0))
                host.lineEdit_2.setText('200')
                self.assertEqual(paras.EnergyMeV, 123.45)
                self.dialog.refresh_note()
                self.assertIn(f'{preset.quad} → {preset.flag}', self.dialog.context_label.text())
                self.assertEqual(self.dialog.energy.text(), '200')
        main.epics.caput.assert_not_called()

    def test_grid_mode_is_kept_for_optimization(self):
        ctx = load_app_context('emit_measure', machine_id='half', control_backend='real')
        self.host.app_context, self.host.machine_profile, self.host.machine_type = ctx, ctx.profile, 'real'
        self.host.scan_strategy_combo.setCurrentIndex(self.host.scan_strategy_combo.findData('grid'))
        self.assertEqual(self.host._selected_scan_strategy(), 'grid')
        self.dialog.refresh_note()
        self.assertNotIn('Adaptive or Adaptive Quality required', self.dialog.measurement_note.text())
        main.epics.caput.assert_not_called()

    def test_non_solenoid_rejected_before_image_or_quad_reads(self):
        from half_linac.src.apps.emit_measure.optimization import OptimizationVariable
        host = self.host
        ctx = load_app_context('emit_measure', machine_id='half', control_backend='real')
        host.app_context, host.machine_profile, host.machine_type = ctx, ctx.profile, 'real'
        host._apply_emit_preset(host._find_emit_preset('emit_ql09_prf03'))
        main.epics.caget.reset_mock()
        with self.assertRaisesRegex(ValueError, 'select a solenoid'):
            host.optimization_parameters((OptimizationVariable('QL09', 1, 9),))
        main.epics.caget.assert_not_called()
        main.epics.caput.assert_not_called()

    def test_catalog_order_does_not_reject_ss01_for_ql13(self):
        import numpy as np
        from half_linac.src.apps.emit_measure.optimization import OptimizationVariable
        host = self.host
        ctx = load_app_context('emit_measure', machine_id='half', control_backend='real')
        host.app_context, host.machine_profile, host.machine_type = ctx, ctx.profile, 'real'
        host._apply_emit_preset(host._find_emit_preset('emit_ql09_prf03'))
        paras = host.get_setting(show_warning=False)
        paras.quad_name, paras.flag_name = 'QL13', 'PRF04'
        self.assertGreater(ctx.profile.get_element('SS01').order, ctx.profile.get_element('QL13').order)
        quad = Mock(initial_k1=0., initial_current=5., initial_readback=5.)
        with patch.object(host, 'get_setting', return_value=paras), \
             patch.object(host, '_prepare_emit_model_snapshot'), \
             patch('half_linac.src.apps.emit_measure.optimization.VerifiedQuadRestore', return_value=quad), \
             patch.object(main.epics, 'caget', return_value=np.zeros(paras.flag_pixel_shape)):
            frozen = host.optimization_parameters((OptimizationVariable('SS01', 1, 9),))
        self.assertEqual(frozen.quad_name, 'QL13')
        main.epics.caput.assert_not_called()

    def test_delayed_refresh_is_blocked_when_closed_or_optimizing(self):
        self.host._optimization_locked = True
        self.assertFalse(self.host.refresh_current_beam_image_fit())
        self.host._optimization_locked = False
        self.host._closing = True
        self.assertFalse(self.host.refresh_current_beam_image_fit())

    def test_request_waits_for_scan_exit_and_uses_private_archive(self):
        self.dialog.paras = main.structData()
        done = Event()
        request = {'path': Path('/tmp/emit-test-private'), 'done': done}
        with patch.object(main, 'scanThread', FakeScan):
            self.dialog.session = Mock()
            self.dialog.session.cancelled.is_set.return_value = False
            self.dialog.start_measurement(request)
            self.assertFalse(done.is_set())
            self.assertEqual(self.dialog.scan.paras.scan_latest_dir, request['path'] / 'latest')
            self.pump(done.is_set)
        self.assertTrue(request['result']['restored'])
        self.dialog.session = None

    def test_optimization_scan_updates_main_without_switching_to_analysis(self):
        self.dialog.paras = main.structData()
        self.dialog.session = Mock(records=[], cancelled=Mock())
        self.dialog.session.cancelled.is_set.return_value = False
        request = {'path': Path('/tmp/emit-test-live-display'), 'done': Event()}
        self.host.tabWidget.setCurrentWidget(self.host.X_Plane)
        with patch.object(main, 'scanThread', LiveDisplayScan):
            self.dialog.start_measurement(request)
            self.pump(request['done'].is_set)
            self.app.processEvents()
        self.assertEqual(self.host.scan_points_table.rowCount(), 1)
        self.assertTrue(self.host._scan_result_ready)
        self.assertIs(self.host.tabWidget.currentWidget(), self.host.X_Plane)
        self.assertIs(self.host.scan_views.currentWidget(), self.host.scan_view)
        self.assertIn('Optimization measurement complete', self.host.scan_strategy_status_label.text())
        main.epics.caput.assert_not_called()
        self.dialog.session = None

    def test_close_during_scan_waits_for_restore(self):
        temp = TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        device = Device()
        session = OptimizationSession(single_config('SS01', 1, 9, 'x', 3), device, None,
                                      Path(temp.name) / 'run', optimizer=lambda *args: None)
        self.dialog.session = session
        self.dialog.paras = main.structData()
        start = self.dialog.start_measurement
        closed = []
        def start_and_close(request):
            start(request)
            closed.append(self.dialog.close())
        with patch.object(main, 'scanThread', FakeScan), patch.object(self.dialog, 'start_measurement', start_and_close):
            self.dialog.launch()
            self.pump(lambda: not self.dialog.busy())
            self.assertEqual(closed, [False])
            self.assertEqual(device.restores, [5])
            self.assertEqual(session.summary['status'], 'stopped')

    def test_terminal_scan_restore_failure_overrides_fit_success(self):
        paras = self.host.get_setting()
        paras.recal = False
        scan = main.scanThread(paras)
        scan.recal = False
        scan.restore_quad_callback = Mock(side_effect=RuntimeError('QL09 stuck'))
        with patch.object(main.epics, 'caget', return_value=0), \
             patch.object(scan, '_run_grid_scan', side_effect=RuntimeError('stop before model')):
            scan.scan_strategy = 'grid'
            scan.run()
        self.assertFalse(scan.terminal_result['restored'])
        self.assertEqual(scan.terminal_result['restore_error'], 'QL09 stuck')
        main.epics.caput.assert_not_called()

    def test_complete_worker_bridge_preserves_ordinary_latest(self):
        temp = TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        root = Path(temp.name)
        ordinary = root / 'latest'
        ordinary.mkdir()
        sentinel = ordinary / 'scanResults.txt'
        sentinel.write_text('ordinary measurement')
        session = OptimizationSession(single_config('SS01', 1, 9, 'x', 3), Device(), None,
                                      root / 'run', optimizer=lambda fn, *_: fn(3))
        self.dialog.session = session
        self.dialog.paras = main.structData()
        with patch.object(main, 'scanThread', FakeScan):
            self.dialog.launch()
            self.pump(lambda: not self.dialog.busy())
        self.assertEqual(session.summary['status'], 'complete')
        self.assertEqual(len(session.records), 5)
        self.assertIn('X', self.dialog.baseline_value.text())
        self.assertIn('Y', self.dialog.candidate_value.text())
        self.assertIn('X', self.dialog.verification_value.text())
        self.assertTrue(session.summary['restored'])
        self.assertEqual(sentinel.read_text(), 'ordinary measurement')

    def test_apply_selected_confirmation_and_override(self):
        temp = TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        d = self.dialog
        device = Device()
        config = single_config('SS01', 1, 9, 'x', 3, algorithm='bo',
                               charge_constraint=ChargeConstraint(retention=.95))
        def measure(*_):
            return charged_result(device.value, 4, .8) if device.value == 3 else charged_result(device.value)

        session = OptimizationSession(config, device, measure, Path(temp.name) / 'run',
                                      optimizer=lambda fn, *a, **kw: (fn(3), fn(4)))
        self.assertEqual(session.run()['status'], 'complete')
        device.context = self.host.app_context
        self.host.machine_type = 'real'
        d.session = session
        d.show_progress(dict(stage='complete', count=len(session.records), records=session.records))
        d.update_buttons()
        self.assertFalse(d.apply_selected_button.isEnabled())

        def confirm(row, override=False, cancel=False):
            d.table.selectRow(row)
            self.assertTrue(d.apply_selected_button.isEnabled())
            observed = {}
            def respond():
                box = self.app.activeModalWidget()
                buttons = {b.text(): b for b in box.findChildren(QPushButton)}
                observed['default'] = buttons['Cancel'].isDefault()
                observed['title'] = box.windowTitle()
                observed['warning'] = box.acknowledge is not None
                if box.acknowledge is not None:
                    observed['text'] = box.findChild(QLabel, 'optViolations').text()
                    observed['disabled'] = not buttons['Apply Anyway'].isEnabled()
                    box.acknowledge.click()
                if cancel:
                    QTest.keyClick(box, Qt.Key_Return)
                else:
                    buttons['Apply Anyway' if box.acknowledge is not None else 'Apply Selected'].click()
                if box.isVisible():
                    box.reject()
            QTimer.singleShot(0, respond)
            d.apply_selected_button.click()
            self.assertTrue(observed['default'])
            self.assertIn(f'Scan #{row + 1}', observed['title'])
            self.assertEqual(observed['warning'], override)
            if override:
                self.assertTrue(observed['disabled'])
                self.assertIn('εny    4 > 3', observed['text'])
                self.assertIn('ICT01    0.8 < 0.95', observed['text'])
            self.pump(lambda: not d.busy())

        confirm(1, override=True, cancel=True)
        self.assertNotIn('actions', session.summary)
        d.theme_button.click()
        confirm(1, override=True)
        self.assertEqual(device.value, 3)
        self.assertIn('Applied selected scan #2', d.status.text())
        self.assertTrue(d.apply_button.isEnabled())
        confirm(2)
        self.assertEqual(device.value, 4)
        self.assertIn('Applied selected scan #3', d.status.text())
        d.restore_button.click()
        self.pump(lambda: not d.busy())
        self.assertEqual(device.value, 5)
        d.other_limit.setText('9')
        self.assertFalse(d.apply_selected_button.isEnabled())
        self.assertTrue(d.restore_button.isEnabled())
        main.epics.caput.assert_not_called()

    def test_settings_change_invalidates_apply_without_losing_initial(self):
        temp = TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        session = OptimizationSession(single_config('SS01', 1, 9, 'x', 3), Device(), None,
                                      Path(temp.name) / 'run')
        session.confirmed, session.initial = True, (5,)
        self.dialog.session = session
        self.dialog.variables.item(0, 3).setText('2')
        self.assertFalse(session.confirmed)
        self.assertFalse(self.dialog.apply_button.isEnabled())
        self.assertTrue(self.dialog.restore_button.isEnabled())

    def test_completed_result_opens_read_only_diagnostics(self):
        record = {'index': 1, 'stage': 'Baseline', 'archive': '/tmp/measurement_001',
                  'finished_at': 1, 'valid': True, 'feasible': True,
                  'currents': {'SS01': 5.}, 'values': {'x': 1., 'y': 2.}}
        self.dialog._visible_records = [record]
        self.dialog.session = Mock(run_dir=Path('/tmp/run'))
        viewer = Mock()
        with patch('half_linac.src.apps.emit_measure.optimization_gui.MeasurementDiagnosticsDialog',
                   return_value=viewer) as diagnostics:
            self.dialog.open_current_diagnostics(0)
        diagnostics.assert_called_once_with(record, run_dir=Path('/tmp/run'), parent=self.dialog)
        viewer.exec_.assert_called_once_with()
        main.epics.caput.assert_not_called()

    def test_open_run_uses_separate_read_only_viewer(self):
        payload = {'schema_version': 'emit_optimization_v2', 'records': []}
        run_dir = Path('/tmp/optimization_archive')
        viewer = Mock()
        session_before = self.dialog.session
        with patch('half_linac.src.apps.emit_measure.optimization_gui.QFileDialog.getOpenFileName',
                   return_value=(str(run_dir / 'optimization.json'), '')), \
             patch('half_linac.src.apps.emit_measure.optimization_gui.load_optimization_run',
                   return_value=(payload, run_dir)), \
             patch('half_linac.src.apps.emit_measure.optimization_gui.OptimizationRunReviewDialog',
                   return_value=viewer):
            self.dialog.open_run_archive()
        self.assertIs(self.dialog.session, session_before)
        viewer.exec_.assert_called_once_with()
        main.epics.caput.assert_not_called()

    def test_archive_review_restores_both_emittance_curves(self):
        records = [
            {'index': 1, 'valid': True, 'feasible': True, 'values': {'x': 3., 'y': 2.}},
            {'index': 2, 'valid': False, 'values': {}},
            {'index': 3, 'valid': True, 'feasible': False, 'values': {'x': 1., 'y': 4.}},
            {'index': 4, 'stage': 'Candidate'},
        ]
        viewer = OptimizationRunReviewDialog({'records': records}, '/tmp/run', self.dialog)
        self.addCleanup(viewer.close)
        self.assertEqual(viewer.table.rowCount(), 4)
        self.assertEqual(len(viewer.axes.lines), 2)
        for line, label, values in zip(viewer.axes.lines, ('X', 'Y'), ([3., 1.], [2., 4.])):
            self.assertEqual(line.get_label(), label)
            self.assertEqual(list(line.get_xdata()), [1, 3])
            self.assertEqual(list(line.get_ydata()), values)
        viewer.canvas.draw()
        main.epics.caput.assert_not_called()

    def test_archive_review_accepts_target_plane_only_records(self):
        records = [
            {'index': 1, 'valid': True, 'feasible': True,
             'other_plane_constraint_enabled': False, 'values': {'x': 3.}},
            {'index': 2, 'valid': True, 'feasible': True,
             'other_plane_constraint_enabled': False, 'values': {'x': 2.}},
        ]
        viewer = OptimizationRunReviewDialog({'records': records}, '/tmp/run', self.dialog)
        self.addCleanup(viewer.close)
        self.assertEqual(len(viewer.axes.lines), 1)
        self.assertEqual(viewer.axes.lines[0].get_label(), 'X')
        self.assertEqual(list(viewer.axes.lines[0].get_ydata()), [3., 2.])
        self.assertIn('not limited', viewer.table.item(0, 4).text())
        viewer.canvas.draw()

    def test_archive_review_without_valid_measurements(self):
        for records in ([], [{'index': 1, 'valid': False}]):
            with self.subTest(records=records):
                viewer = OptimizationRunReviewDialog({'records': records}, '/tmp/run', self.dialog)
                self.addCleanup(viewer.close)
                self.assertEqual(len(viewer.axes.lines), 0)
                self.assertIn('No valid measurements', viewer.axes.texts[0].get_text())
                viewer.canvas.draw()

    def test_archive_review_restores_charge_curve_and_limit(self):
        records = [
            {'index': 1, 'valid': True, 'feasible': True,
             'values': {'x': 3., 'y': 2.}, 'charge': 1.0},
            {'index': 2, 'valid': True, 'feasible': False,
             'constraint_failures': ['charge_limit'],
             'values': {'x': 2., 'y': 2.}, 'charge': .9},
        ]
        payload = {
            'records': records,
            'charge_constraint': {'minimum': .95, 'unit': 'nC'},
        }
        viewer = OptimizationRunReviewDialog(payload, '/tmp/run', self.dialog)
        self.addCleanup(viewer.close)
        self.assertEqual(viewer.table.columnCount(), 7)
        self.assertIsNotNone(viewer.charge_axes)
        self.assertEqual(len(viewer.charge_axes.lines), 2)
        self.assertEqual(list(viewer.charge_axes.lines[0].get_ydata()), [1., .9])
        viewer.canvas.draw()

        records[0]['additional_charge_summaries'] = {'ICT02': {'value': 1.5}}
        records[1]['additional_charge_summaries'] = {'ICT02': {'value': 1.2}}
        records[1]['constraint_failures'] = ['charge_limit:ICT02']
        payload['additional_charge_constraints'] = {'ICT02': {'minimum': 1.4}}
        dual_viewer = OptimizationRunReviewDialog(payload, '/tmp/run', self.dialog)
        self.addCleanup(dual_viewer.close)
        self.assertEqual(dual_viewer.table.horizontalHeaderItem(5).text(), 'ICT2 (nC)')
        self.assertEqual(dual_viewer.table.item(1, 6).text(), 'ICT2 charge limit exceeded')
        lines = {line.get_label(): list(line.get_ydata()) for line in dual_viewer.charge_axes.lines}
        self.assertEqual(lines['ICT2'], [1.5, 1.2])
        self.assertEqual(lines['ICT2 minimum'], [1.4, 1.4])
        dual_viewer.canvas.draw()


if __name__ == '__main__':
    unittest.main()
