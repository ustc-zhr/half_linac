"""Offline Twiss workspace tests, including asynchronous result invalidation."""
import json
import os
from pathlib import Path
import shutil
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src/apps/emit_measure"))
from PyQt5.QtWidgets import QApplication
from scripts.check_emittance_matching import isolated_model
from half_linac.src.apps.emit_measure import main


class TwissGuiTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.app = QApplication.instance() or QApplication([])

    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.model = isolated_model(self.tmp.name)
        self.pv = patch.object(main.epics, "caget", return_value=None).start()
        patch.object(main.epics, "caput", side_effect=AssertionError).start()
        self.addCleanup(patch.stopall)
        with patch.dict(os.environ, HALF_LINAC_MACHINE_ID="half", HALF_LINAC_CONTROL_BACKEND="vm"):
            self.w = main.myWindow()
        w = self.w
        self.addCleanup(w.close)
        w.tabWidget.setCurrentWidget(w.twiss_tab)
        w.beam_image_timer.stop()
        w._beam_image_auto_refresh_ready = False
        self.errors = []
        w._warn_twiss = self.errors.append
        w._twiss_model = lambda: self.model
        self.path = Path(self.tmp.name)/"results.jsonl"
        w._twiss_results_path = lambda: self.path
        self.full = main.twiss_snapshot.design_snapshot(w.app_context, self.model)
        w.loaded_scan_metadata = dict(quad="QL09", energy_mev=114.15, full_line_snapshot=self.full)
        w.latest_emit_fit_summary = dict(xplane=dict(status="valid", beta=22.11, alpha=6.02, determinant=1e-6))
        self.pv.reset_mock()

    def test_import_edges_and_missing_energy(self):
        w = self.w
        w._use_latest_fit_for_twiss()
        self.assertEqual((w.twiss_edge.currentText(), w.twiss_energy.text()), ("Entrance", "114.15"))
        self.assertEqual(w.twiss_source.currentText(), "Measurement")
        self.assertEqual(float(w.twiss_emit.text()), .001)
        before = w.lineEdit_2.text()
        workspace = w.multi_screen_workspace
        workspace.session = SimpleNamespace(optics=SimpleNamespace(reference_element="QL10"),
                                            preset=None, energy_mev=None, full_line_snapshot=self.full)
        workspace.reconstruction = SimpleNamespace(
            x=SimpleNamespace(beta_m=1., alpha=.1, valid=True, geometric_emittance_m_rad=2e-8))
        w._use_multi_screen_result_for_twiss()
        self.assertEqual(w.comboBox_2.currentText(), "QL10")
        self.assertEqual(w.twiss_edge.currentText(), "Exit")
        self.assertEqual(w.twiss_energy.text(), "")
        self.assertEqual(w.lineEdit_2.text(), before)
        self.assertEqual(float(w.twiss_emit.text()), .02)
        self.pv.assert_not_called()

    def test_frozen_current_and_stale_results(self):
        w = self.w
        w.twiss_source.setCurrentText("Current")
        with patch.object(main.twiss_snapshot, "read_current", return_value=self.full) as read:
            w._read_twiss_source()
            w.twiss_k1_thread.wait(5000)
            self.app.processEvents()
            self.assertFalse(self.errors)
            w._twiss_selection(self.model)
            w._twiss_selection(self.model)
            read.assert_called_once()
        revision = w.twiss_revision
        w.twiss_energy.setText("115")
        w.showTwiss(dict(revision=revision,error="stale"))
        self.assertFalse(self.errors)
        self.assertFalse(self.path.exists())

    @unittest.skipUnless(shutil.which("elegant"), "requires Elegant")
    def test_offline_replay_and_stale_input(self):
        w = self.w
        w._use_latest_fit_for_twiss()
        w.start_twissCalc()
        self.assertFalse(self.errors)
        self.assertTrue(w.twissCal.wait(30000))
        self.app.processEvents()
        self.assertFalse(self.errors)
        record = json.loads(self.path.read_text())
        self.assertEqual(record["schema_version"], "twiss_result_v2")
        self.assertIn("Bmag",w.twiss_diagnostics.text())
        self.assertEqual(set(w._twiss_displayed), {"current","reconstructed"})
        for metric in ("rms","bmag","norm","sqrt_beta"):
            w.twiss_metric_buttons[metric].click()
        w.twiss_visible["design"].click()
        w.lineEdit.setText("25")
        self.assertIsNone(w.twiss_result)
        w._restore_twiss_inputs(record)
        w.showTwiss(record,historical=True)
        self.assertEqual(w._twiss_values()["beta"],22.11)
        self.assertEqual(len(self.path.read_text().splitlines()),1)
        self.pv.assert_not_called()

    def test_legacy_archive_is_view_only(self):
        w = self.w
        rows = [dict(element_name="QL09",distance_m=1.,beta=10.,alpha=.5,gamma=.125)]
        record = dict(schema_version="twiss_result_v1",machine_id="half", backend="vm",
                      plane="xplane",source_element="QL09",initial_twiss=dict(beta=10,alpha=.5,gamma=.125),
                      profile=rows,design_profile=rows)
        self.path.write_text(json.dumps(record))
        with patch.object(main.QFileDialog, "getOpenFileName", return_value=(str(self.path), "")), patch(
                "PyQt5.QtWidgets.QInputDialog.getItem", side_effect=lambda *args: (args[3][0],True)):
            w._open_twiss_archive()
        self.assertFalse(self.errors)
        self.assertIn("Historical v1",w.twiss_status_edit.text())
        self.assertFalse(w.twiss_metric_buttons["bmag"].isEnabled())
        self.pv.assert_not_called()

    def test_unfitted_scan_does_not_inherit_previous_twiss(self):
        w = self.w
        path = Path(self.tmp.name) / "scanResults.txt"
        path.write_text("1 2 3" + chr(10))
        with patch.object(w, "_read_scan_metadata", return_value={"quad": "QL10"}):
            w._load_scan_results_into_table(path)
        self.assertIsNone(w.latest_emit_fit_summary)
        w._use_latest_fit_for_twiss()
        self.assertIn("No emittance fit", self.errors[0])

    def test_missing_snapshot_cannot_fall_back_to_design(self):
        w = self.w
        w.loaded_scan_metadata.pop("full_line_snapshot")
        w._use_latest_fit_for_twiss()
        w.start_twissCalc()
        self.assertTrue(self.errors)
        self.assertIsNone(w.twissCal)
        self.pv.assert_not_called()
