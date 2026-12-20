"""Offscreen paired-study acceptance. No device or process construction."""
import os
from pathlib import Path
from tempfile import TemporaryDirectory
import time
import unittest
from unittest.mock import patch

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
from repo_bootstrap import ensure_repo_import_path
ensure_repo_import_path(__file__)

from PyQt5.QtCore import QTimer
from PyQt5.QtGui import QPalette
from PyQt5.QtWidgets import QApplication, QFileDialog
from half_linac.src.apps.emit_measure.paired_study.pair_gui import PairConsole


class PairGuiTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.app = QApplication.instance() or QApplication([])
        cls.app.setStyle("Fusion")

    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name) / "synthetic"
        self.ui = PairConsole()
        self.ui.path.setText(str(self.root))
        self.ui.show()
        self.app.processEvents()
        self.addCleanup(self.cleanup)

    def cleanup(self):
        if self.ui.worker is not None:
            self.ui.worker.stop.set()
            self.finish()
        self.ui.close()
        self.app.processEvents()

    def finish(self):
        end = time.monotonic() + 90
        while self.ui.worker is not None and time.monotonic() < end:
            self.app.processEvents()
            time.sleep(.01)
        self.assertIsNone(self.ui.worker, self.ui.notice.text())

    def test_blocked_event_loop_both_themes_review_and_export(self):
        ui = self.ui
        ui.order.setCurrentIndex(1)
        ui.start.click()
        self.assertTrue(ui.stop.isEnabled())
        self.assertFalse(ui.start.isEnabled() or ui.open.isEnabled() or ui.export.isEnabled())
        # The worker must be able to finish and restore without servicing Qt events.
        self.assertTrue(ui.worker.wait(90000))
        self.finish()
        self.assertIsNotNone(ui.report, ui.notice.text())
        self.assertTrue(ui.report["complete"], ui.notice.text())
        self.assertEqual(ui.report["order"], "CE")
        self.assertEqual(ui.values[4].text(), "2 / 2 locked")
        self.assertFalse(ui.start.isEnabled() or ui.stop.isEnabled())
        self.assertTrue(ui.export.isEnabled())
        self.assertIn("pp", ui.table.item(0, 3).text())
        self.assertEqual(ui.table.item(10, 1).text(), "Verified")
        ui.details.click()
        self.assertIn("Locked currents", ui.log.toPlainText())
        for name in ("first", "second"):
            ui.theme.click()
            self.app.processEvents()
            with patch.object(QFileDialog, "getExistingDirectory", return_value=str(self.root)):
                ui.open.click()
            self.finish()
            self.assertTrue(ui.report["complete"])
            target = self.root.parent / (name + ".csv")
            with patch.object(QFileDialog, "getSaveFileName", return_value=(str(target), "CSV")):
                ui.export.click()
            self.finish()
            self.assertTrue(target.is_file())
        ui.new.click()
        self.assertFalse(ui.export.isEnabled())
        self.assertTrue(ui.start.isEnabled())

    def test_stop_and_invalid_archive_leave_controls_usable(self):
        ui = self.ui
        ui.start.click()
        ui.stop.click()
        self.finish()
        self.assertFalse(ui.report["complete"])
        self.assertIn("operator_stop", ui.notice.text())
        self.assertFalse((self.root / "C").exists())
        for _ in range(2):
            ui.theme.click()
            ui.load_pair(self.root.parent)
            self.finish()
            self.assertIn("Unsealed", ui.notice.text())
            self.assertFalse(ui.export.isEnabled())
            self.assertTrue(ui.open.isEnabled())
        ui.path.setText(str(self.root))
        ui.start.click()
        self.assertIn("exists", ui.notice.text())

    def test_dialog_uses_readable_palette_in_both_themes(self):
        ui = self.ui
        seen = []
        def inspect_dialog():
            dialog = self.app.activeModalWidget()
            if dialog is not None:
                palette = dialog.palette()
                seen.append((isinstance(dialog, QFileDialog),
                             palette.color(QPalette.Text).lightness(),
                             palette.color(QPalette.Base).lightness()))
                dialog.reject()
        for _ in range(2):
            ui.theme.click()
            QTimer.singleShot(100, inspect_dialog)
            ui.open.click()
        self.assertEqual(len(seen), 2)
        for is_picker, text, background in seen:
            self.assertTrue(is_picker)
            self.assertGreater(abs(text - background), 75)
        self.assertNotEqual(seen[0][1] > seen[0][2], seen[1][1] > seen[1][2])


if __name__ == "__main__":
    unittest.main()
