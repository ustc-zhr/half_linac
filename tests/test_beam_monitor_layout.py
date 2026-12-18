from __future__ import annotations

import os
import sys
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import numpy as np


os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
os.environ.setdefault("MPLCONFIGDIR", "/tmp/matplotlib-beam-monitor-layout-tests")

REPO_ROOT = Path(__file__).resolve().parents[1]
PARENT = REPO_ROOT.parent
BEAM_MONITOR_DIR = REPO_ROOT / "src/apps/beam_monitor"
for path in (PARENT, BEAM_MONITOR_DIR):
    if str(path) not in sys.path:
        sys.path.insert(0, str(path))

from PyQt5.QtCore import Qt
from PyQt5.QtWidgets import QApplication, QLabel, QWidget

# The legacy app uses local absolute imports. Keep those helper module names from
# resolving to another app's cached modules or leaking into later GUI tests.
for _module_name in ("gui", "mplwidget", "profile_runtime"):
    sys.modules.pop(_module_name, None)

from half_linac.src.apps.beam_monitor import main as beam_monitor_main

for _module_name in ("gui", "mplwidget", "profile_runtime"):
    sys.modules.pop(_module_name, None)


class _FakePV:
    def __init__(self, name, **_kwargs):
        self.pvname = name

    def add_callback(self, _callback):
        pass

    def get(self, **_kwargs):
        return None


class BeamMonitorLayoutTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.app = QApplication.instance() or QApplication([])

    def test_method_result_and_collapsible_settings_are_separated(self):
        with patch.dict(
            os.environ,
            {"HALFLINAC_MACHINE": "half", "HALFLINAC_CONTROL_BACKEND": "vm"},
        ), patch.object(beam_monitor_main.myWindow, "plot_beamprofile"), patch.object(
            beam_monitor_main, "PV", _FakePV
        ), patch.object(beam_monitor_main, "caget", return_value=None):
            window = beam_monitor_main.myWindow()

        try:
            window.timer.stop()
            window.resize(1120, 920)
            window.show()
            self.app.processEvents()

            self.assertTrue(window.settings_content.isAncestorOf(window.profile_method_combo))
            self.assertEqual(window.fit_result_card.objectName(), "resultCard")
            self.assertTrue(window.fit_result_card.isVisible())
            self.assertEqual(
                len(window.fit_result_card.findChildren(QWidget, "resultSection")),
                4,
            )
            self.assertFalse(
                any(
                    label.text() == "Fit Result"
                    for label in window.fit_result_card.findChildren(QLabel)
                )
            )
            self.assertTrue(
                window.fit_result_card.isAncestorOf(window.settings_toggle_button)
            )
            self.assertEqual(window.settings_toggle_button.text(), "Settings")
            self.assertTrue(window.settings_content.isHidden())
            self.assertTrue(window.controls_card.isHidden())

            window._show_background_dialog()
            self.assertIs(
                window.background_subtract_checkbox.parentWidget(),
                window.background_dialog,
            )
            self.assertIn(
                "Apply background", window.background_subtract_checkbox.text()
            )
            window.background_dialog.hide()

            window._show_display_settings_dialog()
            self.assertTrue(
                window.display_settings_dialog.isAncestorOf(
                    window.log_intensity_checkbox
                )
            )
            self.assertFalse(window.log_intensity_checkbox.isChecked())
            window.log_intensity_checkbox.setChecked(True)
            self.assertTrue(window.log_intensity_enabled)
            self.assertFalse(window.show_colorbar_checkbox.isChecked())
            self.assertFalse(window.fit_intensity_checkbox.isChecked())
            window.fit_intensity_checkbox.setChecked(True)
            self.assertFalse(window.fit_intensity_checkbox.isChecked())
            self.assertFalse(window.fit_uses_vmin)
            window.lineEdit_4.setText("1.5")
            window.fit_intensity_checkbox.setChecked(True)
            self.assertTrue(window.fit_intensity_checkbox.isChecked())
            self.assertTrue(window.fit_uses_vmin)
            window.show_colorbar_checkbox.setChecked(True)
            self.assertTrue(window.show_colorbar_enabled)
            window._reset_intensity_limits()
            self.assertFalse(window.fit_intensity_checkbox.isChecked())
            self.assertFalse(window.fit_uses_vmin)
            window.display_settings_dialog.hide()

            window.settings_toggle_button.click()
            self.app.processEvents()
            self.assertTrue(window.settings_content.isVisible())
            self.assertTrue(window.controls_card.isVisible())
            self.assertEqual(window.settings_toggle_button.arrowType(), Qt.DownArrow)

            window.settings_toggle_button.click()
            self.app.processEvents()
            self.assertTrue(window.settings_content.isHidden())
            self.assertTrue(window.controls_card.isHidden())
            self.assertEqual(window.settings_toggle_button.arrowType(), Qt.RightArrow)
        finally:
            window.close()

    def test_enabled_fit_uses_display_vmin_for_analysis(self):
        with patch.dict(
            os.environ,
            {"HALFLINAC_MACHINE": "half", "HALFLINAC_CONTROL_BACKEND": "vm"},
        ), patch.object(beam_monitor_main.myWindow, "plot_beamprofile"), patch.object(
            beam_monitor_main, "PV", _FakePV
        ), patch.object(beam_monitor_main, "caget", return_value=None):
            window = beam_monitor_main.myWindow()

        try:
            window.timer.stop()
            window._show_display_settings_dialog()
            window.lineEdit_4.setText("2.5")
            window.fit_intensity_checkbox.setChecked(True)
            window.pixel = (2, 2)
            window.extent = (-1.0, 1.0, -1.0, 1.0)
            window.xlim = window.extent[:2]
            window.ylim = window.extent[2:]
            sentinel = RuntimeError("analysis reached")

            with patch.object(
                window, "_configure_active_channels", return_value=True
            ), patch.object(window, "_read_size_pv"), patch.object(
                window, "_latest_image_frame", return_value=[0.0, 1.0, 2.0, 3.0]
            ), patch.object(
                beam_monitor_main, "analyze_beam_image", side_effect=sentinel
            ) as analyze:
                with self.assertRaisesRegex(RuntimeError, "analysis reached"):
                    window.plot_beamprofile()

            self.assertEqual(analyze.call_args.kwargs["fit_vmin"], 2.5)
        finally:
            window.close()

    def test_save_raw_frame_uses_displayed_pixels_even_during_refresh(self):
        with patch.dict(
            os.environ,
            {"HALF_LINAC_MACHINE_ID": "half", "HALF_LINAC_CONTROL_BACKEND": "vm"},
        ), patch.object(beam_monitor_main, "PV", _FakePV), patch.object(
            beam_monitor_main, "caget", return_value=None
        ), TemporaryDirectory() as directory:
            window = beam_monitor_main.myWindow()
            self.addCleanup(window.close)
            window.stop1_btn()
            button = window.save_raw_frame_button
            self.assertFalse(button.isEnabled())

            pixels = np.arange(48, dtype=np.uint16).reshape(6, 8)
            window.pixel = (8, 6)
            window.image_flip_y = True
            window.background_image = np.full(pixels.shape, 10.0)
            window.background_metadata = {}
            window.subtract_background_enabled = True
            window.profile_method_combo.setCurrentText("RMS moments")
            window._cache_image_frame(value=pixels.ravel())
            window.plot_beamprofile()
            self.assertTrue(button.isEnabled())
            self.assertFalse(np.array_equal(window.h.get_array(), pixels))

            # A paused monitor can already have a newer frame in the PV cache.
            window._cache_image_frame(value=np.zeros_like(pixels).ravel())
            path = Path(directory) / "frame.npy"

            def refresh_during_dialog(*, save_as):
                self.assertEqual(save_as, "raw")
                window.plot_beamprofile()
                return path

            with patch.object(window, "_choose_image_file", refresh_during_dialog):
                button.click()
            saved = np.load(path, allow_pickle=False)
            self.assertEqual(saved.dtype, pixels.dtype)
            np.testing.assert_array_equal(saved, pixels)
            self.assertTrue(button.isEnabled())  # Low signal is still a valid frame.

            with patch.object(window, "_choose_image_file", return_value=None), patch.object(
                beam_monitor_main.np, "save"
            ) as save:
                button.click()
                save.assert_not_called()
            with patch.object(window, "_choose_image_file", return_value=path), patch.object(
                beam_monitor_main.np, "save", side_effect=OSError("disk full")
            ), patch.object(beam_monitor_main.QMessageBox, "warning") as warning:
                button.click()
                self.assertIn("disk full", warning.call_args.args[2])
            np.testing.assert_array_equal(np.load(path, allow_pickle=False), pixels)

            flags = window.flag_selec
            flags.setCurrentIndex((flags.currentIndex() + 1) % flags.count())
            self.assertFalse(button.isEnabled())


if __name__ == "__main__":
    unittest.main()
