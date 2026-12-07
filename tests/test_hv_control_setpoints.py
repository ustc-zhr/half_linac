from unittest.mock import Mock

import pytest

pytest.importorskip("PyQt5")
pytest.importorskip("epics")

from PyQt5.QtCore import Qt
from PyQt5.QtTest import QTest
from PyQt5.QtWidgets import QApplication

from half_linac.src.apps.hv_control.main import HvControlWindow, HvMonitor
from half_linac.src.apps.hv_control.profile_runtime import load_hv_runtime


def test_batch_edit_stages_selected_rows_and_apply_preserves_row_edits(monkeypatch):
    monkeypatch.setenv("QT_QPA_PLATFORM", "offscreen")
    monkeypatch.setenv("HALF_LINAC_MACHINE_ID", "half")
    monkeypatch.setenv("HALF_LINAC_CONTROL_BACKEND", "vm")
    monkeypatch.setattr(HvMonitor, "bind", lambda self: None)
    app = QApplication.instance() or QApplication([])
    window = HvControlWindow(load_hv_runtime())
    start_worker = Mock()
    monkeypatch.setattr(window, "_start_worker", start_worker)
    first, second, third = window.runtime.modulators[:3]
    spin = window.global_spin
    try:
        window.show()
        app.processEvents()
        window.select_all_box.click()
        assert not spin.isEnabled() and not window.apply_button.isEnabled()
        window.selection_boxes[first.name].click()
        window.selection_boxes[second.name].click()

        spin.setFocus()
        spin.selectAll()
        QTest.keyClicks(spin, "240")
        assert not window.dirty_targets
        QTest.keyClick(spin, Qt.Key_Return)
        assert window.dirty_targets == {first.name, second.name}
        assert window.operation_labels[first.name].text() == "Pending"

        # Use the same batch voltage with a different selection, committing on blur.
        window.selection_boxes[first.name].click()
        window.selection_boxes[third.name].click()
        spin.setFocus()
        spin.selectAll()
        QTest.keyClicks(spin, "240")
        QTest.keyClick(spin, Qt.Key_Tab)
        assert window.values[(third.name, "target_widget")].value() == 240
        window.values[(second.name, "target_widget")].setValue(245)
        spin.setFocus()
        QTest.keyClick(spin, Qt.Key_Tab)
        start_worker.assert_not_called()

        window.apply_button.click()
        start_worker.assert_called_once_with([
            (second.name, "voltage_set", second.voltage_set, 245),
            (third.name, "voltage_set", third.voltage_set, 240),
        ], "write")
    finally:
        window.close()
