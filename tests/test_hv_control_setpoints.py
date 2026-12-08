from unittest.mock import Mock

import pytest

pytest.importorskip("PyQt5")
pytest.importorskip("epics")

from PyQt5.QtCore import Qt
from PyQt5.QtTest import QTest
from PyQt5.QtWidgets import QApplication

from half_linac.src.apps.hv_control.main import HvControlWindow, HvMonitor
from half_linac.src.apps.hv_control.profile_runtime import load_hv_runtime


@pytest.fixture
def hv_window(monkeypatch):
    monkeypatch.setenv("QT_QPA_PLATFORM", "offscreen")
    monkeypatch.setenv("HALF_LINAC_MACHINE_ID", "half")
    monkeypatch.setenv("HALF_LINAC_CONTROL_BACKEND", "vm")
    monkeypatch.setattr(HvMonitor, "bind", lambda self: None)
    app = QApplication.instance() or QApplication([])
    window = HvControlWindow(load_hv_runtime())
    start_worker = Mock()
    monkeypatch.setattr(window, "_start_worker", start_worker)
    try:
        window.show()
        app.processEvents()
        yield window, start_worker
    finally:
        window.close()


def test_batch_edit_stages_selected_rows(hv_window):
    window, start_worker = hv_window
    first, second, third = window.runtime.modulators[:3]
    spin = window.global_spin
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
    start_worker.assert_not_called()


def test_apply_selected_uses_toolbar_value_for_current_selection(hv_window):
    window, start_worker = hv_window
    first, second, third = window.runtime.modulators[:3]
    window.select_all_box.click()
    window.selection_boxes[first.name].click()
    window.global_spin.setValue(240)
    window.selection_boxes[first.name].click()
    window.selection_boxes[second.name].click()
    window.selection_boxes[third.name].click()
    window._on_value(second.name, "voltage_set", 230)
    window.values[(third.name, "target_widget")].setValue(245)
    window.values[(first.name, "target_widget")].setValue(250)

    QTest.mouseClick(window.apply_button, Qt.LeftButton)

    start_worker.assert_called_once_with([
        (second.name, "voltage_set", second.voltage_set, 240),
        (third.name, "voltage_set", third.voltage_set, 240),
    ], "write")
    assert window.values[(second.name, "target_widget")].value() == 240
    assert window.values[(third.name, "target_widget")].value() == 240
    assert window.values[(first.name, "target_widget")].value() == 250


def test_apply_selected_commits_text_without_enter_or_focus_change(hv_window):
    window, start_worker = hv_window
    first = window.runtime.modulators[0]
    window.select_all_box.click()
    window.selection_boxes[first.name].click()
    spin = window.global_spin
    spin.setFocus()
    spin.selectAll()
    QTest.keyClicks(spin, "241.5")
    assert spin.value() != 241.5
    start_worker.assert_not_called()

    window.apply_button.click()

    start_worker.assert_called_once_with([
        (first.name, "voltage_set", first.voltage_set, 241.5),
    ], "write")
    assert window.values[(first.name, "target_widget")].value() == 241.5
