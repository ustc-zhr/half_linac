"""Studio QThread integration with a delayed, memory-only EPICS transport."""
import json
import sys
import threading
import time
import traceback
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

pytest.importorskip("PyQt5")

from PyQt5.QtCore import QTimer
from PyQt5.QtTest import QTest
from PyQt5.QtWidgets import QApplication, QDialog, QMessageBox

from experiments.movement_v17.verify import verify_rows, visit_order
from experiments.movement_v20b.verify import BATCHES, MemoryVM
from experiments.movement_v20c.verify import studio_task
from gotacc.gui.views import run_session
from gotacc.gui.views.main_window import MainWindow
from gotacc.gui.views.tool_dialogs import MachineWriteConfirmationDialog
from gotacc.interfaces import epics


class DelayedVM(MemoryVM):
    """Setpoints change immediately. A separate producer supplies readbacks and diagnostics."""

    def __init__(self, pool):
        super().__init__()
        self.pool = pool
        self.gui_thread = threading.get_ident()
        self.io_threads = set()
        self.producers = set()
        self.waiting = threading.Event()
        self.release = threading.Event()
        self.hold_at = 1
        self.fault = None
        self.measurements = []
        self.track(self.initial)
        self.pending = None
        self.attempts = []

    def _publish(self, point, number, readback):
        self.producers.add(threading.get_ident())
        time.sleep(.005 if readback else .01)
        if number == self.hold_at and readback == (self.fault == "frozen"):
            self.waiting.set()
            if not self.release.wait(20):
                raise TimeoutError("GUI did not release simulated device")
            if self.fault == "timeout":
                raise TimeoutError("simulated diagnostics timeout")
            if self.fault == "frozen":
                point[2] = self.initial[2]
            if self.fault == "stale":
                return MemoryVM().track(self.initial)
        if readback:
            return point
        return MemoryVM().track(point)

    def load(self):
        unexpected, _, write, read = super().load()

        def put(names, values):
            self.io_threads.add(threading.get_ident())
            self.attempts.append(list(values))
            if self.fault == "restore" and np.array_equal(values, self.initial):
                raise RuntimeError("simulated restore failure")
            write(names, values)
            self.rb = self.pool.submit(self._publish, self.position(), len(self.writes), True)
            self.pending = self.pool.submit(self._publish, self.position(), len(self.writes), False)

        def get(names):
            self.io_threads.add(threading.get_ident())
            if self.pending is not None and names in (self.names[3:7], ["F", "C", "D"]):
                outputs = self.pending.result(timeout=25)
                if names == ["F", "C", "D"]:
                    # A constant objective makes tie-breaking observable after reordering.
                    outputs = [1., *outputs[2:]]
                self.measurements.append(np.r_[self.position(), outputs])
                return outputs
            if self.pending is not None and names[0].endswith(":RB"):
                self.reads.append(tuple(names))
                point = self.rb.result(timeout=25)
                return [point[self.names.index(n.replace(":RB", ":SP"))] for n in names]
            return read(names)

        return unexpected, unexpected, put, get


def wait_until(condition, timeout=30):
    deadline = time.monotonic() + timeout
    while not condition():
        if time.monotonic() >= deadline:
            pytest.fail("Timed out waiting for the Studio session")
        QTest.qWait(10)


@pytest.fixture
def studio(tmp_path, monkeypatch):
    monkeypatch.setenv("QT_QPA_PLATFORM", "offscreen")
    app = QApplication.instance() or QApplication([])
    exceptions = []
    monkeypatch.setattr(sys, "excepthook",
                        lambda *exc: exceptions.append("".join(traceback.format_exception(*exc))))
    with ThreadPoolExecutor(max_workers=1) as pool:
        vm = DelayedVM(pool)
        monkeypatch.setattr(epics, "_load_epics", vm.load)
        window = MainWindow()
        window.show()
        session = window.run_session
        _, _, _, preflight = MemoryVM.load(vm)
        monkeypatch.setattr(window.machine_controller, "_prepare_epics_caget",
                            lambda: lambda name, timeout: preflight([name])[0])
        monkeypatch.setattr(MachineWriteConfirmationDialog, "exec_", lambda _: QDialog.Accepted)
        messages = []
        for method in ("critical", "warning", "information"):
            monkeypatch.setattr(QMessageBox, method, lambda *args: messages.append(args[-1]))
        ticks = []
        timer = QTimer()
        timer.timeout.connect(lambda: ticks.append(time.monotonic()))
        timer.start(10)

        def start(mode="fixed_direction", check=True, *, single=False, limits=(1., 1.05)):
            task = studio_task(tmp_path, vm, limits, mode, check, single=single)
            task.pop("run_archive_dir")
            # Match V2.0-C's automatic reference. The GUI default [0, 0]
            # dominates all negated objectives in this particular experiment.
            if not single:
                task["algorithm_params"].append(dict(Parameter="ref_point", Value="null", Type="json"))
            window._apply_task_payload(task, goto_builder=False)
            window.start_run()
            assert session.is_running(), messages
            wait_until(lambda: vm.waiting.is_set() or session.thread is None)
            assert vm.waiting.is_set(), messages
            # Pump the GUI while the real worker is blocked on the simulated device.
            before = len(ticks)
            wait_until(lambda: len(ticks) >= before + 3, timeout=5)
            assert session.is_running()
            assert not window.ui.pushButton_startRun.isEnabled()
            assert not window.run_ui.pushButton_restoreInitial.isEnabled()
            return Path(window.state.latest_task_snapshot["run_archive_dir"])

        try:
            yield window, vm, start, messages
        finally:
            if session.is_running():
                session.request_stop()
            vm.release.set()
            wait_until(lambda: session.thread is None)
            timer.stop()
            window.close()
            app.processEvents()
        assert not exceptions, "\n".join(exceptions)
        assert len(vm.io_threads) == len(vm.producers) == 1
        assert len(vm.io_threads | vm.producers | {vm.gui_thread}) == 3


@pytest.mark.parametrize("feasible", [True, False])
def test_single_objective_best_survives_archive_reload(studio, feasible):
    window, vm, start, messages = studio
    limits = (1.5, 1.5) if feasible else (.1, .2)
    root = start(single=True, limits=limits)
    optimizer = window.run_session.worker._optimizer
    vm.release.set()
    wait_until(lambda: window.run_session.thread is None)
    assert window.state.run.phase == "Finished" and not messages
    order = visit_order(root, "fixed_direction", BATCHES)
    assert order[0] != 0
    np.testing.assert_array_equal(optimizer.history_X[order], np.asarray(vm.writes)[:, :2])
    assert np.all(optimizer.history_feasible == feasible)
    summary = json.loads((root / "run_summary.json").read_text())
    expected = dict(zip(("Q1", "Q2"), optimizer.history_X[0], strict=True)) if feasible else {}
    assert summary["best_x"] == window.state.latest_best_x == expected
    assert summary["best_value"] == (-1. if feasible else None)
    window.results_controller.load_run_archive(root)
    assert window.state.latest_best_x == expected
    assert window.run_ui.pushButton_setBest.isEnabled() == feasible
    assert len(vm.writes) == sum(BATCHES)


@pytest.mark.parametrize("check", [False, True])
def test_pause_and_resume_at_end_of_batch(studio, check):
    window, vm, start, messages = studio
    vm.hold_at = 8
    root = start(check=check)
    session = window.run_session
    statuses = []
    session.worker.sig_status.connect(statuses.append)
    session.request_pause()
    vm.release.set()
    wait_until(lambda: any(item["state"] == "Paused" for item in statuses) or session.thread is None)
    assert session.is_running(), messages
    assert len(vm.writes) == 8
    plans = [json.loads(line) for line in (root / "movement.jsonl").read_text().splitlines()]
    assert sum(item["event"] == "plan" for item in plans) == 1
    assert window.run_ui.label_phaseValue.text() == "Paused"
    optimizer = session.worker._optimizer
    session.request_resume()
    wait_until(lambda: session.thread is None)
    assert window.state.run.phase == "Finished" and not messages
    order = visit_order(root, "fixed_direction", BATCHES)
    verify_rows(optimizer, order, np.array(vm.measurements), vm.initial, [1., 1.05])
    records = [json.loads(line) for line in (root / "evaluations.jsonl").read_text().splitlines()]
    assert len(records) == len(vm.writes) == 16
    np.testing.assert_array_equal(window.state.eval_y_history, optimizer.history_Y[order])
    np.testing.assert_array_equal([r["objective_values"] for r in records], optimizer.history_Y[order])
    np.testing.assert_array_equal([r["constraint_values"] for r in records], optimizer.history_C[order])
    np.testing.assert_array_equal([list(r["x_values"].values()) for r in records], optimizer.history_X[order])
    assert vm.reads.count(("A:RB", "B:RB")) == 1 + 16 * check
    assert vm.reads.count(("L:RB",)) == 2 + 16 * check  # preflight and link baseline
    ratios = np.cumsum(optimizer.history_feasible[order]) / np.arange(1, 17)
    np.testing.assert_array_equal([r["feasibility_ratio"] for r in records], ratios)
    assert optimizer.hypervolume_history[-1] > 0
    np.testing.assert_array_equal(window.state.hypervolume_history, optimizer.hypervolume_history)
    assert window.ui.pushButton_startRun.isEnabled()


@pytest.mark.parametrize("action,when", [
    ("stop", 1), ("abort", 1), ("abort", 16), ("restore", 1), ("timeout", 1), ("frozen", 1),
])
def test_control_during_delayed_sample(studio, action, when):
    window, vm, start, messages = studio
    vm.fault = action
    vm.hold_at = when
    root = start(mode="fixed_distance" if when == 16 else "fixed_direction")
    if action == "stop":
        window.run_ui.pushButton_stop.click()
        assert window.state.run.phase == "Stopping"
    elif action in {"abort", "restore"}:
        window.run_ui.pushButton_abortRestore.click()
        assert window.state.run.phase == "Abort Requested"
    assert len(vm.attempts) == when
    vm.release.set()
    wait_until(lambda: window.run_session.thread is None)
    expected = dict(stop="Stopped", abort="Aborted", restore="Restore Failed", timeout="Error", frozen="Error")
    summary = json.loads((root / "run_summary.json").read_text())
    assert summary["run_state"] == window.state.run.phase == expected[action]
    assert summary["eval_count"] == when - int(action in {"timeout", "frozen"})
    assert len(vm.attempts) == when + int(action != "stop")
    assert np.array_equal(vm.position(), vm.initial) == (action in {"abort", "timeout", "frozen"})
    if action == "timeout":
        assert "simulated diagnostics timeout" in summary["error"]
    elif action == "frozen":
        assert "Linked PV readback check failed" in summary["error"]
        assert not vm.measurements
    else:
        assert not messages


@pytest.mark.parametrize("action", ["stop", "abort", "close", "close_restore_error"])
def test_exit_while_paused(studio, monkeypatch, action):
    window, vm, start, messages = studio
    if action == "close_restore_error":
        vm.fault = "restore"
    start(mode="off" if action == "stop" else "monitor")
    session = window.run_session
    session.request_pause()
    vm.release.set()
    wait_until(lambda: window.run_ui.label_phaseValue.text() == "Paused" or session.thread is None)
    assert session.is_running() and len(vm.writes) == 1
    assert not window.run_ui.pushButton_setSelectedEvaluation.isEnabled()
    if action.startswith("close"):
        monkeypatch.setattr(window, "_confirm_close_active_run", lambda: True)
        assert not window.close()
        assert window.isVisible()
    elif action == "abort":
        window.run_ui.pushButton_abortRestore.click()
    else:
        window.run_ui.pushButton_stop.click()
    wait_until(lambda: session.thread is None)
    assert len(vm.attempts) == 1 + int(action != "stop")
    if action == "close_restore_error":
        wait_until(lambda: not window._close_when_run_finishes)
        assert window.isVisible() and window.state.run.phase == "Restore Failed"
        assert any("Exit Cancelled" in text or "restoration failure" in text for text in messages)
    else:
        if action == "close":
            wait_until(lambda: not window.isVisible())
        assert window.state.run.phase == ("Stopped" if action == "stop" else "Aborted")
        assert np.array_equal(vm.position(), vm.initial) == (action != "stop")
        assert not messages


def test_current_readback_does_not_prove_diagnostic_freshness(studio):
    """Negative control: a numeric previous frame cannot be identified by PV value alone."""
    window, vm, start, messages = studio
    vm.fault = "stale"
    start(check=True)
    window.run_ui.pushButton_stop.click()
    vm.release.set()
    wait_until(lambda: window.run_session.thread is None)
    assert not messages and len(vm.measurements) == 1
    measured = vm.measurements[0][3:]
    np.testing.assert_array_equal(measured, MemoryVM().track(vm.initial))
    assert not np.array_equal(measured, MemoryVM().track(vm.writes[0]))
    np.testing.assert_array_equal(window.state.eval_y_history[0], -measured[:2])


def test_torch_load_failure_precedes_worker_creation(monkeypatch):
    errors, idle = [], []
    session = run_session.RunSession(None, on_idle=lambda: idle.append(True))

    def fail(name):
        assert name == "torch"
        raise ImportError("missing runtime")

    monkeypatch.setattr(run_session, "import_module", fail)
    session.start({"algorithm": "ConsMGGPO"}, events=SimpleNamespace(on_session_error=errors.append))
    assert errors == ["PyTorch initialization failed: missing runtime"]
    assert idle == [True] and session.thread is None and not session.has_worker()
