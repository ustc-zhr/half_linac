import json
import os
from pathlib import Path
import tempfile
import threading
import unittest
from unittest.mock import patch

from repo_bootstrap import ensure_repo_import_path
ensure_repo_import_path(__file__)
from half_linac.src.apps.magnet_cycle.model import DIRECT_SETPOINT, STEP_RAMP, Cycle, Parameters
from half_linac.src.apps.magnet_cycle.profile_runtime import Magnet, group_magnets, load_magnets
from half_linac.src.apps.magnet_cycle.runner import Simulator, Stopped, run_cycles
from half_linac.src.shared.machine_profile import load_app_context


class CycleTests(unittest.TestCase):
    def parameters(self, **kwargs):
        return Parameters(**dict(dict(cycles=2, rate=2, hold=.02, tolerance=.01, stable=.02, timeout=1, period=.1), **kwargs))

    def test_full_bipolar_cycle_and_restore(self):
        cycle = Cycle(-1, 1, .3, .3, self.parameters(mode=STEP_RAMP), 0)
        visited = []
        previous = cycle.command
        for i in range(1, 500):
            index = cycle.index
            value = cycle.tick(i * .1, cycle.command, cycle.command)
            if value is not None:
                self.assertLessEqual(abs(value - previous), .20000001)
                self.assertTrue(-1 <= value <= 1)
                previous = value
            if cycle.index != index:
                visited.append(cycle.targets[index])
            if cycle.done:
                break
        self.assertTrue(cycle.done)
        self.assertEqual(visited, [-1, 1, -1, 1, -1, .3])
        self.assertAlmostEqual(cycle.command, .3)

    def test_direct_cycle_writes_each_target_once_and_restores_initial(self):
        parameters = self.parameters(rate=None)
        self.assertEqual(parameters.mode, DIRECT_SETPOINT)
        cycle = Cycle(-59, 59, .3, .3, parameters, 0)
        writes = []
        for i in range(40):
            value = cycle.tick(i * .1, cycle.command, cycle.command)
            if value is not None:
                writes.append(value)
            if cycle.done:
                break
        self.assertTrue(cycle.done)
        self.assertEqual(writes, [-59, 59, -59, 59, -59, .3])

    def test_direct_cycle_waits_for_continuous_readback_and_times_out_from_write(self):
        parameters = self.parameters(mode=DIRECT_SETPOINT, rate=None, stable=.125, hold=.125)
        cycle = Cycle(-59, 59, 0, 0, parameters, 0)
        self.assertEqual(cycle.tick(0, 0, 0), -59)
        for now, readback in ((.125, -30), (.25, -59), (.375, -59), (.4375, -30),
                              (.5, -59), (.625, -59)):
            self.assertIsNone(cycle.tick(now, -59, readback))
            self.assertEqual(cycle.index, 0)
        self.assertIsNone(cycle.tick(.75, -59, -59))
        self.assertEqual(cycle.index, 1)
        self.assertEqual(cycle.tick(.875, -59, -59), 59)
        with self.assertRaises(TimeoutError):
            cycle.tick(1.8751, 59, -59)

    def test_stall_holds_and_times_out(self):
        cycle = Cycle(0, 2, 1, 1, self.parameters(), 0)
        cycle.tick(.1, 1, 1)
        command = cycle.command
        self.assertIsNone(cycle.tick(.2, command, 1))
        self.assertEqual(cycle.command, command)
        with self.assertRaises(TimeoutError):
            cycle.tick(1.3, command, 1)

    def test_delayed_tick_does_not_jump(self):
        cycle = Cycle(0, 10, 5, 5, self.parameters(mode=STEP_RAMP), 0)
        self.assertAlmostEqual(cycle.tick(100, 5, 5), 4.8)

    def test_hold_restarts_on_readback_excursion(self):
        cycle = Cycle(0, 1, 0, 0, self.parameters(stable=.2, hold=.2), 0)
        cycle.tick(.1, 0, 0)
        cycle.tick(.3, 0, .1)
        cycle.tick(.4, 0, 0)
        cycle.tick(.6, 0, 0)
        self.assertEqual(cycle.index, 0)
        cycle.tick(.81, 0, 0)
        self.assertEqual(cycle.index, 1)

    def test_invalid_initial_external_change_and_nan(self):
        with self.assertRaises(ValueError):
            Cycle(0, 1, 2, 2, self.parameters(), 0)
        with self.assertRaises(ValueError):
            Cycle(0, 1, .5, 0, self.parameters(), 0)
        for sp, rb, error in [(float('nan'), .5, ValueError), (.4, .5, RuntimeError)]:
            c = Cycle(0, 1, .5, .5, self.parameters(), 0)
            with self.assertRaises(error):
                c.tick(.1, sp, rb)

    def test_group_duplicates_and_reject_conflicts(self):
        a = Magnet('a', 'bend', -1, 1, 'set', 'read')
        b = Magnet('b', 'bend', -1, 1, 'set', 'read')
        self.assertEqual(len(group_magnets([a, b])), 1)
        with self.assertRaises(ValueError):
            group_magnets([a, Magnet('b', 'bend', 0, 1, 'set', 'read')])

    def test_stop_no_more_writes(self):
        m = Magnet('a', 'bend', -1, 1, 'set', 'read')
        io = Simulator([m])
        stop = threading.Event()
        writes = []
        def write(magnet, value):
            writes.append(value)
            stop.set()
        io.write = write
        with self.assertRaises(Stopped):
            run_cycles([m], self.parameters(), io, stop, lambda *args: None)
        self.assertEqual(len(writes), 1)

    def test_validate_entire_group_before_writing(self):
        magnets = [Magnet(n, 'bend', 0, 1, n, n + '_read') for n in ('a', 'b')]
        io = Simulator(magnets)
        io.values['b'] = 2
        with patch.object(io, 'write') as write:
            with self.assertRaises(ValueError):
                run_cycles(magnets, self.parameters(), io, threading.Event(), lambda *args: None)
            write.assert_not_called()

    def test_write_failure_aborts_other_magnets(self):
        magnets = [Magnet(n, 'bend', -1, 1, n, n + '_read') for n in ('a', 'b')]
        io = Simulator(magnets)
        with patch.object(io, 'write', side_effect=RuntimeError('failed')) as write:
            with self.assertRaisesRegex(RuntimeError, 'a: failed'):
                run_cycles(magnets, self.parameters(), io, threading.Event(), lambda *args: None)
            self.assertEqual(write.call_count, 1)

    def test_profile_simulation_and_missing_limits(self):
        context = load_app_context('magnet_cycle', machine_id='half', control_backend='vm')
        magnets = load_magnets(context, simulate=True)
        self.assertEqual(len([m for m in magnets if not m.error]), 178)
        bl = next(m for m in magnets if m.name == 'BL01A')
        self.assertEqual((bl.low, bl.high), (-100, 100))
        context = load_app_context('magnet_cycle', machine_id='irfel', control_backend='real')
        magnets = load_magnets(context)
        self.assertTrue(next(m for m in magnets if m.name == 'BM01').error)


class CyclePresetTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        os.environ.setdefault('QT_QPA_PLATFORM', 'offscreen')
        from PyQt5.QtWidgets import QApplication
        cls.app = QApplication.instance() or QApplication([])
        cls.context = load_app_context('magnet_cycle', machine_id='half', control_backend='vm')

    def setUp(self):
        from half_linac.src.apps.magnet_cycle.main import CycleWindow
        self.window = CycleWindow(self.context)
        self.addCleanup(self.window.close)
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.window.preset_dir = Path(directory.name)
        self.path = self.window.preset_dir / '日常四极铁.json'

    def test_named_preset_round_trip_through_buttons(self):
        from PyQt5.QtCore import Qt
        from PyQt5.QtWidgets import QFileDialog
        from half_linac.src.apps.magnet_cycle.main import CycleWindow, LOWER_COLUMN, UPPER_COLUMN

        w = self.window
        self.assertEqual(w.current_mode.currentData(), DIRECT_SETPOINT)
        self.assertFalse(w.rate.isEnabled())
        for i, name in enumerate(('QL17', 'QL18')):
            row = w.rows[name]
            w.table.item(row, 0).setCheckState(Qt.Checked)
            w.table.cellWidget(row, LOWER_COLUMN).setText(str(-8 - i))
            w.table.cellWidget(row, UPPER_COLUMN).setText(str(10 + i))
        w.current_mode.setCurrentIndex(w.current_mode.findData(STEP_RAMP))
        for name, value in dict(cycles=4, rate=1.25, hold=1.5, tolerance=0.03, stable=0.75, timeout=45).items():
            w.parameter_inputs[name].setValue(value)
        expected = w.current_configuration()
        w.search.setText('QL17')  # Include checked magnets hidden by the filter.
        with patch.object(QFileDialog, 'exec_', return_value=QFileDialog.Accepted), \
             patch.object(QFileDialog, 'selectedFiles', return_value=[str(self.path)]):
            w.save_preset_button.click()
            self.assertTrue(self.path.exists())
            reopened = CycleWindow(self.context)
            self.addCleanup(reopened.close)
            reopened.preset_dir = self.path.parent
            reopened.table.item(reopened.rows['QL19'], 0).setCheckState(Qt.Checked)
            reopened.load_preset_button.click()
        self.assertEqual(reopened.current_configuration(), expected)
        self.assertTrue(reopened.rate.isEnabled())
        self.assertIsNone(reopened.worker)

    def test_invalid_preset_does_not_partially_apply(self):
        from PyQt5.QtCore import Qt
        w = self.window
        w.table.item(w.rows['QL17'], 0).setCheckState(Qt.Checked)
        original = w.current_configuration()
        w.save_preset(self.path)
        payload = json.loads(self.path.read_text())
        for bad in (
            dict(payload, machine_id='irfel'),
            dict(payload, magnets={'QL18': {'lower_a': -10, 'upper_a': 10}, 'unknown': {}}),
            dict(payload, magnets={'QL18': {'lower_a': -1, 'upper_a': 1e6}}),
            dict(payload, parameters=dict(payload['parameters'], timeout=0.1)),
            dict(payload, parameters=dict(payload['parameters'], cycles=101)),
        ):
            with self.subTest(bad=bad):
                self.path.write_text(json.dumps(bad))
                with self.assertRaises(ValueError):
                    w.load_preset(self.path)
                self.assertEqual(w.current_configuration(), original)
                self.assertIsNone(w.worker)


if __name__ == '__main__':
    unittest.main()
