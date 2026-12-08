import json
import os
from pathlib import Path
import tempfile
from itertools import count
import threading
import unittest
from unittest.mock import patch

from repo_bootstrap import ensure_repo_import_path
ensure_repo_import_path(__file__)
from half_linac.src.apps.magnet_cycle.model import DIRECT_SETPOINT, STEP_RAMP, Cycle, Parameters
from half_linac.src.apps.magnet_cycle.profile_runtime import Magnet, group_magnets, load_magnets
from half_linac.src.apps.magnet_cycle.runner import RestoreRequest, Simulator, Stopped, run_cycles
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
        with self.assertRaises(TimeoutError) as failure:
            cycle.tick(1.8751, 59, -59)
        self.assertIn('Cycle 1/2 · Upper timed out', str(failure.exception))
        self.assertIn('Readback tracking outside tolerance', str(failure.exception))
        self.assertIn('setpoint 59 A, readback -59 A, deviation -118 A', str(failure.exception))

    def test_timeout_with_readback_in_band_reports_continuous_duration(self):
        cycle = Cycle(-1, 1, 0, 0, self.parameters(stable=.25, hold=.25), 0)
        self.assertEqual(cycle.tick(0, 0, 0), -1)
        cycle.tick(.5, -1, -1)
        cycle.tick(.75, -1, -.9)
        cycle.tick(.875, -1, -1)
        with self.assertRaises(TimeoutError) as failure:
            cycle.tick(1.125, -1, -1)
        self.assertIn('Go to lower timed out', str(failure.exception))
        self.assertIn('within tolerance for 0.25 s', str(failure.exception))
        self.assertIn('0.25 s stable + 0.25 s hold', str(failure.exception))
        self.assertEqual(cycle.index, 0)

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

    def test_shared_supply_timeout_does_not_stop_healthy_supply(self):
        a = Magnet('A', 'quad', -1, 1, 'a', 'a:rb')
        b = Magnet('B', 'quad', -1, 1, 'b', 'b:rb')
        alias = Magnet('A2', 'quad', -1, 1, 'a', 'a:rb')
        io = Simulator([a, b])
        events = []
        p = self.parameters(cycles=1, period=.005, stable=.01, hold=.01, timeout=.08)
        with patch.object(io, 'read', side_effect=lambda m: (
            io.values[m.set_pv], 0 if m == a else io.values[m.set_pv]
        )):
            run_cycles([a, alias, b], p, io, threading.Event(), lambda *args: None,
                       events.append, isolate_failures=True)
        failures = [e for e in events if e['event'] == 'supply_failed']
        self.assertEqual(len(failures), 1)
        self.assertEqual(failures[0]['magnets'], ['A', 'A2'])
        self.assertEqual(failures[0]['status'], 'Cycle failed')
        self.assertIn('timed out', failures[0]['reason'])
        self.assertEqual([e['value'] for e in events if e.get('magnet') == 'A'], [-1])
        self.assertEqual([e['value'] for e in events if e.get('magnet') == 'B'], [-1, 1, -1, 0])

    def test_restore_rechecks_reviewed_value_and_verifies_each_supply(self):
        magnets = [Magnet(n, 'quad', -1, 1, n, n + ':rb') for n in ('A', 'B', 'C')]
        io = Simulator(magnets)
        p = self.parameters(period=.005, stable=.01, hold=.01, timeout=.08)
        req = {m.set_pv: RestoreRequest(.5, 0, p) for m in magnets}
        io.values['A'] = .25  # Setpoint changed after preview.
        events = []
        with patch.object(io, 'read', side_effect=lambda m: (
            io.values[m.set_pv], 0 if m.name == 'B' else io.values[m.set_pv]
        )):
            run_cycles(magnets, p, io, threading.Event(), lambda *args: None, events.append,
                       isolate_failures=True, restore=req)
        self.assertEqual([e['magnet'] for e in events if e['event'] == 'write'], ['B', 'C'])
        failures = {e['set_pv']: e for e in events if e['event'] == 'supply_failed'}
        self.assertIn('confirmation', failures['A']['reason'])
        self.assertIn('timed out', failures['B']['reason'])
        self.assertEqual({e['status'] for e in failures.values()}, {'Restore failed'})
        self.assertEqual([e['set_pv'] for e in events if e['event'] == 'supply_complete'], ['C'])

    def test_step_restore_waits_for_tracking_and_keeps_rate_limit(self):
        m = Magnet('A', 'quad', -1, 1, 'a', 'rb')
        p = self.parameters(mode=STEP_RAMP, period=.01, rate=5, stable=.01)
        io = Simulator([m])
        reads = []
        events = []
        def read(magnet):
            reads.append(magnet)
            return io.values['a'], .25 if len(reads) <= 3 else io.values['a']
        def record(event):
            if event['event'] == 'write':
                self.assertGreater(len(reads), 3)
                events.append(event['value'])
        with patch.object(io, 'read', side_effect=read):
            run_cycles([m], p, io, threading.Event(), lambda *args: None, record,
                       isolate_failures=True, restore={'a': RestoreRequest(.2, 0, p)})
        self.assertEqual(events[-1], .2)
        for before, after in zip([0, *events], events):
            self.assertGreater(after, before)
            self.assertLessEqual(after - before, p.rate * p.period + 1e-9)

    def test_global_stop_and_log_failure_halt_all_supplies_in_isolated_mode(self):
        magnets = [Magnet(n, 'quad', -1, 1, n, n + ':rb') for n in ('A', 'B')]
        for fault, expected in [('stop', Stopped), ('log', OSError)]:
            with self.subTest(fault=fault):
                io = Simulator(magnets)
                stop = threading.Event()
                def record(event):
                    if event['event'] == 'write':
                        if fault == 'log':
                            raise OSError('log unavailable')
                        stop.set()
                with self.assertRaises(expected):
                    run_cycles(magnets, self.parameters(), io, stop, lambda *args: None,
                               record, isolate_failures=True)
                self.assertEqual(io.values, {'A': -1, 'B': 0})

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

    def test_partial_cycle_and_reviewed_restore_from_window(self):
        from PyQt5.QtCore import Qt
        from PyQt5.QtWidgets import QDialog, QTableWidget
        from half_linac.src.apps.magnet_cycle.main import STATUS_COLUMN

        w = self.window
        names = ('QL17', 'QL18', 'QL19')
        for name in names:
            w.table.item(w.rows[name], 0).setCheckState(Qt.Checked)
        selected, _ = w.current_configuration()
        p = Parameters(cycles=1, period=.005, stable=.01, hold=.01, timeout=.1)
        io = w.simulator
        def read(m):
            return io.values[m.set_pv], io.values[m.set_pv]
        def write(m, value):
            if m.name == 'QL17' and value == m.high:
                raise RuntimeError('endpoint write failed')
            if m.name == 'QL18' and value == 0:
                raise RuntimeError('restore write failed')
            io.values[m.set_pv] = value

        def finish_worker():
            self.assertTrue(w.worker.wait(5000))
            self.app.processEvents()
            self.assertIsNone(w.worker)

        def status(name):
            return w.table.item(w.rows[name], STATUS_COLUMN).text()

        def review(dialog):
            table = dialog.findChild(QTableWidget)
            self.assertEqual(table.rowCount(), 2)
            for row in range(2):
                if table.item(row, 0).text() == 'QL18':
                    self.assertEqual(float(table.item(row, 1).text()), 0)
                    self.assertEqual(float(table.item(row, 2).text()), -14)
                    table.item(row, 0).setCheckState(Qt.Checked)
            return QDialog.Accepted

        directory = self.path.parent
        folders = count()
        with patch('half_linac.src.apps.magnet_cycle.main.new_app_run_dir',
                   side_effect=lambda *args, **kw: directory / str(next(folders))), \
             patch.object(io, 'read', side_effect=read):
            with patch.object(w, 'current_configuration', return_value=(selected, p)), \
                 patch.object(io, 'write', side_effect=write):
                w.start.click()
                finish_worker()
            self.assertIn('Partially complete', w.status.text())
            self.assertIn('Cycle failed', status('QL17'))
            self.assertIn('Restore failed', status('QL18'))
            self.assertEqual(status('QL19'), 'Complete · restored')
            self.assertTrue(w.restore_button.isEnabled())
            with patch.object(QDialog, 'exec_', review):
                w.restore_button.click()
                self.assertTrue(w.preview_worker.wait(5000))
                self.app.processEvents()
                finish_worker()
            self.assertEqual(set(w.pending), {selected[0].set_pv})
            self.assertEqual(io.values[selected[0].set_pv], -14)
            self.assertEqual(io.values[selected[1].set_pv], 0)
            self.assertEqual(status('QL18'), 'Restored manually')
            self.assertEqual(status('QL19'), 'Complete · restored')
            self.assertIn('Cycle failed', status('QL17'))
            log = (directory / '0' / 'events.jsonl').read_text().splitlines()
            self.assertEqual(json.loads(log[-1])['event'], 'partial')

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
