"""PRFD measurement, review and restoration contracts without IOC or Elegant."""
from pathlib import Path
from types import SimpleNamespace
import tempfile
import unittest
from unittest.mock import patch

import numpy as np

from repo_bootstrap import ensure_repo_import_path
ensure_repo_import_path(__file__)
from half_linac.src.apps.emit_measure import matching_prfd as prfd
from half_linac.src.apps.emit_measure.algorithms.matching_blackbox import SearchOptions
from half_linac.src.apps.emit_measure.matching import Cancelled, MagnetLimit, TwissTarget

TARGET = {p: TwissTarget(**t) for p, t in prfd.CAL["reference"].items()}
BEFORE = [[.112, 1.258], [.073, 1.61], [.098, 1.023]]
AFTER = [[.131, .974], [.078, 1.347], [.097, .793]]
LIMITS = {"QT01": MagnetLimit(-.01, .01, .006)}


class FakeVM(prfd.DumpVM):
    def __init__(self):
        self.original = dict.fromkeys(prfd.QT+prfd.QDU, 0.)
        self.state = dict(lattice={n: dict(K1="0") for n in self.original})
        self.inputs = dict(vm_run=dict(calculation=42))
        self.scans = []
        self.trial_score = 1.05

    def check(self, changes, target):
        self.set_k1(changes)
        value = abs(self.settings()["QT01"])
        plane = dict(peak_mm=1.+12*value, norm_um=1., bmag=self.trial_score if value else 1.3)
        return dict(x=plane, y=plane, lost=0)

    def scan(self):
        self.scans.append(self.settings())
        return BEFORE if not self.settings()["QT01"] else AFTER


class PRFDTests(unittest.TestCase):
    def test_only_half_vm_can_read_inputs_and_stale_snapshot_is_rejected(self):
        context = SimpleNamespace(machine=SimpleNamespace(id="half"), control_backend=SimpleNamespace(name="real"))
        with patch.object(prfd.particles, "read_observation") as read:
            with self.assertRaisesRegex(ValueError, "HALF VM"):
                prfd.snapshot(context)
            read.assert_not_called()
        with patch.object(prfd, "snapshot", return_value=(dict(input_version="new"), {})):
            with self.assertRaisesRegex(ValueError, "changed"):
                prfd.DumpVM(context, None, "old", lambda: False)

    def test_custom_target_rescores_same_twiss_and_bad_images_fail(self):
        observed = prfd.estimate(AFTER, TARGET)
        custom = {p: TwissTarget(plane["beta"], plane["alpha"]) for p, plane in observed.items()}
        self.assertGreater(prfd.worst(observed), 1.01)
        self.assertAlmostEqual(prfd.worst(prfd.estimate(AFTER, custom)), 1.)
        for invalid in (AFTER[:2], [[1, 0]]*3, [[float("nan"), 1]]*3):
            with self.assertRaisesRegex(ValueError, "width pairs"):
                prfd.estimate(invalid, TARGET)

    def test_limits_fresh_repeats_apply_restore_and_tracking_veto(self):
        vm = FakeVM()
        report = prfd.optimize(vm, TARGET, LIMITS, SearchOptions(budget=8), .01, {})
        self.assertEqual((report["outcome"], report["frames"]), ("improved", 30))
        self.assertEqual(len(vm.scans), 10)
        self.assertTrue(report["blocked"])
        self.assertTrue(all(abs(s["QT01"]) <= .05/12 and s["QT02"] == 0 for s in vm.scans))
        self.assertEqual(vm.scans[-2:], [vm.scans[report["selected"]]]*2)
        self.assertEqual(vm.settings(), vm.original)
        vm.replay(report, best=True)
        self.assertEqual(vm.settings(), vm.scans[-1])
        vm.replay(report, best=False)
        self.assertEqual(vm.settings(), vm.original)
        vm.trial_score = 1.4
        rejected = prfd.optimize(vm, TARGET, LIMITS, SearchOptions(budget=8), .01, {})
        self.assertEqual(rejected["outcome"], "hold")
        self.assertEqual([r["k1"] for r in rejected["history"]], [r["k1"] for r in report["history"]])
        with self.assertRaisesRegex(ValueError, "improvement"):
            vm.replay(rejected, best=True)
        self.assertEqual(vm.settings(), vm.original)

    def test_confirmation_disagreement_cannot_apply(self):
        vm = FakeVM()
        with patch.object(vm, "scan", side_effect=[BEFORE, AFTER, AFTER, AFTER, BEFORE, BEFORE]):
            report = prfd.optimize(vm, TARGET, LIMITS, SearchOptions(budget=4), .01, {})
            self.assertEqual(report["outcome"], "hold")
            self.assertEqual(vm.settings(), vm.original)

    def test_interruption_and_invalid_image_restore_all_settings(self):
        for error in (Cancelled("stop"), ValueError("image")):
            vm = FakeVM()
            def fail():
                vm.set_k1({"QDU01": 1., "QDU02": .23})
                raise error

            with patch.object(vm, "scan", side_effect=fail), self.assertRaises(type(error)):
                prfd.optimize(vm, TARGET, LIMITS, SearchOptions(), .01, {})
            self.assertEqual(vm.settings(), vm.original)
        vm = FakeVM()
        vm.geometry = SimpleNamespace(shape=(3, 3), pixel_width_mm=1.)
        vm.line = []
        with tempfile.TemporaryDirectory() as folder, patch.object(vm, "track", side_effect=InterruptedError):
            vm.folder = Path(folder)
            with self.assertRaises(InterruptedError):
                prfd.DumpVM.scan(vm)
            self.assertEqual(vm.settings(), vm.original)

    def test_replay_failure_discards_applied_point(self):
        vm = FakeVM()
        report = prfd.optimize(vm, TARGET, LIMITS, SearchOptions(budget=4), .1, {})
        self.assertEqual(report["outcome"], "target_met")
        vm.trial_score = 1.2
        with self.assertRaisesRegex(ValueError, "replay"):
            vm.replay(report, best=True)
        self.assertEqual(vm.settings(), vm.original)
