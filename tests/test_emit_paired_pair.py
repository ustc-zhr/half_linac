"""Offline acceptance for paired order, time, drift, evidence and recovery."""
from contextlib import redirect_stdout
import csv
from dataclasses import replace
import io
import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from repo_bootstrap import ensure_repo_import_path
ensure_repo_import_path(__file__)

from half_linac.src.apps.emit_measure.paired_study.archive import Journal
from half_linac.src.apps.emit_measure.paired_study.pair import run_pair
from half_linac.src.apps.emit_measure.paired_study.pair_demo import PairBench, smoke_plan
from half_linac.src.apps.emit_measure.paired_study.pair_report import export_pairs, replay_pair
from scripts import run_emit_pair


class PairTests(unittest.TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.base = Path(tmp.name)
        self.root = self.base / "pair"
        plan = smoke_plan()
        self.plan = replace(plan, budget=replace(plan.budget, search_ns=22))
        self.machine = PairBench(self.plan, "EC")

    def execute(self, **options):
        opts = dict(order="EC", stop_at_ns=2*self.plan.budget.total_ns,
                    drift_limit_pct=5., clock=self.machine.clock, synthetic=True)
        result = run_pair(self.machine, self.plan, self.root, **{**opts, **options})
        self.assertEqual(replay_pair(self.root), result)
        return result

    def cli(self, *args):
        stream = io.StringIO()
        with redirect_stdout(stream), patch.object(sys, "argv", ["run_emit_pair.py", *map(str, args)]):
            self.assertEqual(run_emit_pair.main(), 0)
        return json.loads(stream.getvalue())

    def test_two_orders_reproduce_from_archives_and_export_e_minus_c(self):
        for order in ("EC", "CE"):
            directory = self.base / order
            pair = self.cli("--demo", order, directory)
            self.assertEqual(pair, self.cli("--replay", directory))
            self.assertTrue(pair["complete"], pair["reason"])
            e, c = (pair["arms"][key]["result"] for key in "EC")
            self.assertEqual(e["timing"]["model_windows"], 12)
            self.assertEqual(c["timing"]["model_windows"], 168)
            self.assertEqual(pair["arms"]["C"]["search_scans"], 8)
            self.assertEqual(pair["delta_G_pp"], e["metrics"]["G"] - c["metrics"]["G"])
            self.assertEqual(pair["delta_H_pp"], 100*(e["metrics"]["H"] - c["metrics"]["H"]))
            for arm in (e, c):
                self.assertEqual(arm["restoration"], "verified")
                self.assertEqual(len(arm["metrics"]["baseline_mm_mrad"]), 2)
                self.assertEqual(arm["metrics"]["verification_pass"], [True, True])
        target = self.base / "pairs.csv"
        stats = self.cli("--export", target, self.base / "CE", self.base / "EC")
        self.assertEqual((stats["planned"], stats["started"], stats["complete"]), (2, 2, 2))
        with target.open(encoding="utf-8-sig") as stream:
            rows = list(csv.DictReader(stream))
        self.assertEqual([r["order"] for r in rows], ["CE", "EC"])
        self.assertEqual(float(rows[0]["E_verify1_ict1_pc"]), 420.)
        before = target.read_bytes()
        with self.assertRaises(FileExistsError):
            export_pairs([self.base / "EC"], target)
        self.assertEqual(target.read_bytes(), before)

    def test_config_diff_and_short_budget_do_not_prepare(self):
        changed = replace(self.plan, scan=replace(self.plan.scan, limits_pc=(401., 390.)))
        result = self.execute(second_plan=changed)
        self.assertIn("scan.limits_pc[0]", result["reason"])
        self.assertFalse(result["started"])
        other = self.root
        self.root = self.base / "short"
        result = self.execute(stop_at_ns=2*self.plan.budget.total_ns - 1)
        self.assertEqual(result["reason"], "insufficient_pair_time")
        self.assertEqual((self.machine.prepared, self.machine.calls), (0, 0))
        stats = export_pairs([other, self.root], self.base / "empty.csv")
        self.assertEqual(stats["complete"], 0)
        self.assertIsNone(stats["mean_delta_G_pp"])
        self.assertEqual(stats["mean_delta_G_missing_pairs_zero_pp"], 0.)

    def test_late_transition_blocks_arm_two(self):
        def delayed(method, kind, data):
            if kind == "arm_end":
                self.machine.extra_ticks += 1000
        result = self.execute(progress=delayed)
        self.assertEqual(result["reason"], "insufficient_second_arm_time")
        self.assertEqual(self.machine.restores, 1)
        self.assertFalse((self.root / "C").exists())

    def test_clock_regression_between_arms_never_renews_session(self):
        def rollback(method, kind, data):
            if kind == "arm_end":
                self.machine.extra_ticks = -1
        result = self.execute(progress=rollback)
        self.assertEqual(result["reason"], "pair_clock_failure")
        self.assertEqual(self.machine.restores, 1)
        self.assertFalse((self.root / "C").exists())

    def test_setting_drift_is_rejected_before_second_prepare(self):
        def drift(method, kind, data):
            if kind == "arm_end":
                self.machine.state["exposure"] = 2.
        result = self.execute(progress=drift)
        self.assertFalse(result["complete"])
        self.assertIn("exposure", result["reason"])
        self.assertEqual((self.machine.prepared, self.machine.restores), (1, 1))
        self.assertIsNone(result["delta_G_pp"])

    def test_drift_flag_is_not_an_exclusion(self):
        result = self.execute(drift_limit_pct=0.)
        self.assertTrue(result["complete"])
        self.assertIn("between_baselines", result["flags"])
        self.assertIsNotNone(result["delta_G_pp"])
        self.assertEqual(len(result["readback_delta_a"]), 3)

    def test_cancellation_or_failed_restore_never_starts_second_arm(self):
        result = self.execute(cancelled=lambda: self.machine.calls >= 5)
        self.assertIn("operator_stop", result["reason"])
        self.assertEqual(self.machine.restores, 1)
        self.assertFalse((self.root / "C").exists())
        self.root = self.base / "fault"
        self.machine = PairBench(self.plan, "EC")
        with patch.object(self.machine, "restore", side_effect=RuntimeError("rollback blocked")):
            result = self.execute()
        self.assertIn("rollback blocked", result["reason"])
        self.assertEqual(result["arms"]["E"]["result"]["status"], "restore_failed")
        self.assertFalse((self.root / "C").exists())

    def test_interlock_settle_timeout_and_unstable_readback(self):
        for reason in ("interlock", "settle timeout"):
            self.root = self.base / reason
            self.machine = PairBench(self.plan, "EC")
            with patch.object(self.machine, "acquire", side_effect=RuntimeError(reason)):
                result = self.execute()
            self.assertIn(reason, result["reason"])
            self.assertEqual(self.machine.restores, 1)
            self.assertFalse((self.root / "C").exists())
        self.root = self.base / "drift"
        self.machine = PairBench(self.plan, "EC")
        self.machine.state["current_readback_a"][1] = .01
        self.assertIn("readback", self.execute()["reason"])
        self.assertEqual(self.machine.prepared, 0)

    def test_reorder_duplicate_and_corrupt_evidence(self):
        expected = self.execute()
        path = self.root / "C" / "events.jsonl"
        lines = path.read_bytes().splitlines(keepends=True)
        path.write_bytes(b"".join(reversed(lines)))
        self.assertEqual(replay_pair(self.root), expected)
        target = self.base / "invalid.csv"
        for bad in (lines + lines[:1], [lines[0].replace(b'"R1"', b'"R9"')] + lines[1:]):
            path.write_bytes(b"".join(bad))
            with self.assertRaisesRegex(ValueError, "Arm C: .*checksum"):
                export_pairs([self.root], target)
            self.assertFalse(target.exists())
        path.write_bytes(b"".join(lines))
        with self.assertRaisesRegex(ValueError, "unique"):
            export_pairs([self.root, self.root], target)
        frame = next((self.root / "E" / "frames").glob("*.npz"))
        frame.write_bytes(b"changed")
        with self.assertRaisesRegex(ValueError, "artifact"):
            export_pairs([self.root], target)
        self.assertFalse(target.exists())

    def test_storage_failure_preserves_unsealed_attempt_and_prevents_restart(self):
        original = Journal.record
        def fail(journal, kind, **data):
            if kind == "query":
                journal.failed = True
                raise OSError("storage fault")
            original(journal, kind, **data)
        with patch.object(Journal, "record", fail), self.assertRaisesRegex(OSError, "verified"):
            self.execute()
        self.assertEqual(self.machine.restores, 1)
        self.assertFalse((self.root / "C").exists())
        with self.assertRaisesRegex(ValueError, "Unsealed"):
            replay_pair(self.root)
        with self.assertRaises(FileExistsError):
            self.execute()

    def test_invalid_order_and_live_backend(self):
        with self.assertRaises(ValueError):
            self.execute(order="EE")
        self.machine.backend = "real"
        with self.assertRaises(ValueError):
            self.execute()
        self.assertFalse(self.root.exists())


if __name__ == "__main__":
    unittest.main()
