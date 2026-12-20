"""R1 integration uses injected signals and the real numerical algorithms."""
from dataclasses import replace
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from repo_bootstrap import ensure_repo_import_path
ensure_repo_import_path(__file__)

from half_linac.src.apps.emit_measure.paired_study.archive import Journal, replay
from half_linac.src.apps.emit_measure.paired_study.r0_demo import DemoMachine
from half_linac.src.apps.emit_measure.paired_study.r1 import run_arm
from half_linac.src.apps.emit_measure.paired_study.r1_adapters import best_scan, EAdapter
from half_linac.src.apps.emit_measure.paired_study.r1_demo import smoke_plan, synthetic_clock
from half_linac.src.apps.emit_measure.paired_study.r1_report import metrics, replay_arm


class Signals(DemoMachine):
    low = ()
    invalid = ()
    fail_restore = False

    def acquire(self, *args, **kwargs):
        raw = super().acquire(*args, **kwargs)
        if self.calls in self.low:
            for s in raw["charge_windows"]["ict2"]["samples"]:
                s["value"] = .1
        if self.calls in self.invalid:
            raw["metadata"]["frames"][0]["quality"]["x"]["usable"] = False
        return raw

    def restore(self, state):
        super().restore(state)
        if self.fail_restore:
            self.state["scan_k1"] += .1


class R1Tests(unittest.TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name) / "attempt"
        self.p = smoke_plan()
        self.m = Signals()

    def execute(self, method="C", *, ticks=None, clock=None, **kwargs):
        if ticks:
            self.p = replace(self.p, budget=replace(self.p.budget, search_ns=ticks))
        result = run_arm(self.m, self.p, method, self.root, stop_at_ns=650,
                         clock=clock or synthetic_clock(self.m, self.p, method), **kwargs)
        self.assertEqual(self.m.restores, 1)
        self.assertEqual(replay_arm(self.root), result)
        self.events = replay(self.root)
        return result

    def rows(self, kind):
        return [e["data"] for e in self.events if e["kind"] == kind]

    def test_full_e_charge_only_seed_and_detached_snapshot(self):
        original = EAdapter.snapshot
        def verify(adapter):
            self.assertIsNone(adapter.core._models)
            state = (adapter.core.attempts, list(adapter.core._previous_minima))
            result = original(adapter)
            self.assertIsNone(adapter.core._models)
            self.assertEqual((adapter.core.attempts, adapter.core._previous_minima), state)
            return result
        with patch.object(EAdapter, "snapshot", verify):
            result = self.execute("E")
        self.assertEqual(result["status"], "completed", result)
        self.assertEqual(self.m.calls, 2*42 + 12)
        self.assertEqual([q["phase"] for q in self.rows("query")], ["initial"]*10 + ["active"]*2)
        proposals = self.rows("proposal")
        self.assertEqual([p["version"] for p in proposals], [10, 12])
        cp = proposals[-1]["checkpoint"]
        self.assertEqual(len(cp["observations"]), 12)
        self.assertEqual(cp["charge_baseline"]["charges_nc"], {"ict1": .42, "ict2": .41})
        self.assertAlmostEqual(cp["config"]["ict2"]["minimum_nc"], .39)
        self.assertEqual([w["measurement_id"] for w in cp["observations"]],
                         [w["window_id"] for w in self.rows("window") if w["phase"] == "search"])
        self.assertEqual(result["metrics"]["verification_pass"], [True, True])
        self.assertEqual(result["timing"]["model_windows"], 12)
        self.assertEqual(result["restoration"], "verified")
        with self.assertRaises(FileExistsError):
            run_arm(self.m, self.p, "E", self.root, stop_at_ns=650, clock=lambda: 0)

    def test_full_c_six_plus_two_uses_mean_seed_and_earliest_feasible_scan(self):
        self.m.low = (1,)  # trimmed away in baseline one
        result = self.execute()
        self.assertEqual(result["status"], "completed", result)
        self.assertEqual(self.m.calls, 252)
        self.assertEqual([q["phase"] for q in self.rows("query")], ["initial"]*6 + ["active"]*2)
        scans = self.rows("scan_score")
        seed = self.rows("seed")[0]
        self.assertEqual(seed["objective"], .5)
        self.assertAlmostEqual(seed["reference_emit"], sum(result["metrics"]["baseline_mm_mrad"])/2)
        self.assertEqual(seed["charge_pc"], [420., 410.])
        self.assertEqual(len(self.rows("observation")), 8)
        self.assertEqual(result["timing"]["model_windows"], 168)
        best = best_scan(scans)
        locked = self.rows("lock")[0]["snapshot"]
        self.assertEqual(best["current_a"], locked["current_a"])
        self.assertEqual([s["current_a"] for s in scans[-2:]], [locked["current_a"]]*2)
        self.assertIs(best_scan([best, dict(best, scan_id="tie")]), best)
        self.assertEqual(self.m.snapshot(), Signals().snapshot())

    def test_first_charge_rejection_still_executes_second_holdout(self):
        self.m.low = range(64, 85)
        result = self.execute(ticks=22)
        self.assertEqual(self.m.calls, 105)
        self.assertEqual(result["metrics"]["verification_pass"], [False, True])
        self.assertEqual(result["metrics"]["G"], 0.)
        self.assertEqual(result["metrics"]["result"], "verification_failed")
        self.assertIsNotNone(result["metrics"]["signed_percent"])
        self.assertEqual(result["metrics"]["H"], 1.)
        self.assertEqual(len(self.rows("observation")), 1)

    def test_no_feasible_c_candidate_never_falls_back_to_baseline(self):
        self.m.low = range(43, 64)
        result = self.execute(ticks=22)
        self.assertEqual(result["metrics"]["result"], "no_recommendation")
        self.assertEqual(result["metrics"]["G"], 0.)
        self.assertEqual(result["metrics"]["H"], 0.)
        self.assertEqual(result["exposure"]["longest_low_streak"], 21)
        self.assertEqual(result["exposure"]["monitors"]["ict1"]["hits"], 21)
        self.assertEqual(len(self.rows("observation")), 1)
        self.assertEqual(len(self.rows("verification_score")), 0)

    def test_crossing_scan_retains_charge_only(self):
        result = self.execute(ticks=21, clock=lambda: self.m.calls + int(self.m.calls >= 63))
        self.assertEqual(self.m.calls, 63)
        self.assertEqual(result["timing"]["on_time"], 20)
        self.assertEqual(result["timing"]["late"], 1)
        self.assertEqual(result["timing"]["model_windows"], 0)
        self.assertFalse(self.rows("observation"))
        self.assertEqual(result["metrics"]["H"], 1.)

    def test_retry_keeps_both_exposures_but_one_model_input(self):
        self.m.invalid = self.m.low = (43,)
        self.p = replace(self.p, retries=1)
        result = self.execute(ticks=23)
        self.assertEqual(self.m.calls, 106)
        self.assertEqual(result["timing"]["attempts"], 22)
        self.assertEqual(result["timing"]["model_windows"], 21)
        self.assertEqual(result["metrics"]["H"], 21/22)
        self.assertEqual(self.rows("failure")[0]["window_id"], "w043-1")
        self.assertEqual(self.rows("batch_data")[0]["window_ids"][0], "w043-2")

    def test_e_continuous_k1_and_no_candidate_during_initialization(self):
        self.p = replace(self.p, e_config=replace(self.p.e_config, initial_design="random"))
        result = self.execute("E", ticks=15)
        self.assertEqual(result["metrics"]["G"], 0.)
        self.assertEqual(result["timing"]["model_windows"], 1)
        k1 = self.rows("query")[0]["k1"]
        self.assertNotIn(k1, self.p.scan.grid_k1)
        self.assertEqual(self.rows("window")[-1]["k1"], k1)
        self.assertFalse(self.rows("proposal"))

    def test_invalid_second_baseline_does_not_start_clock_or_optimizer(self):
        self.m.low = range(22, 43)
        result = self.execute()
        self.assertEqual(result["status"], "interrupted")
        self.assertIsNone(result["metrics"]["G"])
        self.assertIsNone(result["metrics"]["H"])
        self.assertFalse(self.rows("search_start"))
        self.assertFalse(self.rows("seed"))

    def test_cancel_is_not_zero_improvement(self):
        result = self.execute(cancelled=lambda: self.m.calls >= 44)
        self.assertEqual(result["status"], "interrupted")
        self.assertEqual(result["error"], "operator_stop")
        self.assertIsNone(result["metrics"]["G"])
        self.assertEqual(result["restoration"], "verified")

    def test_failed_recovery_keeps_scientific_result_separate(self):
        self.m.fail_restore = True
        result = self.execute(ticks=22)
        self.assertEqual(result["status"], "restore_failed")
        self.assertFalse(result["timing"]["restored"])
        self.assertIsNotNone(result["metrics"]["G"])

    def test_disk_failure_never_prevents_restore(self):
        original = Journal.record
        def fail(journal, kind, **data):
            if kind == "query":
                journal.failed = True
                raise OSError("no space")
            original(journal, kind, **data)
        with patch.object(Journal, "record", fail), self.assertRaisesRegex(OSError, "verified"):
            run_arm(self.m, self.p, "E", self.root, stop_at_ns=650, clock=lambda: self.m.calls)
        self.assertEqual(self.m.restores, 1)
        self.assertEqual(self.m.snapshot(), Signals().snapshot())
        with self.assertRaisesRegex(ValueError, "Unsealed"):
            replay_arm(self.root)

    def test_real_backend_and_insufficient_time_fail_before_preparation(self):
        self.m.backend = "real"
        with self.assertRaises(ValueError):
            run_arm(self.m, self.p, "C", self.root, stop_at_ns=650, clock=lambda: 0)
        self.assertFalse(self.root.exists())
        self.m.backend = "fake"
        r = run_arm(self.m, self.p, "E", self.root, stop_at_ns=20, clock=lambda: 0)
        self.assertEqual(r["status"], "interrupted")
        self.assertEqual((self.m.calls, self.m.restores), (0, 0))
        self.assertEqual(replay_arm(self.root), r)

    def test_invalid_plans_and_protocol_drift(self):
        for changes in (dict(initial_a=(2., 0., 0.)), dict(charge_floor_nc=(.1, 0.)),
                        dict(refresh_every=0), dict(c_seed=-1), dict(tolerance_a=-1.),
                        dict(e_config=replace(self.p.e_config, penalize_repeats=False)),
                        dict(e_config=replace(self.p.e_config, minimum_valid_fraction=.6))):
            with self.assertRaises(ValueError):
                replace(self.p, **changes)

    def test_gain_at_start_and_signed_regression_are_distinct(self):
        def scan(emit):
            return dict(passed=True, fit_valid=True, fits={"per_frame": {"emit_mm_mrad": emit}})
        timing = dict(no_recommendation=False, at_start=True, H=.4)
        base = [scan(10), scan(12)]
        r = metrics(base, [scan(8), scan(9)], timing, True)
        self.assertEqual(r["G"], 0)
        self.assertGreater(r["signed_percent"], 0)
        r = metrics(base, [scan(12), scan(13)], dict(timing, at_start=False), True)
        self.assertEqual(r["G"], 0)
        self.assertLess(r["signed_percent"], 0)


if __name__ == "__main__":
    unittest.main()
