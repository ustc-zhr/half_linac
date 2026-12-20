"""Deterministic nanosecond boundaries. No sleeps, devices or optimizer needed."""
from dataclasses import FrozenInstanceError
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from repo_bootstrap import ensure_repo_import_path
ensure_repo_import_path(__file__)

from half_linac.src.apps.emit_measure.paired_study.archive import Journal, replay
from half_linac.src.apps.emit_measure.paired_study.timing import (
    ActionCost, Budget, PhaseError, TimedArm,
)


class Clock:
    def __init__(self):
        self.ns = 0
        self.writes = []
        self.delays = {}
        self.fail = None

    def __call__(self):
        return self.ns

    def record(self, kind, **data):
        self.writes.append((kind, data))
        self.ns += self.delays.get(kind, 0)
        if self.fail == kind:
            raise OSError(kind)


class TimingTests(unittest.TestCase):
    budget = Budget(search_ns=100, preparation_ns=5, scan_ns=20, restore_ns=8, buffer_ns=2)
    cost = ActionCost(decide_ns=2, acquire_ns=10, update_ns=5, publish_ns=3)

    def arm(self, method="E", *, start=True, stop=400, record=None):
        self.clock = Clock()
        arm = TimedArm(method, self.budget, self.cost, [0.], [(-2., 2.)],
                       stop_at_ns=stop, tolerance_a=.01, clock=self.clock,
                       record=record or self.clock.record)
        if start:
            self.assertFalse(arm.baseline("b1", [0.], passed=True))
            self.assertTrue(arm.baseline("b2", [0.], passed=True))
        return arm

    def batch(self, arm, number, charge=True, *, valid=True):
        self.assertTrue(arm.admit(f"a{number}"))
        self.assertTrue(arm.can_acquire())
        for i in range(arm.batch):
            arm.window(f"w{number}-{i}", charge_pass=charge)
        return arm.commit_action(valid=valid)

    def test_bad_configuration(self):
        for bad in (True, 1.5, -1, 0):
            with self.assertRaises(ValueError):
                Budget(bad, 0, 1, 1, 0)
            with self.assertRaises(ValueError):
                ActionCost(1, bad, 1, 1)
        with self.assertRaises(ValueError):
            self.arm(method="unknown")

    def test_global_budget_and_invalid_baselines(self):
        self.assertEqual(self.budget.total_ns, 195)
        arm = self.arm(start=False, stop=194)
        self.assertFalse(arm.can_scan())
        self.assertEqual(arm.summary()["reason"], "insufficient_total_time")
        self.assertFalse(arm.summary()["no_recommendation"])
        with self.assertRaises(PhaseError):
            arm.admit("impossible")
        arm = self.arm(start=False, stop=195)
        self.clock.ns = 5
        self.assertTrue(arm.can_scan())
        self.clock.ns += 1
        self.assertFalse(arm.can_scan())
        for current, passed in (([0.], False), ([.03], True), ([float("nan")], True)):
            arm = self.arm(start=False)
            arm.baseline("b1", [0.], passed=True)
            self.assertFalse(arm.baseline("b2", current, passed=passed))
            self.assertIsNone(arm.t0)
            self.assertEqual(arm.phase, "restore")

    def test_start_after_both_baselines_and_before_model_setup(self):
        arm = self.arm(start=False)
        self.clock.delays.update(baseline_score=7, search_start=3)
        self.assertFalse(arm.baseline("b1", [0.], passed=True))
        self.assertIsNone(arm.t0)
        with self.assertRaises(PhaseError):
            arm.admit("bad")
        self.assertTrue(arm.baseline("b2", [.005], passed=True))
        self.assertEqual((arm.t0, arm.deadline, self.clock.ns), (14, 114, 17))
        self.clock.ns += 78  # initialization
        with patch("time.time", return_value=-99999):
            self.assertFalse(arm.admit("too_slow"))
            self.assertIsNone(arm.freeze(early_reason="no_room"))
        self.assertEqual(arm.summary()["unused_ns"], 19)
        self.assertTrue(arm.summary()["no_recommendation"])
        self.assertEqual(arm.phase, "restore")

    def test_never_shorten_search_to_cover_baseline_overrun(self):
        arm = self.arm(start=False, stop=195)
        arm.baseline("b1", [0.], passed=True)
        self.clock.ns = 46
        self.assertFalse(arm.baseline("b2", [0.], passed=True))
        self.assertIsNone(arm.deadline)
        self.assertEqual(arm.summary()["reason"], "insufficient_search_time")

    def test_intent_io_and_decision_are_charged(self):
        for method in ("E", "C"):
            arm = self.arm(method)
            self.clock.ns = 80
            self.clock.delays["admission_request"] = 1
            self.assertFalse(arm.admit("intent"))
            self.assertEqual(self.clock.writes[-1][0], "admission_denied")
            arm = self.arm(method)
            self.clock.ns = 80
            self.assertTrue(arm.admit("long"))
            self.clock.ns += 3
            self.assertFalse(arm.can_acquire())
            with self.assertRaises(PhaseError):
                arm.window("unadmitted", charge_pass=True)
            self.assertEqual(arm.summary()["attempts"], 0)

    def test_exact_durable_publication_boundary(self):
        for delta in (-1, 0, 1):
            with self.subTest(delta=delta):
                arm = self.arm()
                version = self.batch(arm, 1)
                self.clock.ns = arm.deadline - 5
                self.clock.delays["candidate_data"] = 5 + delta
                ok = arm.publish("p", version, [1.], eligible=True, evidence={"score": .7})
                self.assertEqual(ok, delta <= 0)
                self.clock.ns = max(arm.deadline, self.clock.ns)
                locked = arm.freeze()
                if ok:
                    self.assertEqual(locked.completed_ns, arm.deadline + delta)
                    self.assertEqual(arm.summary()["snapshot_age_ns"], -delta)
                else:
                    self.assertIsNone(locked)
                    self.assertEqual(arm.summary()["unused_model_windows"], 1)
                self.assertFalse(arm.publish("post", version, [2.], eligible=True, evidence={}))
                self.assertIs(arm.freeze(), locked)

    def test_batch_commit_is_timed_and_missing_charge_has_no_denominator(self):
        for now in (99, 100, 101):
            arm = self.arm()
            self.clock.delays["batch_data"] = now
            version = self.batch(arm, 1, charge=None)
            self.assertEqual(version, 1 if now <= arm.deadline else None)
            self.assertIsNone(arm.summary()["H"])
            self.assertEqual(arm.summary()["on_time"], 1)
            if version is None:
                with self.assertRaises(ValueError):
                    arm.publish("bad", 1, [0.], eligible=True, evidence={})

    def test_crossing_scan_credits_exposure_but_never_model(self):
        arm = self.arm("C")
        self.assertEqual(self.batch(arm, 1), 1)
        self.assertTrue(arm.publish("first", 1, [1.], eligible=True, evidence={}))
        self.assertTrue(arm.admit("straddle"))
        for i in range(21):
            self.clock.ns = 81 + i
            arm.window(f"late{i}", charge_pass=None if i == 0 else i != 1)
        self.assertIsNone(arm.commit_action())
        self.assertEqual(arm.freeze().proposal_id, "first")
        s = arm.summary()
        self.assertEqual((s["attempts"], s["on_time"], s["late"]), (42, 41, 1))
        self.assertEqual((s["valid"], s["hits"], s["H"]), (40, 39, 39/40))
        self.assertEqual((s["model_windows"], s["locked_windows"]), (21, 21))

    def test_partial_scan_and_image_failure_keep_charge(self):
        arm = self.arm("C")
        arm.admit("partial")
        arm.window("w", charge_pass=False)
        self.assertIsNone(arm.commit_action())
        self.assertEqual(arm.summary()["H"], 0)
        self.assertEqual(self.batch(arm, 1), 1)
        arm = self.arm()
        self.assertIsNone(self.batch(arm, 1, valid=False))
        self.assertEqual(self.batch(arm, 2, False), 1)
        arm.admit("interrupted")
        self.clock.ns = 100
        arm.freeze()
        self.assertEqual(arm.summary()["H"], .5)
        self.assertEqual(arm.summary()["model_windows"], 1)
        self.assertEqual(arm.summary()["unused_model_windows"], 1)

    def test_slow_and_rejected_proposals_do_not_replace_snapshot(self):
        arm = self.arm()
        for i in range(1, 4):
            self.assertEqual(self.batch(arm, i), i)
        point, evidence = [1.], {"nested": [1]}
        self.assertTrue(arm.publish("p2", 2, point, eligible=True, evidence=evidence))
        point[0], evidence["nested"][0] = -1., 3
        for name, version, passed in (("old", 1, True), ("dup", 2, True), ("bad", 3, False)):
            self.assertFalse(arm.publish(name, version, [-1.], eligible=passed, evidence={}))
        for name, version, x in (("p2", 3, 0), ("future", 4, 0), ("domain", 3, 3)):
            with self.assertRaises(ValueError):
                arm.publish(name, version, [x], eligible=True, evidence={})
        self.clock.ns = 101
        self.assertFalse(arm.publish("late", 3, [-1.], eligible=True, evidence={}))
        locked = arm.freeze()
        self.assertEqual((locked.proposal_id, locked.current_a), ("p2", (1.,)))
        self.assertEqual(json.loads(locked.evidence_json), {"nested": [1]})
        self.assertEqual(arm.summary()["unused_model_windows"], 1)
        with self.assertRaises(FrozenInstanceError):
            locked.version = 4

    def test_duplicate_ids_and_invalid_transitions(self):
        arm = self.arm()
        with self.assertRaises(PhaseError):
            arm.freeze()
        with self.assertRaises(PhaseError):
            arm.freeze(early_reason="no_room")
        with self.assertRaises(ValueError):
            arm.admit("b1")
        arm.admit("a")
        with self.assertRaises(PhaseError):
            arm.admit("b")
        with self.assertRaises(ValueError):
            arm.window("a", charge_pass=True)
        arm.window("x", charge_pass=False)
        with self.assertRaises(PhaseError):
            arm.window("y", charge_pass=True)
        self.assertEqual(arm.commit_action(), 1)
        with self.assertRaises(PhaseError):
            arm.commit_action()
        with self.assertRaises(PhaseError):
            arm.verification("v1", [0.], passed=True)

    def test_two_holdouts_and_unverified_recovery(self):
        arm = self.arm()
        version = self.batch(arm, 1)
        arm.publish("p", version, [.007], eligible=True, evidence={})
        self.clock.ns = 85
        arm.freeze(early_reason="no_room")
        self.assertTrue(arm.summary()["at_start"])
        for i, passed in enumerate((False, True)):
            self.assertTrue(arm.can_scan())
            self.clock.ns += 20
            arm.verification(f"v{i}", [.007], passed=passed)
            with self.assertRaises(PhaseError):
                arm.admit(f"extra{i}")
        self.assertFalse(arm.can_scan())
        self.clock.ns += 4
        arm.restoration(verified=False)
        s = arm.summary()
        self.assertEqual(s["verification"], [False, True])
        self.assertEqual((s["total_ns"], s["model_windows"], s["H"]), (129, 1, 1.))
        self.assertFalse(s["restored"])
        with self.assertRaises(PhaseError):
            arm.restoration(verified=True)

    def test_verification_mismatch_and_reserve_overrun(self):
        for problem in ("wrong", "before", "during"):
            arm = self.arm(stop=195)
            arm.publish("p", self.batch(arm, 1), [.5], eligible=True, evidence={})
            self.clock.ns = 100
            arm.freeze()
            if problem == "wrong":
                with self.assertRaises(PhaseError):
                    arm.verification("v1", [.7], passed=True)
            elif problem == "before":
                self.clock.ns = 146
                self.assertFalse(arm.can_scan())
            else:
                self.clock.ns = 186
                arm.verification("v1", [.5], passed=True)
            self.assertEqual(arm.phase, "restore")
            self.clock.ns = 201
            arm.restoration(verified=True)
            self.assertEqual(arm.summary()["overrun_ns"], 6)

    def test_in_flight_poll_does_not_extend_global_budget(self):
        arm = self.arm("C", stop=195)
        arm.admit("scan")
        self.clock.ns = 101
        self.assertTrue(arm.can_continue())  # safe wind-down only
        arm.window("late", charge_pass=True)
        self.clock.ns = 185
        self.assertFalse(arm.can_continue())
        self.assertEqual(arm.summary()["reason"], "global_limit")
        self.assertEqual(arm.summary()["late"], 1)
        self.assertEqual(arm.phase, "restore")
        arm.restoration(verified=True)
        self.assertFalse(arm.can_continue())

    def test_user_abort_journal_failure_and_clock_anomaly(self):
        for reason in ("operator_stop", "interlock", "journal_failure", "clock_failure"):
            arm = self.arm()
            self.clock.ns = 10
            self.batch(arm, 1)
            if reason == "journal_failure":
                self.clock.fail = "candidate_data"
                with self.assertRaises(OSError):
                    arm.publish("p", 1, [0.], eligible=True, evidence={})
            elif reason == "clock_failure":
                self.clock.ns = 9
                with self.assertRaises(PhaseError):
                    arm.admit("backwards")
            else:
                arm.admit("processing")
                arm.abort(reason)
            self.assertEqual(arm.phase, "restore")
            self.assertEqual(arm.summary()["reason"], reason)
            self.assertFalse(arm.publish("more", 1, [1.], eligible=True, evidence={}))
            with self.assertRaises(PhaseError):
                arm.freeze()
            self.clock.ns = 20
            arm.restoration(verified=True)
            self.assertEqual(arm.phase, "done")

    def test_journal_keeps_input_and_publication_receipts(self):
        with TemporaryDirectory() as tmp:
            path = Path(tmp) / "run"
            journal = Journal(path, {"attempt_id": "offline"})
            arm = self.arm(record=journal.record)
            self.clock.ns = 7
            version = self.batch(arm, 1)
            self.clock.ns = 23
            arm.publish("p", version, [.4], eligible=True, evidence={"source": "test"})
            self.clock.ns = 30
            arm.freeze(early_reason="algorithm_stopped")
            arm.verification("v1", [.4], passed=True)
            arm.verification("v2", [.4], passed=True)
            arm.restoration(verified=True)
            journal.seal(arm.summary())
            events = replay(path)
            by_kind = {e["kind"]: e["data"] for e in events}
            self.assertEqual(by_kind["batch_committed"]["completed_ns"], 7)
            self.assertEqual(by_kind["candidate_data"]["input_ns"], 7)
            self.assertEqual(by_kind["published"]["completed_ns"], 23)
            self.assertEqual(by_kind["lock"]["snapshot"]["completed_ns"], 23)
            self.assertEqual(by_kind["finish"], arm.summary())
            self.assertEqual([e["kind"] for e in events].count("verification_score"), 2)
            with self.assertRaises(FileExistsError):
                Journal(path, {"attempt_id": "no_restart"})


if __name__ == "__main__":
    unittest.main()
