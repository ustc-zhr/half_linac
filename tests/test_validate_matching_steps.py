"""Offline tests for matching pause rules and fractional corrections."""
from unittest import TestCase
from unittest.mock import patch

from scripts import validate_matching_steps as steps


def row(index, x, y, actual, action="step"):
    return dict(step=index, PRF07=x, PRF08=y, truth_x=actual, truth_y=1., group="B",
                primary="PRF07", gain=.5, action=action, **{n: .01*index for n in steps.QT})


class MatchingStepTests(TestCase):
    def test_both_must_call_for_a_change(self):
        self.assertEqual(steps.stop({"PRF07": 1.01, "PRF08": 1.}, 1.02), "both_in_band")
        self.assertEqual(steps.stop({"PRF07": 1.02, "PRF08": 1.2}, 1.02), "review")
        self.assertIsNone(steps.stop({"PRF07": 1.0201, "PRF08": 1.2}, 1.02))
        self.assertEqual(steps.stop({"PRF07": 1.03, "PRF08": 1.21}, 1.02,
                                    {"PRF07": 1.04, "PRF08": 1.2}), "no_progress")
        for invalid in ({}, {"PRF07": 1.1}, {"PRF07": 1.1, "PRF08": None},
                        {"PRF07": 1.1, "PRF08": float("nan")}):
            self.assertEqual(steps.stop(invalid, 1.01), "invalid")

    def test_stop_uses_first_crossing_not_best_truth(self):
        history = [row(0, 1.2, 1.21, 1.12), row(1, 1.04, 1.06, 1.),
                   row(2, 1.012, 1.019, 1.014), row(3, 1.005, 1.006, 1.03, "both_in_band")]
        for limit, index in ((1.01, 3), (1.02, 2), (1.04, 1)):
            self.assertEqual(steps.endpoint(history, limit)[0]["step"], index)
        self.assertEqual(steps.summarize(history, 1.02)["final_met"], 0)
        for r in history:
            r["truth_x"] = 10-r["step"]
        self.assertEqual(steps.endpoint(history, 1.02)[0]["step"], 2)
        with self.assertRaises(ValueError):
            steps.endpoint(history[:1], 1.02)

    def test_protection_and_missed_correction_are_distinct(self):
        history = [row(0, 1.011, 1.015, 1.001), row(1, 1.002, 1.005, 1.03, "both_in_band")]
        self.assertEqual(steps.summarize(history, 1.01)["lost_match"], 1)
        paused = steps.summarize(history, 1.02)
        self.assertEqual((paused["steps"], paused["missed_start"], paused["max_delta_k1"]), (0, 0, 0))
        history[0]["truth_x"] = 1.03
        self.assertEqual(steps.summarize(history, 1.02)["missed_start"], 1)

    def test_steps_are_applied_to_current_snapshot(self):
        k = {n: 1. for n in steps.QT}
        first = steps.interpolate(k, {n: 3. for n in k}, .5)
        second = steps.interpolate(first, {n: 1. for n in k}, .25)
        self.assertEqual(second, {n: 1.75 for n in k})
        self.assertEqual(k, {n: 1. for n in k})
        with self.assertRaises(ValueError):
            steps.interpolate(first, {}, .5)

    def test_cross_screen_veto_checks_the_partial_step(self):
        inputs = {"PRF07": "first", "PRF08": "other"}
        values = {"PRF07": 1.12, "PRF08": 1.15}
        current = {n: 1. for n in steps.QT}
        goal = {n: 3. for n in steps.QT}
        with patch.object(steps, "estimate", side_effect=[1.08, 1.16]) as predict:
            self.assertIsNone(steps.move(None, inputs, values, None, current, goal, .25))
            self.assertEqual(predict.call_args.args[1], "other")
            self.assertEqual(predict.call_args.args[-1], {n: 1.5 for n in steps.QT})
