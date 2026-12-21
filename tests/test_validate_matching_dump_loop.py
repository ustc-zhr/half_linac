"""Offline closed-loop decisions must remain blind to the independent QT06 audit."""
from copy import deepcopy
import unittest
from unittest.mock import patch

import numpy as np

from scripts import validate_matching_dump_loop as loop


def trial(score, actual, rejected=False):
    plane = dict(bmag=actual, peak_mm=.5)
    return dict(k1={}, score=score, actual=actual, stage=dict(x=plane, y=plane),
                violations=["X peak RMS"] if rejected else [])


class DumpLoopTests(unittest.TestCase):
    def test_blind_winner_and_quality_counterfactual_are_separate(self):
        rows = [trial(1.1, 1.1), trial(1.002, 1.02, True), trial(1.005, 1.001)]
        record = dict(arm="test", seed=1, fraction=0., rows=rows, picked=1)
        choice = loop.decision(record)
        self.assertTrue(choice["predicted_pass"])
        self.assertFalse(choice["actual_pass"])
        self.assertFalse(choice["quality_ok"])
        self.assertEqual(choice["veto_actual"], 1.001)
        self.assertEqual(loop.incumbent(rows), [1.1, 1.02, 1.02])
        summary = loop.aggregate([choice])
        self.assertEqual(summary["passed"], 0)
        self.assertEqual(summary["false_optical"], 1)
        self.assertEqual(summary["veto_pass"], 1)
        self.assertFalse(loop.prefix_pass(rows, 3))
        rows[2]["score"] = 1.001
        self.assertFalse(loop.prefix_pass(rows, 2))
        self.assertTrue(loop.prefix_pass(rows, 3))

    def test_only_selected_screen_widths_affect_feedback(self):
        model = loop.two.read(loop.CALIBRATION)["designs"]["QDU02_4"]
        widths = [[.10, .99], [.14, .89], [.63, .70], [.08, .92]]
        rows = [dict(k=a, qdu02=b, image=w, captured=.75, bmag=123.)
                for (a, b), w in zip(model["optics"], widths)]
        first = deepcopy(rows)
        a, observed = loop.observe(rows, model, .01, np.random.default_rng(5))
        self.assertEqual(rows, first)
        self.assertEqual(set(observed[0]), {"k", "qdu02", "image"})
        for r in rows:
            r.update(captured=1., bmag=1.)
        b, _ = loop.observe(rows, model, .01, np.random.default_rng(5))
        np.testing.assert_allclose(a, b)
        with self.assertRaises(ValueError):
            loop.observe(rows[:-1], model, 0., np.random.default_rng(1))

    def test_equal_budget_and_paired_initial_designs_then_adaptive_search(self):
        current = dict.fromkeys(loop.QT, 0.)
        limits = dict.fromkeys(loop.QT, (-1., 1.))

        def run(center, sign):
            def observe(k1):
                return [1.1+sign*k1[loop.QT[0]], 1.001]
            with patch.object(loop, "BUDGET", 10):
                rows, index = loop.search(current, center, limits, 17, observe)
            self.assertEqual(len(rows), 10)
            self.assertEqual(rows[0]["k1"], current)
            self.assertEqual(rows[index]["score"], min(r["score"] for r in rows))
            for row in rows[1:]:
                for q, value in row["k1"].items():
                    self.assertLessEqual(abs(value-center[q]), loop.RADIUS+1e-12)
            return [row["k1"] for row in rows]

        for center, points in ((current, 7), (dict.fromkeys(loop.QT, .05), 8)):
            a, b = run(center, 1), run(center, -1)
            self.assertEqual(a[:points], b[:points])
            self.assertNotEqual(a[points:], b[points:])

    def test_invalid_feedback_and_bounds_fail_closed(self):
        k = dict.fromkeys(loop.QT, 0.)
        limits = dict.fromkeys(loop.QT, (-1., 1.))
        for value in ([1.], [1., np.nan], [.99, 1.]):
            with self.assertRaisesRegex(ValueError, "Invalid feedback"):
                loop.search(k, k, limits, 17, lambda _: value)
        with self.assertRaisesRegex(ValueError, "center"):
            loop.search(k, dict.fromkeys(loop.QT, 2.), limits, 17, self.fail)
