"""Isolated tests of PRFD calibration, score input and replay bookkeeping."""
import unittest

import numpy as np

from scripts import validate_matching_dump_joint as joint


class JointOpticsTests(unittest.TestCase):
    def test_normalized_scores_equal_tracking_mismatch(self):
        target = {p: joint.sw.match.TwissTarget(12., 3.) for p in "xy"}
        truth = dict(x=dict(beta=11., alpha=2.2), y=dict(beta=14., alpha=3.4))
        scores = joint.bmag(np.array(joint.residuals(truth, target)))
        np.testing.assert_allclose(scores, [joint.sw.match.mismatch(
            joint.sw.match.TwissTarget(**truth[p]), target[p]) for p in "xy"])
        with self.assertRaises(ValueError):
            joint.bmag(np.array([-1., 0., 0., 0.]))

    def test_score_uses_only_specified_widths_in_calibrated_order(self):
        model = dict(optics=[[1., .2], [0., .56]], weights=np.eye(4).tolist(), offset=[0.]*4)
        rows = [dict(k=a, qdu02=b, image=[1., 1.]) for a, b in model["optics"]]
        np.testing.assert_allclose(joint.score_images(rows, model), [1., 1.])
        rows[0]["image"][1] = np.e
        np.testing.assert_allclose(joint.score_images(rows, model), [1.5, 1.])
        for bad in (rows[::-1], rows[:1], rows*2):
            with self.assertRaises(ValueError):
                joint.score_images(bad, model)
        for value in (None, np.nan, np.inf, 0., -1.):
            rows[0]["image"][1] = value
            with self.assertRaises(ValueError):
                joint.score_images(rows, model)

    def test_excludes_clipped_and_underresolved_settings_and_obeys_scan_axis(self):
        rng = np.random.default_rng(6)
        x = rng.normal(scale=.03, size=(24, len(joint.GRID), 2))
        y = rng.normal(scale=.05, size=(24, 4))
        captured = np.ones(x.shape[:2])
        captured[5, 2] = .99
        x[7, 12, 1] = np.log(.04)
        designs = joint.design(x, y, captured, .0289)
        for name, model in designs.items():
            indices = model["indices"]
            self.assertEqual(len(set(indices)), int(name.split("_")[1]))
            self.assertFalse({2, 12}.intersection(indices))
            if name.startswith("QDU01"):
                self.assertTrue(all(b == 1. for _, b in model["optics"]))
            if name.startswith("QDU02"):
                self.assertTrue(all(a == 1. for a, _ in model["optics"]))
            self.assertEqual(joint.predict(x[:, indices], model).shape, (len(x), 2))

    def test_quality_screen_and_unfiltered_selection_are_distinct(self):
        # The first trial looks best on PRFD but failed the independent quality check.
        inputs = np.array([[[.5, 0.]], [[0., 0.]], [[.1, .1]]])
        model = dict(optics=[[1., .2]], weights=np.eye(2, 4).tolist(), offset=[0.]*4)
        actual = np.array([1.08, 1.02, 1.01])
        report = joint.stress(inputs, model, np.zeros((3, 3, 1, 2)), .01, actual,
                              [0, 2], 2, [1, 2], [1, 2])
        self.assertEqual(report["bo_exact"], 1.)
        self.assertEqual(report["raw_rejected"], 1.)
        self.assertEqual(report["bo_median"], 1.01)
        self.assertEqual(report["false_pass"], 1.)
