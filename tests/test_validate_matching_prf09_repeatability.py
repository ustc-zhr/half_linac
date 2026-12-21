"""Checks for the archived PRF09 width study, independent of site files."""
import unittest

import numpy as np

from scripts import validate_matching_prf09_repeatability as study


class PRF09RepeatabilityTests(unittest.TestCase):
    def test_pool_only_within_independent_k1_and_scan_groups(self):
        rows = [dict(day="d", scan=scan, k1=k, sample=i+1, width=scale*np.exp(delta*(i-1)))
                for scan, k, scale, delta in ((1, 1., .1, .01), (1, 2., .9, .02), (2, 1., .25, .03))
                for i in range(3)]
        x = study.triplets(rows, "width")
        np.testing.assert_allclose(study.scatter(x), [1, 2, 3])
        result = study.describe(x, x/1.1)
        self.assertAlmostEqual(result["pooled_pct"], np.sqrt(14/3))
        self.assertAlmostEqual(result["shift_pct"], 10.)

    def test_reject_mixed_incomplete_or_duplicate_triplets(self):
        rows = [dict(day="d", scan=1, k1=.8, sample=i, width=.7) for i in (1, 2, 3)]
        for broken in (rows[:2], rows*2, rows[::-1], rows[:2]+[dict(rows[2], k1=.9)],
                       rows[:2]+[dict(rows[2], width=np.nan)]):
            with self.assertRaises(ValueError):
                study.triplets(broken, "width")

    def test_revisit_pairs_match_settings_and_respect_first_n(self):
        ref = np.linspace(.08, .25, 21)[:, None]*np.ones((1, 3))
        a = np.vstack((ref, ref*np.exp([.03, -.03, 0.])))
        b = study.revisit(a)
        self.assertEqual(b["1"]["pairs"], 21)
        self.assertAlmostEqual(b["1"]["rms_pct"], 3.)
        self.assertAlmostEqual(b["2"]["rms_pct"], 0.)
        self.assertAlmostEqual(b["3"]["rms_pct"], 0.)

    def test_ratio_noise_and_conditional_error_denominators(self):
        margin = np.array([0., .1, .1])
        unsafe = np.array([True, False, False])
        result = study.forecast(margin, unsafe, 1., .01, 12, 6)
        self.assertAlmostEqual(result["ratio_sd_pct"], .5)
        self.assertAlmostEqual(result["miss_pct"], 50.)
        self.assertAlmostEqual(result["reject_pct"], 0.)
        for n in (0, -1):
            with self.assertRaises(ValueError):
                study.forecast(margin, unsafe, 1., .01, n, 6)
