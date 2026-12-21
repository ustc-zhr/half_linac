"""V3.11 beam-level splits, paired scans and interval decisions without Elegant."""
from unittest import TestCase

import numpy as np

from scripts import validate_matching_uncertainty as study


class IntervalTests(TestCase):
    @staticmethod
    def record(i, split="calibration"):
        truth = [1.] * len(study.OFFSETS)
        predicted = truth.copy()
        predicted[-1] += (i/100.)**2
        return dict(split=split, seed=i, group="D", truth=truth, estimates=[
            dict(method=name, predicted=predicted, ratio=.5, success=True, fit_um=0.)
            for name, *_ in study.METHODS])

    def test_calibration_uses_one_maximum_per_beam_and_rounded_up_rank(self):
        records = [self.record(i) for i in range(1, 37)]
        radii = study.calibrate(records)
        for r in radii.values():
            self.assertAlmostEqual(r, .34)
        with self.assertRaisesRegex(ValueError, "Too few"):
            study.calibrate(records[:4])
        with self.assertRaisesRegex(ValueError, "Incomplete"):
            study.score([1.], [1.])

    def test_calibration_and_validation_cannot_share_beams(self):
        records = [self.record(i) for i in range(15)]
        with self.assertRaisesRegex(ValueError, "calibration"):
            study.calibrate(records+[self.record(15, "stress")])
        with self.assertRaisesRegex(ValueError, "calibration"):
            study.calibrate(records+[records[0]])
        with self.assertRaisesRegex(ValueError, "Repeated"):
            study.classify(records+[self.record(1, "test")], study.calibrate(records))

    def test_interval_bounds_and_three_way_decisions(self):
        self.assertEqual(study.decide(1., 1.01), "pass")
        self.assertEqual(study.decide(1.01, 1.02), "review")
        self.assertEqual(study.decide(1.011, 1.02), "fail")
        self.assertEqual(study.decide(1., 1., False), "review")
        self.assertEqual(study.decide(1., np.nan), "review")
        self.assertEqual(study.interval(1., .05), (1., 1.0025))
        for v in (1., 1.001, 1.02, 1.04):
            a, b = study.interval(v, .04)
            self.assertTrue(1. <= a <= v <= b)
        with self.assertRaises(ValueError):
            study.interval(np.nan, .01)
        with self.assertRaises(ValueError):
            study.interval(1., -.01)

    def test_quality_check_overrides_even_a_narrow_interval(self):
        record = self.record(1, "stress")
        record["estimates"][0]["success"] = False
        record["estimates"][1]["ratio"] = 1.e-9
        radii = {m: .005 for m, *_ in study.METHODS}
        rows = study.classify([record], radii)
        for i in (0, 1):
            subset = [r for r in rows if r["method"] == study.METHODS[i][0]]
            result = study.summarize(subset)
            self.assertEqual(result["decision"]["review"], 7)
            self.assertEqual(result["invalid_beams"], 1)
            self.assertEqual(result["point"]["passed"], 7)
            self.assertEqual(result["covered_beams"], 0)
            self.assertEqual(result["covered"], 6)

    def test_seeded_sources_and_drift_preserve_reference(self):
        original = np.random.default_rng(22).normal(size=(6, 1024))*.001
        original[5] += 1.
        before = original.copy()
        for split in study.SPLITS:
            new, bias, drift, info = study.vary(original, 1., split, 5)
            np.testing.assert_array_equal(new, study.vary(original, 1., split, 5)[0])
            self.assertAlmostEqual(new[5].mean(), 1.)
            self.assertLessEqual(max(map(abs, bias.values())), .002)
            np.testing.assert_allclose(study.drifted(new, drift, 0.), new, atol=1.e-15)
            moving = study.drifted(new, drift, 1.)
            np.testing.assert_allclose((moving-new)[:2].mean(axis=1)*1000, drift[:2])
            np.testing.assert_allclose(moving[:2].std(axis=1)/new[:2].std(axis=1), 1+info["drift_size"])
            np.testing.assert_array_equal(moving[2:], new[2:])
        np.testing.assert_array_equal(before, original)

    def test_fixed_scan_and_common_noise_between_arms(self):
        rows = [dict(command=k, screen=n, moving=d, image_x_mm=1., image_rms_mm=.5)
                for d in (False, True) for k in study.GRID for n in study.scan.SCREENS]
        np.testing.assert_array_equal(study.observe(rows, True, 52), study.observe(rows, False, 52))
        self.assertFalse(np.array_equal(study.observe(rows, True, 52), study.observe(rows, True, None)))
        with self.assertRaisesRegex(ValueError, "five-point"):
            study.observe(rows[:-1], True, 52)
