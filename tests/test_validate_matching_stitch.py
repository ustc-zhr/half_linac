"""V3.14 offline spectral registration, normalization and decision checks."""
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase

import numpy as np

from scripts import validate_matching_stitch as study


class StitchTests(TestCase):
    def setUp(self):
        self.masks = [np.array([False, True, True]), np.array([True, True, False])]

    def test_overlap_is_not_double_counted_and_pixels_outside_field_are_ignored(self):
        frames = [np.array([1.e6, 200., 400.]), np.array([80., 300., 0.])]
        merged, common = study.combine(frames, self.masks)
        np.testing.assert_array_equal(merged, [80., 250., 400.])
        self.assertEqual(common, [200.])

    def test_overlap_normalizes_relative_gain_and_rejects_weak_overlap(self):
        frames = [np.array([0., 200., 400.]), np.array([80., 400., 0.])]
        merged, _ = study.combine(frames, self.masks, True)
        np.testing.assert_array_equal(merged, [40., 200., 400.])
        frames[1][1] = 0.
        merged, common = study.combine(frames, self.masks, True)
        self.assertIsNone(merged)
        self.assertEqual(common, [0.])
        self.assertIsNotNone(study.combine(frames, self.masks)[0])

    def test_disjoint_masks_fail_even_with_independent_monitor(self):
        masks = [self.masks[0], ~self.masks[0]]
        with self.assertRaises(ValueError):
            study.combine([np.ones(3)]*2, masks)

    def test_probe_calibration_inverts_camera_and_checks_monotonicity(self):
        delta = np.linspace(-.08, .08, 1601)
        arrays = {str(f): -2.167*(delta-f/1000) for f in study.FIELDS}
        with TemporaryDirectory() as folder:
            path = Path(folder)
            np.savez(path/"probe.npz", delta=delta, **arrays)
            cal = study.calibration(path)
            self.assertLess(cal.response[-46]["low"], -.059)
            self.assertLess(cal.response[-23]["high"], 0.)
            for fields in study.PLANS.values():
                for a, b in zip(fields, fields[1:]):
                    self.assertTrue(np.any(cal.response[a]["valid"] & cal.response[b]["valid"]))
            arrays["-23"] *= -1
            np.savez(path/"probe.npz", delta=delta, **arrays)
            with self.assertRaises(ValueError):
                study.calibration(path)

    def test_projection_preserves_lost_intensity_and_fixed_axis(self):
        cal = study.SimpleNamespace(axis=2, scale=-1., width=5, height=3,
                                    response={0: dict(delta=np.arange(-2, 3)*.001+.0001)})
        xy = np.array([[1., 1., 3., 0.], [0., 0., 0., -5.]])
        hist = study.project(xy, 0, cal, 0.)
        self.assertEqual(hist.sum(), .5)
        self.assertLess(study.CENTERS[hist.argmax()], 0.)
        self.assertEqual(study.project(xy, 0, cal, 1.).sum(), .75)

    def test_all_unstitched_beams_are_reviewed_and_errors_are_unavailable(self):
        records = [(dict(seed=1, truth=[1.]*7), dict(common=[800., 0.], fits={}, bias=None))]
        baseline = {(1, "test", "reference_fit"): {f"pred_{i}": 1. for i in range(7)}}
        row = study.summary(records, ("test", "reference", "triple", "overlap", 1), baseline)
        self.assertEqual((row["review"], row["missing"], row["confirmed"]), (7, 1, 0))
        self.assertIsNone(row["delta_full_p90"])
        self.assertIsNone(row["error_p90"])

    def test_paired_exposures_are_reproducible_and_share_total_count_budget(self):
        fields = (0, -23)
        cal = study.SimpleNamespace(axis=2, scale=-1., width=5, height=3,
                                    response={f: dict(delta=np.arange(-2, 3)*.001+.0001) for f in fields})
        images = {f: np.zeros((2, 10)) for f in fields}
        first = study.exposures(images, fields, cal, 55, 1)
        self.assertEqual(first[0].sum(), study.BUDGET)
        np.testing.assert_array_equal(first[0][0], first[1][0])
        for a, b in zip(first, study.exposures(images, fields, cal, 55, 1)):
            np.testing.assert_array_equal(a, b)
