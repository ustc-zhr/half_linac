"""V3.18 checks for the calibration split, tail replacement and interval decisions."""
from unittest import TestCase

import numpy as np

from scripts import validate_matching_window as window


class WindowTests(TestCase):
    def test_lower_edge_uses_only_populated_contiguous_calibration_bins(self):
        rows = [dict(split="calibration", low_pct=i/10, high_pct=(i+1)/10, pct=99., beams=24, particles=100)
                for i in range(-3, 0)]
        rows.append(dict(rows[-1], split="test", pct=0.))
        self.assertEqual(window.window(rows), -.3)
        for field, value in (("beams", 23), ("particles", 99), ("pct", 98.99), ("high_pct", -.11)):
            with self.subTest(field=field):
                self.assertEqual(window.window([rows[0], dict(rows[1], **{field: value}), *rows[2:]]), -.1)

    def test_calibration_rejects_leakage_duplicates_and_unobserved_tails(self):
        hist = np.ones_like(window.X)
        row = dict(split="calibration", seed=1, entrance=hist, image=hist)
        for cases in ([dict(row, split="test")], [row, row], [dict(row, image=hist*(~window.TAIL))]):
            with self.assertRaises(ValueError):
                window.calibrate(cases)

    def test_scaling_uses_charge_ratio_and_is_independent_of_gain(self):
        hist = np.arange(1., len(window.X)+1)
        image = np.where(window.TAIL, hist*.5, hist)
        model = window.calibrate([dict(split="calibration", seed=1, entrance=hist, image=image)])
        np.testing.assert_allclose(model["factors"], 2.)
        result = dict(window.candidates(image*5, model))
        np.testing.assert_allclose(window.unit(result["scaled"]), window.unit(hist))
        self.assertEqual(window.relative_tail(result["core"]), 0.)
        self.assertEqual(len(window.GRID), 9)
        for name, (fraction, _) in window.GRID.items():
            out = window.unit(result[name])
            self.assertAlmostEqual(out[window.TAIL].sum(), fraction)
            np.testing.assert_allclose(window.unit(out[~window.TAIL]), window.unit(image[~window.TAIL]))
            self.assertTrue(np.all(np.diff(out[window.TAIL]) > 0))

    def test_no_truth_leakage_from_known_tail(self):
        image = np.ones_like(window.X)
        row = dict(split="calibration", seed=31, entrance=image, image=image)
        model = window.calibrate([row])

        def results(entrance):
            return {(k, t): h for k, t, h, _ in window.spectra(dict(row, entrance=entrance),
                                                              model, np.ones_like(image, dtype=bool))}
        a = results(image)
        b = results(np.where(window.TAIL, image*2, image))
        self.assertFalse(np.array_equal(a.pop(("known_tail", 0)), b.pop(("known_tail", 0))))
        for key in a:
            np.testing.assert_array_equal(a[key], b[key])

    def test_envelope_requires_all_fits_and_accounts_for_the_radius(self):
        fits = [dict(valid=True, pred=[1., 1.006, 1.02, 1.03]),
                dict(valid=True, pred=[1.001, 1.012, 1.02, 1.04])]
        valid, lo, hi, votes = window.envelope(fits, .05)
        self.assertTrue(valid)
        self.assertEqual(votes, "PRRF")
        self.assertEqual(lo[1], 1.006)
        self.assertEqual(hi[1], 1.012)
        self.assertEqual(window.envelope(fits, 0.)[-1], "PRFF")
        fits[1]["valid"] = False
        self.assertEqual(window.envelope(fits, 0.)[-1], "RRRR")

    def test_bad_predictions_or_spectra_are_rejected(self):
        for pred in ([np.nan], [.9]):
            with self.assertRaises(ValueError):
                window.envelope([dict(pred=pred, valid=True)], 0.)
        for image in (np.zeros_like(window.X), -np.ones_like(window.X)):
            with self.assertRaises(ValueError):
                window.relative_tail(image)
