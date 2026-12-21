"""Numerical controls for the offline PRF window sweep."""
import unittest

import numpy as np

from scripts.scan_prf_windows import WINDOWS, signed_widths, solve_grid, summarize, subtract_line


class WindowSweepTests(unittest.TestCase):
    def test_signed_window_and_linear_pedestal(self):
        x = np.linspace(-20, 20, 4001)
        image = np.exp(-.5*x*x) + 3. + .03*x
        signal = subtract_line(x, image, 200)
        rms = signed_widths(x, signal, 1., 200)
        self.assertEqual(len(rms), 53)
        self.assertAlmostEqual(rms[0], .879626, places=5)
        self.assertAlmostEqual(rms[-1], 1., places=8)
        signal[abs(x) > 10] -= 1.e-5
        changed = signed_widths(x, signal, 1., 200)
        self.assertEqual(changed[0], rms[0])
        self.assertLess(changed[-1], rms[-1])

    def test_overlapping_background_invalidates_window(self):
        x = np.arange(-17., 18.)
        w = signed_widths(x, np.exp(-.5*x*x), 1., 3)
        self.assertTrue(np.isfinite(w[WINDOWS <= 14.5]).all())
        self.assertTrue(np.isnan(w[WINDOWS > 14.5]).all())

    def test_physicality_and_adjacent_mismatch_with_gaps(self):
        k = np.repeat(np.arange(-3., 4.), 3)
        design = np.column_stack((np.ones_like(k), 2*k, k*k))
        sig = np.sqrt(design @ [1., 0., 1.])
        widths = np.repeat(sig[:, None], len(WINDOWS), axis=1)
        widths[0, 1] = np.nan
        widths[:, 3] = np.sqrt(20-k*k)
        widths[:, 4] = np.sqrt(1+(k-5)**2)
        widths[:, 5] = np.sqrt(4+k*k/4)
        results = solve_grid(design, k, widths, 2220.5)
        self.assertAlmostEqual(results[0]["epsilon_n"], 2220.5e6/510998.95)
        self.assertTrue(results[0]["bracketed"])
        self.assertEqual(results[1]["status"], "incomplete")
        self.assertIsNone(results[2]["bmag_previous"])
        self.assertEqual(results[3]["status"], "non_physical")
        self.assertFalse(results[4]["bracketed"])
        self.assertAlmostEqual(results[5]["bmag_4"], 2.125)
        stats = summarize({("x", "standard"): [results, results]})
        self.assertIsNone(stats[1]["epsilon_n_mean"])
        self.assertEqual(stats[4]["bracketed_scans"], 0)
        self.assertAlmostEqual(stats[5]["epsilon_cv_pct"], 0.)
