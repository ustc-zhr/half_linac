"""Offline controls for PRF tail statistics, optical transport and held-out predictions."""
from dataclasses import replace
import unittest

import numpy as np

from scripts.diagnose_prf_tails import metrics, sideband
from scripts.prf_tail_models import Profiles, blur_equivalence, fit_profiles, folds, score


class TailDiagnosticsTests(unittest.TestCase):
    def test_sidebands_remove_row_offsets_and_horizontal_slope_without_clipping(self):
        x = np.arange(-100, 101)/10.
        residual = np.array([1., 5., -1.])
        image = np.array([10., 14., 3.])[:, None] + .1*x
        image[:, 100] += residual
        np.testing.assert_allclose(sideband(image, x, 0.), residual, atol=1e-10)
        with self.assertRaisesRegex(ValueError, "reference bands"):
            sideband(image, x, 4.)

    def test_wing_sign_and_window_convergence(self):
        x = np.arange(-800, 801)/100.
        g = np.exp(-x**2/2)
        m = metrics(x, g, 1.)
        self.assertAlmostEqual(m["wing_3_6_pct"], .2707, delta=.006)
        self.assertAlmostEqual(m["asymmetry_pp"], 0., places=12)
        self.assertLess(m["rms_3_mm"], m["rms_4_mm"])
        self.assertAlmostEqual(m["rms_6_mm"], 1., places=6)
        g[1200] += 2.
        self.assertGreater(metrics(x, g, 1.)["asymmetry_pp"], 0.)
        with self.assertRaises(ValueError):
            metrics(x, -g, 1.)

    def test_folds_hold_out_all_repeats_once(self):
        k = np.repeat(np.arange(17), 3)
        for scheme in ("blocked", "interleaved"):
            masks = list(folds(k, scheme))
            np.testing.assert_equal(np.sum(masks, axis=0), np.ones(len(k)))
            for test in masks:
                self.assertFalse(set(k[test]) & set(k[~test]))
                if scheme == "blocked":
                    self.assertTrue(np.all(np.diff(np.unique(k[test])) == 1))

    def test_physical_models_recover_known_centred_profiles_without_leakage(self):
        k = np.linspace(-1., 1., 21)
        axis = np.linspace(-2., 2., 161)
        rows = np.column_stack([np.ones_like(k), k])
        guide = np.sqrt(.10**2+(.17*k)**2)
        broad = np.sqrt(.29**2+(.31*k-.06)**2)
        train = np.arange(len(k)) % 4 != 0

        def gaussian(width):
            s = np.sqrt(width[:, None]**2)
            return np.exp(-.5*(axis/s)**2)/s

        def spread(width):
            return .92*gaussian(width)+.08*gaussian(np.hypot(width, .48))

        mixtures = dict(A=gaussian(guide), B=spread(guide),
                        B2=.80*gaussian(guide)+.16*gaussian(np.hypot(guide, .16))
                           +.04*gaussian(np.hypot(guide, .56)),
                        C0=.85*gaussian(guide)+.15*gaussian(broad),
                        C=.85*spread(guide)+.15*spread(broad))
        for model, density in mixtures.items():
            with self.subTest(model=model):
                signal = density/density.sum(axis=1, keepdims=True)
                data = Profiles(k, rows, axis, signal, guide)
                masked = replace(data, signal=np.where(train[:, None], signal, np.nan),
                                 guide=np.where(train, guide, np.nan))
                predicted, info = fit_profiles(masked, model, train)
                self.assertLess(score(data, predicted)["l1_pct"][~train].max(), .001)
                np.testing.assert_allclose(predicted.sum(axis=1), 1.)
                if model == "A":
                    self.assertAlmostEqual(info["implied_epsilon_mm_mrad"], .017)
                if model == "B":
                    self.assertAlmostEqual(info["psf_sigma_mm"], .48, places=4)
                if model == "C":
                    self.assertAlmostEqual(info["second_fraction"], .15, places=4)

    def test_rank_deficient_maps_cannot_infer_twiss(self):
        data = Profiles(np.arange(10), np.ones((10, 2)), np.arange(3), np.ones((10, 3)), np.ones(10))
        with self.assertRaisesRegex(ValueError, "Optics"):
            fit_profiles(data, "A", np.ones(10, dtype=bool))

    def test_fixed_blur_can_be_indistinguishable_from_second_beam(self):
        k = np.linspace(-1., 1., 11)
        rows = np.column_stack([np.ones_like(k), k])
        fixed = dict(core_cov=np.diag([.01, .02]), psf_sigma_mm=.3, psf_fraction=.1)
        alt = blur_equivalence(rows, fixed)
        self.assertTrue(alt["positive_definite"])
        self.assertLess(alt["max_relative_variance_residual"], 1e-12)
        np.testing.assert_allclose(alt["alternative_second_cov"], np.diag([.10, .02]), atol=1e-12)
        self.assertAlmostEqual(alt["alternative_epsilon_mm_mrad"], np.sqrt(.019*.02))
        self.assertGreater(blur_equivalence(np.vstack([rows, [2., 0.]]), fixed)["max_relative_variance_residual"], .1)
