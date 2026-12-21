"""V3.10 three-screen model and held-out optics checks, no Elegant or EPICS."""
from unittest import TestCase

import numpy as np

from scripts import validate_matching_multiscreen as study


class MultiScreenTests(TestCase):
    def setUp(self):
        lattice = dict(QT02=dict(TYPE="QUAD", L=.15, K1=1.3))
        for i, screen in enumerate(study.SCREENS):
            lattice["Drift"+str(i)] = dict(TYPE="DRIF", L=.55 if i == 0 else 5.5)
            lattice[screen] = dict(TYPE="WATCH")
        lattice.update(PRF09=dict(TYPE="WATCH"), QT06=dict(TYPE="QUAD", L=.3, K1=-2.))
        self.state = dict(usedline=["C", *lattice], lattice=lattice)
        self.delta = np.array([-.02, -.002, .001, .003, .004])
        self.params = np.array([-3., -.6, .13, .038, .7, .13, .012])
        self.strengths = study.GRID[5:10]
        self.coeff = study.coefficients(self.state, self.strengths, self.delta)

    def test_quadratic_forms_match_explicit_slices(self):
        core = np.array([[1, 1], [-1, 1], [1, -1], [-1, -1]])
        p = self.params
        z = (self.delta-self.delta.mean())/self.delta.std()
        centers = p[:2]+z[:, None]*p[2:4]
        samples = centers[:, None, :]+core@np.array([[p[4], p[5]], [0., p[6]]])
        expected = []
        for k in self.strengths:
            model = study.at_strength(self.state, k)
            maps = dict(study.prior.chromatic_maps(model, "x", self.delta))
            for screen in study.SCREENS:
                x = np.einsum("nij,nj->ni", samples, maps[screen][:, 0])
                expected.append([x.mean(), x.std()])
        actual, jac = study.project(self.coeff, p)
        np.testing.assert_allclose(actual, expected, atol=1e-13)
        for i, step in enumerate(np.eye(7)*1.e-6):
            high, low = [study.project(self.coeff, p+d)[0] for d in (step, -step)]
            np.testing.assert_allclose(jac[:, :, i], (high-low)/2.e-6, atol=1.e-7)

    def test_recovers_synthetic_moments_and_distinguishes_local_rank(self):
        values, jac = study.project(self.coeff, self.params)
        self.assertEqual(np.linalg.matrix_rank(jac[:3].reshape(-1, 7)), 5)
        self.assertEqual(np.linalg.matrix_rank(jac.reshape(-1, 7)), 7)
        with self.assertRaisesRegex(ValueError, "One optics"):
            study.fit(tuple(a[:3] for a in self.coeff), values[:3])
        params, result = study.fit(self.coeff, values)
        self.assertTrue(result.success)
        for fitted, exact in zip(study.unpack(params), study.unpack(self.params)):
            np.testing.assert_allclose(fitted, exact, atol=1e-9)

    def test_downstream_change_does_not_enter_fit_or_mutate_lattice(self):
        changed = study.shift(self.state, .03)
        self.assertEqual(self.state["lattice"]["QT06"]["K1"], -2.)
        self.assertEqual(changed["lattice"]["QT06"]["K1"], -1.97)
        for a, b in zip(self.coeff, study.coefficients(changed, self.strengths, self.delta)):
            np.testing.assert_array_equal(a, b)
        target = {"x_design_beta": 18., "x_design_alpha": 10.}
        a, b = [study.predict(s, self.delta, self.params, 4300., target) for s in (changed, self.state)]
        self.assertEqual(a[0], b[0])
        self.assertNotAlmostEqual(a[1]["x_bmag"], b[1]["x_bmag"])

    def test_scan_cannot_include_holdout_or_wrong_setting_order(self):
        rows = [dict(index=i, screen=n) for i in range(16) for n in study.SCREENS]
        mask = study.select(rows, "five")
        np.testing.assert_array_equal(np.where(mask)[0], np.arange(18, 33))
        for bad in (rows[::-1], rows[:-1], rows+[dict(index=15, screen="PRF09")]):
            with self.assertRaises(ValueError):
                study.select(bad, "all")

    def test_limited_spectrum_retains_mean_and_removes_tail(self):
        limited = study.spectrum(self.delta, "limited")
        self.assertEqual(len(limited), len(self.delta)-1)
        self.assertAlmostEqual(limited.mean(), self.delta.mean())
        self.assertLess(limited.std(), self.delta.std())
        np.testing.assert_array_equal(study.spectrum(self.delta, "none"), [0.])

    def test_binned_spectrum_keeps_intensities_and_excludes_outside_samples(self):
        delta = np.array([-.021, -.0011, .0001, .0002, .01])
        spectrum = study.spectrum(delta, "binned")
        self.assertEqual(len(spectrum), 3)
        self.assertAlmostEqual(spectrum.mean(), delta.mean())
        np.testing.assert_allclose(np.diff(spectrum), [.0015, 0.])
        with self.assertRaisesRegex(ValueError, "coverage"):
            study.spectrum(np.array([-.02, .02]), "binned")

    def test_repeated_settings_and_no_spread_do_not_identify_correlations(self):
        for strengths, delta in (([1., 1.], self.delta), (self.strengths, np.zeros(1))):
            coeff = study.coefficients(self.state, strengths, delta)
            with self.assertRaises(ValueError):
                study.fit(coeff, np.ones((len(coeff[0]), 2)))

    def test_pixel_conversion_and_resolution_limit(self):
        scale = 360/359
        width = np.sqrt(.6**2+.0612**2/12)
        row = dict(screen="PRF06", image_x_mm=-2*scale, image_rms_mm=width*scale)
        np.testing.assert_allclose(study.measurements([row], "pixel"), [[-2., .6]])
        with self.assertRaisesRegex(ValueError, "Unresolved"):
            study.measurements([dict(row, image_rms_mm=.001)], "pixel")
