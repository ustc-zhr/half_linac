"""V3.9 paired controls and covariance transport without Elegant or machine access."""
from unittest import TestCase

import numpy as np

from scripts import validate_matching_chromatic as study


class ChromaticTests(TestCase):
    def test_controls_preserve_the_intended_coordinates(self):
        beam = np.random.default_rng(19).normal(size=(6, 500))
        beam[5] += 100.
        before = beam.copy()
        samples = {key: data for key, _, data in study.variants(beam, 100., [12])}
        np.testing.assert_array_equal(beam, before)
        np.testing.assert_array_equal(samples["mono"][:5], beam[:5])
        np.testing.assert_array_equal(samples["mono"][5], 100.)
        np.testing.assert_allclose(samples["center"][:2].mean(axis=1), 0., atol=1e-15)
        np.testing.assert_allclose(np.cov(samples["center"]), np.cov(beam), atol=1e-14)
        np.testing.assert_array_equal(samples["shuffle"][:5], beam[:5])
        np.testing.assert_array_equal(np.sort(samples["shuffle"][5]), np.sort(beam[5]))
        np.testing.assert_array_equal(samples["shuffle_tp"][5], samples["shuffle"][5])
        np.testing.assert_allclose(np.cov(samples["shuffle_tp"][4:]), np.cov(beam[4:]))

    def test_energy_scaling_and_reference_map(self):
        state = dict(usedline=["C", "QT02", "DR", "QT06", "END"],
                     lattice=dict(QT02=dict(TYPE="QUAD", L=.15, K1=1.5),
                                  DR=dict(TYPE="DRIF", L=2.), QT06=dict(TYPE="QUAD", L=.3, K1=-2.)))
        for plane in "xy":
            name, maps = next(study.chromatic_maps(state, plane, np.array([0., .02])))
            self.assertEqual(name, "QT06")
            for matrix, scale in zip(maps, (1., 1.02)):
                expected = study.study.transport(state, "QT02", "END",
                                                 dict(QT02=1.5/scale, QT06=-2./scale), plane)
                np.testing.assert_allclose(matrix, expected, atol=1e-13)
                self.assertAlmostEqual(np.linalg.det(matrix), 1.)
        with self.assertRaises(ValueError):
            next(study.chromatic_maps(state, "x", [-1.]))

    def test_conditional_mixture_matches_explicit_discrete_beam(self):
        # Both momentum slices have the same covariance but distinct orbit centroids.
        delta = np.array([-.03, .01])
        weights = np.array([.25, .75])
        maps = np.array([[[1., .3], [0., 1.]], [[1., 0.], [-.25, 1.]]])
        center = np.array([2., -1.])
        slope = np.array([10., -2.])
        core = np.array([[1., 0.], [-1., 0.], [0., 2.], [0., -2.]])
        slices = [core+center+d*slope for d in delta]
        beam = np.vstack([slices[0]]+3*[slices[1]])
        final = np.vstack([slices[0]@maps[0].T]+3*[slices[1]@maps[1].T])
        cov = np.cov(beam.T, np.repeat(delta, [4, 12]), bias=True)
        predicted = study.mixture(maps, weights, delta, center, cov[:2, :2], cov[:2, 2])
        np.testing.assert_allclose(predicted, np.cov(final.T, bias=True))

    def test_constant_map_reproduces_linear_covariance(self):
        r = np.array([[.9, 1.], [-.1, 1.]])
        cov = np.array([[2., .1], [.1, 1.]])
        estimate = study.mixture(np.stack([r, r]), np.array([.5, .5]), np.array([-.1, .1]),
                                 np.array([2., -1.]), cov, np.array([.03, -.02]))
        np.testing.assert_allclose(estimate, r@cov@r.T)
        with self.assertRaisesRegex(ValueError, "Incompatible"):
            study.mixture(np.stack([r, r]), np.array([.5, .5]), np.array([-.1, .1]),
                          np.zeros(2), cov, np.array([1., 1.]))
        with self.assertRaisesRegex(ValueError, "Incompatible"):
            study.mixture(np.stack([r, r]), np.array([.5, .5]), np.zeros(2),
                          np.zeros(2), cov, np.array([.01, 0.]))

    def test_acceptance_is_inclusive_and_keeps_both_error_directions(self):
        result = study.accuracy([(1.01, 1.01), (1.011, 1.), (1.02, 1.01), (1., 1.02)])
        self.assertEqual((result["correct"], result["false_pass"], result["false_fail"]), (1, 2, 1))
        with self.assertRaises(ValueError):
            study.accuracy([(1., np.nan)])
