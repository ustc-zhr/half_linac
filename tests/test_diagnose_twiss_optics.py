"""Small analytic checks for the offline transport diagnostics."""
import unittest

import numpy as np

from scripts.diagnose_twiss_optics import PAIRS, compare, corrected, retained_cov, second_order


class OpticsDiagnosticsTests(unittest.TestCase):
    def test_dispersion_and_entrance_correlation(self):
        entrance = np.array([[1., 0., 0.3], [0., 2., -0.1], [0., 0., 1.]])
        joint = entrance @ np.diag([2., 1., 0.5]) @ entrance.T
        block = np.array([[2., 1., 3.], [-1., 0., -1.]])
        transfer = np.vstack((block, [0., 0., 1.]))
        target = transfer @ joint @ transfer.T
        result = compare(joint, target, block, 100., with_delta=True)
        self.assertGreater(result["bmag"], 0.01)
        self.assertGreater(result["fixed_bmag"], 0)
        for key in ("corrected_bmag", "delta_bmag", "delta_rms_error"):
            self.assertAlmostEqual(result[key], 0)
        self.assertAlmostEqual(result["corrected_emit_n_m"], np.sqrt(8)*100)

    def test_cold_beam(self):
        sample = np.diag([2., 3., 0.])
        np.testing.assert_array_equal(corrected(sample), sample[:2, :2])

    def test_second_order_uses_raw_particle_offsets_and_cross_terms(self):
        x = np.array([1., -1., 0., 2., -2.])
        delta = np.array([0., .01, .01, -.04, .08])
        particles = dict(x=x, xp=x, y=x, yp=x, p=100*(1+delta))
        linear = np.eye(4, 6)[None]
        terms = np.zeros((1, 4, len(PAIRS)))
        terms[0, 0, PAIRS.index((6, 6))] = 200.
        terms[0, 0, PAIRS.index((6, 1))] = -10.
        full, pure = second_order(particles, 100., linear, terms)
        self.assertAlmostEqual(full[0, 0, 0], np.var(x+200*delta**2-10*delta*x))
        self.assertAlmostEqual(pure[0, 0, 0], np.var(x+200*delta**2))

    def test_retained_sample_matches_ids(self):
        data = dict(particleID=[3, 1, 2], x=[1, 2, 4], xp=[2, 4, 8], p=[10, 20, 40])
        result = retained_cov(data, [2, 3], "x", 10.)
        np.testing.assert_allclose(result, np.cov([[1, 4], [2, 8], [1, 4]], bias=True))
        with self.assertRaises(ValueError):
            retained_cov(data, [2, 2], "x", 10.)
