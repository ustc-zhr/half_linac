"""Offline checks of the measured transverse constraints and ENY assumptions."""
import unittest

import numpy as np

from scripts import validate_twiss_hybrid as hybrid


class HybridTests(unittest.TestCase):
    def setUp(self):
        b = np.random.default_rng(17).standard_normal((6, 3000))
        b[5, :30] -= 7
        b[4] += .7*b[5]
        b[0] -= .3*b[4]
        b[1] += 1.4*b[0]
        b[2] += .1*b[0]
        b *= np.array([1e-3, 1e-4, 1e-3, 1e-4, 1e-12, 8.])[:, None]
        b[4] += 1e-6
        b[5] += 4300
        self.beam = b
        self.cov = np.cov(b, bias=True)
        self.target = hybrid.v2.targets(self.cov, {})["C"]
        self.target[:2, :2] = [[4e-6, -5e-8], [-5e-8, 1e-8]]
        self.target[2:4, 2:4] *= .8
        self.delta = b[5]/b[5].mean()-1

    def test_map_identity_and_invalid_target(self):
        transform = hybrid.transverse_map(self.cov, self.cov)
        np.testing.assert_allclose(transform, np.eye(6), atol=1e-14)
        self.target[1, 1] = 0.
        with self.assertRaises(np.linalg.LinAlgError):
            hybrid.transverse_map(self.cov, self.target)

    def test_controlled_moments_and_longitudinal_information(self):
        data = dict(hybrid.samples(self.beam, self.target, self.delta*2, self.delta*.7, 71))
        for sample in data.values():
            cov = np.cov(sample, bias=True)
            for j in (0, 2):
                block = np.s_[j:j+2, j:j+2]
                np.testing.assert_allclose(cov[block], self.target[block], atol=0, rtol=1e-10)
            np.testing.assert_allclose(sample.mean(axis=1), self.beam.mean(axis=1), atol=1e-15)
        for case in ("L", "H", "H-flip"):
            np.testing.assert_array_equal(data[case][4:], self.beam[4:])
        for case in ("D", "L"):
            np.testing.assert_allclose(np.corrcoef(data[case])[:4, 4:], 0, atol=1e-9)
        t = hybrid.transverse_map(self.cov, self.target)
        expected = t @ self.cov @ t.T
        for case in ("G", "H"):
            scale = np.sqrt(np.diag(expected))
            np.testing.assert_allclose(np.corrcoef(data[case]), expected/np.outer(scale, scale), atol=1e-9)
        np.testing.assert_allclose(np.corrcoef(data["H-flip"])[:2, 5], -np.corrcoef(data["H"])[:2, 5])
        for case, factor in (("P", 1.), ("E", 2.), ("E-scaled", 1.), ("E-roi", .7)):
            np.testing.assert_allclose(data[case][5].std(), self.beam[5].std()*factor)
            np.testing.assert_allclose(np.corrcoef(data[case])[:4, 5], np.corrcoef(data["H"])[:4, 5])
            self.assertAlmostEqual(np.corrcoef(data[case])[4, 5], 0., places=9)
        np.testing.assert_allclose(np.sort(data["P"][5]), np.sort(self.beam[5]))

    def test_camera_loses_tail_and_restores_count(self):
        eta = -2.167
        delta = np.r_[np.linspace(-.001, .001, 1000), -.02]
        visible, missed = hybrid.camera_spectrum(delta, eta)
        self.assertEqual(missed, 1)
        self.assertEqual(len(visible), len(delta))
        self.assertAlmostEqual(visible.mean(), 0)
        self.assertLess(visible.std(), delta.std())
        with self.assertRaises(ValueError):
            hybrid.from_spectrum(self.beam, self.cov, self.delta*0., 42)

    def test_site_tail_integrals_exclude_core_and_reject_saturated_tail(self):
        raw = np.full((1080, 1440), 20, dtype=np.int16)
        raw[527:563, 675:686] = 4095
        raw[527:563, 330:360] += 30
        raw[527:563, 530:560] += 60
        result = hybrid.site_image(raw)
        self.assertGreater(result["core_saturated"], 0)
        self.assertAlmostEqual(result["far_over_low_pct"], 100/3)
        raw[540, 345] = 4095
        with self.assertRaisesRegex(ValueError, "Saturated tail"):
            hybrid.site_image(raw)


if __name__ == "__main__":
    unittest.main()
