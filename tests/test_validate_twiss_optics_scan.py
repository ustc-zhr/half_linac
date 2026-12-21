"""Offline ENY design and independent validation contracts."""
import unittest

import numpy as np

from scripts import validate_twiss_optics_scan as scan


class OpticsTests(unittest.TestCase):
    def setUp(self):
        self.cov = np.diag([1e-6, 4e-8, 1e-6, 1e-8])
        self.cov[0, 1] = self.cov[1, 0] = -1e-7

    def test_downstream_quadrupoles_cannot_add_a_third_width_constraint(self):
        # Two horizontal rows at a fixed bend exit. Every downstream projection
        # must be a linear combination of them.
        bend = np.eye(6)
        bend[:2, 5] = [-.6, -.4]
        maps = np.tile(np.eye(6), (30, 1, 1))
        maps[:, 0, :2] = np.random.default_rng(19).normal(size=(30, 2))
        rows, _, _ = scan.response(maps @ bend, self.cov)
        self.assertEqual(np.linalg.matrix_rank(rows), 2)
        settings = {k: dict(row=a, sx_mm=1.) for k, a in zip("NQR", rows)}
        with self.assertRaisesRegex(ValueError, "Cannot identify"):
            scan.invert_widths(settings, "NQR", np.ones(3))

    def test_upstream_change_identifies_moments_and_flags_unphysical_fit(self):
        maps = np.tile(np.eye(6), (3, 1, 1))
        maps[:, 0, [0, 1, 5]] = [[1., 2., -.6], [-1., 1., -.4], [.1, 3., .8]]
        a, sx, _ = scan.response(maps, self.cov)
        settings = {name: dict(row=row, sx_mm=width*1e3)
                    for name, row, width in zip("NBC", a, sx, strict=True)}
        theta = np.array([.2, .3, .8])
        l = np.linalg.cholesky(self.cov[:2, :2])
        cov = np.zeros((6, 6))
        cov[:2, :2] = self.cov[:2, :2]
        cov[5, 5] = theta[2]*scan.P_SCALE**2
        cov[:2, 5] = cov[5, :2] = l @ theta[:2]*scan.P_SCALE
        widths = np.sqrt((maps @ cov @ maps.transpose(0, 2, 1))[:, 0, 0])*1000
        result, valid = scan.invert_widths(settings, "NBC", widths)
        self.assertTrue(valid)
        np.testing.assert_allclose(result, theta)
        _, valid = scan.invert_widths(settings, "NBC", [1., 1., 12.])
        self.assertFalse(valid)

    def test_selection_never_uses_held_out_width_or_moments(self):
        obs = {key: {"frame": 1.} for key in "NBCV"}
        wrong = dict(obs, N={"frame": 2.})
        right = dict(obs, V={"frame": 200.}, dp=0.)
        noise = {k: np.array([0., np.log(2.) if k == "N" else 0.]) for k in "NBC"}
        selection = scan.select("NBC", [wrong, right], obs, "frame", noise)
        np.testing.assert_array_equal(selection, [1, 0])
        self.assertTrue(all("V" not in g for g in scan.GROUPS))

    def test_finite_camera_detects_lost_tails(self):
        x = scan.PIXEL*np.array([-750., -510., -1., 0., 1., 510., 750.])
        result = scan.camera(x, np.zeros_like(x))
        self.assertEqual(result["frame_lost"], 2)
        self.assertEqual(result["roi_lost"], 4)
        self.assertLess(result["roi"], result["frame"])

    def test_interpolation_preserves_momentum_and_interpolates_variances(self):
        models = []
        for sign in (-1, 0, 1):
            item = dict(name=f"c1.0_t1.0_r{sign:+d}", dp=.19, correlations=np.array([.1, .2])*sign)
            for key in "NQRBCVH":
                item[key] = dict(frame=2.+sign)
            models.append(item)
        expanded = scan.interpolate(models)
        self.assertEqual(len(expanded), 9)
        mid = next(r for r in expanded if r["name"].endswith("r+0.50"))
        self.assertAlmostEqual(mid["N"]["frame"]**2, 6.5)
        np.testing.assert_allclose(mid["correlations"], [.05, .10])
        self.assertEqual(mid["dp"], .19)

    def test_controls_keep_transverse_moments_and_separate_correlations(self):
        b = np.random.default_rng(5).normal(size=(6, 5000))
        b[0] += b[5]
        b[5] += 4300
        for name in scan.CONTROLS:
            sample = scan.control(b, name)
            np.testing.assert_allclose(np.cov(sample[:2]), np.cov(b[:2]))
            self.assertAlmostEqual(sample[5].mean(), b[5].mean())
        flipped = scan.control(b, "reversed")
        np.testing.assert_allclose(np.corrcoef(flipped)[:2, 5], -np.corrcoef(b)[:2, 5])
        shuffled = scan.control(b, "uncorrelated")
        np.testing.assert_array_equal(np.sort(shuffled[5]), np.sort(b[5]))
        self.assertLess(abs(np.corrcoef(shuffled)[0, 5]), .05)


if __name__ == "__main__":
    unittest.main()
