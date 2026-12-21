"""Model selection, measurement constraints and holdout isolation without Elegant."""
from pathlib import Path
import tempfile
import unittest

import numpy as np

from scripts import validate_twiss_spectrum as study


class SpectrumTests(unittest.TestCase):
    def test_shape_and_correlations_preserve_measurements(self):
        beam = np.random.default_rng(2).normal(size=(6, 3000))
        beam[5, :30] -= 8
        beam[0] += beam[5]*.3
        beam[1] += beam[0]
        beam[5] = 4300 + beam[5]*8
        cov = np.cov(beam, bias=True)
        target = study.v2.targets(cov, {})["C"]
        target[:2, :2] = [[.8, -.1], [-.1, 1.2]]
        result = []
        for corr in (1, 0, -1):
            sample = study.generate(beam, target, ("test", .8, 1.5, corr), 42)
            result.append(np.corrcoef(sample)[:2, 5])
            for j in (0, 2):
                block = np.s_[j:j+2, j:j+2]
                np.testing.assert_allclose(np.cov(sample, bias=True)[block], target[block])
            self.assertAlmostEqual(sample[5].mean(), beam[5].mean())
            self.assertGreater(sample[5].std(), 0)
        np.testing.assert_allclose(result[0], -result[2])
        np.testing.assert_allclose(result[1], 0, atol=1e-10)

    def test_off_grid_control_only_modifies_momentum(self):
        beam = np.zeros((6, 5))
        beam[5] = [4190., 4270., 4300., 4305., 4310.]
        copy = beam.copy()
        result = study.generate(beam, None, ("shifted", .85, 1.3, None), None)
        np.testing.assert_array_equal(beam, copy)
        np.testing.assert_array_equal(result[:5], beam[:5])
        self.assertAlmostEqual(result[5].mean(), beam[5].mean())
        self.assertTrue(np.all(np.diff(result[5]) > 0))
        self.assertFalse(np.allclose(result[5], beam[5]))
        with self.assertRaises(ValueError):
            study.deform(beam[5], 0., 1.)

    def test_projection_preserves_camera_direction_and_aperture(self):
        x = np.r_[np.zeros(1000), .008, .03, -.008]
        y = np.zeros_like(x)
        p = study.projection(x, y)
        self.assertEqual(p.sum(), 1002)
        self.assertEqual(p[study.TRAIN].sum(), 1)
        self.assertEqual(p[-12:-4].sum(), 1)
        np.testing.assert_array_equal(study.projection(x+.001, y), p)

    def test_holdout_cannot_change_selection_or_exponential(self):
        p = np.exp(4*study.CENTERS)
        models = {"flat": {"profile": np.ones_like(p)}, "exp": {"profile": p*3}}
        a = study.extrapolate(models, p)
        self.assertEqual(a[0]["model"], "exp")
        self.assertAlmostEqual(a[0]["score"], 0)
        self.assertAlmostEqual(a[0]["holdout_l1"], 0)
        altered = p.copy()
        altered[study.TEST] *= 10
        altered[12:] = 1e5
        b = study.extrapolate(models, altered)
        self.assertEqual(a[0]["model"], b[0]["model"])
        self.assertEqual(a[0]["predicted_ratio"], b[0]["predicted_ratio"])
        self.assertAlmostEqual(b[0]["observed_ratio"], 10*a[0]["observed_ratio"])
        np.testing.assert_allclose(study.exponential(altered), study.normalize(p, study.TRAIN))
        with self.assertRaises(ValueError):
            study.normalize(-p, study.TRAIN)

    def test_ranking_does_not_use_nominal_optics(self):
        p = np.arange(1., 33.)
        observation = dict(profile=p, dp_pct=.2, PRF09=1., BENY=2., ENY=3.)
        models = {"bad shape": dict(observation, profile=p[::-1]),
                  "good shape": dict(observation, PRF09=5., ENY=6.)}
        best = study.predict(models, observation, slice(None))[0]
        self.assertEqual(best["model"], "good shape")
        self.assertEqual(best["ENY_error_pct"], 100.)
        self.assertEqual(best["PRF09_error_pct"], 400.)

    def test_joint_selection_only_adds_nominal_eny_constraint(self):
        obs = dict(profile=np.arange(1., 33.), dp_pct=.2, PRF09=1., BENY=2., ENY=3.)
        records = [dict(obs, name=case) for case in ("original", "shifted")]
        records.extend([dict(obs, name="closest", ENY=3.5),
                        dict(obs, name="consistent", profile=obs["profile"]+1, BENY=3.)])
        with tempfile.TemporaryDirectory() as tmp:
            rows, _, _ = study.analyze(Path(tmp), records)
        self.assertEqual(rows[0]["model"], "closest")
        selected = [r for r in rows if r["mode"] == "joint"]
        self.assertEqual(len(selected), 2)
        for r in selected:
            self.assertEqual(r["model"], "consistent")
            self.assertEqual(r["BENY_error_pct"], 50.)


if __name__ == "__main__":
    unittest.main()
