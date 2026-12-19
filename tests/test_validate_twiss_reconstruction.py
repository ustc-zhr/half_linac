"""Checks for the offline four-group experiment. No live VM or PV access."""
from copy import deepcopy
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest

import numpy as np

from scripts import validate_twiss_reconstruction as v2


class ReconstructionTests(unittest.TestCase):
    def setUp(self):
        z = np.random.default_rng(1).normal(size=(6, 2000))
        z[1] += z[0]*4
        z[0] += z[5]
        z[2] += z[0]*.2
        z[4] -= z[5]*2
        z *= np.array([1e-3, 1e-4, 1e-3, 1e-4, 1e-12, 8.])[:, None]
        z[4] += 5e-7
        z[5] += 4300
        self.beam = z
        self.cov = np.cov(z, bias=True)
        self.fit = {p: SimpleNamespace(valid=True, beam_matrix=self.cov[j:j+2, j:j+2]*2)
                    for p, j in v2.chain.PLANES}

    def test_controlled_correlations_and_same_longitudinal_particles(self):
        targets = v2.targets(self.cov, {"D": self.fit})
        np.testing.assert_array_equal(targets["B"], self.cov)
        np.testing.assert_array_equal(targets["C"][:2, :2], self.cov[:2, :2])
        for k in ("C", "D"):
            np.testing.assert_array_equal(targets[k][:2, 2:], 0)
            np.testing.assert_array_equal(targets[k][2:4, 4:], 0)
            np.testing.assert_array_equal(targets[k][4:, 4:], self.cov[4:, 4:])
        np.testing.assert_array_equal(targets["D"][:4, :4], 2*targets["C"][:4, :4])
        samples = dict(v2.gaussian_samples(self.beam, targets, 10))
        for k, sample in samples.items():
            np.testing.assert_array_equal(sample[4:], samples["B"][4:])
            scale = self.beam.std(axis=1)
            delta = np.cov(sample, bias=True)-targets[k]
            np.testing.assert_allclose(delta/np.outer(scale, scale), 0, atol=1e-9)
        repeated = dict(v2.gaussian_samples(self.beam, targets, 10))
        np.testing.assert_array_equal(repeated["D"], samples["D"])

    def test_longitudinal_control_keeps_non_gaussian_tail_and_full_covariance(self):
        self.beam[5, 0] -= 90.
        rebuilt = v2.preserve_longitudinal(self.beam, 13)
        np.testing.assert_array_equal(rebuilt[4:], self.beam[4:])
        self.assertFalse(np.array_equal(rebuilt[:4], self.beam[:4]))
        np.testing.assert_allclose(np.corrcoef(rebuilt), np.corrcoef(self.beam), atol=1e-9)
        np.testing.assert_allclose(rebuilt.mean(axis=1), self.beam.mean(axis=1), atol=1e-12)

    def test_invalid_fit_cannot_be_used_as_a_beam(self):
        self.fit["y"] = SimpleNamespace(valid=False, status="non_physical")
        with self.assertRaisesRegex(ValueError, "non_physical"):
            v2.targets(self.cov, {"D": self.fit})

    def test_beam_sdds_round_trip(self):
        with tempfile.TemporaryDirectory() as d:
            path = Path(d)/"beam.sdds"
            v2.write_beam(path, self.beam)
            np.testing.assert_array_equal(self.beam, v2.load_beam(path))

    def test_restart_boundaries_and_holdout(self):
        state = dict(usedline=["C", "CHECK_QT02", "QT02", "PRF06", "PRF09", "ENY"],
                     lattice={"C": {"TOTAL": "5.5e-10"}}, control={"run_setup": {}, "sdds_beam": {}})
        old = deepcopy(state)
        q = v2.restart(state, "QT02", 4302, 5.31e-10)
        m = v2.restart(state, "PRF06", 4302, 5.31e-10)
        self.assertEqual(q["usedline"], ["C", "QT02", "PRF06", "PRF09", "ENY"])
        self.assertEqual(m["usedline"], ["C", "PRF09", "ENY"])
        self.assertAlmostEqual(float(m["lattice"]["C"]["TOTAL"])*1e12, 531)
        self.assertEqual(state, old)
        self.assertTrue(set(v2.TRAIN).isdisjoint(v2.CHECKS))

    def test_summary_uses_matched_baseline_and_sample_sd(self):
        a = dict(source="QT02", element="PRF09", index=1, s_m=2., plane="x", count=100,
                 case="A", rms_mm=2., norm_um=20., alpha=0., beta=3.)
        rows = [dict(a, case="B", rms_mm=w) for w in (1., 3.)]
        v2.compare(rows, [a, a])
        entry, = v2.summarize(rows)
        self.assertEqual(entry["trials"], 2)
        self.assertEqual(entry["rms_mm_error"], 0)
        self.assertAlmostEqual(entry["rms_mm_error_std"], np.sqrt(.5))
        self.assertEqual(entry["bmag_minus_one"], 0)
        with self.assertRaises(ValueError):
            v2.compare(rows, [a, dict(a, source="PRF06")])
