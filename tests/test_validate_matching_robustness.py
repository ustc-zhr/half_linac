"""V3.24. Perturbations, fixed commands, paired diagnostics and decision accounting."""
from collections import Counter
from unittest import TestCase

import numpy as np

from scripts import validate_matching_robustness as study


class RobustnessTests(TestCase):
    def setUp(self):
        self.cases = {c["name"]: c for c in study.scenarios()}
        self.beam = np.random.default_rng(24).normal(size=(6, 300))
        self.beam[:4] *= 1.e-4
        self.beam[5] += 1000
        self.beam[5, 0] = 980.

    def test_disjoint_scenarios_and_antithetic_pairs(self):
        self.assertEqual(len(self.cases), len(list(study.scenarios())))
        self.assertEqual(Counter(c["family"] for c in self.cases.values()),
                         dict(nominal=1, transfer=2, k1=4, twiss=8, orbit=8, spectrum=4,
                              combined=12, sweep=8, magnet=12))
        for i in range(6):
            a, b = (self.cases[f"mix{i}_{s}"] for s in ("minus", "plus"))
            np.testing.assert_array_equal(a["dk"], -np.array(b["dk"]))
            for key, bound in study.LIMITS.items():
                self.assertEqual(a[key], -b[key])
                self.assertLessEqual(abs(a[key]), bound)

    def test_k1_never_refits_to_transfer_beam_or_error(self):
        ref = study.two.read(study.REFERENCE)
        meta = dict(model=ref["model"], groups=ref["groups"], design=list(ref["targets"].values()))
        fixed = {r["strategy"]: np.array([r[n] for n in study.joint.QT])
                 for r in ref["selected"] if r["group"] == "D"}
        jobs = list(study.jobs(meta))
        self.assertEqual(len(jobs), 236)
        for case, strategy, k in jobs:
            np.testing.assert_array_equal(k, fixed[strategy]+case["dk"])
            if case["family"] == "magnet":
                self.assertEqual(np.count_nonzero(case["dk"]), 1)
        with self.assertRaises(ValueError):
            study.settings(dict(meta, model="wrong"))

    def test_twiss_changes_preserve_orbit_emittance_and_momentum(self):
        original = self.beam.copy()
        for case in self.cases.values():
            if case["family"] != "twiss":
                continue
            u = study.perturb(self.beam, 1000., case)
            np.testing.assert_allclose(u[:4].mean(axis=1), original[:4].mean(axis=1), atol=1.e-17)
            np.testing.assert_array_equal(u[4:], original[4:])
            for p, j in study.d.PLANES:
                a, b = [study.d.v2.tracking._moments(np.cov(v[j:j+2], bias=True), 1000.)
                        for v in (original, u)]
                self.assertAlmostEqual(a["norm_um"], b["norm_um"])
                self.assertAlmostEqual(a["beta"]*(1+case["beta_"+p]), b["beta"])
                self.assertAlmostEqual(a["alpha"]+case["alpha_"+p], b["alpha"])
        np.testing.assert_array_equal(self.beam, original)

    def test_orbit_units_and_unchanged_spread(self):
        for index, key in enumerate(("x_mm", "xp_mrad", "y_mm", "yp_mrad")):
            case = self.cases[key+"_plus"]
            u = study.perturb(self.beam, 1000., case)
            expected = self.beam.copy()
            expected[index] += study.LIMITS[key]*1.e-3
            np.testing.assert_array_equal(expected, u)
        np.testing.assert_array_equal(study.perturb(self.beam, 1000., self.cases["nominal"]), self.beam)

    def test_spectrum_preserves_mean_and_particle_order(self):
        for key in ("spread_plus", "tail_plus"):
            u = study.perturb(self.beam, 1000., self.cases[key])
            np.testing.assert_array_equal(u[:5], self.beam[:5])
            self.assertAlmostEqual(u[5].mean(), self.beam[5].mean())
            np.testing.assert_array_equal(u[5].argsort(), self.beam[5].argsort())
            if key == "spread_plus":
                self.assertAlmostEqual(u[5].std()/self.beam[5].std(), 1.1)
            else:
                np.testing.assert_allclose(np.diff(u[5, 1:]), np.diff(self.beam[5, 1:]))
                self.assertAlmostEqual((u[5, 0]-u[5, 1])-(self.beam[5, 0]-self.beam[5, 1]), -2.4)

    def test_biased_input_does_not_change_nominal_truth(self):
        truth = dict(strategy="joint", family="nominal", case="nominal", qt_max=1.013,
                     sep_max=1.015, worst_bmag=1.015, qt_pass=False, both_pass=True)
        model = dict(truth, family="twiss", case="beta_x_plus", worst_bmag=1.04, both_pass=False)
        result, = study.measurement_bias([truth, model, dict(model, family="combined")])
        self.assertTrue(result["actual_both_pass"])
        self.assertFalse(result["predicted_both_pass"])
        self.assertEqual(result["actual_worst_bmag"], 1.015)

    def test_stress_counts_exclude_nominal_transfer_and_calibration_diagnostics(self):
        rows = [dict(family=c["family"], case=c["name"], strategy=s, qt_pass=True,
                     both_pass=False, joint_pass=False, cap_pass=True, strict_pass=False,
                     envelope_and_loss_ok=True, worst_bmag=1.03, qt_max=1., sep_max=1.03,
                     width_pct=0., transmission_pct=99., lost_difference=0)
                for c in self.cases.values() for s in study.STRATEGIES]
        stress = [r for r in study.aggregate(rows) if r["family"] == "stress"]
        self.assertEqual(len(stress), 4)
        for r in stress:
            self.assertEqual((r["trials"], r["cap_pass"], r["joint_pass"]), (36, 36, 0))
