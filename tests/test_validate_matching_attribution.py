"""V3.19 paired measurement and reconstruction diagnostics."""
from unittest import TestCase

import numpy as np

from scripts import validate_matching_attribution as study


class AttributionTests(TestCase):
    def test_holdout_repeats_group_balance_with_new_seeds(self):
        tasks = study.jobs(None, None)
        self.assertEqual(len(tasks), 240)
        self.assertEqual(len({t[-1] for t in tasks}), len(tasks))
        self.assertEqual([t[3] for t in tasks if t[2] == "combined"],
                         [t[3] for t in tasks if t[2] == study.NEW])

    def test_schedules_share_frozen_endpoint_and_preserve_momentum(self):
        beam = np.arange(120.).reshape(6, 20)
        drift = np.array([.01, -.003, .001])
        samples = study.schedules(beam, drift, 312174, True)
        for mode in ("linear", "curved", "frozen"):
            self.assertEqual(study.sample_label(mode, 9), "frozen")
            for i in range(10):
                np.testing.assert_array_equal(samples[study.sample_label(mode, i)][2:], beam[2:])
        self.assertEqual(study.sample_label("curved", 0), "linear0")
        self.assertFalse(np.array_equal(samples["linear5"], samples["curved5"]))
        np.testing.assert_array_equal(samples["frozen"], beam)

    def test_noise_is_paired_without_mutating_the_observation(self):
        a = np.ones((30, 2))
        both = study.noisy(a, 32)
        half = study.noisy(a, 32, width_pct=.05)
        widths = study.noisy(a, 32, center=False)
        np.testing.assert_array_equal(both[:, 0], half[:, 0])
        np.testing.assert_array_equal(both[:, 1], widths[:, 1])
        np.testing.assert_array_equal(widths[:, 0], 1.)
        np.testing.assert_allclose(2*(half[:, 1]-1.), both[:, 1]-1., atol=1.e-15)
        self.assertFalse(np.array_equal(both, study.noisy(a, 32, trial=1)))
        np.testing.assert_array_equal(a, 1.)

    def test_quadratic_jacobian_and_linear_limit(self):
        rng = np.random.default_rng(319)
        m = rng.normal(size=(30, 7))
        f = rng.normal(size=(30, 7, 7))
        coeff = m, f@f.transpose(0, 2, 1)
        p = rng.normal(size=13)*.1
        base, jac = study.order.dynamic_projection(coeff, p[:10], np.repeat(np.linspace(1., 0., 10), 3))
        flat, linear = study.quadratic_projection(coeff, np.r_[p[:10], 0., 0., 0.])
        np.testing.assert_allclose(base, flat)
        np.testing.assert_allclose(jac, linear[:, :, :10])
        curve, grad = study.quadratic_projection(coeff, p)
        np.testing.assert_allclose(curve[[0, -1]], base[[0, -1]])
        for i, step in enumerate(np.eye(13)*1.e-6):
            plus = study.quadratic_projection(coeff, p+step)[0]
            minus = study.quadratic_projection(coeff, p-step)[0]
            np.testing.assert_allclose(grad[:, :, i], (plus-minus)/2.e-6, atol=1.e-8)

    def test_inlet_preserves_projected_covariance_and_correlation(self):
        beam = np.random.default_rng(319).normal(size=(6, 60))
        p = study.inlet(beam, beam[5])
        mean, cov, b = study.scan.unpack(p)
        u = beam[:2]*1000
        np.testing.assert_allclose(mean, u.mean(axis=1))
        np.testing.assert_allclose(cov, np.cov(u, bias=True))
        np.testing.assert_allclose(b*beam[5].std(), np.cov(np.vstack((u, beam[5])), bias=True)[:2, 2])

    def test_invalid_fit_is_reviewed_and_repeated_offsets_are_not_new_beams(self):
        truth = np.array([[1.001, 1.12], [1.002, 1.15]])
        summary = study.metrics(truth, truth, np.array([True, False]), .01)
        self.assertEqual(summary["confirmed"], 1)
        self.assertEqual(summary["review"], 2)
        self.assertEqual(summary["covered_beams"], 1)
        self.assertEqual(summary["true_pass"], 2)
