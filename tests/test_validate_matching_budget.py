"""V3.20 equal budgets, controlled noise and QT06 decision accounting."""
from unittest import TestCase

import numpy as np

from scripts import validate_matching_budget as budget


class BudgetTests(TestCase):
    def test_same_span_budget_and_reference_order(self):
        self.assertEqual(len(budget.PLANS), 5)
        for label, (seq, frames) in budget.PLANS.items():
            strength, passes, count = map(int, label.split("x"))
            k = budget.GRID[seq]
            self.assertEqual(len(seq)*frames, 20)
            self.assertEqual(count, frames)
            self.assertEqual(len(np.unique(k)), strength)
            np.testing.assert_array_equal(np.unique(k, return_counts=True)[1], passes)
            np.testing.assert_allclose([min(k), max(k)], budget.GRID5[[0, -1]])
        np.testing.assert_array_equal(budget.GRID[budget.PLANS[budget.BASE][0]],
                                      budget.study.GRID[list(budget.prior.SEQ)])

    def test_three_disjoint_panels_with_same_parent_groups(self):
        tasks = budget.jobs(None)
        self.assertEqual(len(tasks), 144)
        self.assertEqual(len({t[-1] for t in tasks}), len(tasks))
        groups = [[t[3] for t in tasks if t[2] == s] for s in budget.SPLITS]
        self.assertEqual(groups[0], groups[1])
        self.assertEqual(groups[1], groups[2])

    def test_same_drift_endpoints_and_original_ten_visits(self):
        drift = np.array([.01, -.001, .004])
        old = budget.order.trajectory(drift, 319001, True)
        for n in (5, 10, 20):
            path = budget.trajectory(drift, 319001, n)
            np.testing.assert_array_equal(path[[0, -1]], old[[0, -1]])
            if n == 10:
                np.testing.assert_array_equal(path, old)

    def test_paired_draws_and_single_frame_replay(self):
        samples = budget.draws(312174, 0)
        flat = budget.averaged_noise(samples, 20, 1, 0.)
        for n in (5, 10):
            avg = budget.averaged_noise(samples, n, 20//n, 0.)
            np.testing.assert_allclose(avg, flat.reshape(n, -1, 3, 2).mean(axis=1).reshape(-1, 2))
        rep = budget.averaged_noise(samples, 10, 1, 0.)
        observed = budget.prior.noisy(np.ones_like(rep), 312174)
        np.testing.assert_array_equal(1+rep, observed)

    def test_equicorrelation_gives_expected_variance_of_average(self):
        for frames in (1, 2, 4, 8):
            for rho in (0., .5):
                weights = []
                for j in range(frames):
                    x = np.zeros((10, 8, 3, 2))
                    x[:, j] = 1.
                    weights.append(budget.averaged_noise(x, 10, frames, rho)[0, 0]*1000)
                self.assertAlmostEqual(np.dot(weights, weights), rho+(1-rho)/frames)
        with self.assertRaises(ValueError):
            budget.averaged_noise(x, 10, 4, -1.)

    def test_relaxed_goal_does_not_relabel_original_matches(self):
        truth = np.array([[1., 1.008, 1.014, 1.019, 1.029, 1.031, 1.05]])
        pred = np.tile(truth, (8, 1, 1))
        valid = np.ones((8, 1), bool)
        valid[0] = False
        row = budget.decisions(truth, pred, valid, 1.02, q=0.)
        self.assertEqual(row["true_pass"], 4)
        self.assertEqual(row["stable_pass"], 0)
        self.assertEqual(row["confirmed"], 3.5)
        self.assertEqual(row["above_strict"], 1.75)
        self.assertEqual(row["review_max"], 7)
        self.assertEqual(row["false_pass"], 0.)
        self.assertEqual(row["false_fail"], 0.)

    def test_stress_radius_uses_beams_not_offsets_or_repeats(self):
        truth = np.ones((48, 7))
        pred = np.ones((8, 48, 7))
        pred[-1, :4, 2] = 1.01
        self.assertAlmostEqual(budget.stress_radius(truth, pred), .1)
        pred[-1, 3, 2] = 1.
        self.assertEqual(budget.stress_radius(truth, pred), budget.prior.Q)

    def test_resampling_preserves_pairing_and_parent_counts(self):
        truth = np.ones((48, 7))
        pred = np.ones((8, 48, 7))
        pred[:, :16] += .02
        np.testing.assert_allclose(budget.paired_change(truth, pred, pred), 0.)
        np.testing.assert_allclose(budget.paired_change(truth, pred, np.ones_like(pred)), -.02)
