"""V3.12 fixed-budget acquisition, time-dependent fit and held-out prediction."""
from unittest import TestCase

import numpy as np

from scripts import validate_matching_scan_order as study


class ScanOrderTests(TestCase):
    def setUp(self):
        lattice = dict(QT02=dict(TYPE="QUAD", L=.15, K1=1.3))
        for i, screen in enumerate(study.SCREENS):
            lattice["drift"+str(i)] = dict(TYPE="DRIF", L=.55 if i == 0 else 5.5)
            lattice[screen] = dict(TYPE="WATCH")
        lattice.update(PRF09=dict(TYPE="WATCH"), QT06=dict(TYPE="QUAD", L=.3, K1=-2.))
        self.state = dict(usedline=["C", *lattice], lattice=lattice)
        self.delta = np.array([-.02, -.002, .001, .003, .004])
        self.p = np.array([-3., -.6, .13, .038, .7, .13, .012, .015, -.002, .004])
        self.coeff = study.scan.coefficients(self.state, study.study.GRID, self.delta)
        self.time = np.repeat(np.linspace(1., 0., 10), 3)

    def test_equal_budget_and_same_five_strengths(self):
        for name, order in study.ORDERS.items():
            self.assertEqual(len(order), 10)
            self.assertEqual(set(order), set(range(5)))
            if name != "reference":
                np.testing.assert_array_equal(np.bincount(order), [2]*5)
        self.assertEqual(study.ORDERS["paired"], study.SINGLE+study.SINGLE[::-1])
        self.assertEqual(study.ORDERS["repeat"][-5:], study.SINGLE)
        self.assertEqual(study.ORDERS["reference"].count(2), 4)

    def test_paired_curvature_has_same_start_and_endpoint(self):
        drift = np.array([.002, -.001, .0015])
        line = study.trajectory(drift, 1234)
        bend = study.trajectory(drift, 1234, True)
        np.testing.assert_array_equal(line[[0, -1]], bend[[0, -1]])
        np.testing.assert_allclose(line[-1], 0.)
        np.testing.assert_allclose(line[-5], drift)
        self.assertFalse(np.allclose(line, bend))

    def test_confirmation_seeds_are_separate_and_never_calibrate(self):
        tasks = study.tasks(None, None)
        self.assertEqual(len(tasks), len({task[-1] for task in tasks}))
        self.assertEqual(study.profiles("combined"), (True,))
        self.assertEqual(study.profiles("test"), (False, True))
        records = []
        for _, _, split, group, seed in tasks:
            if split != "calibration":
                continue
            values = [1.]*len(study.study.OFFSETS)
            estimates = [dict(method=name, predicted=values, success=True, ratio=.3)
                         for name, *_ in study.METHODS]
            records.append(dict(split=split, seed=seed, group=group, truth=values, estimates=estimates))
        radii = study.study.calibrate(records, methods=study.METHODS)
        self.assertEqual(radii, {m[0]: 0. for m in study.METHODS})
        with self.assertRaises(ValueError):
            study.study.calibrate(records+[dict(records[0], seed=-1, split="combined")],
                                  methods=study.METHODS)
        outside = dict(records[0], seed=-1, split="combined", truth=[1.02]*len(values))
        result = study.calibration_sensitivity(dict(calibration=records, combined=[outside]), repeats=10)
        for method in result["methods"].values():
            self.assertEqual(method["q05_q95"], [0., 0.])
            self.assertEqual(method["combined"]["with_false_pass"], 10)

    def test_shared_end_slot_observation_and_noise(self):
        frames = {}
        order = study.ORDERS["repeat"]
        for i, k in enumerate(order):
            frames[f"0_{i}_{k}"] = [dict(screen=n, image_x_mm=i+.1, image_rms_mm=.6)
                                     for n in study.SCREENS]
        data = dict(seed=22, scans=frames)
        values = study.observe(data, order, False)
        np.testing.assert_array_equal(values[-15:], study.observe(data, study.SINGLE, False))
        frames["0_9_4"].reverse()
        with self.assertRaisesRegex(ValueError, "screen order"):
            study.observe(data, order, False)

    def test_dynamic_jacobian_and_end_of_scan_recovery(self):
        for order in study.ORDERS.values():
            coeff = study.ordered(self.coeff, order)
            data, jac = study.dynamic_projection(coeff, self.p, self.time)
            self.assertEqual(np.linalg.matrix_rank(jac.reshape(-1, 10)), 10)
            end = study.scan.project(coeff, self.p[:7])[0]
            np.testing.assert_allclose(data[-3:], end[-3:])
            for i, step in enumerate(np.eye(10)*1.e-6):
                high, low = [study.dynamic_projection(coeff, self.p+d, self.time)[0]
                             for d in (step, -step)]
                np.testing.assert_allclose((high-low)/2.e-6, jac[:, :, i], atol=1.e-7)
            params, result = study.fit_order(coeff, data, True)
            self.assertTrue(result.success)
            np.testing.assert_allclose(params, self.p[:7], atol=1.e-9)
            np.testing.assert_allclose(result.x[7:], self.p[7:], atol=1.e-9)

    def test_cached_exit_covariance_matches_direct_mixture(self):
        target = {"x_design_beta": 18., "x_design_alpha": 10.}
        for spectrum in ("full", "binned"):
            delta = study.scan.spectrum(self.delta, spectrum)
            forms = study.exit_forms(self.state, delta)
            actual = study.predict(forms, self.p[:7], 4300., target)
            expected = [study.scan.predict(study.scan.shift(self.state, offset), delta, self.p[:7],
                                           4300., target)[1]["x_bmag"] for offset in study.study.OFFSETS]
            np.testing.assert_allclose(actual, expected, rtol=1.e-10)
