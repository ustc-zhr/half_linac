"""The QT06 prediction can change the next measured setting, never its observed objective."""
import unittest
from unittest.mock import patch

import numpy as np

from scripts import validate_matching_dump_guard as study


def metrics(peak=1., bmag=1.):
    return dict(lost=0, x=dict(norm_um=1., peak_mm=peak, bmag=bmag),
                y=dict(norm_um=1., peak_mm=1., bmag=1.))


class GuardTests(unittest.TestCase):
    def test_prepared_points_are_used_for_measurement_and_gp_training(self):
        observed = []
        training = []

        def evaluate(point):
            observed.append(point)
            return point[0]**2

        from sklearn.gaussian_process import GaussianProcessRegressor
        fit = GaussianProcessRegressor.fit

        def capture(model, points, values):
            training.append(points.copy())
            return fit(model, points, values)

        with patch.object(GaussianProcessRegressor, "fit", capture):
            study.loop.emittance_bo.optimize_currents(
                evaluate, [-2.], [2.], [1.], 4, initial_samples=3,
                prepare_point=lambda x: (x[0]/2,))
        self.assertEqual(observed[0], (.5,))
        self.assertEqual(len(observed), 4)
        self.assertTrue(all(abs(point[0]) <= 1 for point in observed))
        np.testing.assert_allclose(training[0], (np.array(observed[:3])+2)/4)

    def test_invalid_preparation_cannot_reach_measurement(self):
        for bad in ([1.1], [np.nan], [], [0., 0.]):
            with self.assertRaisesRegex(ValueError, "Prepared BO point"):
                study.loop.emittance_bo.optimize_currents(
                    self.fail, [-1.], [1.], [0.], 3, initial_samples=3, prepare_point=lambda _: bad)

    def test_halving_and_audit_recover_the_real_measured_setting(self):
        baseline = dict.fromkeys(study.QT, -.03)
        center = dict.fromkeys(study.QT, 0.)

        def predict(point):
            return metrics(1+4*max(0., point["QT01"]))

        guard = study.Guard(predict, baseline, center, {})
        accepted = guard([.02]*6)
        np.testing.assert_array_equal(accepted, [.01]*6)
        self.assertEqual([row["attempt"] for row in guard.history], [0, 0, 1])
        raw = dict(baseline=guard.baseline, bias=-.005, limits=guard.limits, history=guard.history)
        rejected = [dict(k1=dict.fromkeys(study.QT, .02), replay=metrics(1.04, 1.003))]
        rows = [dict(k1=baseline), dict(k1=center, stage=metrics()),
                dict(k1=study.settings(accepted), stage=metrics(1.06))]
        run = dict(rows=rows, quality=study.bb.quality_limits(metrics(), {}, .05))
        audit = study.inspect_guard(run, raw, rejected, -.005, {})
        self.assertTrue(audit[1]["blocked"] and audit[1]["good"])
        self.assertFalse(audit[2]["blocked"] or audit[2]["quality_ok"])
        rows[2]["k1"] = rejected[0]["k1"]
        with self.assertRaisesRegex(ValueError, "differs"):
            study.inspect_guard(run, raw, rejected, -.005, {})

    def test_rejected_center_or_exhausted_backtracking_stops(self):
        baseline = dict.fromkeys(study.QT, -.03)
        center = dict.fromkeys(study.QT, 0.)
        with self.assertRaisesRegex(ValueError, "Half step"):
            study.Guard(lambda k: metrics(1.1 if k == center else 1.), baseline, center, {})
        guard = study.Guard(lambda k: metrics(1.1 if k["QT01"] > 0 else 1.), baseline, center, {})
        with self.assertRaisesRegex(ValueError, "No feasible"):
            guard([.02]*6)
        self.assertEqual(len(guard.history), 2+study.MAX_HALVINGS)

    def test_same_image_budget_and_confirmation_is_blind_to_truth(self):
        for arm, n in zip(study.prev.ARMS, (22, 30)):
            design = study.two.read(study.loop.CALIBRATION)["designs"][study.loop.ARMS[arm][1]]
            self.assertEqual(study.budget(arm), n)
            self.assertEqual((n+study.CONFIRM)*len(design["optics"]), 96)
        chosen = dict(stage=dict(images=[]), score=1.001, actual=1.002, violations=[])
        run = dict(arm="noisy_half", seed=211, noise=.01, rows=[chosen], picked=0)
        with patch.object(study, "confirm", return_value=np.array([1.001, 1.02])):
            ok = study.decision(run, {}, "off", [])
            chosen.update(violations=["X peak RMS"])
            unsafe = study.decision(run, {}, "off", [])
        self.assertEqual(ok["passed"], .5)
        self.assertEqual(unsafe["wrong"], .5)
        self.assertEqual(unsafe["hold"], ok["hold"])
        self.assertEqual(unsafe["wrong_quality"], .5)
