"""Offline PRF09 prediction and confirmation must remain separate."""
import unittest
from unittest.mock import patch

import numpy as np

from scripts import validate_matching_dump_screens as study


class ScreenTests(unittest.TestCase):
    def test_paths_are_disjoint_and_anchor_is_excluded(self):
        def row(seed, pos, k, blocked=False):
            return dict(seed=seed, visit=pos, k=(k,), blocked=blocked)

        rows = [row(211, 1, 1), row(211, 2, 2), row(211, 3, 2), row(216, 1, 1),
                row(216, 2, 3), row(216, 3, 2, True)]
        self.assertEqual(study.split(rows), ([(2,)], [(3,)]))
        with self.assertRaises(ValueError):
            study.split(rows+[row(216, 4, 2)])

    def test_bias_fit_cannot_use_validation_targets(self):
        anchor = {0.: dict(PRF09=1., peak_mm=1.), .005: dict(PRF09=.99, peak_mm=1.)}
        row = dict(seed=211, visit=2, model="high", predicted=1.04, actual=1.04/.99)
        self.assertAlmostEqual(study.fit_offset([row, dict(row, seed=216, actual=2.)], anchor), 1.)
        with self.assertRaises(ValueError):
            study.fit_offset([dict(row, seed=216)], anchor)

    def test_correction_keeps_model_reference_and_vertical_quality(self):
        current = dict(QT01=1.)
        def predict(k):
            return dict(x=dict(peak_mm=.7, norm_um=12.), y=dict(peak_mm=.3), lost=0)

        factor = study.correction(np.log(.67), .66, 1.)
        check = study.adjusted_prediction(predict, current, factor)
        self.assertEqual(check(current), predict(current))
        shifted = check(dict(QT01=1.1))
        self.assertAlmostEqual(shifted["x"]["peak_mm"], .7*.67/.66)
        self.assertEqual(shifted["x"]["norm_um"], 12.)
        self.assertEqual(shifted["y"], predict(current)["y"])
        with self.assertRaises(ValueError):
            study.log_reading(0., 211, 2)

    def test_screen_response_switches_branch_and_has_finite_resolution(self):
        fit = dict(slope=1., offset=0.)
        self.assertEqual(study.peak_ratio(-.2, fit), 1.)
        self.assertAlmostEqual(study.screen_acceptance(np.log(1.05), fit, .01), .5)
        self.assertLess(study.screen_acceptance(np.log(1.1), fit, .01), .01)
        with self.assertRaises(ValueError):
            study.screen_acceptance(.05, fit, 0.)

    def test_alarm_cannot_cancel_violation_that_already_happened(self):
        rows = [{}, dict(violations=["X peak RMS"]), dict(violations=["X peak RMS"])]
        decision = dict(passed=.8, wrong=.1, wrong_quality=.1, hold=.1)
        with patch.object(study, "screen_acceptance", side_effect=[.5, .2]):
            out = study.monitor(rows, {1: .8, 2: .7}, 0., {}, decision)
        self.assertAlmostEqual(out["stop"], .9)
        self.assertAlmostEqual(out["visits"], 1.5)
        self.assertAlmostEqual(out["violations"], 1.5)
        self.assertAlmostEqual(out["passed"], .08)
        self.assertAlmostEqual(out["passed"]+out["wrong"]+out["hold"], 1.)

    def test_final_screen_can_only_veto_the_frozen_prfd_choice(self):
        def row(score, actual):
            return dict(score=score, actual=actual, stage=dict(images=[], x=dict(peak_mm=.73)), violations=[])
        rows = [row(1.1, 1.1), row(1.001, 1.015), row(1.002, 1.001)]
        with patch.object(study.guard, "confirm", return_value=np.ones(5)):
            result = study.decide(rows, 221, {}, screen=2., baseline=0., fit=dict(slope=1., offset=0.))
        self.assertEqual(result["winner"], 1)
        self.assertEqual(result["hold"], 1.)
        self.assertEqual(result["passed"], 0.)

    def test_budget_includes_independent_confirmation(self):
        self.assertEqual(study.SHORT, 24)
        self.assertEqual(study.EVERY, 18)
        reserved = study.BASE_FRAMES+study.FINAL_FRAMES+3*study.guard.CONFIRM
        self.assertEqual(3*study.SHORT+reserved, 96)
        self.assertEqual(3*study.EVERY+reserved+study.EVERY-1, 95)
