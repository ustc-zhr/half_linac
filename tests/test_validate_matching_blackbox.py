"""Regression tests for paired RF Matching comparisons without VM or PV access."""
from copy import deepcopy
from types import SimpleNamespace
from unittest import TestCase
from unittest.mock import patch

import numpy as np

from scripts import validate_matching_blackbox as study


def observation(bx=1.20, by=1.10, lost=69):
    return dict(entering=21180, lost=lost,
                x=dict(bmag=bx, norm_um=52., peak_mm=1.9),
                y=dict(bmag=by, norm_um=25., peak_mm=1.6))


class BlackBoxTests(TestCase):
    def test_shape_and_quality_are_independent(self):
        ref = observation()
        good_shape = observation(1.001, 1.009, 70)
        self.assertLess(study.objective(good_shape), study.objective(ref))
        self.assertFalse(study.feasible(good_shape, ref))
        for plane in "xy":
            for key in ("norm_um", "peak_mm"):
                point = observation()
                point[plane][key] *= 1.04
                self.assertTrue(study.feasible(point, ref))
                self.assertFalse(study.feasible(point, ref, 0))
                point[plane][key] *= 1.02
                self.assertFalse(study.feasible(point, ref))
        ref["entering"] -= 1
        with self.assertRaisesRegex(ValueError, "entrance"):
            study.quality(good_shape, ref)

    def test_offline_acceptance_and_fallback(self):
        observations = [observation(), observation(1.001, 1.002, 500), observation(1.1, 1.02, 60)]
        observations[-1]["x"]["norm_um"] *= 1.04
        rows = [dict(step=i, observation=o, cached=False) for i, o in enumerate(observations)]
        record = dict(kind="bo", local=False, seed=0, rows=rows)
        result = study.summarize(record, .01)
        self.assertEqual(result["optics_hits"], 1)
        self.assertEqual(result["joint_hits"], 0)
        self.assertEqual(result["valid_calls"], 1)
        self.assertEqual(result["both_improved_calls"], 1)
        self.assertEqual(result["optical"]["step"], 1)
        self.assertEqual(result["accepted"]["step"], 2)
        self.assertEqual(result["strict"]["step"], 0)
        self.assertEqual(study.best(rows[:2], .05)["step"], 0)

    def test_minimax_improvement_can_hide_a_worse_plane(self):
        ref, candidate = observation(), observation(1.12, 1.15)
        candidate["x"]["norm_um"] *= 1.05
        rows = [dict(step=i, observation=o, cached=False) for i, o in enumerate([ref, candidate])]
        summary = study.summarize(dict(kind="cbo", local=True, seed=0, rows=rows), .01)
        self.assertEqual(summary["accepted"]["step"], 1)
        self.assertIsNone(summary["both_improved"])

    def test_constrained_and_plain_bo_use_same_initial_evaluations(self):
        lo = np.zeros(6)
        hi = np.ones(6)
        initial = np.array([0., .8, 1., .2, .3, .6])
        design = []
        for kind in ("bo", "cbo"):
            calls = []

            def evaluate(point):
                calls.append(tuple(point))
                return observation(1.+np.mean(point), lost=60+int(30*point[0]))

            study.search(kind, 17, 18, initial, lo, hi, observation(), evaluate, local=True)
            self.assertEqual(len(calls), 18)
            self.assertLessEqual(np.abs(np.asarray(calls)-initial).max(), study.LOCAL+1e-12)
            self.assertTrue(np.all(np.asarray(calls) >= lo))
            self.assertTrue(np.all(np.asarray(calls) <= hi))
            design.append(calls[:12])
        self.assertEqual(*design)

    def test_rcds_accounts_for_initial_then_charges_all_repeated_queries(self):
        point = np.array([0., .5])
        calls = []

        def optimize(score, low, high, initial, budget, **kwargs):
            for _ in range(budget):
                score(point)

        with patch.object(study.emittance_rcds, "optimize_currents", optimize):
            study.search("rcds", None, 10, point, np.zeros(2), np.ones(2), observation(),
                         lambda p: calls.append(p) or observation())
        self.assertEqual(len(calls), 10)

    def test_reject_changed_paired_observation_or_window(self):
        seed = SimpleNamespace(magnets={"Q": dict(current=1., suggested=1.1)},
                               request=dict(magnets={"Q": dict(lower=0., upper=2., max_change=1.)}))
        record = dict(kind="bo", seed=42, local=True,
                      rows=[dict(step=i, k1=dict(Q=1.1), observation=observation()) for i in range(19)])
        paired = deepcopy(record)
        paired["kind"] = "cbo"
        paired["rows"][4]["observation"]["lost"] += 1
        with self.assertRaisesRegex(ValueError, "Paired"):
            study.verify_records([record, paired], seed, observation(), 18)
        record["rows"][15]["k1"]["Q"] = 1.45
        with self.assertRaisesRegex(ValueError, "Local trial"):
            study.verify_records([record], seed, observation(), 18)
