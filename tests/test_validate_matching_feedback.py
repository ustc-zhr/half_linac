"""Numerical and bookkeeping checks for the offline V3.2 / V3.3 comparison."""
from types import SimpleNamespace
from unittest import TestCase
from unittest.mock import patch

import numpy as np

from scripts import validate_matching_feedback as fb


class FeedbackTests(TestCase):
    def test_jacobian_uses_frozen_model_and_actual_residual(self):
        target = {p: fb.match.TwissTarget(1., 0.) for p in "xy"}
        names = ("q1", "q2", "q3", "q4")
        current = dict.fromkeys(names, 0.)
        limits = {n: dict(lower=-1., upper=1., max_change=1.) for n in names}
        limits["q1"]["lower"] = 0.
        request = dict(target=dict(element="end"), magnets=limits,
                       measurement=dict(overrides={n: {"K1": 0.} for n in names}))
        initial = {p: dict(beta=2., alpha=0., emittance=1e-7) for p in "xy"}
        seed = SimpleNamespace(magnets=current, request=request, target_twiss=target,
                               start=dict(element="q1"), initial=dict(planes=initial, energy_mev=200.))
        measured = {p: dict(twiss=dict(beta=np.exp(-.1), alpha=.1, emittance=1e-7)) for p in "xy"}

        def profile(start, end, entrance, energy, k, interiors):
            self.assertEqual(entrance["x"].beta, 2.)
            self.assertEqual(energy, 200.)
            self.assertGreaterEqual(k["q1"]["K1"], 0.)
            return {p: [dict(beta=2*np.exp(k[a]["K1"]), alpha=k[b]["K1"], emittance=1e-7)]
                    for p, a, b in (("x", "q1", "q2"), ("y", "q3", "q4"))}

        values, info = fb.response_step(SimpleNamespace(profile=profile), seed, current, measured)
        np.testing.assert_allclose(info["jacobian"], np.eye(4), atol=1e-10)
        np.testing.assert_allclose(info["residual"], [-.1, .1, -.1, .1])
        self.assertGreater(values["q1"], 0)
        self.assertLess(values["q2"], 0)
        self.assertEqual(current, dict.fromkeys(names, 0.))

    def test_target_coordinates_match_solver_and_detect_alpha(self):
        target = {p: fb.match.TwissTarget(4., 2.) for p in "xy"}
        actual = dict(x=fb.match.TwissTarget(8., 3.), y=target["y"])
        np.testing.assert_allclose(fb.residual(target, target), 0.)
        np.testing.assert_allclose(fb.residual(actual, target), [np.log(2.), -1., 0., 0.])

    def test_response_is_bounded_and_uses_optical_rank_only(self):
        lo, hi = -np.ones(6), np.ones(6)
        lo[0] = 0.
        matrix = np.eye(4, 6)
        step, info = fb.correction(matrix, np.array([2., -5., 1., -1.]), lo, hi)
        self.assertLess(info["predicted_norm"], info["norm"])
        self.assertEqual(info["rank"], 4)
        np.testing.assert_allclose(step[:2], [0., 1.])
        self.assertAlmostEqual(step[2], -fb.GAIN/(1+fb.PENALTY**2))
        matrix[3] = matrix[1]
        self.assertIsNone(fb.correction(matrix, np.ones(4), lo, hi)[0])
        self.assertIsNone(fb.correction(np.eye(4, 6), np.array([1., 0., 0., 0.]), lo, hi)[0])

    def test_window_does_not_drift_or_relax_the_per_step_cap(self):
        seed = SimpleNamespace(magnets={"q": dict(current=.5)},
                               request=dict(magnets={"q": dict(lower=0., upper=1.5, max_change=1.)}))
        with self.assertRaisesRegex(ValueError, "window"):
            fb.validate_step(seed, {"q": 1.5}, {"q": 1.6})
        fb.expand_window(seed)
        fb.validate_step(seed, {"q": 1.5}, {"q": 1.6})
        for proposal in (-.1, 1.6):
            with self.assertRaisesRegex(ValueError, "window"):
                fb.validate_step(seed, {"q": .5}, {"q": proposal})
        with self.assertRaisesRegex(ValueError, "Incomplete"):
            fb.validate_step(seed, {"q": .5}, {})

    def test_numerical_zero_only_if_allowed_and_logged(self):
        seed = SimpleNamespace(request=dict(magnets={"q": dict(lower=0., upper=2., max_change=1.)}))
        values = {"q": 1e-15}
        self.assertFalse(fb.snap_zero(seed, {"q": 1.1}, values))
        self.assertEqual(fb.snap_zero(seed, {"q": .5}, values), {"q": 1e-15})
        self.assertEqual(values["q"], 0.)
        self.assertFalse(fb.snap_zero(seed, {"q": .5}, {"q": 1e-6}))

    def test_no_esa_score_and_rf_fresh_does_not_replace_strict_iteration(self):
        tasks = list(fb.tasks(None, None, 5))
        self.assertEqual(set(t[2] for t in tasks), {"QL", "QT", "RF"})
        self.assertEqual({t[3] for t in tasks if t[2] == "RF" and t[-1] == 1},
                         {"inverse", "fresh", "response"})

    def test_budget_distinguishes_unexecuted_steps_and_losses(self):
        initial = dict(x=dict(bmag=1.2, norm_um=10.), y=dict(bmag=1.1), lost=3)
        record = dict(history=[], terminal=dict(evaluations=36))
        result = fb.summarize(record, initial)
        self.assertEqual((result["steps"], result["profile_evaluations"]), (0, 36))
        self.assertEqual(result["worst_bmag"], 1.2)
        final = dict(x=dict(bmag=1., norm_um=20.), y=dict(bmag=1.006), lost=100)
        record.update(history=[dict(observation=final, model=dict(evaluations=12))], terminal=None)
        result = fb.summarize(record, initial)
        self.assertEqual(result["steps"], 1)
        self.assertEqual(result["worst_bmag"], 1.006)
        self.assertEqual(result["added_losses"], 97)
        self.assertEqual(result["delta_norm_x_um"], 10.)

    def test_loss_attribution_excludes_injector_and_groups_repeated_names(self):
        table = dict(ElementName=["start", "CHECK_QL07", "C", "D", "C"],
                     Particles=[120, 110, 103, 100, 99])
        with patch.object(fb.v2.chain, "columns", return_value=table):
            self.assertEqual(fb.loss_sites(fb.Path(".")), {"C": 8, "D": 3})
