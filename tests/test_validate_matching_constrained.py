"""V3.26. Matched baseline, reference estimation and constrained policy checks."""
from unittest import TestCase
from unittest.mock import patch

import numpy as np

from scripts import validate_matching_constrained as study

loop = study.loop


class ConstraintTests(TestCase):
    def setUp(self):
        self.zero = np.zeros(6)
        self.model = dict(H=np.eye(36, 16), R=np.eye(8, 16), J=np.eye(8, 6)*10,
                          error=np.zeros(8), obs=np.zeros(36), Hk=np.zeros((36, 6)),
                          W=np.eye(10, 6)*10, diff=np.zeros((10, 16)), ratio=np.zeros(10))

    def test_calibration_pairs_and_prf14_indices(self):
        ref = study.two.read(study.stress.REFERENCE)
        meta = dict(model=ref["model"], groups=ref["groups"], design=list(ref["targets"].values()))
        jobs = list(study.initial_jobs(meta))
        self.assertEqual(len(jobs), 118)
        self.assertEqual({c["name"] for c, s, k in jobs if s == "qt"},
                         {c["name"] for c, s, k in jobs if s == "joint"})
        self.assertEqual(loop.SCREENS[-1], "PRF14")
        self.assertEqual(study.WIDTHS[study.selected("B")], [32, 33])
        self.assertEqual(len(study.WIDTHS[study.selected("C")]), 10)

    def test_A_matches_multiframe_robust_estimate(self):
        frames = [np.zeros(36), np.zeros(36)]
        frames[0][0], frames[1][0] = .4, .02
        step, info = study.decide(self.model, frames, self.zero, "A")
        expected, ref = loop.decide(self.model, frames, self.zero, True)
        np.testing.assert_array_equal(step, expected)
        self.assertEqual(info["action"], "apply")
        self.assertEqual(info["risk_before"], ref["p90_before"])
        self.assertEqual(info["risk_proposed"], ref["p90_proposed"])
        self.assertGreater(info["risk_before"], study.stress.DUAL_LIMIT)

    def test_repeat_uses_same_command_and_separate_frame(self):
        for policy, n in (("A", 1), ("A_repeat", 2), ("B", 2), ("C", 2), ("D", 2)):
            with self.subTest(policy=policy):
                frames = []
                limit = study.joint.env.LIMIT if policy == "D" else study.stress.DUAL_LIMIT
                with patch.object(study, "decide", return_value=(
                        self.zero, dict(action="within_limit", risk_before=limit))):
                    _, event = study.feedback(self.model, frames, self.zero, policy, 9, 2, np.zeros(36))
                self.assertEqual(len(frames), n)
                self.assertEqual(event["repeat"], n == 2)
                np.testing.assert_array_equal(frames[0], loop.noise(9, 2))
                if n == 2:
                    np.testing.assert_array_equal(frames[1], loop.noise(9, 102))

    def test_log_limits_apply_to_both_signs_and_only_selected_screens(self):
        for sign in (-1, 1):
            self.model["ratio"][0] = np.log1p(sign*.12)
            history = [np.zeros(36)]
            b, info = study.decide(self.model, history, self.zero, "B")
            self.assertEqual(info["action"], "within_limit")
            np.testing.assert_array_equal(b, self.zero)
            c, info = study.decide(self.model, history, self.zero, "C")
            self.assertEqual(info["action"], "apply")
            self.assertAlmostEqual(info["predicted_width_pct"], 100*study.GUARD, places=6)
            self.assertLess(sign*c[0], 0.)
            self.assertLessEqual(max(abs(c)), loop.STEP)

    def test_strict_qt_priority_and_infeasible_hold(self):
        self.model["W"][:] = 0.
        frame = np.zeros(36)
        frame[0] = .19
        step, info = study.decide(self.model, [frame], self.zero, "D")
        error, _ = loop.estimate(self.model, [frame], self.zero)
        self.assertEqual(info["action"], "apply")
        self.assertAlmostEqual(1+(error[0]+10*step[0])**2, study.QT_TARGET, places=6)
        self.model["ratio"][0] = np.log1p(.15)
        step, info = study.decide(self.model, [frame], self.zero, "C")
        self.assertEqual(info["action"], "solver_hold")
        np.testing.assert_array_equal(step, self.zero)

    def test_rescoring_keeps_other_limits_and_includes_boundary(self):
        rows = [dict(strategy="B", family="combined", both_pass=dual, envelope_and_loss_ok=ok,
                     width_pct=width) for dual, ok, width in
                ((True, True, 10.), (True, True, 10.5), (False, True, 2.), (True, False, 3.))]
        result = {r["width_limit_pct"]: r["passed"] for r in study.sensitivity(rows) if r["strategy"] == "B"}
        self.assertEqual((result[9.5], result[10.], result[11.]), (0, 1, 2))
