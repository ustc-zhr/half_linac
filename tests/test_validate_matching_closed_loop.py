"""Offline V3.25 screen inference, bounded commands and paired accounting."""
from collections import Counter
from unittest import TestCase

import numpy as np

from scripts import validate_matching_closed_loop as loop


class ClosedLoopTests(TestCase):
    def setUp(self):
        self.model = dict(H=np.eye(36, 16), R=np.eye(8, 16), J=np.eye(8, 6)*10,
                          error=np.zeros(8))
        self.zero = np.zeros(6)

    def test_calibration_excludes_validation_and_uses_identical_physical_bias(self):
        ref = loop.two.read(loop.stress.REFERENCE)
        meta = dict(model=ref["model"], groups=ref["groups"], design=list(ref["targets"].values()))
        settings = loop.stress.settings(meta)
        cases = list(loop.scenarios())
        self.assertEqual(Counter(c["family"] for c in cases),
                         dict(nominal=1, combined=12, transfer=2, fresh=12))
        jobs = list(loop.initial_jobs(meta))
        self.assertEqual(len(jobs), 86)
        self.assertEqual(len(set((c["name"], s) for c, s, k in jobs)), len(jobs))
        self.assertEqual({c["name"] for c, s, k in jobs if s == "joint"}-
                         {c["name"] for c in cases},
                         {f"{p}_{sign}" for p in loop.FACTORS for sign in ("minus", "plus")})
        for c, s, k in jobs:
            np.testing.assert_array_equal(k, settings[s]+c["dk"])
        self.assertEqual(cases, list(loop.scenarios()))

    def test_screen_units_and_exclusion_of_hidden_coordinates(self):
        sig = np.zeros((3, 6, 6))
        sig[1] = np.diag([4.e-6, 9., 9.e-6, 8., 7., 6.])
        z = dict(sig=sig, orbit=np.array([[0., .005, 0.], [0., -.004, 0.]]))
        np.testing.assert_allclose(loop.observe(z, [1]), [np.log(2), np.log(3), 5., -4.])
        with self.assertRaises(ValueError):
            loop.observe(z, [0])

    def test_paired_noise_and_bias_floor(self):
        np.testing.assert_array_equal(loop.noise(5, 2), loop.noise(5, 2))
        self.assertFalse(np.array_equal(loop.noise(5, 1), loop.noise(5, 2)))
        history = [np.ones(36)*.01]
        e1, p1 = loop.estimate(self.model, history, self.zero)
        e2, p2 = loop.estimate(self.model, history*3, self.zero)
        self.assertLess(p2[0, 0], p1[0, 0])
        self.assertAlmostEqual(p2[0, 0], 1/(3+1/(.002**2+.005**2/3)))
        shift = self.zero+.001
        shifted, _ = loop.estimate(self.model, history*3, shift)
        np.testing.assert_allclose(shifted-e2, self.model["J"]@shift)
        self.assertTrue(np.all(e1 > 0))

    def test_stop_rule_and_step_bounds(self):
        zero_frame = np.zeros(36)
        step, event = loop.decide(self.model, [zero_frame], self.zero, True)
        self.assertEqual(event["action"], "within_limit")
        np.testing.assert_array_equal(step, self.zero)
        frame = zero_frame.copy()
        frame[7] = .5  # outside the adjustable span
        _, event = loop.decide(self.model, [frame], self.zero, True)
        self.assertEqual(event["action"], "small_gain")
        frame[7], frame[0] = 0, -.5
        plain, _ = loop.decide(self.model, [zero_frame, frame], self.zero, False)
        robust, event = loop.decide(self.model, [frame], self.zero, True)
        self.assertEqual(event["action"], "apply")
        np.testing.assert_array_equal(plain, robust)
        self.assertAlmostEqual(plain[0], loop.STEP)
        offset = self.zero.copy()
        offset[0] = loop.TOTAL-.001
        step, _ = loop.decide(self.model, [frame], offset, False)
        self.assertAlmostEqual(offset[0]+step[0], loop.TOTAL)

    def test_matched_gains_and_losses(self):
        rows = [dict(case=str(i), family=f, strategy=s, steps=int(s == "B"), qt_pass=False,
                     both_pass=ok, joint_pass=False, worst_bmag=1.01 if ok else 1.03, width_pct=11.)
                for i, f in enumerate(("combined", "fresh")) for s, ok in (("A", i == 0), ("B", i == 1))]
        result = next(r for r in loop.aggregate(rows) if r["strategy"] == "B" and r["family"] == "mixed")
        self.assertEqual([result[k] for k in ("n", "both_pass", "joint_pass", "gained", "lost")],
                         [2, 1, 0, 1, 1])

    def test_replay_rejects_an_incomplete_or_unpaired_history(self):
        from unittest.mock import patch

        case = dict(group="D", name="test", family="combined", dk=self.zero.tolist())
        settings = dict(qt=self.zero, joint=self.zero)
        trial = dict(k=self.zero, bmag=np.ones(4))
        trace = [dict(case="test", branch="C", iteration=i, action="apply", label=f"C{i}",
                      **dict(zip(loop.joint.QT, self.zero))) for i in range(1, 4)]
        hold = dict(trace[0], branch="D", action="within_limit", label="joint")
        with patch.object(loop.joint, "evaluate", return_value=trial), patch.object(
                loop, "score", side_effect=lambda m, c, s, t, b, n: (s, n)):
            scores, log = loop.replay(None, {}, case, [*trace, hold], settings)
            self.assertEqual(scores, [("A", 0), ("B", 1), ("C2", 2), ("C", 3), ("D", 0)])
            self.assertEqual(log[-1]["true_after"], log[-1]["true_before"])
            with self.assertRaises(ValueError):
                loop.replay(None, {}, case, [*trace[:2], hold], settings)
            with self.assertRaises(ValueError):
                loop.replay(None, {}, case, [*trace, hold, hold], settings)
            with self.assertRaises(AssertionError):
                loop.replay(None, {}, case, [*trace, dict(hold, QT01=.001)], settings)
