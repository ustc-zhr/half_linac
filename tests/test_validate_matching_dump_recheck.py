"""Offline tests for candidate selection at a fixed PRFD image budget."""
import unittest
from unittest.mock import patch

import numpy as np

from scripts import validate_matching_dump_recheck as study


class DumpRecheckTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.designs = study.two.read(study.loop.CALIBRATION)["designs"]

    def test_frame_and_supply_budgets(self):
        for method, counts in (
            ("QDU02_4", [(64, 16, 0, 48), (96, 24, 0, 72), (88, 19, 0, 57), (96, 20, 0, 60)]),
            ("joint_3", [(48, 16, 32, 32), (96, 32, 64, 64), (84, 19, 38, 38), (96, 20, 40, 40)]),
        ):
            for strategy, expected in zip(("prefix", "long", "repeat", "confirm"), counts):
                result = study.schedule(self.designs[method]["optics"], strategy)
                self.assertEqual(tuple(result[k] for k in ("image_cap", "qt_visits", "qdu01_changes",
                                                           "qdu02_changes")), expected)

    def test_explicit_budget_preserves_adaptive_prefix(self):
        current = dict.fromkeys(study.loop.QT, 0.)
        center = dict.fromkeys(current, .03)
        bounds = dict.fromkeys(current, (-1., 1.))

        def search(n):
            return study.loop.search(current, center, bounds, 211, lambda k: [1+sum(v*v for v in k.values()), 1.],
                                     budget=n)[0]

        self.assertEqual(search(16), search(24)[:16])

    def test_prefix_and_quality_order_do_not_use_actual_bmag(self):
        rows = [dict(score=1.001+i*.001, actual=1.03, violations=["X peak RMS"] if i < 3 else [],
                     stage=dict(images=[])) for i in range(16)]
        rows[3]["actual"] = 1.002
        rows.append(dict(score=1., actual=1., violations=[]))
        run = dict(arm="noisy_half", seed=211, noise=.01, rows=rows)
        self.assertEqual(study.pools(run), ([0, 1, 2], [16, 0, 1]))
        self.assertEqual(study.audit_indices(run), {0, 1, 2, 3, 4, 5, 16})
        flags = {i: not rows[i]["violations"] for i in study.audit_indices(run)}
        scores = np.array([[1., 1.001, 1.002]])
        with patch.object(study, "remeasure", return_value=(scores, scores)):
            results = study.evaluate(run, flags, self.designs["QDU02_4"])
        by_key = {(r["strategy"], r["gate"]): r for r in results}
        self.assertEqual(len(by_key), 12)
        for strategy in ("prefix", "repeat", "confirm"):
            self.assertEqual(by_key[strategy, "raw"]["wrong"], 1.)
            self.assertEqual(by_key[strategy, "screened"]["hold"], 1.)
            self.assertEqual(by_key[strategy, "before"]["passed"], 1.)
        self.assertEqual(by_key["long", "screened"]["passed"], 1.)

    def test_remeasurement_uses_only_clean_widths_and_fresh_errors(self):
        design = self.designs["QDU02_4"]
        widths = [[.1, .99], [.14, .89], [.63, .7], [.08, .92]]
        images = [dict(k=a, qdu02=b, image=w) for (a, b), w in zip(design["optics"], widths)]
        control = study.remeasure([images]*3, design, 2, 0., 2, draws=6)
        np.testing.assert_allclose(control, max(study.joint.score_images(images, design)))
        draws = study.remeasure([images]*3, design, 2, .01, 2, draws=6)
        self.assertEqual(draws.shape, (2, 6, 3))
        self.assertFalse(np.array_equal(draws[0], draws[1]))
        with self.assertRaises(ValueError):
            study.remeasure([images]*2, design, 2, .01, 2)

    def test_confirmation_never_switches_to_a_runner_up(self):
        scores = np.array([[1., 1.002, 1.003]]*3)
        confirm = np.array([[1., 1.013, 1.], [1., study.LIMIT, 1.], [1., np.nan, 1.]])
        selected = study.recommend(scores, [False, True, True], confirm)
        np.testing.assert_array_equal(selected, [-1, 1, -1])
        result = study.outcomes(selected, [1., 1.011, 1.], [False, True, True])
        self.assertEqual(result["passed"], 0.)
        self.assertAlmostEqual(result["hold"], 2/3)
        self.assertAlmostEqual(result["wrong"], 1/3)
        with self.assertRaises(ValueError):
            study.recommend([np.nan, 1., 1.], [True]*3)

    def test_paired_comparison_requires_distinct_matching_seeds(self):
        a = [dict(seed=1, passed=1.), dict(seed=2, passed=.5)]
        b = [dict(seed=2, passed=.25), dict(seed=1, passed=.75)]
        self.assertEqual(study.paired_change(a, b, "passed"), dict(mean=.25, interval=[.25, .25]))
        for invalid in (b[:1], b+b):
            with self.assertRaises(ValueError):
                study.paired_change(a, invalid, "passed")
