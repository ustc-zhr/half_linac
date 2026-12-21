"""Offline V3.5 scoring and reachability checks. No Elegant or machine access."""
import math
from unittest import TestCase
from unittest.mock import patch

import numpy as np

from scripts import validate_matching_pareto as study


def point(name, bx, by, emit, lost, peak=1.):
    return dict(id=name, x_bmag=bx, y_bmag=by, M=max(bx, by), E=emit, lost=lost,
                P=peak, x_norm_um=50*emit, y_norm_um=25.)


class ParetoTests(TestCase):
    def setUp(self):
        self.info = dict(initial=dict(lost=69, x=dict(bmag=1.22, norm_um=50., peak_mm=2.),
                                      y=dict(bmag=1.07, norm_um=25., peak_mm=1.)),
                         target_twiss=dict(x=dict(beta=50., alpha=-2.), y=dict(beta=11., alpha=.4)))

    def test_residual_objectives_match_twiss_and_plane_ratios(self):
        row = dict(x_alpha=-1.2, x_beta=26., y_alpha=.1, y_beta=9., x_norm_um=48.,
                   y_norm_um=26., x_peak_mm=2.1, y_peak_mm=.9, lost=31)
        expected = []
        for p in study.PLANES:
            t = study.fb.match.Twiss
            expected.append(study.fb.match.mismatch(t(row[p+"_beta"], row[p+"_alpha"], 1.),
                                                     t(**self.info["target_twiss"][p], emittance=1.)))
            row[p+"_bmag"] = expected[-1]
        study.metrics(row, self.info["initial"])
        self.assertEqual((row["E"], row["P"]), (1.04, 1.05))
        scores = study.objectives(study.outputs(row, self.info))
        np.testing.assert_allclose(scores[:2], expected)
        np.testing.assert_allclose(np.exp(scores[2:]), [.96, 1.04, 1.05, .9, 32])

    def test_dominance_keeps_equal_scores_and_recomputes_after_filter(self):
        a = point("a", 1.01, 1., 1., 30, 1.06)
        b = point("b", 1.01, 1., 1., 40)
        c = point("c", 1.02, 1., 1., 20)
        d = dict(c, id="d")
        self.assertEqual(study.frontier([a, b, c, d]), [a, c, d])
        self.assertEqual(study.frontier([b, c, d]), [b, c, d])
        self.assertEqual(study.frontier([]), [])
        with self.assertRaises(ValueError):
            study.frontier([dict(a, E=math.nan)])

    def test_separate_minima_and_inclusive_joint_gate(self):
        rows = [point("loss", 1.01, 1., 1.2, 60), point("emit", 1., 1.01, 1., 80),
                point("joint", 1.01, 1.01, 1.05, 69, 1.05), point("raw", 1.01, 1., 1., 10, 1.06)]
        table = {(r["peak_cap"], r["bmag_cap"]): r for r in study.scan_limits(rows, self.info)}
        self.assertIsNone(table[1.05, 1.005]["min_E"])
        group = table[1.05, 1.01]
        self.assertEqual((group["lost_id"], group["E_id"], group["joint_count"]), ("loss", "emit", 1))
        self.assertEqual(table[None, 1.01]["lost_id"], "raw")
        self.assertEqual(table[None, 1.01]["joint_count"], 1)

    def test_minimax_is_distinct_from_improving_both_planes(self):
        rows = [point("quality", 1.12, 1.11, 1.05, 69), point("strict", 1.14, 1.13, 1., 45),
                point("both", 1.16, 1.06, 1.04, 61)]
        selected = study.choices(rows, self.info)
        for name, row in zip(("quality", "strict", "both_improve"), rows):
            self.assertIs(selected[name], row)

    def test_response_uses_actual_interval_at_magnet_limit(self):
        def observation(k):
            row = dict(zip(study.NAMES, k))
            for i, p in enumerate(study.PLANES):
                t = self.info["target_twiss"][p]
                ratio = math.exp(k[2*i])
                row[p+"_beta"] = t["beta"]*ratio
                row[p+"_alpha"] = t["alpha"]*ratio+k[2*i+1]
            return dict(row, id="sample", lost=0)

        centers = dict(seed=observation(np.zeros(6)))
        lo = np.array([0., -1., -1., -1., -1., -1.])
        with patch.object(study, "bounds", return_value=(lo, np.ones(6))):
            rows = [observation(k) for _, k in study.probes(centers, self.info)]
            result = study.responses(rows, centers, self.info)["seed"]
        for item in result["differences"]:
            np.testing.assert_allclose(item["jacobian"], np.eye(4, 6), atol=1e-12)
            self.assertEqual(item["rank"], 4)
        self.assertLess(result["relative_change"], 1.e-12)
