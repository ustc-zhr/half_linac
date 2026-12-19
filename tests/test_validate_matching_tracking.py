"""Offline validation of V3.0 comparisons, without a running machine or Elegant."""
from copy import deepcopy
from types import SimpleNamespace
import unittest

from scripts import validate_matching_tracking as study


class MatchingTrackingTests(unittest.TestCase):
    def test_before_and_after_only_change_selected_strengths(self):
        state = {"lattice": {"q": {"K1": "1.0", "L": .2}, "other": {"K1": 3.}}}
        changes = {"q": {"current": 1., "suggested": 1.25}}
        original = deepcopy(state)
        study.set_strengths(state, changes, "before")
        self.assertEqual(state, original)
        study.set_strengths(state, changes, "after")
        original["lattice"]["q"]["K1"] = "1.25"
        self.assertEqual(state, original)
        with self.assertRaisesRegex(ValueError, "Stale"):
            study.set_strengths(state, changes, "after")

    def test_stale_snapshot_rejected_before_any_change(self):
        state = {"lattice": {"q": {"K1": 1.}, "r": {"K1": 2.}}}
        change = dict(current=1., suggested=3.)
        with self.assertRaisesRegex(ValueError, "Stale"):
            study.set_strengths(state, {"q": change, "r": change}, "after")
        self.assertEqual(state["lattice"]["q"]["K1"], 1.)

    def summary(self, case, plane):
        rows = []
        for i, size in enumerate((1., 3., 1.)):
            row = dict(case=case, stage="after", plane=plane, s_m=i,
                       particles=100-2*i, transmission_pct=100-2*i)
            for key in ("model", "linear6", "tracking"):
                row[key+"_beta"] = 2.
                row[key+"_alpha"] = .3 if key == "tracking" else 0.
                row[key+"_rms_mm"] = size
                row[key+"_norm_um"] = 10.+i if key == "tracking" else 10.
            rows.append(row)
        solution = SimpleNamespace(request=dict(tolerance=.01),
                                   target_twiss={plane: study.match.TwissTarget(2., 0.)},
                                   candidate={plane: [dict(sigma_m=.0035)]})
        return study.summarize(rows, solution)

    def test_equal_sizes_do_not_imply_matched_twiss(self):
        r = self.summary("QT", "x")
        self.assertEqual(r["tracking_vs_model_rms_pct"], 0.)
        self.assertEqual(r["model_bmag"], 1.)
        self.assertAlmostEqual(r["tracking_bmag"], 1.045)
        self.assertFalse(r["tracking_within_tolerance"])
        self.assertAlmostEqual(r["tracking_emit_growth_pct"], 20.)
        self.assertEqual(r["tracking_peak_mm"], 3.)
        self.assertEqual(r["tracking_peak_s_m"], 1.)
        self.assertEqual(r["model_peak_with_quad_interiors_mm"], 3.5)
        self.assertEqual(r["transmission_pct"], 96.)

    def test_dispersive_projection_is_not_scored_as_betatron_twiss(self):
        r = self.summary("ESA", "x")
        self.assertIsNone(r["tracking_bmag"])
        self.assertIsNone(r["linear6_bmag"])
        self.assertIsNone(r["tracking_within_tolerance"])
        self.assertIsNone(r["tracking_vs_model_rms_pct"])
        self.assertEqual(r["model_bmag"], 1.)
        self.assertIsNotNone(self.summary("ESA", "y")["tracking_bmag"])


if __name__ == "__main__":
    unittest.main()
