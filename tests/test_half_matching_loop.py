"""Fast offline checks for the HALF QT02/PRF09 closed-loop validation."""
from copy import deepcopy
from pathlib import Path
from types import SimpleNamespace
import tempfile
import unittest
from unittest.mock import patch

from scripts import validate_half_matching_loop as loop
from scripts import validate_windowed_rms as replay


class HalfMatchingLoopTests(unittest.TestCase):
    def test_window_replay_keeps_common_and_quality_selections_separate(self):
        rows = []
        for k in range(-2, 5):
            row = dict(k1=k, design=[1., 2*k, k*k])
            for method in replay.METHODS:
                row[method] = (4 - 2*k + .5*k*k)**.5
                row[method+"_quality"] = {"usable": method != "RMS moments"}
            rows.append(row)
        rows[0]["Windowed RMS ±6σ"] = None
        rows[0]["Windowed RMS ±6σ_quality"]["usable"] = False
        report = replay.compare(rows, 2200)
        self.assertEqual(report["common"], 6)
        self.assertAlmostEqual(report["fits"]["RMS moments"]["epsilon_mm_mrad"], 1.)
        self.assertEqual(report["quality_fits"]["RMS moments"]["status"], "insufficient_points")
        self.assertEqual(report["quality_fits"]["Windowed RMS ±4σ"]["used"], 7)
        self.assertFalse(rows[1]["RMS moments_quality"]["usable"])

    def test_fit_uses_only_qualified_image_points_and_keeps_particle_control_separate(self):
        # Covariance [[4, -1], [-1, 0.5]] in mm/mrad gives beta=4, alpha=1.
        rows = []
        for k in range(-2, 5):
            width = (4 - 2*k + .5*k*k)**.5
            rows.append(dict(k1=k, design=[1., 2*k, k*k], particle=2*width,
                             rms=width if k != 1 else 100, rms_quality={"usable": k != 1}))
        fit = loop.fit_scan(rows, "rms", 2200)
        self.assertEqual((fit["status"], fit["beta"], fit["alpha"]), ("valid", 4., 1.))
        self.assertTrue(fit["bracketed"])
        self.assertNotIn(1, fit["selected_k1"])
        self.assertAlmostEqual(fit["determinant"], 1.)
        control = loop.fit_scan(rows, "particle", 2200)
        self.assertIn(1, control["selected_k1"])
        self.assertAlmostEqual(control["determinant"], 16.)
        self.assertEqual(loop.fit_scan(rows[:5], "rms", 2200)["status"], "insufficient_points")

    def test_out_of_range_minimum_does_not_reach_matching(self):
        rows = [dict(k1=k, design=[1., 2*k, k*k], particle=(4 - 2*k + .5*k*k)**.5)
                for k in range(3, 10)]
        fit = loop.fit_scan(rows, "particle", 2200)
        self.assertEqual(fit["status"], "valid")
        self.assertFalse(fit["bracketed"])
        with tempfile.TemporaryDirectory() as tmp, patch.object(loop, "combine_measurements") as combine:
            (Path(tmp)/"x").mkdir()
            with self.assertRaisesRegex(ValueError, "outside scan"):
                loop.reconstruct(None, Path(tmp), {"x": {"fits": {"particle": fit}}}, "particle")
            combine.assert_not_called()

    def test_half_step_preserves_a_and_validates_suggestion(self):
        baseline = {q: {"K1": 1.} for q in loop.MAGNETS}
        baseline["QL27"] = {"K1": -.58}
        original = deepcopy(baseline)
        limits = {q: loop.MagnetLimit(-2., 2., .5) for q in loop.MAGNETS}
        result = SimpleNamespace(status="model_target_met",
                                 magnets={q: dict(current=1., suggested=1.4) for q in loop.MAGNETS})
        after = loop.execute(baseline, result, limits, .5)
        self.assertEqual(baseline, original)
        self.assertEqual(after["QL27"]["K1"], -.58)
        self.assertTrue(all(after[q]["K1"] == 1.2 for q in loop.MAGNETS))
        with self.assertRaisesRegex(ValueError, "inconsistent"):
            loop.execute(after, result, limits, 1.)
        result.magnets["QT03"]["suggested"] = 1.6
        with self.assertRaisesRegex(ValueError, "limit"):
            loop.execute(baseline, result, limits, 1.)
        result.status = "no_usable_suggestion"
        with self.assertRaisesRegex(ValueError, "No usable"):
            loop.execute(baseline, result, limits, 1.)
