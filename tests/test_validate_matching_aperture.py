"""V3.22. Offline aperture locations, paired observables and direction ranking."""
from unittest import TestCase

import numpy as np

from scripts import validate_matching_aperture as aperture


class ApertureTests(TestCase):
    def test_design_comparison_is_separate_from_relative_screen_change(self):
        self.assertAlmostEqual(aperture.mismatch(6., .2, 6., .2), 1.)
        self.assertAlmostEqual(aperture.mismatch(3., 0., 6., 0.), 1.25)
        self.assertAlmostEqual(aperture.mismatch(6., -.2, 6., .2), 1.08)

    def test_matched_controls_and_equal_grids(self):
        tasks = list(aperture.jobs())
        self.assertEqual(len(set(tasks)), 240)
        for mode in aperture.RADII:
            subset = [t for m, t in tasks if m == mode]
            self.assertEqual(len(subset), 78 if mode in aperture.GRID_MODES else 3)
            self.assertEqual(sum(t[1] == 1. for t in subset), 3)

    @staticmethod
    def section():
        return dict(usedline=["C", "D", "ES03", "D", "WSEP1"],
                    lattice=dict(C={}, D=dict(L="0.5"), ES03=dict(TYPE="RCOL", X_MAX="0.1"), WSEP1={}))

    def test_stops_at_entry_and_each_finite_element_exit(self):
        state = self.section()
        indices, stops = aperture.insert_stops(state, "r16.5")
        self.assertEqual(stops, {1: 0, 3: 1, 6: 3})
        self.assertEqual([state["usedline"][j] for j in indices], self.section()["usedline"])
        self.assertEqual(state["lattice"]["ES03"], self.section()["lattice"]["ES03"])
        for k in ("X_MAX", "Y_MAX"):
            self.assertAlmostEqual(float(state["lattice"]["TESTAP"][k]), .0165)

    def test_local_stop_just_before_existing_slit(self):
        state = self.section()
        indices, stops = aperture.insert_stops(state, "es03")
        self.assertEqual(stops, {2: 2})
        self.assertEqual(indices[2], 3)
        self.assertEqual(state["usedline"][2:4], ["TESTAP", "ES03"])

    def test_ids_are_one_based_and_may_be_reordered_after_losses(self):
        mask = aperture.survivors([4, 1, 2], 5, 3)
        np.testing.assert_array_equal(mask, [True, True, False, True, False])
        for bad in ([0, 2], [2, 2], [2, 6], [1.5, 4], [2]):
            with self.assertRaises(ValueError):
                aperture.survivors(bad, 5, 2)

    def test_screen_max_and_exit_emit_have_paired_baselines(self):
        refs = [dict(mode="r14", group="D", bmag=1., station=n, particles=200, rms_x_mm=2., rms_y_mm=1.,
                     emit_x_um=30., emit_y_um=20.) for n in (*aperture.SCREENS, aperture.END)]
        changed = [dict(r, bmag=1.02, particles=199) for r in refs]
        changed[2]["rms_x_mm"] = 1.86
        changed[-1].update(emit_x_um=27., rms_x_mm=1.)
        case = {}
        aperture.compare(case, changed, refs)
        self.assertEqual(case["worst_screen_x"], "PRF12")
        self.assertAlmostEqual(case["worst_screen_x_pct"], 7)
        self.assertAlmostEqual(case["joint_pct"], 10)
        self.assertEqual(case["delta_lost"], 1)
        changed[0]["mode"] = "native"
        with self.assertRaises(ValueError):
            aperture.compare({}, changed, refs)

    def test_reversal_count_excludes_baseline_and_supplementary_angle(self):
        rows = [dict(group=g, bmag=b, angle_deg=p, mode=m, joint_pct=sign*i)
                for m, sign in (("native", 1), ("r20", -1))
                for i, (g, b, p) in enumerate(aperture.prior.jobs()) if g == "D"]
        original, flipped = aperture.rank(rows)
        self.assertEqual(original["flips"], 0)
        self.assertEqual(flipped["flips"], 276)
        self.assertEqual(flipped["native_best_rank"], 24)
        self.assertEqual(sum(r["rank"] == "" for r in rows), 4)
        with self.assertRaises(ValueError):
            aperture.rank(rows[2:])

    def test_resampling_uses_same_particle_indices(self):
        x = np.arange(200., dtype=float)
        x[0] = np.nan
        check = aperture.paired_check(x, x*1.1, seed=322, draws=35)
        for k in ("shift_pct", "p05_pct", "p95_pct"):
            self.assertAlmostEqual(check[k], 10.)
