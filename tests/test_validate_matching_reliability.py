"""Offline controls for V3.8 simulated measurements and paired feedback."""
from unittest import TestCase
from unittest.mock import patch

import numpy as np

from scripts import validate_matching_reliability as study


class ReliabilityTests(TestCase):
    def test_partitions_preserve_tuples_and_squeezes_preserve_phase_area(self):
        source = np.random.default_rng(103).normal(size=(6, 51))
        variants = dict(study.variants(source))
        combined = np.hstack((variants["half1"], variants["half2"]))
        np.testing.assert_array_equal(combined[:, combined[0].argsort()], source[:, source[0].argsort()])
        for key in ("wide_x", "wide_y"):
            changed = variants[key]
            np.testing.assert_array_equal(changed[4:], source[4:])
            np.testing.assert_allclose(changed.mean(axis=1), source.mean(axis=1))
            for j in (0, 2):
                self.assertAlmostEqual(np.linalg.det(np.cov(source[j:j+2])),
                                       np.linalg.det(np.cov(changed[j:j+2])))

    def test_joint_errors_are_paired_and_do_not_change_the_commands(self):
        cases = list(study.scenarios())
        self.assertEqual(cases, list(study.scenarios()))
        for a, b in zip(cases[::2], cases[1::2]):
            self.assertEqual((a["beam"], a["seed"]), (b["beam"], b["seed"]))
            self.assertTrue(all(0 < abs(x) <= study.ERROR for x in b["offset"].values()))
            commanded = dict.fromkeys(study.NAMES, 1.)
            actual = study.actual(commanded, b)
            self.assertNotEqual(actual, commanded)
            self.assertEqual(study.actual(commanded, a), commanded)

    def test_map_ends_before_scanning_quad_and_preserves_area(self):
        state = dict(usedline=["Q", "D", "R"], lattice=dict(Q=dict(TYPE="QUAD", L=.15),
                     D=dict(TYPE="DRIF", L=1.25), R=dict(TYPE="QUAD", L=.3)))
        for plane in "xy":
            drift = study.transport(state, "Q", "R", {"Q": 0.}, plane)
            np.testing.assert_allclose(drift, [[1., 1.4], [0., 1.]])
            mat = study.transport(state, "Q", "R", {"Q": -1.5}, plane)
            self.assertAlmostEqual(np.linalg.det(mat), 1.)
            self.assertEqual(mat[1, 0] > 0., plane == "x")

    def test_failed_scan_cannot_drive_a_correction(self):
        with patch.object(study.two, "read", return_value={}), \
                patch.object(study, "scan", return_value=(None, None, dict(valid=False))), \
                patch.object(study, "update") as solve:
            settings, info = study.correction(study.Path("."), 0, "image", {}, {},
                                              dict(commands={"QL07": 1.}), 99)
            self.assertFalse(info["valid"])
            self.assertEqual(settings, {"QL07": 1.})
            solve.assert_not_called()

    def test_ql_and_qt_use_separate_fixed_grid_windows(self):
        grid = list(range(15))
        self.assertEqual(grid[study.scan_window(0, 0)], list(range(8, 15)))
        self.assertEqual(grid[study.scan_window(0, 1)], list(range(3, 11)))
        self.assertEqual(grid[study.scan_window(1, 0)], list(range(4, 13)))
        self.assertEqual(study.scan_window(1, 1), study.scan_window(1, 0))

    def test_entrance_control_bypasses_fit_and_uses_commanded_strengths(self):
        beam = np.random.default_rng(10).normal(size=(6, 200))
        state = dict(usedline=list(study.env.QT),
                     lattice={n: dict(TYPE="QUAD", K1=8., L=.15) for n in study.env.QT})
        ref = dict(groups={"D": dict(stations={"QT06": dict(x_design_beta=1., x_design_alpha=0.,
                                                              y_design_beta=1., y_design_alpha=0.)})})
        k = dict.fromkeys(study.env.QT, 0.)
        expected = []
        for _, j in study.chain.PLANES:
            t = study.chain.propagate(study.chain.moments(beam[j:j+2]), np.array([[1., .75], [0., 1.]]))
            expected.append((t.beta+t.gamma)/2)
        with patch.object(study.two, "read", return_value=state), \
                patch.object(study.v2, "load_beam", return_value=beam), \
                patch.object(study.chain, "reconstruct_beam_matrix") as fit:
            actual = study.source_control(study.Path("."), 1, ref, k)
            fit.assert_not_called()
        np.testing.assert_allclose(actual, expected)

    def test_linear_update_leaves_other_stage_alone_and_uses_bounded_steps(self):
        k = dict.fromkeys(study.NAMES, 1.)
        state = dict(usedline=list(study.env.QL),
                     lattice={n: dict(TYPE="QUAD", L=.15) for n in study.env.QL})
        ref = dict(groups={"D": dict(stations={"QL12": dict(x_design_beta=1., x_design_alpha=0.,
                                                             y_design_beta=1., y_design_alpha=0.)})},
                   original_k1=k)
        values = study.update(0, state, ref, dict(x_beta=1., x_alpha=0., y_beta=1., y_alpha=0.),
                              k, np.array([1., 0., -1., 0.]))
        self.assertTrue(all(.8 <= values[n] <= 1.2 for n in study.env.QL))
        self.assertTrue(all(values[n] == 1. for n in study.env.QT))
