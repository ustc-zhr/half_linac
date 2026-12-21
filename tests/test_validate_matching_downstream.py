"""V3.21. Paired downstream comparisons at fixed horizontal mismatch."""
from unittest import TestCase

import numpy as np

from scripts import validate_matching_downstream as downstream


class DownstreamTests(TestCase):
    def test_unit_determinant_trace_and_direction(self):
        for b in downstream.GOALS:
            for angle in downstream.PHASES:
                transform = downstream.squeeze(b, angle)
                cov = transform@transform.T
                self.assertAlmostEqual(np.linalg.det(transform), 1)
                self.assertAlmostEqual(np.trace(cov)/2, b)
                self.assertAlmostEqual(cov[0, 1], np.sqrt(b*b-1)*np.sin(np.deg2rad(angle)))
                self.assertAlmostEqual(cov[0, 0], b+np.sqrt(b*b-1)*np.cos(np.deg2rad(angle)))
        for bad in (.999, np.nan, np.inf):
            with self.assertRaises(ValueError):
                downstream.squeeze(bad, 0)

    def test_projected_match_preserves_orbit_emittance_and_longitudinal_coordinates(self):
        beam = np.random.default_rng(321).normal(size=(6, 400))
        beam[:4] = (beam[:4]+1)*1.e-3
        beam[5] += 4300
        target = dict(x_design_beta=19., x_design_alpha=10., y_design_beta=41., y_design_alpha=3.)
        ref = downstream.matched(beam, target)
        changed = downstream.vary(ref, downstream.normalizer(19., 10.), 1.02, 90)
        m = downstream.moments(np.cov(changed, bias=True)[None], 4300.)
        design = dict(beta_x_m=19., alpha_x=10., beta_y_m=41., alpha_y=3.)
        downstream.check_input(m, design, 1.02)
        with self.assertRaises(AssertionError):
            downstream.check_input(m, design, 1.01)
        np.testing.assert_allclose(changed.mean(axis=1), beam.mean(axis=1))
        np.testing.assert_array_equal(ref[4:], beam[4:])
        np.testing.assert_array_equal(changed[2:], ref[2:])
        for p, j in downstream.PLANES:
            u = ref[j:j+2]
            cov = np.cov(u, bias=True)
            emit = np.sqrt(np.linalg.det(cov))
            self.assertAlmostEqual(cov[0, 0]/emit, target[p+"_design_beta"])
            self.assertAlmostEqual(-cov[0, 1]/emit, target[p+"_design_alpha"])
            for other in (beam, changed):
                self.assertAlmostEqual(np.linalg.det(np.cov(other[j:j+2], bias=True))/emit**2, 1)

    def test_moment_units_and_plane_order(self):
        sig = np.diag([4., 1., 9., 1., 0., 0.])[None]*1.e-6
        result = downstream.moments(sig, np.array([3.]))
        self.assertAlmostEqual(result["rms_y_mm"][0], 3)
        self.assertAlmostEqual(result["emit_x_um"][0], 6)
        self.assertAlmostEqual(result["beta_y_m"][0], 3)
        with self.assertRaises(ValueError):
            downstream.moments(np.zeros_like(sig), np.array([3.]))

    def test_linear_rms_bound_saturates(self):
        for tolerance in (0., .05, .1, .15):
            b = downstream.ideal_limit(tolerance)
            self.assertAlmostEqual(downstream.squeeze(b, 0)[0, 0], 1+tolerance)
            self.assertGreaterEqual(downstream.squeeze(b, 180)[0, 0], 1-tolerance)
        self.assertLess(downstream.ideal_limit(.1), 1.02)

    def test_controls_keep_matched_input_and_lattice_intact(self):
        state = dict(usedline=["B", "D"], control=dict(run_setup=dict(p_central=5)),
                     lattice=dict(B=dict(TYPE="CSRCSBEND", CSR="1", SYNCH_RAD="1", ISR="1"),
                                  D=dict(TYPE="CSRDRIFT", L=3.)))
        beam = np.arange(24.).reshape(6, 4)
        for mode in downstream.CONTROLS:
            u, variant = downstream.control_beam(beam, state, mode)
            if "centered" in mode:
                np.testing.assert_allclose(u[:4].mean(axis=1), 0)
            else:
                np.testing.assert_array_equal(u[:4], beam[:4])
            np.testing.assert_array_equal(u[5], 5 if mode.startswith("mono") else beam[5])
            bend = variant["lattice"]["B"]
            self.assertEqual(bend["CSR"] == "1", mode == "centered")
            self.assertEqual(bend["ISR"] == "1", mode in ("centered", "no_csr"))
            self.assertEqual(variant["lattice"]["D"]["L"], 3.)
        np.testing.assert_array_equal(beam, np.arange(24.).reshape(6, 4))
        self.assertEqual(state["lattice"]["D"]["TYPE"], "CSRDRIFT")
        self.assertEqual(state["lattice"]["B"]["CSR"], "1")

    def test_angular_check_separate_from_grid(self):
        jobs = list(downstream.jobs())
        self.assertEqual(len(set(map(downstream.label, jobs))), 78)
        self.assertEqual(sum(b == 1. for _, b, _ in jobs), 3)
        for goal in downstream.GOALS:
            self.assertEqual(sum(b == goal and p in downstream.PHASES for _, b, p in jobs), 24)
