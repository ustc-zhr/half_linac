"""V3.27 offline tests of frozen settings and reference-dependent diagnostics."""
from unittest import TestCase

import numpy as np

from scripts import validate_matching_criteria as audit


class CriteriaTests(TestCase):
    def test_frozen_archive_pairs_and_actual_k1(self):
        data = audit.two.read(audit.stress.REFERENCE)
        meta = dict(model=data["model"], groups=data["groups"], design=list(data["targets"].values()))
        cases, rows = audit.archived()
        self.assertEqual((len(cases), len(rows)), (24, 120))
        jobs = list(audit.frozen_jobs(meta))
        mapped = {c["name"]+"_"+label: k for c, label, k in jobs}
        self.assertEqual(len(mapped), len(jobs))
        fixed = audit.stress.settings(meta)
        for c in cases.values():
            np.testing.assert_array_equal(mapped[c["name"]+"_qt"], fixed["qt"]+c["dk"])
        for r in rows.values():
            np.testing.assert_array_equal(mapped[r["trial"]], audit.settings(r))
        self.assertEqual(len(list(audit.controls())), 48)

    def test_linear_reference_combines_emittance_and_dispersion_in_quadrature(self):
        cov = np.diag([1.e-6, 1.e-6, 4.e-6, 4.e-6, 0., 4.e-6])
        profile = [dict(beta_x_m=9., beta_y_m=4., dx_m=2., dy_m=0.)]
        np.testing.assert_allclose(audit.linear_widths(profile, cov), [[5.], [4.]])
        profile[0]["dx_m"] = -2.
        np.testing.assert_allclose(audit.linear_widths(profile, cov), [[5.], [4.]])

    def test_radial_bound_includes_cross_plane_covariance_and_centroid(self):
        sig = np.zeros((2, 6, 6))
        sig[:, 0, 0] = sig[:, 2, 2] = 1.e-6
        sig[0, 0, 2] = sig[0, 2, 0] = .5e-6
        z = dict(sig=sig, orbit=np.array([[.003, 0.], [.004, 0.]]), lost=np.array([1, 0]))
        np.testing.assert_allclose(audit.radial_bound(z), [5+3*np.sqrt(1.5), 3])
        np.testing.assert_allclose(audit.envelope(z)["peak"], [6, 7])
        self.assertEqual(audit.envelope(z)["lost"], 1)
        sig[1, 0, 0] = -1
        with self.assertRaises(ValueError):
            audit.radial_bound(z)

    def test_bmag_is_unaffected_by_emittance_scale(self):
        sig = np.diag([4., .25, 4., 1.])
        target = dict(beta_x_m=4., alpha_x=0., beta_y_m=2., alpha_y=0.)
        np.testing.assert_allclose(audit.bmag(sig, target), [1., 1.])
        sig[:2, :2] *= 2.
        np.testing.assert_allclose(audit.bmag(sig, target), [1., 1.])

    def test_only_reference_changes_when_rescoring(self):
        base = dict(design_pct=30., nominal_pct=10., qt_pct=12., both_pass=True,
                    margin_mm=5., transmission_pct=98., lost=20, envelope_and_loss_ok=True)
        rows = [dict(base, strategy=p, **change) for p in audit.previous.POLICIES
                for change in ({}, {"both_pass": False}, {"envelope_and_loss_ok": False})]
        a, b, c = audit.aggregate(rows)[:3]
        self.assertEqual([r["combined"] for r in (a, b, c)], [0, 1, 0])
        self.assertEqual([r["width_pass"] for r in (a, b, c)], [0, 3, 0])
        for r in (a, b, c):
            self.assertEqual((r["margin_min_mm"], r["median_lost"]), (5., 20.))

    def test_stage_statistics_pair_particles_within_each_case(self):
        rows = [dict(strategy=p, plane=q, all_qt=a, kept_qt=b, mono=b, no_rad=b, full=b)
                for p in audit.CONTROLS for q in ("x", "y")
                for a, b in [(1., 1.02), (1.02, 1.03), (1.05, 1.01)]]
        first, kept, mono = audit.stage_summary(rows)[:3]
        self.assertEqual(first["increased"], 0)
        self.assertEqual((kept["increased"], kept["above_limit"]), (2, 1))
        self.assertAlmostEqual(kept["median_change"], .01)
        self.assertAlmostEqual(mono["max_absolute_change"], 0.)
