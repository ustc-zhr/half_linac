"""Tests for the isolated C3 stress study. No PV or GUI access."""
from unittest import TestCase

import numpy as np

from scripts import validate_matching_c3 as study


class C3Tests(TestCase):
    def test_only_qe02_changes_and_units_are_permille(self):
        nominal = np.array(study.C3)
        for offset, cfg in study.settings().items():
            expected = nominal.copy()
            expected[1] *= 1+int(offset)/1000
            np.testing.assert_allclose(cfg["k1"], expected)
        self.assertEqual(study.settings()["0"]["k1"], study.C3)

    def test_every_joint_box_has_all_corners(self):
        for label, bounds in study.BOUNDS.items():
            for half in study.JOINT_APERTURES:
                group = [r for r in study.scenarios().values() if r["kind"] == label and r["half_mm"] == half]
                triples = {(r["k_permille"], r["shift_px"], r["scale_permille"]) for r in group}
                self.assertEqual(len(triples), 8)
                for t in triples:
                    self.assertEqual(tuple(abs(x) for x in t), bounds)

    def test_aperture_keeps_incident_normalization_and_includes_boundary(self):
        cal = study.stitch.camera()
        cal.response[0] = {"delta": (np.arange(cal.width)-cal.axis)*.00005}
        xy = np.zeros((2, 4))
        extent = np.array([.010, .030, .031, .100])
        project = lambda h: study.image_histogram(xy, extent, cal, h, 0.)
        self.assertEqual(project(0).sum(), 1.)
        self.assertEqual(project(30).sum(), .5)
        self.assertEqual(project(5).sum(), 0.)
        np.testing.assert_array_equal(project(100), project(0))

    def test_nominal_exposures_equal_v314_single_frame(self):
        cal = study.stitch.camera()
        cal.response[0] = study.stitch.inverse_response(cal.width, np.array([-3., 671., 1500.]),
                                                       np.array([-.04, 0., .04]))
        xy = np.vstack([np.linspace(-.004, .02, 5000), np.zeros(5000)])
        hist = study.stitch.project(xy, 0, cal, 0.)
        expected = {(m, i): h for m, i, h, _ in study.stitch.variants({0: xy}, (0,), cal, 16)}
        for method, trial, h, _ in study.trial_spectra(hist, cal.response[0]["valid"], "reference", 16):
            np.testing.assert_array_equal(h, expected[method, trial])

    def test_invalid_fit_and_crossing_interval_always_reviewed(self):
        pred = np.array([[1., 1.01, 1.04], [1., 1.01, 1.04]])
        got = study.decisions(pred, np.array([True, False]), .04)
        np.testing.assert_array_equal(got, [[1, 0, -1], [0, 0, 0]])

    def test_consensus_does_not_promote_uncertain_or_flipped_settings(self):
        truth = np.array([[1., 1.04, 1.04, 1., 1.]])
        nominal = np.array([[1, -1, 1, -1, 0]])
        changed = np.array([[0, -1, -1, -1, 1]])
        got = study.consensus([nominal]*8+[changed], truth)
        self.assertEqual(got, dict(confirmed=0, false_pass=0, false_fail=1, review=3,
                                  extra_review=2, any_false_pass=1, any_false_fail=1))
        with self.assertRaises(ValueError):
            study.consensus([nominal]*8, truth)
