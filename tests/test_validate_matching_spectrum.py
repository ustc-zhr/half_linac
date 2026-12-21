"""V3.13 marginal spectra, effective counts and offline ENY geometry."""
from unittest import TestCase

import numpy as np

from scripts import validate_matching_spectrum as study


class SpectrumTests(TestCase):
    def test_bin_weights_match_explicit_particles_in_both_models(self):
        lattice = dict(QT02=dict(TYPE="QUAD", L=.15, K1=1.3))
        for i, screen in enumerate(study.scan.SCREENS):
            lattice["Drift"+str(i)] = dict(TYPE="DRIF", L=.55 if i == 0 else 5.5)
            lattice[screen] = dict(TYPE="WATCH")
        lattice.update(PRF09=dict(TYPE="WATCH"), QT06=dict(TYPE="QUAD", L=.3, K1=-2.))
        state = dict(usedline=["C", *lattice], lattice=lattice)
        x = np.array([-.032, -.004, 0., .0008])
        counts = np.array([1, 3, 5, 18])
        delta = np.repeat(x, counts)
        delta -= delta.mean()
        d, w = study.normalized(x, counts)
        explicit = study.scan.coefficients(state, study.study.GRID, delta)
        weighted = study.scan.coefficients(state, study.study.GRID, d, w*23.)
        for a, b in zip(explicit, weighted):
            np.testing.assert_allclose(a, b, atol=1.e-12)
        np.testing.assert_allclose(study.order.exit_forms(state, delta),
                                   study.order.exit_forms(state, d, w), atol=1.e-12)

    def test_weights_reject_invalid_and_collapsed_distributions(self):
        delta = np.array([-.01, .01])
        for weights in ([0., 0.], [1., -1.], [1.], [np.nan, 1.], [0., 1.]):
            with self.assertRaises(ValueError):
                study.scan.spectrum_weights(delta, weights)
        with self.assertRaises(ValueError):
            study.normalized(delta, np.array([1., 0.]))

    def test_cut_reproduces_previous_window_and_known_mean(self):
        delta = np.array([-.0352, -.008, -.00716, -.00704, .0002, .00134, .008, .009])
        centers, values = study.histogram(delta, .008)
        d, w = study.normalized(centers, values)
        previous = study.scan.spectrum(delta, "binned")
        self.assertEqual(values.sum(), 6)
        self.assertEqual(len(values), 32)
        self.assertAlmostEqual(w@d, 0.)
        self.assertAlmostEqual(np.sqrt(w@d**2), previous.std())

    def test_intensity_floor_and_noise_do_not_mutate_original(self):
        delta = np.r_[np.full(1000, .0001), np.full(9, -.0112), -.0411]
        before = delta.copy()
        def samples():
            return {(name, rep): y for name, rep, _, y in study.variants(delta, 22)}
        first, second = samples(), samples()
        self.assertEqual(first["range_100", 0].sum(), 1000)
        self.assertEqual(first["range_1000", 0].sum(), 1010)
        for (name, rep), values in first.items():
            np.testing.assert_array_equal(values, second[name, rep])
            self.assertTrue(np.all(values >= 0))
            if name.startswith("counts_"):
                self.assertEqual(values.sum(), int(name.split("_")[-1]))
        np.testing.assert_array_equal(before, delta)

    def test_projection_direction_and_ideal_fields_count_overlap_once(self):
        geom = study.geometry()
        x = np.r_[np.zeros(100), .01, .04, .09, .15]
        cases = {name: (values, counts) for name, _, values, counts in
                 study.camera_variants(np.array([x, x*0]), "H", geom)}
        self.assertEqual(cases["H_frame"][1].sum(), 101)
        self.assertEqual(cases["H_span2"][1].sum(), 102)
        self.assertEqual(cases["H_span3"][1].sum(), 103)
        self.assertEqual(cases["H_unbounded"][1].sum(), 104)
        self.assertLess(cases["H_span3"][0].min(), -.04)

    def test_site_full_frame_and_roi_use_different_left_edges(self):
        frames = study.site_frames(None)
        self.assertEqual(len(frames), 3)
        for frame in frames:
            self.assertGreater(frame["saturated"], 0)
            self.assertLess(frame["low_full_pct"], frame["low_roi_pct"])
            self.assertAlmostEqual(frame["low_full_pct"], -frame["peak_px"]*.0439/2167*100)

    def test_unusable_fit_is_reviewed_even_for_a_predicted_pass(self):
        truth = np.array([[1.012, 1.001], [1.001, 1.001]])
        pred = np.array([[1., 1.04], [1., 1.]])
        result = study.counts(pred, truth, np.array([True, False]), .01)
        self.assertEqual(result, dict(confirmed=0, false_pass=1, false_fail=1, review=2))
