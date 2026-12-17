from __future__ import annotations

import json
import sys
import unittest
from pathlib import Path

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
PARENT = REPO_ROOT.parent
if str(PARENT) not in sys.path:
    sys.path.insert(0, str(PARENT))

from half_linac.src.shared.beam_diagnostics import (
    GaussianProjectionFit,
    ImageROI,
    analyze_beam_image,
    analyze_raw_beam_image,
    assess_projection_quality,
    fit_beam_image,
)


class BeamImageFitTests(unittest.TestCase):
    def test_windowed_rms_preserves_signed_dark_residuals_and_removes_slope(self):
        y, x = np.mgrid[-70:71, -80:81]
        extent = (-80.5, 80.5, -70.5, 70.5)
        dark = 30. + .02*x - .01*y
        beam = 100.*np.exp(-.5*(((x-2.4)/7)**2 + ((y+1.2)/5)**2))
        noise = np.random.default_rng(2026).normal(0, .7, x.shape)
        frame = dark + beam + .003*x - .004*y + noise
        display, fit = analyze_beam_image(frame, extent=extent, background=dark, method="Windowed RMS ±4σ")
        self.assertTrue(fit.valid, fit.message)
        self.assertLess(fit.cropped_image.min(), 0.)
        np.testing.assert_allclose(display, np.maximum(frame-dark, 0))
        self.assertAlmostEqual(fit.sigx_mm, 7, delta=.12)
        self.assertAlmostEqual(fit.sigy_mm, 5, delta=.12)
        _, full = analyze_beam_image(frame, extent=extent, background=dark, method="RMS moments")
        self.assertGreater(full.sigy_mm, 2*fit.sigy_mm)
        quality = assess_projection_quality(fit.x_projection)
        diag = json.loads(json.dumps(quality, allow_nan=False))["windowed_rms"]
        self.assertEqual(diag["selected"], 4)
        self.assertEqual(diag["widths_mm"]["4"], fit.sigx_mm)
        self.assertEqual(set(diag["widths_mm"]), {"3", "4", "5", "6"})
        self.assertGreater(diag["background_noise"], 0.)
        self.assertLess(diag["background_left"], diag["background_right"])
        with self.assertRaisesRegex(ValueError, "vmin"):
            analyze_beam_image(frame, extent=extent, method="Windowed RMS", fit_vmin=0.)

    def test_windowed_rms_does_not_substitute_a_smaller_window(self):
        y, x = np.mgrid[-50:51, -25:26]
        image = np.exp(-.5*((x/5)**2 + (y/4)**2))
        extent = (-25.5, 25.5, -50.5, 50.5)
        fit = fit_beam_image(image, extent=extent, method="Windowed RMS ±5σ")
        self.assertFalse(fit.valid)
        self.assertTrue(fit.y_projection.valid)
        self.assertIn("ROI", fit.x_projection.error)
        self.assertFalse(assess_projection_quality(fit.x_projection)["usable"])
        diag = fit.x_projection.window_diagnostics
        self.assertEqual(set(diag["widths_mm"]), {"3", "4"})
        self.assertGreaterEqual(diag["background_bins"], 5)
        self.assertTrue(fit_beam_image(image, extent=extent, method="Windowed RMS ±4σ").valid)

    def test_windowed_rms_reports_tail_sensitivity_and_rejects_weak_signal(self):
        axis = np.arange(-100, 101)
        extent = (-100.5, 100.5, -100.5, 100.5)
        profile = np.exp(-.5*(axis/5)**2) + .05*np.exp(-.5*(axis/20)**2)
        image = np.outer(profile, profile)
        fits = [fit_beam_image(image, extent=extent, method=f"Windowed RMS ±{n}σ") for n in range(3, 7)]
        self.assertTrue(all(f.valid for f in fits))
        self.assertTrue(np.all(np.diff([f.sigx_mm for f in fits]) > 0))
        self.assertEqual(list(fits[0].x_projection.window_diagnostics["widths_mm"].values()),
                         [f.sigx_mm for f in fits])
        noise = np.random.default_rng(12).normal(10, 1, image.shape)
        self.assertFalse(fit_beam_image(noise, extent=extent, method="Windowed RMS").valid)

    @staticmethod
    def _projection_with_containment(containment):
        axis = np.linspace(-containment, containment, 401)
        values = np.exp(-(axis**2) / 2.0)
        return GaussianProjectionFit(
            axis=axis,
            projection=values,
            normalized_projection=values,
            fitted_projection=values,
            center=0.0,
            sigma=1.0,
            offset=0.0,
            residual_rms=0.0,
        )

    def test_containment_between_2_8_and_3_sigma_is_usable_with_warning(self):
        quality = assess_projection_quality(self._projection_with_containment(2.9))

        self.assertEqual(quality["status"], "containment_warning")
        self.assertTrue(quality["usable"])

    def test_containment_below_2_8_sigma_is_clipped(self):
        quality = assess_projection_quality(self._projection_with_containment(2.7))

        self.assertEqual(quality["status"], "clipped")
        self.assertFalse(quality["usable"])

    def test_full_frame_preview_applies_background_while_fit_uses_roi(self):
        image = np.full((8, 10), 5.0)
        image[2:6, 2:8] = 20.0
        background = np.full_like(image, 3.0)
        roi = ImageROI(x=2, y=2, width=6, height=4)

        displayed, fit = analyze_raw_beam_image(
            image.ravel(),
            pixel_shape=(10, 8),
            extent=(-5.0, 5.0, -4.0, 4.0),
            background=background,
            roi=roi,
            full_frame_for_roi=True,
            analyzer=lambda frame, **kwargs: analyze_beam_image(
                frame,
                method="RMS moments",
                fit_vmin=10.0,
                **kwargs,
            ),
        )

        expected = np.full_like(image, 2.0)
        expected[2:6, 2:8] = 17.0
        np.testing.assert_array_equal(displayed, expected)
        self.assertEqual(displayed.shape, image.shape)
        self.assertLess(fit.cropped_image.shape[0], image.shape[0])
        self.assertLess(fit.cropped_image.shape[1], image.shape[1])

    def test_fit_vmin_removes_halo_after_background_without_changing_display_image(self):
        axis = np.linspace(-5, 5, 201)
        core = np.exp(-axis**2 / (2 * 0.45**2))
        halo = 0.04 * np.exp(-axis**2 / (2 * 2.0**2))
        image = np.outer(core + halo, core + halo) + 0.1
        background = np.full_like(image, 0.1)
        extent = (-5, 5, -5, 5)
        prepared, full = analyze_beam_image(
            image, extent=extent, background=background, method="RMS moments"
        )
        displayed, core_fit = analyze_beam_image(
            image, extent=extent, background=background,
            method="RMS moments", fit_vmin=0.02,
        )
        np.testing.assert_allclose(displayed, prepared)
        self.assertTrue(core_fit.valid)
        self.assertLess(core_fit.sigx_mm, full.sigx_mm)
        self.assertTrue(np.any(core_fit.cropped_image == 0))

    def test_gaussian_fit_tracks_camera_scale_with_background(self):
        for scale in (0.01, 0.1, 10.0):
            with self.subTest(scale=scale):
                axis = np.linspace(-6, 6, 121) * scale
                xx, yy = np.meshgrid(axis, axis)
                image = 0.2 + np.exp(
                    -((xx - scale) / (0.3 * scale)) ** 2 / 2
                    -((yy + scale) / (0.5 * scale)) ** 2 / 2
                )
                result = fit_beam_image(image, extent=(-6*scale, 6*scale, -6*scale, 6*scale))
                self.assertTrue(result.valid, result.message)
                self.assertAlmostEqual(result.sigx_mm / scale, 0.3, places=4)
                self.assertAlmostEqual(result.sigy_mm / scale, 0.5, places=4)

    def test_gaussian_fit_finds_narrow_peak_in_roi_with_background_dip(self):
        x = np.linspace(-3.0, 3.0, 61)
        y = np.linspace(-9.75, 9.75, 900)
        vertical_beam = np.exp(-0.5 * ((y + 0.35) / 0.085) ** 2)
        vertical_background = 0.4 - 0.15 * np.exp(-0.5 * ((y + 4.5) / 0.8) ** 2)
        horizontal_profile = np.exp(-0.5 * (x / 0.4) ** 2)
        image = np.outer(vertical_beam + vertical_background, horizontal_profile)

        result = fit_beam_image(image, extent=(x[0], x[-1], y[0], y[-1]))

        self.assertTrue(result.valid, result.message)
        self.assertAlmostEqual(result.sigx_mm, 0.4, delta=0.001)
        self.assertAlmostEqual(result.y_projection.center, -0.35, delta=0.001)
        self.assertAlmostEqual(result.sigy_mm, 0.085, delta=0.005)

    def test_gaussian_fit_uses_moments_when_peak_is_at_the_roi_edge(self):
        axis = np.linspace(-1, 1, 101)
        clipped = np.exp(-0.5 * ((axis + 1.1) / 0.35) ** 2)
        full = np.exp(-0.5 * (axis / 0.3) ** 2)

        result = fit_beam_image(np.outer(full, clipped), extent=(-1, 1, -1, 1))

        self.assertTrue(result.valid, result.message)
        self.assertAlmostEqual(result.x_projection.center, -1.1, places=4)
        self.assertAlmostEqual(result.sigx_mm, 0.35, places=4)

    def test_flat_background_is_not_a_valid_beam(self):
        result = fit_beam_image(np.ones((20, 20)), extent=(-1, 1, -1, 1))
        self.assertFalse(result.valid)
        self.assertIn("contrast", result.message)

    def test_fit_beam_image_recovers_gaussian_sigmas(self):
        x = np.linspace(-6.0, 6.0, 121)
        y = np.linspace(-5.0, 5.0, 101)
        xx, yy = np.meshgrid(x, y)
        image = 12.0 * np.exp(-((xx - 0.8) ** 2) / (2 * 1.2**2)) * np.exp(
            -((yy + 0.4) ** 2) / (2 * 1.7**2)
        )

        result = fit_beam_image(image, extent=(-6.0, 6.0, -5.0, 5.0))

        self.assertTrue(result.valid, result.message)
        self.assertAlmostEqual(result.sigx_mm, 1.2, places=2)
        self.assertAlmostEqual(result.sigy_mm, 1.7, places=2)
        self.assertAlmostEqual(result.x_projection.center, 0.8, places=2)
        self.assertAlmostEqual(result.y_projection.center, -0.4, places=2)
        self.assertIsNotNone(result.x_projection.fitted_projection)
        self.assertIsNotNone(result.y_projection.fitted_projection)

    def test_fit_beam_image_reports_low_signal(self):
        image = np.zeros((12, 16))

        result = fit_beam_image(image, extent=(-1.0, 1.0, -1.0, 1.0))

        self.assertFalse(result.valid)
        self.assertEqual(result.status, "low_signal")
        self.assertIsNone(result.sigx_mm)
        self.assertIsNone(result.sigy_mm)

    def test_fit_beam_image_reports_empty_window(self):
        image = np.ones((12, 16))

        result = fit_beam_image(
            image,
            extent=(-1.0, 1.0, -1.0, 1.0),
            xlim=(2.0, 3.0),
            ylim=(2.0, 3.0),
        )

        self.assertFalse(result.valid)
        self.assertEqual(result.status, "empty_window")
        self.assertEqual(result.cropped_image.size, 0)

    def test_rms_moments_recovers_gaussian_sigmas(self):
        x = np.linspace(-8.0, 8.0, 321)
        y = np.linspace(-7.0, 7.0, 281)
        xx, yy = np.meshgrid(x, y)
        image = np.exp(-((xx - 0.6) ** 2) / (2 * 1.1**2)) * np.exp(
            -((yy + 0.3) ** 2) / (2 * 1.6**2)
        )

        result = fit_beam_image(
            image,
            extent=(-8.0, 8.0, -7.0, 7.0),
            method="RMS moments",
        )

        self.assertTrue(result.valid, result.message)
        self.assertEqual(result.method, "RMS moments")
        self.assertAlmostEqual(result.sigx_mm, 1.1, places=2)
        self.assertAlmostEqual(result.sigy_mm, 1.6, places=2)
        self.assertIsNone(result.x_projection.fitted_projection)

    def test_robust_rms_removes_narrow_projection_spikes(self):
        x = np.linspace(-8.0, 8.0, 321)
        y = np.linspace(-7.0, 7.0, 281)
        xx, yy = np.meshgrid(x, y)
        image = np.exp(-((xx - 0.6) ** 2) / (2 * 1.1**2)) * np.exp(
            -((yy + 0.3) ** 2) / (2 * 1.6**2)
        )
        image[12, 18] += 100.0
        image[-15, -21] += 80.0

        ordinary = fit_beam_image(
            image,
            extent=(-8.0, 8.0, -7.0, 7.0),
            method="RMS moments",
        )
        robust = fit_beam_image(
            image,
            extent=(-8.0, 8.0, -7.0, 7.0),
            method="Robust RMS moments",
        )

        self.assertTrue(robust.valid, robust.message)
        self.assertEqual(robust.method, "Robust RMS moments")
        self.assertGreater(ordinary.sigx_mm, robust.sigx_mm * 1.5)
        self.assertGreater(ordinary.sigy_mm, robust.sigy_mm * 1.2)
        self.assertAlmostEqual(robust.sigx_mm, 1.1, places=2)
        self.assertAlmostEqual(robust.sigy_mm, 1.6, places=2)
        self.assertGreater(np.count_nonzero(robust.x_projection.outlier_mask), 0)
        self.assertGreater(np.count_nonzero(robust.y_projection.outlier_mask), 0)
        self.assertIsNotNone(robust.x_projection.fitted_projection)

    def test_robust_rms_preserves_clean_broad_profiles(self):
        axis = np.linspace(-8.0, 8.0, 321)
        profile = (
            np.exp(-axis**2 / (2 * 0.8**2))
            + 0.08 * np.exp(-axis**2 / (2 * 2.8**2))
        )
        image = np.outer(profile, profile)

        ordinary = fit_beam_image(
            image, extent=(-8.0, 8.0, -8.0, 8.0), method="RMS moments"
        )
        robust = fit_beam_image(
            image,
            extent=(-8.0, 8.0, -8.0, 8.0),
            method="Robust Projection RMS",
        )

        self.assertAlmostEqual(robust.sigx_mm, ordinary.sigx_mm, places=10)
        self.assertAlmostEqual(robust.sigy_mm, ordinary.sigy_mm, places=10)
        self.assertEqual(np.count_nonzero(robust.x_projection.outlier_mask), 0)
        self.assertEqual(np.count_nonzero(robust.y_projection.outlier_mask), 0)

    def test_fit_beam_image_rejects_unknown_profile_method(self):
        with self.assertRaisesRegex(ValueError, "Unsupported beam profile method"):
            fit_beam_image(
                np.ones((12, 16)),
                extent=(-1.0, 1.0, -1.0, 1.0),
                method="unknown",
            )


if __name__ == "__main__":
    unittest.main()
