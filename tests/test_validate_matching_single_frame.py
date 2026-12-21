"""V3.15 screening, camera inversion and replay checks."""
import csv
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase

import numpy as np

from scripts import validate_matching_single_frame as study


class SingleFrameTests(TestCase):
    def test_discard_only_invisible_fold_before_inversion(self):
        cal = study.stitch.camera()
        delta = np.array([-.08, -.07, -.035, 0., .04])
        px = np.array([-1., -20., -.5, 671., 1500.])
        result = study.invert(cal, delta, px)
        self.assertAlmostEqual(result["low"], -.035)
        self.assertTrue(np.all(np.diff(result["delta"]) > 0))
        self.assertAlmostEqual(result["delta"][671], 0.)
        self.assertFalse(result["valid"][study.stitch.CENTERS < -.035].any())

    def test_visible_return_branch_is_rejected_even_if_minimum_is_outside(self):
        cal = study.stitch.camera()
        delta = np.linspace(-.08, .08, 5)
        for px in ([1., -20., 100., 671., 1500.], [200., 150., 210., 671., 1500.],
                   [-20., 120., 110., 671., 1500.]):
            self.assertIsNone(study.invert(cal, delta, np.array(px)))

    def test_probe_must_span_right_edge_and_be_finite(self):
        cal = study.stitch.camera()
        delta = np.linspace(-.08, .08, 3)
        for px in ([-10., 671., 1400.], [-10., np.nan, 1500.]):
            with self.assertRaises(ValueError):
                study.invert(cal, delta, np.array(px))

    def test_selection_enforces_coverage_vertical_size_and_image_direction(self):
        presets = [study.prev.OPTICS[name]["k1"][-3:] for name in ("N", "H")]
        k = np.vstack((presets, np.zeros((4, 3))))
        result = study.shortlist(k, np.array([.75, 2., -.5, .5, .59, .9]),
                                np.array([5., 4., .1, .2, 3., 2.]),
                                np.array([0., 0., 0., .0014, .001, .001]), .03)
        self.assertEqual((result["N"], result["H"]), (0, 1))
        self.assertEqual(result["L30"], 5)
        self.assertEqual(result["L50"], 4)

    def test_envelope_is_maximum_of_paired_centroid_and_width(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            for seed, row in enumerate(((.01, .001, -.001, .003), (-.002, .005, 0., .001))):
                np.savez(root/f"frames_{seed}.npz", profileN=np.tile(row, (8, 1)))
            rows = study.profiles(root, {"N": {}}, [0, 1])
        self.assertEqual(len(rows), 8)
        self.assertAlmostEqual(rows[0]["max_env_x_mm"], 17.)
        self.assertAlmostEqual(rows[0]["max_env_y_mm"], 10.)

    def test_partial_h_replay_fails_closed(self):
        with self.assertRaises(ValueError):
            study.stitch_reference([])

    def test_calibration_comparison_uses_same_visible_pixels(self):
        cal = study.stitch.camera()
        px = np.arange(cal.width)
        eta = .95
        cal.response[0] = {"delta": (px-cal.axis)/abs(cal.scale)/eta}
        x = np.array([100., 600., 700., 800., 1800.])
        y = np.array([0., 0., 0., .2, 0.])
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            seed = study.order.SEED
            np.savez(root/f"frames_{seed}.npz", N=np.array([(x-cal.axis)/cal.scale, y]))
            study.calibration_check(root, {"N": cal}, {"N": dict(probe_eta_m=eta)}, [seed])
            with (root/"calibration.csv").open() as stream:
                row = next(csv.DictReader(stream))
        self.assertEqual(int(row["missed"]), 2)
        self.assertAlmostEqual(float(row["linear_pct"]), float(row["probe_pct"]))
