"""No PV, GUI or Elegant processes are needed for the analysis checks."""
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np

from scripts import validate_emittance_chain as chain


class MeasurementChainTests(unittest.TestCase):
    def test_image_histogram_is_measured_in_mm_and_keeps_raw_count(self):
        geometry = SimpleNamespace(shape=(80, 60), pixel_width_mm=.1, flip_y=False)
        y, x = np.indices((60, 80))
        frame = np.exp(-.5*(((x-39.2)/5)**2+((y-29.7)/3)**2))
        frame = np.round(1e4*frame)
        with patch.object(chain, "_load_watch_image_from_sdds", return_value=frame.ravel()):
            values, count = chain.image_widths("test", geometry)
        self.assertEqual(count, frame.sum())
        np.testing.assert_allclose(values["centers"], [.5, .3], rtol=.001)
        np.testing.assert_allclose(values["image"], [.5*80/79, .3*60/59], rtol=.001)
        self.assertTrue(all(values["both_usable"]))

    def test_unrounded_quad_solution_and_invalid_width(self):
        rows = []
        for k in range(-2, 3):
            width = np.sqrt(4*k*k-2*k+1)
            rows.append(dict(k1=k, pc=100, r1=k, r2=1, **dict.fromkeys(chain.METHODS, width)))
        rows[1]["gaussian"] = None
        _, fits = chain.quad_fits(rows)
        self.assertIsNone(fits["gaussian"])
        fit = fits["particle"]
        self.assertTrue(fit.valid)
        self.assertAlmostEqual(fit.geometric_emittance_m_rad*1e6, np.sqrt(3))
        self.assertAlmostEqual(fit.alpha, 1/np.sqrt(3))
        quadratic = chain.quadratic_check(rows, 1, 1, chain.Twiss(1, 0, np.sqrt(3)*1e-6))
        self.assertAlmostEqual(quadratic["particle"]["emit_error"], 0)
        self.assertEqual(quadratic["gaussian"]["status"], "invalid_width")

    def test_multi_screen_reference_and_holdout(self):
        from half_linac.src.apps.emit_measure.multi_screen import MultiScreenOptics
        screens = ("A", "B", "C")
        slopes = [(1, d) for d in range(3)]
        matrices, rows = [], []
        for screen, (_, d) in zip(screens, slopes):
            m = np.eye(6)
            m[0, 1] = m[2, 3] = d
            matrices.append(m)
            for p, scale in (("x", 1), ("y", 2)):
                values = dict.fromkeys(chain.METHODS, scale*np.sqrt(1+(1+d)**2))
                rows.append(dict(screen=screen, plane=p, pc=100, in_frame=1., **values))
        optics = MultiScreenOptics("A", screens, tuple(matrices), tuple(slopes), tuple(slopes))
        results = chain.multi_fits(optics, rows)
        self.assertAlmostEqual(results["image"].y.geometric_emittance_m_rad*1e6, 4)
        entry = chain.compare_plane(
            rows[::2], slopes, {key: result.x for key, result in results.items()},
            chain.Twiss(2, -1, 1e-6), np.array([[1, -1], [0, 1]]), chain.Twiss(1, 0, 1e-6),
            dict(screen="D", r1=1, r2=4, particle=np.sqrt(17)))
        self.assertAlmostEqual(entry["fits"]["particle"]["source"]["beta"], 1)
        self.assertAlmostEqual(entry["fits"]["particle"]["holdout_rms_error"], 0)

    def test_noise_stress_keeps_rejection_fraction(self):
        rows = [(1, d) for d in (10, 10.01, 10.02)]
        widths = np.linalg.norm(rows, axis=1)
        summary = chain.sensitivity(rows, widths)
        self.assertEqual(summary, chain.sensitivity(rows, widths))
        self.assertLess(summary["valid_fraction"], .9)


if __name__ == "__main__":
    unittest.main()
