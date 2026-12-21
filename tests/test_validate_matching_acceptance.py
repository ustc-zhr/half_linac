"""V3.17 beam-clearance model and tail statistics."""
from unittest import TestCase

import numpy as np

from scripts import validate_matching_acceptance as study


class AcceptanceTests(TestCase):
    def test_aperture_is_cumulative_and_counts_a_return_only_once(self):
        path = np.zeros((len(study.EXITS), 2, 5))
        path[0, 0, 0] = .026
        path[1, 1, 1] = -.017
        path[2, 0, 2] = -.025
        path[4, 0, 0] = -.030
        path[7, 0, 3] = -.026
        radial = np.array([0., 0., .0165, 0., .017])
        keep = study.acceptance(radial, path)
        np.testing.assert_array_equal(keep.sum(axis=1), [4, 3, 2, 2, 2, 2, 2, 2, 1])
        self.assertTrue(keep[-1, 2])
        self.assertFalse(keep[2:, 0].any())
        self.assertTrue(study.acceptance(radial, path, vertical=np.inf)[-1, 1])

    def test_invalid_station_alignment_is_rejected(self):
        with self.assertRaises(ValueError):
            study.acceptance(np.zeros(4), np.zeros((8, 2, 3)))
        with self.assertRaises(ValueError):
            study.acceptance(np.zeros(4), np.full((8, 2, 4), np.nan))

    def test_zero_strength_is_a_drift_and_defocusing_increases_offset(self):
        x = np.array([.010, .014])
        xp = np.array([.003, .008])
        result, slope = study.quadrupole(x, xp, np.array([[0.], [-2.]]), .3)
        np.testing.assert_allclose(result[0], x+.3*xp)
        np.testing.assert_allclose(slope[0], xp)
        self.assertTrue(np.all(result[1] > result[0]))
        self.assertTrue(np.all(slope[1] > slope[0]))

    def test_moment_uses_entrance_delta_and_is_not_particle_fraction(self):
        delta = np.array([-.030, -.010, -.008, .002, .004])
        result = study.metrics(delta, np.array([False, True, True, True, True]))
        self.assertAlmostEqual(result["tail_pct"], 50.)
        self.assertAlmostEqual(result["tail_moment_pct"], 10.)
        self.assertAlmostEqual(result["transmission_pct"], 80.)

    def test_ranker_rejects_lost_tail_and_does_not_reward_core_counts(self):
        data = dict(delta=np.array([-.03, -.01, .001]), pc=1., bend=np.zeros((6, 3)))
        data["bend"][0] = [.026, .012, .001]
        data["bend"][5] = 1+data["delta"]
        lengths = {name: .3 for name in study.QE}
        lengths.update(DQ1=.5, DQ2=.5, DQ3=.5, DQ4=4.2)
        scores = study.tail_score(data, np.array([[0., 0., 0.], [-2., 0., 0.]]), lengths)
        np.testing.assert_allclose(scores, [.1, 0.])
