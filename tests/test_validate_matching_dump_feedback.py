"""Offline tests for ranking QT candidates from simulated PRFD data."""
from unittest import TestCase

import numpy as np

from scripts import validate_matching_dump_feedback as dump


def trace(x=1., y=1.):
    return [dict(k=k, image=[x, y]) for k in dump.GRID]


class DumpFeedbackTests(TestCase):
    def test_curve_requires_two_planes_and_fixed_scan_grid(self):
        self.assertEqual(dump.curve_score(trace(), trace()), 0.)
        self.assertAlmostEqual(dump.curve_score(trace(2., .5), trace()), np.log(2.))
        for value in (None, 0., -1., np.nan, np.inf):
            rows = trace()
            rows[-2]["image"][1] = value
            self.assertIsNone(dump.curve_score(rows, trace()))
            self.assertIsNone(dump.curve_score(trace(), rows))
        rows = trace()
        rows[-2]["k"] -= .01
        self.assertIsNone(dump.curve_score(rows, rows))
        self.assertIsNone(dump.curve_score(trace()[:-2], trace()))
        self.assertEqual(dump.curve_score(trace()[1:], trace()), 0.)

    def test_no_invalid_winner_and_tie_keeps_start(self):
        self.assertIsNone(dump.choose({"A": None, "B": np.nan, "C": np.inf}))
        self.assertEqual(dump.choose({"stay": .1, "move": .1, "bad": None}), "stay")
        self.assertEqual(dump.choose({"stay": .1, "move": .01}), "move")

    def test_recover_exit_from_two_different_scan_windows(self):
        # Unit drift from exit to scan entrance. Twiss there is (2, -1) and (2.5, -.5).
        target = {"x": dump.sw.match.TwissTarget(1., 0.), "y": dump.sw.match.TwissTarget(2., 0.)}
        inverse = np.eye(4)
        inverse[0, 1] = inverse[2, 3] = -1.
        rows = []
        for k in dump.GRID:
            wx = np.sqrt((1+k)**2+k*k)
            wy = np.sqrt(2*(1-k)**2+.5*(1-2*k)**2)
            rows.append(dict(k=k, maps=[[k, 1.], [1.-k, -k]],
                             image=[wx if k >= 1.6 else None, wy if k <= 1.2 else None]))
        self.assertIsNone(dump.reconstruct(rows, "image", 2200., inverse, target))
        result = dump.reconstruct(rows, "split", 2200., inverse, target)
        np.testing.assert_allclose(result, [1., 1.], atol=1e-12)
        for row in rows:
            row["maps"][1] = [1., 0.]
        self.assertIsNone(dump.reconstruct(rows, "split", 2200., inverse, target))

    def test_choice_is_independent_of_hidden_exit_result(self):
        table = {tag: dict.fromkeys((*dump.FITS, "curve_D", "curve_M75", "truth", "truth_x", "truth_y"), v)
                 for tag, v in (("B", 1.), ("D", 1.), ("test_00", 1.), ("test_01", 2.))}
        for start in "BD":
            for source in dump.SOURCES:
                for f in dump.FRACTIONS[1:]:
                    table[f"{start}_{source}_{f:g}"] = dict(table[start], curve_D=1-f, truth=f)
        path = dump.compare(table)["paths"]["B_PRF07_subset"]
        self.assertEqual(path["curve_D"]["fraction"], 1.)
        self.assertEqual(path["truth"]["fraction"], .25)
