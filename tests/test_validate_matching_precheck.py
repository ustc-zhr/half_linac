"""Offline tests for the QT06 scan-only precheck."""
import csv
from pathlib import Path
import tempfile
from types import SimpleNamespace
from unittest import TestCase

import numpy as np

from scripts import validate_matching_precheck as study


class PrecheckTests(TestCase):
    def test_sample_preserves_projected_moments_and_pairs_the_spread_control(self):
        planes = dict(x=dict(beta=28., alpha=-1.3, emittance=1.e-8),
                      y=dict(beta=10., alpha=.4, emittance=6.e-9))
        initial = dict(energy_mev=2198., planes=planes)
        mono = study.sample(initial, 0., 42)
        beam = study.sample(initial, .002, 42)
        np.testing.assert_array_equal(mono[:4], beam[:4])
        self.assertEqual(np.ptp(mono[5]), 0.)
        self.assertAlmostEqual(beam[5].std()/beam[5].mean(), .002)
        cov = np.cov(beam[:4], bias=True)
        for p, i in study.sw.chain.PLANES:
            t = study.sw.match.Twiss(**planes[p])
            np.testing.assert_allclose(cov[i:i+2, i:i+2], t.emittance*np.array(
                [[t.beta, -t.alpha], [-t.alpha, t.gamma]]), atol=1.e-20)
        np.testing.assert_allclose(np.corrcoef(beam[[0, 1, 2, 3, 5]])[-1, :4], 0, atol=1.e-12)

    def test_cross_screen_uses_same_state_and_allows_different_suggestions(self):
        tags = list(study.candidates())
        self.assertEqual(len(set(tags)), 10)
        for tag in tags:
            other = study.alternate(tag)
            self.assertIn(other, tags)
            self.assertEqual(other.split("_")[0], tag.split("_")[0])
            self.assertNotEqual(other.split("_")[1], tag.split("_")[1])

        def solution(current, suggested):
            return SimpleNamespace(magnets={"QT01": dict(current=current, suggested=suggested)},
                                   initial=dict(energy_mev=2198.), target_twiss={})
        study.check_pair(solution(-1., -1.1), solution(-1., -1.2))
        with self.assertRaises(ValueError):
            study.check_pair(solution(-1., -1.1), solution(-1.1, -1.2))

    def test_worse_and_over_limit_are_separate(self):
        row = dict(before_x=1.12, before_y=1., after_x=1.02, after_y=1.01)
        self.assertEqual(study.outcome(row), (True, False))
        row.update(before_x=1., after_x=1.)
        self.assertEqual(study.outcome(row), (False, True))
        with self.assertRaises(ValueError):
            study.outcome(dict(row, after_y=float("nan")))

    def test_reproduce_scores_from_frozen_predictions_without_elegant(self):
        prefix = Path(__file__).resolve().parents[1]/"docs/analysis/assets"
        with (prefix/"half_matching_precheck_predictions.csv").open(newline="") as stream:
            rows = list(csv.DictReader(stream))
        for r in rows:
            r["seed"] = int(r["seed"]) if r["seed"] else None
            r["sigma_dp"] = float(r["sigma_dp"]) if r["sigma_dp"] else None
        ref = study.sw.two.read(prefix/"half_matching_scan_workflow_settings.json")
        snapshots = {tag: ref["snapshots"][tag] for tag in study.candidates()}
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            for name in ("settings.json", "actions.csv"):
                (root/name).write_bytes((prefix/("half_matching_scan_workflow_"+name)).read_bytes())
            results = study.score(root, snapshots, rows)
            self.assertEqual(results, study.sw.two.read(prefix/"half_matching_precheck_summary.json")["results"])
            for r in results:
                count = 6 if r["source"] == "cross" else 0
                self.assertEqual((r["over_limit"], r["worse"]), (10, 8))
                self.assertEqual((r["over_limit_caught"], r["worse_caught"]), (count, count))
                self.assertEqual(r["worse_false_alarms"], [])
            with self.assertRaisesRegex(ValueError, "Incomplete"):
                study.score(root, snapshots, rows[:-1])
            snapshots["B_PRF07_image"]["suggested"]["QT01"] += .001
            with self.assertRaisesRegex(ValueError, "Replay K1"):
                study.score(root, snapshots, rows)
