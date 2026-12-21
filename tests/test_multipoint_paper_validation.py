"""Checks for the paired offline study, including failure accounting and leakage."""
import json
from unittest import TestCase
from unittest.mock import patch

import numpy as np

from scripts import analyze_emit_multipoint_paper as a
from scripts import validate_emit_multipoint_paper as p


def archive(task):
    return json.loads(json.dumps(p.trial(*task), allow_nan=False))


class PaperValidationTests(TestCase):
    def test_frozen_design_and_reference_values(self):
        tasks = list(p.tasks(61000, 3))
        self.assertEqual(len(tasks), 108)
        self.assertEqual(len(set(s for _, s, _ in tasks)), 18)
        self.assertEqual(len(set(tasks)), 108)
        self.assertEqual(4*p.GRID+p.SEARCH, 120)
        self.assertEqual(p.SEARCH//p.GRID-6, 5)
        self.assertEqual(p.BAX['W'], (.01, False))
        self.assertEqual(p.BAX['R'], (1., True))
        self.assertEqual(p.BAX['E'], (.01, True))
        self.assertAlmostEqual(a.optimum('boundary'), 1.3826270584)
        self.assertAlmostEqual(a.optimum('edge'), 1.1232812625)
        for case in p.CASES:
            source = p.Source(case, 1)
            self.assertLess(a.optimum(case), source.emittance_factor(p.START))
            _, obj = p.setup()
            widths = source.widths(p.START, obj.k1, ('x',))
            self.assertAlmostEqual(obj.reconstruct(widths), .01*obj.beta_gamma*source.emittance_factor(p.START))

    def test_full_scans_share_baseline_and_hold_out_validation(self):
        trials = []
        for method in ('LHS', 'consBO'):
            task = 'interior', 50550, method
            row = archive(task)
            a.audit_trial(row, task)
            trials.append(row)
            self.assertEqual(sum(r['phase']=='search' for r in row['records']), 88)
            self.assertEqual(len(row['records']), 120 if row['selected'] else 104)
        self.assertEqual(trials[0]['records'][:16], trials[1]['records'][:16])
        row['records'][-1]['width'] += .002
        with self.assertRaisesRegex(ValueError, 'replay mismatch'):
            a.audit_trial(row, task)

    def test_paired_initialization_and_recommendation_replay(self):
        # Keep this test to the ten common initialization points.
        with patch.object(p, 'SEARCH', 10):
            records = []
            for method in ('A', 'E'):
                task = 'boundary', 50020, method
                row = archive(task)
                result = a.audit_trial(row, task)
                self.assertEqual(len(row['checkpoint']['observations']), 10)
                self.assertEqual(len(row['records']), 42)
                records.append(row['records'][:26])
                variants = a.ablate(row)
                self.assertEqual([r['variant'] for r in variants], ['global', 'history', 'refined'])
                self.assertAlmostEqual(result['gain_pct'], variants[-1]['gain_pct'])
            self.assertEqual(*records)
            row['checkpoint']['observations'][0]['widths_mm']['x'] *= 1.01
            with self.assertRaisesRegex(ValueError, 'journal mismatch'):
                a.audit_trial(row, task)

    def test_measured_score_and_oracle_are_separate(self):
        beam = p.Source('interior', 14)
        def scan(value, q=.42):
            return dict(emittance=value, passed=q>=.415, charge={'ict1': q, 'ict2': .4})
        base = [scan(1.), scan(1.)]
        good = [scan(.7), scan(.9)]
        failed = [scan(.7), scan(.9, .4)]
        self.assertAlmostEqual(a.score(beam, base, p.CENTER, good)['gain_pct'], 20.)
        reject = a.score(beam, base, p.CENTER, failed)
        self.assertTrue(reject['false_reject'])
        self.assertEqual(reject['gain_pct'], 0.)
        self.assertAlmostEqual(reject['raw_change_pct'], 20.)
        accept = a.score(beam, base, [0., .5, .5], good)
        self.assertTrue(accept['false_accept'])
        self.assertAlmostEqual(accept['gain_pct'], 20.)
        self.assertEqual(accept['true_gain_pct'], 0.)
        for u, scans in [(None, []), (p.START, good), (p.CENTER, [scan(1.1)]*2)]:
            result = a.score(beam, base, u, scans)
            self.assertFalse(result['hit'])
            self.assertEqual(result['gain_pct'], 0.)
        with self.assertRaises(ValueError):
            a.score(beam, base, p.CENTER, good[:1])
        with self.assertRaises(ValueError):
            a.score(beam, failed, p.CENTER, good)

    def test_contrasts_are_paired_by_method(self):
        group = [dict(case='sphere', seed=1, method=m, gain_pct=x, search_pass_pct=x,
                      deficit_pc=x, true_gain_pct=x)
                 for m, x in zip(('consBO','A','R','E','W'), (4., 1., 2., 8., 3.))]
        delta = next(a.contrasts([(group, [])]))
        np.testing.assert_allclose([delta[k] for k in ('E_minus_consBO', 'E_minus_A', 'weight_effect',
                                                       'repeat_effect', 'interaction')], [4., 7., 4., 3., 4.])
