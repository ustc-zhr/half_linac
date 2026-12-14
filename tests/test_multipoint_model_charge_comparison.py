"""Independent charge checks must preserve zeros, thresholds and held-out data."""
import copy
import json
import unittest

from scripts.compare_emit_multipoint_model_charge import compare_charge_interpolation


def record(current, charges):
    return dict(currents={'SS01': current, 'SS02': 5.}, evidence={'model_code_sha256': {'model': 'same'}},
        data=dict(usage='algorithm_test_only', status='complete', quad='Q', screen='P', width_method='RMS moments',
            lattice_sha256='same', source_snapshot={'sha256': 'same'}, charge_definition='model survivor counts',
            samples=[dict(k1=k, status='complete', widths_mm={'x': 1., 'y': 2.},
                          charge_proxies_nc=dict(ict1=q[0], ict2=q[1])) for k, q in zip((-1., 1.), charges)]))


class ChargeInterpolationTests(unittest.TestCase):
    def dataset(self):
        return ([record(1., [(0.4, 0.3), (0.4, 0.3)]), record(3., [(0.4, 0.34), (0.4, 0.34)])],
                [record(1.5, [(0.4, 0.33), (0.4, 0.29)])])

    def compare(self, grid, held, **kwargs):
        return compare_charge_interpolation(grid, held, variable='SS01', **kwargs)

    def test_non_midpoint_and_k1_dependent_charge_are_not_averaged(self):
        grid, held = self.dataset()
        original = copy.deepcopy((grid, held))
        report = self.compare(list(reversed(grid)), held)
        cell = report['cells'][0]
        self.assertEqual(cell['interpolation_fraction'], .25)
        self.assertAlmostEqual(cell['samples'][0]['channels']['ict2']['predicted_nc'], .31)
        self.assertAlmostEqual(cell['samples'][0]['channels']['ict2']['signed_error_nc'], -.02)
        self.assertAlmostEqual(cell['samples'][1]['channels']['ict2']['signed_error_nc'], .02)
        self.assertEqual(report['thresholds_nc'], {})
        self.assertIsNone(report['joint_constraint_comparison'])
        self.assertAlmostEqual(report['charge_k1_spans'][1]['span_nc']['ict2'], .04)
        self.assertEqual((grid, held), original)

    def test_dual_constraint_reports_both_directions_and_ict1_only_differs(self):
        grid, held = self.dataset()
        report = self.compare(grid, held, thresholds_nc={'ict1': .4, 'ict2': .31})
        self.assertEqual(report['joint_constraint_comparison'],
                         dict(points=2, disagreements=1, false_feasible=1, false_infeasible=0))
        report = self.compare(grid, held, thresholds_nc={'ict1': .4, 'ict2': .32})
        self.assertEqual(report['joint_constraint_comparison']['false_infeasible'], 1)
        report = self.compare(grid, held, thresholds_nc={'ict1': .4})
        self.assertEqual(report['joint_constraint_comparison']['disagreements'], 0)
        # Both sources fail ICT1: ICT2 disagreement must not count as joint disagreement.
        report = self.compare(grid, held, thresholds_nc={'ict1': .41, 'ict2': .32})
        self.assertEqual(report['joint_constraint_comparison']['disagreements'], 0)

    def test_interval_endpoints_follow_charge_greater_than_or_equal(self):
        grid, held = self.dataset()
        first = self.compare(grid, held)['cells'][0]['samples'][0]['channels']['ict2']
        interval = first['decision_change_interval_nc']
        for threshold, changed in ((interval['lower_exclusive'], False),
                                   (interval['upper_inclusive'], True), (.34, False)):
            with self.subTest(threshold=threshold):
                row = self.compare(grid, held, thresholds_nc={'ict1': .4, 'ict2': threshold})['cells'][0]['samples'][0]
                decision = row['joint_decision']
                self.assertEqual(decision['actual_feasible'] != decision['predicted_feasible'], changed)

    def test_zero_charge_keeps_absolute_error_and_serializes_without_nan(self):
        grid, held = self.dataset()
        for sample in held[0]['data']['samples']:
            sample['charge_proxies_nc']['ict2'] = 0.
        report = self.compare(grid, held, thresholds_nc={'ict1': .4, 'ict2': .1})
        summary = report['cells'][0]['channels']['ict2']
        self.assertIsNone(summary['max_relative_error'])
        self.assertEqual(summary['zero_actual_points'], 2)
        self.assertAlmostEqual(summary['max_absolute_error_nc'], .31)
        self.assertEqual(report['joint_constraint_comparison']['false_feasible'], 2)
        json.dumps(report, allow_nan=False)

    def test_invalid_charge_and_thresholds_are_rejected(self):
        for bad in (-1., float('nan'), float('inf'), True):
            with self.subTest(bad=bad):
                grid, held = self.dataset()
                held[0]['data']['samples'][0]['charge_proxies_nc']['ict2'] = bad
                with self.assertRaisesRegex(ValueError, 'finite nonnegative'):
                    self.compare(grid, held)
                grid, held = self.dataset()
                with self.assertRaisesRegex(ValueError, 'thresholds'):
                    self.compare(grid, held, thresholds_nc={'ict1': bad})
        grid, held = self.dataset()
        for thresholds in ({'ict2': .3}, {'other': .3}):
            with self.assertRaises(ValueError):
                self.compare(grid, held, thresholds_nc=thresholds)

    def test_independence_coverage_and_conditions_are_enforced(self):
        grid, held = self.dataset()
        with self.assertRaisesRegex(ValueError, 'distinct and independent'):
            self.compare(grid, [grid[0]])
        grid.append(record(4., [(0.4, 0.3), (0.4, 0.3)]))
        with self.assertRaisesRegex(ValueError, 'every current cell'):
            self.compare(grid, held)
        grid, held = self.dataset()
        held[0]['data']['samples'][0]['k1'] = 0.
        with self.assertRaisesRegex(ValueError, 'K1 settings differ'):
            self.compare(grid, held)
        grid, held = self.dataset()
        held[0]['data']['source_snapshot']['sha256'] = 'different'
        with self.assertRaisesRegex(ValueError, 'source_snapshot'):
            self.compare(grid, held)
