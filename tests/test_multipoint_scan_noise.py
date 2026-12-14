"""Repeated-window scans: physical cost, first-success retries and replay."""
import json
import unittest
from unittest.mock import patch

import numpy as np

from scripts import benchmark_emit_multipoint_scan_noise as benchmark
from test_multipoint_lcls_benchmark import AnalyticSource, config
from half_linac.src.apps.emit_measure.algorithms.multipoint_bax import make_scan_objective
from half_linac.src.apps.emit_measure.algorithms.multipoint_bax.measurement_scan import AdaptiveMeasurementScan


class ScanNoiseTests(unittest.TestCase):
    def setUp(self):
        self.source = AnalyticSource()
        self.objective = make_scan_objective(self.source.domain, self.source.transport,
            transport_id='analytic-repeat-scan', config=config())

    def run_policy(self, **changes):
        kwargs = dict(policy='average', repeats=3, budget=90, seed=12, relative_noise=0.)
        kwargs.update(changes)
        return benchmark.run_policy(self.source, self.objective, [.3]*3, **kwargs)

    def test_average_counts_every_window_and_replays_measured_width_means(self):
        events = []
        with patch.object(self.source, 'widths', wraps=self.source.widths) as source:
            result = self.run_policy(relative_noise=.01, event=events.append)
        self.assertEqual(source.call_count, 90)
        self.assertEqual(result['measurements'], 90)
        self.assertEqual(result['status'], 'complete')
        self.assertEqual([dict(kind='measurement', **r) for r in result['records']],
            [e for e in events if e['kind']=='measurement'])
        self.assertEqual([r['measurement_id'] for r in result['records']], list(map(str, range(90))))
        scan = result['scans'][0]
        replay = AdaptiveMeasurementScan.from_checkpoint(self.objective, scan['checkpoint'])
        self.assertEqual(replay.summary()['emittance_mm_mrad'], result['emittance_mm_mrad'])
        for group, saved in zip(scan['groups'], replay.records):
            rows = [result['records'][int(i)] for i in group['measurement_ids']]
            self.assertEqual(len(rows), 3)
            self.assertTrue(all(r['coordinate'] == list(saved['request']['coordinate']) for r in rows))
            for p in ('x','y'):
                self.assertEqual(group['widths_mm'][p], np.mean([r['widths_mm'][p] for r in rows]))
            self.assertEqual(group['widths_mm'], saved['widths_mm'])
        json.dumps(result, allow_nan=False)

    def test_retry_stops_at_first_success_without_spending_remaining_budget(self):
        widths = self.source.widths
        count = 0
        def fail_first(points):
            nonlocal count
            count += 1
            return np.full((len(points),2), -1.) if count == 1 else widths(points)
        with patch.object(self.source, 'widths', side_effect=fail_first):
            result = self.run_policy(policy='retry')
        self.assertEqual([s['status'] for s in result['scans']], ['measurement_failed','complete'])
        self.assertEqual(result['measurements'], 31)
        self.assertEqual(result['unused_budget'], 59)
        self.assertEqual(count, 31)
        self.assertEqual(result['emittance_mm_mrad'], result['scans'][1]['emittance_mm_mrad'])

    def test_invalid_window_is_not_averaged_away_or_silently_replaced(self):
        draws = iter([np.zeros(2), np.full(2,-100.)])
        with patch.object(benchmark, 'draw_width_noise', side_effect=lambda *args: next(draws)):
            result = self.run_policy()
        self.assertEqual(result['measurements'], 2)
        self.assertEqual(result['status'], 'verification_failed')
        self.assertIsNone(result['scans'][0]['groups'][0]['widths_mm'])
        self.assertIsNone(result['emittance_mm_mrad'])
        with patch.object(self.source, 'widths', side_effect=lambda x: np.full((len(x),2), np.nan)):
            result = self.run_policy(policy='retry')
        self.assertEqual(result['measurements'], 61)
        self.assertEqual(result['unused_budget'], 29)
        self.assertTrue(all(s['status']=='measurement_failed' for s in result['scans']))
        json.dumps(result, allow_nan=False)

    def test_one_repeat_reproduces_identical_scan_and_noise_across_arms(self):
        first = self.run_policy(repeats=1, budget=30, relative_noise=.01)
        second = self.run_policy(policy='retry', repeats=1, budget=30, relative_noise=.01)
        self.assertEqual(first['records'], second['records'])
        self.assertEqual(first['scans'], second['scans'])
        self.assertEqual(first, self.run_policy(repeats=1, budget=30, relative_noise=.01))
        first.update(case=0,trial=0)
        second.update(case=0,trial=0)
        rows = benchmark.summarize([first,second])
        self.assertEqual([r['total_measurements'] for r in rows], [30,30])

    def test_invalid_protocol_and_machine_usage_rejected_before_source_read(self):
        for changes in (dict(policy='best'), dict(repeats=True), dict(repeats=0),
                        dict(budget=89), dict(seed=-1), dict(relative_noise=np.nan)):
            with self.subTest(changes=changes), patch.object(self.source, 'widths', side_effect=AssertionError('No reads')):
                with self.assertRaises(ValueError):
                    self.run_policy(**changes)
        with patch.object(self.source, 'usage', 'machine'), patch.object(self.source, 'widths', side_effect=AssertionError('No reads')):
            with self.assertRaisesRegex(ValueError, 'offline'):
                self.run_policy()


if __name__ == '__main__':
    unittest.main()
