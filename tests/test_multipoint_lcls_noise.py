"""Noise from independent repeats: estimator, binding, cost and data separation."""
from copy import deepcopy
import math
import unittest
from unittest.mock import patch

import numpy as np

from tests.test_multipoint_lcls_benchmark import AnalyticSource, config
from scripts import benchmark_emit_multipoint_lcls as benchmark
from half_linac.src.apps.emit_measure.algorithms.multipoint_bax.lcls_noise import (
    capture_noise, draw_width_noise, estimate_noise, validate_calibration,
)


class LCLSNoiseTests(unittest.TestCase):
    def test_absolute_draws_do_not_scale_with_width_and_relative_draws_are_unchanged(self):
        a = draw_width_noise(np.random.default_rng(7), np.array([.1, 10.]), 0., .02)
        b = draw_width_noise(np.random.default_rng(7), np.array([100., .001]), 0., .02)
        np.testing.assert_array_equal(a, b)
        np.testing.assert_array_equal(a, np.random.default_rng(7).normal(size=2)*.02)
        widths = np.array([.123456789, 2.3456789])
        old = np.random.default_rng(7).normal(size=2)*.1*np.abs(widths)
        np.testing.assert_array_equal(old, draw_width_noise(np.random.default_rng(7), widths, .1))
        mixed = draw_width_noise(np.random.default_rng(7), widths, .1, .02)
        np.testing.assert_allclose(mixed, np.random.default_rng(7).normal(size=2)*np.sqrt((.1*widths)**2+.02**2))

    def test_absolute_calibration_binding_and_legacy_relative_loading(self):
        source = AnalyticSource()
        absolute = capture_noise(source, relative_noise=0., absolute_noise_mm=.02, seed=9101, groups=2, repeats=10)
        self.assertGreater(validate_calibration(absolute, source, 0., .02), 0)
        with self.assertRaises(ValueError):
            validate_calibration(absolute, source, 0., .01)
        with self.assertRaises(ValueError):
            validate_calibration(absolute, source, .1)
        result = benchmark.run_case(source, method='bax', seed=8101, budget=40, config=config(),
            relative_noise=0., absolute_noise_mm=.02, calibration=absolute)
        self.assertEqual(result['absolute_noise_mm'], .02)
        self.assertEqual(result['config']['noise_std_mm'], absolute['report']['noise_std_mm'])
        self.assertEqual(result['standalone_measurements'], result['measurements']+20)
        legacy = capture_noise(source, relative_noise=.1, seed=9101, groups=2, repeats=10)
        del legacy['absolute_noise_mm']
        self.assertGreater(validate_calibration(legacy, source, .1), 0)
        with self.assertRaises(ValueError):
            validate_calibration(legacy, source, .1, .02)

    def test_sample_sd_not_sem_and_latent_metadata_is_ignored(self):
        group = dict(coordinate=[.5]*4, measurements=[dict(measurement_id=str(i),
            widths_mm={'x': .1 if i % 2 else .3, 'y': .2 if i % 2 else .6},
            latent_noise_std_mm=9999.) for i in range(10)])
        report = estimate_noise([group])
        self.assertAlmostEqual(report['noise_std_mm'], math.sqrt(2/45))
        self.assertEqual(report['measurements'], 10)
        for row in group['measurements']:
            row['latent_noise_std_mm'] = -1.
        self.assertEqual(estimate_noise([group]), report)
        # Repetition does not reduce point-observation noise as 1/sqrt(N).
        for i in range(10, 20):
            group['measurements'].append(dict(measurement_id=str(i), widths_mm={
                'x': .1 if i % 2 else .3, 'y': .2 if i % 2 else .6}))
        self.assertAlmostEqual(estimate_noise([group])['noise_std_mm'], math.sqrt(.8/19))

    def test_capture_repeats_are_independent_counted_and_bound(self):
        source = AnalyticSource()
        with patch.object(source, 'widths', wraps=source.widths) as observe:
            calibration = capture_noise(source, relative_noise=.1, seed=9101, groups=2, repeats=10)
        self.assertEqual(observe.call_count, 20)
        self.assertEqual(calibration['measurements'], 20)
        self.assertEqual(calibration['status'], 'complete')
        sigma = validate_calibration(calibration, source, .1)
        self.assertGreater(sigma, 0)
        self.assertEqual(calibration, capture_noise(source, relative_noise=.1, seed=9101, groups=2, repeats=10))
        for key in ('measurements', 'source_fingerprint', 'relative_noise'):
            bad = deepcopy(calibration)
            bad[key] = 0 if key != 'source_fingerprint' else 'wrong'
            with self.subTest(key=key), self.assertRaises(ValueError):
                validate_calibration(bad, source, .1)
        bad = deepcopy(calibration)
        bad['report']['noise_std_mm'] *= 2
        with self.assertRaises(ValueError):
            validate_calibration(bad, source, .1)

    def test_failed_capture_preserves_all_attempts_and_cannot_be_used(self):
        source = AnalyticSource()
        with patch.object(source, 'widths', side_effect=lambda x: np.full((len(x), 2), -1.)):
            calibration = capture_noise(source, relative_noise=.1, seed=9101, groups=2, repeats=10)
        self.assertEqual(calibration['status'], 'failed')
        self.assertEqual(calibration['measurements'], 20)
        self.assertEqual(sum(len(g['measurements']) for g in calibration['groups']), 20)
        with self.assertRaises(ValueError), patch.object(source, 'widths', side_effect=AssertionError('No optimizer measurement allowed')):
            benchmark.run_case(source, method='bax', seed=8101, budget=40, config=config(), calibration=calibration)

    def test_calibration_not_in_bax_training_and_initial_noise_is_paired(self):
        source = AnalyticSource()
        calibration = capture_noise(source, relative_noise=.1, seed=9101, groups=2, repeats=10)
        manual = benchmark.run_case(source, method='bax', seed=8101, budget=40, config=config())
        calibrated = benchmark.run_case(source, method='bax', seed=8101, budget=40, config=config(), calibration=calibration)
        self.assertEqual(manual['records'][:10], calibrated['records'][:10])
        self.assertEqual(calibrated['config']['noise_std_mm'], calibration['report']['noise_std_mm'])
        self.assertEqual(calibrated['standalone_measurements'], calibrated['measurements']+20)
        self.assertEqual(len(calibrated['checkpoint']['observations']), 10)
        self.assertTrue(all(not r['measurement_id'].startswith('calibration:') for r in calibrated['checkpoint']['observations']))
        with self.assertRaises(ValueError):
            benchmark.run_case(source, method='bax', seed=8101, budget=40, config=config(), relative_noise=.2, calibration=calibration)

    def test_bo_is_unchanged_and_does_not_claim_calibration_cost(self):
        source = AnalyticSource()
        calibration = capture_noise(source, relative_noise=.1, seed=9101, groups=2, repeats=10)
        manual = benchmark.run_case(source, method='bo', seed=8101, budget=150, config=config())
        calibrated = benchmark.run_case(source, method='bo', seed=8101, budget=150, config=config(), calibration=calibration)
        self.assertEqual(manual['records'], calibrated['records'])
        self.assertEqual(manual['search_scans'], calibrated['search_scans'])
        self.assertEqual(manual['verification'], calibrated['verification'])
        self.assertEqual(calibrated['standalone_measurements'], calibrated['measurements'])

    def test_duplicate_and_zero_variation_repeats_are_rejected(self):
        source = AnalyticSource()
        calibration = capture_noise(source, relative_noise=.1, seed=9101, groups=2, repeats=10)
        groups = deepcopy(calibration['groups'])
        groups[1]['coordinate'] = groups[0]['coordinate']
        with self.assertRaises(ValueError):
            estimate_noise(groups)
        groups = deepcopy(calibration['groups'])
        groups[1]['measurements'][0]['measurement_id'] = groups[0]['measurements'][0]['measurement_id']
        with self.assertRaises(ValueError):
            estimate_noise(groups)
        groups = deepcopy(calibration['groups'])
        for row in groups[0]['measurements']:
            row['widths_mm'] = {'x': 1., 'y': 1.}
        with self.assertRaises(ValueError):
            estimate_noise(groups)


if __name__ == '__main__':
    unittest.main()
