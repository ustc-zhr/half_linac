"""Offline checks for independent holdout measurements and file-based reports."""
import copy
import json
import math
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

import numpy as np

from repo_bootstrap import ensure_repo_import_path
ROOT = ensure_repo_import_path(__file__)
from half_linac.src.apps.emit_measure.multipoint_conditions import SCHEMA as CONDITIONS_SCHEMA
from half_linac.src.apps.emit_measure.multipoint_framework import build_noise_capture
from half_linac.src.apps.emit_measure.multipoint_prior_builder import build_prior_from_export, synthetic_export
from scripts.validate_emit_multipoint_prior_holdout import (
    SCHEMA, audit_holdout_files, compare_repeat_error_ranges, holdout_from_repeat_windows, validate_holdout,
)
from test_multipoint_prior_builder import calibration


class PriorHoldoutTests(unittest.TestCase):
    def setUp(self):
        export = synthetic_export()
        export['operating_conditions'] = dict(schema=CONDITIONS_SCHEMA, source='Synthetic RF setting', checks=[
            dict(element_id='RF_EXAMPLE', channel='phase', value=359., absolute_tolerance=3., units='native_pv', period=360.),
        ])
        reference = export['reference_beam']
        reference['measurements'] = calibration(np.asarray(reference.pop('covariance_mks')))
        reference['measurements'][0]['observation_id'] = 'shared-reference-window'
        self.prior, _ = build_prior_from_export(export)
        samples = []
        for i, (current, k1) in enumerate(((.25, 0.), (.75, 1.))):
            point = self.prior.domain.normalize([current], k1)
            widths = {plane: float(self.prior.plane(plane)(point)[0]) for plane in self.prior.domain.planes}
            widths['x'] *= .95
            samples.append(dict(measurement_id=f'holdout-{i}', current_a=[current], k1=k1, widths_mm=widths,
                                operating_readbacks=[dict(element_id='RF_EXAMPLE', channel='phase', value=1.)]))
        self.holdout = dict(schema=SCHEMA, prior_fingerprint=self.prior.fingerprint,
                            machine_id='synthetic_example', variables=['SOL_EXAMPLE'], quad='QUAD_EXAMPLE',
                            screen='SCREEN_EXAMPLE', energy_mev=50., source='Synthetic independent IDs',
                            width_method='synthetic RMS with injected X bias', samples=samples)

    def test_reports_coverage_residuals_and_optional_limit(self):
        report = validate_holdout(self.prior, self.holdout)
        self.assertIsNone(report['within_sample_error_limit'])
        self.assertEqual(report['reference_fit_id_count'], 50)
        self.assertEqual(report['reference_fit_observation_id_count'], 1)
        self.assertEqual(report['distinct_settings'], 2)
        self.assertEqual(report['normalized_coverage'][0],
                         dict(axis='SOL_EXAMPLE', min_normalized=.25, max_normalized=.75, distinct_values=2))
        self.assertAlmostEqual(report['planes']['x']['max_relative_error'], .05/.95)
        self.assertEqual(report['planes']['y']['rmse_mm'], 0.)
        self.assertGreater(report['samples'][0]['planes']['x']['residual_mm'], 0.)
        for threshold, expected in ((.05, False), (.06, True)):
            self.assertIs(validate_holdout(self.prior, self.holdout, max_relative_error=threshold)
                          ['within_sample_error_limit'], expected)

    def test_grouped_bias_and_repeatability_are_distinct_from_pooled_error(self):
        holdout = copy.deepcopy(self.holdout)
        first, second = holdout['samples']
        first_prediction, second_prediction = [float(self.prior.plane('x')(
            self.prior.domain.normalize(row['current_a'], row['k1']))[0]) for row in (first, second)]
        first['widths_mm']['x'] = .9*first_prediction
        other = copy.deepcopy(first)
        other.update(measurement_id='same-setting-second-window')
        other['widths_mm']['x'] = 1.1*first_prediction
        second['widths_mm']['x'] = .8*second_prediction
        holdout['samples'].append(other)

        report = validate_holdout(self.prior, holdout, max_relative_error=.05)
        self.assertEqual(report['distinct_current_vectors'], 2)
        self.assertEqual(report['distinct_settings'], 2)
        self.assertEqual(report['sample_count'], 3)
        group_a, group_b = report['settings']
        self.assertEqual(group_a['sample_count'], 2)
        self.assertEqual(group_a['current_a'], first['current_a'])
        self.assertAlmostEqual(group_a['planes']['x']['mean_residual_mm'], 0.)
        self.assertAlmostEqual(group_a['planes']['x']['observed_repeat_sd_mm'], math.sqrt(2)*.1*first_prediction)
        self.assertIsNone(group_b['planes']['x']['observed_repeat_sd_mm'])
        self.assertAlmostEqual(group_b['planes']['x']['relative_mean_error'], .25)
        x = report['planes']['x']
        self.assertAlmostEqual(x['setting_mean_rmse_mm'], .2*second_prediction/math.sqrt(2))
        self.assertAlmostEqual(x['rmse_mm'], math.sqrt((2*(.1*first_prediction)**2+(.2*second_prediction)**2)/3))
        self.assertAlmostEqual(x['max_absolute_setting_relative_mean_error'], .25)
        self.assertEqual(x['worst_mean_error_setting'], dict(current_a=second['current_a'], k1=second['k1']))
        self.assertFalse(report['within_sample_error_limit'])

    def test_identity_independence_bounds_and_fixed_conditions(self):
        for field, value in [('prior_fingerprint', 'different'), ('variables', ['other']), ('energy_mev', 49.)]:
            with self.subTest(field=field), self.assertRaisesRegex(ValueError, 'fingerprint|variables|energy'):
                validate_holdout(self.prior, dict(self.holdout, **{field: value}))
        for field, value, message in [
            ('measurement_id', 'pre-run-0', 'already used'),
            ('measurement_id', 'shared-reference-window', 'already used'),
            ('measurement_id', 'holdout-1', 'Duplicate measurement ID'),
            ('current_a', [1.1], 'outside the domain'),
            ('widths_mm', dict(x=1.), 'target planes'),
            ('widths_mm', dict(x=True, y=1.), 'finite number'),
            ('operating_readbacks', [], 'one readback'),
            ('operating_readbacks', [dict(element_id='RF_EXAMPLE', channel='phase', value=4.)], 'condition changed'),
        ]:
            holdout = copy.deepcopy(self.holdout)
            holdout['samples'][0][field] = value
            with self.subTest(field=field, value=value), self.assertRaisesRegex(ValueError, message):
                validate_holdout(self.prior, holdout)

    def test_cli_failure_reports_errors_and_preserves_existing_output(self):
        with tempfile.TemporaryDirectory() as directory:
            prior, holdout, output = (Path(directory)/name for name in ('prior.json', 'holdout.json', 'report.json'))
            prior.write_text(json.dumps(self.prior.to_dict()))
            holdout.write_text(json.dumps(self.holdout))
            command = [sys.executable, str(ROOT/'scripts/validate_emit_multipoint_prior_holdout.py'),
                       str(prior), str(holdout), '--output', str(output)]
            result = subprocess.run(command+['--max-relative-error', '.05'], capture_output=True, text=True)
            self.assertEqual(result.returncode, 1, result.stderr)
            original = output.read_bytes()
            report = json.loads(original)
            self.assertFalse(report['within_sample_error_limit'])
            self.assertEqual(set(report['input_sha256']), {'prior', 'holdout'})
            result = subprocess.run(command, capture_output=True, text=True)
            self.assertEqual(result.returncode, 2, result.stderr)
            self.assertEqual(output.read_bytes(), original)

    def test_completed_injected_captures_drive_holdout_report(self):
        import test_multipoint_framework as framework_tests

        f = framework_tests.FrameworkTests()
        f.setUp()
        self.addCleanup(f.doCleanups)
        prior = f.reference_prior()
        paths, expected_widths = [], []
        for i, k1 in enumerate((-.25, .25)):
            f.fixture.values[f.fixture.pvs['k']] = k1
            folder = f.fixture.directory/f'capture-{i}'
            capture = build_noise_capture(f.paras, f.variables, folder, physics_prior=prior,
                                          windows=10, interval_s=0., machine_options=f.options)
            state = capture.run()
            self.assertEqual(state['status'], 'completed', state['error'])
            expected_widths.extend(row['widths_mm']['x'] for row in state['records'])
            paths.append(folder/'repeat_windows.json')
        self.assertFalse(f.fixture.writes)

        exports = [json.loads(p.read_text()) for p in paths]
        holdout = holdout_from_repeat_windows(prior, exports)
        report = validate_holdout(prior, holdout)
        self.assertEqual(report['distinct_settings'], 2)
        self.assertEqual(report['sample_count'], 20)
        self.assertEqual([s['planes']['x']['observed_mm'] for s in report['samples']], expected_widths)
        self.assertTrue(all(s['operating_readbacks'] == s['operating_readbacks_end'] for s in report['samples']))
        self.assertEqual({s['k1'] for s in report['samples']}, {-.25, .25})
        self.assertTrue(report['samples'][0]['measurement_id'].endswith('noise_capture.json#window-1'))

        prior_path = f.fixture.directory/'prior.json'
        prior_path.write_text(json.dumps(prior.to_dict()))
        output = f.fixture.directory/'report.json'
        command = [sys.executable, str(ROOT/'scripts/validate_emit_multipoint_prior_holdout.py'), str(prior_path),
                   *map(str, paths), '--repeat-windows', '--output', str(output)]
        last_reads = list(f.fixture.reads)
        completed = subprocess.run(command, capture_output=True, text=True)
        self.assertEqual(completed.returncode, 0, completed.stderr)
        actual = json.loads(output.read_text())
        self.assertEqual(actual['samples'], report['samples'])
        self.assertEqual(set(actual['input_sha256']['repeat_windows']), {str(p) for p in paths})
        self.assertEqual(actual['repeat_window_acquisition']['frames_per_window'], 3)
        self.assertEqual(actual['repeat_window_acquisition']['image_freshness'], 'timed_unverified')
        self.assertEqual(f.fixture.reads, last_reads)

        with self.assertRaisesRegex(ValueError, 'more than once'):
            holdout_from_repeat_windows(prior, [exports[0], exports[0]])
        copied = dict(exports[0], source='Relabelled capture')
        with self.assertRaisesRegex(ValueError, 'overlap'):
            holdout_from_repeat_windows(prior, [exports[0], copied])
        with self.assertRaisesRegex(ValueError, 'completed'):
            holdout_from_repeat_windows(prior, [dict(exports[0], capture_status='failed')])
        incompatible = copy.deepcopy(exports[1]); incompatible['context']['measurement_contract']['measurement']['fit_vmin'] = .1
        with self.assertRaisesRegex(ValueError, 'acquisition'):
            holdout_from_repeat_windows(prior, [exports[0], incompatible])
        changed = copy.deepcopy(exports[0])
        window = changed['groups'][0]['windows'][0]
        changed_exposure = copy.deepcopy(changed)
        changed_exposure['groups'][0]['windows'][0]['readback_end']['exposure'] += .1
        with self.assertRaisesRegex(ValueError, 'camera exposure'):
            holdout_from_repeat_windows(prior, [changed_exposure])
        channel = next(iter(window['readback_end']['operating_condition_values']))
        window['readback_end']['operating_condition_values'][channel] += .1
        with self.assertRaisesRegex(ValueError, 'operating_readbacks_end.*condition changed'):
            validate_holdout(prior, holdout_from_repeat_windows(prior, [changed]))

    def test_error_calibration_checks_disjoint_currents_and_matches_k1(self):
        import test_multipoint_framework as framework_tests

        f = framework_tests.FrameworkTests()
        f.setUp()
        self.addCleanup(f.doCleanups)
        prior = f.reference_prior()
        paths = []
        for i, (current, k1) in enumerate(((.6, -.25), (1.4, -.25), (1.4, .25))):
            pvs = f.fixture.pvs
            f.fixture.values.update({pvs['s']:current, pvs['sr']:current, pvs['k']:k1})
            folder = f.fixture.directory/f'error-capture-{i}'
            capture = build_noise_capture(f.paras, f.variables, folder, physics_prior=prior,
                                          windows=10, interval_s=0., machine_options=f.options)
            self.assertEqual(capture.run()['status'], 'completed')
            paths.append(folder/'repeat_windows.json')
        self.assertFalse(f.fixture.writes)
        calibration = audit_holdout_files(prior, paths[:1], repeat_windows=True)
        validation = audit_holdout_files(prior, paths[1:], repeat_windows=True)
        prior_file = f.fixture.directory/'prior.json'
        prior_file.write_text(json.dumps(prior.to_dict()))
        output = f.fixture.directory/'error_report.json'
        result = subprocess.run([sys.executable, str(ROOT/'scripts/validate_emit_multipoint_prior_holdout.py'),
            str(prior_file), *map(str, paths[1:]), '--repeat-windows', '--error-calibration-repeat-windows',
            str(paths[0]), '--output', str(output)], capture_output=True, text=True)
        self.assertEqual(result.returncode, 0, result.stderr)
        report = json.loads(output.read_text())
        self.assertEqual(report['input_sha256']['error_calibration_repeat_windows'],
                         calibration['input_sha256']['repeat_windows'])
        estimate = report['error_calibration']
        self.assertEqual(estimate['calibration_window_count'], 10)
        self.assertEqual(estimate['unmatched_holdout_settings'], 1)
        matched, unmatched = estimate['settings']
        self.assertEqual(matched['calibration_settings_at_k1'], 1)
        residual = validation['settings'][0]['planes']['x']['mean_residual_mm']
        limit = abs(calibration['settings'][0]['planes']['x']['mean_residual_mm'])
        self.assertEqual(matched['planes']['x']['calibration_max_abs_mean_residual_mm'], limit)
        self.assertEqual(matched['planes']['x']['within_observed_error_range'], abs(residual) <= limit)
        self.assertIsNone(unmatched['planes']['x']['within_observed_error_range'])

        with self.assertRaisesRegex(ValueError, 'overlap archived optimization'):
            audit_holdout_files(prior, paths[1:], repeat_windows=True, error_calibration_paths=paths[:1],
                                optimization_ids={calibration['samples'][0]['measurement_id']})
        overlap = calibration['samples'][0]['window_interval_s']
        with self.assertRaisesRegex(ValueError, 'overlaps an archived optimization acquisition window'):
            audit_holdout_files(prior, paths[1:], repeat_windows=True, error_calibration_paths=paths[:1],
                                optimization_intervals=[overlap])
        with self.assertRaisesRegex(ValueError, 'observation ID'):
            compare_repeat_error_ranges(calibration, calibration)
        same_current = audit_holdout_files(prior, paths[1:2], repeat_windows=True)
        with self.assertRaisesRegex(ValueError, 'disjoint current vectors'):
            compare_repeat_error_ranges(same_current, audit_holdout_files(prior, paths[2:], repeat_windows=True))
        renamed = copy.deepcopy(calibration)
        for sample in renamed['samples']:
            sample['measurement_id'] += '-relabeled'
        with self.assertRaisesRegex(ValueError, 'windows overlap'):
            compare_repeat_error_ranges(calibration, renamed)
        renamed['repeat_window_acquisition']['image_processing_fingerprint'] = 'different'
        with self.assertRaisesRegex(ValueError, 'image acquisition settings'):
            compare_repeat_error_ranges(calibration, renamed)


if __name__ == '__main__':
    unittest.main()
