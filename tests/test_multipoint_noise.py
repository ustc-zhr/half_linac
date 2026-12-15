"""Repeat-window calibration and experiment binding with injected devices only."""
from copy import deepcopy
import hashlib
import json
import unittest
from unittest.mock import patch

import numpy as np

import test_multipoint_framework as framework_tests
from half_linac.src.apps.emit_measure.algorithms.multipoint_bax.profiles import experiment_config
from half_linac.src.apps.emit_measure.multipoint_framework import CONTRACT_FILE, load_multipoint_experiment
from half_linac.src.apps.emit_measure.multipoint_noise import (
    calibrate_noise, export_template, validate_noise_calibration,
)


def repeated_export(contract):
    data = export_template(contract, 1.)
    data['source'] = 'Synthetic repeat windows for offline tests; not machine calibration'
    # Every window has exactly the same internal SEM; noise comes from BETWEEN windows.
    offsets = np.array([-.02, .01, -.01, .02, 0., -.02, .01, -.01, .02, 0.])
    for g, k1 in enumerate((-.5, .5)):
        windows = []
        for i, delta in enumerate(offsets):
            frames = [dict(sigx=.4+delta+epsilon, sigy=.5+2*delta+epsilon,
                           quality={p: {'usable': True} for p in ('x', 'y')},
                           raw_path=f'synthetic/g{g}/w{i}/frame{j}.npz')
                      for j, epsilon in enumerate((-.003, 0., .003))]
            windows.append(dict(id=f'{g}-{i}', started_at=1000+g*100+i*3,
                finished_at=1001+g*100+i*3,
                point=dict(k1=k1, method=contract['measurement_contract']['measurement']['method'], frames=frames)))
        data['groups'].append(dict(current_a=[1.], k1=k1, windows=windows))
    return data


class NoiseCalibrationTests(unittest.TestCase):
    def fixture(self):
        f = framework_tests.FrameworkTests(); f.setUp(); self.addCleanup(f.doCleanups)
        f.build(target='xy')
        self.contract = json.loads((f.directory/CONTRACT_FILE).read_text())
        f.directory = f.fixture.directory/'calibrated'
        return f

    def test_estimates_between_window_sd_not_frame_sem_or_sem_of_mean(self):
        self.fixture()
        export = repeated_export(self.contract)
        result = calibrate_noise(export)
        expected = 2*np.std([-.02, .01, -.01, .02, 0.]*2, ddof=1)
        self.assertAlmostEqual(result['report']['noise_std_mm'], expected)
        self.assertAlmostEqual(validate_noise_calibration(result, self.contract), expected)
        self.assertEqual(result['report']['window_count'], 20)
        self.assertEqual(result['report']['freshness'], 'timed_unverified')
        changed = deepcopy(result); changed['report']['noise_std_mm'] /= 10
        with self.assertRaisesRegex(ValueError, 'changed'):
            validate_noise_calibration(changed)

    def test_cli_template_compile_and_no_overwrite(self):
        from scripts.calibrate_emit_multipoint_noise import main
        f = self.fixture()
        template = f.fixture.directory/'template.json'
        contract_path = f.fixture.directory/'framework'/CONTRACT_FILE
        with patch('sys.argv', ['calibrate', str(contract_path), '--template', '--exposure', '1', '--output', str(template)]):
            main()
        self.assertEqual(json.loads(template.read_text())['groups'], [])
        source = f.fixture.directory/'windows.json'
        source.write_text(json.dumps(repeated_export(self.contract)))
        output = f.fixture.directory/'noise.json'
        with patch('sys.argv', ['calibrate', str(source), '--output', str(output)]):
            main()
            before = output.read_bytes()
            with self.assertRaises(FileExistsError):
                main()
        self.assertEqual(before, output.read_bytes())
        validate_noise_calibration(json.loads(before), self.contract)
        self.assertFalse(f.fixture.reads); self.assertFalse(f.fixture.writes)

    def test_window_averaging_diagnostic_validates_archive_and_uses_time_order(self):
        from scripts.diagnose_emit_multipoint_window_noise import diagnose, main

        f = self.fixture()
        export = repeated_export(self.contract)
        group = export['groups'][0]
        group['windows'].reverse()
        report = diagnose(export, [2, 4, 18])
        means = np.asarray(calibrate_noise(export)['report']['groups'][0]['planes']['x']['window_means_mm'])
        x = report['groups'][0]['signals']['x']
        two = x['averaging']['2']['alignments'][0]
        self.assertEqual(two['disjoint_averages'],5)
        self.assertAlmostEqual(two['averaged_sd'],np.std(means.reshape(5,2).mean(axis=1),ddof=1))
        self.assertAlmostEqual(two['equivalent_independent_windows'],(np.std(means,ddof=1)/two['averaged_sd'])**2)
        self.assertEqual(x['averaging']['18']['alignments'],[])
        self.assertIsNone(x['averaging']['18']['averaged_sd_across_alignments'])
        self.assertEqual(report['groups'][0]['gap_between_windows_s']['maximum'],2.)
        self.assertEqual(report['groups'][0]['elapsed_span_of_contiguous_averages_s']['4']['median'],10.)

        original=calibrate_noise(export)
        source=f.fixture.directory/'calibration.json'
        source.write_text(json.dumps(original))
        destination=f.fixture.directory/'averaging.json'
        with patch('sys.argv',['diagnose',str(source),'--output',str(destination),'--windows-per-average','2','4','18']):
            main()
            before=destination.read_bytes()
            with self.assertRaises(FileExistsError):
                main()
        self.assertEqual(destination.read_bytes(),before)
        self.assertEqual(json.loads(before),{**report,'input_sha256':hashlib.sha256(source.read_bytes()).hexdigest()})
        tampered=deepcopy(original)
        tampered['report']['noise_std_mm']*=2
        with self.assertRaisesRegex(ValueError,'changed'):
            diagnose(tampered,[2])
        self.assertFalse(f.fixture.reads)
        self.assertFalse(f.fixture.writes)

    def test_rejects_unusable_reused_overlapping_or_insufficient_data(self):
        self.fixture()
        base = repeated_export(self.contract)
        changes = (
            lambda d: d['groups'][0]['windows'].pop(),
            lambda d: d['groups'][1]['windows'][0].update(id='0-0'),
            lambda d: d['groups'][0]['windows'][1].update(started_at=1000.5),
            lambda d: d['groups'][0]['windows'][0]['point'].update(k1=0.),
            lambda d: d['groups'][0]['windows'][0]['point']['frames'].pop(),
            lambda d: d['groups'][0]['windows'][0]['point']['frames'][0]['quality']['x'].update(usable=False),
            lambda d: d['groups'][0]['windows'][0]['point']['frames'][0].update(sigx=float('nan')),
            lambda d: d['groups'][0]['windows'][1]['point']['frames'][0].update(raw_path='synthetic/g0/w0/frame0.npz'),
            lambda d: d.update(exposure=None),
        )
        for change in changes:
            with self.subTest(change=change):
                bad = deepcopy(base); change(bad)
                with self.assertRaises(ValueError):
                    calibrate_noise(bad)
        for group in base['groups']:
            for window in group['windows']:
                for frame in window['point']['frames']:
                    frame.update(sigx=.4, sigy=.5)
        with self.assertRaisesRegex(ValueError, 'Zero'):
            calibrate_noise(base)
        # Identical decimal values can produce a tiny nonzero std through rounding.
        base['context']['domain']['target'] = 'x'
        with self.assertRaisesRegex(ValueError, 'Zero'):
            calibrate_noise(base)

    def test_binds_camera_energy_domain_and_model_but_not_optimizer(self):
        self.fixture()
        result = calibrate_noise(repeated_export(self.contract))
        optimizer = deepcopy(self.contract)
        optimizer['config']['numerical'].update(seed=99, model_mode='physics_mean', query_budget=100)
        validate_noise_calibration(result, optimizer)
        changes = (
            lambda c: c['measurement_contract']['measurement'].update(samples=5),
            lambda c: c['measurement_contract']['measurement'].update(background_sha256='changed'),
            lambda c: c['measurement_contract']['measurement'].update(roi=None),
            lambda c: c['domain'].update(energy_mev=51.),
            lambda c: c.update(model_checks={'different_setting': 1.}),
            lambda c: c['variables'][0].update(element_id='SS02'),
        )
        for change in changes:
            with self.subTest(change=change):
                bad = deepcopy(self.contract); change(bad)
                with self.assertRaisesRegex(ValueError, 'does not match'):
                    validate_noise_calibration(result, bad)

    def test_calibrated_experiment_restores_and_reloads_embedded_source_without_io(self):
        f = self.fixture()
        calibration = calibrate_noise(repeated_export(self.contract))
        f.config = experiment_config('paper_v5_adapted', base=f.config)
        workflow = f.build(target='xy', noise_calibration=calibration)
        self.assertEqual(workflow.config.numerical.noise_std_mm, calibration['report']['noise_std_mm'])
        self.assertFalse(f.fixture.reads); self.assertFalse(f.fixture.writes)
        result = workflow.run()
        # This fixture has a K1-independent Y width and a very short budget.
        # Retain its invalid-reconstruction result rather than tune noise to force success.
        self.assertEqual(result['status'], 'no_valid_recommendation', result['error'])
        self.assertFalse(result['confirmed_improvement'])
        self.assertEqual(result['restoration_status'], 'succeeded')
        f.fixture.reads.clear(); f.fixture.writes.clear()
        loaded = load_multipoint_experiment(f.context, f.directory, machine_options=f.options)
        self.assertEqual(loaded.config, workflow.config)
        self.assertFalse(f.fixture.reads); self.assertFalse(f.fixture.writes)
        contract = json.loads((f.directory/CONTRACT_FILE).read_text())
        self.assertEqual(contract['noise_calibration'], calibration)

    def test_exposure_mismatch_stops_before_motion_and_recovery_can_ignore_exposure(self):
        f = self.fixture()
        calibration = calibrate_noise(repeated_export(self.contract))
        workflow = f.build(target='xy', noise_calibration=calibration)
        f.fixture.values['exposure'] = 2.
        result = workflow.run()
        self.assertEqual(result['status'], 'failed')
        self.assertEqual(result['cost']['attempted_points'], 0)
        self.assertIsNone(workflow.initial)
        self.assertFalse(f.fixture.writes)
        # Emulate an interrupted motion with the original exposure for recovery.
        f.fixture.values['exposure'] = 1.
        workflow.initial = workflow.machine.snapshot()
        workflow.machine.prepare(workflow.initial, f.directory)
        workflow.machine.apply_current((.8,), lambda: None)
        workflow.restoration_status = 'pending'; workflow.save()
        f.fixture.values['exposure'] = None
        recovery = load_multipoint_experiment(f.context, f.directory, recovery_only=True, machine_options=f.options)
        recovery.manual_move()
        self.assertEqual(recovery.restoration_status, 'succeeded')


if __name__ == '__main__':
    unittest.main()
