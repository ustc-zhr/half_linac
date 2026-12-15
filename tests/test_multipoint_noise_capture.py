"""Actual shared image acquisition at fixed settings, with all device I/O injected."""
from dataclasses import replace
import json
import time
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import test_multipoint_framework as framework_tests
from half_linac.src.apps.emit_measure.control import emittance_lock
from half_linac.src.apps.emit_measure.multipoint_framework import (
    build_noise_capture, CONTRACT_FILE, load_multipoint_experiment, monitor_settings,
)
from half_linac.src.apps.emit_measure.multipoint_noise import calibrate_noise, validate_noise_calibration
from half_linac.src.apps.emit_measure.optimization import ChargeConstraint


class NoiseCaptureTests(unittest.TestCase):
    def setUp(self):
        self.f = framework_tests.FrameworkTests(); self.f.setUp(); self.addCleanup(self.f.doCleanups)
        self.directory = self.f.fixture.directory/'noise'

    def build(self, **kwargs):
        return build_noise_capture(self.f.paras, self.f.variables, self.directory,
            solenoid_settle=0., windows=10, interval_s=0., machine_options=self.f.options, **kwargs)

    def test_full_windows_raw_frames_and_experiment_binding_with_zero_writes(self):
        capture = self.build()
        self.assertFalse(self.f.fixture.reads); self.assertFalse(self.f.fixture.writes)
        with self.assertRaisesRegex(RuntimeError, 'cannot write'):
            capture.machine.device.put('any', 1.)
        result = capture.run()
        self.assertEqual(result['status'], 'completed', result['error'])
        self.assertEqual(self.f.fixture.images, 30)
        self.assertFalse(self.f.fixture.writes)
        self.assertEqual(len(list((self.directory/'frames').rglob('*.npz'))), 30)
        self.assertEqual(len(result['records']), 10)
        self.assertTrue(all(r['readback_start'] == r['readback_end'] == result['initial'] for r in result['records']))
        export = json.loads((self.directory/'repeat_windows.json').read_text())
        self.assertEqual(calibrate_noise(export), capture.calibration)
        self.f.build()
        contract = json.loads((self.f.directory/CONTRACT_FILE).read_text())
        validate_noise_calibration(capture.calibration, contract)
        self.f.directory = self.f.fixture.directory/'with_measured_noise'
        workflow = self.f.build(noise_calibration=capture.calibration)
        self.assertEqual(workflow.config.numerical.noise_std_mm, capture.calibration['report']['noise_std_mm'])
        with self.assertRaises(FileExistsError):
            capture.run()
        self.assertEqual(self.f.fixture.images, 30)

    def dual_capture(self, *, fail_secondary=False, operating_conditions=None):
        def instantaneous_settings(paras, constraint):
            return dict(monitor_settings(paras, constraint), sample_interval_s=0.)

        self.f.options.pop('charge_samplers')
        with patch('half_linac.src.apps.emit_measure.multipoint_framework.monitor_settings',
                   side_effect=instantaneous_settings):
            capture = self.build(ict1_enabled=True, ict2_enabled=True, operating_conditions=operating_conditions)
        for name, sampler in capture.machine.samplers.items():
            increments = iter(range(30))
            invalid = fail_secondary and name == 'ict2'
            step = .001 if name == 'ict1' else .002

            def sample(*, reads=increments, step=step, scale=sampler.settings['scale'], invalid=invalid, **kwargs):
                index = next(reads)
                value = (.3+(index//3)*step)/scale
                return dict(timestamp=time.time(), value=value, severity=2 if invalid else 0, status=0)

            sampler.pv = SimpleNamespace(get_with_metadata=sample)
        return capture

    def test_dual_charge_windows_are_aligned_and_report_repeat_window_noise(self):
        capture = self.dual_capture()
        result = capture.run()
        self.assertEqual(result['status'], 'completed', result['error'])
        self.assertFalse(self.f.fixture.writes)
        self.assertEqual(self.f.fixture.images, 30)
        for record in result['records']:
            self.assertEqual(record['point']['ict1_window_id'], record['id'])
            self.assertEqual(record['readback_start'], record['readback_end'])
            self.assertEqual(record['charge']['ict1']['status'], 'valid')
            self.assertEqual(record['charge']['ict2']['status'], 'valid')
            self.assertTrue(all(w['completed'] for w in record['charge_windows'].values()))
        export = json.loads((self.directory/'repeat_windows.json').read_text())
        self.assertNotIn('retention', export['charge_settings']['ict1'])
        self.assertNotIn('minimum_nc', export['charge_settings']['ict2'])
        replay = calibrate_noise(export)
        self.assertEqual(replay, capture.calibration)
        std = replay['report']['charge_window_std_nc']
        self.assertAlmostEqual(std['ict1'], .001*(55/6)**.5)
        self.assertAlmostEqual(std['ict2'], 2*std['ict1'])
        from scripts.diagnose_emit_multipoint_window_noise import diagnose
        signals = diagnose(export,[2])['groups'][0]['signals']
        self.assertEqual(set(signals),{'x','ict1','ict2'})
        for name in ('ict1','ict2'):
            self.assertEqual(signals[name]['unit'],'nC')
            self.assertAlmostEqual(signals[name]['single_window_sd'],std[name])
            self.assertGreater(signals[name]['signed_half_difference'],0.)
        self.assertAlmostEqual(signals['ict1']['averaging']['2']['alignments'][0]['averaged_sd']*2,
                               signals['ict2']['averaging']['2']['alignments'][0]['averaged_sd'])
        samples = export['groups'][0]['windows'][0]['charge_windows']['ict2']['samples']
        samples[1]['source_timestamp'] = samples[0]['source_timestamp']
        with self.assertRaisesRegex(ValueError, 'ICT2.*reused timestamps'):
            calibrate_noise(export)

    def test_invalid_second_monitor_keeps_raw_window_and_does_not_calibrate(self):
        capture = self.dual_capture(fail_secondary=True)
        result = capture.run()
        self.assertEqual(result['status'], 'failed')
        self.assertIn('ICT2 noise window failed', result['error'])
        record = result['records'][0]
        self.assertEqual(record['charge']['ict1']['status'], 'valid')
        self.assertEqual(len(record['charge_windows']['ict2']['samples']), 3)
        self.assertFalse((self.directory/'noise_calibration.json').exists())
        self.assertFalse(self.f.fixture.writes)

    def test_matching_calibration_sets_separate_charge_floors_for_training_and_prediction(self):
        capture = self.dual_capture(operating_conditions=self.f.conditions)
        self.assertEqual(capture.run()['status'], 'completed')
        calibration = capture.calibration
        expected = calibration['report']['charge_window_std_nc']
        self.f.options['charge_samplers'] = self.f.machine.samplers
        choices = dict(noise_calibration=calibration, ict1_constraint=ChargeConstraint(minimum_nc=.8),
                       ict2_constraint=ChargeConstraint(element_id='ICT02', retention=.9))

        def settings(paras, constraint):
            return dict(monitor_settings(paras, constraint), sample_interval_s=0.)

        with patch('half_linac.src.apps.emit_measure.multipoint_framework.monitor_settings',
                   side_effect=lambda p, c: dict(settings(p,c), sample_interval_s=1.)):
            with self.assertRaisesRegex(ValueError, 'ICT1.*charge acquisition settings'):
                self.f.build(**choices)
        self.assertFalse(self.f.maps)
        self.assertFalse(self.f.fixture.writes)
        with patch('half_linac.src.apps.emit_measure.multipoint_framework.monitor_settings', side_effect=settings):
            workflow = self.f.build(**choices)
        config = workflow.config.charge_settings
        self.assertEqual({name: setting['repeat_window_sd_nc'] for name, setting in config.items()}, expected)
        self.assertEqual(config['ict1']['minimum_nc'], .8)
        self.assertEqual(config['ict2']['retention'], .9)
        result = workflow.run()
        self.assertEqual(result['status'], 'completed', result['error'])
        self.assertEqual({name: limit.noise_std_nc for name, limit in workflow.core.charge_limits.items()}, expected)
        self.assertTrue(workflow.core.observations)
        for row in workflow.core.observations:
            self.assertEqual(row.charge_errors_nc, expected)
        with self.assertRaisesRegex(ValueError, 'ICT1.*charge acquisition settings'):
            load_multipoint_experiment(self.f.context, self.f.directory, machine_options=self.f.options)
        recovery = load_multipoint_experiment(self.f.context, self.f.directory,
                                               machine_options=self.f.options, recovery_only=True)
        self.assertTrue(recovery.machine.recovery_only)
        with patch('half_linac.src.apps.emit_measure.multipoint_framework.monitor_settings', side_effect=settings):
            reopened = load_multipoint_experiment(self.f.context, self.f.directory, machine_options=self.f.options)
        self.assertEqual(reopened.core.to_checkpoint(), workflow.core.to_checkpoint())

        ordinary_dir = self.f.directory
        self.f.directory = self.f.fixture.directory/'calibrated_physics'
        self.f.config = replace(self.f.config, model_mode='physics_mean')
        with patch('half_linac.src.apps.emit_measure.multipoint_framework.monitor_settings', side_effect=settings):
            enhanced = self.f.build(physics_prior=self.f.reference_prior(), **choices)
        enhanced_result = enhanced.run()
        self.assertEqual(enhanced_result['status'], 'completed', enhanced_result['error'])
        self.assertEqual({name: limit.noise_std_nc for name, limit in enhanced.core.charge_limits.items()}, expected)
        from scripts.compare_emit_multipoint_experiments import compare_runs
        report = compare_runs(ordinary_dir, self.f.directory)
        self.assertTrue(report['pairing_passed'], report['pairing_checks'])

        path = self.f.directory/CONTRACT_FILE
        contract = json.loads(path.read_text())
        contract['config']['charge_settings_json'] = json.dumps({
            **config, 'ict2': dict(config['ict2'], repeat_window_sd_nc=.001)})
        path.write_text(json.dumps(contract))
        with self.assertRaisesRegex(ValueError, 'Archived charge noise differs'):
            load_multipoint_experiment(self.f.context, self.f.directory, machine_options=self.f.options)

    def test_cancel_mid_window_retains_raw_data_without_calibration_or_motion(self):
        capture = self.build()
        capture.frame_progress = lambda payload: capture.request_cancel()
        result = capture.run()
        self.assertEqual(result['status'], 'cancelled')
        self.assertEqual(result['records'][-1]['state'], 'interrupted')
        self.assertTrue(list((self.directory/'frames').rglob('*.npz')))
        self.assertFalse((self.directory/'noise_calibration.json').exists())
        self.assertFalse(self.f.fixture.writes)
        with self.assertRaisesRegex(ValueError, 'did not complete'):
            calibrate_noise(json.loads((self.directory/'repeat_windows.json').read_text()))

    def test_drift_bad_images_and_missing_readback_stop_without_restoration_writes(self):
        for mode in ('current', 'exposure', 'bad_image', 'disconnected'):
            with self.subTest(mode=mode):
                self.f.fixture.images = 0
                self.f.fixture.values[self.f.fixture.pvs['sr']] = 1.
                self.f.fixture.values['exposure'] = 1.
                self.directory = self.f.fixture.directory/mode
                original = self.f.fixture.get
                def get(pv, **kwargs):
                    result = original(pv, **kwargs)
                    if pv == self.f.fixture.pvs['image']:
                        if mode == 'current': self.f.fixture.values[self.f.fixture.pvs['sr']] = 1.1
                        elif mode == 'exposure': self.f.fixture.values['exposure'] = 2.
                        elif mode == 'disconnected': self.f.fixture.values[self.f.fixture.pvs['sr']] = None
                        else: return None
                    return result
                self.f.options['get'] = get
                capture = self.build(); result = capture.run()
                self.assertEqual(result['status'], 'failed')
                self.assertEqual(len(result['records']), 1)
                self.assertFalse((self.directory/'noise_calibration.json').exists())
                self.assertFalse(self.f.fixture.writes)
                if mode != 'bad_image':
                    self.assertTrue(list((self.directory/'frames').rglob('*.npz')))

    def test_time_limit_initial_domain_and_shared_lease(self):
        with emittance_lock('half', 'real'):
            with self.assertRaises(Exception):
                self.build()
        self.assertFalse(self.f.fixture.reads)
        capture = self.build(max_minutes=1e-12)
        result = capture.run()
        self.assertEqual(result['status'], 'time_limit')
        self.assertFalse(result['records']); self.assertEqual(self.f.fixture.images, 0)
        self.directory = self.f.fixture.directory/'out_of_domain'
        self.f.fixture.values[self.f.fixture.pvs['k']] = 2.
        capture = self.build(); result = capture.run()
        self.assertEqual(result['status'], 'failed')
        self.assertFalse(result['records']); self.assertEqual(self.f.fixture.images, 0)
        self.assertFalse(self.f.fixture.writes)

    def test_cancel_interrupts_inter_window_wait(self):
        from threading import Timer
        capture = self.build()
        capture.interval_s = 100.
        def progress(state):
            if len(state['records']) == 1 and state['records'][0]['state'] == 'observed':
                Timer(.03, capture.request_cancel).start()
        capture.progress = progress
        start = time.monotonic(); result = capture.run()
        self.assertEqual(result['status'], 'cancelled')
        self.assertLess(time.monotonic()-start, 2.)
        self.assertEqual(self.f.fixture.images, 3)
        self.assertFalse(self.f.fixture.writes)

    def test_preparation_cancellation_has_no_capture_directory(self):
        self.f.paras.defer_measurement_prepare = True
        prepared = []
        def prepare(paras):
            prepared.append(True)
        def check():
            if prepared:
                raise RuntimeError('cancelled during preparation')
        with self.assertRaisesRegex(RuntimeError, 'cancelled'):
            self.build(prepare=prepare, check=check)
        self.assertEqual(prepared, [True])
        self.assertFalse(self.directory.exists())
        self.assertFalse(self.f.fixture.reads); self.assertFalse(self.f.fixture.writes)


if __name__ == '__main__':
    unittest.main()
