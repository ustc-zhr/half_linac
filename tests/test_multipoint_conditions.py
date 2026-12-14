"""Model condition binding, drift rejection and camera/RF-independent recovery."""
from copy import deepcopy
from dataclasses import replace
import json
import unittest

import test_multipoint_framework as framework_tests
from test_multipoint_noise import repeated_export
from half_linac.src.apps.emit_measure.algorithms.multipoint_bax import FrozenTransportPrior
from half_linac.src.apps.emit_measure.multipoint_conditions import (
    SCHEMA, check_conditions, resolve_conditions, validate_conditions,
)
from half_linac.src.apps.emit_measure.multipoint_framework import (
    CONTRACT_FILE, build_noise_capture, load_multipoint_experiment,
)
from half_linac.src.apps.emit_measure.multipoint_noise import calibrate_noise
from half_linac.src.shared.machine_profile import resolve_channel


class OperatingConditionTests(unittest.TestCase):
    def setUp(self):
        self.f = framework_tests.FrameworkTests(); self.f.setUp(); self.addCleanup(self.f.doCleanups)
        self.pv = resolve_channel(self.f.context, 'SS02', 'current_readback')

    def prior(self, *, conditions=True):
        return self.f.reference_prior(conditions=conditions)

    def test_schema_resolution_rejects_missing_units_aliases_and_moving_devices(self):
        valid = self.f.conditions
        mutations = (
            lambda s: s['checks'][0].update(absolute_tolerance=-1),
            lambda s: s['checks'][0].update(value=float('nan')),
            lambda s: s['checks'][0].update(value=True),
            lambda s: s['checks'][0].update(units='A'),
            lambda s: s['checks'][0].update(pv='guessed-pv'),
            lambda s: s['checks'].append(deepcopy(s['checks'][0])),
            lambda s: s['checks'][0].update(period=.01),
        )
        for mutate in mutations:
            with self.subTest(mutate=mutate):
                bad = deepcopy(valid); mutate(bad)
                with self.assertRaises(ValueError): validate_conditions(bad)
        for element, channel, message in [('SS01', 'current_readback', 'tuning'), ('QT02', 'K1', 'tuning')]:
            bad = deepcopy(valid); bad['checks'][0].update(element_id=element, channel=channel)
            with self.assertRaisesRegex(ValueError, message):
                resolve_conditions(self.f.context, bad, {'SS01', 'QT02'})
        alias = deepcopy(valid); alias['checks'].append(dict(alias['checks'][0], channel='readback'))
        with self.assertRaisesRegex(ValueError, 'duplicate PV'):
            resolve_conditions(self.f.context, alias, {'SS01', 'QT02'})
        missing = deepcopy(valid); missing['checks'][0]['channel'] = 'missing'
        with self.assertRaises(Exception): resolve_conditions(self.f.context, missing, {'SS01', 'QT02'})
        self.assertFalse(self.f.fixture.reads); self.assertFalse(self.f.fixture.writes)

    def test_explicit_periodic_phase_and_finite_scalar_checks(self):
        spec = dict(schema=SCHEMA, source='Injected phase test', checks=[dict(
            element_id='LLRF01', channel='phase_readback', value=179.99,
            absolute_tolerance=.05, period=360., units='native_pv')])
        bound = resolve_conditions(self.f.context, spec, {'SS01', 'QT02'})
        actual = check_conditions(bound, lambda pv: -180.)
        self.assertEqual(list(actual.values()), [-180.])
        for value in (-170., float('nan'), float('inf')):
            with self.subTest(value=value), self.assertRaisesRegex(RuntimeError, 'Operating condition changed'):
                check_conditions(bound, lambda pv: value)

    def test_new_physics_prior_requires_conditions_and_checks_before_motion(self):
        f = self.f; f.config = replace(f.config, model_mode='physics_mean')
        with self.assertRaisesRegex(ValueError, 'operating conditions'):
            f.build(physics_prior=self.prior(conditions=False))
        self.assertFalse(f.fixture.reads); self.assertFalse(f.fixture.writes)
        workflow = f.build(physics_prior=self.prior())
        f.fixture.values[self.pv] = 1.1
        result = workflow.run()
        self.assertEqual(result['status'], 'failed')
        self.assertIn('Operating condition changed', result['error'])
        self.assertIsNone(result['initial']); self.assertEqual(len(result['records']), 0)
        self.assertFalse(f.fixture.writes)

    def test_drift_stops_measurement_but_restores_only_owned_devices(self):
        f = self.f
        original = f.fixture.get
        def get(pv, **kwargs):
            value = original(pv, **kwargs)
            if pv == f.fixture.pvs['image']:
                f.fixture.values[self.pv] = None
            return value
        f.options['get'] = get
        workflow = f.build(operating_conditions=f.conditions)
        result = workflow.run()
        self.assertEqual(result['status'], 'failed')
        self.assertEqual(result['restoration_status'], 'succeeded')
        self.assertFalse(result['confirmed_improvement'])
        self.assertEqual(f.fixture.values[f.fixture.pvs['s']], 1.)
        self.assertEqual(f.fixture.values[f.fixture.pvs['k']], 0.)
        self.assertIsNone(f.fixture.values[self.pv])
        self.assertTrue(all(pv in (f.fixture.pvs['s'], f.fixture.pvs['k']) for pv, _ in f.fixture.writes))
        self.assertIn('operating_condition_values', result['initial'])

    def test_rf_mapping_change_blocks_reload_but_not_restore_only(self):
        f = self.f
        f.conditions['checks'][0].update(element_id='LLRF01', channel='phase_readback', value=30.)
        pv = resolve_channel(f.context, 'LLRF01', 'phase_readback')
        f.fixture.values[pv] = 30.
        workflow = f.build(operating_conditions=f.conditions)
        workflow.initial = workflow.machine.snapshot()
        workflow.machine.prepare(workflow.initial, f.directory)
        workflow.machine.apply_current((.8,), lambda: None)
        workflow.restoration_status = 'pending'; workflow.save()
        context = deepcopy(f.context)
        context.profile.get_element('LLRF01').channels['phase_readback']['real'] = 'changed-map'
        f.fixture.reads.clear(); f.fixture.writes.clear()
        with self.assertRaisesRegex(ValueError, 'mapping changed'):
            load_multipoint_experiment(context, f.directory, machine_options=f.options)
        self.assertFalse(f.fixture.reads); self.assertFalse(f.fixture.writes)
        recovery = load_multipoint_experiment(context, f.directory, recovery_only=True, machine_options=f.options)
        self.assertFalse(f.fixture.reads)
        f.fixture.values[pv] = None
        recovery.manual_move()
        self.assertEqual(recovery.restoration_status, 'succeeded')
        self.assertNotIn(pv, f.fixture.reads); self.assertNotIn('changed-map', f.fixture.reads)

    def test_calibration_carries_identical_conditions_into_both_modes(self):
        f = self.f
        capture = build_noise_capture(f.paras, f.variables, f.fixture.directory/'noise',
            physics_prior=self.prior(), solenoid_settle=0., windows=10, interval_s=0., machine_options=f.options)
        self.assertEqual(capture.run()['status'], 'completed')
        calibration = capture.calibration
        bindings = []
        for mode in ('ordinary', 'physics_mean'):
            f.config = replace(f.config, model_mode=mode)
            f.directory = f.fixture.directory/mode
            workflow = f.build(noise_calibration=calibration, physics_prior=self.prior() if mode == 'physics_mean' else None)
            bindings.append(workflow.machine.operating_conditions)
            self.assertEqual(workflow.config.numerical.noise_std_mm, calibration['report']['noise_std_mm'])
        self.assertEqual(bindings[0], bindings[1])
        f.directory = f.fixture.directory/'mismatch'
        bad = deepcopy(f.conditions); bad['checks'][0]['value'] = 2.
        with self.assertRaisesRegex(ValueError, 'disagree'):
            f.build(physics_prior=self.prior(), operating_conditions=bad, noise_calibration=calibration)
        self.assertFalse(f.fixture.writes)

    def test_legacy_gate_prevents_new_actions_without_device_io(self):
        workflow = self.f.build()
        workflow.request_pause(); workflow.run()
        workflow.initial = dict(current_a=[1.], scan_k1=0., quad_current_a=0., quad_readback_a=0., exposure=1.)
        workflow.confirmed_improvement = True; workflow.restoration_status = 'succeeded'; workflow.save()
        workflow.machine.operating_conditions_required = True
        self.f.fixture.reads.clear(); self.f.fixture.writes.clear()
        with self.assertRaisesRegex(RuntimeError, 'view/restore only'): workflow.run()
        with self.assertRaisesRegex(RuntimeError, 'view/restore only'): workflow.manual_move(apply_verified=True)
        self.assertFalse(self.f.fixture.reads); self.assertFalse(self.f.fixture.writes)


if __name__ == '__main__':
    unittest.main()
