"""Frozen application factory and recovery with real mappings / injected PVs."""
from dataclasses import replace
import copy
import json
from types import SimpleNamespace
import unittest
from unittest.mock import Mock

import numpy as np

import test_multipoint_machine as machine_tests
from half_linac.src.apps.emit_measure.algorithms.multipoint_bax import Domain, FrozenTransportPrior
from half_linac.src.apps.emit_measure.algorithms.multipoint_bax.profiles import experiment_config
from half_linac.src.apps.emit_measure.control import emittance_lock
from half_linac.src.apps.emit_measure.multipoint_framework import (
    CONTRACT_FILE, build_multipoint_experiment, build_noise_capture, load_multipoint_experiment,
)
from half_linac.src.apps.emit_measure.optimization import ChargeConstraint, OptimizationVariable
from half_linac.src.shared.beam_diagnostics.roi import ImageROI
from scripts.benchmark_emit_multipoint_bax_prior import frozen_prior
from scripts.compare_emit_multipoint_experiments import compare_runs


class FrameworkTests(unittest.TestCase):
    def setUp(self):
        self.fixture = machine_tests.MachineAdapterTests()
        self.fixture.setUp()
        self.addCleanup(self.fixture.doCleanups)
        self.experiment, self.machine = self.fixture.make()
        f, m = self.fixture, self.machine
        self.context = f.context
        from half_linac.src.shared.machine_profile import resolve_channel
        from half_linac.src.apps.emit_measure.multipoint_conditions import SCHEMA
        self.conditions = dict(schema=SCHEMA, source='Injected fixed SS02 test value; not a machine model', checks=[
            dict(element_id='SS02', channel='current_readback', value=1., absolute_tolerance=.01, units='native_pv')])
        f.values[resolve_channel(self.context, 'SS02', 'current_readback')] = 1.
        self.directory = f.directory/'framework'
        measurement = replace(m.measurement, background=np.zeros((64, 64)), roi=ImageROI(0, 0, 64, 64))
        self.paras = SimpleNamespace(app_context=f.context, defer_measurement_prepare=False,
            scan_strategy='grid', k1_from=-1., k1_end=1., k1_mode='absolute', k1_unit='1/m^2', k1_steps=5,
            restore_quad=SimpleNamespace(initial_k1=0.), quad_name='QT02', flag_name='PRF07', EnergyMeV=50.,
            model_line='test', model_elements=[], model_lattice_overrides={}, model_snapshot_metadata={},
            flagImagePV=measurement.image_pv, flag_pixel_shape=measurement.pixel_shape,
            flag_image_extent=measurement.extent, samples=3, settle_time=0., sample_interval=0.,
            roi=measurement.roi, background_image=measurement.background, flagExposurePV='exposure')
        self.options = dict(get=f.get, put=f.put, charge_samplers={})
        self.variables = (OptimizationVariable('SS01', 0., 2.),)
        self.config = replace(self.experiment.config.numerical, query_budget=22)
        self.maps = []

    def backend(self, *args, **kwargs):
        def get_map(start, end, *, k1, **options):
            self.maps.append(k1)
            a = np.eye(4)
            a[0, :2] = (1-k1, 1.)
            a[2, 2:] = (1+k1, 1.)
            return a
        return SimpleNamespace(get_map=get_map)

    def build(self, **kwargs):
        return build_multipoint_experiment(self.paras, self.variables, self.directory,
            numerical=self.config, solenoid_settle=0., machine_options=self.options,
            backend_factory=self.backend, **kwargs)

    def reference_prior(self, domain=None, *, conditions=True):
        """Independent beam-matrix interface fixture, with fully injected I/O.

        This is not the benchmark/model prior and is not a measured machine
        artifact. The forbidden model-prior path is tested separately below.
        """
        domain = domain or self.machine.domain
        axes = [[0., 1.], [0., .5, 1.]]
        rows = {}
        for plane in domain.planes:
            k1 = np.linspace(*domain.k1_bounds, 3)
            a = 1+(-1 if plane == 'x' else 1)*k1
            table = np.column_stack([a, np.ones(3), np.zeros(3), np.zeros(3)])
            if plane == 'y':
                table = table[:, [2, 3, 0, 1]]
            rows[plane] = np.broadcast_to(table, (2, 3, 4)).copy()
        provenance = dict(source='Independent reference covariance fixture; injected I/O only, not measured machine data',
                          machine_id='half', variables=['SS01'], quad='QT02', screen='PRF07')
        if conditions:
            provenance['operating_conditions'] = self.conditions
        return FrozenTransportPrior(domain, axes, rows, np.eye(4)*4e-8,
                                    model_id='test-reference-beam-matrix', provenance=provenance)

    def test_freeze_resume_without_model_or_camera_reads_and_detect_contract_drift(self):
        workflow = self.build()
        self.assertEqual(len(self.maps), 5)
        self.assertFalse(self.fixture.reads)
        self.assertFalse(self.fixture.writes)
        workflow.request_pause()
        self.assertEqual(workflow.run()['status'], 'paused')
        loaded = load_multipoint_experiment(self.context, self.directory, machine_options=self.options)
        self.assertFalse(self.fixture.reads)
        self.assertEqual(loaded.objective.fingerprint, workflow.objective.fingerprint)
        self.assertEqual(loaded.machine.measurement.roi, self.paras.roi)
        result = loaded.run()
        self.assertEqual(result['status'], 'completed', result['error'])
        self.assertEqual(result['restoration_status'], 'succeeded')
        self.assertEqual(self.fixture.images, 3*len(loaded.records))
        self.assertEqual(len(self.maps), 5)
        path = self.directory/CONTRACT_FILE
        contract = json.loads(path.read_text())
        contract['projections']['x'][0][0] += .01
        path.write_text(json.dumps(contract))
        with self.assertRaisesRegex(ValueError, 'identity changed'):
            load_multipoint_experiment(self.context, self.directory, machine_options=self.options)

    def test_legacy_archive_keeps_all_frames_on_resume(self):
        from half_linac.src.apps.emit_measure.multipoint_framework import _objective
        from half_linac.src.apps.emit_measure.algorithms.multipoint_bax.types import fingerprint
        workflow = self.build()
        workflow.request_pause()
        self.assertEqual(workflow.run()['status'], 'paused')
        path = self.directory/CONTRACT_FILE
        contract = json.loads(path.read_text())
        data = json.loads(workflow.path.read_text())
        for saved in (contract, data):
            saved['config'].pop('raw_frame_policy')
        data['config_fingerprint'] = fingerprint(data['config'])
        data['objective_fingerprint'] = _objective(contract).fingerprint
        path.write_text(json.dumps(contract))
        workflow.path.write_text(json.dumps(data))
        loaded = load_multipoint_experiment(self.context, self.directory, machine_options=self.options)
        self.assertEqual(loaded.config.raw_frame_policy, 'all')
        self.assertEqual(loaded.run()['status'], 'completed')
        self.assertEqual(len(list(self.directory.rglob('*.npz'))), self.fixture.images)
        reopened = load_multipoint_experiment(self.context, self.directory, machine_options=self.options)
        self.assertEqual(reopened.config.raw_frame_policy, 'all')

    def test_unknown_frame_policy_is_rejected_before_preparation(self):
        self.paras.defer_measurement_prepare = True
        prepare = Mock()
        with self.assertRaisesRegex(ValueError, 'raw frame policy'):
            self.build(raw_frame_policy='invalid', prepare=prepare)
        prepare.assert_not_called()

    def test_recovery_ignores_lost_background_and_camera_but_checks_device_identity(self):
        workflow = self.build()
        workflow.initial = workflow.machine.snapshot()
        workflow.machine.prepare(workflow.initial, self.directory)
        workflow.machine.apply_current((.8,), lambda: None)
        workflow.machine.quad.move(.3, lambda: None)
        workflow.restoration_status = 'pending'; workflow.save()
        (self.directory/'background.npy').unlink()
        self.fixture.values['exposure'] = None
        self.fixture.reads.clear()
        recovery = load_multipoint_experiment(self.context, self.directory, recovery_only=True,
                                             machine_options=self.options)
        self.assertFalse(self.fixture.reads)
        with self.assertRaises(RuntimeError):
            recovery.run()
        recovery.manual_move()
        self.assertEqual(recovery.restoration_status, 'succeeded')
        self.assertEqual(self.fixture.values[self.fixture.pvs['s']], 1.)
        self.assertEqual(self.fixture.values[self.fixture.pvs['k']], 0.)
        self.assertNotIn('exposure', self.fixture.reads)
        with self.assertRaises(FileNotFoundError):
            load_multipoint_experiment(self.context, self.directory, machine_options=self.options)
        path = self.directory/CONTRACT_FILE
        contract = json.loads(path.read_text()); contract['measurement_contract']['channels']['SS01']['channels'] = {}
        path.write_text(json.dumps(contract))
        with self.assertRaisesRegex(ValueError, 'mapping or limits'):
            load_multipoint_experiment(self.context, self.directory, recovery_only=True, machine_options=self.options)

    def test_prior_binding_and_embedded_restore(self):
        self.config = replace(self.config, model_mode='physics_mean')
        artifact = self.reference_prior().to_dict()
        prior = FrozenTransportPrior.from_dict(artifact)
        workflow = self.build(physics_prior=prior)
        workflow.request_pause(); workflow.run()
        loaded = load_multipoint_experiment(self.context, self.directory, machine_options=self.options)
        self.assertEqual(loaded.physics_prior.fingerprint, prior.fingerprint)
        self.directory = self.fixture.directory/'bad_prior'
        artifact['provenance']['variables'] = ['SS02']
        with self.assertRaisesRegex(ValueError, 'provenance'):
            self.build(physics_prior=FrozenTransportPrior.from_dict(artifact))
        self.assertFalse(self.fixture.writes)

    def test_prior_preflight_rejects_static_mismatches_before_preparation(self):
        self.config = replace(self.config, model_mode='physics_mean')
        self.paras.defer_measurement_prepare = True
        prepare = Mock()
        prior = self.reference_prior()
        wrong_screen = prior.to_dict()
        wrong_screen['provenance']['screen'] = 'PRF08'
        wrong_energy = self.reference_prior(replace(prior.domain, energy_mev=51.))
        wrong_currents = self.reference_prior(replace(prior.domain, current_high=(1.9,)))
        wrong_k1 = self.reference_prior(replace(prior.domain, k1_bounds=(-.8, .8)))
        moving = prior.to_dict()
        moving['provenance']['operating_conditions']['checks'][0]['element_id'] = 'SS01'
        for name, bad_prior in (
                ('prior for the physics-mean model', None),
                ('screen', FrozenTransportPrior.from_dict(wrong_screen)),
                ('beam energy', wrong_energy),
                ('upper current bounds', wrong_currents),
                ('K1 bounds', wrong_k1),
                ('operating conditions', self.reference_prior(conditions=False)),
                ('fixed operating condition', FrozenTransportPrior.from_dict(moving))):
            with self.subTest(reason=name), self.assertRaisesRegex(ValueError, name):
                self.build(physics_prior=bad_prior, prepare=prepare)
        prepare.assert_not_called()
        self.assertFalse(self.maps)
        self.assertFalse(self.fixture.reads)
        self.assertFalse(self.fixture.writes)
        self.assertFalse(self.directory.exists())

    def test_relative_k1_is_validated_with_the_prepared_initial_readback(self):
        self.config = replace(self.config, model_mode='physics_mean')
        self.paras.defer_measurement_prepare = True
        self.paras.k1_mode = 'relative'
        prepare = Mock(side_effect=lambda paras: setattr(paras.restore_quad, 'initial_k1', .25))
        with self.assertRaisesRegex(ValueError, 'K1 bounds'):
            self.build(physics_prior=self.reference_prior(), prepare=prepare)
        prepare.assert_called_once_with(self.paras)
        self.assertFalse(self.maps)
        self.assertFalse(self.fixture.writes)
        self.assertFalse(self.directory.exists())

    def test_noise_capture_uses_the_same_static_prior_preflight(self):
        self.paras.defer_measurement_prepare = True
        prepare = Mock()
        for message, domain in (
                ('target planes', replace(self.machine.domain, target='xy')),
                ('K1 bounds', replace(self.machine.domain, k1_bounds=(-.8, .8)))):
            prior = self.reference_prior(domain)
            with self.subTest(check=message), self.assertRaisesRegex(ValueError, message):
                build_noise_capture(self.paras, self.variables, self.directory,
                                    target='x', physics_prior=prior, prepare=prepare)
        prepare.assert_not_called()
        self.assertFalse(self.fixture.reads)
        self.assertFalse(self.fixture.writes)
        self.assertFalse(self.directory.exists())

    def test_factory_requires_lease_and_rejects_coupled_reconstruction(self):
        with emittance_lock('half', 'real'):
            with self.assertRaises(Exception):
                self.build()
        backend = self.backend
        def coupled(*args, **kwargs):
            model = backend(*args, **kwargs)
            def get_map(*args, **kwargs):
                a = model.get_map(*args, **kwargs); a[0, 2] = .01; return a
            return SimpleNamespace(get_map=get_map)
        self.backend = coupled
        with self.assertRaisesRegex(ValueError, 'Coupled'):
            self.build()
        self.assertFalse(self.fixture.writes)

    def inject_joint_plane_measurement(self):
        original = self.fixture.get
        def get(pv, **kwargs):
            if pv != self.fixture.pvs['image']:
                return original(pv, **kwargs)
            self.fixture.images += 1
            u = self.fixture.values[self.fixture.pvs['s']]/2
            k = self.fixture.values[self.fixture.pvs['k']]
            x, y = np.meshgrid(np.linspace(-2., 2., 64), np.linspace(-2., 2., 64))
            sx2 = .04*(1+3*(u-.25)**2)*((1-k)**2+1)
            sy2 = .04*(1+2*(u-.35)**2)*((1+k)**2+1)
            return (1000*np.exp(-x*x/(2*sx2)-y*y/(2*sy2))).ravel()
        self.options.update(get=get, charge_samplers=self.machine.samplers)

    def test_joint_plane_physics_and_dual_ict_share_full_framework_path(self):
        self.config = replace(self.config, model_mode='physics_mean')
        domain = Domain((0.,), (2.,), (-1., 1.), 50., 'xy')
        artifact = self.reference_prior(domain).to_dict()
        self.inject_joint_plane_measurement()
        workflow = self.build(target='xy', physics_prior=FrozenTransportPrior.from_dict(artifact),
            ict1_constraint=ChargeConstraint(minimum_nc=.8),
            ict2_constraint=ChargeConstraint(element_id='ICT02', retention=.9))
        result = workflow.run()
        self.assertEqual(result['status'], 'completed', result['error'])
        self.assertEqual(result['restoration_status'], 'succeeded')
        self.assertTrue(all(v['passed'] for v in workflow.verification_charge.values()))
        self.assertEqual(set(workflow.core.charge_limits), {'ict1', 'ict2'})
        self.assertTrue(all(set(r['measurement']['widths_mm']) == {'x', 'y'} for r in workflow.records))
        restored = load_multipoint_experiment(self.context, self.directory, machine_options=self.options)
        self.assertEqual(restored.core.to_checkpoint(), workflow.core.to_checkpoint())

    def test_paired_matched_scans_with_both_constraints_use_same_framework_contract(self):
        from test_multipoint_noise import repeated_export
        from scripts.compare_emit_multipoint_experiments import main as compare_main
        from scripts.validate_emit_multipoint_prior_holdout import holdout_from_repeat_windows
        from unittest.mock import patch

        self.inject_joint_plane_measurement()
        domain = Domain((0.,), (2.,), (-1., 1.), 50., 'xy')
        base = experiment_config('paper_v5_adapted', base=self.config, query_budget=74)
        frozen = self.reference_prior(domain)
        outputs = {}
        for mode in ('ordinary', 'physics_mean'):
            self.directory = self.fixture.directory/mode
            self.config = replace(base, model_mode=mode)
            prior = frozen if mode == 'physics_mean' else None
            conditions_prior = frozen if mode == 'ordinary' else None
            workflow = self.build(target='xy', physics_prior=prior, conditions_prior=conditions_prior,
                measurement_scan='adaptive_pyemittance', ict1_constraint=ChargeConstraint(minimum_nc=.8),
                ict2_constraint=ChargeConstraint(element_id='ICT02', retention=.9))
            result = workflow.run()
            self.assertEqual(result['status'], 'completed', result['error'])
            self.assertEqual(result['restoration_status'], 'succeeded')
            self.assertEqual(workflow.machine.snapshot(), result['initial'])
            self.assertEqual(result['physics_prior_fingerprint'], None if prior is None else frozen.fingerprint)
            for record in workflow.records:
                for frame in record['measurement']['metadata']['frames']:
                    self.assertEqual('raw_path' in frame, record['phase'] != 'search')
            self.assertEqual(workflow.machine.operating_conditions['spec'], self.conditions)
            if prior is None:
                self.assertIsNone(workflow.core.physics_prior)
            outputs[mode] = self.directory

        contract = json.loads((outputs['physics_mean']/CONTRACT_FILE).read_text())
        repeated = repeated_export(contract)
        repeated['capture_status'] = 'completed'
        for group in repeated['groups']:
            readback = dict(result['initial'], current_a=group['current_a'], scan_k1=group['k1'])
            for window in group['windows']:
                window.update(readback_start=copy.deepcopy(readback), readback_end=copy.deepcopy(readback))
        holdout_path = self.fixture.directory/'repeat_windows.json'
        holdout_path.write_text(json.dumps(repeated))
        reads, writes = self.fixture.reads[:], self.fixture.writes[:]
        report = compare_runs(outputs['ordinary'], outputs['physics_mean'], holdout_paths=[holdout_path],
                              repeat_windows=True, max_relative_error=0.)
        self.assertTrue(report['pairing_passed'], report['pairing_checks'])
        for outcome in report['runs'].values():
            self.assertEqual(outcome['points_by_phase'], {'baseline': 30, 'search': 14, 'verification': 30})
            self.assertEqual(set(outcome['verified_charge']), {'ict1', 'ict2'})
            self.assertTrue(all(r['passed'] for r in outcome['verified_charge'].values()))
        self.assertEqual(report['prior_holdout']['prior_fingerprint'], frozen.fingerprint)
        self.assertEqual(report['prior_holdout']['sample_count'], 20)
        self.assertEqual(report['prior_holdout']['distinct_settings'], 2)
        self.assertTrue(report['prior_holdout']['matches_experiment_width_method'])
        self.assertTrue(report['prior_holdout']['matches_experiment_image_processing'])
        self.assertTrue(report['prior_holdout']['matches_experiment_exposure'])
        self.assertFalse(report['prior_holdout']['within_sample_error_limit'])
        self.assertEqual(report['prior_holdout']['optimization_overlap_check'],
                         dict(optimization_attempts=148, optimization_intervals=148, holdout_intervals_checked=20))
        self.assertEqual(self.fixture.reads, reads)
        self.assertEqual(self.fixture.writes, writes)

        output = self.fixture.directory/'paired_report.json'
        argv = ['compare', '--ordinary', str(outputs['ordinary']), '--physics-mean', str(outputs['physics_mean']),
                '--prior-repeat-windows', str(holdout_path), '--max-relative-error', '0', '--output', str(output)]
        with patch('sys.argv', argv):
            self.assertEqual(compare_main(), 1)
        self.assertEqual(json.loads(output.read_text()), report)

        overlap = copy.deepcopy(repeated)
        overlap['source'] = 'Relabelled acquisition'
        window = overlap['groups'][0]['windows'][0]
        window['started_at'], window['finished_at'] = result['records'][0]['acquisition_interval_s']
        overlap_path = self.fixture.directory/'overlapping_repeat_windows.json'
        overlap_path.write_text(json.dumps(overlap))
        with self.assertRaisesRegex(ValueError, 'overlaps an archived optimization acquisition window'):
            compare_runs(outputs['ordinary'], outputs['physics_mean'], holdout_paths=[overlap_path], repeat_windows=True)

        wrong_backend = copy.deepcopy(repeated)
        wrong_backend['context']['backend'] = 'vm'
        backend_path = self.fixture.directory/'vm_repeat_windows.json'
        backend_path.write_text(json.dumps(wrong_backend))
        with self.assertRaisesRegex(ValueError, 'capture backend'):
            compare_runs(outputs['ordinary'], outputs['physics_mean'], holdout_paths=[backend_path], repeat_windows=True)
        wrong_mapping = copy.deepcopy(repeated)
        binding = wrong_mapping['context']['operating_conditions']['bindings'][0]
        old_pv = binding['pv']
        binding['pv'] = 'changed-channel'
        for group in wrong_mapping['groups']:
            for window in group['windows']:
                for phase in ('readback_start', 'readback_end'):
                    values = window[phase]['operating_condition_values']
                    values[binding['pv']] = values.pop(old_pv)
        mapping_path = self.fixture.directory/'changed_repeat_windows.json'
        mapping_path.write_text(json.dumps(wrong_mapping))
        with self.assertRaisesRegex(ValueError, 'fixed channel mappings'):
            compare_runs(outputs['ordinary'], outputs['physics_mean'], holdout_paths=[mapping_path], repeat_windows=True)

        changed_camera = copy.deepcopy(repeated)
        changed_camera['context']['measurement_contract']['measurement']['roi']['width'] -= 1
        changed_camera['exposure'] += .5
        for group in changed_camera['groups']:
            for window in group['windows']:
                for phase in ('readback_start', 'readback_end'):
                    window[phase]['exposure'] = changed_camera['exposure']
        camera_path = self.fixture.directory/'changed_camera_repeat_windows.json'
        camera_path.write_text(json.dumps(changed_camera))
        processed = compare_runs(outputs['ordinary'], outputs['physics_mean'],
                                 holdout_paths=[camera_path], repeat_windows=True)['prior_holdout']
        self.assertTrue(processed['matches_experiment_width_method'])
        self.assertFalse(processed['matches_experiment_image_processing'])
        self.assertFalse(processed['matches_experiment_exposure'])

        manual = holdout_from_repeat_windows(frozen, [repeated])
        manual_path = self.fixture.directory/'holdout.json'
        manual_path.write_text(json.dumps(manual))
        manual_report = compare_runs(outputs['ordinary'], outputs['physics_mean'],
                                     holdout_paths=[manual_path])['prior_holdout']
        self.assertIsNone(manual_report['matches_experiment_image_processing'])
        self.assertIsNone(manual_report['matches_experiment_exposure'])
        for change, message in (
                (dict(prior_fingerprint='other-prior'), 'fingerprint'),
                (dict(samples=[dict(manual['samples'][0], measurement_id=result['records'][0]['measurement_id'])]),
                 'overlap')):
            manual_path.write_text(json.dumps(dict(manual, **change)))
            with self.subTest(reason=message), self.assertRaisesRegex(ValueError, message):
                compare_runs(outputs['ordinary'], outputs['physics_mean'], holdout_paths=[manual_path])

    def test_benchmark_prior_is_rejected_before_real_factory_io(self):
        prior = frozen_prior(self.machine.domain, 'matched')
        with self.assertRaisesRegex(ValueError, 'offline algorithm tests only'):
            self.build(conditions_prior=prior)
        self.config = replace(self.config, model_mode='physics_mean')
        with self.assertRaisesRegex(ValueError, 'offline algorithm tests only'):
            self.build(physics_prior=prior)
        self.assertFalse(self.maps)
        self.assertFalse(self.fixture.reads)
        self.assertFalse(self.fixture.writes)


if __name__ == '__main__':
    unittest.main()
