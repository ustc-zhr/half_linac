"""Paper-described settings, frozen continuous transport and legacy replay."""
from dataclasses import replace
import copy
import json
from types import SimpleNamespace
import unittest

import numpy as np

from repo_bootstrap import ensure_repo_import_path
ensure_repo_import_path(__file__)
from half_linac.src.apps.emit_measure.algorithms.multipoint_bax import Config, Domain, FrozenTransportPrior, MultipointBAX, Observation, ScanObjective
from half_linac.src.apps.emit_measure.algorithms.multipoint_bax.benchmark import transport
from half_linac.src.apps.emit_measure.algorithms.multipoint_bax.profiles import experiment_config
from half_linac.src.apps.emit_measure.algorithms.multipoint_bax.types import fingerprint
from half_linac.src.apps.emit_measure.multipoint_conditions import SCHEMA
from half_linac.src.apps.emit_measure.multipoint_transport import FrozenScanTransport, TransportTolerance, freeze_scan_transport
from half_linac.src.apps.emit_measure.multipoint_framework import load_multipoint_experiment
from half_linac.src.apps.emit_measure.optimization import ChargeConstraint, OptimizationVariable
from half_linac.src.shared.machine_profile import resolve_channel
from scripts.compare_emit_multipoint_experiments import compare_runs
import test_multipoint_framework as framework_tests


def thick_rows(k, length=.3, drift=1.7):
    if abs(k) < 1e-15:
        return np.array([1., length+drift])
    root = np.sqrt(abs(k))
    c = np.cos(root*length) if k > 0 else np.cosh(root*length)
    s = np.sin(root*length) if k > 0 else np.sinh(root*length)
    derivative = (-1 if k > 0 else 1)*root*s
    return np.array([c+drift*derivative, s/root+drift*c])


class PaperProtocolTests(unittest.TestCase):
    def fixture(self):
        fixture = framework_tests.FrameworkTests(); fixture.setUp()
        self.addCleanup(fixture.doCleanups)
        return fixture

    def test_paired_settings_and_fixed_likelihood_keep_measured_errors(self):
        ordinary = experiment_config('paper_v5_adapted', seed=42, query_budget=60, noise_std_mm=.02)
        enhanced = experiment_config('paper_v5_adapted', seed=42, query_budget=60, noise_std_mm=.02, model_mode='physics_mean')
        self.assertEqual(replace(enhanced, model_mode='ordinary'), ordinary)
        self.assertEqual((ordinary.initial_queries, ordinary.initial_design, ordinary.width_noise_mode,
                          ordinary.scan_backend, ordinary.max_relative_emittance_error),
                         (10, 'random', 'fixed', 'adaptive_pyemittance', .7))
        domain = Domain((0.,), (1.,), (-1., 1.), 50.)
        objective = ScanObjective(domain, transport, transport_id='test', scan_points=5)
        records = [Observation(str(i), (i/9,), -1+2*i/9, {'x': .2+.1*np.sin(i)}, {'x': .005+.01*i}) for i in range(10)]
        for mode in ('fixed', 'observed'):
            core = MultipointBAX(domain, objective, Config(virtual_scan_points=5, width_noise_mode=mode, noise_std_mm=.02,
                                                          gp_restarts=1, gp_iterations=10))
            for record in records:
                core.observe(record)
            gp = core._fit()['x']
            np.testing.assert_allclose(gp.noise*gp.scale, [.02]*10 if mode == 'fixed' else [r.errors_mm['x'] for r in records])
            self.assertEqual(core.observations, records)
            restored = MultipointBAX.from_checkpoint(objective, core.to_checkpoint())
            np.testing.assert_allclose(restored._fit()['x'].predict([[.4, .6]])[0], gp.predict([[.4, .6]])[0])

    def test_frozen_transport_accuracy_reload_boundaries_and_call_limit(self):
        calls = []
        def evaluate(k):
            calls.append(k)
            return {'x': thick_rows(k), 'y': thick_rows(-k)}
        grid = np.linspace(-12., 12., 21)
        data = freeze_scan_transport(evaluate, grid, ('x', 'y'))
        frozen = FrozenScanTransport(json.loads(json.dumps(data)))
        count = len(calls)
        probes = np.linspace(-12., 12., 1001)
        for plane, sign in (('x', 1), ('y', -1)):
            truth = np.array([thick_rows(sign*k) for k in probes])
            error = np.abs(frozen(probes, plane)-truth)
            self.assertLess(float(np.max(error/(1e-8+1e-5*np.abs(truth)))), 1.1)
            np.testing.assert_allclose(frozen(grid, plane), [thick_rows(sign*k) for k in grid], atol=1e-12)
        self.assertEqual(len(calls), count)
        with self.assertRaisesRegex(ValueError, 'outside'):
            frozen([-12.1], 'x')
        with self.assertRaisesRegex(ValueError, 'budget'):
            freeze_scan_transport(lambda k: {'x': [np.cos(20*k), 1.]}, [-1., 0., 1.], ('x',),
                                  tolerance=TransportTolerance(max_model_calls=33))

    def test_adaptive_experiment_freezes_model_and_resumes_without_new_model_calls(self):
        f = self.fixture()
        f.config = experiment_config('paper_v5_adapted', base=f.config)
        workflow = f.build()
        self.assertEqual(workflow.objective.backend, 'adaptive_pyemittance')
        self.assertGreater(len(f.maps), 5)
        count = len(f.maps)
        result = workflow.run()
        self.assertEqual(result['status'], 'completed', result['error'])
        self.assertEqual(result['restoration_status'], 'succeeded')
        self.assertEqual(len(f.maps), count)
        restored = load_multipoint_experiment(f.context, f.directory, machine_options=f.options)
        self.assertEqual(restored.core.to_checkpoint(), workflow.core.to_checkpoint())
        self.assertEqual(len(f.maps), count)
        coordinates = np.array([workflow.domain.normalize(o.current_a, o.k1) for o in workflow.core.observations[:10]])
        self.assertEqual(len(np.unique(coordinates[:, 0])), 10)
        self.assertFalse(np.any(np.isclose(coordinates[:, 1], 0) | np.isclose(coordinates[:, 1], 1)))

    def test_legacy_v8_workflow_config_fingerprint_migrates_without_data_changes(self):
        f = self.fixture(); workflow = f.build(); workflow.run()
        data = json.loads(workflow.path.read_text())
        del data['config']['numerical']['width_noise_mode']
        data['config_fingerprint'] = fingerprint(data['config'])
        del data['core']['config']['width_noise_mode']
        data['core']['implementation'] = 'rbf-width-output-neighborhood-v8'
        workflow.path.write_text(json.dumps(data))
        loaded = load_multipoint_experiment(f.context, f.directory, machine_options=f.options)
        self.assertEqual(loaded.config.numerical.width_noise_mode, 'observed')
        self.assertEqual(loaded.records, workflow.records)
        np.testing.assert_allclose(loaded.core._fit()['x'].predict([[.5, .5]])[0], workflow.core._fit()['x'].predict([[.5, .5]])[0])
        data['config']['numerical']['noise_std_mm'] *= 2
        workflow.path.write_text(json.dumps(data))
        with self.assertRaisesRegex(ValueError, 'identity changed'):
            load_multipoint_experiment(f.context, f.directory, machine_options=f.options)

    def test_preparation_cancellation_has_no_movement_or_checkpoint(self):
        f = self.fixture()
        f.config = experiment_config('paper_v5_adapted', base=f.config)
        def check():
            if len(f.maps) >= 3:
                raise RuntimeError('cancelled while preparing model')
        with self.assertRaisesRegex(RuntimeError, 'cancelled'):
            f.build(check=check)
        self.assertFalse(f.fixture.writes)
        self.assertFalse((f.directory/'multipoint_experiment.json').exists())

    def test_paper_protocol_pairs_ordinary_and_physics_with_both_charge_constraints(self):
        from half_linac.src.apps.emit_measure.optimization import ChargeConstraint
        initial = []
        for mode in ('ordinary', 'physics_mean'):
            f = self.fixture()
            f.config = experiment_config('paper_v5_adapted', base=f.config, model_mode=mode)
            f.options['charge_samplers'] = f.machine.samplers
            prior = None
            if mode == 'physics_mean':
                prior = f.reference_prior()
            workflow = f.build(physics_prior=prior, operating_conditions=f.conditions, ict1_constraint=ChargeConstraint(minimum_nc=.8),
                               ict2_constraint=ChargeConstraint(element_id='ICT02', retention=.9))
            result = workflow.run()
            self.assertEqual(result['status'], 'completed', result['error'])
            self.assertEqual(result['restoration_status'], 'succeeded')
            self.assertTrue(all(s['passed'] for s in workflow.verification_charge.values()))
            initial.append([(r.current_a, r.k1) for r in workflow.core.observations[:10]])
            self.assertEqual(workflow.config.numerical.width_noise_mode, 'fixed')
            self.assertEqual(len(workflow.records), 22)
        self.assertEqual(initial[0], initial[1])

    def test_matched_measurement_factory_freezes_resumes_and_restores(self):
        from half_linac.src.apps.emit_measure.optimization import ChargeConstraint
        f=self.fixture()
        f.config=experiment_config('paper_v5_adapted',base=f.config,query_budget=54)
        f.options['charge_samplers']=f.machine.samplers
        workflow=f.build(measurement_scan='adaptive_pyemittance',operating_conditions=f.conditions,
            ict1_constraint=ChargeConstraint(minimum_nc=.8),
            ict2_constraint=ChargeConstraint(element_id='ICT02',retention=.9))
        model_calls=len(f.maps)
        workflow.progress=lambda data:workflow.request_pause() if len(data['records'])==12 and data['records'][-1]['state']=='observed' else None
        self.assertEqual(workflow.run()['status'],'paused')
        loaded=load_multipoint_experiment(f.context,f.directory,machine_options=f.options)
        result=loaded.run()
        self.assertEqual(result['status'],'completed',result['error'])
        self.assertEqual(result['restoration_status'],'succeeded')
        self.assertEqual(loaded.config.measurement_scan,'adaptive_pyemittance')
        self.assertEqual(loaded.scan_summaries['verification']['attempts'],20)
        self.assertEqual(len(loaded.records),54)
        self.assertEqual(len(f.maps),model_calls)
        self.assertTrue(all(s['passed'] for s in loaded.verification_charge.values()))

    def test_two_current_matched_workflows_share_dual_ict_contract(self):
        def scales(u, v):
            return 1.+2.*(u-.26)**2+.6*(v-.31)**2, 1.+.6*(u-.26)**2+2.*(v-.31)**2

        directories = {}
        for mode in ('ordinary', 'physics_mean'):
            with self.subTest(mode=mode):
                f = self.fixture()
                injected = f.fixture
                context = f.context
                f.variables = tuple(OptimizationVariable(name,0.,2.) for name in ('SS01','SS02'))
                f.config = experiment_config('paper_v5_adapted',base=f.config,query_budget=74,model_mode=mode)
                s1_set,s1_read = injected.pvs['s'],injected.pvs['sr']
                s2_set,s2_read = (resolve_channel(context,'SS02',kind) for kind in ('current_set','current_readback'))
                fixed_read = resolve_channel(context,'SM01','current_readback')
                initial_currents = (1.6,1.5)
                injected.values.update({s1_set:1.6,s1_read:1.6,s2_set:1.5,s2_read:1.5,fixed_read:1.})
                conditions = dict(schema=SCHEMA,source='Injected SM01 readback fixture',checks=[
                    dict(element_id='SM01',channel='current_readback',value=1.,absolute_tolerance=.01,units='native_pv')])
                axis = np.linspace(-2.,2.,64)
                x,y = np.meshgrid(axis,axis)

                def current_coordinates():
                    return injected.values[s1_read]/2.,injected.values[s2_read]/2.

                def get(pv, **kwargs):
                    if pv!=injected.pvs['image']:
                        return injected.get(pv,**kwargs)
                    injected.reads.append(pv)
                    injected.images+=1
                    k1=injected.values[injected.pvs['k']]
                    sx,sy=scales(*current_coordinates())
                    vx=.04*sx*((1.-k1)**2+1.)
                    vy=.04*sy*((1.+k1)**2+1.)
                    return (1000*np.exp(-x*x/(2.*vx)-y*y/(2.*vy))).ravel()

                def put(pv,value,**kwargs):
                    accepted=injected.put(pv,value,**kwargs)
                    if accepted and pv==s2_set:
                        injected.values[s2_read]=value
                    return accepted

                charge_override = {}

                def charge(name):
                    if name in charge_override:
                        return charge_override[name]
                    u,v=current_coordinates()
                    return .90+.2*(u-.45*v if name=='ict1' else v-.45*u)

                for name,sampler in f.machine.samplers.items():
                    read_metadata=sampler.pv.get_with_metadata

                    def get_charge_metadata(name=name,read_metadata=read_metadata,**kwargs):
                        return dict(read_metadata(**kwargs),value=charge(name))

                    sampler.pv=SimpleNamespace(get_with_metadata=get_charge_metadata)
                f.options.update(get=get,put=put,charge_samplers=f.machine.samplers)
                prior=None
                if mode=='physics_mean':
                    domain=Domain((0.,0.),(2.,2.),(-1.,1.),50.,'xy')
                    current_knots=np.linspace(0.,1.,5)
                    scan_knots=np.array([0.,.5,1.])
                    u,v,z=np.meshgrid(current_knots,current_knots,scan_knots,indexing='ij')
                    k1=2.*z-1.
                    sx,sy=scales(u,v)
                    zeros=np.zeros_like(k1)
                    ones=np.ones_like(k1)
                    rows=dict(x=np.stack((1.-k1,ones,zeros,zeros),axis=-1)*np.sqrt(sx)[...,None],
                              y=np.stack((zeros,zeros,1.+k1,ones),axis=-1)*np.sqrt(sy)[...,None])
                    prior=FrozenTransportPrior(domain,[current_knots,current_knots,scan_knots],rows,np.eye(4)*4e-8,
                        model_id='two-control-injected-reference',provenance=dict(
                            source='Analytic reference covariance for injected data',machine_id='half',
                            variables=['SS01','SS02'],quad='QT02',screen='PRF07',operating_conditions=conditions))
                workflow=f.build(target='xy',measurement_scan='adaptive_pyemittance',physics_prior=prior,
                    operating_conditions=conditions,ict1_constraint=ChargeConstraint(minimum_nc=.82),
                    ict2_constraint=ChargeConstraint(element_id='ICT02',retention=.85))
                map_calls=len(f.maps)
                self.assertFalse(injected.writes)

                def pause_in_search(payload):
                    records=payload['records']
                    if len(records)==32 and records[-1]['phase']=='search' and records[-1]['state']=='observed':
                        workflow.request_pause()

                workflow.progress=pause_in_search
                paused=workflow.run()
                self.assertEqual(paused['status'],'paused',paused['error'])
                self.assertEqual(paused['restoration_status'],'succeeded')
                self.assertEqual((injected.values[s1_read],injected.values[s2_read]),initial_currents)
                counts=(len(injected.reads),len(injected.writes),len(f.maps))
                loaded=load_multipoint_experiment(context,f.directory,machine_options=f.options)
                self.assertEqual((len(injected.reads),len(injected.writes),len(f.maps)),counts)
                result=loaded.run()
                self.assertEqual(result['status'],'completed',result['error'])
                self.assertEqual(result['restoration_status'],'succeeded')
                self.assertEqual((injected.values[s1_read],injected.values[s2_read]),initial_currents)
                self.assertEqual(injected.values[injected.pvs['k']],0.)
                self.assertEqual(len(f.maps),map_calls)
                self.assertEqual(set(loaded.verification_charge),{'ict1','ict2'})
                self.assertTrue(all(item['passed'] for item in loaded.verification_charge.values()))
                self.assertEqual(loaded.core.charge_limits['ict1'].minimum_nc,.82)
                self.assertAlmostEqual(loaded.core.charge_limits['ict2'].minimum_nc,
                                       .85*loaded.baseline_charge['ict2']['value'])
                self.assertTrue(all(len(o.current_a)==2 for o in loaded.core.observations))
                self.assertTrue(any(pv==s2_set and value!=initial_currents[1] for pv,value in injected.writes))
                directories[mode]=f.directory
        if len(directories)!=2:
            return
        comparison=compare_runs(directories['ordinary'],directories['physics_mean'])
        self.assertTrue(comparison['pairing_passed'],comparison['pairing_checks'])
        for run in comparison['runs'].values():
            self.assertEqual(run['points_by_phase'],dict(baseline=30,search=14,verification=30))
            self.assertTrue(run['fully_committed'])
        self.assertTrue(loaded.confirmed_improvement)
        charge_override['ict2'] = .70
        with self.assertRaisesRegex(ValueError,'Applied workpoint failed charge verification'):
            loaded.manual_move(apply_verified=True)
        action=loaded.actions[-1]
        self.assertEqual(action['state'],'failed')
        self.assertGreaterEqual(action['charge']['ict1']['value'],loaded.core.charge_limits['ict1'].minimum_nc)
        self.assertLess(action['charge']['ict2']['value'],loaded.core.charge_limits['ict2'].minimum_nc)
        self.assertEqual(loaded.restoration_status,'succeeded')
        self.assertEqual((injected.values[s1_read],injected.values[s2_read]),initial_currents)
        counts=(len(injected.reads),len(injected.writes))
        reloaded=load_multipoint_experiment(context,directories['physics_mean'],machine_options=f.options)
        self.assertFalse(reloaded.confirmed_improvement)
        with self.assertRaisesRegex(ValueError,'No verified improvement'):
            reloaded.manual_move(apply_verified=True)
        self.assertEqual((len(injected.reads),len(injected.writes)),counts)
        audited=compare_runs(directories['ordinary'],directories['physics_mean'])
        self.assertTrue(audited['pairing_passed'])
        self.assertTrue(audited['runs']['physics_mean']['verification_demonstrated_improvement'])
        self.assertFalse(audited['runs']['physics_mean']['confirmed_improvement'])


if __name__ == '__main__':
    unittest.main()
