"""Experiment integration on injected devices, including crash and restore faults."""
from dataclasses import replace
import copy
import json
from pathlib import Path
import tempfile
import unittest

import numpy as np

from repo_bootstrap import ensure_repo_import_path
ensure_repo_import_path(__file__)
from half_linac.src.apps.emit_measure.algorithms.multipoint_bax import Config, Domain, ScanObjective
from half_linac.src.apps.emit_measure.algorithms.multipoint_bax.benchmark import transport
from half_linac.src.apps.emit_measure.control import emittance_lock
from half_linac.src.apps.emit_measure.measurement_service import PointAcquisitionResult
from half_linac.src.apps.emit_measure.multipoint_workflow import (
    ExperimentConfig, MeasurementRejected, MultipointExperiment, point_widths,
)
from scripts.benchmark_emit_multipoint_bax_prior import exact_widths, frozen_prior


def charge_settings(names=('ict1','ict2')):
    return {name:dict(element_id='ICT01' if name=='ict1' else 'ICT02',channel='charge',unit='nC',
        retention=.9,trim_fraction=.1,sample_count=3,minimum_samples=3,minimum_valid_fraction=.8) for name in names}


class Machine:
    machine_id,backend='multipoint-test','fake'
    fingerprint='stable-injected-device-v1'
    def __init__(self,domain,settings):
        self.domain,self.settings=domain,settings
        self.current,self.k1=[.5],0.
        self.moves=[];self.calls=0;self.hook=None
        self.restore_failure=False;self.bad_charge=False;self.reject_image=False

    def snapshot(self):return dict(current_a=list(self.current),scan_k1=self.k1)
    def prepare(self,initial,directory):pass
    def verify_snapshot(self,expected):
        if self.snapshot()!=expected:raise RuntimeError('Device drift')
    def restore(self,initial):
        # Restoration must still own the same machine lease.
        other=emittance_lock(self.machine_id,self.backend)
        try:other.acquire()
        except RuntimeError:pass
        else:
            other.release();raise AssertionError('Restore ran without the lease')
        self.moves.append('restore')
        if self.restore_failure:raise RuntimeError('Injected restore failure')
        self.current=list(initial['current_a']);self.k1=initial['scan_k1']
    def apply_current(self,current,check):
        check();self.current=list(current);self.moves.append('apply')
    def acquire_charge(self,current,k1,check):
        check()
        values={'ict1':.95-.2*current[0],'ict2':.65+.25*current[0]}
        return {name:dict(completed=True,samples=[dict(status='valid',value=.1 if self.bad_charge else values[name]) for _ in range(3)])
                for name in self.settings}
    def acquire(self,current,k1,measurement_id,check,directory):
        check();self.current=list(current);self.k1=k1;self.moves.append(measurement_id);self.calls+=1
        if self.hook:self.hook(self,check)
        windows=self.acquire_charge(current,k1,check)
        values=exact_widths(current[0],np.array([k1]),self.domain.planes)
        frames=tuple({**{'sig'+p:float(v[0]) for p,v in values.items()},
                      'quality':{p:{'usable':True} for p in values}} for _ in range(3))
        result=point_widths(PointAcquisitionResult(k1,frames,'Gaussian fit'),self.domain.planes,.002)
        result['charge_windows']=windows
        if self.reject_image:
            self.reject_image=False;raise MeasurementRejected('Injected bad image',result)
        return result


class WorkflowTests(unittest.TestCase):
    def setUp(self):
        self.temporary=tempfile.TemporaryDirectory();self.addCleanup(self.temporary.cleanup)
        self.root=Path(self.temporary.name)

    def make(self, *, mode='physics_mean',target='x',names=('ict1','ict2'),settings=None,progress=None,name='run'):
        domain=Domain((0.,),(1.,),(-1.5,1.5),50.,target)
        numerical=Config(seed=7001,query_budget=24,virtual_scan_points=5,posterior_samples=8,features=128,
            search_points=32,local_starts=2,local_iterations=12,path_support=8,output_neighbors=2,
            gp_restarts=1,gp_iterations=30,noise_std_mm=.002,information_qmc_samples=32,entropy_quadrature_order=8,
            model_mode=mode)
        settings=charge_settings(names) if settings is None else settings
        config=ExperimentConfig(numerical,charge_settings_json=json.dumps(settings))
        machine=Machine(domain,settings)
        objective=ScanObjective(domain,transport,transport_id='test',scan_points=5)
        prior=None if mode=='ordinary' else frozen_prior(domain,'matched')
        workflow=MultipointExperiment(config,objective,machine,self.root/name,physics_prior=prior,progress=progress)
        return workflow,machine

    def test_complete_modes_planes_budget_and_held_out_verification(self):
        for mode in ('ordinary','physics_mean'):
            for target in ('x','xy'):
                w,m=self.make(mode=mode,target=target,name=mode+target)
                initial=m.snapshot();result=w.run()
                self.assertEqual(result['status'],'completed',result['error'])
                self.assertEqual(result['restoration_status'],'succeeded')
                self.assertEqual(m.snapshot(),initial)
                self.assertLessEqual(len(w.records),24)
                search=[r for r in w.records if r['phase']=='search']
                self.assertEqual(len(search),w.core.attempts)
                self.assertEqual(w.core.config.query_budget,14)
                self.assertFalse({r['measurement_id'] for r in w.records if r['phase']!='search'}&w.core._ids)
                self.assertEqual(len([r for r in w.records if r['phase']=='verification']),5)
                self.assertTrue(all(s['passed'] for s in w.verification_charge.values()))
                loaded=MultipointExperiment.load(w.config,w.objective,m,w.run_dir)
                count=len(m.moves);loaded.run();self.assertEqual(len(m.moves),count)

    def test_pause_after_motion_is_billed_and_resumes_without_duplicate_observations(self):
        w,m=self.make()
        def pause(machine,check):
            if machine.calls==7:w.request_pause();check()
        m.hook=pause
        result=w.run()
        self.assertEqual(result['status'],'paused')
        self.assertEqual(w.records[-1]['state'],'interrupted')
        self.assertEqual(w.core.attempts,2)
        self.assertEqual(result['restoration_status'],'succeeded')
        loaded=MultipointExperiment.load(w.config,w.objective,m,w.run_dir)
        result=loaded.run()
        self.assertEqual(result['status'],'completed',result['error'])
        self.assertEqual(len(set(r['measurement_id'] for r in loaded.records)),len(loaded.records))
        self.assertEqual(len(loaded.core.failures),1)
        self.assertLessEqual(len(loaded.records),24)

    def test_crash_pending_journal_requires_restore_before_resume(self):
        captured=[]
        w,m=self.make()
        def capture(data):
            if data['status']=='search' and len(data['records'])==6 and not captured:
                captured.append(copy.deepcopy(data));w.request_pause()
        w.progress=capture
        w.run()
        self.assertEqual(len(captured),1)
        # Replace the archive by the durable pre-motion image, as after SIGKILL.
        w.path.write_text(json.dumps(captured[0]))
        m.current=[.3]
        restored=MultipointExperiment.load(w.config,w.objective,m,w.run_dir)
        self.assertEqual(restored.status,'recovery_required')
        self.assertEqual(restored.core.attempts,1)
        with self.assertRaises(RuntimeError):restored.run()
        restored.manual_move()
        result=restored.run()
        self.assertEqual(result['status'],'completed',result['error'])
        self.assertEqual(len(restored.core.failures),1)

    def test_image_failure_retains_charge_and_consumes_one_attempt(self):
        w,m=self.make()
        def reject(machine,check):
            if machine.calls==7:machine.reject_image=True
        m.hook=reject
        self.assertEqual(w.run()['status'],'completed',w.error)
        self.assertEqual(len(w.core.failures),1)
        self.assertIn('ict2',w.core.failures[0]['charges_nc'])
        self.assertEqual(len(w.core._fit()['ict1'].base.x),w.core.attempts+1)

    def test_fixed_scan_trains_charges_once_and_checks_the_baseline_on_reload(self):
        w,m = self.make()
        def pause(machine, check):
            if machine.calls == 8:
                w.request_pause()
                check()
        m.hook = pause
        self.assertEqual(w.run()['status'], 'paused')
        loaded = MultipointExperiment.load(w.config, w.objective, m, w.run_dir)
        self.assertEqual(loaded.run()['status'], 'completed')
        core = loaded.core
        self.assertEqual(len(core._fit()['x'].x), len(core.observations))
        for name, summary in loaded.baseline_charge.items():
            self.assertEqual(core.charge_baseline.charges_nc[name], summary['value'])
            self.assertAlmostEqual(core.charge_baseline.charge_errors_nc[name], .001 / np.sqrt(5))
            self.assertEqual(len(core._fit()[name].base.x), len(core.observations) + 1)
        saved = json.loads(w.path.read_text())
        saved['records'][0]['measurement']['charge_windows']['ict2']['samples'][0]['value'] += .01
        w.path.write_text(json.dumps(saved))
        with self.assertRaisesRegex(ValueError, 'Baseline charge window'):
            MultipointExperiment.load(w.config, w.objective, m, w.run_dir)

    def test_legacy_pause_during_baseline_resumes_without_new_charge_model(self):
        w,m = self.make()
        def pause(machine, check):
            if machine.calls == 2:
                w.request_pause()
                check()
        m.hook = pause
        self.assertEqual(w.run()['status'], 'paused')
        saved = json.loads(w.path.read_text())
        saved.pop('use_charge_baseline')
        w.path.write_text(json.dumps(saved))
        loaded = MultipointExperiment.load(w.config, w.objective, m, w.run_dir)
        self.assertEqual(loaded.run()['status'], 'completed')
        self.assertIsNone(loaded.core.charge_baseline)
        self.assertEqual(len(loaded.core._fit()['ict1'].base.x), len(loaded.core.observations))

    def test_invalid_charge_stops_and_absolute_baseline_limit_is_enforced(self):
        for monitor, value in (('ict1',.85),('ict2',.775)):
            with self.subTest(monitor=monitor):
                settings=charge_settings();settings[monitor].pop('retention');settings[monitor]['minimum_nc']=2.
                w,m=self.make(settings=settings,name=f'baseline-limit-{monitor}')
                result=w.run()
                self.assertEqual(result['status'],'baseline_charge_below_limit')
                self.assertEqual(result['error'],f'Baseline {monitor.upper()} charge {value:g} nC is below 2 nC.')
                self.assertEqual(result['restoration_status'],'succeeded')
                self.assertEqual(len(w.records),5);self.assertIsNone(w.core)
        w,m=self.make(name='missing-charge')
        original=m.acquire_charge
        def missing(current,k1,check):
            windows=original(current,k1,check)
            if m.calls==6:windows['ict2']['completed']=False
            return windows
        m.acquire_charge=missing
        result=w.run()
        self.assertEqual(result['status'],'failed')
        self.assertIn('ICT2: Missing or incomplete stable charge window',result['error'])
        self.assertEqual(w.core.attempts,1)
        self.assertIn('ict1',w.core.failures[0]['charges_nc'])
        self.assertNotIn('ict2',w.core.failures[0]['charges_nc'])
        self.assertEqual(w.restoration_status,'succeeded')

    def test_verification_and_apply_recheck_can_refuse_low_charge(self):
        w,m=self.make(name='verification')
        m.hook=lambda machine,check:setattr(machine,'bad_charge',machine.calls>19)
        self.assertEqual(w.run()['status'],'verification_charge_failed')
        self.assertFalse(w.confirmed_improvement)
        with self.assertRaises(ValueError):w.manual_move(apply_verified=True)
        w,m=self.make(name='apply')
        self.assertEqual(w.run()['status'],'completed')
        self.assertTrue(w.confirmed_improvement)
        measure_charge=m.acquire_charge

        def low_ict2(current,k1,check):
            windows=measure_charge(current,k1,check)
            for sample in windows['ict2']['samples']:
                sample['value']=.1
            return windows

        m.acquire_charge=low_ict2
        with self.assertRaisesRegex(ValueError,'ICT2 charge 0.1 nC is below'):
            w.manual_move(apply_verified=True)
        self.assertEqual(m.snapshot(),w.initial)
        self.assertEqual(w.restoration_status,'succeeded')
        self.assertFalse(w.confirmed_improvement)

    def test_apply_replays_fixed_verification_before_moving_reloaded_devices(self):
        w,m=self.make()
        self.assertTrue(w.run()['confirmed_improvement'])
        original=json.loads(w.path.read_text())
        for change in ('width','charge'):
            with self.subTest(change=change):
                saved=copy.deepcopy(original)
                if change=='width':
                    row=next(r for r in saved['records'] if r['phase']=='verification')
                    row['measurement']['widths_mm']['x']*=1.1
                else:
                    saved['verification_charge']['ict2']['value']+=.01
                w.path.write_text(json.dumps(saved))
                m.current=list(w.initial['current_a']);m.k1=w.initial['scan_k1']
                restored=MultipointExperiment.load(w.config,w.objective,m,w.run_dir)
                before=list(m.moves)
                with self.assertRaisesRegex(ValueError,'Archived.*verification'):
                    restored.manual_move(apply_verified=True)
                self.assertEqual(m.moves,before)
                self.assertEqual(m.snapshot(),w.initial)
        w.path.write_text(json.dumps(original))
        restored=MultipointExperiment.load(w.config,w.objective,m,w.run_dir)
        self.assertEqual(restored.manual_move(apply_verified=True)['restoration_status'],'not_at_initial')
        self.assertEqual(m.snapshot()['current_a'],restored.recommendation['current_a'])

    def test_apply_preflight_drift_leaves_devices_until_explicit_restore(self):
        w,m=self.make()
        self.assertTrue(w.run()['confirmed_improvement'])
        m.current=[.6];m.k1=.25
        changed=m.snapshot()
        before=list(m.moves)

        with self.assertRaisesRegex(RuntimeError,'Device drift'):
            w.manual_move(apply_verified=True)
        self.assertEqual(m.moves,before)
        self.assertEqual(m.snapshot(),changed)

        loaded=MultipointExperiment.load(w.config,w.objective,m,w.run_dir)
        self.assertFalse(loaded.confirmed_improvement)
        self.assertEqual(loaded.actions[-1],dict(kind='apply',state='failed',error='Device drift'))
        loaded.manual_move()
        self.assertEqual(m.moves,[*before,'restore'])
        self.assertEqual(m.snapshot(),w.initial)

    def test_restore_failure_retains_recovery_and_drift_prevents_motion(self):
        w,m=self.make()
        m.restore_failure=True
        self.assertEqual(w.run()['status'],'restore_failed')
        restored=MultipointExperiment.load(w.config,w.objective,m,w.run_dir)
        with self.assertRaises(RuntimeError):restored.run()
        m.restore_failure=False;restored.manual_move()
        self.assertEqual(restored.restoration_status,'succeeded')
        m.current=[.6];count=len(m.moves)
        self.assertEqual(restored.run()['status'],'failed')
        self.assertEqual(len(m.moves),count)

    def test_checkpoint_identity_lock_and_shared_width_statistic(self):
        w,m=self.make(names=())
        with emittance_lock(m.machine_id,m.backend):
            with self.assertRaises(RuntimeError):w.run()
        self.assertFalse(m.moves)
        w.request_pause();w.run()
        with self.assertRaises(ValueError):MultipointExperiment.load(replace(w.config,max_minutes=60),w.objective,m,w.run_dir)
        # RMS(mean of squared widths) is not the ordinary width-GP observation.
        frames=tuple(dict(sigx=v,quality={'x':{'usable':True}}) for v in (1.,2.,3.))
        result=point_widths(PointAcquisitionResult(0.,frames,'fit'),('x',),.01)
        self.assertEqual(result['widths_mm']['x'],2.)
        self.assertAlmostEqual(result['errors_mm']['x'],1/np.sqrt(3))
        with self.assertRaises(MeasurementRejected):point_widths(PointAcquisitionResult(0.,frames[:2],'fit'),('x',),.01)
        invalid=charge_settings();invalid['ict1']['sample_count']=1
        with self.assertRaises(ValueError):ExperimentConfig(charge_settings_json=json.dumps(invalid))

    def test_single_monitor_cancel_failure_limit_and_tampered_observation(self):
        w,m=self.make(names=('ict1',),name='ict1')
        self.assertEqual(w.run()['status'],'completed')
        self.assertEqual(set(w.core.charge_limits),{'ict1'})
        saved=json.loads(w.path.read_text())
        observed=next(r for r in saved['records'] if r['phase']=='search' and r['state']=='observed')
        observed['measurement']['widths_mm']['x']*=1.1
        w.path.write_text(json.dumps(saved))
        with self.assertRaises(ValueError):MultipointExperiment.load(w.config,w.objective,m,w.run_dir)
        w,m=self.make(name='cancel')
        def cancel(machine,check):
            if machine.calls==6:w.request_cancel();check()
        m.hook=cancel
        self.assertEqual(w.run()['status'],'cancelled')
        self.assertEqual(w.restoration_status,'succeeded')
        w,m=self.make(name='repeated-failure')
        m.hook=lambda machine,check:setattr(machine,'reject_image',machine.calls>5)
        self.assertEqual(w.run()['status'],'repeated_measurement_failures')
        self.assertEqual(w.core.attempts,3)
        self.assertEqual(w.restoration_status,'succeeded')


if __name__=='__main__':unittest.main()
