"""Real profile mapping and shared image/ICT acquisition with injected PVs only."""
import json
from pathlib import Path
import tempfile
import time
from types import SimpleNamespace
import unittest

import numpy as np

from repo_bootstrap import ensure_repo_import_path
ensure_repo_import_path(__file__)
from half_linac.src.shared.machine_profile import load_app_context,resolve_channel
from half_linac.src.apps.emit_measure.algorithms.multipoint_bax import Config,Domain,ScanObjective
from half_linac.src.apps.emit_measure.algorithms.multipoint_bax.benchmark import transport
from half_linac.src.apps.emit_measure.infobax_ict1 import ICT1WindowSampler
from half_linac.src.apps.emit_measure.measurement_service import MeasurementSnapshot,ScanChargeMonitor
from half_linac.src.apps.emit_measure.multipoint_machine import FrameworkMultipointMachine
from half_linac.src.apps.emit_measure.multipoint_workflow import ExperimentConfig,MultipointExperiment
from half_linac.src.apps.emit_measure.optimization import OptimizationVariable


class MachineAdapterTests(unittest.TestCase):
    def setUp(self):
        self.temporary=tempfile.TemporaryDirectory();self.addCleanup(self.temporary.cleanup)
        self.directory=Path(self.temporary.name)
        self.context=load_app_context('emit_measure',machine_id='half',control_backend='real')
        self.pvs={key:resolve_channel(self.context,element,channel) for key,element,channel in (
            ('s','SS01','current_set'),('sr','SS01','current_readback'),
            ('k','QT02','K1'),('q','QT02','current_set'),('qr','QT02','current_readback'),('image','PRF07','image'))}
        self.values={self.pvs['s']:1.,self.pvs['sr']:1.,self.pvs['k']:0.,self.pvs['q']:0.,self.pvs['qr']:0.,'exposure':1.}
        self.reads=[];self.writes=[];self.images=0;self.reject_restore=False;self.drift=False
        def get(pv,**kwargs):
            self.reads.append(pv)
            if pv==self.pvs['image']:
                self.images+=1
                u=self.values[self.pvs['s']]/2;k=self.values[self.pvs['k']]
                variance=.04*(1+3*(u-.25)**2)*((1-k)**2+1)*(1+.001*np.sin(self.images))
                coords=np.linspace(-2.,2.,64);x,y=np.meshgrid(coords,coords)
                image=1000*np.exp(-x*x/(2*variance)-y*y/(2*.08))
                if self.drift:self.values[self.pvs['sr']]+=.1
                return image.ravel()
            return self.values.get(pv)
        def put(pv,value,**kwargs):
            self.writes.append((pv,value))
            if self.reject_restore and pv==self.pvs['s'] and value==1.:return 0
            self.values[pv]=value
            if pv==self.pvs['s']:self.values[self.pvs['sr']]=value
            if pv==self.pvs['k']:self.values[self.pvs['q']]=self.values[self.pvs['qr']]=value
            return 1
        self.get,self.put=get,put

    def make(self, **config_options):
        domain=Domain((0.,),(2.,),(-1.,1.),50.)
        numerical=Config(seed=2,query_budget=22,virtual_scan_points=5,posterior_samples=4,features=64,
            search_points=8,local_starts=1,local_iterations=5,path_support=8,output_neighbors=2,gp_restarts=1,gp_iterations=20,
            information_qmc_samples=32,entropy_quadrature_order=4,noise_std_mm=.003)
        settings={name:dict(element_id=e,channel='charge',unit='nC',pv=name,scale=1.,retention=.8,
            # Distinct updates are required even when wall-clock resolution is coarse.
            trim_fraction=.1,sample_count=3,sample_interval_s=.001,minimum_samples=3,minimum_valid_fraction=.8,stale_timeout_s=3.)
            for name,e in (('ict1','ICT01'),('ict2','ICT02'))}
        config=ExperimentConfig(numerical,charge_settings_json=json.dumps(settings),**config_options)
        samplers={}
        for name,s in settings.items():
            sampler=ICT1WindowSampler(dict(s,allow_zero=True))
            sampler.pv=SimpleNamespace(get_with_metadata=lambda **kwargs:dict(value=1.,timestamp=time.time(),severity=0,status=0))
            samplers[name]=sampler
        measurement=MeasurementSnapshot(self.pvs['image'],(64,64),(-2.,2.,-2.,2.),3,0.,0.,screen='PRF07')
        machine=FrameworkMultipointMachine(self.context,(OptimizationVariable('SS01',0.,2.),),domain,measurement,config,
            scan_quad='QT02',exposure_pv='exposure',settle_time=0.,motion_timeout=.1,
            get=self.get,put=self.put,charge_samplers=samplers)
        objective=ScanObjective(domain,transport,transport_id='test',scan_points=5)
        return MultipointExperiment(config,objective,machine,self.directory/'run'),machine

    def test_image_receipt_hook_fires_once_per_acquired_frame(self):
        _, machine = self.make()
        initial = machine.snapshot()
        machine.prepare(initial, self.directory)
        receipts = []
        try:
            result = machine.acquire((1.,), .1, "sample", lambda: None, self.directory,
                                     on_image_received=lambda: receipts.append(self.images))
            self.assertEqual(receipts, [1, 2, 3])
            self.assertEqual(len(result["metadata"]["frames"]), len(receipts))
            machine.acquire((1.,), .1, "regular", lambda: None, None)
            self.assertEqual(receipts, [1, 2, 3])
        finally:
            machine.restore(initial)

    def test_actual_shared_point_path_and_restore_with_no_construction_io(self):
        w,m=self.make()
        self.assertFalse(self.reads);self.assertFalse(self.writes)
        result=w.run()
        self.assertEqual(result['status'],'completed',result['error'])
        self.assertEqual(result['restoration_status'],'succeeded')
        self.assertEqual(self.values[self.pvs['s']],1.)
        self.assertEqual(self.values[self.pvs['k']],0.)
        self.assertEqual(self.images,3*len(w.records))
        self.assertEqual(result['config']['raw_frame_policy'], 'scans')
        self.check_retention(w, {'baseline', 'verification'})
        self.assertTrue(all(r['measurement']['metadata']['freshness']=='timed_unverified' for r in w.records))
        self.assertTrue(all(v['passed'] for v in w.verification_charge.values()))

    def check_retention(self, workflow, retained):
        saved = json.loads(workflow.path.read_text())
        paths = []
        core = saved['core']
        self.assertEqual(len(core['observations']) + len(core['failures']), 12)
        for record in saved['records']:
            point = record['measurement']
            if record['state'] == 'observed':
                self.assertIn('x', point['widths_mm'])
                self.assertIn('x', point['errors_mm'])
            else:
                self.assertTrue(record['error'])
            self.assertEqual(set(record['charge']), {'ict1', 'ict2'})
            self.assertEqual(len(point['metadata']['frames']), 3)
            for frame in point['metadata']['frames']:
                self.assertTrue({'sigx', 'sigy', 'quality'} <= frame.keys())
                self.assertEqual('raw_path' in frame, record['phase'] in retained)
                if 'raw_path' in frame:
                    paths.append(Path(frame['raw_path']))
        self.assertCountEqual(paths, workflow.run_dir.rglob('*.npz'))
        self.assertEqual((workflow.run_dir/'frames').exists(), bool(retained))

    def test_none_retains_numeric_samples_and_charge_without_raw_files(self):
        workflow, _ = self.make(raw_frame_policy='none')
        self.assertEqual(workflow.run()['status'], 'completed')
        self.check_retention(workflow, set())

    def test_all_saves_every_measurement(self):
        workflow, _ = self.make(raw_frame_policy='all')
        self.assertEqual(workflow.run()['status'], 'completed')
        self.check_retention(workflow, {'baseline', 'search', 'verification'})

    def test_underresolved_frame_preserves_evidence_and_stops_the_baseline(self):
        get = self.get

        def get_with_narrow_frame(pv, **kwargs):
            raw = get(pv, **kwargs)
            if pv == self.pvs['image'] and self.images == 2:
                coords = np.linspace(-2., 2., 64)
                x, y = np.meshgrid(coords, coords)
                return (1000*np.exp(-x*x/(2*.065**2)-y*y/(2*.08))).ravel()
            return raw

        self.get = get_with_narrow_frame
        workflow, machine = self.make()
        result = workflow.run()
        self.assertEqual(result['status'], 'baseline_measurement_failed')
        self.assertEqual(result['error'], 'K₁ = -1 m⁻² · X image frame 2: underresolved')
        self.assertEqual(result['restoration_status'], 'succeeded')
        self.assertEqual(machine.snapshot(), result['initial'])
        self.assertIsNone(workflow.core)
        saved = json.loads(workflow.path.read_text())
        self.assertEqual(saved['error'], result['error'])
        self.assertEqual(len(saved['records']), 1)
        record = saved['records'][0]
        self.assertEqual(record['state'], 'failed')
        self.assertEqual(record['error'], 'X image frame 2: underresolved')
        self.assertNotIn('widths_mm', record['measurement'])
        self.assertEqual({name: summary['status'] for name, summary in record['charge'].items()},
                         {'ict1': 'valid', 'ict2': 'valid'})
        point = record['measurement']['metadata']
        self.assertEqual(point['ict1_window_id'], record['measurement_id'])
        frames = point['frames']
        self.assertEqual([frame['quality']['x']['status'] for frame in frames],
                         ['usable', 'underresolved', 'usable'])
        for frame in frames:
            with np.load(frame['raw_path'], allow_pickle=False) as image:
                self.assertEqual(image['raw'].size, 64*64)

    def test_readback_drift_rejects_measurement_and_attempts_both_restores(self):
        w,m=self.make();self.drift=True
        result=w.run()
        self.assertEqual(result['status'],'failed')
        self.assertEqual(result['restoration_status'],'succeeded')
        self.assertEqual(w.records[0]['state'],'failed')
        self.assertIn((self.pvs['s'],1.),self.writes)
        self.assertIn((self.pvs['k'],0.),self.writes)
        self.assertEqual(self.values[self.pvs['sr']],1.)

    def test_exposure_drift_prevents_resume_and_failed_supply_does_not_skip_quad_restore(self):
        w,m=self.make()
        initial=m.snapshot();m.prepare(initial,self.directory)
        self.values['exposure']=2.
        with self.assertRaises(RuntimeError):m.verify_snapshot(initial)
        self.values['exposure']=1.
        m.apply_current((.4,),lambda:None);m.quad.move(.5,lambda:None)
        self.reject_restore=True
        with self.assertRaises(RuntimeError):m.restore(initial)
        self.assertEqual(self.values[self.pvs['k']],initial['scan_k1'])

    def test_zero_charge_is_opt_in_and_stale_or_alarm_samples_still_rejected(self):
        for allow,expected in ((False,'invalid'),(True,'valid')):
            monitor=ScanChargeMonitor(dict(element_id='ICT01',scale=1.,allow_zero=allow,stale_timeout_s=3.))
            monitor.pv=SimpleNamespace(get_with_metadata=lambda **kwargs:dict(value=0.,timestamp=time.time(),severity=0,status=0))
            sample=monitor.read(window_opened_at=time.time()-1)
            self.assertEqual(sample['status'],expected)
        for timestamp,severity in ((time.time()-10,0),(time.time(),2)):
            monitor.pv=SimpleNamespace(get_with_metadata=lambda **kwargs:dict(value=0.,timestamp=timestamp,severity=severity,status=0))
            self.assertEqual(monitor.read(window_opened_at=time.time()-1)['status'],'invalid')


if __name__=='__main__':unittest.main()
