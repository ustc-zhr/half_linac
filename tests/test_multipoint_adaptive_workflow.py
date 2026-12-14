"""Matched measured/virtual scans with durable costs, ICTs and recovery."""
from dataclasses import asdict, replace
import copy
import json
import unittest

import numpy as np

import test_multipoint_workflow as fixtures
from half_linac.src.apps.emit_measure.algorithms.multipoint_bax import make_scan_objective
from half_linac.src.apps.emit_measure.algorithms.multipoint_bax.benchmark import transport
from half_linac.src.apps.emit_measure.algorithms.multipoint_bax.profiles import experiment_config
from half_linac.src.apps.emit_measure.algorithms.multipoint_bax.types import fingerprint
from half_linac.src.apps.emit_measure.multipoint_workflow import ExperimentConfig, MultipointExperiment
from half_linac.src.apps.emit_measure.multipoint_framework import CONTRACT_SCHEMA, _objective
from half_linac.src.apps.emit_measure.multipoint_transport import freeze_scan_transport
from scripts.compare_emit_multipoint_experiments import audit_run


class AdaptiveWorkflowTests(unittest.TestCase):
    def setUp(self):
        self.fixture=fixtures.WorkflowTests();self.fixture.setUp()
        self.addCleanup(self.fixture.doCleanups)

    def make(self,mode='ordinary',target='xy',name='run',budget=None,names=('ict1','ict2')):
        old,machine=self.fixture.make(mode=mode,target=target,name=name,names=names)
        budget=budget or (74 if target=='xy' else 54)
        config=replace(old.config,numerical=experiment_config('paper_v5_adapted',base=old.config.numerical,
            query_budget=budget),measurement_scan='adaptive_pyemittance')
        objective=make_scan_objective(old.domain,transport,transport_id='matched-test',config=config.numerical)
        workflow=MultipointExperiment(config,objective,machine,old.run_dir,physics_prior=old.physics_prior)
        return workflow,machine

    def test_modes_targets_budget_and_independent_charge_windows(self):
        initial=[]
        for mode,target,names in (('ordinary','xy',('ict1','ict2')),
                                  ('physics_mean','xy',('ict1','ict2')),('ordinary','x',('ict1',))):
            with self.subTest(mode=mode,target=target):
                w,m=self.make(mode=mode,target=target,name=mode+target,names=names)
                result=w.run()
                self.assertEqual(result['status'],'completed',result['error'])
                reserve=30 if target=='xy' else 20
                self.assertEqual(w.core.config.query_budget,14)
                self.assertEqual(len(w.records),2*reserve+14)
                self.assertEqual(m.calls,len(w.records))
                for phase in ('baseline','verification'):
                    rows=[r for r in w.records if r['phase']==phase]
                    self.assertEqual(len(rows),reserve)
                    self.assertEqual(w.scan_summaries[phase]['status'],'complete')
                    self.assertEqual([r['scan_index'] for r in rows],list(range(reserve)))
                    self.assertFalse(w.core._ids & {r['measurement_id'] for r in rows})
                    self.assertTrue(all(set(r['measurement']['charge_windows'])==set(names) for r in rows))
                self.assertTrue(all(v['passed'] for v in w.verification_charge.values()))
                self.assertEqual(m.snapshot(),w.initial)
                loaded=MultipointExperiment.load(w.config,w.objective,m,w.run_dir)
                before=m.calls
                self.assertEqual(loaded.run()['status'],'completed')
                self.assertEqual(m.calls,before)
                if target=='xy':initial.append([(o.current_a,o.k1) for o in w.core.observations[:10]])
        self.assertEqual(initial[0],initial[1])

    def test_completed_point_pause_replays_without_remeasurement(self):
        w,m=self.make()
        def pause(data):
            if len(data['records'])==12 and data['records'][-1]['state']=='observed':
                w.request_pause()
        w.progress=pause
        self.assertEqual(w.run()['status'],'paused')
        self.assertEqual(m.calls,12)
        stored=json.loads(json.dumps(w.records))
        loaded=MultipointExperiment.load(w.config,w.objective,m,w.run_dir)
        self.assertEqual(loaded.run()['status'],'completed',loaded.error)
        self.assertEqual(loaded.records[:12],stored)
        self.assertEqual(m.calls,len(loaded.records))

    def test_crash_intent_is_billed_recovered_and_not_silently_retried(self):
        w,m=self.make()
        captured=[]
        def capture(data):
            if len(data['records'])==4 and data['records'][-1]['state']=='pending' and not captured:
                captured.append(copy.deepcopy(data));w.request_pause()
        w.progress=capture
        self.assertEqual(w.run()['status'],'paused')
        w.path.write_text(json.dumps(captured[0]))
        m.current=[.3]
        loaded=MultipointExperiment.load(w.config,w.objective,m,w.run_dir)
        self.assertEqual(loaded.status,'recovery_required')
        with self.assertRaises(RuntimeError):loaded.run()
        loaded.manual_move()
        before=m.calls
        self.assertEqual(loaded.run()['status'],'baseline_measurement_failed')
        self.assertEqual(m.calls,before)
        self.assertEqual(len(loaded.records),4)
        self.assertEqual(loaded.records[-1]['state'],'interrupted')
        self.assertIsNone(loaded.core)

    def test_bad_image_and_bad_verification_charge_are_not_successes(self):
        w,m=self.make(name='image')
        m.hook=lambda machine,check:setattr(machine,'reject_image',machine.calls==12)
        self.assertEqual(w.run()['status'],'baseline_measurement_failed')
        self.assertEqual(len(w.records),12)
        self.assertEqual(set(w.records[-1]['charge']),{'ict1','ict2'})
        self.assertIn(w.records[-1]['error'],w.error)
        self.assertEqual(w.scan_summaries['baseline']['attempts'],12)
        self.assertEqual(w.restoration_status,'succeeded')
        w,m=self.make(name='charge')
        m.hook=lambda machine,check:setattr(machine,'bad_charge',machine.calls>44)
        self.assertEqual(w.run()['status'],'verification_charge_failed',w.error)
        self.assertEqual(w.scan_summaries['verification']['attempts'],30)
        self.assertFalse(w.confirmed_improvement)
        with self.assertRaises(ValueError):w.manual_move(apply_verified=True)

    def test_search_image_failure_retains_charge_across_pause_and_reload(self):
        for mode in ('ordinary','physics_mean'):
            with self.subTest(mode=mode):
                w,m=self.make(mode=mode,name=mode)
                m.hook=lambda machine,check:setattr(machine,'reject_image',machine.calls in (32,38))

                def pause(payload):
                    if len(payload['records'])==32 and payload['records'][-1]['state']=='failed':
                        w.request_pause()

                w.progress=pause
                self.assertEqual(w.run()['status'],'paused',w.error)
                self.assertEqual(m.snapshot(),w.initial)
                calls=m.calls
                loaded=MultipointExperiment.load(w.config,w.objective,m,w.run_dir)
                self.assertEqual(m.calls,calls)
                self.assertEqual(loaded.run()['status'],'completed',loaded.error)
                failures=loaded.core.failures
                self.assertEqual([r['measurement_id'] for r in failures],['point-31','point-37'])
                self.assertTrue(all(set(r['charges_nc'])=={'ict1','ict2'} for r in failures))
                self.assertEqual(len(loaded.core.observations),12)
                models=loaded.core._fit()
                self.assertEqual([len(models[name].base.y) for name in ('ict1','ict2')],[14,14])
                self.assertEqual(m.calls,len(loaded.records))
                self.assertTrue(all(s['passed'] for s in loaded.verification_charge.values()))
                self.assertEqual(m.snapshot(),loaded.initial)

    def test_consecutive_search_image_failures_stop_even_with_valid_charge(self):
        w,m=self.make()
        m.hook=lambda machine,check:setattr(machine,'reject_image',31<=machine.calls<=33)
        outcome=w.run()
        self.assertEqual(outcome['status'],'repeated_measurement_failures',outcome['error'])
        self.assertEqual(m.calls,33)
        self.assertEqual(w.core.attempts,3)
        self.assertFalse(w.core.observations)
        self.assertTrue(all(set(failure['charges_nc'])=={'ict1','ict2'} for failure in w.core.failures))
        self.assertIsNone(w.recommendation)
        self.assertEqual(outcome['restoration_status'],'succeeded')
        self.assertEqual(m.snapshot(),w.initial)
        reloaded=MultipointExperiment.load(w.config,w.objective,m,w.run_dir)
        self.assertEqual(reloaded.core.failures,w.core.failures)
        self.assertEqual(m.calls,33)

    def test_target_budget_and_archive_plan_are_validated_before_io(self):
        with self.assertRaises(ValueError):self.make(budget=69)
        with self.assertRaises(ValueError):ExperimentConfig(measurement_scan='adaptive_pyemittance')
        w,m=self.make()
        w.progress=lambda data:w.request_pause() if len(data['records'])==12 and data['records'][-1]['state']=='observed' else None
        w.run()
        saved=json.loads(w.path.read_text());before=m.calls
        for mutate in (lambda d:d['records'][10]['scan_request'].update(stage='coarse'),
                       lambda d:d['records'][1].update(k1=.123),
                       lambda d:d['records'][0]['measurement']['widths_mm'].update(x=1.)):
            bad=copy.deepcopy(saved);mutate(bad);w.path.write_text(json.dumps(bad))
            with self.assertRaises(ValueError):MultipointExperiment.load(w.config,w.objective,m,w.run_dir)
        self.assertEqual(m.calls,before)

    def test_old_config_without_measurement_protocol_keeps_fixed_replay(self):
        w,m=self.fixture.make(mode='ordinary')
        self.assertEqual(w.run()['status'],'completed')
        saved=json.loads(w.path.read_text())
        del saved['config']['measurement_scan']
        saved.pop('scan_summaries')
        saved['config_fingerprint']=fingerprint(saved['config'])
        w.path.write_text(json.dumps(saved))
        loaded=MultipointExperiment.load(w.config,w.objective,m,w.run_dir)
        self.assertEqual(loaded.config.measurement_scan,'fixed')
        self.assertEqual(loaded.config.scan_budget('xy'),5)
        before=m.calls;loaded.run();self.assertEqual(m.calls,before)

    def test_archive_audit_recomputes_adaptive_fit_and_all_ict_windows(self):
        w,m=self.make()
        grid=w.objective.k1
        continuous=freeze_scan_transport(lambda k:{p:transport(np.array([k]),p)[0] for p in w.domain.planes},grid,w.domain.planes)
        contract=dict(schema=CONTRACT_SCHEMA,config=asdict(w.config),domain=asdict(w.domain),scan_k1=grid.tolist(),
            projections={p:transport(grid,p).tolist() for p in w.domain.planes},continuous_transport=continuous)
        w.objective=_objective(contract)
        self.assertEqual(w.run()['status'],'completed',w.error)
        (w.run_dir/'multipoint_framework.json').write_text(json.dumps(contract))
        before=w.path.read_bytes()
        audit_run(w.run_dir)
        self.assertEqual(w.path.read_bytes(),before)
        saved=json.loads(before);saved['verification_charge']['ict2']['value']+=.1
        w.path.write_text(json.dumps(saved))
        with self.assertRaisesRegex(ValueError,'charge'):
            audit_run(w.run_dir)


if __name__=='__main__':unittest.main()
