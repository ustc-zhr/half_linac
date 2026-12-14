"""Explicit bounded recovery, uncertainty scoring, charge gates and accounting."""
from dataclasses import replace
import json
import unittest
from unittest.mock import patch

import numpy as np

from scripts import benchmark_emit_multipoint_lcls as benchmark
from scripts.benchmark_emit_multipoint_bax_prior import frozen_prior
from test_multipoint_bax_charge import core_with_data
from test_multipoint_lcls_benchmark import AnalyticSource, config
from half_linac.src.apps.emit_measure.algorithms.multipoint_bax import ChargeLimit, MultipointBAX
from half_linac.src.apps.emit_measure.algorithms.multipoint_bax.charge import feasibility
from half_linac.src.apps.emit_measure.algorithms.multipoint_bax.recovery import propose_width_recovery
from half_linac.src.apps.emit_measure.algorithms.multipoint_bax.types import Suggestion


def stop(core):
    core._last_suggestion = Suggestion('insufficient_valid_outputs', diagnostics={'attempts':[
        dict(review=review,valid_output_fraction=0.,max_eig_nats=0.) for review in (False,True)]})
    return core.propose()


def fixture(dual=False, physics=False):
    original = core_with_data(dual=dual)
    mode = 'physics_mean' if physics else 'ordinary'
    prior = frozen_prior(original.domain, 'matched') if physics else None
    core = MultipointBAX(original.domain,original.objective,
        replace(original.config,acquisition_validity='informative_output',model_mode=mode),physics_prior=prior)
    for observation in original.observations:
        core.observe(observation)
    return core


class RecoveryTests(unittest.TestCase):
    def test_uncertainty_query_is_replayable_and_does_not_change_core_or_recommendation(self):
        core = fixture()
        stopped = stop(core)
        checkpoint = json.loads(json.dumps(core.to_checkpoint()))
        before = core.recommend()
        result = propose_width_recovery(core,stopped,used=0,limit=3)
        self.assertEqual(result.status,'ready')
        self.assertEqual(result.phase,'width_recovery')
        self.assertIsNone(result.eig_nats)
        coordinate = core.domain.normalize(result.current_a,result.k1)
        score = sum(gp.predict(coordinate)[1][0] for p,gp in core._fit().items() if p in core.domain.planes)/core.config.noise_std_mm**2
        self.assertAlmostEqual(result.diagnostics['score'],score)
        self.assertGreater(score,0.)
        self.assertEqual(core.propose(),stopped)
        self.assertEqual(core.recommend(),before)
        self.assertEqual(json.loads(json.dumps(core.to_checkpoint())),checkpoint)
        restored = MultipointBAX.from_checkpoint(core.objective,checkpoint)
        self.assertEqual(propose_width_recovery(restored,restored.propose(),used=0,limit=3),result)

    def test_joint_ict_constraints_hold_with_ordinary_and_physics_models(self):
        for physics in (False,True):
            with self.subTest(physics=physics):
                core = fixture(dual=True,physics=physics)
                result = propose_width_recovery(core,stop(core),used=0,limit=3)
                self.assertEqual(result.status,'ready')
                point = core.domain.normalize(result.current_a,result.k1)[:-1]
                probabilities,joint = feasibility(core._fit(),core.charge_limits,point)
                self.assertGreaterEqual(joint[0],core.config.minimum_feasibility_probability)
                self.assertEqual(set(result.diagnostics['charge_feasibility']),{'ict1','ict2'})
                self.assertAlmostEqual(joint[0],np.prod([v[0] for v in probabilities.values()]))
                core.config = replace(core.config,ict2=ChargeLimit(5.,.005))
                self.assertEqual(propose_width_recovery(core,stop(core),used=0,limit=3).status,'no_recovery_query')

    def test_numerical_partial_or_stale_stops_cannot_trigger_recovery(self):
        for kind in ('numerical','partial','missing','positive'):
            core = fixture()
            stopped = stop(core)
            if kind=='numerical':
                stopped=replace(stopped,status='numerical_failure')
            elif kind=='partial':
                stopped.diagnostics['attempts'][0]['valid_output_fraction']=.25
            elif kind=='missing':
                stopped.diagnostics['attempts'].pop()
            else:
                stopped.diagnostics['attempts'][1]['max_eig_nats']=.2
            core._last_suggestion=stopped
            with self.subTest(kind=kind),patch.object(core,'_search',side_effect=AssertionError('No recovery search')):
                self.assertEqual(propose_width_recovery(core,stopped,used=0,limit=3),stopped)
        core = fixture()
        stopped=stop(core)
        core.record_failure('new',(.5,),0.,'failed image')
        with self.assertRaisesRegex(ValueError,'current cached'):
            propose_width_recovery(core,stopped,used=0,limit=3)

    def test_budgets_and_numerical_failure_do_not_force_a_query(self):
        core=fixture()
        stopped=stop(core)
        with patch.object(core,'_search',side_effect=AssertionError('No recovery search')):
            self.assertEqual(propose_width_recovery(core,stopped,used=3,limit=3).status,'recovery_budget_exhausted')
            core.config=replace(core.config,query_budget=core.attempts)
            self.assertEqual(propose_width_recovery(core,stopped,used=0,limit=3).status,'budget_exhausted')
        core=fixture()
        stopped=stop(core)
        with patch.object(core,'_search',side_effect=FloatingPointError('bad covariance')):
            self.assertEqual(propose_width_recovery(core,stopped,used=0,limit=3).status,'numerical_failure')
        with self.assertRaises(ValueError):
            propose_width_recovery(core,stopped,used=4,limit=3)

    def test_benchmark_bills_failed_recovery_attempts_and_keeps_verification_out_of_training(self):
        source=AnalyticSource()
        numerical=replace(config(),acquisition_validity='informative_output')
        original=MultipointBAX.propose
        def forced_stop(core):
            if len(core.observations)<core.config.initial_queries:
                return original(core)
            core._last_suggestion=Suggestion('insufficient_valid_outputs',diagnostics={'attempts':[
                dict(review=review,valid_output_fraction=0.,max_eig_nats=0.) for review in (False,True)]})
            return core._last_suggestion
        draws=0
        def noise(rng,widths,*args):
            nonlocal draws
            draws+=1
            return np.full(2,-100.) if draws==11 else np.zeros(2)
        events=[]
        with patch.object(MultipointBAX,'propose',forced_stop),patch.object(benchmark,'draw_width_noise',side_effect=noise):
            result=benchmark.run_case(source,method='bax',seed=12,budget=50,config=numerical,
                posterior_recovery='width_variance',recovery_budget=3,relative_noise=0,event=events.append)
        self.assertEqual(result['status'],'recovery_budget_exhausted')
        self.assertEqual(result['recovery']['used'],3)
        search=[r for r in result['records'] if r['phase']=='search']
        self.assertEqual(len(search),13)
        self.assertEqual(sum(not r['valid'] for r in search),1)
        recovered=[s for s in result['selection_history'] if s['suggestion']['phase']=='width_recovery']
        self.assertEqual(len(recovered),3)
        self.assertTrue(all(s['suggestion']['eig_nats'] is None for s in recovered))
        checkpoint=result['checkpoint']
        self.assertEqual({r['measurement_id'] for r in search},
            {r['measurement_id'] for r in checkpoint['observations']+checkpoint['failures']})
        self.assertLessEqual(result['measurements'],50)
        self.assertEqual(len([e for e in events if e['kind']=='recovery_attempt']),4)
        json.dumps(result,allow_nan=False)


if __name__ == '__main__':
    unittest.main()
