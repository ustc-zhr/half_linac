"""Full-scan costs, constraints and invalid data in the offline consBO control."""
from dataclasses import replace
import json
import unittest
from unittest.mock import patch

import numpy as np

from scripts import benchmark_emit_multipoint_bax_prior as benchmark
from half_linac.src.apps.emit_measure.algorithms.multipoint_bax import Recommendation, Suggestion


class ConstrainedBenchmarkTests(unittest.TestCase):
    def test_consbo_and_bax_can_use_the_same_independent_terminal_noise(self):
        def suggest(core):
            return Suggestion('ready', (.5,), core.attempts/15.)

        def full_scan_optimizer(evaluate, *args, **kwargs):
            for _ in range(3):
                evaluate((.5,))

        common = dict(seed=7721, target='x', charges='dual', protocol='paper_v5_adapted',
                      measurement_scan='adaptive_pyemittance', independent_terminal=True)
        with (patch.object(benchmark.MultipointBAX, 'propose', suggest),
              patch.object(benchmark.MultipointBAX, 'recommend', return_value=Recommendation('predicted', (.5,))),
              patch('half_linac.src.apps.emit_measure.algorithms.emittance_constrained_bo.optimize_currents',
                    side_effect=full_scan_optimizer)):
            bax = benchmark.run_case(mode='ordinary', budget=32, **common)
            cbo = benchmark.run_case(mode='consbo', budget=80, **common)
        self.assertEqual(bax['verification_measurements'], 20)
        self.assertEqual(cbo['verification_measurements'], 20)
        self.assertNotEqual(bax['measurements'], cbo['measurements'])
        for a, b in zip(bax['records'][-20:], cbo['records'][-20:], strict=True):
            self.assertEqual({k:v for k,v in a.items() if k!='measurement_id'},
                             {k:v for k,v in b.items() if k!='measurement_id'})

    def test_recorded_inactive_ict2_is_paired_and_excluded_from_training(self):
        base=benchmark.synthetic_model('xy','ict1')
        model=replace(base,optimum_candidates=None,charge_limits={
            **base.charge_limits,'ict2':benchmark.ChargeLimit(.95,.005)})
        settings=dict(seed=7101,mode='matched',target='xy',budget=43,protocol='paper_v5_adapted',
                      measurement_scan='adaptive_pyemittance',model=model,record_all_charge=True,
                      search_charge_windows=(1,1))
        one=benchmark.run_case(**settings,charges='ict1')
        two=benchmark.run_case(**settings,charges='dual')
        for a,b in zip(one['records'][:10],two['records'][:10],strict=True):
            self.assertEqual(a['recorded_charges_nc'],b['recorded_charges_nc'])
            self.assertEqual(a['charges_nc']['ict1'],b['charges_nc']['ict1'])
            self.assertNotIn('ict2',a['charges_nc'])
        self.assertIsNone(one['config']['ict2'])
        self.assertTrue(all(set(observation['charges_nc'])=={'ict1'} for observation in one['checkpoint']['observations']))
        self.assertTrue(one['charge_verification']['ict1']['passed'])
        self.assertFalse(one['recorded_charge_verification']['ict2']['passed'])
        self.assertIsNone(two['recommendation']['current_a'])

    def test_image_loss_bills_attempt_and_only_ablates_training_charge(self):
        settings=dict(seed=7271,mode='ordinary',target='xy',charges='dual',budget=42,
                      protocol='paper_v5_adapted',measurement_scan='adaptive_pyemittance',
                      search_image_failures=(1,))
        retained=benchmark.run_case(**settings)
        discarded=benchmark.run_case(**settings,retain_failed_charge=False)
        self.assertEqual(retained['records'][:11],discarded['records'][:11])
        failed=retained['records'][1]
        self.assertFalse(failed['valid'])
        self.assertFalse(failed['widths_mm'])
        self.assertEqual(set(failed['charges_nc']),{'ict1','ict2'})
        self.assertEqual(retained['checkpoint']['failures'][0]['charges_nc'],failed['charges_nc'])
        self.assertNotIn('charges_nc',discarded['checkpoint']['failures'][0])
        self.assertNotIn('1',{r['measurement_id'] for r in retained['checkpoint']['observations']})
        self.assertEqual(len(retained['checkpoint']['failures']),1)

    def test_missing_width_serializes_without_nan_or_dropping_charge(self):
        exact=benchmark.exact_widths
        records=0

        def widths(u,k1,planes):
            nonlocal records
            records+=1
            return {p:np.full_like(k1,np.nan) for p in planes} if records==1 else exact(u,k1,planes)

        with patch.object(benchmark,'exact_widths',side_effect=widths):
            row=benchmark.run_case(seed=7271,mode='ordinary',target='xy',charges='dual',budget=41,
                                   protocol='paper_v5_adapted',measurement_scan='adaptive_pyemittance')
        self.assertEqual(row['records'][0]['widths_mm'],{'x':None,'y':None})
        self.assertEqual(row['checkpoint']['failures'][0]['charges_nc'],row['records'][0]['charges_nc'])
        json.dumps(row,allow_nan=False)

    def test_charge_window_allocation_sets_observation_errors_and_preserves_terminal_noise(self):
        def suggest(core):
            phase='initial' if core.attempts<core.config.initial_queries else 'active'
            return Suggestion('ready',(.5,),core.attempts/12.,phase)

        settings=dict(seed=7221,mode='ordinary',target='xy',charges='dual',budget=33,
                      protocol='paper_v5_adapted')
        with patch.object(benchmark.MultipointBAX,'propose',suggest), patch.object(
                benchmark.MultipointBAX,'recommend',return_value=Recommendation('predicted',(.5,))):
            baseline=benchmark.run_case(**settings,search_charge_windows=(1,1))
            repeated=benchmark.run_case(**settings,search_charge_windows=(9,4))
            correlated=benchmark.run_case(**settings,search_charge_windows=(9,4),
                                          simulated_window_correlation=.6)
            assumed_independent=benchmark.run_case(**settings,search_charge_windows=(9,4),
                                                    simulated_window_correlation=.6,assumed_window_correlation=0.)
        self.assertEqual(baseline['records'][12:],repeated['records'][12:])
        self.assertEqual(repeated['records'][12:],correlated['records'][12:])
        self.assertEqual(correlated['records'][12:],assumed_independent['records'][12:])
        self.assertEqual(repeated['config']['ict2']['noise_std_nc'],.005/2.)
        self.assertAlmostEqual(correlated['config']['ict2']['noise_std_nc'],.005*np.sqrt(.7))
        self.assertEqual(assumed_independent['config']['ict2']['noise_std_nc'],.005/2.)
        observations=repeated['checkpoint']['observations']
        self.assertEqual(len(observations),12)
        for index,observation in enumerate(observations):
            expected=.005/3. if index<10 else .005/2.
            self.assertEqual(set(observation['charge_errors_nc']),{'ict1','ict2'})
            for error in observation['charge_errors_nc'].values():
                self.assertAlmostEqual(error,expected,places=15)
            self.assertEqual(repeated['records'][index]['charge_windows_per_monitor'],9 if index<10 else 4)
            observed=correlated['records'][index]
            assumed=assumed_independent['records'][index]
            self.assertEqual(observed['charges_nc'],assumed['charges_nc'])
            self.assertGreater(observed['charge_errors_nc']['ict1'],assumed['charge_errors_nc']['ict1'])
        self.assertTrue(all(row['charge_windows_per_monitor']==1 for row in repeated['records'][12:]))

    def test_refined_prior_reduces_held_out_interpolation_error(self):
        domain=benchmark.Domain((0.,),(1.,),(-1.5,1.5),50.,'xy')
        default=benchmark.frozen_prior(domain,'matched')
        coarse=benchmark.frozen_prior(domain,'matched',current_nodes=17)
        fine=benchmark.frozen_prior(domain,'matched',current_nodes=65)
        self.assertEqual(default.fingerprint,coarse.fingerprint)
        u=(np.arange(256)+.5)/256
        k1=np.linspace(-1.5,1.5,len(u))
        coordinates=np.column_stack([u,(k1+1.5)/3])
        reference=benchmark.exact_widths(u,k1,domain.planes)
        for plane in domain.planes:
            old=np.max(np.abs(coarse.plane(plane)(coordinates)/reference[plane]-1))
            new=np.max(np.abs(fine.plane(plane)(coordinates)/reference[plane]-1))
            self.assertGreater(old,.0047)
            self.assertLess(new,.00031)
            self.assertLess(new,old/10)
            common=np.column_stack([np.linspace(0,1,17),np.full(17,.37)])
            np.testing.assert_allclose(coarse.plane(plane)(common),fine.plane(plane)(common),rtol=1e-14,atol=0)
        for invalid in (1,1026,17.5,True):
            with self.subTest(invalid=invalid),self.assertRaises(ValueError):
                benchmark.frozen_prior(domain,'matched',current_nodes=invalid)

    def test_grid_ablation_preserves_config_and_initial_measurements(self):
        settings=dict(seed=7101,mode='matched',target='xy',charges='dual',budget=31,protocol='paper_v5_adapted')
        coarse=benchmark.run_case(**settings)
        fine=benchmark.run_case(**settings,prior_current_nodes=65)
        self.assertEqual(coarse['config'],fine['config'])
        self.assertEqual(coarse['records'][:10],fine['records'][:10])
        self.assertEqual(coarse['prior_current_nodes'],17)
        self.assertEqual(fine['prior_current_nodes'],65)
        self.assertEqual(len(fine['checkpoint']['physics_prior']['axes'][0]),65)
        self.assertEqual(fine['measurements'],31)
        self.assertEqual(fine['verification_measurements'],21)

    def test_synthetic_priors_remain_offline_after_serialization(self):
        from half_linac.src.apps.emit_measure.algorithms.multipoint_bax.physics_prior import (
            load_physics_prior, require_offline_prior,
        )
        domain=benchmark.Domain((0.,),(1.,),(-1.5,1.5),50.,'xy')
        for mode in ('matched','mismatched'):
            with self.subTest(mode=mode):
                prior=benchmark.frozen_prior(domain,mode)
                self.assertEqual(prior.to_dict()['provenance'].get('usage'),'algorithm_test_only')
                archived=load_physics_prior(prior.to_dict())
                self.assertEqual(archived.fingerprint,prior.fingerprint)
                require_offline_prior(archived,'offline')
                with self.assertRaisesRegex(ValueError,'offline algorithm tests only'):
                    require_offline_prior(archived,'real')

    def run_consbo(self):
        return benchmark.run_case(seed=7001,mode='consbo',target='xy',charges='dual',budget=107)

    def test_full_scan_budget_dual_constraints_and_held_out_verification(self):
        # Includes one actual GP acquisition after the three initial full scans.
        with patch.object(benchmark.MultipointBAX,'propose',side_effect=AssertionError('BAX called')):
            result=self.run_consbo()
        self.assertEqual(result['measurements'],105)
        self.assertEqual(result['unused_budget'],2)
        self.assertEqual(result['verification_measurements'],21)
        self.assertEqual(len(result['search_scans']),4)
        self.assertEqual(result['budget_scope'],'search_and_verification_no_baseline')
        self.assertIsNone(result['checkpoint'])
        scans=result['search_scans']
        search_ids={i for scan in scans for i in scan['measurement_ids']}
        verify_ids={r['measurement_id'] for r in result['records'] if r['phase']=='verification'}
        self.assertEqual(len(search_ids),84)
        self.assertFalse(search_ids & verify_ids)
        self.assertEqual(set(result['charge_verification']),{'ict1','ict2'})
        feasible=[]
        for scan in scans:
            self.assertEqual(len(scan['measurement_ids']),21)
            expected=scan['emittance'] is not None and scan['charges_nc']['ict1']>=.8 and scan['charges_nc']['ict2']>=.72
            self.assertEqual(scan['feasible'],expected)
            if expected:feasible.append(scan)
        best=min(feasible,key=lambda r:r['emittance'])
        self.assertEqual(tuple(best['current_a']),result['recommendation']['current_a'])
        self.assertEqual(scans[0]['optimizer_value'],.5)
        self.assertEqual(result['consbo_normalization_reference'],scans[0]['emittance'])

    def test_invalid_scan_is_billed_and_cannot_be_recommended(self):
        original=benchmark.exact_widths
        calls=0
        def first_bad(current,k1,planes):
            nonlocal calls
            if len(k1)==1:
                calls+=1
                if calls==1:return {p:np.array([-1.]) for p in planes}
            return original(current,k1,planes)
        with patch.object(benchmark,'exact_widths',side_effect=first_bad):
            result=self.run_consbo()
        failed=result['search_scans'][0]
        self.assertEqual(len(failed['measurement_ids']),21)
        self.assertIsNone(failed['emittance'])
        self.assertFalse(failed['feasible'])
        self.assertEqual(failed['optimizer_value'],failed['failed_scan_penalty'])
        self.assertEqual(result['measurements'],105)
        self.assertEqual(sum(not r['valid'] for r in result['records']),1)
        self.assertNotEqual(tuple(failed['current_a']),result['recommendation']['current_a'])

    def test_all_invalid_scans_retain_failure_without_fake_verification(self):
        original=benchmark.exact_widths
        def bad_measurements(current,k1,planes):
            return {p:np.array([-1.]) for p in planes} if len(k1)==1 else original(current,k1,planes)
        with patch.object(benchmark,'exact_widths',side_effect=bad_measurements):
            result=self.run_consbo()
        self.assertEqual(result['status'],'no_feasible_scan')
        self.assertEqual(result['measurements'],84)
        self.assertEqual(result['verification_measurements'],0)
        self.assertIsNone(result['recommendation']['current_a'])
        self.assertIsNone(result['verified_emittance'])
        self.assertIsNone(result['relative_regret'])
        self.assertTrue(all(r['emittance'] is None for r in result['search_scans']))

    def test_rejects_missing_constraints_and_incomplete_scan_budget(self):
        for changes in ({'charges':'none'},{'budget':83}):
            settings=dict(seed=7001,mode='consbo',target='xy',charges='dual',budget=107)
            settings.update(changes)
            with self.subTest(changes=changes), self.assertRaises(ValueError):benchmark.run_case(**settings)

    def test_protocol_is_explicit_without_changing_consbo_scan_cost(self):
        result=benchmark.run_case(seed=7001,mode='consbo',target='xy',charges='dual',budget=84,
                                  protocol='paper_v5_adapted')
        self.assertEqual(result['protocol'],'paper_v5_adapted')
        self.assertEqual(result['config']['scan_backend'],'adaptive_pyemittance')
        self.assertEqual(result['config']['width_noise_mode'],'fixed')
        self.assertEqual(result['measurements'],84)
        self.assertEqual(len(result['search_scans']),3)
        self.assertEqual(result['verification_measurements'],21)

    def test_matched_adaptive_scans_share_bax_and_consbo_measurement_rules(self):
        from half_linac.src.apps.emit_measure.algorithms.multipoint_bax.measurement_scan import AdaptiveMeasurementScan
        results=[]
        for mode,budget in (('ordinary',40),('matched',40),('consbo',120)):
            result=benchmark.run_case(seed=7101,mode=mode,target='xy',charges='dual',budget=budget,
                protocol='paper_v5_adapted',measurement_scan='adaptive_pyemittance')
            results.append(result)
            self.assertEqual(result['maximum_scan_points'],30)
            self.assertEqual(result['measurements'],budget)
            self.assertEqual(result['verification_measurements'],30)
            domain=benchmark.Domain((0.,),(1.,),(-1.5,1.5),50.,'xy')
            objective=benchmark.make_scan_objective(domain,benchmark.transport,
                transport_id='thin-lens-drift-v1',config=benchmark.Config(**result['config']))
            restored=AdaptiveMeasurementScan.from_checkpoint(objective,result['verification_scan'])
            self.assertEqual(restored.summary()['emittance_mm_mrad'],result['verified_emittance'])
            self.assertEqual(set(result['charge_verification']),{'ict1','ict2'})
            if mode=='consbo':
                self.assertEqual(len(result['search_scans']),3)
                for scan in result['search_scans']:
                    replay=AdaptiveMeasurementScan.from_checkpoint(objective,scan['scan_checkpoint'])
                    self.assertEqual(replay.attempts,len(scan['measurement_ids']))
                    self.assertEqual(replay.summary()['emittance_mm_mrad'],scan['emittance'])
            else:
                self.assertEqual(len(result['checkpoint']['observations']),10)
        self.assertEqual(results[0]['records'][:10],results[1]['records'][:10])
        self.assertEqual(results[0]['reference_optimum'],results[2]['reference_optimum'])

    def test_adaptive_failed_attempts_are_billed_without_fake_full_scans(self):
        original=benchmark.exact_widths
        def bad(current,k1,planes):
            return {p:np.array([-1.]) for p in planes} if len(k1)==1 else original(current,k1,planes)
        with patch.object(benchmark,'exact_widths',side_effect=bad):
            result=benchmark.run_case(seed=7101,mode='consbo',target='xy',charges='dual',budget=120,
                protocol='paper_v5_adapted',measurement_scan='adaptive_pyemittance')
        self.assertEqual(result['measurements'],3)
        self.assertEqual(result['verification_measurements'],0)
        self.assertIsNone(result['recommendation']['current_a'])
        self.assertTrue(all(len(s['measurement_ids'])==1 and s['emittance'] is None for s in result['search_scans']))
        with self.assertRaises(ValueError):
            benchmark.run_case(seed=7101,mode='consbo',target='xy',charges='dual',budget=119,
                protocol='paper_v5_adapted',measurement_scan='adaptive_pyemittance')


if __name__=='__main__':unittest.main()
