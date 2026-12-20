"""Continuous joint charge constraints and multi-observable information."""
from dataclasses import replace
import json
import unittest

import numpy as np

from repo_bootstrap import ensure_repo_import_path
ensure_repo_import_path(__file__)
from half_linac.src.apps.emit_measure.algorithms.multipoint_bax import (
    ChargeLimit, Config, Domain, MultipointBAX, Observation, ScanObjective,
)
from half_linac.src.apps.emit_measure.algorithms.multipoint_bax.acquisition import OutputInformation
from half_linac.src.apps.emit_measure.algorithms.multipoint_bax.benchmark import transport
from half_linac.src.apps.emit_measure.algorithms.multipoint_bax.charge import (
    ChargeBaseline, CurrentGaussianProcess, baseline_mean_error, feasibility,
)
from half_linac.src.apps.emit_measure.algorithms.multipoint_bax.information_mixture import mixture_information
from half_linac.src.apps.emit_measure.algorithms.multipoint_bax.model import GaussianProcess
from half_linac.src.apps.emit_measure.algorithms.multipoint_bax.search import search_minimum


def core_with_data(dual=True, target='x'):
    domain = Domain((0.,), (1.,), (-1.5, 1.5), 50., target)
    config = Config(seed=8, initial_queries=10, query_budget=24, posterior_samples=4,
        features=64, search_points=16, local_starts=2, local_iterations=20,
        path_support=8, output_neighbors=2, gp_restarts=1, gp_iterations=30,
        information_qmc_samples=64, entropy_quadrature_order=8,
        ict1=ChargeLimit(.6, .005), ict2=ChargeLimit(.4, .005) if dual else None)
    objective = ScanObjective(domain, transport, transport_id='charge-test')
    core = MultipointBAX(domain, objective, config)
    for i, (u, k1) in enumerate(( (u,k) for u in (.05,.3,.6,.9) for k in np.linspace(-1.5,1.5,5) )):
        widths = {}
        for plane in domain.planes:
            r = transport(np.array([k1]), plane)[0]
            widths[plane] = np.sqrt(.01*(1+4*(u-.75)**2)*(1.5*r[0]**2+r[1]**2/1.5))
        charges = {'ict1': 1-u}
        if dual: charges['ict2'] = .2+u
        core.observe(Observation(str(i), (u,), k1, widths, {p: .001 for p in widths}, charges))
    return core


class ChargeConstraintTests(unittest.TestCase):
    def test_baseline_error_keeps_window_noise_and_serial_variation(self):
        errors = [.004] * 16
        self.assertAlmostEqual(baseline_mean_error([.4] * 16, errors), .001)
        alternating = [.398, .402] * 8
        self.assertGreater(baseline_mean_error(sorted(alternating), errors),
                           baseline_mean_error(alternating, errors))

    def test_flat_charge_at_two_currents_does_not_collapse_signal_scale(self):
        for repeats in (1, 5):
            currents = [[0.], [1.]] * repeats
            gp = CurrentGaussianProcess(currents, [.39] * len(currents), [.004] * len(currents),
                                        regularize=True)
            self.assertGreaterEqual(gp.base.amplitude, 1 / np.sqrt(2) - 1e-12)
            self.assertGreater(gp.predict([[.5, .5]])[1][0], 0.)
            with self.assertRaisesRegex(ValueError, 'amplitude'):
                CurrentGaussianProcess(currents, [.39] * len(currents), [.004] * len(currents),
                                       regularize=True, parameters=[-4., 0.])

    def test_baseline_charge_recovers_feasible_start_without_training_widths(self):
        fixture = core_with_data()
        start = ChargeBaseline((.43,), {'ict1': .426, 'ict2': .398}, {'ict1': .001, 'ict2': .001})
        config = replace(fixture.config, ict1=ChargeLimit(.415, .006), ict2=ChargeLimit(.395, .0035))
        legacy = MultipointBAX(fixture.domain, fixture.objective, config)
        core = MultipointBAX(fixture.domain, fixture.objective, config, charge_baseline=start)
        for row in fixture.observations[:5] + fixture.observations[-5:]:
            sample = replace(row, charges_nc={'ict1': .425, 'ict2': .391})
            core.observe(sample)
            legacy.observe(sample)
        self.assertEqual(core.attempts, 10)
        np.testing.assert_array_equal(core._fit()['x'].parameters, legacy._fit()['x'].parameters)
        self.assertEqual(legacy.recommend().status, 'no_feasible_recommendation')
        self.assertEqual(core.propose().status, 'ready')
        saved = json.loads(json.dumps(core.to_checkpoint()))
        loaded = MultipointBAX.from_checkpoint(core.objective, saved)
        self.assertEqual(loaded.charge_baseline, start)
        self.assertEqual(loaded.propose(), core.propose())
        self.assertEqual(loaded.recommend(), core.recommend())
        saved.pop('charge_baseline')
        with self.assertRaisesRegex(ValueError, 'baseline'):
            MultipointBAX.from_checkpoint(core.objective, saved)

    def test_contracts_and_atomic_missing_charge_rejection(self):
        with self.assertRaises(ValueError): Config(ict2=ChargeLimit(.3,.01))
        with self.assertRaises(ValueError): ChargeLimit(0.,.01)
        with self.assertRaises(ValueError): Config(ict1=ChargeLimit(.3,.01), information_estimator='analytic_marginal')
        core = core_with_data()
        before = core.attempts
        with self.assertRaises(ValueError):
            core.observe(Observation('bad', (.2,), 0., {'x': .2}, charges_nc={'ict1': .8}))
        self.assertEqual(core.attempts, before)
        self.assertNotIn('bad', core._ids)

    def test_search_reaches_constraint_boundary_and_narrow_region(self):
        for low, high in ((.2,.4), (.333333,.333334)):
            point, value, _ = search_minimum(lambda u:(u[:,0]-.75)**2, 1,
                constraints=lambda u:np.column_stack((u[:,0]-low, high-u[:,0])),
                seed=42, points=8, starts=2, iterations=30)
            self.assertIsNotNone(point)
            self.assertGreaterEqual(point[0],low)
            self.assertLessEqual(point[0],high)
            self.assertAlmostEqual(point[0],high,delta=1e-6)
        point, _, _ = search_minimum(lambda u:u[:,0]**2, 1,
            constraints=lambda u:np.column_stack((u[:,0]-.6,.4-u[:,0])),
            seed=42,points=8,starts=2,iterations=30)
        self.assertIsNone(point)

    def test_search_rechecks_margins_at_returned_point(self):
        gate = .95
        just_below = np.nextafter(gate, 0.)

        def constraints(currents):
            current = currents[:, 0]
            boundary = just_below if len(current) == 1 else gate
            return (np.where(current == .5, boundary, gate + current - .5) - gate)[:, None]

        point, _, _ = search_minimum(lambda u: (u[:, 0] - .5)**2, 1, constraints=constraints,
                                     seed=42, points=8, starts=2, iterations=30)
        self.assertIsNotNone(point)
        self.assertGreater(float(point[0]), .5)
        self.assertGreaterEqual(float(constraints(point[None, :])[0, 0]), 0.)

    def test_current_gp_is_invariant_to_scan_coordinate_and_charge_units(self):
        gp = CurrentGaussianProcess([[0.],[1.]], [.8,.4], [.01,.01], parameters=np.log([1.,.3]))
        query = np.array([[.2,0.],[.2,1.]])
        mean, variance = gp.predict(query)
        np.testing.assert_array_equal(mean[:1],mean[1:])
        np.testing.assert_array_equal(variance[:1],variance[1:])
        for path in gp.sample_paths(4,64,17):
            np.testing.assert_array_equal(path(query)[:1],path(query)[1:])
        np.testing.assert_array_equal(gp.support_coordinates(query),[[.2,.5]])
        probability,joint = feasibility({'ict1':gp}, {'ict1':ChargeLimit(.5,.01)}, [[.2]])
        np.testing.assert_array_equal(joint,probability['ict1'])

    def test_joint_recommendation_checkpoint_and_failed_image_charge(self):
        for dual in (False,True):
            core = core_with_data(dual)
            result = core.recommend()
            self.assertEqual(result.status,'predicted')
            self.assertLess(result.current_a[0],.45)
            if dual:self.assertGreater(result.current_a[0],.15)
            self.assertGreaterEqual(result.joint_charge_feasibility,.95)
            self.assertAlmostEqual(result.joint_charge_feasibility,np.prod(list(result.charge_feasibility.values())))
            # propose() can change previous_minima and thus the next recommendation's
            # starting points. Compare each checkpoint against its own source state.
            before = MultipointBAX.from_checkpoint(core.objective, json.loads(json.dumps(core.to_checkpoint())))
            self.assertEqual(before.recommend(), result)
            suggestion = core.propose()
            self.assertEqual(suggestion.status,'ready')
            after = core.recommend()
            restored = MultipointBAX.from_checkpoint(core.objective,json.loads(json.dumps(core.to_checkpoint())))
            self.assertEqual(restored.recommend(), after)
            self.assertEqual(restored.propose(), suggestion)
            self.assertEqual(restored.recommend(), core.recommend())
            restored.record_failure('lost-beam',(.4,),0.,'invalid image',charges_nc={'ict1':0.},charge_errors_nc={'ict1':.005})
            self.assertEqual(restored.attempts,21)
            self.assertEqual(len(restored._fit()['ict1'].base.y),21)
            if dual:self.assertEqual(len(restored._fit()['ict2'].base.y),20)
            replay = MultipointBAX.from_checkpoint(core.objective,json.loads(json.dumps(restored.to_checkpoint())))
            self.assertEqual(replay.to_checkpoint(),restored.to_checkpoint())

    def test_no_feasible_recommendation_does_not_return_unconstrained_minimum(self):
        core = core_with_data()
        core.config = replace(core.config,ict1=ChargeLimit(3.,.005))
        result = core.recommend()
        self.assertEqual(result.status,'no_feasible_recommendation')
        self.assertIsNone(result.current_a)

    def test_two_planes_and_two_monitors_can_complete_an_active_query(self):
        core = core_with_data(target='xy')
        suggestion = core.propose()
        self.assertEqual(suggestion.status,'ready')
        u,k1 = suggestion.current_a[0],suggestion.k1
        widths = {}
        for plane in core.domain.planes:
            r = transport(np.array([k1]),plane)[0]
            widths[plane] = np.sqrt(.01*(1+4*(u-.75)**2)*(1.5*r[0]**2+r[1]**2/1.5))
        core.observe(Observation('active',suggestion.current_a,k1,widths,
            charges_nc={'ict1':1-u,'ict2':.2+u}))
        self.assertEqual(core.attempts,21)
        recommendation = core.recommend()
        self.assertEqual(recommendation.status,'predicted')
        self.assertGreaterEqual(recommendation.joint_charge_feasibility,.95)
        self.assertGreaterEqual(1-recommendation.current_a[0],.6)
        self.assertGreaterEqual(.2+recommendation.current_a[0],.4)

    def test_joint_information_includes_charge_when_widths_are_uninformative(self):
        # Three channels: width is identical across paths; only the ICT channels
        # distinguish outputs. Independent scalar integration provides a reference.
        from test_multipoint_bax_information import scalar_information_reference
        groups = [np.array([0]),np.array([1])]
        means = np.array([[0.,-.8,0.],[0.,.8,0.]])[:,None,:]
        variance = np.ones_like(means)
        expected = scalar_information_reference(np.array([-.8,.8]),np.ones(2),groups)
        for dimension in (3,4):
            m = means if dimension==3 else np.pad(means,((0,0),(0,0),(0,1)))
            v = np.ones_like(m)
            score = mixture_information(m,v,groups,qmc_samples=4096)[0]
            self.assertAlmostEqual(score,expected,delta=4e-4)
            self.assertAlmostEqual(mixture_information(m,v,groups)[0],expected,delta=1e-4)
            self.assertGreaterEqual(score,0.)
            self.assertLessEqual(score,np.log(2))
            scaled = m.copy(); scaled[:,:,1] *= 1000
            scaled_v = v.copy(); scaled_v[:,:,1] *= 1e6
            self.assertAlmostEqual(score,mixture_information(scaled,scaled_v,groups,qmc_samples=4096)[0],places=12)
        np.testing.assert_array_equal(mixture_information(means,variance,[np.array([0,1])]*2),[0.])

    def test_observable_noise_uses_each_channels_units(self):
        gp = GaussianProcess([[0.,0.],[1.,1.]],[.1,.2],[.01,.01],parameters=np.log([1.,.3,.3]))
        charge = CurrentGaussianProcess([[0.],[1.]],[.8,.4],[.02,.02],parameters=np.log([1.,.3]))
        models = {'x':gp,'ict1':charge}
        paths = [{'x':p,'ict1':q} for p,q in zip(gp.sample_paths(4,32,2),charge.sample_paths(4,32,3))]
        info = OutputInformation(models,paths,[np.array([.2]),np.array([.3]),np.array([.6]),np.array([.8])],
            [np.empty((0,2))]*4,neighbors=1,noise_std_mm=.01,observation_noise={'ict1':.2})
        query = np.array([[.5,.5]])
        _,_,variance = info.predictive_components(query)
        np.testing.assert_allclose(variance[:,:,0],np.broadcast_to(gp.predict(query)[1]+.01**2,(4,1)))
        np.testing.assert_allclose(variance[:,:,1],np.broadcast_to(charge.predict(query)[1]+.2**2,(4,1)))


if __name__=='__main__':unittest.main()
