"""Independent numerical checks for the offline continuous-domain BAX engine."""
import json
import hashlib
import subprocess
import sys
import unittest
from dataclasses import replace
from pathlib import Path
from unittest.mock import patch

import numpy as np

from repo_bootstrap import ensure_repo_import_path
ensure_repo_import_path(__file__)
from half_linac.src.apps.emit_measure.algorithms.multipoint_bax import Config, Domain, MultipointBAX, Observation, ScanObjective
from half_linac.src.apps.emit_measure.algorithms.multipoint_bax.acquisition import OutputInformation, mixture_entropy
from half_linac.src.apps.emit_measure.algorithms.multipoint_bax.model import GaussianProcess
from half_linac.src.apps.emit_measure.algorithms.multipoint_bax.search import search_minimum
from half_linac.src.apps.emit_measure.algorithms.infobax.provenance import historical_source_bytes


def transport(k, plane):
    return np.column_stack((1+(-1 if plane == 'x' else 1)*k, np.ones(len(k))))


def setup(target='x', **changes):
    domain = Domain((0.,), (1.,), (-1.5, 1.5), 50., target)
    config = replace(Config(posterior_samples=4, features=128, search_points=8, local_starts=1,
                            local_iterations=8, path_support=8, output_neighbors=2, gp_restarts=1), **changes)
    objective = ScanObjective(domain, transport, transport_id='analytic-thin-lens', scan_points=config.virtual_scan_points)
    return domain, config, objective


def populate(core, n=10):
    for i in range(n):
        suggestion = core.propose()
        widths = {}
        for plane in core.domain.planes:
            r11, r12 = transport(np.array([suggestion.k1]), plane)[0]
            emit = .01*(1+4*(suggestion.current_a[0]-.27)**2)
            widths[plane] = float(np.sqrt(emit*(r11*r11*1.5+r12*r12/1.5)))
        core.observe(Observation(str(i), suggestion.current_a, suggestion.k1, widths))


class ModelTests(unittest.TestCase):
    def test_posterior_matches_independent_dense_reference(self):
        x = np.array([[0.], [.4], [.9]])
        y, noise = np.array([.2, .6, .25]), np.array([.02, .04, .03])
        gp = GaussianProcess(x, y, noise, parameters=np.log([1.2, .3]))
        z = np.array([[.1], [.7]])
        kernel = lambda a, b: 1.2**2*np.exp(-.5*((a[:, None, 0]-b[None, :, 0])/.3)**2)
        a = kernel(x, x)+np.diag((noise/gp.scale)**2+1e-10)
        cross = kernel(z, x)
        mean = gp.offset+gp.scale*cross@np.linalg.solve(a, (y-gp.offset)/gp.scale)
        covariance = gp.scale**2*(kernel(z, z)-cross@np.linalg.solve(a, cross.T))
        actual_mean, actual_cov = gp.predict(z, full_cov=True)
        np.testing.assert_allclose(actual_mean, mean, atol=1e-12)
        np.testing.assert_allclose(actual_cov, covariance, atol=1e-12)

    def test_function_samples_are_consistent_and_calibrated(self):
        gp = GaussianProcess([[0.], [.5], [1.]], [.15, .3, .2], [.03]*3, parameters=np.log([1., .35]))
        points = np.array([[.1], [.5], [.8]])
        paths = gp.sample_paths(2500, 1024, 7)
        samples = np.array([p(points) for p in paths])
        mean, cov = gp.predict(points, full_cov=True)
        np.testing.assert_allclose(samples.mean(0), mean, atol=.003)
        np.testing.assert_allclose(np.cov(samples.T), cov, atol=.00012, rtol=.2)
        np.testing.assert_array_equal(paths[0](points), paths[0](points))
        np.testing.assert_allclose(paths[0](points[::-1])[::-1], paths[0](points), atol=1e-14)

    def test_hyperparameter_training_improves_likelihood_and_is_repeatable(self):
        x = np.linspace(0, 1, 15)[:, None]
        y = .3+.1*np.sin(3*x[:, 0])
        first = GaussianProcess(x, y, np.full(15, .005), seed=9)
        second = GaussianProcess(x, y, np.full(15, .005), seed=9)
        np.testing.assert_array_equal(first.parameters, second.parameters)
        self.assertLess(np.mean((first.predict(x)[0]-y)**2), 1e-5)


class ObjectiveAndSearchTests(unittest.TestCase):
    def test_virtual_scan_matches_shared_reconstruction_and_known_moments(self):
        for target in ['x', 'y', 'xy']:
            d, _, objective = setup(target)
            widths = {}
            for plane in d.planes:
                r = objective.projections[plane]
                widths[plane] = np.sqrt(.012*(r[:, 0]**2*1.8-2*.3*r[:, 0]*r[:, 1]+r[:, 1]**2*1.09/1.8))
            known = .012*objective.beta_gamma
            self.assertAlmostEqual(objective.from_widths(widths)[0], known, places=11)
            self.assertAlmostEqual(objective.reconstruct(widths), known, places=11)

    def test_invalid_width_and_determinant_are_not_clipped(self):
        _, _, objective = setup()
        self.assertTrue(np.isinf(objective.from_widths({'x': np.full(21, -.1)})[0]))
        r = objective.projections['x']
        # Positive widths can nevertheless reconstruct a nonphysical matrix.
        invalid = np.sqrt(.01*(r[:, 0]**2+r[:, 1]**2+2.2*r[:, 0]*r[:, 1]))
        self.assertTrue(np.isinf(objective.from_widths({'x': invalid})[0]))
        with self.assertRaises(ValueError):
            ScanObjective(objective.domain, lambda k,p: np.ones((len(k),2)), transport_id='singular')

    def test_global_local_search_reaches_unlisted_interior_and_boundary(self):
        for optimum in [np.array([.237, .619, .783]), np.array([0., 1., .4])]:
            point, value, trace = search_minimum(lambda x: np.sum((x-optimum)**2, axis=1), 3,
                seed=7, points=32, starts=3, iterations=30)
            self.assertLess(value, 1e-10)
            np.testing.assert_allclose(point, optimum, atol=1e-5)

    def test_search_recovers_multimodal_and_near_tie_objectives(self):
        for gap in [.2, 1e-5]:
            a, b = np.array([.2, .3]), np.array([.8, .7])
            point, value, _ = search_minimum(lambda x: np.minimum(np.sum((x-a)**2, axis=1), gap+np.sum((x-b)**2, axis=1)),
                2, seed=2, points=64, starts=8, iterations=20)
            self.assertLess(value, 1e-8)


class InformationTests(unittest.TestCase):
    def test_output_information_against_binary_sign_quadrature(self):
        from scipy.special import ndtri, ndtr
        from scipy.integrate import quad
        gp=GaussianProcess([[0.],[1.]],[0.,0.],[.1,.1],parameters=np.log([10.,.03]))
        support=np.array([[.5]])
        mean,cov=gp.predict(support,full_cov=True)
        sigma=float(np.sqrt(cov[0,0]));noise=.7*sigma
        samples=mean[0]+sigma*ndtri((np.arange(200)+.5)/200)
        paths=[{'x':lambda x,v=v: np.full(len(x),v)} for v in samples]
        outputs=[np.array([float(v>mean[0])]) for v in samples]
        information=OutputInformation({'x':gp},paths,outputs,[support]*200,neighbors=100,noise_std_mm=noise)
        estimate=information(support)[0]
        # Independent continuous-channel integral; finite normal quantiles
        # approximate its distribution in the estimator under test.
        def integrand(z):
            probability=ndtr(z/.7)
            entropy=0. if probability in (0.,1.) else -probability*np.log(probability)-(1-probability)*np.log1p(-probability)
            return entropy*np.exp(-z*z/2)/np.sqrt(2*np.pi)
        reference=np.log(2)-quad(integrand,-10,10,epsabs=1e-11)[0]
        self.assertGreater(estimate,0.)
        self.assertAlmostEqual(estimate,reference,delta=.005)

    def test_moment_entropy_includes_between_component_covariance(self):
        means = np.array([[[0., 0.]], [[2., 2.]]])
        variance = np.ones_like(means)*.25
        covariance = np.array([[1.25, 1.], [1., 1.25]])
        expected = .5*np.log((2*np.pi*np.e)**2*np.linalg.det(covariance))
        self.assertAlmostEqual(mixture_entropy(means, variance)[0], expected, places=12)

    def test_conditional_information_matches_scalar_dense_reference(self):
        gp = GaussianProcess([[0.], [1.]], [.2, .3], [.01, .01], parameters=np.log([1., .3]))
        support = np.array([[.5]])
        mean, cov = gp.predict(support, full_cov=True)
        paths = [{'x': lambda x: gp.predict(x)[0]} for _ in range(4)]
        info = OutputInformation({'x': gp}, paths, [np.array([i/3]) for i in range(4)],
                                 [support]*4, neighbors=1, noise_std_mm=.01, estimator='analytic_marginal')
        x = np.array([[.3]])
        cross = gp.posterior_cross(x, support)[0,0]
        prior = gp.predict(x)[1][0]
        conditional = prior-cross**2/(cov[0,0]+max(gp.scale**2*1e-8, 1e-14))
        expected = .5*np.log((prior+.01**2)/(conditional+.01**2))
        self.assertAlmostEqual(info(x)[0], expected, places=12)

    def test_identical_outputs_have_no_singleton_execution_path_shortcut(self):
        gp = GaussianProcess([[0.], [1.]], [.2, .3], [.02]*2, parameters=np.log([1., .3]))
        paths = [{'x': p} for p in gp.sample_paths(4, 128, 3)]
        info = OutputInformation({'x': gp}, paths, [np.array([.5])]*4,
                                 [np.array([[.3]])]*4, neighbors=1, noise_std_mm=.02)
        self.assertTrue(all(len(group) == 4 for group in info.neighborhoods))

    def test_tied_output_neighborhoods_are_invariant_to_sample_order(self):
        gp = GaussianProcess([[0.], [1.]], [.2, .3], [.02]*2, parameters=np.log([1., .3]))
        paths = [{'x': p} for p in gp.sample_paths(4, 128, 3)]
        outputs = [np.array([v]) for v in (0., 0., 1., 1.)]
        supports = [np.array([[.3]])]*4
        first = OutputInformation({'x': gp}, paths, outputs, supports, neighbors=1, noise_std_mm=.02)
        order = [3, 1, 2, 0]
        second = OutputInformation({'x': gp}, [paths[i] for i in order], [outputs[i] for i in order],
                                   supports, neighbors=1, noise_std_mm=.02)
        self.assertTrue(all(len(group) == 2 for group in first.neighborhoods))
        np.testing.assert_allclose(first([[.3], [.7]]), second([[.3], [.7]]), atol=1e-14)


class LifecycleTests(unittest.TestCase):
    def test_checkpoint_reproduces_pending_and_future_queries(self):
        for estimator in ('mixture_marginal', 'gaussian_neighborhood'):
            with self.subTest(estimator=estimator):
                d, c, o = setup(information_estimator=estimator)
                core = MultipointBAX(d,o,c)
                populate(core)
                pending = core.propose()
                restored = MultipointBAX.from_checkpoint(o,json.loads(json.dumps(core.to_checkpoint())))
                self.assertEqual(pending,restored.propose())
                self.assertEqual(core.recommend(),restored.recommend())
                self.assertEqual(pending.status, 'ready')
                observation = Observation('next',pending.current_a,pending.k1,{'x':.2})
                core.observe(observation);restored.observe(observation)
                self.assertEqual(core.propose(),restored.propose())

    def test_repeat_coordinates_allowed_but_measurement_ids_unique(self):
        d,c,o = setup(query_budget=10)
        core = MultipointBAX(d,o,c)
        core.observe(Observation('a',(.4,),.2,{'x':.1}))
        core.observe(Observation('b',(.4,),.2,{'x':.11}))
        with self.assertRaises(ValueError):core.observe(Observation('b',(.5,),.2,{'x':.12}))
        with self.assertRaises(ValueError):core.observe(Observation('c',(1.1,),.2,{'x':.12}))
        for i in range(8):core.record_failure(f'failed-{i}',(.4,),.2,'image unavailable')
        self.assertEqual(core.propose().status,'budget_exhausted')
        self.assertEqual(core.recommend().status,'insufficient_data')

    def test_zero_or_negative_information_never_reports_convergence(self):
        d,c,o = setup()
        core = MultipointBAX(d,o,c);populate(core)
        for score, expected in [(0.,'information_stalled'),(-.1,'numerical_failure')]:
            core._last_suggestion = None
            with patch.object(OutputInformation,'__call__',lambda self,x: np.full(len(np.atleast_2d(x)),score)):
                suggestion = core.propose()
            self.assertEqual(suggestion.status,expected)
            self.assertIsNone(suggestion.current_a)
            self.assertEqual(len(suggestion.diagnostics['attempts']),2)

    def test_core_import_has_no_device_or_gui_side_effects(self):
        code = "from repo_bootstrap import ensure_repo_import_path; ensure_repo_import_path('scripts/replay_emit_infobax.py'); import half_linac.src.apps.emit_measure.algorithms.multipoint_bax; import sys; assert not any(x in sys.modules for x in ['epics', 'PyQt5', 'gotacc'])"
        subprocess.run([sys.executable,'-c',code],cwd=Path(__file__).resolve().parents[1],check=True)

    def test_core_has_no_reference_evaluator(self):
        d,c,o=setup()
        self.assertEqual(set(vars(o)),{'domain','k1','scan_coordinates','projections','inverses','beta_gamma',
                                       'fingerprint','designs','fit_covariances','max_relative_emittance_error'})
        self.assertFalse(hasattr(MultipointBAX(d,o,c),'source'))

    def test_legacy_algorithm_source_hash_preserved_after_import_relocation(self):
        root = Path(__file__).resolve().parents[1]
        digest = hashlib.sha256(historical_source_bytes(root,'src/optimization/infobax/algorithm.py')).hexdigest()
        self.assertEqual(digest, '47d541fd6191b607dcb83f07694009a87e619341e2da531af68b7a16057bb68e')

    def test_all_invalid_samples_remain_visible(self):
        d,c,o = setup()
        core = MultipointBAX(d,o,c);populate(core)
        with patch.object(o,'evaluate',lambda paths,u: np.full(len(np.atleast_2d(u)),np.inf)):
            self.assertEqual(core.propose().status,'insufficient_valid_outputs')
            self.assertEqual(core.recommend().status,'no_valid_recommendation')

    def test_numerical_failure_is_reported_after_independent_review(self):
        d,c,o = setup()
        core = MultipointBAX(d,o,c);populate(core)
        with patch.object(core,'_information',side_effect=FloatingPointError('invalid covariance')) as information:
            suggestion=core.propose()
        self.assertEqual(suggestion.status,'numerical_failure')
        self.assertEqual(information.call_count,2)

    def test_checkpoint_rejects_wrong_transport_or_engine(self):
        d,c,o = setup()
        core = MultipointBAX(d,o,c);populate(core)
        checkpoint=core.to_checkpoint()
        different=ScanObjective(d,transport,transport_id='different-lattice')
        with self.assertRaises(ValueError):MultipointBAX.from_checkpoint(different,checkpoint)
        checkpoint['schema']='half_infobax_checkpoint_v4'
        with self.assertRaises(ValueError):MultipointBAX.from_checkpoint(o,checkpoint)

    def test_virtual_objective_gradient_matches_finite_difference(self):
        for target in ['x','xy']:
            d,c,o=setup(target)
            core=MultipointBAX(d,o,c);populate(core)
            paths=core._paths(42,8)
            checked=0
            for path in paths:
                value,gradient=o.value_gradient(path,np.array([.4]))
                if not np.isfinite(value):continue
                left=o.evaluate(path,[[.4-1e-6]])[0];right=o.evaluate(path,[[.4+1e-6]])[0]
                np.testing.assert_allclose(gradient,[(right-left)/2e-6],rtol=1e-4,atol=1e-6)
                checked+=1
            self.assertGreater(checked,0)


if __name__ == '__main__':
    unittest.main()
