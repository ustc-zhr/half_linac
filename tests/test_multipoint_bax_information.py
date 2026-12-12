"""Independent identities and analytic references for output-information estimates."""
import unittest
from dataclasses import replace
import numpy as np
from scipy.special import ndtri
from scipy.integrate import quad
from scipy.stats import norm

from repo_bootstrap import ensure_repo_import_path
ensure_repo_import_path(__file__)
from half_linac.src.apps.emit_measure.algorithms.multipoint_bax import Config, Domain, MultipointBAX, Observation, ScanObjective
from half_linac.src.apps.emit_measure.algorithms.multipoint_bax.acquisition import OutputInformation, output_information_scores
from half_linac.src.apps.emit_measure.algorithms.multipoint_bax.benchmark import transport
from half_linac.src.apps.emit_measure.algorithms.multipoint_bax.model import GaussianProcess
from half_linac.src.apps.emit_measure.algorithms.multipoint_bax.information_mixture import gaussian_output_information, mixture_information


def scalar_information_reference(means, variances, groups):
    """Independent adaptive integration of sum p(o,y) log[p(y|o)/p(y)]."""
    means, deviations = np.asarray(means), np.sqrt(variances)
    def integrand(y):
        density = norm.pdf(y, means, deviations)
        conditional = np.array([density[g].mean() for g in groups])
        positive = conditional > 0
        if not positive.any():
            return 0.
        return np.sum(conditional[positive]*np.log(conditional[positive]/conditional.mean()))/len(groups)
    return quad(integrand, np.min(means-12*deviations), np.max(means+12*deviations),
                epsabs=1e-11, points=means.tolist(), limit=200)[0]


class InformationIdentityTests(unittest.TestCase):
    def test_gaussian_conditionals_match_independent_integral(self):
        means = np.array([-.8, .2, .9])
        variances = np.array([.6, .4, .9])
        groups = [np.array([i]) for i in range(3)]
        expected = scalar_information_reference(means,variances,groups)
        score = gaussian_output_information(means[:,None,None],variances[:,None,None,None],order=32)[0]
        self.assertAlmostEqual(score,expected,delta=1e-6)

    def test_correlated_two_plane_binary_channel_matches_scalar_sufficient_statistic(self):
        direction = np.array([.8,-.4])
        covariance = np.array([[.9,.45],[.45,.7]])
        snr = float(direction@np.linalg.solve(covariance,direction))
        expected = scalar_information_reference(np.array([-1.,1.])*np.sqrt(snr),np.ones(2),
                                                [np.array([0]),np.array([1])])
        means = np.array([-direction,direction])[:,None,:]
        score = gaussian_output_information(means,np.broadcast_to(covariance,(2,1,2,2)),order=48)[0]
        self.assertAlmostEqual(score,expected,delta=1e-6)

    def test_gaussian_conditionals_keep_constant_output_and_discrete_entropy_bound(self):
        means = np.array([-1.,1.])[:,None,None]
        covariances = np.ones((2,1,1,1))*1e-4
        self.assertAlmostEqual(gaussian_output_information(means,covariances)[0],np.log(2),places=12)
        np.testing.assert_array_equal(gaussian_output_information(np.zeros_like(means),covariances),[0.])

    def test_constant_output_zero_for_every_query_despite_finite_sample_moments(self):
        gp = GaussianProcess([[0.], [1.]], [.2, .3], [.02]*2, parameters=np.log([1., .3]))
        queries = np.linspace(.05, .95, 25)[:, None]
        for seed in range(12):
            paths = [{'x': p} for p in gp.sample_paths(16, 256, seed)]
            info = OutputInformation({'x': gp}, paths, [np.array([.5])]*16,
                                     [np.array([[.3]])]*16, neighbors=4, noise_std_mm=.02)
            scores = info.scores(queries, include_mixture=True)
            np.testing.assert_allclose(scores['matched_marginal'], 0., atol=1e-12)
            np.testing.assert_allclose(scores['mixture_marginal'], 0., atol=1e-12)
            np.testing.assert_allclose(scores['analytic_marginal']-scores['matched_marginal'],
                                       scores['marginal_entropy_gap'], atol=1e-12)
        self.assertGreater(abs(scores['analytic_marginal']).max(), .1)

    def test_linear_gaussian_information_matches_closed_form_for_one_and_two_planes(self):
        # O~N(0,1), Y=beta*O+independent normal noise. No GP, search, or
        # execution paths enter this reference, so it independently checks entropy.
        z = ndtri((np.arange(4096)+.5)/4096)
        for beta, noise in [(np.array([1.3]), np.array([.7])),
                            (np.array([1.3, -.8]), np.array([.7, .4]))]:
            means = (z[:, None]*beta)[..., None, :]
            variances = np.broadcast_to(noise**2, means.shape)
            groups = [np.array([i]) for i in range(len(z))]
            score = output_information_scores(np.array([0.]), means, variances, groups)['matched_marginal'][0]
            expected = .5*np.log1p(np.sum(beta**2/noise**2))
            self.assertAlmostEqual(score, expected, delta=5e-4)

    def test_query_independent_of_output_has_zero_information(self):
        means = np.broadcast_to(np.array([[[.2, .3]]]), (16, 4, 2))
        variances = np.broadcast_to(np.array([[[.01, .03]]]), means.shape)
        groups = [np.arange(i, i+4)%16 for i in range(16)]
        scores = output_information_scores(np.zeros(4), means, variances, groups)
        np.testing.assert_allclose(scores['matched_marginal'], 0., atol=1e-12)
        np.testing.assert_allclose(mixture_information(means, variances, groups), 0., atol=1e-12)

    def test_separated_binary_output_respects_entropy_bound_without_moment_projection(self):
        means = np.array([-1., 1.])[:, None, None]
        variances = np.ones_like(means)*1e-4
        groups = [np.array([0]), np.array([1])]
        score = mixture_information(means, variances, groups)[0]
        self.assertAlmostEqual(score, np.log(2), places=12)
        moment = output_information_scores(np.zeros(1), means, variances, groups)['matched_marginal'][0]
        self.assertGreater(moment, 4.)

    def test_overlapping_mixture_matches_independent_adaptive_integral(self):
        means = np.array([0., 1., 2.])
        variances = np.array([.5, .7, .8])
        groups = [np.array([0]), np.array([0, 1]), np.array([0, 1, 2])]
        expected = scalar_information_reference(means, variances, groups)
        for order, tolerance in ((16, 2e-5), (32, 1e-7)):
            score = mixture_information(means[:, None, None], variances[:, None, None], groups, order=order)[0]
            self.assertAlmostEqual(score, expected, delta=tolerance)

    def test_two_independent_binary_channels_have_additive_information(self):
        means = np.array([[-.8, -.5], [-.8, .5], [.8, -.5], [.8, .5]])
        variances = np.broadcast_to(np.array([.9**2, .7**2]), means.shape)
        groups = [np.array([i]) for i in range(4)]
        binary_groups = [np.array([0]), np.array([1])]
        expected = sum(scalar_information_reference(np.array([-a, a]), np.full(2, s**2), binary_groups)
                       for a, s in ((.8, .9), (.5, .7)))
        score = mixture_information(means[:, None, :], variances[:, None, :], groups, order=32)[0]
        self.assertAlmostEqual(score, expected, delta=1e-7)

    def test_duplicate_output_labels_and_path_permutation_preserve_information(self):
        means = np.array([0., 1., 2.])[:, None, None]
        variances = np.ones_like(means)*.7
        groups = [np.array([0, 1]), np.array([0, 1]), np.array([2])]
        score = mixture_information(means, variances, groups)[0]
        self.assertAlmostEqual(score, mixture_information(means, variances, groups*2)[0], places=12)
        permutation = np.array([2, 0, 1])
        inverse = np.argsort(permutation)
        reordered = mixture_information(means[permutation], variances[permutation],
                                        [inverse[g] for g in groups[::-1]])[0]
        self.assertAlmostEqual(score, reordered, places=12)

    def test_overlapping_unequal_neighborhoods_use_their_induced_marginal(self):
        means = np.array([0., 2., 7.])[:, None, None]
        variances = np.ones_like(means)*.3
        groups = [np.array([0]), np.array([0, 1]), np.array([0, 1, 2])]
        centers = np.array([0., 1., 3.])
        variances_given_output = np.array([.3, 1.3, .3+26/3])
        expected = .5*np.log(variances_given_output.mean()+np.var(centers))-.5*np.log(variances_given_output).mean()
        score = output_information_scores(np.zeros(1), means, variances, groups)['matched_marginal'][0]
        self.assertAlmostEqual(score, expected, places=12)
        self.assertGreaterEqual(score, 0.)

    def test_old_checkpoint_preserves_old_estimator(self):
        d = Domain((0.,), (1.,), (-1.5, 1.5), 50.)
        objective = ScanObjective(d, transport, transport_id='test')
        for version in ('v2', 'v3'):
            config = Config(information_estimator='analytic_marginal', posterior_samples=4, features=128,
                            search_points=8, local_starts=1, local_iterations=8, path_support=8, output_neighbors=2)
            core = MultipointBAX(d, objective, config)
            for i in range(config.initial_queries):
                suggestion = core.propose()
                r = transport(np.array([suggestion.k1]), 'x')[0]
                width = float(np.sqrt(.01*(1+4*(suggestion.current_a[0]-.27)**2)*(r[0]**2*1.5+r[1]**2/1.5)))
                core.observe(Observation(str(i), suggestion.current_a, suggestion.k1, {'x':width}))
            checkpoint = core.to_checkpoint()
            checkpoint['implementation'] = 'rbf-width-output-neighborhood-'+version
            del checkpoint['config']['information_estimator']
            del checkpoint['config']['entropy_quadrature_order']
            restored = MultipointBAX.from_checkpoint(objective, checkpoint)
            self.assertEqual(restored.config.information_estimator, 'analytic_marginal')
            self.assertEqual(restored.propose(), core.propose())
        with self.assertRaises(ValueError):replace(Config(), information_estimator='unknown')
        with self.assertRaises(ValueError):replace(Config(), entropy_quadrature_order=1)


if __name__ == '__main__':unittest.main()
