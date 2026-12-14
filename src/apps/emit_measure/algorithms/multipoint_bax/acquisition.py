"""Output-neighborhood InfoBAX with a consistent finite-mixture marginal.

The legacy analytic/conditional-moment entropy difference is kept for replay.
Neighborhoods are recomputed from continuous minimizers. Path compression,
finite posterior samples and nearest-neighbor bandwidth remain approximations.
"""
from __future__ import annotations

import numpy as np
from scipy.linalg import cho_factor, cho_solve
from .information_mixture import gaussian_output_information, mixture_information


def mixture_moments(means, variances):
    """Gaussian moment approximation to an equal mixture of diagonal Gaussians.

    Arrays: component x query x plane. Cross-plane covariance of the component
    means is retained, even though the original plane GPs are independent.
    """
    means, variances = np.asarray(means), np.asarray(variances)
    centered = means-means.mean(axis=0)
    covariance = np.einsum("knp,knq->npq", centered, centered)/len(means)
    indices = np.arange(means.shape[-1])
    covariance[:, indices, indices] += variances.mean(axis=0)
    return means.mean(axis=0), covariance


def gaussian_entropy(covariance):
    sign, logdet = np.linalg.slogdet(covariance)
    if np.any(sign <= 0) or not np.all(np.isfinite(logdet)):
        raise FloatingPointError("Conditional output mixture has invalid covariance")
    return .5*(covariance.shape[-1]*np.log(2*np.pi*np.e)+logdet)


def mixture_entropy(means, variances):
    return gaussian_entropy(mixture_moments(means, variances)[1])


def output_information_scores(prior_entropy, means, variances, neighborhoods):
    """Entropy estimates with analytic or matched approximate marginals.

    Each output neighborhood defines a Gaussian conditional via moment matching.
    The matched marginal uses the law of total covariance over *those same*
    conditionals (including the nonuniform weights induced by overlapping kNN
    neighborhoods). Its Gaussian entropy is a surrogate, not exact GP/output MI.
    Nonnegativity follows from covariance concavity, not clipping. Identical
    output conditionals give zero information even for finite path samples.
    """
    moments = [mixture_moments(means[group], variances[group]) for group in neighborhoods]
    centers = np.array([item[0] for item in moments])
    covariances = np.array([item[1] for item in moments])
    conditional_entropy = np.mean(gaussian_entropy(covariances), axis=0)
    centered = centers-centers.mean(axis=0)
    marginal_covariance = covariances.mean(axis=0)+np.einsum('knp,knq->npq', centered, centered)/len(centers)
    matched_entropy = gaussian_entropy(marginal_covariance)
    return {'analytic_marginal': prior_entropy-conditional_entropy,
            'matched_marginal': matched_entropy-conditional_entropy,
            'marginal_entropy_gap': prior_entropy-matched_entropy}


class OutputInformation:
    def __init__(self, models, paths, outputs, supports, *, neighbors, noise_std_mm,
                 estimator="mixture_marginal", quadrature_order=16, observation_noise=None, qmc_samples=512):
        if estimator not in ("analytic_marginal", "mixture_marginal", "gaussian_neighborhood"):
            raise ValueError("Unknown output information estimator")
        self.estimator = estimator
        self.quadrature_order = quadrature_order
        self.models, self.planes = models, tuple(models)
        self.outputs = outputs
        self.noise_std_mm = noise_std_mm
        self.noise = {p: noise_std_mm for p in models}
        self.noise.update(observation_noise or {})
        if set(self.noise) != set(models) or any(not np.isfinite(v) or v <= 0 for v in self.noise.values()):
            raise ValueError("Each modeled observable requires finite positive noise")
        self.qmc_samples = qmc_samples
        self.conditionals = []
        self.neighborhoods = []
        valid = np.array([o is not None for o in outputs])
        for i, output in enumerate(outputs):
            if output is None:
                group = np.flatnonzero(~valid)
            else:
                indices = np.flatnonzero(valid)
                distances = np.array([np.linalg.norm(outputs[j]-output) for j in indices])
                # A radius includes every tie at the kth neighbor. Splitting
                # identical outputs by sample order would condition on path
                # identity and manufacture information about a constant output.
                radius = np.partition(distances, min(neighbors, len(indices))-1)[min(neighbors, len(indices))-1]
                group = indices[distances <= radius+1e-12]
            self.neighborhoods.append(group)
            per_plane = {}
            for plane, gp in models.items():
                support = supports[i]
                if not len(support):
                    per_plane[plane] = None
                    continue
                if hasattr(gp, 'support_coordinates'):
                    support = gp.support_coordinates(support)
                mean, covariance = gp.predict(support, full_cov=True)
                jitter = max(gp.scale**2*1e-8, 1e-14)
                factor = cho_factor(covariance+np.eye(len(support))*jitter, lower=True)
                residual = paths[i][plane](support)-mean
                training_projection = cho_solve(gp.factor, gp.kernel(gp.x, support))
                per_plane[plane] = (support, factor, cho_solve(factor, residual), training_projection)
            self.conditionals.append(per_plane)
        self.valid_output_fraction = float(valid.mean())

    def predictive_components(self, queries):
        """Analytic marginal entropy and path-conditional Gaussian components."""
        queries = np.atleast_2d(queries)
        prior = {p: gp.predict(queries) for p, gp in self.models.items()}
        training_cross = {p: gp.kernel(queries, gp.x) for p, gp in self.models.items()}
        means = np.empty((len(self.outputs), len(queries), len(self.planes)))
        variances = np.empty_like(means)
        for i, conditional in enumerate(self.conditionals):
            for j, plane in enumerate(self.planes):
                gp = self.models[plane]
                mean, variance = prior[plane]
                item = conditional[plane]
                if item is not None:
                    support, factor, alpha, training_projection = item
                    cross = gp.scale**2*(gp.kernel(queries, support)-training_cross[plane]@training_projection)
                    mean = mean+cross@alpha
                    variance = variance-np.sum(cross*cho_solve(factor, cross.T).T, axis=1)
                means[i, :, j] = mean
                variances[i, :, j] = np.maximum(variance, 0.)+self.noise[plane]**2
        entropy = sum(.5*np.log(2*np.pi*np.e*(prior[p][1]+self.noise[p]**2)) for p in self.planes)
        return entropy, means, variances

    def scores(self, queries, *, include_mixture=False, quadrature_order=None):
        """Paired estimator diagnostics using exactly the same paths and support."""
        entropy, means, variances = self.predictive_components(queries)
        scores = output_information_scores(entropy, means, variances, self.neighborhoods)
        if include_mixture:
            scores['mixture_marginal'] = mixture_information(means, variances, self.neighborhoods,
                order=self.quadrature_order if quadrature_order is None else quadrature_order,
                qmc_samples=self.qmc_samples)
        return scores

    def __call__(self, queries):
        entropy, means, variances = self.predictive_components(queries)
        if self.estimator == 'mixture_marginal':
            return mixture_information(means, variances, self.neighborhoods, order=self.quadrature_order,
                                       qmc_samples=self.qmc_samples)
        if self.estimator == 'gaussian_neighborhood':
            moments = [mixture_moments(means[g],variances[g]) for g in self.neighborhoods]
            return gaussian_output_information(np.array([m[0] for m in moments]),
                                               np.array([m[1] for m in moments]),order=self.quadrature_order)
        # Preserve the legacy formula and its evaluation order on checkpoint
        # replay; the additional moment-matched marginal is diagnostic only.
        conditional_entropy = np.mean([mixture_entropy(means[group], variances[group])
                                       for group in self.neighborhoods], axis=0)
        return entropy-conditional_entropy
