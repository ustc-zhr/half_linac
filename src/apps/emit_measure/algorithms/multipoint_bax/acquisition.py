"""Output-neighborhood InfoBAX, using moment-matched conditional predictions.

This follows the *output* approximation in the public BAX implementation, not
execution-path entropy. Neighborhoods are recomputed from continuous minimizers.
Path compression and nearest-neighbor bandwidth are explicit approximations.
"""
from __future__ import annotations

import numpy as np
from scipy.linalg import cho_factor, cho_solve


def mixture_entropy(means, variances):
    """Gaussian moment approximation to an equal mixture of diagonal Gaussians.

    Arrays: component x query x plane. Cross-plane covariance of the component
    means is retained, even though the original plane GPs are independent.
    """
    means, variances = np.asarray(means), np.asarray(variances)
    centered = means-means.mean(axis=0)
    covariance = np.einsum("knp,knq->npq", centered, centered)/len(means)
    indices = np.arange(means.shape[-1])
    covariance[:, indices, indices] += variances.mean(axis=0)
    sign, logdet = np.linalg.slogdet(covariance)
    if np.any(sign <= 0) or not np.all(np.isfinite(logdet)):
        raise FloatingPointError("Conditional output mixture has invalid covariance")
    return .5*(means.shape[-1]*np.log(2*np.pi*np.e)+logdet)


class OutputInformation:
    def __init__(self, models, paths, outputs, supports, *, neighbors, noise_std_mm):
        self.models, self.planes = models, tuple(models)
        self.outputs = outputs
        self.noise_std_mm = noise_std_mm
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
                mean, covariance = gp.predict(support, full_cov=True)
                jitter = max(gp.scale**2*1e-8, 1e-14)
                factor = cho_factor(covariance+np.eye(len(support))*jitter, lower=True)
                residual = paths[i][plane](support)-mean
                training_projection = cho_solve(gp.factor, gp.kernel(gp.x, support))
                per_plane[plane] = (support, factor, cho_solve(factor, residual), training_projection)
            self.conditionals.append(per_plane)
        self.valid_output_fraction = float(valid.mean())

    def __call__(self, queries):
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
                variances[i, :, j] = np.maximum(variance, 0.)+self.noise_std_mm**2
        entropy = sum(.5*np.log(2*np.pi*np.e*(prior[p][1]+self.noise_std_mm**2)) for p in self.planes)
        conditional_entropy = np.mean([mixture_entropy(means[group], variances[group])
                                       for group in self.neighborhoods], axis=0)
        return entropy-conditional_entropy
