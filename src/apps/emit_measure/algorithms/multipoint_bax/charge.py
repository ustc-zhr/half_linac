"""Continuous workpoint charge models, independent of the scan coordinate.

Each input is one settled charge window. ICT1 and ICT2 are modeled independently;
their joint feasibility is the product of latent threshold probabilities. Actual
scan-level verification remains the responsibility of the measurement workflow.
"""
import numpy as np
from scipy.special import ndtr

from .model import GaussianProcess


class CurrentGaussianProcess:
    """Expose a current-only GP on the common (current, K1) query interface."""
    def __init__(self, currents, charges, errors, **kwargs):
        self.base = GaussianProcess(currents, charges, errors, **kwargs)
        self.x = np.column_stack((self.base.x, np.full(len(self.base.x), .5)))
        self.scale, self.factor, self.parameters = self.base.scale, self.base.factor, self.base.parameters

    def kernel(self, a, b):
        return self.base.kernel(np.atleast_2d(a)[:, :-1], np.atleast_2d(b)[:, :-1])

    def predict(self, x, *, full_cov=False):
        return self.base.predict(np.atleast_2d(x)[:, :-1], full_cov=full_cov)

    def sample_paths(self, count, features, seed):
        return [CurrentPath(p) for p in self.base.sample_paths(count, features, seed)]

    def support_coordinates(self, coordinates):
        return query_coordinates(np.unique(np.asarray(coordinates)[:, :-1], axis=0))


class CurrentPath:
    def __init__(self, path):
        self.path = path

    def __call__(self, x):
        return self.path(np.atleast_2d(x)[:, :-1])


def query_coordinates(currents):
    currents = np.atleast_2d(currents)
    return np.column_stack((currents, np.full(len(currents), .5)))


def feasibility(models, limits, currents):
    coordinates = query_coordinates(currents)
    probabilities = {}
    for name, limit in limits.items():
        mean, variance = models[name].predict(coordinates)
        deviation = np.sqrt(np.maximum(variance, 0.))
        probability = (mean >= limit.minimum_nc).astype(float)
        uncertain = deviation > 0
        probability[uncertain] = ndtr((mean[uncertain]-limit.minimum_nc)/deviation[uncertain])
        probabilities[name] = probability
    joint = np.prod(list(probabilities.values()), axis=0) if probabilities else np.ones(len(coordinates))
    return probabilities, joint
