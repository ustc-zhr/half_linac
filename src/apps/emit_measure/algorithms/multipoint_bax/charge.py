"""Continuous workpoint charge models, independent of the scan coordinate.

Each input is one settled charge window. ICT1 and ICT2 are modeled independently;
their joint feasibility is the product of latent threshold probabilities. Actual
scan-level verification remains the responsibility of the measurement workflow.
"""
from dataclasses import dataclass

import numpy as np
from scipy.special import ndtr

from .model import GaussianProcess
from .types import charge_values


@dataclass(frozen=True)
class ChargeBaseline:
    """One charge-only observation at the starting currents, in nC."""
    current_a: tuple[float, ...]
    charges_nc: dict[str, float]
    charge_errors_nc: dict[str, float]

    def __post_init__(self):
        values, errors = charge_values(self.charges_nc, self.charge_errors_nc)
        if not values or values.keys() != errors.keys():
            raise ValueError("Each baseline charge needs a positive uncertainty")
        object.__setattr__(self, "current_a", tuple(self.current_a))
        object.__setattr__(self, "charges_nc", values)
        object.__setattr__(self, "charge_errors_nc", errors)


def baseline_mean_error(values, errors):
    """Estimate a scan mean's uncertainty from consecutive windows at one current."""
    count = len(values)
    # A run of correlated readings can yield a much larger spread of block
    # means than the independent-window estimate. Never discount that estimate.
    blocks = np.array_split(values, max(2, int(np.sqrt(count))))
    means = [np.mean(block) for block in blocks]
    return max(float(np.linalg.norm(errors) / count),
               float(np.std(values, ddof=1) / np.sqrt(count)),
               float(np.std(means, ddof=1) / np.sqrt(len(blocks))))


class CurrentGaussianProcess:
    """Expose a current-only GP on the common (current, K1) query interface."""
    def __init__(self, currents, charges, errors, *, regularize=False, **kwargs):
        # Repeating K1 at a single current does not add spatial information.
        # Bound the normalized signal SD during training so prediction, path
        # sampling and information gain all use the same covariance.
        floor = 1 / np.sqrt(len(np.unique(currents, axis=0))) if regularize else 0.
        self.base = GaussianProcess(currents, charges, errors, min_amplitude=floor, **kwargs)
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
