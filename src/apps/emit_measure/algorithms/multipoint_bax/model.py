"""ARD RBF Gaussian process and consistent, approximately sampled functions.

RFF prior draws plus the exact-kernel Matheron correction preserve conditioning;
finite features approximate the prior covariance, not the observation likelihood.
"""
from __future__ import annotations

import numpy as np
from scipy.linalg import cho_factor, cho_solve, solve_triangular
from scipy.optimize import minimize


class GaussianProcess:
    def __init__(self, x, y, noise, *, seed=0, restarts=2, iterations=60, parameters=None,
                 min_amplitude=0.):
        self.x = np.array(x, dtype=float, copy=True)
        y, noise = np.asarray(y, dtype=float), np.asarray(noise, dtype=float)
        if (self.x.ndim != 2 or not len(self.x) or y.shape != (len(self.x),)
                or noise.shape != y.shape or not all(np.all(np.isfinite(a)) for a in (self.x, y, noise))
                or np.any(noise <= 0)):
            raise ValueError("Malformed GP training data")
        self.offset = float(np.mean(y))
        self.scale = max(float(np.std(y)), float(np.median(noise)), 1e-8)
        self.y, self.noise = (y-self.offset)/self.scale, noise/self.scale
        self.parameters = (np.asarray(parameters, dtype=float) if parameters is not None
                           else self._train(seed, restarts, iterations, min_amplitude))
        if self.parameters.shape != (self.x.shape[1]+1,) or not np.all(np.isfinite(self.parameters)):
            raise ValueError("Invalid GP hyperparameters")
        self.amplitude = float(np.exp(self.parameters[0]))
        if self.amplitude < min_amplitude * (1 - 1e-12):
            raise ValueError("GP amplitude below the configured minimum")
        self.lengths = np.exp(self.parameters[1:])
        matrix = self.kernel(self.x, self.x)+np.diag(self.noise**2+1e-10)
        self.factor = cho_factor(matrix, lower=True)
        self.alpha = cho_solve(self.factor, self.y)

    def _train(self, seed, restarts, iterations, min_amplitude):
        d = self.x.shape[1]
        delta2 = (self.x[:, None, :]-self.x[None, :, :])**2
        def loss(theta):
            amp, length = np.exp(theta[0]), np.exp(theta[1:])
            k = amp**2*np.exp(-.5*np.sum(delta2/length**2, axis=2))
            try:
                cf = cho_factor(k+np.diag(self.noise**2+1e-10), lower=True)
                alpha = cho_solve(cf, self.y)
            except np.linalg.LinAlgError:
                return 1e30, np.zeros(d+1)
            nll = .5*self.y@alpha+np.log(np.diag(cf[0])).sum()+len(self.y)*.5*np.log(2*np.pi)
            weight = cho_solve(cf, np.eye(len(self.y)))-np.outer(alpha, alpha)
            gradient = np.r_[np.sum(weight*k), [.5*np.sum(weight*k*delta2[:, :, j]/length[j]**2) for j in range(d)]]
            return float(nll), gradient
        rng = np.random.default_rng(seed)
        starts = [np.r_[0., np.full(d, np.log(.3))]]
        starts.extend(np.r_[0., rng.uniform(np.log(.1), np.log(1.), d)] for _ in range(restarts-1))
        lower = max(-4., np.log(min_amplitude)) if min_amplitude else -4.
        results = [minimize(loss, s, jac=True, method="L-BFGS-B",
                            bounds=[(lower, 4.)]+[(np.log(.03), np.log(3.))]*d,
                            options={"maxiter": iterations}) for s in starts]
        return min(results, key=lambda r: r.fun).x

    def kernel(self, a, b):
        a, b = np.atleast_2d(a), np.atleast_2d(b)
        delta = (a[:, None, :]-b[None, :, :])/self.lengths
        return self.amplitude**2*np.exp(-.5*np.sum(delta**2, axis=2))

    def predict(self, x, *, full_cov=False):
        x = np.atleast_2d(x)
        cross = self.kernel(x, self.x)
        solved = solve_triangular(self.factor[0], cross.T, lower=True)
        mean = self.offset+self.scale*(cross@self.alpha)
        if full_cov:
            cov = self.kernel(x, x)-solved.T@solved
            return mean, self.scale**2*((cov+cov.T)/2)
        variance = self.amplitude**2-np.sum(solved**2, axis=0)
        return mean, self.scale**2*np.maximum(variance, 0.)

    def posterior_cross(self, a, b):
        return self.scale**2*(self.kernel(a, b)-self.kernel(a, self.x)@cho_solve(self.factor, self.kernel(self.x, b)))

    def sample_paths(self, count, features, seed):
        rng = np.random.default_rng(seed)
        frequencies = rng.normal(size=(self.x.shape[1], features))/self.lengths[:, None]
        phases = rng.uniform(0, 2*np.pi, features)
        weights = rng.normal(size=(features, count))
        coefficient = self.amplitude*np.sqrt(2/features)
        prior_train = coefficient*np.cos(self.x@frequencies+phases)@weights
        # The noise draw is essential: omitting it makes repeated/noisy data overconfident.
        residual = self.y[:, None]-prior_train-self.noise[:, None]*rng.normal(size=(len(self.x), count))
        correction = cho_solve(self.factor, residual)
        return [FunctionPath(self, frequencies, phases, weights[:, i], correction[:, i], coefficient) for i in range(count)]


class FunctionPath:
    def __init__(self, gp, frequencies, phases, weights, correction, coefficient):
        self.gp, self.frequencies, self.phases = gp, frequencies, phases
        self.weights, self.correction, self.coefficient = weights, correction, coefficient

    def __call__(self, x):
        x = np.atleast_2d(x)
        prior = self.coefficient*np.cos(x@self.frequencies+self.phases)@self.weights
        return self.gp.offset+self.gp.scale*(prior+self.gp.kernel(x, self.gp.x)@self.correction)

    def gradient(self, x):
        x = np.atleast_2d(x)
        prior = -self.coefficient*(np.sin(x@self.frequencies+self.phases)*self.weights)@self.frequencies.T
        cross = self.gp.kernel(x, self.gp.x)*self.correction
        correction = np.einsum('nt,ntd->nd', cross, (self.gp.x[None, :, :]-x[:, None, :])/self.gp.lengths**2)
        return self.gp.scale*(prior+correction)
