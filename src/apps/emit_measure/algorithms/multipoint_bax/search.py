"""Fresh global candidates plus bounded local searches; no persistent pool."""
from __future__ import annotations

import itertools
import numpy as np
from scipy.optimize import minimize
from scipy.stats import qmc


def search_minimum(function, dimension, *, seed, points, starts, iterations, extras=(), value_gradient=None):
    engine = qmc.Sobol(d=dimension, scramble=True, seed=seed)
    design = engine.random_base2(int(np.ceil(np.log2(points))))[:points]
    # Include faces and corners, not only interior random points.
    faces = np.tile(.5, (2*dimension+1, dimension))
    for j in range(dimension):
        faces[2*j, j], faces[2*j+1, j] = 0., 1.
    candidates = [design, faces]
    if dimension <= 6:
        candidates.append(np.asarray(list(itertools.product((0., 1.), repeat=dimension))))
    if len(extras):
        candidates.append(np.atleast_2d(extras))
    candidates = np.unique(np.vstack(candidates), axis=0)
    values = np.asarray(function(candidates), dtype=float)
    values = np.where(np.isfinite(values), values, np.inf)
    finite = np.flatnonzero(np.isfinite(values))
    trace = [candidates]
    if not len(finite):
        return None, np.inf, np.vstack(trace)
    order = finite[np.argsort(values[finite])]
    best, score = candidates[order[0]].copy(), float(values[order[0]])
    penalty = max(1., abs(score))*1e6
    def local(point):
        trace.append(point[None, :].copy())
        if value_gradient is not None:
            value, gradient = value_gradient(point)
            return (value, gradient) if np.isfinite(value) else (penalty, np.zeros(dimension))
        value = float(function(point[None, :])[0])
        return value if np.isfinite(value) else penalty
    for i in order[:starts]:
        result = minimize(local, candidates[i], method="L-BFGS-B", bounds=[(0., 1.)]*dimension,
                          jac=True if value_gradient is not None else None,
                          options={"maxiter": iterations, "ftol": 1e-9, "maxls": 12})
        point = np.clip(result.x, 0., 1.)
        value = float(function(point[None, :])[0])
        if np.isfinite(value) and value < score:
            best, score = point, value
    return best, score, np.vstack(trace)


def support_subset(points, maximum):
    """Deterministic space-filling compression of a virtual execution path."""
    points = np.unique(np.asarray(points), axis=0)
    if len(points) <= maximum:
        return points
    chosen = [0]
    distances = np.sum((points-points[0])**2, axis=1)
    for _ in range(maximum-1):
        index = int(np.argmax(distances))
        chosen.append(index)
        distances = np.minimum(distances, np.sum((points-points[index])**2, axis=1))
    return points[chosen]
