"""Fresh global candidates plus bounded local searches; no persistent pool."""
from __future__ import annotations

import itertools
import numpy as np
from scipy.optimize import minimize
from scipy.stats import qmc


def search_minimum(function, dimension, *, seed, points, starts, iterations, extras=(), value_gradient=None,
                   constraints=None, diagnostics=None):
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
    return refine_candidates(function, candidates, starts, iterations, value_gradient=value_gradient,
                             constraints=constraints, diagnostics=diagnostics)


def _record_solver(diagnostics, result):
    if diagnostics is not None:
        diagnostics['solves'].append(dict(success=bool(result.success), status=int(result.status),
                                          iterations=int(result.nit), message=str(result.message)))


def refine_candidates(function, candidates, starts, iterations, *, value_gradient=None,
                      constraints=None, diagnostics=None, feasible_starts_only=False):
    """Rank the supplied coordinates and retain the best eligible point across local solves."""
    if diagnostics is not None:
        diagnostics.update(candidates=len(candidates), solves=[])
    values = np.asarray(function(candidates), dtype=float)
    values = np.where(np.isfinite(values), values, np.inf)
    if constraints is not None:
        return constrained_minimum(function, constraints, candidates, values, starts, iterations,
                                   diagnostics=diagnostics, feasible_starts_only=feasible_starts_only)
    finite = np.flatnonzero(np.isfinite(values))
    if diagnostics is not None:
        diagnostics.update(eligible=len(finite), solver='L-BFGS-B')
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
            return (value, gradient) if np.isfinite(value) else (penalty, np.zeros_like(point))
        value = float(function(point[None, :])[0])
        return value if np.isfinite(value) else penalty
    for i in order[:starts]:
        result = minimize(local, candidates[i], method="L-BFGS-B", bounds=[(0., 1.)]*candidates.shape[1],
                          jac=True if value_gradient is not None else None,
                          options={"maxiter": iterations, "ftol": 1e-9, "maxls": 12})
        _record_solver(diagnostics, result)
        point = np.clip(result.x, 0., 1.)
        value = float(function(point[None, :])[0])
        if np.isfinite(value) and value < score:
            best, score = point, value
    return best, score, np.vstack(trace)


def constrained_minimum(function, constraints, candidates, values, starts, iterations, *,
                        diagnostics=None, feasible_starts_only=False):
    """SLSQP searches finite objectives with explicit nonnegative charge margins.

    Infeasible starts can reach narrow feasible regions. Only strictly feasible
    evaluated points can be returned; solver success alone is insufficient.
    Constraint evaluations are included in the virtual execution trace.
    """
    trace = [candidates]
    margins = np.asarray(constraints(candidates))
    violation = np.maximum(-margins, 0.).sum(axis=1)
    finite = np.isfinite(values) & np.all(np.isfinite(margins), axis=1)
    feasible = finite & np.all(margins >= 0, axis=1)
    if diagnostics is not None:
        diagnostics.update(eligible=int(feasible.sum()), solver='SLSQP')
    best, score = None, np.inf
    if feasible.any():
        index = np.argmin(np.where(feasible, values, np.inf))
        best, score = candidates[index].copy(), float(values[index])
    order = np.flatnonzero(feasible if feasible_starts_only else finite)
    order = order[np.lexsort((values[order], violation[order]))]
    penalty = max(1., np.max(np.abs(values[finite])) if finite.any() else 1.)*1e6

    def value(point):
        trace.append(point[None, :].copy())
        result = float(function(point[None, :])[0])
        return result if np.isfinite(result) else penalty

    def margin(point):
        trace.append(point[None, :].copy())
        return np.asarray(constraints(point[None, :]))[0]

    for index in order[:starts]:
        result = minimize(value, candidates[index], method="SLSQP", bounds=[(0., 1.)]*candidates.shape[1],
                          constraints={"type": "ineq", "fun": margin},
                          options={"maxiter": iterations, "ftol": 1e-9})
        _record_solver(diagnostics, result)
        # Keep feasible intermediate points even if the last step is infeasible.
        trace.append(np.clip(result.x, 0., 1.)[None, :])
    visited = np.unique(np.vstack(trace), axis=0)
    margins = np.asarray(constraints(visited))
    feasible = np.all(np.isfinite(margins) & (margins >= 0), axis=1)

    def satisfies_constraints(point):
        margin = np.asarray(constraints(point[None, :]))
        return np.all(np.isfinite(margin) & (margin >= 0))

    # A batched prediction can round a boundary margin differently from the
    # single-point evaluation used when reporting the selected current.
    if best is not None and not satisfies_constraints(best):
        best, score = None, np.inf
    if feasible.any():
        points = visited[feasible]
        results = np.asarray(function(points))
        results = np.where(np.isfinite(results), results, np.inf)
        for index in np.argsort(results, kind="stable"):
            if results[index] >= score:
                break
            if satisfies_constraints(points[index]):
                return points[index].copy(), float(results[index]), visited
    return best, score, visited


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
