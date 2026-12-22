"""Vectorized offline benchmarks shared by Studio and exported tasks."""
from __future__ import annotations

from typing import Any, Callable

import numpy as np


def _sphere_vectorized(X: np.ndarray) -> np.ndarray:
    X = np.atleast_2d(np.asarray(X, dtype=float))
    return -np.sum(X**2, axis=1).reshape(-1, 1)


def _rosenbrock_vectorized(X: np.ndarray) -> np.ndarray:
    X = np.asarray(X, dtype=float)
    is_1d = X.ndim == 1
    X = np.atleast_2d(X)
    result = -np.sum(
        100.0 * (X[:, 1:] - X[:, :-1] ** 2.0) ** 2.0 + (1 - X[:, :-1]) ** 2.0,
        axis=1,
    )
    if is_1d:
        return result[0]
    return result.reshape(-1, 1)


def _ackley_vectorized(X: np.ndarray) -> np.ndarray:
    X = np.atleast_2d(np.asarray(X, dtype=float))
    dim = X.shape[1]
    sum_sq = np.sum(X**2, axis=1)
    cos_sum = np.sum(np.cos(2 * np.pi * X), axis=1)
    val = -(
        -20 * np.exp(-0.2 * np.sqrt(sum_sq / dim))
        - np.exp(cos_sum / dim)
        + 20
        + np.e
    )
    return val.reshape(-1, 1)


def _two_objective_tradeoff(X: np.ndarray, n_objectives: int = 2) -> np.ndarray:
    """Simple smooth multi-objective test function for GUI use.

    The optimizer will maximize both outputs when `maximize=True` is passed in
    optimizer kwargs. The two objectives prefer different regions in parameter
    space, producing a non-trivial Pareto front.
    """
    X = np.atleast_2d(np.asarray(X, dtype=float))
    centers = np.linspace(0.2, 0.8, max(2, int(n_objectives)))
    values = [-np.sum((X - center) ** 2, axis=1) for center in centers]
    return np.column_stack(values)


def _zdt1_vectorized(X: np.ndarray, n_objectives: int = 2) -> np.ndarray:
    """ZDT1 on the unit hypercube, returned in GOTAcc maximize convention."""
    if int(n_objectives) != 2:
        raise ValueError("ZDT1 requires exactly two objectives.")
    X = np.atleast_2d(np.asarray(X, dtype=float))
    if X.shape[1] < 2:
        raise ValueError("ZDT1 requires at least two variables.")
    f1 = X[:, 0]
    g = 1.0 + 9.0 * np.mean(X[:, 1:], axis=1)
    f2 = g * (1.0 - np.sqrt(np.clip(f1 / g, 0.0, None)))
    return -np.column_stack([f1, f2])


def _zdt2_vectorized(X: np.ndarray, n_objectives: int = 2) -> np.ndarray:
    """ZDT2 on the unit hypercube, returned in GOTAcc maximize convention."""
    if int(n_objectives) != 2:
        raise ValueError("ZDT2 requires exactly two objectives.")
    X = np.atleast_2d(np.asarray(X, dtype=float))
    if X.shape[1] < 2:
        raise ValueError("ZDT2 requires at least two variables.")
    f1 = X[:, 0]
    g = 1.0 + 9.0 * np.mean(X[:, 1:], axis=1)
    f2 = g * (1.0 - (f1 / g) ** 2)
    return -np.column_stack([f1, f2])


def _dtlz2_vectorized(X: np.ndarray, n_objectives: int = 2) -> np.ndarray:
    """DTLZ2 on the unit hypercube, returned in GOTAcc maximize convention."""
    X = np.atleast_2d(np.asarray(X, dtype=float))
    n_objectives = max(2, int(n_objectives))
    if X.shape[1] < n_objectives:
        raise ValueError("DTLZ2 requires at least as many variables as objectives.")
    g = np.sum((X[:, n_objectives - 1 :] - 0.5) ** 2, axis=1)
    values: list[np.ndarray] = []
    for objective_index in range(n_objectives):
        value = 1.0 + g
        n_cos = n_objectives - objective_index - 1
        if n_cos:
            value = value * np.prod(
                np.cos(0.5 * np.pi * X[:, :n_cos]),
                axis=1,
            )
        if objective_index:
            value = value * np.sin(
                0.5 * np.pi * X[:, n_objectives - objective_index - 1]
            )
        values.append(-value)
    return np.column_stack(values)


SINGLE_OBJECTIVE_FUNCTIONS: dict[str, Callable[[np.ndarray], Any]] = {
    "sphere": _sphere_vectorized,
    "rosenbrock": _rosenbrock_vectorized,
    "ackley": _ackley_vectorized,
}

MULTI_OBJECTIVE_FUNCTIONS: dict[str, Callable[[np.ndarray, int], np.ndarray]] = {
    "tradeoff": _two_objective_tradeoff,
    "zdt1": _zdt1_vectorized,
    "zdt2": _zdt2_vectorized,
    "dtlz2": _dtlz2_vectorized,
}


def evaluate_benchmark(X, *, name, n_objectives, multipliers):
    """Evaluate a built-in function with the same objective signs in Studio and the runner."""
    if name in SINGLE_OBJECTIVE_FUNCTIONS:
        values = SINGLE_OBJECTIVE_FUNCTIONS[name](X)
    else:
        values = MULTI_OBJECTIVE_FUNCTIONS[name](X, n_objectives)
    signs = np.asarray(multipliers, dtype=float)
    if np.ndim(values) == 0:
        return float(values) * float(signs[0])
    return values * signs
