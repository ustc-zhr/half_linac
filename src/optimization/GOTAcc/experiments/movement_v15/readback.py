"""Paired observation-only readback noise. Arrays are in amperes."""
from __future__ import annotations

import numpy as np


def noise_steps(seed, batch, shape, repeats):
    """One independent error per sampled position, including the initial position."""
    rng = np.random.default_rng([15, seed, batch])
    samples = rng.standard_normal((repeats, shape[0] + 1, shape[1]))
    return np.diff(samples, axis=1)


def signs(delta, deadband):
    return np.where(abs(delta) > deadband, np.sign(delta), 0).astype(np.int8)


def counts(symbols, direction):
    """Per-axis reversal and opposite counts across a stack of full trajectories."""
    # Forward fill nonzero directions. Long idle stretches can span batch boundaries.
    index = np.arange(1, symbols.shape[1] + 1)[None, :, None]
    previous = np.maximum.accumulate(np.where(symbols != 0, index, 0), axis=1)
    padded = np.pad(symbols, ((0, 0), (1, 0), (0, 0)))
    active = np.take_along_axis(padded, previous, axis=1)
    turns = (active[:, 1:] * active[:, :-1] < 0).sum(axis=1)
    opposite = (symbols * direction < 0).sum(axis=1)
    return np.stack((turns, opposite), axis=-1)


def observe(reference, trial, error, policy):
    """Compare measured routes under the same noise at each visit, without replanning."""
    if (reference.shape != trial.shape or error.ndim != 3 or error.shape[1:] != trial.shape
            or len(error) == 0 or not np.isfinite(error).all()):
        raise ValueError("Invalid readback error stack")
    measured = signs(trial + error, policy.deadband)
    clean = signs(trial, policy.deadband)
    baseline = signs(reference + error, policy.deadband)
    own = counts(measured, policy.direction)
    other = counts(baseline, policy.direction)
    gain = (other - own).sum(axis=1)
    # Compare nonzero measured signs with the true signed step, also recording omissions.
    wrong = (measured * np.sign(trial) < 0).sum()
    missed = ((measured == 0) & (trial != 0)).sum()
    spurious = ((measured != 0) & (trial == 0)).sum()
    return dict(repeats=len(error), samples=measured.size,
                worse=int((own > other).any(axis=(1, 2)).sum()),
                both_better=int((gain > 0).all(axis=1).sum()),
                fewer_reversals=int(gain[:, 0].sum()), fewer_opposite=int(gain[:, 1].sum()),
                changed=int((measured != clean).sum()), wrong=int(wrong),
                missed=int(missed), spurious=int(spurious))
