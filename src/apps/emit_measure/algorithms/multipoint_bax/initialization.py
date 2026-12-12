"""Measurement designs, independent of the beam model and physical priors."""
import numpy as np
from scipy.stats import qmc

from .types import seed_for


def initial_coordinate(config, dimension, *, observations, attempts):
    if config.initial_design == "random":
        # Preserve v2 checkpoints and the original independent random comparator.
        return np.random.default_rng(seed_for(config.seed, "initial", attempts)).random(dimension+1)
    seed = seed_for(config.seed, "design")
    if config.initial_design == "paired_scans":
        groups = min(2, config.initial_queries//3)
        currents = qmc.LatinHypercube(d=dimension, seed=seed).random(groups)
        counts = [config.initial_queries//groups]*groups
        counts[-1] += config.initial_queries-sum(counts)
        design = np.vstack([np.column_stack((np.repeat(current[None, :], count, axis=0),
                                              np.linspace(0., 1., count)))
                            for current, count in zip(currents, counts)])
        return design[observations].copy()
    design = qmc.LatinHypercube(d=dimension+1, seed=seed).random(config.initial_queries)
    # Cover both K1 limits and the interior; keep current coordinates space filling.
    design[:, -1] = np.random.default_rng(seed).permutation(np.linspace(0., 1., config.initial_queries))
    # Failed measurements consume budget but do not silently remove a design point.
    return design[observations].copy()
