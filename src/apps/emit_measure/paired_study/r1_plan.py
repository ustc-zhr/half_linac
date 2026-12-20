"""One frozen, offline R1 protocol shared by E and C. No live configuration."""
from dataclasses import dataclass, replace
import sys

import numpy as np

from ..algorithms.multipoint_bax import Config, Domain, ScanObjective
from .evaluate import POSITIONS, ScanSpec, finite
from .timing import ActionCost, Budget


@dataclass(frozen=True)
class R1Plan:
    scan: ScanSpec
    initial_a: tuple
    bounds_a: tuple
    tolerance_a: float
    budget: Budget
    e_cost: ActionCost
    c_cost: ActionCost
    e_config: Config
    refresh_every: int
    c_seed: int
    c_exploration: float
    charge_floor_nc: tuple  # per-monitor window noise floors, including repeatability
    retries: int = 0

    def __post_init__(self):
        for name in ("initial_a", "charge_floor_nc"):
            object.__setattr__(self, name, tuple(getattr(self, name)))
        object.__setattr__(self, "bounds_a", tuple(tuple(b) for b in self.bounds_a))
        if (len(self.initial_a) != 3 or len(self.bounds_a) != 3
                or not all(finite(x) and finite(lo) and finite(hi) and lo < hi and lo <= x <= hi
                           for x, (lo, hi) in zip(self.initial_a, self.bounds_a))
                or not finite(self.tolerance_a) or self.tolerance_a <= 0):
            raise ValueError("Invalid initial currents, search domain or tolerance")
        if not self.scan.projections:
            raise ValueError("A measured study requires archived transfer rows")
        grid = sorted(self.scan.grid_k1)
        if not np.allclose(grid, np.linspace(grid[0], grid[-1], POSITIONS), rtol=0, atol=1e-10):
            raise ValueError("The fixed virtual scan requires the same 21 evenly spaced K1 values")
        if (not isinstance(self.budget, Budget)
                or not all(isinstance(cost, ActionCost) for cost in (self.c_cost, self.e_cost))):
            raise ValueError("Explicit time budget and both action estimates required")
        if (len(self.charge_floor_nc) != 2 or not all(finite(x) and x > 0 for x in self.charge_floor_nc)
                or type(self.refresh_every) is not int or self.refresh_every < 1
                or type(self.retries) is not int or self.retries < 0
                or type(self.c_seed) is not int or not 0 <= self.c_seed < 2**32 - 1
                or not finite(self.c_exploration) or self.c_exploration < 0):
            raise ValueError("Invalid charge noise, refresh, retry or BO parameters")
        c = self.e_config
        if (c.initial_queries != 10 or c.virtual_scan_points != POSITIONS or c.scan_backend != "fixed"
                or c.model_mode != "ordinary" or c.feasibility_weight_floor != .01
                or not c.penalize_repeats or c.minimum_feasibility_probability != .95
                or c.minimum_valid_fraction != .75 or c.recommendation_review_samples
                or c.ict1 is not None or c.ict2 is not None):
            raise ValueError("Expected ordinary E with frozen query rules and limits supplied by ScanSpec")
        # The numerical core requires an integer cap. Only the clock ends a
        # practical R1 search, including when an old session config was reused.
        object.__setattr__(self, "e_config", replace(c, query_budget=sys.maxsize))

    @property
    def domain(self):
        low, high = zip(*self.bounds_a)
        grid = self.scan.grid_k1
        return Domain(low, high, (min(grid), max(grid)), self.scan.energy_mev, "x")


def objective_from_scan(domain, scan, config):
    """Map the measured ordered grid onto the existing fixed virtual scan."""
    rows = [row for _, row in sorted(zip(scan.grid_k1, scan.projections))]
    return ScanObjective(domain, lambda k1, plane: rows, transport_id="r1-frozen-horizontal",
                         scan_points=POSITIONS,
                         max_relative_emittance_error=config.max_relative_emittance_error)
