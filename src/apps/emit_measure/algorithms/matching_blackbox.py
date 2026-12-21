"""Local, bounded Twiss search. The evaluator owns all beam and lattice state."""
from dataclasses import asdict, dataclass
import math

import numpy as np

from . import emittance_constrained_bo, emittance_rcds


@dataclass(frozen=True)
class SearchOptions:
    method: str = "BO"
    budget: int = 24
    radius: float = .02
    margin: float = .05
    seed: int = 17

    def __post_init__(self):
        if self.method not in ("BO", "RCDS"):
            raise ValueError("Choose BO or RCDS")
        if type(self.budget) is not int or not 4 <= self.budget <= 500:
            raise ValueError("Choose 4 to 500 additional evaluations")
        if not math.isfinite(self.radius) or self.radius <= 0:
            raise ValueError("Local K1 radius must be finite and positive")
        if not math.isfinite(self.margin) or not 0 <= self.margin <= 1:
            raise ValueError("Use a quality margin between 0 and 1")
        if type(self.seed) is not int or not 0 <= self.seed < 2**32-1:
            raise ValueError("Invalid BO seed")


def quality_limits(baseline, envelope_m, margin):
    limits = {"lost": baseline["lost"]}
    for p in "xy":
        plane = baseline[p]
        peak = plane["peak_mm"]*(1+margin)
        if envelope_m.get(p) is not None:
            if not math.isfinite(envelope_m[p]) or envelope_m[p] <= 0:
                raise ValueError("Invalid RMS envelope limit")
            peak = min(peak, envelope_m[p]*1000)
        limits[p] = dict(peak_mm=peak, norm_um=plane["norm_um"]*(1+margin))
    return limits


def validate_metrics(stage, particles):
    if not 0 <= stage["lost"] < particles:
        raise ValueError("Invalid particle transmission")
    for p in "xy":
        plane = stage[p]
        if plane.get("dispersion") is not None or plane["bmag"] is None:
            raise ValueError(f"{p.upper()} Bmag unavailable. Check dispersion and target moments.")
        if (not math.isfinite(plane["alpha"]) or plane["bmag"] < 1-1e-9
                or not all(math.isfinite(plane[k]) and plane[k] > 0
                           for k in ("beta", "bmag", "peak_mm", "norm_um"))):
            raise ValueError("Invalid tracking metrics")


def assess(stage, limits):
    """Return signed constraints for BO and explicit rejection reasons for replay."""
    violations = []
    constraints = [math.log((1+stage["lost"])/(1+limits["lost"]))]
    if constraints[0] > 0:
        violations.append("loss")
    for key, label in (("norm_um", "εₙ"), ("peak_mm", "peak RMS")):
        ratios = []
        for p in "xy":
            ratio = stage[p][key]/limits[p][key]
            if ratio > 1:
                violations.append(p.upper()+" "+label)
            ratios.append(ratio)
        constraints.append(math.log(max(ratios)))
    return constraints, violations


def search(options, current, suggested, bounds, envelope_m, evaluate, progress=lambda row: None):
    """Evaluate the snapshot and linear seed once, then spend at most budget additional calls."""
    names = list(current)
    if not names or set(current) != set(suggested) or set(current) != set(bounds):
        raise ValueError("Inconsistent adjustable magnets")
    initial = np.array([suggested[n] for n in names], dtype=float)
    low, high = np.array([bounds[n] for n in names], dtype=float).T
    snapshot = np.array([current[n] for n in names], dtype=float)
    for point in (snapshot, initial):
        if not np.all(np.isfinite(point) & (low <= point) & (point <= high)):
            raise ValueError("K1 outside matching bounds")
    low, high = np.maximum(low, initial-options.radius), np.minimum(high, initial+options.radius)
    if not np.all(low < high):
        raise ValueError("Empty local search window")
    history, cache = [], {}
    limits = best = None

    def sample(point, kind="trial"):
        nonlocal limits, best
        point = np.asarray(point, dtype=float)
        if kind == "trial":
            if len(history) >= options.budget+2:
                raise RuntimeError("Black-box evaluation budget exceeded")
            if not np.all((point >= low-1e-12) & (point <= high+1e-12)):
                raise ValueError("Optimizer exceeded local bounds")
            point = np.clip(point, low, high)
        k1 = dict(zip(names, map(float, point)))
        key = tuple(point)
        cached = key in cache
        if not cached:
            stage = evaluate(k1)
            validate_metrics(stage, stage["particles"])
            # Discard the full longitudinal profiles after each evaluation.
            cache[key] = dict(lost=stage["lost"])
            for p in "xy":
                cache[key][p] = {k: stage[p][k] for k in ("beta", "alpha", "bmag", "peak_mm", "norm_um")}
        stage = cache[key]
        if limits is None:
            limits = quality_limits(stage, envelope_m, options.margin)
        constraints, violations = assess(stage, limits)
        worst = max(stage[p]["bmag"] for p in "xy")
        index = len(history)
        if not violations and (best is None or worst < history[best]["worst"]):
            best = index
        row = dict(index=index, kind=kind, k1=k1, cached=cached, **stage,
                   worst=worst, violations=violations, best=best)
        history.append(row)
        progress(row)
        return math.log(worst), constraints

    sample(snapshot, "current")
    seed_score, seed_constraints = sample(initial, "linear")
    if options.method == "BO":
        emittance_constrained_bo.optimize_currents(
            sample, low, high, initial, options.budget, constraint_bounds=[(None, 0.)]*3,
            initial_samples=max(3, min(len(names)+1, options.budget, 8)),
            exploration=.0001, random_seed=options.seed,
            seed_observations=[(initial, seed_score, seed_constraints)])
    else:
        first = True

        def score(point):
            nonlocal first
            if first:
                if not np.allclose(point, initial, atol=1e-12, rtol=0):
                    raise ValueError("RCDS did not start at the linear suggestion")
                first = False
                value, constraints = seed_score, seed_constraints
            else:
                value, constraints = sample(point)
            # Feasible scores lie below one, even if the seed itself is infeasible.
            return 1 + max(constraints) if max(constraints) > 0 else 1-math.exp(-value)

        emittance_rcds.optimize_currents(score, low, high, initial, options.budget+1,
                                         initial_step=.1, noise=0.)
    return dict(options=asdict(options), bounds={n: [float(a), float(b)] for n, a, b in zip(names, low, high)},
                limits=limits, history=history, best=best)
