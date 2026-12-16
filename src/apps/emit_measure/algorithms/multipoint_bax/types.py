"""Coordinate-based contracts for offline Multipoint-BAX (no machine I/O)."""
from __future__ import annotations

from dataclasses import asdict, dataclass, field
import hashlib
import json
import math

import numpy as np


def fingerprint(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, allow_nan=False).encode()).hexdigest()


def seed_for(seed, *parts):
    return int(fingerprint([seed, *parts])[:8], 16)


@dataclass(frozen=True)
class Domain:
    current_low: tuple[float, ...]
    current_high: tuple[float, ...]
    k1_bounds: tuple[float, float]
    energy_mev: float
    target: str = "x"

    def __post_init__(self):
        for name in ("current_low", "current_high", "k1_bounds"):
            object.__setattr__(self, name, tuple(float(v) for v in getattr(self, name)))
        lo, hi = np.array(self.current_low), np.array(self.current_high)
        if lo.ndim != 1 or not len(lo) or lo.shape != hi.shape or np.any(hi <= lo):
            raise ValueError("Current bounds must be nonempty, equal-length, and increasing")
        if len(self.k1_bounds) != 2 or self.k1_bounds[1] <= self.k1_bounds[0]:
            raise ValueError("K1 bounds must be increasing")
        if not np.all(np.isfinite([*lo, *hi, *self.k1_bounds, self.energy_mev])) or self.energy_mev <= 0:
            raise ValueError("Domain values must be finite and kinetic energy positive")
        if self.target not in ("x", "y", "xy"):
            raise ValueError("Target must be x, y, or xy (geometric mean)")

    @property
    def planes(self):
        return ("x", "y") if self.target == "xy" else (self.target,)

    @property
    def dimension(self):
        return len(self.current_low)

    def normalize(self, current_a, k1):
        point = np.asarray([*current_a, k1], dtype=float)
        low = np.asarray([*self.current_low, self.k1_bounds[0]])
        high = np.asarray([*self.current_high, self.k1_bounds[1]])
        if point.shape != low.shape or not np.all(np.isfinite(point)) or np.any((point < low) | (point > high)):
            raise ValueError("Query coordinates are outside the domain")
        return (point-low)/(high-low)

    def physical(self, normalized):
        point = np.asarray(normalized, dtype=float)
        if point.shape != (self.dimension+1,) or not np.all(np.isfinite(point)) or np.any((point < 0) | (point > 1)):
            raise ValueError("Normalized coordinates must be in [0, 1]")
        lo = np.asarray([*self.current_low, self.k1_bounds[0]])
        hi = np.asarray([*self.current_high, self.k1_bounds[1]])
        physical = lo+point*(hi-lo)
        return tuple(map(float, physical[:-1])), float(physical[-1])


@dataclass(frozen=True)
class ChargeLimit:
    """Resolved workpoint charge threshold and future window error, both in nC.

    Relative retention is resolved against a measured baseline by the workflow.
    This model is a constraint on charge at a current setting, not an interlock.
    """
    minimum_nc: float
    noise_std_nc: float

    def __post_init__(self):
        if any(not math.isfinite(v) or v <= 0 for v in (self.minimum_nc, self.noise_std_nc)):
            raise ValueError("Charge threshold and noise must be finite and positive")


@dataclass(frozen=True)
class Config:
    seed: int = 0
    initial_queries: int = 10
    initial_design: str = "paired_scans"
    query_budget: int = 200
    noise_std_mm: float = 0.01
    posterior_samples: int = 16
    features: int = 256
    search_points: int = 64
    local_starts: int = 2
    local_iterations: int = 20
    virtual_scan_points: int = 21
    path_support: int = 32
    output_neighbors: int = 4
    gp_restarts: int = 2
    gp_iterations: int = 60
    minimum_valid_fraction: float = 0.75
    eig_tolerance: float = 1e-10
    information_estimator: str = "mixture_marginal"
    entropy_quadrature_order: int = 16
    max_relative_emittance_error: float | None = None
    scan_backend: str = "fixed"
    ict1: ChargeLimit | None = None
    ict2: ChargeLimit | None = None
    minimum_feasibility_probability: float = 0.95
    information_qmc_samples: int = 512
    model_mode: str = "ordinary"
    width_noise_mode: str = "observed"
    acquisition_validity: str = "legacy_fraction"
    recommendation_review_samples: int = 0
    recommendation_review_features: int = 0
    feasibility_weight_floor: float = 1.0
    penalize_repeats: bool = False

    @property
    def weighted_queries(self):
        return self.feasibility_weight_floor < 1.0 or self.penalize_repeats

    def __post_init__(self):
        if (type(self.feasibility_weight_floor) not in (float, int)
                or not 0 < self.feasibility_weight_floor <= 1):
            raise ValueError("Feasibility weight floor must be in (0, 1]")
        if type(self.penalize_repeats) is not bool:
            raise ValueError("Repeat penalty must be boolean")
        if (type(self.recommendation_review_samples) is not int
                or (self.recommendation_review_samples != 0 and self.recommendation_review_samples < 32)
                or type(self.recommendation_review_features) is not int or self.recommendation_review_features < 0
                or (self.recommendation_review_samples == 0 and self.recommendation_review_features != 0)):
            raise ValueError("Recommendation review requires at least 32 samples; features=0 reuses the search features")
        if self.acquisition_validity not in ("legacy_fraction", "informative_output"):
            raise ValueError("Unknown acquisition validity policy")
        if self.acquisition_validity == "informative_output" and self.information_estimator != "mixture_marginal":
            raise ValueError("Informative-output acquisition requires the mixture information estimator")
        if self.width_noise_mode not in ("observed", "fixed"):
            raise ValueError("Width noise mode must be observed or fixed")
        if self.model_mode not in ("ordinary", "physics_mean"):
            raise ValueError("Model mode must be ordinary or physics_mean")
        for name in ("ict1", "ict2"):
            value = getattr(self, name)
            if isinstance(value, dict):
                object.__setattr__(self, name, ChargeLimit(**value))
            elif value is not None and not isinstance(value, ChargeLimit):
                raise ValueError("Expected a ChargeLimit")
        if self.ict2 is not None and self.ict1 is None:
            raise ValueError("Enable ICT1 before adding ICT2")
        if not 0 < self.minimum_feasibility_probability <= 1:
            raise ValueError("Invalid joint charge feasibility probability")
        if type(self.information_qmc_samples) is not int or self.information_qmc_samples < 32:
            raise ValueError("At least 32 information QMC samples required")
        if self.ict1 is not None and self.information_estimator != "mixture_marginal":
            raise ValueError("Charge constraints require the joint mixture information estimator")
        if self.scan_backend not in ("fixed", "adaptive_pyemittance", "adaptive_controlled"):
            raise ValueError("Unknown virtual scan backend")
        if self.max_relative_emittance_error is not None and (
                not math.isfinite(self.max_relative_emittance_error) or self.max_relative_emittance_error <= 0
                or self.virtual_scan_points <= 3):
            raise ValueError("Fit-error screening requires a positive finite limit and at least four scan points")
        integers = ("initial_queries", "query_budget", "posterior_samples", "features", "search_points",
                    "local_starts", "local_iterations", "virtual_scan_points", "path_support",
                    "output_neighbors", "gp_restarts", "gp_iterations")
        if self.initial_design not in ("random", "stratified", "paired_scans"):
            raise ValueError("Initial design must be random, stratified, or paired_scans")
        if self.information_estimator not in ("analytic_marginal", "mixture_marginal", "gaussian_neighborhood"):
            raise ValueError("Unknown information estimator")
        if type(self.entropy_quadrature_order) is not int or self.entropy_quadrature_order < 2:
            raise ValueError("Entropy quadrature order must be an integer >= 2")
        if type(self.seed) is not int or self.seed < 0:
            raise ValueError("Seed must be a nonnegative integer")
        if any(type(getattr(self, n)) is not int or getattr(self, n) < 1 for n in integers):
            raise ValueError("Numerical counts must be positive integers")
        if self.query_budget < self.initial_queries or self.initial_queries < 3:
            raise ValueError("Budget must cover at least three initial measurements")
        if self.posterior_samples < 4 or self.virtual_scan_points < 3 or self.path_support < 3:
            raise ValueError("Too few posterior samples, scan points, or path support points")
        if not 1 <= self.output_neighbors < self.posterior_samples:
            raise ValueError("Output neighbors must be fewer than posterior samples")
        if not math.isfinite(self.noise_std_mm) or self.noise_std_mm <= 0:
            raise ValueError("Noise must be finite and positive")
        if not 0 < self.minimum_valid_fraction <= 1 or not math.isfinite(self.eig_tolerance) or self.eig_tolerance < 0:
            raise ValueError("Invalid validity or EIG threshold")


@dataclass(frozen=True)
class Observation:
    measurement_id: str
    current_a: tuple[float, ...]
    k1: float
    widths_mm: dict[str, float]
    errors_mm: dict[str, float] | None = None
    charges_nc: dict[str, float] | None = None
    charge_errors_nc: dict[str, float] | None = None

    def __post_init__(self):
        object.__setattr__(self, "current_a", tuple(float(v) for v in self.current_a))
        object.__setattr__(self, "widths_mm", dict(self.widths_mm))
        object.__setattr__(self, "errors_mm", dict(self.errors_mm or {}))
        charges, errors = charge_values(self.charges_nc, self.charge_errors_nc)
        object.__setattr__(self, "charges_nc", charges)
        object.__setattr__(self, "charge_errors_nc", errors)
        if not isinstance(self.measurement_id, str) or not self.measurement_id:
            raise ValueError("A measurement identifier is required")
        if not self.widths_mm or any(k not in ("x", "y") or not math.isfinite(v) or v <= 0 for k, v in self.widths_mm.items()):
            raise ValueError("Measured widths must be finite positive x/y values")
        if any(k not in self.widths_mm or not math.isfinite(v) or v <= 0 for k, v in self.errors_mm.items()):
            raise ValueError("Reported errors must be finite and positive")


@dataclass(frozen=True)
class Suggestion:
    status: str
    current_a: tuple[float, ...] | None = None
    k1: float | None = None
    phase: str = "active"
    eig_nats: float | None = None
    diagnostics: dict | None = None


@dataclass(frozen=True)
class Recommendation:
    status: str
    current_a: tuple[float, ...] | None = None
    emittance_mm_mrad: float | None = None
    interval_mm_mrad: tuple[float, float] | None = None
    valid_fraction: float = 0.0
    charge_feasibility: dict[str, float] | None = None
    joint_charge_feasibility: float | None = None
    review: dict | None = None
    # A different set of warm starts may give the same numerical recommendation.
    diagnostics: dict | None = field(default=None, compare=False)


def charge_values(charges, errors):
    charges, errors = dict(charges or {}), dict(errors or {})
    if any(k not in ("ict1", "ict2") or not math.isfinite(v) or v < 0 for k, v in charges.items()):
        raise ValueError("Charge measurements must be finite nonnegative nC values")
    if any(k not in charges or not math.isfinite(v) or v <= 0 for k, v in errors.items()):
        raise ValueError("Charge errors must be finite and positive")
    return charges, errors


def to_dict(value):
    return asdict(value)
