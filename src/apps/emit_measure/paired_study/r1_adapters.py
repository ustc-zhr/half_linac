"""Algorithm-only R1 adapters. No clock, file, device or verification control."""
from copy import deepcopy
from dataclasses import asdict, replace
from math import sqrt
from statistics import fmean, median, stdev

from ..algorithms.emittance_constrained_bo import bo_queries
from ..algorithms.multipoint_bax import ChargeLimit, MultipointBAX, Observation
from ..algorithms.multipoint_bax.charge import ChargeBaseline, baseline_mean_error
from .archive import _raw_json
from .evaluate import FRAMES, MONITORS, score_window
from .r1_plan import objective_from_scan


def emittance(scan):
    return scan["fits"].get("per_frame", {}).get("emit_mm_mrad")


def mean_baseline(scans):
    if len(scans) != 2 or not all(s["passed"] and s["phase"] == "baseline" for s in scans):
        raise ValueError("Two independent accepted baselines are required")
    return tuple(fmean(s["monitors"][key]["value_pc"] for s in scans) for key in MONITORS)


def _charges(window, plan):
    values, errors = {}, {}
    for key, floor in zip(MONITORS, plan.charge_floor_nc):
        samples = [s["value"] for s in window["charge_windows"][key]["samples"]]
        values[key] = fmean(samples)
        errors[key] = max(floor, stdev(samples) / sqrt(FRAMES))
    return values, errors


def recommendation_from_checkpoint(objective, checkpoint):
    """Use only the recorded state. Refuse incompatible optics or model versions."""
    return MultipointBAX.from_checkpoint(objective, checkpoint).recommend()


class EAdapter:
    """Ordinary width GP, charge-only baseline and independent recommendation snapshots."""

    def __init__(self, plan, baselines, windows):
        self.plan = plan
        means = mean_baseline(baselines)
        if [w["window_id"] for w in windows] != [i for s in baselines for i in s["window_ids"]]:
            raise ValueError("Baseline window order mismatch")
        samples = [_charges(w, plan) for w in windows]
        limits, values, errors = {}, {}, {}
        for key, mean, threshold in zip(MONITORS, means, plan.scan.limits_pc):
            window_errors = [e[key] for _, e in samples]
            values[key] = mean / 1000.
            errors[key] = baseline_mean_error([q[key] for q, _ in samples], window_errors)
            limits[key] = ChargeLimit(threshold / 1000., median(window_errors))
        baseline = ChargeBaseline(plan.initial_a, values, errors)
        config = replace(plan.e_config, **limits)
        objective = objective_from_scan(plan.domain, plan.scan, config)
        self.core = MultipointBAX(plan.domain, objective, config, charge_baseline=baseline)
        self.seed = dict(charge_baseline=asdict(baseline), config=asdict(config),
                         objective_fingerprint=objective.fingerprint)

    def propose(self):
        return _raw_json(asdict(self.core.propose()))

    def absorb(self, windows, scan):
        if scan is not None or len(windows) != 1 or windows[0]["phase"] != "search":
            raise ValueError("E accepts only one search window")
        window = windows[0]
        score = score_window(window, self.plan.scan)
        if not score["image_valid"] or not score["charge_valid"]:
            raise ValueError("Invalid E observation")
        error = max(self.core.config.noise_std_mm, score["scatter_mm"] / sqrt(FRAMES))
        observation = Observation(window["window_id"], window["current_a"], window["k1"],
                                  {"x": score["width_mm"]}, {"x": error},
                                  *_charges(window, self.plan))
        self.core.observe(observation)
        return asdict(observation)

    def due(self, version, last):
        n = version - self.core.config.initial_queries
        return n >= 0 and (last or n % self.plan.refresh_every == 0)

    def snapshot(self):
        # to_checkpoint may fit and cache a GP. Do that on a detached copy too.
        checkpoint = deepcopy(self.core).to_checkpoint()
        rec = recommendation_from_checkpoint(self.core.objective, checkpoint)
        evidence = dict(source="E", recommendation=_raw_json(asdict(rec)))
        return rec.current_a, rec.status == "predicted", evidence, checkpoint


def best_scan(scans):
    """Strict minimum over qualified search scans. Preserve the earliest tie."""
    return min((s for s in scans if s["phase"] == "search" and s["passed"]),
               key=emittance, default=None)


class CAdapter:
    """One averaged seed plus six LHS scans, followed by the existing constrained EI."""

    def __init__(self, plan, baselines):
        charges = mean_baseline(baselines)
        self.reference = fmean(emittance(s) for s in baselines)
        self.seed = dict(current_a=plan.initial_a, objective=.5, charge_pc=charges,
                         reference_emit=self.reference, initial_samples=7)
        self.stream = bo_queries(*zip(*plan.bounds_a), plan.initial_a,
                                 constraint_bounds=[(v, None) for v in plan.scan.limits_pc],
                                 initial_samples=7, exploration=plan.c_exploration,
                                 random_seed=plan.c_seed,
                                 seed_observations=((plan.initial_a, .5, charges),))
        self.scans = []
        self.output = None

    def propose(self):
        return dict(status="ready", current_a=self.stream.send(self.output),
                    phase="initial" if len(self.scans) < 6 else "active")

    def absorb(self, windows, scan):
        if (scan["phase"] != "search" or not scan["fit_valid"]
                or scan["window_ids"] != [w["window_id"] for w in windows]):
            raise ValueError("C requires a complete fitted search scan")
        value = emittance(scan)
        charges = tuple(scan["monitors"][key]["value_pc"] for key in MONITORS)
        self.output = value / (value + self.reference), charges
        self.scans.append(scan)
        return dict(scan_id=scan["scan_id"], objective=self.output[0], charge_pc=charges)

    def due(self, version, last):
        return True

    def snapshot(self):
        best = best_scan(self.scans)
        if best is None:
            return None, False, dict(source="C", reason="no_feasible_scan"), None
        return best["current_a"], True, dict(source="C", scan_id=best["scan_id"],
                                             emit_mm_mrad=emittance(best)), None
