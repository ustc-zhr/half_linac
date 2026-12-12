"""Analytic measurement sources and paired offline benchmarks.

The optimizer receives only noisy widths and a transport reconstruction object.
Reference emittances are computed by the evaluator after recommendations, never
by a callback accessible from the core. These are not LCLS or HALF beam models.
"""
from __future__ import annotations

from dataclasses import asdict, replace
import time

import numpy as np
from scipy.stats import qmc

from ..emittance_bo import optimize_currents
from .core import MultipointBAX
from .objective import ScanObjective
from .types import Config, Domain, Observation, seed_for


def transport(k1, plane):
    return np.column_stack((1+(-1 if plane == "x" else 1)*np.asarray(k1), np.ones(len(k1))))


class AnalyticBeam:
    """Positive beam matrices with known interior, boundary, or multimodal optima."""
    def __init__(self, case, dimension, noise_std_mm, seed):
        if case not in ("interior", "boundary", "multimodal") or not 1 <= dimension <= 3:
            raise ValueError("Unsupported benchmark case or dimension")
        self.case, self.dimension, self.noise = case, dimension, noise_std_mm
        self.optimum = np.array((.237, .619, .783)[:dimension] if case != "boundary" else (0., 1., 1.)[:dimension])
        self.rng = np.random.default_rng(seed)
        self.attempts = 0

    def emittance_factor(self, current):
        current = np.asarray(current)
        distance = np.sum((current-self.optimum)**2, axis=-1)
        if self.case == "multimodal":
            other = 1-self.optimum
            distance = np.minimum(distance, .08+np.sum((current-other)**2, axis=-1))
        return 1+4*distance

    def widths(self, current, k1, planes):
        current = np.asarray(current)
        beta = 1.4+.3*current[-1]
        alpha = .2*(2*current[0]-1)
        result = {}
        for plane in planes:
            r = transport(np.atleast_1d(k1), plane)
            emit = (.01 if plane == "x" else .012)*self.emittance_factor(current)
            result[plane] = np.sqrt(emit*(beta*r[:,0]**2-2*alpha*r[:,0]*r[:,1]+(1+alpha**2)/beta*r[:,1]**2))
        return result

    def measure(self, current, k1, planes):
        self.attempts += 1
        widths = self.widths(current, k1, planes)
        return {p: float(v[0]+self.rng.normal(0, self.noise)) for p,v in widths.items()}


def run_case(*, case, noise_std_mm, seed, method, config, dimension=3, target="x"):
    config = replace(Config(**config), seed=seed, noise_std_mm=noise_std_mm)
    domain = Domain((0.,)*dimension, (1.,)*dimension, (-1.5, 1.5), 50., target)
    objective = ScanObjective(domain, transport, transport_id="analytic-thin-lens-v1", scan_points=config.virtual_scan_points,
                              max_relative_emittance_error=config.max_relative_emittance_error)
    source = AnalyticBeam(case, dimension, noise_std_mm, seed_for(seed, "measurement"))
    # The source is deliberately not stored in the optimizer or its objective.
    core = MultipointBAX(domain, objective, config)
    records, history, verification = [], [], []
    search_budget = config.query_budget-config.virtual_scan_points
    if search_budget < config.initial_queries:
        raise ValueError("Budget must cover initialization and independent verification")
    started = time.perf_counter()
    status = "budget_exhausted"
    recommendation = None
    best_bo = None
    query_failures = 0
    selected_intervals = []

    def measure(current, k1, phase):
        nonlocal query_failures
        widths = source.measure(current, k1, domain.planes)
        valid = all(np.isfinite(v) and v > 0 for v in widths.values())
        query_failures += not valid
        record = {"measurement_id": str(source.attempts), "current_a": list(current), "k1": float(k1),
                  "widths_mm": widths, "phase": phase, "valid": valid}
        records.append(record)
        return widths, valid

    # Evaluator-only truth: absent from propose/observe/recommend.
    reference_widths = source.widths(source.optimum, objective.k1, domain.planes)
    optimum_emittance = objective.reconstruct(reference_widths)
    def evaluate_recommendation(current, prediction=None):
        if current is None:
            history.append({"measurements": source.attempts, "reference_emittance": None})
            return
        truth = objective.reconstruct(source.widths(current, objective.k1, domain.planes))
        row = {"measurements": source.attempts, "reference_emittance": truth, "current_a": list(current)}
        if prediction is not None:
            row.update(prediction=asdict(prediction))
            if prediction.interval_mm_mrad is not None:
                low, high = prediction.interval_mm_mrad
                selected_intervals.append(low <= truth <= high)
        history.append(row)

    if method in ("bax", "random"):
        for step in range(search_budget):
            if method == "bax" or len(core.observations) < config.initial_queries:
                suggestion = core.propose()
                if suggestion.status != "ready":
                    status = suggestion.status
                    break
                current, k1 = suggestion.current_a, suggestion.k1
            else:
                rng = np.random.default_rng(seed_for(seed, "random", step))
                current, k1 = domain.physical(rng.random(dimension+1))
                suggestion = None
            widths, valid = measure(current, k1, "search")
            if suggestion is not None:
                records[-1]["suggestion"] = asdict(suggestion)
            if valid:
                core.observe(Observation(str(source.attempts),current,k1,widths))
            else:
                core.record_failure(str(source.attempts),current,k1,"nonpositive measured width")
            if len(core.observations) >= config.initial_queries and (source.attempts % 20 == 0 or step == search_budget-1):
                predicted = core.recommend()
                evaluate_recommendation(predicted.current_a, predicted)
        prediction = core.recommend()
        recommendation = prediction.current_a
        evaluate_recommendation(recommendation,prediction)
        checkpoint = core.to_checkpoint()
    elif method == "bo":
        scan_budget = search_budget//config.virtual_scan_points
        if scan_budget < 3:
            raise ValueError("BO needs at least three full search scans plus verification")
        def evaluate(current):
            nonlocal best_bo
            widths = {p: [] for p in domain.planes}
            valid = True
            for k1 in objective.k1:
                measured, usable = measure(current,k1,"search")
                valid &= usable
                for p in widths:widths[p].append(measured[p])
            value = objective.reconstruct(widths) if valid else None
            if value is not None and (best_bo is None or value < best_bo[0]):
                best_bo = (value,tuple(current))
            evaluate_recommendation(None if best_bo is None else best_bo[1])
            # The existing BO adapter requires finite objective values. This is a
            # declared failed-scan penalty, not a fabricated valid measurement.
            records[-1]["scan_emittance"] = value
            return value if value is not None else 1e6
        optimize_currents(evaluate,domain.current_low,domain.current_high,(.5,)*dimension,
                          scan_budget,initial_samples=3,random_seed=seed)
        recommendation = None if best_bo is None else best_bo[1]
        checkpoint = None
    else:
        raise ValueError("Method must be bax, random, or bo")
    if recommendation is not None:
        for k1 in objective.k1:
            widths, valid = measure(recommendation,k1,"verification")
            verification.append((widths,valid))
    verified = None
    if verification and all(valid for _,valid in verification):
        verified = objective.reconstruct({p:[w[p] for w,_ in verification] for p in domain.planes})
    truth = None if recommendation is None else objective.reconstruct(source.widths(recommendation,objective.k1,domain.planes))
    target_value = optimum_emittance*1.1
    hit = next((r['measurements'] for r in history if r['reference_emittance'] is not None and r['reference_emittance'] <= target_value), None)
    return {"case":case,"noise_std_mm":noise_std_mm,"seed":seed,"method":method,"dimension":dimension,"target":target,
            "config":asdict(config),"status":status,"measurements":source.attempts,
            "failed_measurements":int(query_failures),"verification_measurements":len(verification),
            "recommended_current":recommendation,"verified_emittance":verified,
            "reference_emittance":truth,"reference_optimum":optimum_emittance,
            "relative_regret":None if truth is None else truth/optimum_emittance-1,
            "measurements_to_10_percent":hit,"selected_interval_coverage":None if not selected_intervals else float(np.mean(selected_intervals)),
            "elapsed_seconds":time.perf_counter()-started,"history":history,"records":records,"checkpoint":checkpoint}
