"""Offline, dual-plane Twiss matching. No Qt or control-system dependencies.

All emittances are geometric, in m rad; energy is kinetic MeV.
A model implements position(), required_quads(), transport(), profile(), design(),
fingerprint and snapshot. A baseline is never re-fitted inside the optimizer.
"""
from __future__ import annotations

from copy import deepcopy
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
import csv
import json
import math
from pathlib import Path
from typing import Callable
import uuid

import numpy as np
from scipy.optimize import least_squares

SCHEMA = "emit_matching_v1"
FAILURE_SCHEMA = "emit_matching_failure_v1"


class Cancelled(RuntimeError):
    pass


def positive(value, name):
    value = float(value)
    if not math.isfinite(value) or value <= 0:
        raise ValueError(f"{name} must be finite and positive")
    return value


@dataclass(frozen=True)
class Point:
    element: str
    edge: str = "entrance"

    def __post_init__(self):
        if not self.element or self.edge not in ("entrance", "exit"):
            raise ValueError("Reference requires an element and entrance/exit")


@dataclass(frozen=True)
class TwissTarget:
    beta: float
    alpha: float

    def __post_init__(self):
        positive(self.beta, "beta")
        if not math.isfinite(self.alpha):
            raise ValueError("alpha must be finite")

    @property
    def gamma(self):
        return (1 + self.alpha**2) / self.beta


@dataclass(frozen=True)
class Twiss(TwissTarget):
    emittance: float

    def __post_init__(self):
        super().__post_init__()
        positive(self.emittance, "geometric emittance")

    def initial(self):
        return {"beta0": self.beta, "alpha0": self.alpha, "gamma0": self.gamma}


def propagate(twiss, matrix):
    sigma = np.array([[twiss.beta, -twiss.alpha], [-twiss.alpha, twiss.gamma]])
    transported = matrix @ sigma @ matrix.T
    scale = math.sqrt(float(np.linalg.det(transported)))
    return Twiss(float(transported[0, 0] / scale),
                 float(-transported[0, 1] / scale), twiss.emittance * scale)


def mismatch(value, design):
    return float((value.beta * design.gamma + value.gamma * design.beta
                  - 2 * value.alpha * design.alpha) / 2)


@dataclass
class MeasurementBaseline:
    point: Point
    energy_mev: float
    planes: dict[str, Twiss]
    machine: str
    backend: str
    line: str
    overrides: dict
    provenance: dict = field(default_factory=dict)
    same_state_declared: bool = False

    def validate(self, *, allow_partial=False):
        positive(self.energy_mev, "measurement kinetic energy")
        if allow_partial and (not self.planes or not self.planes.keys() <= {"x", "y"}):
            raise ValueError("At least one newly measured plane is required")
        if not allow_partial and set(self.planes) != {"x", "y"}:
            raise ValueError("Both planes from the same measurement are required")
        if not self.machine or not self.backend or not self.line:
            raise ValueError("Machine, control backend and line are required")
        if not self.same_state_declared:
            raise ValueError("Declare that the measurement, energy and snapshot describe the same state")


@dataclass(frozen=True)
class MagnetLimit:
    lower: float
    upper: float
    max_change: float

    def bounds(self, current):
        if not all(math.isfinite(v) for v in (current, self.lower, self.upper)):
            raise ValueError("K1 values and limits must be finite")
        positive(self.max_change, "maximum absolute K1 change")
        low, high = max(self.lower, current - self.max_change), min(self.upper, current + self.max_change)
        if not low <= current <= high or low >= high:
            raise ValueError("Current K1 must be inside nonempty limits")
        return low, high


@dataclass(frozen=True)
class IterationReference:
    """One fixed entrance and its origins. Never embed a chain of matching archives."""
    record_id: str
    round_number: int
    machine: str
    backend: str
    line: str
    fingerprint: str
    start: Point
    energy_mev: float
    planes: dict[str, Twiss]
    sources: dict
    progress: list[dict] = field(default_factory=list)
    snapshot_k1: dict[str, float] = field(default_factory=dict)

    @classmethod
    def from_result(cls, result: MatchingResult, comparison=None):
        measurement = result.request["measurement"]
        if result.start.get("edge") != "entrance" or set(result.initial.get("planes", {})) != {"x", "y"}:
            raise ValueError("Previous match requires a complete dual-plane entrance")
        sources = result.plane_sources
        required = {"record_id", "round_number", "measured_at", "inherited_rounds", "point"}
        if set(sources) != {"x", "y"} or any(not required.issubset(s) for s in sources.values()):
            raise ValueError("Previous plane history is incomplete")
        k1 = {n: values["K1"] for n, values in measurement["overrides"].items() if "K1" in values}
        if len(measurement["planes"]) < 2:
            # Retain known upstream evidence across sparse snapshots, never as solver input.
            k1 = {**(result.request.get("previous") or {}).get("snapshot_k1", {}), **k1}
        return cls(result.record_id, result.round_number, measurement["machine"], measurement["backend"],
                   measurement["line"], result.model["fingerprint"], Point(**result.start),
                   positive(result.initial["energy_mev"], "previous entrance energy"),
                   {p: Twiss(**t) for p, t in result.initial["planes"].items()},
                   deepcopy(sources), progress_rows(result, comparison), k1)


@dataclass
class MatchingRequest:
    measurement: MeasurementBaseline
    target: Point
    magnets: dict[str, MagnetLimit]
    tolerance: float = 0.01
    envelope_m: dict[str, float | None] = field(default_factory=lambda: {"x": None, "y": None})
    initial_evaluations: int | None = None
    max_evaluations: int = 100
    target_twiss: dict[str, TwissTarget] | None = None
    previous: IterationReference | None = None
    upstream_confirmed: bool = False
    step_fraction: float = 1.0


@dataclass
class MatchingResult:
    request: dict
    model: dict
    start: dict
    initial: dict
    design: dict
    current: dict
    candidate: dict
    magnets: dict
    status: str
    diagnostics: dict
    created_at: str = field(default_factory=lambda: datetime.now(timezone.utc).isoformat())
    record_id: str = field(default_factory=lambda: uuid.uuid4().hex)
    tracking: dict | None = None
    blackbox: dict | None = None

    @property
    def round_number(self):
        return (self.request.get("previous") or {}).get("round_number", 0) + 1

    @property
    def plane_sources(self):
        # Older dual-plane archives have no explicit lineage or measurement time.
        if "sources" in self.initial:
            return self.initial["sources"]
        return measured_sources(self.request["measurement"], self.record_id, self.round_number)

    @property
    def target_twiss(self):
        custom = self.request.get("target_twiss")
        if custom is None:
            return design_targets(self.design)
        return {p: TwissTarget(**custom[p]) for p in ("x", "y")}


def progress_rows(result, comparison=None):
    """Flat summaries of calculated rounds. Do not imply a K1 change was executed."""
    rows = deepcopy((result.request.get("previous") or {}).get("progress", []))
    before = result.diagnostics.get("before_bmag")
    if before is None:
        before = {p: mismatch(endpoint(result.current[p]), result.target_twiss[p]) for p in "xy"}
    check = comparison or {}
    rows.append(dict(round=result.round_number, target=result.request["target"],
                     magnets=deepcopy(result.magnets), executed=check.get("executed_k1", {}),
                     recheck={p: v.get("bmag") for p, v in check.get("planes", {}).items()},
                     recheck_kind=check.get("kind"),
                     recheck_basis=check.get("basis"),
                     reference_k1=check.get("reference_k1", {}),
                     goal={p: asdict(t) for p, t in result.target_twiss.items()},
                     fraction=result.request.get("step_fraction", 1.0), status=result.status,
                     sources={p: {k: s[k] for k in ("source", "round_number")}
                              for p, s in result.plane_sources.items()},
                     before=before, after=result.diagnostics["after_bmag"]))
    return rows


def measurement_time(provenance, plane):
    if plane in provenance.get("edited_planes", ()):
        return None
    archive = provenance.get("archive") or {}
    return provenance.get("measured_at") or archive.get("created_at") or archive.get("timestamp")


def measured_sources(measurement, record_id, round_number):
    combination = measurement.get("provenance", {}).get("combination")
    sources = {}
    for p in measurement["planes"]:
        original = combination["inputs"][p] if combination else measurement
        reconstructed = combination and p != combination["output"]
        sources[p] = dict(source="reconstructed" if reconstructed else "measured",
                          record_id=record_id, round_number=round_number, point=original["point"],
                          measured_at=measurement_time(original.get("provenance", {}), p), inherited_rounds=0)
    return sources


def check_new_measurement(measurement, sources):
    for p, current in measured_sources(asdict(measurement), "", 0).items():
        origin = sources[p]
        timestamp = current["measured_at"]
        if timestamp and timestamp == origin["measured_at"] and current["point"] == origin["point"]:
            raise ValueError(f"{p.upper()} uses the previous measurement. Load a new measurement.")


def check_combination(model, measurement):
    info = measurement.provenance.get("combination")
    if not info:
        return
    selected = info["inputs"][info["output"]]
    if (not info["confirmed"] or model.fingerprint != info["fingerprint"]
            or any(getattr(measurement, k) != selected[k] for k in ("machine", "backend", "line", "energy_mev"))
            or asdict(measurement.point) != selected["point"]
            or {p: asdict(t) for p, t in measurement.planes.items()} != info["output_planes"]):
        raise ValueError("Combined measurement changed. Recalculate in Combine X/Y.")
    for name in model.required_quads([Point(**info["common"]), measurement.point]):
        value = measurement.overrides.get(name, {}).get("K1")
        if value is None or not math.isclose(float(value), float(selected["overrides"][name]["K1"]),
                                              abs_tol=1e-6, rel_tol=1e-6):
            raise ValueError(f"{name}: K1 differs from the combined optics. Recalculate in Combine X/Y.")


def check_snapshot(model, measurement, points, *, allow_partial=False):
    measurement.validate(allow_partial=allow_partial)
    check_combination(model, measurement)
    missing = [q for q in model.required_quads(points)
               if "K1" not in measurement.overrides.get(q, {})]
    if missing:
        raise ValueError("Snapshot does not cover: " + ", ".join(missing)
                         + ". Supply a same-state snapshot; do not substitute design K1.")
    for q in model.required_quads(points):
        if not math.isfinite(float(measurement.overrides[q]["K1"])):
            raise ValueError(f"Invalid snapshot K1: {q}")


def endpoint(profile):
    row = profile[-1]
    return Twiss(row["beta"], row["alpha"], row["emittance"])


def design_targets(profiles):
    return {p: TwissTarget(profiles[p][-1]["beta"], profiles[p][-1]["alpha"]) for p in ("x", "y")}


def prepare_matching_initial(model, measurement, start, previous=None, *, upstream_confirmed=False):
    """Transport only fresh data. Missing planes already live at the common entrance."""
    measurement.validate(allow_partial=previous is not None)
    if previous is not None:
        if any(getattr(previous, k) != getattr(measurement, k) for k in ("machine", "backend", "line")):
            raise ValueError("Previous match machine/backend/line differs from the current measurement")
        model.assert_unchanged(previous.fingerprint)
        if previous.start != start:
            raise ValueError("Matching entrance changed. Start a new match with both planes.")
        if set(previous.planes) != {"x", "y"} or set(previous.sources) != {"x", "y"}:
            raise ValueError("Previous entrance or plane history is incomplete")
        check_new_measurement(measurement, previous.sources)
        if len(measurement.planes) < 2 and not upstream_confirmed:
            raise ValueError("Confirm stable upstream conditions before inheriting a plane")
        if len(measurement.planes) < 2:
            for name in model.names[:model.position(start)]:
                old = previous.snapshot_k1.get(name)
                new = measurement.overrides.get(name, {}).get("K1")
                if old is not None and new is not None and not math.isclose(
                        float(old), float(new), abs_tol=1e-6, rel_tol=1e-6):
                    raise ValueError(f"{name} K1 changed upstream of {start.element}. "
                                     "Use Combine X/Y or a new dual-plane baseline.")
    initial, energy = model.transport(measurement, start)
    consistency = {}
    if previous is not None:
        if not math.isclose(energy, previous.energy_mev, rel_tol=1e-6, abs_tol=1e-6):
            raise ValueError("Entrance energy changed. Start a new match with both planes.")
        for p, old in previous.planes.items():
            if p in measurement.planes:
                consistency[p] = mismatch(initial[p], old)
            else:
                initial[p] = old
                consistency[p] = None
    return initial, energy, consistency


def solve_matching(model, request: MatchingRequest, cancelled: Callable[[], bool] = lambda: False):
    baseline = deepcopy(request.measurement)
    targets = request.target_twiss
    if targets is not None and (set(targets) != {"x", "y"} or
                                any(type(t) is not TwissTarget for t in targets.values())):
        raise ValueError("Custom target requires beta and alpha for both X and Y")
    positive(request.tolerance, "matching tolerance")
    if request.step_fraction not in (.25, .5, 1.):
        raise ValueError("Step fraction must be 25%, 50% or 100%")
    if request.max_evaluations < 1:
        raise ValueError("Maximum evaluation budget must be positive")
    if request.initial_evaluations is not None and request.initial_evaluations < 1:
        raise ValueError("Initial evaluation budget must be positive")
    if not request.magnets:
        raise ValueError("Select matching quadrupoles")
    names = sorted(request.magnets, key=lambda name: model.position(Point(name)))
    start = Point(names[0])
    if any(model.position(Point(q, "exit")) > model.position(request.target) for q in names):
        raise ValueError("All adjustable quadrupoles must precede the target boundary")
    required = model.required_quads([start, request.target])
    if any(q not in required for q in names):
        raise ValueError("Adjustable elements must be quadrupoles on the matching path")
    check_snapshot(model, baseline, [baseline.point, start, request.target],
                   allow_partial=request.previous is not None)
    for plane in ("x", "y"):
        if request.envelope_m.get(plane) is not None:
            positive(request.envelope_m[plane], "RMS envelope limit")
    original = np.array([float(baseline.overrides[q]["K1"]) for q in names])
    bounds = np.array([request.magnets[q].bounds(k) for q, k in zip(names, original)])
    scales = np.array([request.magnets[q].max_change for q in names])
    fingerprint = model.fingerprint

    def check():
        if cancelled():
            raise Cancelled("Matching cancelled")
        model.assert_unchanged(fingerprint)

    check()
    # This call is deliberately outside every residual/candidate evaluation.
    initial, start_energy, consistency = prepare_matching_initial(
        model, baseline, start, request.previous, upstream_confirmed=request.upstream_confirmed)
    design_profiles = model.design(start, request.target)
    # Compare envelopes at the measured normalized emittance, not an arbitrary
    # design emittance. Design alpha/beta and energy remain immutable.
    for p in ("x", "y"):
        rows = design_profiles[p]
        if "energy_mev" in rows[0]:
            mass = 0.51099895
            ref_p = math.sqrt(start_energy * (start_energy + 2 * mass))
            for row in rows:
                e = row["energy_mev"]
                row["emittance"] = initial[p].emittance * ref_p / math.sqrt(e * (e + 2 * mass))
                row["sigma_m"] = math.sqrt(row["beta"] * row["emittance"])
    if targets is None:
        targets = design_targets(design_profiles)
    calls = 0
    cache = {}

    def profile(values):
        overrides = deepcopy(baseline.overrides)
        for q, k in zip(names, values):
            overrides[q]["K1"] = float(k)
        return model.profile(start, request.target, initial, start_energy, overrides)

    def evaluate(values):
        nonlocal calls
        check()
        key = tuple(values)
        if key not in cache:
            if calls >= request.max_evaluations:
                raise RuntimeError("Matching evaluation budget exhausted")
            cache[key] = profile(values)
            calls += 1
        return cache[key]

    def optical_residual(profiles):
        residual = []
        for p in ("x", "y"):
            t, d = endpoint(profiles[p]), targets[p]
            residual.extend([math.log(t.beta / d.beta), t.alpha - d.alpha * t.beta / d.beta])
        return np.array(residual)

    def residual(values):
        profiles = evaluate(values)
        result = list(optical_residual(profiles))
        result.extend(0.01 * (values - original) / scales)
        for p in ("x", "y"):
            limit = request.envelope_m.get(p)
            result.append(0.0 if limit is None else
                          10 * max(0, max(r["sigma_m"] for r in profiles[p]) / limit - 1))
        return result

    current = evaluate(original)
    initial_evaluations = (
        request.max_evaluations
        if request.initial_evaluations is None
        else request.initial_evaluations
    )
    if initial_evaluations > request.max_evaluations:
        raise ValueError("Initial evaluation budget must not exceed maximum budget")
    minimum_attempt_budget = len(names) + 3
    if request.max_evaluations < minimum_attempt_budget:
        raise ValueError(
            f"Evaluation budget must be at least {minimum_attempt_budget} "
            f"for {len(names)} adjustable quadrupoles"
        )

    budget_limit = min(
        request.max_evaluations,
        max(initial_evaluations, minimum_attempt_budget),
    )
    attempt_start = original
    attempts = []
    fit = None
    candidate = current
    while True:
        evaluations_before = calls
        residual_before = residual(attempt_start)
        remaining = budget_limit - calls
        max_nfev = max(1, (remaining - 1) // (len(names) + 1))
        fit = least_squares(
            residual,
            attempt_start,
            bounds=(bounds[:, 0], bounds[:, 1]),
            x_scale=scales,
            max_nfev=max_nfev,
            ftol=1e-7,
            xtol=1e-7,
            gtol=1e-7,
        )
        candidate = evaluate(fit.x)
        residual_after = residual(fit.x)
        attempt_target_met = all(
            mismatch(endpoint(candidate[plane]), targets[plane]) - 1 <= request.tolerance
            for plane in ("x", "y")
        )
        norm_before = float(np.linalg.norm(residual_before))
        norm_after = float(np.linalg.norm(residual_after))
        improvement_floor = max(1e-12, norm_before * 1e-6)
        residual_improved = norm_before - norm_after > improvement_floor
        can_retry = (
            fit.status == 0
            and not attempt_target_met
            and residual_improved
            and budget_limit < request.max_evaluations
        )
        if can_retry:
            retry_decision = "retry_with_larger_budget"
        elif attempt_target_met:
            retry_decision = "stop_target_met"
        elif fit.status != 0:
            retry_decision = "stop_solver_terminated"
        elif not residual_improved:
            retry_decision = "stop_no_residual_improvement"
        else:
            retry_decision = "stop_maximum_budget_reached"
        attempts.append({
            "attempt": len(attempts) + 1,
            "evaluation_limit": budget_limit,
            "evaluations_before": evaluations_before,
            "evaluations_after": calls,
            "solver_nfev": int(fit.nfev),
            "solver_njev": None if fit.njev is None else int(fit.njev),
            "solver_status": int(fit.status),
            "solver_success": bool(fit.success),
            "solver_message": str(fit.message),
            "cost": float(fit.cost),
            "optimality": float(fit.optimality),
            "residual_norm_before": norm_before,
            "residual_norm_after": norm_after,
            "residual_improved": residual_improved,
            "target_met": attempt_target_met,
            "retry_decision": retry_decision,
        })
        if not can_retry:
            break
        attempt_start = fit.x.copy()
        budget_limit = min(
            request.max_evaluations,
            max(budget_limit + 1, budget_limit * 2),
        )
    assert fit is not None
    # Keep the full optimizer solution and its diagnostics independent of step size.
    # Recompute optics at the actual proposed K1, including interior envelope maxima.
    proposed = fit.x
    if request.step_fraction != 1.:
        check()
        proposed = original + request.step_fraction * (fit.x - original)
        candidate = profile(proposed)
    # Exclude regularization/constraint rows: they must not mask optical rank loss.
    jac = np.asarray(fit.jac[:4]) * scales[np.newaxis, :]
    singular = np.linalg.svd(jac, compute_uv=False)
    rank = int(np.sum(singular > max(1e-10, singular[0] * 1e-6))) if len(singular) else 0
    before = {p: mismatch(endpoint(current[p]), targets[p]) for p in ("x", "y")}
    after = {p: mismatch(endpoint(candidate[p]), targets[p]) for p in ("x", "y")}
    violations = []
    for q, k, old in zip(names, proposed, original):
        lim = request.magnets[q]
        if not lim.lower - 1e-10 <= k <= lim.upper + 1e-10 or abs(k-old) > lim.max_change + 1e-10:
            violations.append(f"{q}: K1 constraint")
    for p in ("x", "y"):
        limit = request.envelope_m.get(p)
        if limit is not None and max(r["sigma_m"] for r in candidate[p]) > limit * (1 + 1e-8):
            violations.append(f"{p}: RMS envelope constraint")
    satisfied = all(v - 1 <= request.tolerance for v in after.values())
    improved = sum(after.values()) < sum(before.values()) - 1e-9
    active_bounds = {
        name: "lower" if marker < 0 else "upper" if marker > 0 else None
        for name, marker in zip(names, fit.active_mask)
    }
    termination_reason = (
        "evaluation_budget_exhausted"
        if fit.status == 0
        else "solver_converged"
        if fit.status > 0
        else "solver_failed"
    )
    status = "no_usable_suggestion"
    if violations:
        outcome_reason = "constraint_violation"
    elif rank != 4:
        outcome_reason = "rank_deficient"
    elif satisfied:
        status = "model_target_met"
        outcome_reason = "target_met"
    elif improved:
        status = "model_improved"
        outcome_reason = "improved_target_not_met"
    else:
        outcome_reason = "no_improvement"
    check()
    payload = asdict(request)
    record_id = uuid.uuid4().hex
    previous = request.previous
    sources = measured_sources(payload["measurement"], record_id, previous.round_number + 1 if previous else 1)
    if previous:
        for p in set(previous.planes) - sources.keys():
            old = previous.sources[p]
            sources[p] = dict(old, source="previous", origin_source=old.get("origin_source", old["source"]),
                              inherited_rounds=old["inherited_rounds"] + 1)
    return MatchingResult(
        record_id=record_id, request=payload, model=deepcopy(model.snapshot), start=asdict(start),
        initial={"energy_mev": start_energy, "planes": {p: asdict(t) for p, t in initial.items()},
                 "sources": sources},
        design=design_profiles, current=current, candidate=candidate,
        magnets={q: {"current": float(old), "suggested": float(new), "change": float(new-old)}
                 for q, old, new in zip(names, original, proposed)}, status=status,
        diagnostics={
            "full_solution_k1": dict(zip(names, map(float, fit.x))),
            "entrance_bmag": consistency,
            "before_bmag": before,
            "after_bmag": after,
            "rank": rank,
            "singular_values": singular.tolist(),
            "violations": violations,
            "evaluations": calls,
            "evaluation_budget": {
                "initial": initial_evaluations,
                "effective_initial": attempts[0]["evaluation_limit"],
                "maximum": request.max_evaluations,
            },
            "attempts": attempts,
            "retry_count": len(attempts) - 1,
            "termination_reason": termination_reason,
            "outcome_reason": outcome_reason,
            "solver_status": int(fit.status),
            "solver_success": bool(fit.success),
            "solver_message": str(fit.message),
            "solver_nfev": int(fit.nfev),
            "solver_njev": None if fit.njev is None else int(fit.njev),
            "cost": float(fit.cost),
            "optimality": float(fit.optimality),
            "active_bounds": active_bounds,
            "envelope_sampling": "quadrupole analytic extrema + element boundaries; RF/other interiors not certified",
        })


def compare_measurement(model, result: MatchingResult, measurement: MeasurementBaseline, tolerance=None):
    old = result.request["measurement"]
    if any(getattr(measurement, k) != old[k] for k in ("machine", "backend", "line")):
        raise ValueError("Remeasurement machine/backend/line differs from matching request")
    model.assert_unchanged(result.model["fingerprint"])
    target = Point(**result.request["target"])
    check_snapshot(model, measurement, [measurement.point, target], allow_partial=True)
    check_new_measurement(measurement, result.plane_sources)
    # Actual executed settings are mandatory even when measuring at the target.
    missing = set(result.magnets) - {q for q, v in measurement.overrides.items() if "K1" in v}
    if missing:
        raise ValueError("Executed K1 snapshot missing: " + ", ".join(sorted(missing)))
    if any(not math.isfinite(float(measurement.overrides[q]["K1"])) for q in result.magnets):
        raise ValueError("Executed K1 snapshot must be finite")
    actual, energy = model.transport(measurement, target)
    predicted_energy = result.candidate["x"][-1].get("energy_mev")
    if predicted_energy is not None and not math.isclose(energy, predicted_energy, rel_tol=1e-6, abs_tol=1e-6):
        raise ValueError("Target energy differs from the matching baseline; recalculate for the new energy state")
    tolerance = result.request["tolerance"] if tolerance is None else positive(tolerance, "acceptance tolerance")
    comparisons = {}
    targets = result.target_twiss
    for p in ("x", "y"):
        if p not in measurement.planes:
            comparisons[p] = {"measured": None, "within_tolerance": None}
            continue
        bmag = mismatch(actual[p], targets[p])
        predicted = endpoint(result.candidate[p])
        comparisons[p] = {"before": asdict(endpoint(result.current[p])), "predicted": asdict(predicted),
                          "measured": asdict(actual[p]), "bmag": bmag,
                          "improvement": result.diagnostics["before_bmag"][p] - bmag,
                          "prediction_error": {"beta": actual[p].beta - predicted.beta,
                                               "alpha": actual[p].alpha - predicted.alpha},
                          "within_tolerance": bmag - 1 <= tolerance}
    kind = "measured" if measurement.point == target else "remeasurement_transport"
    if measurement.provenance.get("combination"):
        kind = "combined_transport"
    return {"measurement": asdict(measurement), "target": asdict(target), "energy_mev": energy,
            "kind": kind,
            "tolerance": tolerance, "planes": comparisons,
            "both_within_tolerance": kind != "combined_transport" and all(
                v["within_tolerance"] is True for v in comparisons.values()),
            "executed_k1": {q: measurement.overrides[q]["K1"] for q in result.magnets},
            "executed_minus_suggested": {q: float(measurement.overrides[q]["K1"]) - v["suggested"]
                                         for q, v in result.magnets.items()},
            "uncertainty": measurement.provenance.get("uncertainty"),
            "note": "Twiss tolerance only; no claim of statistical significance or beam transmission acceptance."}


def save_result(path, result, comparison=None):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = {"schema": SCHEMA, "result": asdict(result), "comparison": comparison}
    # Keep the solver payload readable by existing emit_matching_v1 readers.
    for key in ("tracking", "blackbox"):
        report = payload["result"].pop(key)
        if report is not None:
            payload[key] = report
    temp = path.with_suffix(path.suffix + ".tmp")
    temp.write_text(json.dumps(payload, indent=2, allow_nan=False), encoding="utf-8")
    temp.replace(path)


def save_failure(path, request, model, failure):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "schema": FAILURE_SCHEMA,
        "created_at": datetime.now(timezone.utc).isoformat(),
        "request": asdict(request) if isinstance(request, MatchingRequest) else deepcopy(request),
        "model": deepcopy(model),
        "failure": deepcopy(failure),
    }
    temp = path.with_suffix(path.suffix + ".tmp")
    temp.write_text(json.dumps(payload, indent=2, allow_nan=False), encoding="utf-8")
    temp.replace(path)


def load_result(path):
    payload = json.loads(Path(path).read_text(encoding="utf-8"))
    if payload.get("schema") != SCHEMA:
        raise ValueError("Unsupported matching archive")
    data = payload["result"]
    if "record_id" not in data:
        data["record_id"] = uuid.uuid5(uuid.NAMESPACE_URL, json.dumps(data, sort_keys=True)).hex
    result = MatchingResult(**data)
    result.blackbox = payload.get("blackbox")
    if result.blackbox is not None:
        _validate_blackbox(result)
    tracking = payload.get("tracking")
    if tracking is not None:
        if (tracking.get("schema") != "matching_tracking_v1"
                or tracking.get("record_id") != result.record_id
                or tracking.get("fingerprint") != result.model["fingerprint"]):
            raise ValueError("Tracking report does not match the archived suggestion")
        inputs = tracking["inputs"]
        expected = inputs["segment_k1"].copy()
        baseline = result.request["measurement"]["overrides"]
        if any(value != float(baseline[name]["K1"]) for name, value in expected.items()):
            raise ValueError("Tracking baseline K1 differs from the matching snapshot")
        expected.update({name: change["suggested"] for name, change in result.magnets.items()})
        if inputs["suggested_k1"] != expected:
            raise ValueError("Tracking K1 differs from the archived suggestion")
        for stage in (tracking["before"], tracking["after"]):
            if not stage["s_m"] or any(len(stage[p][key]) != len(stage["s_m"])
                                       for p in "xy" for key in ("tracking", "linear2", "linear6")):
                raise ValueError("Incomplete tracking profiles in matching archive")
        result.tracking = tracking
    return result, payload.get("comparison")


def _validate_blackbox(result):
    from .algorithms.matching_blackbox import SearchOptions, assess, quality_limits, validate_metrics

    report = result.blackbox
    target = {p: asdict(t) for p, t in result.target_twiss.items()}
    if (report.get("schema") != "matching_blackbox_v1" or report["record_id"] != result.record_id
            or report["fingerprint"] != result.model["fingerprint"] or report["target_twiss"] != target
            or report["target"] != result.request["target"] or report["tolerance"] != result.request["tolerance"]):
        raise ValueError("Black-box report does not match this suggestion")
    options = SearchOptions(**report["options"])
    rows = report["history"]
    if not 2 <= len(rows) <= options.budget+2:
        raise ValueError("Invalid black-box history length")
    current = {n: m["current"] for n, m in result.magnets.items()}
    seed = {n: m["suggested"] for n, m in result.magnets.items()}
    snapshot = report["inputs"]["segment_k1"]
    baseline = result.request["measurement"]["overrides"]
    if (rows[0]["k1"] != current or rows[1]["k1"] != seed
            or any(snapshot.get(n) != k for n, k in current.items())
            or any(float(baseline[n]["K1"]) != k for n, k in snapshot.items())):
        raise ValueError("Black-box starting K1 differs from the suggestion")
    limits = quality_limits(rows[0], result.request["envelope_m"], options.margin)
    if limits != report["limits"]:
        raise ValueError("Black-box quality limits differ from the baseline")
    for n, k in current.items():
        lo, hi = MagnetLimit(**result.request["magnets"][n]).bounds(k)
        if report["bounds"][n] != [max(lo, seed[n]-options.radius), min(hi, seed[n]+options.radius)]:
            raise ValueError("Black-box search bounds differ from the suggestion")
    best = None
    for i, row in enumerate(rows):
        validate_metrics(row, report["particles"])
        if row["index"] != i or row["k1"].keys() != current.keys() or (i and any(
                not report["bounds"][n][0] <= k <= report["bounds"][n][1] for n, k in row["k1"].items())):
            raise ValueError("Invalid black-box trial K1")
        if (row["worst"] != max(row[p]["bmag"] for p in "xy")
                or row["violations"] != assess(row, limits)[1]):
            raise ValueError("Inconsistent black-box scores")
        if not row["violations"] and (best is None or row["worst"] < rows[best]["worst"]):
            best = i
        if row["best"] != best:
            raise ValueError("Inconsistent black-box selection")
    if best != report["best"]:
        raise ValueError("Inconsistent black-box result")


def export_csv(path, result):
    if result.status == "no_usable_suggestion":
        raise ValueError("No usable suggestion; diagnostic JSON can still be saved")
    with Path(path).open("w", newline="", encoding="utf-8") as stream:
        writer = csv.writer(stream)
        writer.writerow(["element", "current_K1_m^-2", "suggested_K1_m^-2", "change_K1_m^-2", "status"])
        for q, v in result.magnets.items():
            writer.writerow([q, v["current"], v["suggested"], v["change"], result.status])
