#!/usr/bin/env python3
"""Forecast from committed measurements or prepare a frozen offline calibration file."""
from __future__ import annotations

import argparse
import hashlib
import io
import os
from pathlib import Path
import subprocess
import sys

APP = Path(__file__).resolve().parents[1] / "src" / "apps" / "emit_measure"
sys.path.insert(0, str(APP))
from infobax_decision_loss import (BUDGETS, CANDIDATE_COUNT, PROFILE_SCHEMA, RESEARCH_COMMIT,
                                  digest, read_json, validate_profile, write_json)


def import_research(checkout):
    if sys.platform != "linux":
        raise ValueError("The pinned NUTS worker requires Linux")
    checkout = Path(checkout).resolve(strict=True)
    git = ["git", "-C", str(checkout)]
    head = subprocess.check_output([*git, "rev-parse", "HEAD"], text=True).strip()
    if head != RESEARCH_COMMIT:
        raise ValueError(f"Research checkout must be at {RESEARCH_COMMIT}")
    if subprocess.run([*git, "diff", "--quiet", RESEARCH_COMMIT, "--", "research/physics_informed_bax",
                       "src/__init__.py", "src/shared"], check=False).returncode:
        raise ValueError("Working research sources differ from the pinned commit")
    module = checkout / "research" / "physics_informed_bax"
    sys.path[:0] = [str(module), str(checkout)]
    return module


def make_geometry(profile, currents):
    import numpy as np
    from pibax.archived_scan_replay import Geometry
    from src.shared.beam_matrix import build_measurement_matrix

    low, high = profile["current_bounds_a"]
    projections = np.asarray(profile["projections"], dtype=float)
    return Geometry(((np.asarray(currents, dtype=float) - low) / (high - low))[:, None],
                    np.asarray(profile["k1"], dtype=float), projections,
                    build_measurement_matrix(projections), profile["measurement_contract"]["energy_mev"],
                    np.asarray(profile["noise_std_mm2"], dtype=float))


def numerical_result(geometry, model, observations, identity, seeds, sampler, numeric):
    from p117_stream_source import forecast

    history = [row["query_index"] for row in observations]
    values = [row["variance_mm2"] for row in observations]
    budget = len(history)
    if budget not in BUDGETS or geometry.candidate_count != CANDIDATE_COUNT:
        raise ValueError("The decision-loss shadow requires seven candidates and B28–B32")
    source = forecast(geometry, model, history, values, identity, seeds, sampler, numeric, mode="full")
    if (source["chosen_draws"] != 32000 or source["early"] or source["worker_exit_codes"] != [0] * 8):
        raise ValueError("The full eight-chain numerical contract was not met")
    proof = source["checks"][-1]
    decision = None
    if not proof["source_pass"]:
        status = "source_refusal"
    elif budget < 32:
        query = proof["query"]
        choice = query["choice"]
        pv, selected = query["pv"], choice["query"]
        available = set(range(geometry.query_count)).difference(history)
        if pv not in available or selected not in available:
            raise ValueError("Decision-loss source returned an observed or unregistered query")
        status = "recorded"
        if choice["branch"].startswith("pv_fallback_"):
            if selected != pv:
                raise ValueError("The fallback query differs from the same-history PV query")
            selected = None
            status = "pv_fallback"
        decision = dict(branch=choice["branch"], decision_loss_query=selected, predictive_variance_query=pv)
    else:
        action = proof["recommendation"]["action"]
        if proof["query"] is not None or action not in range(geometry.candidate_count):
            raise ValueError("The B32 endpoint must be a candidate without a next query")
        status = "recorded"
        decision = dict(branch="expected_relative_loss", candidate_index=action)
    return dict(status=status, decision=decision, source=source)


def forecast_request(profile, request):
    module = import_research(profile["research_checkout"])
    validate_profile(profile)
    if request["profile_sha256"] != digest(profile):
        raise ValueError("Numerical request and frozen calibration differ")
    from pibax.causal_attribution import pinned_model
    from pibax.mean_scale import fixed_model, prior_digest
    from pibax.synthetic import stable_seed
    from run_p117_streaming_controls import settings

    _, _, numeric, sampler = settings(module / "configs" / "P117_streaming_controls_config.json")
    original = read_json(module / "configs" / "P16_archive_replay_config.json")
    geometry = make_geometry(profile, request["candidates_a"])
    location = profile["prior_location"]
    mean, covariance = pinned_model(geometry, location)._prior([], [], [])
    model = fixed_model(geometry, mean, covariance, original["map_search_bound"])
    observations = request["observations"]
    identity = request["identity"]
    seeds = {str(role): stable_seed("emit-decision-loss", profile["master_seed"], identity, len(observations), role)
             for role in (700, 750)}
    result = numerical_result(geometry, model, observations, identity, seeds, sampler, numeric)
    decision = result["decision"]
    if decision is not None and "candidate_index" in decision:
        decision["current_a"] = request["candidates_a"][decision["candidate_index"]]
    return dict(**result, request_sha256=digest(request), prior_sha256=prior_digest(mean, covariance),
                likelihood_noise_std_mm2=profile["noise_std_mm2"], research_commit=RESEARCH_COMMIT)


def calibrate(checkout, manifest_path, scan_path):
    module = import_research(checkout)
    import numpy as np
    from pibax.causal_attribution import audited_location
    from pibax.psd_posterior import FinitePoolPSDModel
    from run_p110_noise_calibration import noise_from_training
    from src.shared.beam_matrix import reconstruct_beam_matrix

    spec = read_json(manifest_path)
    raw = scan_path.read_bytes()
    frames = np.loadtxt(io.BytesIO(raw))
    k1 = spec["k1"]
    if (len(k1) != 15 or frames.shape != (60, 3) or not np.isfinite(frames).all()
            or np.any(frames[:, 1] <= 0) or set(frames[:, 0]) != set(k1)
            or any(np.count_nonzero(frames[:, 0] == value) != 4 for value in k1)):
        raise ValueError("Calibration requires exactly four positive X widths at each of the 15 declared K1 values")
    profile = {key: spec[key] for key in ("measurement_contract", "plane", "variable", "current_bounds_a",
                                          "k1", "projections", "master_seed")}
    profile.update(schema=PROFILE_SCHEMA, research_commit=RESEARCH_COMMIT, research_checkout=str(checkout.resolve()),
                   machine="half", backend="real", calibration=dict(kind="independent_scan",
                       source_id=spec["source_id"], current_a=spec["current_a"],
                       scan_sha256=hashlib.sha256(raw).hexdigest()),
                   noise_std_mm2=[1.] * 15, prior_location=[0.] * 3)
    validate_profile(profile)
    g = make_geometry(profile, [spec["current_a"]])
    variances = np.stack([frames[frames[:, 0] == value, 1] ** 2 for value in k1])
    mean = variances.mean(axis=1)
    fit = reconstruct_beam_matrix(g.projections, np.sqrt(mean) * 1e-3)
    if not fit.valid:
        raise ValueError("The independent scan does not yield a valid physical reconstruction")
    original = read_json(module / "configs" / "P16_archive_replay_config.json")
    noise = noise_from_training(variances.std(axis=1, ddof=1)[None, :] / 2,
                                (mean - np.asarray(fit.fitted_variances_m2) * 1e6)[None, :],
                                original["training_noise_floor_fraction"])
    if np.any(~np.isfinite(noise)) or np.any(noise <= 0):
        raise ValueError("The independent scan does not yield positive calibrated variance noise")
    model = FinitePoolPSDModel(g.candidate_u, g.phi, observation_noise_std=float(np.median(noise)),
                               map_solver="trf_least_squares")
    location, audit = audited_location(model, np.arange(len(k1)), mean, noise)
    if not np.isfinite(audit["complex_step_gradient_error"]) or audit["complex_step_gradient_error"] > 1e-7:
        raise ValueError("The independent scan prior did not pass the original derivative audit")
    profile.update(noise_std_mm2=noise.tolist(), prior_location=location.tolist())
    profile["calibration"].update(prior_fit=audit, manifest_sha256=digest(spec))
    validate_profile(profile)
    return profile


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    subparsers = parser.add_subparsers(dest="command", required=True)
    forecast_parser = subparsers.add_parser("forecast")
    for name in ("profile", "request", "output"):
        forecast_parser.add_argument(name, type=Path)
    calibration_parser = subparsers.add_parser("calibrate")
    for name in ("research_checkout", "manifest", "scan", "output"):
        calibration_parser.add_argument(name, type=Path)
    args = parser.parse_args()
    for name in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
        os.environ[name] = "1"
    if args.command == "forecast":
        result = forecast_request(read_json(args.profile), read_json(args.request))
    else:
        result = calibrate(args.research_checkout, args.manifest, args.scan)
    write_json(args.output, result)


if __name__ == "__main__":
    main()
