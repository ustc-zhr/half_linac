#!/usr/bin/env python3
"""Offline HALF A/X + B/Y scan, matching and remeasurement using isolated Elegant runs."""
import argparse
from concurrent.futures import ThreadPoolExecutor
from copy import deepcopy
from dataclasses import asdict
from datetime import datetime, timezone
import json
import math
from pathlib import Path
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from scripts.check_emittance_matching import isolated_model, load_app_context
from half_linac.src.apps.emit_measure.adaptive_scan import MIN_FINAL_POINTS_PER_PLANE
from half_linac.src.apps.emit_measure.matching import (
    IterationReference, MagnetLimit, MatchingRequest, Point, Twiss, TwissTarget, compare_measurement,
    load_result, mismatch, save_result, solve_matching,
)
from half_linac.src.apps.emit_measure.matching_combine import combine_measurements, import_plane
from half_linac.src.apps.emit_measure.matching_model import MASS_MEV
from half_linac.src.apps.emit_measure.measurement_service import solve_beam_matrix
from half_linac.src.shared.beam_diagnostics.image_fit import WINDOWED_RMS, analyze_beam_image, assess_projection_quality
from half_linac.src.shared.elegant_backend.parser import ElegantParser
from half_linac.src.shared.elegant_runtime import run_elegant_input
from half_linac.src.shared.machine_profile import resolve_element_image_geometry
from half_linac.src.shared.machine_profile.model_backend import _load_sdds_columns

COMMON = Point("QL27")
REFERENCE = Point("QT02")
TARGET = Point("QT06", "exit")
SCREEN = "PRF09"
MAGNETS = tuple(f"QT{i:02d}" for i in range(1, 7))
GRIDS = {"x": np.linspace(1.15, 2.15, 11), "y": np.linspace(.6, 1.6, 11)}
METHODS = {"gaussian": "Gaussian fit", "rms": "RMS moments", "particle": "Particle RMS"}
METHODS.update({f"window{n}": name for name, n in WINDOWED_RMS.items()})


def save(path, data):
    path.write_text(json.dumps(data, indent=2, allow_nan=False) + "\n")


def vm_state(model, beam):
    """Use the versioned HALF VM input, independent of the operator's runtime JSON."""
    root = model.backend.source_lattice.parent
    state = ElegantParser(model.backend.source_lattice, root / "one_ini.ele", "ALL_MAIN").build_runtime_state()
    if state["usedline"] != model.names:
        raise ValueError("VM route differs from the matching line")
    control = state["control"]
    if beam == "injector":
        source = root / "HALFpre_1A_main_n30000.dat"
        control.pop("bunched_beam")
        control["sdds_beam"] = dict(input=f'"{source}"', input_type='"elegant"', center_arrival_time=1)
    for element in state["lattice"].values():
        if element["TYPE"].upper() == "WATCH":
            element["DISABLE"] = "1"
        for key in ("TRWAKEFILE", "ZWAKEFILE", "WAKEFILE"):
            if key in element:
                element[key] = str((root / element[key]).resolve())
    state["usedline"] = model.names[:model.position(TARGET)]
    return state


def track(model, state, settings, folder, *, scan_k1=None):
    folder.mkdir(parents=True, exist_ok=True)
    run = deepcopy(state)
    lattice, line = run["lattice"], run["usedline"]
    for name, fields in settings.items():
        lattice[name].update(fields)
    if scan_k1 is None:
        line.insert(line.index("QT02"), "INPUT")
        line.append("TARGET")
        for name in ("INPUT", "TARGET"):
            lattice[name] = dict(NAME=name, TYPE="WATCH", MODE="coord", FILENAME=name+".out")
    else:
        lattice["QT02"]["K1"] = float(scan_k1)
        lattice[SCREEN]["DISABLE"] = "0"
        run["usedline"] = line[:line.index(SCREEN)+1]
    path = folder / "run.json"
    save(path, run)
    model.backend._new_parser().json_to_lte_ele(folder/"run.lte", folder/"run.ele", path)
    run_elegant_input("run.ele", "run.log", workdir=folder)


def truth(folder, marker):
    data = _load_sdds_columns(folder/(marker+".out"), ("x", "xp", "y", "yp"))
    planes = {}
    for p in "xy":
        cov = np.cov([data[p], data[p+"p"]], bias=True)
        emit = math.sqrt(float(np.linalg.det(cov)))
        planes[p] = Twiss(float(cov[0, 0]/emit), float(-cov[0, 1]/emit), emit)
    return planes


def reference(folder, marker):
    data = _load_sdds_columns(folder/"run.twi", ("ElementName", "pCentral0", "betax", "alphax", "betay", "alphay"))
    i = data["ElementName"].index(marker)
    momentum = float(data["pCentral0"][i])
    energy = MASS_MEV * (math.hypot(1, momentum)-1)
    return energy, {p: dict(beta=float(data["beta"+p][i]), alpha=float(data["alpha"+p][i])) for p in "xy"}


def measure(parser, path, geometry, p):
    raw = parser.load_watch_image(path, pixel_shape=geometry.shape, pixel_width_mm=geometry.pixel_width_mm)
    x, y = np.asarray(geometry.shape) * geometry.pixel_width_mm / 2
    image = raw.reshape(geometry.shape[::-1])
    positions = _load_sdds_columns(path, (p,))[p]
    row = dict(particle=float(np.std(positions)*1e3), retained=float(image.sum()/len(positions)))
    for name in METHODS:
        if name == "particle":
            continue
        _, fit = analyze_beam_image(image, extent=(-x, x, -y, y), method=METHODS[name])
        projection = fit.x_projection if p == "x" else fit.y_projection
        row[name] = projection.sigma_abs
        row[name+"_quality"] = assess_projection_quality(projection)
    return row


def fit_scan(rows, method, energy):
    selected = [r for r in rows if method == "particle" or r[method+"_quality"]["usable"]]
    k1 = [r["k1"] for r in selected]
    if len(set(k1)) < MIN_FINAL_POINTS_PER_PLANE:
        return dict(status="insufficient_points", selected_k1=k1)
    sigma = np.array([r[method] for r in selected])
    result = solve_beam_matrix([r["design"] for r in selected], k1, sigma**2, energy)
    return dict(status=result.status, beta=result.beta, alpha=result.alpha,
                determinant=result.determinant, condition_number=result.condition_number,
                residual_rms=result.residual_rms, rank=result.rank, solver=result.solver,
                selected_k1=k1, bracketed=min(k1) < k1[int(np.argmin(sigma))] < max(k1))


def scan_pair(model, state, settings, geometry, folder, jobs):
    states = {p: deepcopy(settings) for p in "xy"}
    states["y"]["QL27"]["K1"] = 0.
    # Only the independent Elegant processes run concurrently. All SDDS reads
    # and fitting maps use the main thread and a separate model workspace.
    with ThreadPoolExecutor(max_workers=jobs) as pool:
        runs = []
        for p in "xy":
            runs.append(pool.submit(track, model, state, states[p], folder/p))
            for i, k in enumerate(GRIDS[p]):
                runs.append(pool.submit(track, model, state, states[p], folder/p/str(i), scan_k1=k))
        for future in runs:
            future.result()

    payloads = {}
    for p, offset in (("x", 0), ("y", 2)):
        base = folder/p
        energy, _ = reference(base, "INPUT")
        rows = []
        parser = model.backend._new_parser()
        for i, k in enumerate(GRIDS[p]):
            row = measure(parser, base/str(i)/(SCREEN+".out"), geometry, p)
            matrix = model.backend.get_map(REFERENCE.element, SCREEN, k1=float(k),
                                           lattice_overrides=states[p], seq="ent2exit", twiss_only=True)
            a, b = matrix[offset, offset:offset+2]
            row.update(k1=float(k), design=[a*a, 2*a*b, b*b])
            rows.append(row)
        save(base/"sizes.json", rows)
        fits = {method: fit_scan(rows, method, energy) for method in METHODS}
        save(base/"fits.json", fits)
        print(folder.name, p, [(m, v["status"], v.get("beta"), v.get("alpha")) for m, v in fits.items()], flush=True)
        snapshot = dict(machine_id="half", control_backend="vm", line=model.backend.line_name,
                        fingerprint=model.fingerprint, fields=[
                            dict(element_id=q, field_name="K1", model_unit="1/m^2", value=f["K1"])
                            for q, f in states[p].items()])
        payloads[p] = dict(machine_id="half", backend="vm", quad=REFERENCE.element, flag=SCREEN,
                           created_at=datetime.now(timezone.utc).isoformat(), energy_mev=energy,
                           model_line=model.backend.line_name, model_snapshot=snapshot, fits=fits)
        save(base/"scan.json", payloads[p])
    return payloads


def reconstruct(model, folder, payloads, method):
    inputs = {}
    for p, payload in payloads.items():
        data = dict(payload)
        fit = data.pop("fits")[method]
        data.update(beam_width_method=METHODS[method], fit_summary={"leastSquares": {p+"plane": fit}})
        save(folder/p/"metadata.json", data)
        if fit["status"] != "valid" or not fit["bracketed"]:
            raise ValueError(f"{p.upper()}: {method} fit failed or minimum outside scan: {fit}")
        inputs[p] = import_plane(model, data, p, "half", "vm")
    combined = combine_measurements(model, inputs, COMMON, "x", confirmed=True)
    save(folder/"combined.json", asdict(combined))
    return combined


def execute(settings, result, limits):
    """Replay the displayed suggestion exactly. The solver already applied the fraction."""
    if result.status not in ("model_target_met", "model_improved") or set(result.magnets) != set(MAGNETS):
        raise ValueError("No usable six-magnet suggestion")
    applied = deepcopy(settings)
    for q, values in result.magnets.items():
        current = settings[q]["K1"]
        lo, hi = limits[q].bounds(current)
        if values["current"] != current or not lo <= values["suggested"] <= hi:
            raise ValueError(f"{q}: inconsistent suggestion or K1 limit")
        applied[q]["K1"] = values["suggested"]
    return applied


def bmag(values, targets):
    return {p: mismatch(values[p], targets[p]) for p in "xy"}


def run(output, beam, method, jobs):
    if jobs < 1:
        raise ValueError("Choose at least one worker")
    output.mkdir(parents=True, exist_ok=True)
    if any(output.iterdir()):
        raise ValueError("Select an empty output directory for this validation")
    model = isolated_model(output)
    context = load_app_context("emit_measure", machine_id="half", control_backend="vm")
    geometry = resolve_element_image_geometry(context, SCREEN, "vm")
    state = vm_state(model, beam)
    settings = {q: {"K1": float(model.elements[q]["K1"])} for q in ("QL27", *MAGNETS)}
    limits = {q: MagnetLimit(settings[q]["K1"]-1, settings[q]["K1"]+1, .5) for q in MAGNETS}
    track(model, state, settings, output/"design")
    _, target = reference(output/"design", "TARGET")
    targets = {p: TwissTarget(**t) for p, t in target.items()}
    workflow = context.emit_measure_workflow
    tolerance = workflow.matching_default_tolerance
    settings["QT03"]["K1"] += .08
    report = dict(beam=beam, method=method, geometry=asdict(geometry), tolerance=tolerance,
                  target=target, fingerprint=model.fingerprint, rounds=[],
                  seed=state["control"]["run_setup"]["random_number_seed"],
                  reference=asdict(REFERENCE), screen=SCREEN, target_point=asdict(TARGET))
    previous = None
    for index, fraction in enumerate((.5, 1., None)):
        stage = output/f"step_{index}"
        print(stage, "tracking", flush=True)
        payloads = scan_pair(model, state, settings, geometry, stage, jobs)
        try:
            measured = reconstruct(model, stage, payloads, method)
        except ValueError as exc:
            report.update(failed_step=index, error=str(exc))
            save(output/"report.json", report)
            raise
        if measured.overrides != settings:
            raise ValueError("Failed to restore the A snapshot")
        at_input, at_target = truth(stage/"x", "INPUT"), truth(stage/"x", "TARGET")
        inferred, _ = model.transport(measured, TARGET)
        step = dict(index=index, settings=settings, input_truth={p: asdict(t) for p, t in at_input.items()},
                    used_points={p: len(payloads[p]["fits"][method]["selected_k1"]) for p in "xy"},
                    input_fit={p: asdict(t) for p, t in measured.planes.items()},
                    input_bmag=bmag(measured.planes, at_input),
                    target_truth={p: asdict(t) for p, t in at_target.items()},
                    target_bmag=bmag(at_target, targets), measured_bmag=bmag(inferred, targets))
        if previous:
            comparison = compare_measurement(model, previous, measured)
            save_result(output/f"step_{index-1}"/"matching.json", previous, comparison)
            step["comparison_kind"] = comparison["kind"]
        report["rounds"].append(step)
        save(output/"report.json", report)
        print("QT02 reconstruction", step["input_bmag"], "QT06 particles", step["target_bmag"],
              "scan", step["measured_bmag"], flush=True)
        if fraction is None:
            break
        request = MatchingRequest(measured, TARGET, limits, tolerance=tolerance,
                                  step_fraction=fraction,
                                  initial_evaluations=workflow.matching_initial_evaluations,
                                  max_evaluations=workflow.matching_max_evaluations,
                                  previous=IterationReference.from_result(previous) if previous else None)
        suggestion = solve_matching(model, request)
        save_result(stage/"matching.json", suggestion)
        previous, _ = load_result(stage/"matching.json")
        step.update(fraction=fraction, status=previous.status, magnets=previous.magnets,
                    prediction=previous.diagnostics["after_bmag"])
        save(output/"report.json", report)
        settings = execute(settings, previous, limits)
        print("apply", fraction, previous.status, step["prediction"], flush=True)
    report["particle_pass"] = max(step["target_bmag"].values()) - 1 <= tolerance
    report["scan_pass"] = max(step["measured_bmag"].values()) - 1 <= tolerance
    save(output/"report.json", report)
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--beam", choices=("gaussian", "injector"), default="gaussian")
    parser.add_argument("--method", choices=tuple(METHODS), default="gaussian")
    parser.add_argument("--require-convergence", action="store_true",
                        help="Fail unless the final independent particles and scan both meet tolerance.")
    parser.add_argument("--jobs", type=int, default=4)
    args = parser.parse_args()
    report = run(args.output.resolve(), args.beam, args.method, args.jobs)
    print("Particle pass:", report["particle_pass"], "Scan pass:", report["scan_pass"])
    if args.require_convergence and not (report["particle_pass"] and report["scan_pass"]):
        raise SystemExit(1)
