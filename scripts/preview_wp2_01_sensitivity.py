#!/usr/bin/env python3
"""Preview the WP2-01 QT02 scan design with synthetic inputs and isolated ELEGANT runs."""

import argparse
from dataclasses import asdict, replace
from fractions import Fraction
import json
import math
from pathlib import Path
import shutil
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
from repo_bootstrap import ensure_repo_import_path

ensure_repo_import_path(__file__)

from half_linac.src.shared.beam_matrix import diagnose_measurement_matrix
from half_linac.src.shared.digital_shadow.models import Diagnostic, ShadowRequest
from half_linac.src.shared.digital_shadow.pipeline import predict, prepare_model
from half_linac.src.shared.digital_shadow.session import file_digest
from half_linac.src.shared.machine_profile.loader import load_model_context
from half_linac.src.shared.machine_profile.model_snapshot import build_model_snapshot
from scripts.check_wp2_01_contract import CONTRACT, load_json, validate_contract
from scripts.wp2_01_evidence import PLANES, number, require


def _scan_points(protocol, center, half_width):
    points = []
    for point in protocol["scan"]["points"]:
        u = Fraction(int(point["u"]["numerator"]), int(point["u"]["denominator"]))
        points.append({**point, "u": float(u), "k1_m2": center + float(u) * half_width})
    points.sort(key=lambda point: point["u"])
    values = [point["k1_m2"] for point in points]
    require(all(math.isfinite(value) for value in values) and len(set(values)) == len(points),
            "Synthetic half-width must produce 13 distinct finite strengths")
    return points


def _screen_fov(profile, screen):
    geometry = profile.get_element(screen).image_geometry["real"]
    width, height = geometry["shape"]
    pixel = number(geometry["pixel_width_mm"])
    roi = geometry.get("default_roi", {"x": 0, "y": 0, "width": width, "height": height})
    bounds = {}
    for plane, count, size in (("x", width, roi["width"]), ("y", height, roi["height"])):
        start = roi[plane]
        require(count > 0 and pixel > 0 and 0 <= start < start + size <= count, "Invalid screen geometry or ROI")
        bounds[plane] = [(start - count / 2) * pixel, (start + size - count / 2) * pixel]
    return {"source": "HALF MachineProfile Real geometry (unconfirmed)", "pixel_width_mm": pixel,
            "sensor_span_mm": {"x": width * pixel, "y": height * pixel}, "roi_bounds_mm": bounds}


def _summarize(points, fov, n_sigma, centroid):
    strengths = [point["k1_m2"] for point in points]
    fit_design, envelope = {}, {}
    for plane, offset in zip(PLANES, (0, 2)):
        rows = [point["transfer_matrix"][offset][offset:offset + 2]
                for point in points if point["group"] == "calibration"]
        design = asdict(diagnose_measurement_matrix(rows))
        if not math.isfinite(design["condition_number"]):
            design["condition_number"] = None
        fit_design[plane] = design

        sigma = np.asarray([point["sigma_mm"][plane] for point in points])
        slope = np.gradient(sigma, strengths, edge_order=2)
        left, right = fov["roi_bounds_mm"][plane]
        center_margin = min(centroid[plane] - left, right - centroid[plane])
        margins = center_margin - n_sigma * sigma
        for point, derivative, margin in zip(points, slope, margins):
            point.setdefault("d_sigma_d_k1_mm_per_m_inv2", {})[plane] = float(derivative)
            point.setdefault("roi_margin_mm", {})[plane] = float(margin)
        envelope[plane] = {"min_sigma_mm": float(sigma.min()), "max_sigma_mm": float(sigma.max()),
                           "min_roi_margin_mm": float(margins.min()), "inside_roi_at_all_points": bool(np.all(margins >= 0))}
    return fit_design, envelope


def preview(protocol_path, input_path, output_dir):
    protocol, inputs = load_json(protocol_path), load_json(input_path)
    require(inputs["schema"] == "half_wp2_01_sensitivity_input_v1" and inputs["data_origin"] == "synthetic",
            "Expected explicitly synthetic sensitivity inputs")
    manifest = load_json(CONTRACT / "sample-manifest.template.json")
    manifest.update(protocol_version=inputs["protocol_version"], protocol_sha256=inputs["protocol_sha256"])
    validate_contract(protocol, manifest)

    center, half_width = (number(inputs[key]) for key in ("center_k1_m2", "half_width_k1_m2"))
    n_sigma = number(inputs["fov_n_sigma"])
    require(half_width > 0 and n_sigma > 0, "Synthetic half-width and FOV σ multiplier must be positive")
    centroid = {plane: number(inputs["centroid_offset_mm"][plane]) for plane in PLANES}
    points = _scan_points(protocol, center, half_width)
    boundary = protocol["model"]
    screen = boundary["target_element"]
    request = ShadowRequest(model_line=boundary["line"], reference_element=boundary["reference_element"],
                            reference_edge=boundary["reference_edge"], energy_mev=number(inputs["energy_mev"]),
                            x_moments=inputs["entrance_moments_si"]["x"], y_moments=inputs["entrance_moments_si"]["y"],
                            beam_basis="assumed", beam_provenance="SYNTHETIC WP2-01 sensitivity preview",
                            diagnostics=tuple(Diagnostic(screen, f"sig{plane}", "mm", "rms") for plane in PLANES),
                            model_timeout_s=10.0)
    context = load_model_context("half", model_backend="simulation")
    state, fields = prepare_model(context, request)
    require(fields == ((protocol["scan"]["element"], "K1"),), "Expected only QT02/K1 in the local model")
    design = build_model_snapshot(context, fields, source="design")
    fov = _screen_fov(context.profile, screen)
    executable = shutil.which("elegant")
    require(executable is not None, "ELEGANT executable is required for the preview")
    model_config = context.model_backend.config
    provenance = {"lattice_sha256": file_digest(model_config["source_lattice"]),
                  "optics_template_sha256": file_digest(model_config["optics_ini_ele"]),
                  "elegant_sha256": file_digest(executable), "input_sha256": file_digest(input_path),
                  "implementation_sha256": file_digest(__file__)}
    output_dir = Path(output_dir).resolve()
    output_dir.mkdir(parents=True, exist_ok=False)
    for point in points:
        model_snapshot = replace(design, fields=(replace(design.fields[0], value=point["k1_m2"]),))
        run_dir = output_dir / point["point_id"]
        run_dir.mkdir()
        widths, matrices = predict(context, request, state, model_snapshot, run_dir)
        point["sigma_mm"] = {plane: widths[f"{screen}/sig{plane}"] * 1000 for plane in PLANES}
        point["transfer_matrix"] = matrices[screen]
    fit_design, envelope = _summarize(points, fov, n_sigma, centroid)
    report = {"schema": "half_wp2_01_sensitivity_report_v1", "data_origin": "synthetic",
              "site_envelope_status": "pending_site_confirmation", "boundary": boundary, "inputs": inputs,
              "provenance": provenance, "sampled_k1_range_m2": [points[0]["k1_m2"], points[-1]["k1_m2"]],
              "fov": fov, "sampled_envelope": envelope, "calibration_design_unweighted": fit_design, "points": points}
    target = output_dir / "report.json"
    with target.open("x", encoding="utf-8") as stream:
        json.dump(report, stream, indent=2, allow_nan=False)
        stream.write("\n")
    return target


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("protocol", type=Path)
    parser.add_argument("input", type=Path)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()
    try:
        target = preview(args.protocol, args.input, args.output_dir)
    except (OSError, RuntimeError, ValueError, KeyError, TypeError) as exc:
        parser.exit(1, f"WP2-01 preview: {exc}\n")
    print(target)


if __name__ == "__main__":
    main()
