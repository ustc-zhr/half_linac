#!/usr/bin/env python3
"""Freeze WP2-01 entrance moments and evaluate archived holdout images offline."""

import argparse
import json
import math
from pathlib import Path
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
from repo_bootstrap import ensure_repo_import_path

ensure_repo_import_path(__file__)

from half_linac.src.shared.beam_matrix import reconstruct_beam_matrix
from half_linac.src.shared.digital_shadow.session import digest, file_digest
from scripts import wp2_01_evidence as evidence
from scripts.check_wp2_01_contract import load_json, validate_contract
from scripts.wp2_01_evidence import PLANES, require


MAX_CONDITION = 100.0
INPUT_ERRORS = (OSError, ValueError, TypeError, KeyError, OverflowError)


def _analysis_version():
    files = (
        "scripts/analyze_wp2_01.py", "scripts/wp2_01_evidence.py", "scripts/check_wp2_01_contract.py",
        "docs/DT/wp2_01/protocol.schema.json", "docs/DT/wp2_01/sample-manifest.schema.json",
        "src/shared/beam_matrix.py", "src/shared/beam_diagnostics/background_store.py",
        "src/shared/beam_diagnostics/image_fit.py", "src/shared/beam_diagnostics/roi.py",
        "src/shared/digital_shadow/image_store.py",
        "src/shared/machine_profile/loader.py", "src/shared/machine_profile/resolver.py",
        "configs/machines/half/control_backends/real.json",
    )
    return {"implementation_sha256": digest({path: file_digest(ROOT / path) for path in files}),
            "numpy_version": np.__version__}


def _partition(protocol, manifest, group):
    index = {row["point_id"]: row for row in manifest["samples"]}
    return {point["point_id"]: index.get(point["point_id"]) for point in protocol["scan"]["points"]
            if point["group"] == group}


def _check_unique_frames(samples, previous=()):
    frames = [frame for sample in (*previous, *samples) if sample is not None for frame in sample["frames"]]
    for label, values in (("frame ID", [frame["frame_id"] for frame in frames]),
                          ("raw image SHA-256", [frame["raw_image"]["sha256"] for frame in frames])):
        require(len(values) == len(set(values)), f"Repeated {label} across working-point frames")


def _check_strengths(samples, previous=()):
    values = [row["readback_k1_m2"] for row in (*previous, *samples)
              if row is not None and row["readback_k1_m2"] is not None]
    require(len(values) == len(set(values)), "Repeated QT02 readback among registered settings")


def _check_unique_arrays(*observation_sets):
    hashes = [frame["raw_array_sha256"] for observations in observation_sets for point in observations.values()
              for frame in point.get("frames", ()) if frame["status"] == "valid"]
    require(len(hashes) == len(set(hashes)), "Repeated raw image array among measured frames")


def _image_evidence(root, frame, row, camera, working_point, protocol, data_origin):
    if data_origin == "synthetic":
        return {"status": "unverified", "detail": "Synthetic input"}
    if row["status"] != "valid":
        return {"status": "unverified", "detail": row["detail"]}
    try:
        return evidence.verify_real_image(root, frame, row, camera, working_point, protocol)
    except INPUT_ERRORS as exc:
        return {"status": "unverified", "detail": str(exc)}


def _measure_sample(root, sample, protocol, camera, data_origin):
    working_point = evidence.load_working_point(root, sample, protocol)
    frame_reports, measured = [], []
    maximum = protocol["observable"]["target_frames_per_point"]
    minimum = protocol["observable"]["minimum_valid_frames_per_point"]
    require(len(sample["frames"]) <= maximum, f"More than {maximum} registered frames")
    for frame in sample["frames"]:
        row = {"frame_id": frame["frame_id"], "raw_image_sha256": frame["raw_image"]["sha256"],
               "source_at": frame["source_at"], "received_at": frame["received_at"],
               "exposure_s": frame["exposure_s"]}
        try:
            source = evidence.timestamp(frame["source_at"])
            require(source <= evidence.timestamp(frame["received_at"]), "Frame source is later than receipt")
            require(frame["exposure_s"] is not None, "Frame exposure is missing")
            row["snapshot_source_offset_s"] = source - working_point["snapshot_source_timestamp"]
            row.update(evidence.measure_frame(root, frame, camera), status="valid")
            measured.append(row["analysis_rms_mm"])
        except evidence.ArtifactError:
            raise
        except INPUT_ERRORS as exc:
            row.update(status="invalid", detail=str(exc))
        row["image_evidence"] = _image_evidence(root, frame, row, camera, working_point, protocol, data_origin)
        frame_reports.append(row)

    report = {key: value for key, value in working_point.items() if key != "projections"}
    report.update(sample_id=sample["sample_id"], frames=frame_reports, valid_frames=len(measured))
    verified_frames = sum(row["image_evidence"]["status"] == "verified" for row in frame_reports)
    report["image_evidence"] = {
        "status": "verified" if verified_frames == len(measured) and verified_frames >= minimum else "unverified",
        "verified_frames": verified_frames,
    }
    if len(measured) < minimum:
        return {**report, "status": "insufficient_evidence", "detail": f"{len(measured)} valid frames; need {minimum}"}, None
    report["status"] = "valid"
    report["widths"] = {}
    for plane in PLANES:
        values = [frame[plane] for frame in measured]
        report["widths"][plane] = {"mean_mm": float(np.mean(values)),
                                   "standard_error_mm": float(np.std(values, ddof=1) / math.sqrt(len(values)))}
    return report, working_point["projections"]


def _validate_moments(values):
    a, b, c = (evidence.number(value) for value in values)
    require(a > 0 and c > 0 and math.isfinite(a * c - b * b) and a * c > b * b,
            "Entrance moments must define a positive-definite covariance")
    return [a, b, c]


def _parameter_covariance(values):
    if values is None:
        return None
    matrix = np.asarray(values, dtype=float)
    require(matrix.shape == (3, 3) and np.isfinite(matrix).all(), "Invalid entrance parameter covariance")
    rounding_tolerance = float(np.max(np.abs(matrix))) * 1e-12
    require(np.allclose(matrix, matrix.T, rtol=0, atol=rounding_tolerance) and
            np.linalg.eigvalsh((matrix + matrix.T) / 2).min() >= -rounding_tolerance,
            "Entrance parameter covariance must be symmetric positive semidefinite")
    return matrix.tolist()


def _independent_moments(root, reference, boundary):
    beam = load_json(evidence.verified_path(root, reference))
    require((beam["schema"], beam["basis"], beam["reference_element"], beam["reference_edge"]) ==
            ("half_wp2_01_entrance_beam_v1", "independent_measurement", boundary["reference_element"],
             boundary["reference_edge"]), "Entrance evidence differs from the WP2-01 boundary or independent basis")
    require(isinstance(beam["provenance"], str) and beam["provenance"].strip(), "Missing entrance evidence provenance")
    covariance = beam.get("parameter_covariance_si", {})
    return {"provenance": beam["provenance"], "planes": {
        plane: {"moments_si": _validate_moments(beam["moments_si"][plane]),
                "parameter_covariance_si": _parameter_covariance(covariance.get(plane))} for plane in PLANES}}


def _fit_moments(root, calibration, protocol, camera, data_origin):
    missing = [point_id for point_id, sample in calibration.items() if sample is None]
    require(not missing, "Missing calibration points: " + ", ".join(missing))
    _check_unique_frames(calibration.values())
    _check_strengths(calibration.values())
    projections, observations = [], {}
    for point_id, sample in calibration.items():
        report, rows = _measure_sample(root, sample, protocol, camera, data_origin)
        if report["status"] != "valid":
            details = ", ".join(f"{row['frame_id']}: {row['detail']}" for row in report["frames"] if row["status"] == "invalid")
            raise ValueError(f"Calibration {point_id}: {report['detail']}. {details}".rstrip())
        observations[point_id] = report
        projections.append(rows)
    _check_unique_arrays(observations)
    fitted = {}
    for plane in PLANES:
        widths = [report["widths"][plane] for report in observations.values()]
        errors = [width["standard_error_mm"] / 1000 for width in widths]
        require(min(errors) > 0, f"Calibration plane {plane} has zero measured frame uncertainty")
        fit = reconstruct_beam_matrix([row[plane] for row in projections],
                                      [width["mean_mm"] / 1000 for width in widths], errors,
                                      max_condition_number=MAX_CONDITION)
        require(fit.valid, f"Calibration plane {plane}: {fit.status}, {fit.message}")
        fitted[plane] = {"moments_si": fit.moments, "parameter_covariance_si": fit.parameter_covariance,
                         "rank": fit.rank, "condition_number": fit.condition_number, "solver": fit.solver,
                         "reduced_chi_squared": fit.reduced_chi_squared}
    return {"planes": fitted, "calibration_observations": observations}


def _identity(manifest):
    return {key: manifest[key] for key in ("session_id", "protocol_version", "protocol_sha256", "data_origin",
                                           "camera_evidence", "entrance_beam")} | {
        "software": _analysis_version(),
        "policy": {"image": evidence.IMAGE_POLICY, "max_normalized_condition_number": MAX_CONDITION},
    }


def freeze_calibration(protocol_path, manifest_path):
    protocol, manifest = load_json(protocol_path), load_json(manifest_path)
    validate_contract(protocol, manifest)
    root = Path(manifest_path).resolve().parent
    basis = protocol["confirmations"]["entrance_moments_basis"] or "calibration_derived"
    identity = _identity(manifest)
    camera = evidence.load_camera(root, manifest["camera_evidence"])
    if basis == "independent_measurement":
        fitted = _independent_moments(root, manifest["entrance_beam"], protocol["model"])
    else:
        require(manifest["entrance_beam"] is None, "Independent entrance evidence requires a protocol decision")
        calibration = _partition(protocol, manifest, "calibration")
        fitted = _fit_moments(root, calibration, protocol, camera, manifest["data_origin"])
        fitted["calibration_inputs_sha256"] = digest(calibration)
    frozen = {"schema": "half_wp2_01_frozen_calibration_v1", "basis": basis, **identity, **fitted}
    return {**frozen, "freeze_sha256": digest(frozen)}


def _validate_freeze(frozen, protocol, manifest, calibration):
    require(frozen["schema"] == "half_wp2_01_frozen_calibration_v1" and
            frozen["freeze_sha256"] == digest({key: value for key, value in frozen.items() if key != "freeze_sha256"}),
            "Frozen calibration SHA-256 does not match")
    require(all(frozen.get(key) == value for key, value in _identity(manifest).items()),
            "Frozen calibration belongs to different protocol, session, camera, entrance or software inputs")
    require(frozen["basis"] == (protocol["confirmations"]["entrance_moments_basis"] or "calibration_derived"),
            "Frozen entrance basis differs from the protocol")
    if frozen["basis"] == "calibration_derived":
        require(frozen["calibration_inputs_sha256"] == digest(calibration), "Calibration manifest references changed")
    for plane in PLANES:
        _validate_moments(frozen["planes"][plane]["moments_si"])
        _parameter_covariance(frozen["planes"][plane]["parameter_covariance_si"])


def _compare_width(width, projection, beam):
    r11, r12 = projection
    design = np.array([r11**2, 2 * r11 * r12, r12**2])
    variance = float(design @ beam["moments_si"])
    require(math.isfinite(variance) and variance > 0, "Invalid predicted width variance")
    model_mm = 1000 * math.sqrt(variance)
    measured_mm, sem = width["mean_mm"], width["standard_error_mm"]
    residual = measured_mm - model_mm
    entrance_mm = partial_mm = z = None
    covariance = beam["parameter_covariance_si"]
    if covariance is not None:
        entrance_mm = 1000 * math.sqrt(max(0, float(design @ covariance @ design))) / (2 * math.sqrt(variance))
        partial_mm = math.hypot(sem, entrance_mm)
        if partial_mm > 0:
            z = residual / partial_mm
    return {"measured_mm": measured_mm, "predicted_mm": model_mm, "residual_mm": residual,
            "relative_residual": residual / measured_mm, "u_frame_repeatability_mm": sem,
            "u_entrance_mm": entrance_mm, "u_partial_mm": partial_mm, "z_partial": z}


def _metrics(reports, plane):
    rows = [report["planes"][plane] for report in reports]
    residuals = np.array([row["residual_mm"] for row in rows])
    z = [abs(row["z_partial"]) for row in rows if row["z_partial"] is not None]
    signs = []
    for left, right in zip(rows, rows[1:]):
        measured = right["measured_mm"] - left["measured_mm"]
        repeatability = math.hypot(left["u_frame_repeatability_mm"], right["u_frame_repeatability_mm"])
        if abs(measured) > repeatability:
            signs.append(measured * (right["predicted_mm"] - left["predicted_mm"]) > 0)
    measured_min = int(np.argmin([row["measured_mm"] for row in rows]))
    predicted_min = int(np.argmin([row["predicted_mm"] for row in rows]))
    k1 = [report["readback_k1_m2"] for report in reports]
    waist = None
    if all(0 < index < len(rows) - 1 for index in (measured_min, predicted_min)):
        waist = {"measured_grid_k1_m2": k1[measured_min], "predicted_grid_k1_m2": k1[predicted_min],
                 "absolute_difference_k1_m2": abs(k1[measured_min] - k1[predicted_min])}
    return {"rmse_mm": float(np.sqrt(np.mean(residuals**2))), "bias_mm": float(np.mean(residuals)),
            "partial_z_count": len(z), "partial_abs_z_le_2_fraction": sum(v <= 2 for v in z) / len(z) if z else None,
            "partial_max_abs_z": max(z) if z else None, "direction_pairs_above_repeatability": len(signs),
            "direction_consistency_fraction": sum(signs) / len(signs) if signs else None, "grid_waist": waist}


def evaluate_holdout(protocol_path, manifest_path, frozen_path):
    protocol, manifest, frozen = (load_json(path) for path in (protocol_path, manifest_path, frozen_path))
    validate_contract(protocol, manifest)
    calibration = _partition(protocol, manifest, "calibration")
    _validate_freeze(frozen, protocol, manifest, calibration)
    holdout = _partition(protocol, manifest, "validation")
    _check_unique_frames(holdout.values(), calibration.values())
    _check_strengths(holdout.values(), calibration.values())
    root = Path(manifest_path).resolve().parent
    camera = evidence.load_camera(root, manifest["camera_evidence"])
    reports = {}
    for point_id, sample in holdout.items():
        try:
            require(sample is not None, "Missing validation point")
            report, rows = _measure_sample(root, sample, protocol, camera, manifest["data_origin"])
            if rows is not None:
                report["planes"] = {plane: _compare_width(report["widths"][plane], rows[plane], frozen["planes"][plane])
                                    for plane in PLANES}
            reports[point_id] = report
        except INPUT_ERRORS as exc:
            reports[point_id] = {"status": "insufficient_evidence", "detail": str(exc),
                                 "image_evidence": {"status": "unverified", "verified_frames": 0}}
    calibration_reports = frozen.get("calibration_observations", {})
    _check_unique_arrays(calibration_reports, reports)
    unverified_points = [point_id for point_id, row in (calibration_reports | reports).items()
                         if row["image_evidence"]["status"] != "verified"]
    complete = all(row["status"] == "valid" for row in reports.values())
    metrics = None
    if complete:
        ordered = sorted(reports.values(), key=lambda row: row["readback_k1_m2"])
        metrics = {plane: _metrics(ordered, plane) for plane in PLANES}
    return {"schema": "half_wp2_01_holdout_report_v1", "session_id": manifest["session_id"],
            "protocol_version": protocol["protocol_version"], "protocol_sha256": protocol["protocol_sha256"],
            "freeze_sha256": frozen["freeze_sha256"], "validation_inputs_sha256": digest(holdout),
            "data_origin": manifest["data_origin"], "analysis_status": "complete" if complete else "insufficient_evidence",
            "physics_status": "insufficient_evidence", "psf_correction_applied": camera.psf_sigma_mm is not None,
            "physics_status_reason": "Offline draft with partial uncertainty and pending site acceptance criteria",
            "physics_blockers": ["offline_draft", "systematic_uncertainty_incomplete"] +
                                (["image_evidence_unverified"] if unverified_points else []) +
                                ([] if complete else ["holdout_incomplete"]),
            "image_evidence": {"status": "unverified" if unverified_points else "verified",
                               "unverified_point_ids": unverified_points, "same_bunch_confirmed": False},
            "uncertainty_basis": "frame repeatability and entrance covariance only",
            "points": reports, "metrics": metrics}


def _write_new(path, payload):
    serialized = json.dumps(payload, indent=2, sort_keys=True, allow_nan=False) + "\n"
    with Path(path).open("x", encoding="utf-8") as output:
        output.write(serialized)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    fit = commands.add_parser("fit", help="Read calibration evidence and freeze entrance moments")
    evaluate = commands.add_parser("evaluate", help="Verify a freeze and read independent validation evidence")
    for command in (fit, evaluate):
        command.add_argument("protocol", type=Path)
        command.add_argument("manifest", type=Path)
        command.add_argument("--output", required=True, type=Path)
    evaluate.add_argument("--frozen", required=True, type=Path)
    args = parser.parse_args()
    try:
        if args.command == "fit":
            payload = freeze_calibration(args.protocol, args.manifest)
        else:
            payload = evaluate_holdout(args.protocol, args.manifest, args.frozen)
        _write_new(args.output, payload)
    except INPUT_ERRORS as exc:
        parser.exit(1, f"WP2-01: {exc}\n")
    print(args.output)
    return 2 if payload.get("analysis_status") == "insufficient_evidence" else 0


if __name__ == "__main__":
    raise SystemExit(main())
