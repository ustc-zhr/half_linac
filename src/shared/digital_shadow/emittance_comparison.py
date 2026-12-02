"""Compare one archived QT02 what-if prediction with a PRF08 emittance scan."""
from collections import defaultdict
import csv
from datetime import datetime, timezone
from hashlib import sha256
import json
import math
from pathlib import Path
import shutil
import uuid
from zipfile import BadZipFile

import numpy as np

from half_linac.src.shared.beam_diagnostics.image_fit import analyze_raw_beam_image
from half_linac.src.shared.beam_diagnostics.roi import ImageROI
from half_linac.src.shared.beam_diagnostics.windowed_rms import local_window_rms

from .models import timestamp
from .what_if import WHAT_IF_CASES, _finite
from .what_if_archive import (
    COMPARE_KIND, archive_directory, archive_file, copy_prediction, finish_archive, read_object, read_prediction,
)


def _sample_key(row):
    strength = _finite(row["k1"], "Emittance K1")
    sample, attempt = int(row["sample"]), int(row["attempt"])
    if min(sample, attempt) < 1:
        raise ValueError("Frame sample and attempt numbers must be positive")
    return strength, sample, attempt


def _scan_index(csv_path, frame_index):
    with csv_path.open(encoding="utf-8", newline="") as stream:
        times = {}
        for row in csv.DictReader(stream):
            key = _sample_key(row)
            if key in times:
                raise ValueError("Emittance samples must have unique K1, sample and attempt")
            times[key] = row["sample_time"]
            timestamp(times[key])
    frames = {}
    for line in frame_index.read_text(encoding="utf-8").splitlines():
        record = json.loads(line)
        key = _sample_key(record)
        name = record["file"]
        if (key in frames or Path(name).name != name or "\\" in name
                or not name.endswith(".npz")):
            raise ValueError("Invalid or duplicate raw frame index entry")
        frames[key] = name
    if not times:
        raise ValueError("Emittance scan has no timestamped samples")
    return times, frames


def _measure_frame(path, shape, extent, flip_y, roi, used_frames):
    source = np.load(path, allow_pickle=False)
    if isinstance(source, np.ndarray):
        raise ValueError("Expected a raw frame NPZ")
    with source:
        raw = source["raw"]
    fingerprint = sha256(raw.tobytes()).hexdigest()
    if fingerprint in used_frames:
        raise ValueError("Duplicate raw image")
    used_frames.add(fingerprint)
    if (raw.dtype.kind not in "iuf" or raw.shape not in ((shape[1], shape[0]), (shape[0] * shape[1],))
            or not np.isfinite(raw).all()):
        raise ValueError("Frame dimensions or pixels are invalid")
    if raw.max() >= 4095:
        raise ValueError("Frame reaches PRF08 saturation")
    image, fit = analyze_raw_beam_image(raw, pixel_shape=shape, extent=extent, flip_y=flip_y, roi=roi)
    if not fit.valid:
        raise ValueError(fit.message)
    widths = local_window_rms(image, fit)
    return {"raw_array_sha256": fingerprint, "sigma_x_mm": float(widths[0])}


def _measure_scan(source, destination, scan_name):
    meta_path = archive_file(source, "metadata.json")
    meta = read_object(meta_path)
    if tuple(meta.get(field) for field in ("machine_id", "backend", "quad", "flag", "k1_unit", "k1_mode")) != (
        "half", "real", "QT02", "PRF08", "1/m^2", "absolute"
    ):
        raise ValueError("Choose a HALF real QT02 → PRF08 scan with absolute K1 setpoints in m⁻²")
    geometry = meta["image_geometry"]
    shape = tuple(geometry["shape"])
    extent = tuple(_finite(value, "Screen extent") for value in geometry["extent_mm"])
    flip_y = geometry["flip_y"]
    if (len(shape) != 2 or any(type(value) is not int or value < 1 for value in shape)
            or len(extent) != 4 or extent[0] >= extent[1] or extent[2] >= extent[3] or type(flip_y) is not bool):
        raise ValueError("Invalid PRF08 image geometry")
    roi = ImageROI(**meta["roi"]) if meta.get("roi_enabled") else None
    if roi and (roi.x + roi.width > shape[0] or roi.y + roi.height > shape[1]):
        raise ValueError("PRF08 ROI is outside the image")
    if not meta.get("raw_frame_index"):
        raise ValueError("The scan archive has no original frame index")
    csv_path = archive_file(source, meta["beam_sizes_file"])
    index = archive_file(source, meta["raw_frame_index"])
    times, frames = _scan_index(csv_path, index)
    for item, path in ((meta_path, "metadata.json"), (csv_path, meta["beam_sizes_file"]), (index, meta["raw_frame_index"])):
        target = archive_file(destination, path)
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(item, target)

    grouped = defaultdict(list)
    unpaired_frames = []
    used_frames = set()
    copied = set()
    for key in sorted(times.keys() | frames.keys()):
        strength, sample, attempt = key
        filename = frames.get(key)
        row = {"sample": sample, "attempt": attempt, "sample_time": times.get(key), "file": filename}
        try:
            if not filename:
                raise ValueError("No original frame indexed for this sample")
            relative = (Path(meta["raw_frame_index"]).parent / filename).as_posix()
            original = archive_file(source, relative)
            frame_path = archive_file(destination, relative)
            if relative not in copied:
                shutil.copyfile(original, frame_path)
                copied.add(relative)
            if key not in times:
                raise ValueError("Frame has no matching timestamped scan sample")
            row.update(_measure_frame(frame_path, shape, extent, flip_y, roi, used_frames), status="valid")
        except (OSError, ValueError, KeyError, EOFError, BadZipFile, np.linalg.LinAlgError) as error:
            row.update(status="rejected", reason=str(error))
        if key in times:
            grouped[strength].append(row)
        else:
            unpaired_frames.append({**row, "k1_m2": strength})

    points = []
    for strength, samples in grouped.items():
        widths = [row["sigma_x_mm"] for row in samples if row["status"] == "valid"]
        usable = len(widths) >= 2
        points.append({"k1_m2": strength, "valid_frames": len(widths), "frames": samples,
                       "mean_mm": float(np.mean(widths)) if usable else None,
                       "sem_mm": float(np.std(widths, ddof=1) / math.sqrt(len(widths))) if usable else None})
    step = None
    if meta.get("scan_strategy") == "grid":
        steps = meta.get("k1_steps")
        if type(steps) is int and steps > 1:
            start = _finite(meta["k1_from"], "Grid start K1")
            end = _finite(meta["k1_end"], "Grid end K1")
            step = abs(end - start) / (steps - 1) or None
    energy = meta.get("energy_mev")
    return {"scan": scan_name, "machine_id": meta["machine_id"], "source": "Emittance real",
            "quad": meta["quad"], "curve_axis": "x", "screen": meta["flag"],
            "energy_setting_mev": _finite(energy, "Scan energy setting") if energy is not None else None,
            "started_at": min(times.values(), key=timestamp), "finished_at": max(times.values(), key=timestamp),
            "image_geometry": geometry, "roi": meta["roi"] if roi else None,
            "method": "4σ window RMS, signed residuals after local planar background",
            "strength_basis": "Archived scan setpoint K1; K1_total = K1 analysis assumption",
            "k1_step_m2": step, "frame_count": len(copied), "sample_count": len(times),
            "valid_frames": sum(point["valid_frames"] for point in points), "points": points,
            "unpaired_frames": unpaired_frames}


def _pair(strength, points, step):
    nearest = sorted(points, key=lambda point: abs(point["k1_m2"] - strength))
    point = nearest[0]
    distance = abs(point["k1_m2"] - strength)
    if distance <= 1e-9:
        status = "exact"
    elif not points[0]["k1_m2"] <= strength <= points[-1]["k1_m2"]:
        return {"status": "unmatched", "reason": "Prediction K1 is outside the recorded scan"}
    else:
        if len(nearest) < 2 or math.isclose(
            abs(nearest[1]["k1_m2"] - strength), distance, rel_tol=0, abs_tol=1e-9
        ):
            return {"status": "unmatched", "reason": "No unique nearest measured K1"}
        if step is None:
            step = min(b["k1_m2"] - a["k1_m2"] for a, b in zip(points, points[1:]))
        if distance > step / 2 + 1e-9:
            return {"status": "unmatched", "reason": "Closest point is farther than half a scan step"}
        status = "approximate"
    return {"status": status, "measured_k1_m2": point["k1_m2"], "measured_sigma_x_mm": point["mean_mm"],
            "measured_sem_mm": point["sem_mm"], "valid_frames": point["valid_frames"],
            "reason": "Fewer than two valid raw frames" if point["mean_mm"] is None else ""}


def compare_endpoints(original, points, step=None):
    cases = {}
    for role in WHAT_IF_CASES:
        prediction = original["cases"][role]
        cases[role] = {**_pair(prediction["k1_m2"], points, step), "predicted_k1_m2": prediction["k1_m2"],
                       "predicted_sigma_x_mm": prediction["sigma_x_mm"]}
    current, candidate = (cases[role] for role in WHAT_IF_CASES)
    predicted_delta = original["delta_sigma_x_um"] / 1000
    measured_delta = measured_sem = None
    reason = ""
    if all(case.get("measured_sigma_x_mm") is not None for case in cases.values()):
        if current["measured_k1_m2"] == candidate["measured_k1_m2"] and current["predicted_k1_m2"] != candidate["predicted_k1_m2"]:
            reason = "Both predictions map to the same measured setting"
        else:
            measured_delta = candidate["measured_sigma_x_mm"] - current["measured_sigma_x_mm"]
            measured_sem = math.hypot(current["measured_sem_mm"], candidate["measured_sem_mm"])
    else:
        reason = "Both endpoints need paired raw-frame measurements"

    direction = "unavailable"
    if measured_delta is not None:
        direction = ("unresolved" if abs(measured_delta) <= measured_sem or predicted_delta == 0 else
                     "same" if measured_delta * predicted_delta > 0 else "opposite")
    return {"cases": cases, "direction": direction, "reason": reason,
            "predicted_delta_mm": predicted_delta, "measured_delta_mm": measured_delta,
            "measured_delta_sem_mm": measured_sem}


def compare_emittance(prediction, scan, output_root):
    with archive_directory(prediction) as predicted, archive_directory(scan) as measured:
        run, manifest, request, original, job = read_prediction(predicted)
        directory = Path(output_root).resolve() / f"shadow_{uuid.uuid4().hex}"
        directory.mkdir(parents=True, exist_ok=False)
        saved = copy_prediction(run, directory / "prediction", manifest, request, job)
        scan_path = Path(scan).expanduser()
        scan_name = scan_path.stem if scan_path.is_file() else measured.name
        measurement = _measure_scan(measured, directory / "measurement", scan_name)
        order = "unverified"
        if saved["finished_at"]:
            order = ("before_scan" if timestamp(saved["finished_at"]) < timestamp(measurement["started_at"])
                     else "not_before_scan")
        return finish_archive(directory, COMPARE_KIND, {
            "prediction": saved, "measurement": measurement, "prediction_order": order,
            "compared_at": datetime.now(timezone.utc).isoformat(),
            **compare_endpoints(original, measurement["points"], measurement["k1_step_m2"]),
        })
