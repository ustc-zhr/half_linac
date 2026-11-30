"""Read and measure archived WP2-01 working points."""

from dataclasses import dataclass
from datetime import datetime
import math
from pathlib import Path

import numpy as np

from scripts.check_wp2_01_contract import load_json
from half_linac.src.shared.beam_diagnostics.background_store import subtract_background
from half_linac.src.shared.beam_diagnostics.image_fit import fit_beam_image, reshape_beam_image
from half_linac.src.shared.beam_diagnostics.roi import ImageROI, crop_image
from half_linac.src.shared.digital_shadow.image_store import array_digest, load_array
from half_linac.src.shared.digital_shadow.session import digest, file_digest
from half_linac.src.shared.machine_profile.loader import load_profile
from half_linac.src.shared.machine_profile.resolver import resolve_channel


PLANES = ("x", "y")
STRENGTH_UNITS = {"1/m^2", "m^-2", "1/m²", "m⁻²"}
IMAGE_POLICY = {"min_roi_signal_fraction": 0.999, "max_edge_signal_fraction": 0.001,
                "min_sigma_pixels": 2.0}


class ArtifactError(ValueError):
    """Evidence bytes disagree with the archive reference."""


def require(condition, message):
    if not condition:
        raise ValueError(message)


def number(value):
    require(type(value) in (int, float) and math.isfinite(value), "Expected a finite number")
    return float(value)


def timestamp(value):
    require(isinstance(value, str), "Timestamp is missing")
    parsed = datetime.fromisoformat(value)
    require(parsed.utcoffset() is not None, "Timestamp needs a time zone")
    return parsed.timestamp()


def archive_path(root, relative):
    path = (root / relative).resolve()
    require(not Path(relative).is_absolute() and path.is_relative_to(root),
            f"Artifact is outside the session: {relative}")
    return path


def verified_path(root, reference):
    require(isinstance(reference, dict), "Missing artifact reference")
    path = archive_path(root, reference["path"])
    if not path.is_file() or file_digest(path) != reference["sha256"]:
        raise ArtifactError(f"Artifact missing or SHA-256 mismatch: {reference['path']}")
    return path


def _array(root, reference):
    return load_array(verified_path(root, reference))


@dataclass(frozen=True)
class Camera:
    shape: tuple[int, int]
    roi: ImageROI
    pixel_width_mm: float
    flip_y: bool
    saturation: float
    dark_frame: np.ndarray
    dark_array_sha256: str
    bad_pixels: np.ndarray | None
    psf_sigma_mm: dict | None


def load_camera(root, reference):
    camera = load_json(verified_path(root, reference))
    require((camera["schema"], camera["screen"], camera["algorithm"]) ==
            ("half_wp2_01_camera_v1", "PRF06", "projection_rms_v1"), "Unexpected camera evidence version")
    geometry = camera["geometry"]
    shape = tuple(geometry["shape"])
    require(len(shape) == 2 and all(type(n) is int and n >= 2 for n in shape), "Invalid camera shape")
    width, height = shape
    roi = ImageROI(**geometry["roi"])
    require(min(roi.width, roi.height) >= 2 and roi.x + roi.width <= width and roi.y + roi.height <= height,
            "Frozen ROI does not fit the image")
    pixel_width = number(geometry["pixel_width_mm"])
    saturation = number(camera["saturation_level"])
    require(pixel_width > 0 and saturation > 0 and type(geometry["flip_y"]) is bool,
            "Invalid camera scale, saturation or orientation")
    dark_raw = _array(root, camera["dark_frame"])
    dark = dark_raw.astype(float)
    require(dark.shape == (height, width) and np.isfinite(dark).all(), "Invalid dark frame")
    bad = None
    if camera.get("bad_pixel_mask") is not None:
        bad = _array(root, camera["bad_pixel_mask"])
        require(bad.shape == dark.shape and np.isin(bad, (0, 1)).all(), "Invalid bad-pixel mask")
        bad = bad.astype(bool)
    psf = camera.get("psf_sigma_mm")
    if psf is not None:
        psf = {plane: number(psf[plane]) for plane in PLANES}
        require(min(psf.values()) >= 0, "PSF widths must be nonnegative")
    return Camera(shape, roi, pixel_width, geometry["flip_y"], saturation, dark, array_digest(dark_raw), bad, psf)


def _edge_fraction(weights):
    edge = weights[0].sum() + weights[-1].sum() + weights[1:-1, 0].sum() + weights[1:-1, -1].sum()
    return float(edge / weights.sum())


def measure_frame(root, frame, camera):
    raw = _array(root, frame["raw_image"])
    width, height = camera.shape
    require(raw.shape in ((height, width), (width * height,)), "Raw frame disagrees with camera shape")
    image = reshape_beam_image(raw, camera.shape)
    require(np.isfinite(image).all() and image.max() < camera.saturation, "Nonfinite or saturated raw pixels")
    negative_fraction = float(np.mean(image < camera.dark_frame))
    weights = subtract_background(image, camera.dark_frame)
    if camera.bad_pixels is not None:
        weights[camera.bad_pixels] = 0
    if camera.flip_y:
        weights = np.flipud(weights)
    cut, _, _ = crop_image(weights, camera.roi, clamp=False)
    total, selected = float(weights.sum()), float(cut.sum())
    require(math.isfinite(total) and selected > 0, "No positive signal in the frozen ROI")
    roi_fraction = selected / total
    frame_edge, roi_edge = _edge_fraction(weights), _edge_fraction(cut)
    require(roi_fraction >= IMAGE_POLICY["min_roi_signal_fraction"] and
            max(frame_edge, roi_edge) <= IMAGE_POLICY["max_edge_signal_fraction"], "Image signal is clipped")
    pixel = camera.pixel_width_mm
    # The shared fitter uses open window bounds. Half-pixel margins retain all ROI pixels.
    xmax, ymax = (cut.shape[1] - 1) * pixel, (cut.shape[0] - 1) * pixel
    result = fit_beam_image(cut, extent=(0, xmax, 0, ymax), xlim=(-pixel / 2, xmax + pixel / 2),
                            ylim=(-pixel / 2, ymax + pixel / 2), method="RMS moments")
    require(result.valid, "Invalid image projection RMS")
    image_rms = dict(zip(PLANES, (result.sigx_mm, result.sigy_mm)))
    require(min(image_rms.values()) >= IMAGE_POLICY["min_sigma_pixels"] * pixel, "Image RMS is underresolved")
    widths = image_rms.copy()
    if camera.psf_sigma_mm is not None:
        for plane in PLANES:
            variance = image_rms[plane] ** 2 - camera.psf_sigma_mm[plane] ** 2
            require(variance > 0, f"Image RMS does not resolve the {plane} PSF")
            widths[plane] = math.sqrt(variance)
    return {"image_rms_mm": image_rms, "analysis_rms_mm": widths, "raw_array_sha256": array_digest(raw),
            "roi_signal_fraction": roi_fraction,
            "frame_edge_signal_fraction": frame_edge, "roi_edge_signal_fraction": roi_edge,
            "dark_subtracted_negative_pixel_fraction": negative_fraction}


def _run_artifact(root, run_dir, run, filename):
    return load_json(verified_path(root, {"path": (run_dir / filename).relative_to(root).as_posix(),
                                         "sha256": run["artifacts"][filename]}))


def _usable_scalar(machine, key, pv_name, units):
    entries = [entry for entry in machine["entries"] if entry["key"] == key]
    require(len(entries) == 1, f"Missing or duplicate archived {key}")
    entry = entries[0]
    require(entry["pv_name"] == pv_name and entry["quality"] == "ok" and entry["native_count"] == 1 and
            entry["alarm_status"] == entry["alarm_severity"] == 0 and entry["unit"].strip() in units,
            f"Unusable archived {key}")
    return entry


def verify_real_image(root, frame, measurement, camera, working_point, protocol):
    """Check native Real capture provenance, raw pixels and archived working-point pairing."""
    reference = frame.get("capture_manifest")
    require(reference is not None, "Missing Real image capture manifest")
    manifest_path = verified_path(root, reference)
    run = load_json(manifest_path)
    require(run.get("schema") == "digital_shadow_run_v1" and run.get("reader_kind") == "live" and
            run.get("synthetic") is False and run.get("status") in {"complete", "partial"},
            "Image capture did not use native Real acquisition")
    require(working_point["native_real_capture"], "Model working point lacks native Real capture provenance")
    machine, index, capture = (_run_artifact(root, manifest_path.parent, run, filename)
                               for filename in ("machine_snapshot.json", "image_index.json", "real_capture_evidence.json"))
    snapshot_id, snapshot_hash = machine["snapshot_id"], digest(machine)
    require(machine["schema_version"] == "1" and machine["machine"]["id"] == "half" and
            machine["machine"]["control_backend"] == "real" and snapshot_id.startswith("real_capture_") and
            machine["capture"]["status"] in {"complete", "partial"} and
            index["schema"] == "digital_shadow_images_v1" and index["machine"] == "half" and index["backend"] == "real" and
            capture["schema"] == "digital_shadow_real_capture_v1" and capture["reader_kind"] == "live" and
            run["snapshot_id"] == index["snapshot_id"] == snapshot_id and
            run["snapshot_hash"] == index["snapshot_hash"] == capture["snapshot_hash"] == snapshot_hash,
            "Archived image index and native Real readbacks do not bind the same snapshot")
    profile = load_profile("half")
    screen = protocol["observable"]["screen"]
    frames = [row for row in index["frames"] if row["screen"] == screen]
    require(len(frames) == 1, f"Expected one original {screen} frame in its image index")
    archived = frames[0]
    require(archived["pv_name"] == resolve_channel(profile, screen, "image", "real") and
            archived["quality"] == "ok" and archived["alarm_status"] == archived["alarm_severity"] == 0 and
            archived["reader_kind"] == "live" and archived["synthetic"] is False,
            "Archived image provenance or quality is unusable")
    require(archived["object"]["file_sha256"] == frame["raw_image"]["sha256"] and
            archived["object"]["sha256"] == measurement["raw_array_sha256"] and
            archived["returned_count"] == math.prod(camera.shape), "Archived raw pixels differ from the analyzed frame")
    geometry = archived["geometry"]
    width, height = camera.shape
    roi = geometry.get("default_roi", {"x": 0, "y": 0, "width": width, "height": height})
    require(tuple(geometry["shape"]) == camera.shape and geometry["flip_y"] is camera.flip_y and
            number(geometry["pixel_width_mm"]) == camera.pixel_width_mm and roi == camera.roi.as_dict() and
            archived.get("background", {}).get("object", {}).get("sha256") == camera.dark_array_sha256,
            "Archived geometry, ROI or dark frame differs from the frozen camera inputs")

    thresholds = protocol["confirmations"]["site_thresholds"] or {}
    window = number(thresholds.get("max_image_state_offset_s")) if "max_image_state_offset_s" in thresholds else None
    tolerance = number(thresholds.get("qt02_readback_tolerance_m2")) if "qt02_readback_tolerance_m2" in thresholds else None
    require(window is not None and 0 < window <= 5 and tolerance is not None and tolerance >= 0,
            "Protocol has no valid frozen image timing and QT02 readback tolerances")
    start, finish = (timestamp(machine["capture"][key]) for key in ("started_at", "finished_at"))
    source, received = timestamp(frame["source_at"]), timestamp(frame["received_at"])
    require(abs(number(archived["source_timestamp"]) - source) <= 1e-6 and
            timestamp(archived["received_at"]) == received and start <= received <= finish,
            "Image source or receipt time differs from the bound capture")
    k1_key, exposure_key = "QT02/K1_total", f"{screen}/exposure_time"
    require({k1_key, exposure_key}.issubset(capture["captured_keys"]), "Missing original image-state readbacks")
    k1 = _usable_scalar(machine, k1_key, resolve_channel(profile, "QT02", "K1_total", "real"), STRENGTH_UNITS)
    exposure = _usable_scalar(machine, exposure_key, resolve_channel(profile, screen, "exposure_time", "real"), {"s"})
    for entry in (k1, exposure):
        state_source, state_received = number(entry["source_timestamp"]), timestamp(entry["received_at"])
        require(start <= state_received <= finish and state_source <= state_received and abs(source - state_source) <= window,
                f"{entry['key']} is outside the frozen image pairing window")
    require(abs(number(k1["value"]) - working_point["readback_k1_m2"]) <= tolerance and
            number(exposure["value"]) == frame["exposure_s"], "Archived QT02 strength or exposure disagrees with the sample")
    return {"status": "verified", "capture_manifest_sha256": reference["sha256"], "snapshot_id": snapshot_id,
            "same_bunch_confirmed": False}


def load_working_point(root, sample, protocol):
    refs = {name: sample[name] for name in ("machine_snapshot", "model_snapshot", "model_result")}
    paths = {name: verified_path(root, ref) for name, ref in refs.items()}
    run_dir = paths["model_result"].parent
    require(all(path.parent == run_dir for path in paths.values()), "Model and machine artifacts must share a run")
    run = load_json(archive_path(root, (run_dir / "manifest.json").relative_to(root)))
    require(run["schema"] == "digital_shadow_run_v1" and run["status"] in {"complete", "partial"},
            "Expected a saved Digital Shadow optics run")
    for name, path in paths.items():
        require(run["artifacts"].get(path.name) == refs[name]["sha256"], f"Run does not bind {path.name}")
    request = _run_artifact(root, run_dir, run, "request.json")
    boundary = protocol["model"]
    require(request["schema"] == "digital_shadow_request_v1" and
            request["model_line"].upper() == boundary["line"] and
            request["reference_element"] == boundary["reference_element"] and
            request["reference_edge"] == boundary["reference_edge"], "Model request differs from the WP2-01 boundary")
    energy = number(request["beam"]["energy_mev"])
    require(energy > 0, "Saved model kinetic energy must be positive")

    machine, model, result = (load_json(paths[key]) for key in refs)
    machine_hash, snapshot_id = digest(machine), machine["snapshot_id"]
    metadata = model["extra_metadata"]
    require(run["snapshot_id"] == metadata["machine_snapshot_id"] == snapshot_id and
            run["snapshot_hash"] == metadata["machine_snapshot_hash"] == machine_hash,
            "Model run does not bind this machine snapshot")
    require(result["run_id"] == run["run_id"] and result["input_hash"] == run["input_hash"],
            "Result belongs to another Digital Shadow run")
    require(machine["schema_version"] == model["schema_version"] == "1" and
            machine["machine"]["id"] == model["machine_id"] == "half" and
            machine["machine"]["control_backend"] == model["control_backend"] == "real" and
            machine["capture"]["status"] in {"complete", "partial"},
            "Expected a saved HALF Real working point")
    entries = [entry for entry in machine["entries"] if entry["key"] == "QT02/K1_total"]
    fields = [field for field in model["fields"] if (field["element_id"], field["field_name"]) == ("QT02", "K1")]
    require(len(entries) == len(fields) == 1, "Missing or duplicate QT02 strength evidence")
    entry, field = entries[0], fields[0]
    k1, target_k1 = number(sample["readback_k1_m2"]), number(sample["target_k1_m2"])
    require(entry["quality"] == "ok" and entry["alarm_severity"] == entry["alarm_status"] == 0 and
            entry["native_count"] == 1 and entry["unit"].strip() in STRENGTH_UNITS and
            field["source_pv"] == entry["pv_name"] and field["model_unit"] == "1/m^2" and
            field["conversion"]["type"] == "direct" and field["status"] == "ok" and
            number(entry["value"]) == number(field["source_value"]) == number(field["value"]) == k1,
            "QT02 K1_total does not match the usable model readback")
    source = number(entry["source_timestamp"])
    require(source <= timestamp(machine["capture"]["finished_at"]), "QT02 source time is later than its snapshot")
    target = boundary["target_element"]
    matrix = np.asarray(result["transfer_matrices"][target], dtype=float)
    require(matrix.shape == (6, 6) and np.isfinite(matrix).all(), "Saved transport must be a finite 6x6 matrix")
    for keep, drop in (((0, 1), (2, 3, 4, 5)), ((2, 3), (0, 1, 4, 5))):
        require(np.all(np.abs(matrix[np.ix_(keep, drop)]) <= 1e-10), "Saved transport is coupled or dispersive")
    return {"target_k1_m2": target_k1, "readback_k1_m2": k1, "energy_mev": energy,
            "snapshot_id": snapshot_id, "snapshot_source_timestamp": source,
            "result_input_hash": result["input_hash"], "projections": {"x": matrix[0, :2], "y": matrix[2, 2:4]},
            "native_real_capture": (run.get("reader_kind") == "live" and run.get("synthetic") is False and
                                    metadata.get("synthetic") is False and snapshot_id.startswith("real_capture_"))}
