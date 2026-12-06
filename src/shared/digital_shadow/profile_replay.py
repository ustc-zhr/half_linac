"""Replay camera profiles against saved WATCH particles, with no solver or PV access."""
from dataclasses import replace
from datetime import datetime, timezone
from pathlib import Path
import shutil
from tempfile import TemporaryDirectory
from uuid import uuid4

import numpy as np

from half_linac.src.shared.beam_diagnostics.background_store import subtract_background
from half_linac.src.shared.beam_diagnostics.image_fit import assess_projection_quality, fit_gaussian_projection
from half_linac.src.shared.machine_profile.loader import load_model_context
from half_linac.src.shared.machine_profile.models import ControlBackendConfig
from half_linac.src.shared.machine_state import load_snapshot
from half_linac.src.shared.runtime_state import write_runtime_state
from half_linac.src.shared.tracking.archive import relocated_images
from half_linac.src.shared.tracking.results import columns

from .image_capture import verify_image_bundle
from .image_store import ImageStore
from .models import timestamp
from .profile_images import SCHEMA as IMPORT_SCHEMA, camera_grid
from .session import digest, file_digest
from .what_if_archive import archive_file, read_object, resolve_job_run

COMMAND = "replay-profiles"
KIND = "screen_profile_comparison"


def _run(source):
    root = Path(source).resolve()
    if (root / "run-package.json").is_file():
        package = read_object(root / "run-package.json")
        if package.get("schema") != "beam_run_package_v1":
            raise ValueError("Unsupported run package")
        root = archive_file(root, package["entry"])
    job = root / "job.json"
    return resolve_job_run(root, read_object(job) if job.is_file() else None)


def _checked(root, manifest, name):
    path = archive_file(root, name)
    expected = manifest["artifacts"].get(name)
    if not expected or file_digest(path) != expected:
        raise ValueError(f"Missing checksum or changed artifact: {name}")
    return path


def _particle_source(root):
    manifest = read_object(root / "manifest.json")
    if manifest.get("status") not in {"complete", "partial"}:
        raise ValueError("Choose a completed particle run")
    if manifest.get("schema") == "vm_tracking_run_v1":
        # Both VM runners archive the evaluated lattice and their raw WATCH outputs.
        states = [name for name in manifest["artifacts"] if Path(name).name == "evaluated_state.json"]
        if len(states) != 1:
            raise ValueError("VM run has no unique evaluated tracking state")
        state_name = states[0]
        base = Path(state_name).parent
        base = base.parent if base.name == "inputs" else base
        rootname = "one"
    elif manifest.get("schema") == "digital_shadow_run_v1" and manifest.get("kind") == "particle_model":
        if manifest.get("scope") == "coupled":
            stage = _checked(root, manifest, "downstream/manifest.json")
            return _particle_source(stage.parent)
        base, state_name, rootname = Path("."), "inputs/evaluated_state.json", "tracking"
    else:
        raise ValueError("Choose a VM or DT particle run with archived WATCH files")
    return root, manifest, _checked(root, manifest, state_name), base / "elegant", rootname


def _watch_path(root, manifest, state, work, rootname, screen, refreshed):
    if state["usedline"].count(screen) != 1:
        raise ValueError("Screen does not occur exactly once in the tracked line")
    element = state["lattice"][screen]
    if (element["TYPE"].upper() != "WATCH" or float(element.get("DISABLE", 0))
            or str(element.get("MODE", "coordinate")).strip('"').lower() not in {"coord", "coordinate", "coordinates"}):
        raise ValueError("Screen has no enabled coordinate WATCH")
    filename = str(element.get("FILENAME", f"{screen}.out")).strip('"').replace("%s", rootname)
    relative = (work / filename).as_posix()
    if refreshed is not None and relative not in refreshed:
        raise ValueError("WATCH was not refreshed by this VM run")
    return relative, _checked(root, manifest, relative)


def _profile(axis, counts):
    fit = fit_gaussian_projection(axis, counts)
    series = fit.normalized_projection
    if series is None:
        series = np.zeros_like(counts)
    row = {"relative_signal": series.tolist(), "sigma_mm": None}
    if not fit.valid or not np.all(np.isfinite(fit.fitted_projection)):
        return {**row, "status": "fit_failed", "detail": fit.error or "Nonfinite fitted projection"}
    quality = assess_projection_quality(fit)
    return {**row, "status": quality["status"], "quality": quality,
            "sigma_mm": fit.sigma_abs, "center_mm": fit.center, "amplitude_relative": fit.amplitude,
            "offset_relative": fit.offset, "fit_relative": fit.fitted_projection.tolist()}


def camera_profiles(x, y, raw, geometry, background=None):
    """Both sides use the recorded pixel spacing and the same oriented ROI."""
    (w, h), pixel, signs, zero, roi = camera_grid(geometry)
    i, j, nx, ny = (roi[k] for k in ("x", "y", "width", "height"))
    image = np.asarray(raw, dtype=float).reshape(h, w)
    if not np.all(np.isfinite(image)):
        raise ValueError("Nonfinite archived pixels")
    area = np.s_[j:j+ny, i:i+nx]
    oriented_raw = np.flipud(image) if geometry.get("flip_y") else image
    if background is not None:
        image = subtract_background(image, background)
    if geometry.get("flip_y"):
        image = np.flipud(image)
    edges = [(np.arange(n + 1) - n / 2) * pixel for n in (w, h)]
    counts = np.histogram2d(x * signs[0] + zero[0], y * signs[1] + zero[1], bins=edges)[0].T
    result = {"geometry": geometry, "roi": roi, "background_subtracted": background is not None,
              "raw_roi_peak": float(oriented_raw[area].max()),
              "particles_in_frame_fraction": float(counts.sum() / len(x)),
              "particles_in_roi_fraction": float(counts[area].sum() / len(x)), "planes": {}}
    axes = [(edge[:-1] + edge[1:]) * .5 for edge in edges]
    for plane, axis, dimension, selected, positions in (
        ("x", axes[0], 0, slice(i, i+nx), x), ("y", axes[1], 1, slice(j, j+ny), y),
    ):
        coord = axis[selected]
        result["planes"][plane] = {
            "position_mm": coord.tolist(), "particle_rms_mm": float(positions.std()),
            "model": _profile(coord, counts[area].sum(axis=dimension)),
            "observed": _profile(coord, image[area].sum(axis=dimension)),
        }
    return result


def _pairing(model_root, model_manifest, image_root, image_manifest, snapshot, bundle):
    if (bundle.get("source") == "synthetic" or snapshot.snapshot_id.startswith("synthetic_")
            or snapshot.consistency == "synthetic" or any(row.get("synthetic") for row in bundle["frames"])):
        return "synthetic"
    if model_manifest.get("artifacts", {}).get("machine_snapshot.json"):
        model_snapshot = _checked(model_root, model_manifest, "machine_snapshot.json")
        if load_snapshot(model_snapshot) == snapshot:
            return "snapshot_matched"
    if snapshot.backend == "vm" and model_manifest.get("schema") == "vm_tracking_run_v1":
        if "vm_capture_evidence.json" in image_manifest["artifacts"] and "result.json" in model_manifest["artifacts"]:
            evidence = read_object(_checked(image_root, image_manifest, "vm_capture_evidence.json"))
            recorded = read_object(_checked(model_root, model_manifest, "result.json"))
            if (evidence.get("schema") == "digital_shadow_vm_capture_v1"
                    and evidence.get("snapshot_hash") == bundle["snapshot_hash"]
                    and evidence.get("vm_result_hash") == digest(recorded)
                    and evidence["status"].get("publication", {}).get("screens") is True):
                return "vm_calculation_matched"
    return "unpaired"


def _real_model_matched(pairing, snapshot, bundle, parent, downstream):
    return (pairing == "snapshot_matched" and bundle.get("source") == "real" and snapshot.backend == "real"
            and snapshot.capture_status == "complete" and parent.get("scope") == "coupled"
            and all(m.get("capture_source") == "real" and m.get("snapshot_hash") == bundle["snapshot_hash"]
                    for m in (parent, downstream)))


def _record_sigma_differences(row, frame, snapshot, *, matched, pairing):
    calibration = frame.get("calibration", {})
    issues = []
    if not matched:
        issues.append("Synthetic archive" if pairing == "synthetic" else "Matching real full-line capture required")
    start, end = map(timestamp, (snapshot.capture_started_at, snapshot.capture_finished_at))
    if not start <= frame["source_timestamp"] <= end:
        issues.append("Frame outside the snapshot capture window")
    if not calibration.get("registration_source") or "model_zero_mm" not in frame["geometry"]:
        issues.append("Camera-to-model origin and direction are unverified")
    level = calibration.get("saturation_level")
    if level is None:
        issues.append("Camera saturation level unknown")
    elif row["raw_roi_peak"] >= level:
        issues.append("Saturated camera pixels in ROI")
    if row["particles_in_roi_fraction"] < .999:
        issues.append("ROI excludes more than 0.1% of modeled particles")
    for data in row["planes"].values():
        notes = issues.copy()
        for key, label in (("model", "Model"), ("observed", "Image")):
            fit = data[key]
            if not fit.get("quality", {}).get("usable"):
                notes.append(f"{label} fit: {fit['status'].replace('_', ' ')}")
        data["sigma_difference_mm"] = None if notes else data["observed"]["sigma_mm"] - data["model"]["sigma_mm"]
        data["comparison_notes"] = notes


def replay_profiles(particle_run, image_run, output_root):
    particle_root, image_root = _run(particle_run), _run(image_run)
    model_root, particle_manifest, state_path, work, rootname = _particle_source(particle_root)
    image_manifest = read_object(image_root / "manifest.json")
    image_snapshot = _checked(image_root, image_manifest, "machine_snapshot.json")
    index = _checked(image_root, image_manifest, "image_index.json")
    bundle = relocated_images(image_root, read_object(index))
    snapshot = load_snapshot(image_snapshot)
    context = replace(load_model_context(snapshot.machine_id), control_backend=ControlBackendConfig(snapshot.backend))
    verify_image_bundle(context, snapshot, bundle)
    store = ImageStore(bundle["store_root"], bundle["summary"]["limit_bytes"])
    state = read_object(state_path)
    refreshed = None
    if particle_manifest.get("route") == "legacy-elegant":
        locations = _checked(model_root, particle_manifest, "file-locations.json")
        refreshed = set(read_object(locations)["refreshed"])
    pairing = _pairing(model_root, particle_manifest, image_root, image_manifest, snapshot, bundle)
    imported = bundle.get("import_schema") == IMPORT_SCHEMA
    parent_manifest = particle_manifest if model_root == particle_root else read_object(particle_root / "manifest.json")
    matched = _real_model_matched(pairing, snapshot, bundle, parent_manifest, particle_manifest) if imported else False
    output = Path(output_root).resolve()
    output.mkdir(parents=True, exist_ok=True)
    run_id = f"shadow_{uuid4().hex}"
    with TemporaryDirectory(dir=output, prefix=".profiles-") as temporary:
        run = Path(temporary)
        inputs = run / "inputs"
        inputs.mkdir()
        shutil.copyfile(state_path, inputs / "evaluated_state.json")
        shutil.copyfile(image_snapshot, run / "machine_snapshot.json")
        write_runtime_state(run / "image_index.json", bundle)
        for source, filename in ((model_root, "particle-manifest.json"), (image_root, "image-manifest.json")):
            shutil.copyfile(source / "manifest.json", inputs / filename)
        if model_root != particle_root:
            shutil.copyfile(particle_root / "manifest.json", inputs / "coupled-manifest.json")
        for source, manifest, name, filename in (
            (image_root, image_manifest, "vm_capture_evidence.json", "vm_capture_evidence.json"),
            (image_root, image_manifest, "real_capture_evidence.json", "real_capture_evidence.json"),
            (image_root, image_manifest, "profile-import.json", "profile-import.json"),
            (model_root, particle_manifest, "machine_snapshot.json", "model-snapshot.json"),
        ):
            if name in manifest["artifacts"]:
                shutil.copyfile(_checked(source, manifest, name), inputs / filename)
        if pairing == "vm_calculation_matched":
            shutil.copyfile(_checked(model_root, particle_manifest, "result.json"), inputs / "vm-result.json")
        if refreshed is not None:
            shutil.copyfile(locations, inputs / "file-locations.json")
        screens = []
        for frame in bundle["frames"]:
            screen = frame["screen"]
            copy = inputs / f"{len(screens):03d}-watch.sdds"
            row = {"screen": screen, "status": "unavailable", "source_timestamp": frame.get("source_timestamp"),
                   "image_sha256": (frame.get("object") or {}).get("sha256")}
            try:
                from_file = imported and frame.get("reader_kind") == "file_import"
                if (frame.get("quality") != "ok" or not frame.get("object")
                        or (not from_file and frame.get("alarm_severity") != 0)):
                    raise ValueError(frame.get("detail") or "Unusable archived image")
                source_time = float(frame["source_timestamp"])
                if not np.isfinite(source_time):
                    raise ValueError("Image source time is invalid")
                if not from_file:
                    started, finished = map(timestamp, (snapshot.capture_started_at, snapshot.capture_finished_at))
                    if source_time > finished or not started <= timestamp(frame["received_at"]) <= finished:
                        raise ValueError("Image timing is outside the bound capture")
                name, source = _watch_path(model_root, particle_manifest, state, work, rootname, screen, refreshed)
                shutil.copyfile(source, copy)
                sha = file_digest(copy)
                if sha != particle_manifest["artifacts"][name]:
                    raise ValueError("WATCH changed during replay")
                raw = store.get(frame["object"])
                bg = (frame.get("background") or {}).get("object")
                background = store.get(bg) if bg else None
                x, y = columns(copy, ("x", "y"))
                row.update(camera_profiles(x * 1000, y * 1000, raw, frame["geometry"], background))
                if from_file:
                    _record_sigma_differences(row, frame, snapshot, matched=matched, pairing=pairing)
                usable = all(fit.get("quality", {}).get("usable") for plane in row["planes"].values()
                             for fit in (plane["model"], plane["observed"]))
                row.update(status="fitted" if usable else "limited", watch_file=copy.relative_to(run).as_posix(),
                           watch_sha256=sha, background_sha256=bg["sha256"] if bg else None)
            except (ValueError, TypeError, KeyError, OSError, RuntimeError) as error:
                copy.unlink(missing_ok=True)
                row = {**row, "status": "unavailable", "detail": str(error)}
                row.pop("planes", None)
            screens.append(row)
        descriptor = {
            "model_run": particle_root.name, "image_run": image_root.name,
            "image_snapshot_id": snapshot.snapshot_id, "image_backend": snapshot.backend,
            "model_snapshot_id": particle_manifest.get("snapshot_id"),
            "pairing": pairing, "width_definition": "camera_roi_gaussian_sigma",
            "processing": "Camera-centered grid with saved model registration when available, shared pixel grid and ROI, "
                          "optional saved background for the image, Gaussian plus constant for both projections",
            "implementation": {name: file_digest(Path(__file__).resolve().parents[1] / name) for name in (
                "digital_shadow/profile_replay.py", "digital_shadow/profile_images.py", "beam_diagnostics/image_fit.py",
                "beam_diagnostics/background_store.py")},
        }
        inputs_hash = digest({"descriptor": descriptor, "files": {
            path.relative_to(run).as_posix(): file_digest(path) for path in run.rglob("*")
            if path.is_file() and not path.name.endswith(".lock")}})
        status = "complete" if screens and all(r["status"] == "fitted" for r in screens) else "partial"
        result = dict(kind=KIND, run_id=run_id, status=status, input_hash=inputs_hash,
                      comparisons=[], screens=screens, **descriptor)
        write_runtime_state(run / "result.json", result)
        manifest = dict(schema="digital_shadow_run_v1", kind=KIND, run_id=run_id, status=status,
                        snapshot_id=snapshot.snapshot_id, finished_at=datetime.now(timezone.utc).isoformat(),
                        input_hash=inputs_hash, artifacts={
                            path.relative_to(run).as_posix(): file_digest(path) for path in run.rglob("*")
                            if path.is_file() and not path.name.endswith(".lock")})
        write_runtime_state(run / "manifest.json", manifest)
        run.rename(output / run_id)
    return {"run_dir": str(output / run_id), "status": status, "pairing": pairing, "screens": len(screens)}
