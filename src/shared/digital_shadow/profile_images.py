"""Import offline camera files and calibration into an ordinary DT image archive."""
from dataclasses import replace
from datetime import datetime, timezone
import math
from pathlib import Path
import shutil
from tempfile import TemporaryDirectory
from uuid import uuid4

import numpy as np

from half_linac.src.shared.machine_profile.loader import load_model_context
from half_linac.src.shared.machine_profile.models import ControlBackendConfig
from half_linac.src.shared.machine_profile.resolver import resolve_channel
from half_linac.src.shared.machine_state import load_snapshot, snapshot_to_dict
from half_linac.src.shared.runtime_state import write_runtime_state

from .image_capture import _image_rms
from .image_store import ImageStore, load_array
from .models import timestamp
from .session import digest, file_digest
from .what_if_archive import archive_file, read_object

COMMAND = "import-profile-images"
KIND = "screen_image_import"
SCHEMA = "half_profile_images_v1"


def camera_grid(geometry):
    w, h = geometry["shape"]
    pixel = float(geometry["pixel_width_mm"])
    signs = tuple(geometry.get(f"model_to_image_{plane}_sign", 1) for plane in "xy")
    zero = tuple(geometry.get("model_zero_mm", (0., 0.)))
    if (not all(type(n) is int and n >= 4 for n in (w, h)) or w*h > 16*1024**2
            or not math.isfinite(pixel) or pixel <= 0
            or any(type(sign) is not int or sign not in (-1, 1) for sign in signs)
            or type(geometry.get("flip_y", False)) is not bool
            or len(zero) != 2 or any(type(v) not in (int, float) or not math.isfinite(v) for v in zero)):
        raise ValueError("Invalid camera geometry or model-to-image registration")
    roi = geometry.get("default_roi", {"x": 0, "y": 0, "width": w, "height": h})
    i, j, nx, ny = (roi[k] for k in ("x", "y", "width", "height"))
    if (not all(type(n) is int for n in (i, j, nx, ny)) or min(i, j) < 0
            or min(nx, ny) < 4 or i+nx > w or j+ny > h):
        raise ValueError("Invalid or too small camera ROI")
    return (w, h), pixel, signs, zero, roi


def _provenance(value):
    if not isinstance(value, str) or not value.strip():
        raise ValueError("Provide a source description for the camera or background")
    return value.strip()


def _checked_file(base, spec):
    path = archive_file(base, spec["path"])
    if file_digest(path) != spec["sha256"]:
        raise ValueError(f"Input checksum mismatch: {spec['path']}")
    return path


def _pixels(base, spec, shape, *, allow_flat=False):
    path = _checked_file(base, spec)
    data = load_array(path)
    shapes = (shape, (math.prod(shape),)) if allow_flat else (shape,)
    if data.shape not in shapes or data.dtype.kind not in "uif" or not np.all(np.isfinite(data)):
        raise ValueError(f"{path.name} must contain a finite numeric array of shape {shape}")
    if file_digest(path) != spec["sha256"]:
        raise ValueError(f"Input changed during import: {path.name}")
    return data


def import_profile_images(input_path, output_root):
    input_path = Path(input_path).resolve()
    spec = read_object(input_path)
    base = input_path.parent
    if spec.get("schema") != SCHEMA or spec.get("source") not in {"real", "synthetic"}:
        raise ValueError(f"Expected {SCHEMA} with source real or synthetic")
    snapshot_file = _checked_file(base, spec["snapshot"])
    snapshot = load_snapshot(snapshot_file)
    synthetic = spec["source"] == "synthetic"
    if snapshot.machine_id != "half" or snapshot.backend not in {"vm", "real"}:
        raise ValueError("Expected a HALF snapshot")
    if not synthetic and (snapshot.backend != "real" or snapshot.snapshot_id.startswith("synthetic_")
                          or snapshot.consistency == "synthetic"):
        raise ValueError("Real image imports require a real, nonsynthetic snapshot")
    context = replace(load_model_context("half"), control_backend=ControlBackendConfig(snapshot.backend))
    start, finish = map(timestamp, (snapshot.capture_started_at, snapshot.capture_finished_at))
    incoming = spec["frames"]
    if not isinstance(incoming, list) or not incoming:
        raise ValueError("Provide at least one screen frame")
    screens = [row["screen"] for row in incoming]
    if len(set(screens)) != len(screens):
        raise ValueError("Provide only one frame per screen")
    output = Path(output_root).resolve()
    output.mkdir(parents=True, exist_ok=True)
    store = ImageStore(output / "image_store", 10 * 1024**3)
    frames, warnings = [], []
    for row in incoming:
        pv_name = resolve_channel(context, row["screen"], "image", snapshot.backend)
        geometry = row["geometry"]
        if type(geometry.get("pixel_width_mm")) not in (int, float) or "flip_y" not in geometry:
            raise ValueError("Provide the calibrated pixel spacing and native image orientation")
        (w, h), _, _, _, _ = camera_grid(geometry)
        calibration = {"source": _provenance(row["calibration_source"])}
        if "model_zero_mm" in geometry:
            calibration["registration_source"] = _provenance(row["registration_source"])
            if any(f"model_to_image_{plane}_sign" not in geometry for plane in "xy"):
                raise ValueError("Registered cameras require both model-to-image axis signs")
        if "saturation_level" in row:
            level = row["saturation_level"]
            if type(level) not in (int, float) or not math.isfinite(level) or level <= 0:
                raise ValueError("Camera saturation level must be finite and positive")
            calibration["saturation_level"] = level
        taken = timestamp(row["taken_at"])
        raw = _pixels(base, row["image"], (h, w), allow_flat=True)
        background_spec = row.get("background")
        background = _pixels(base, background_spec, (h, w)) if background_spec is not None else None
        frame = {"screen": row["screen"], "pv_name": pv_name, "geometry": geometry,
                 "reader_kind": "file_import", "synthetic": synthetic, "quality": "ok",
                 "source_timestamp": taken, "received_at": None, "taken_at": row["taken_at"],
                 "image_file_sha256": row["image"]["sha256"], "object": store.put(raw),
                 "calibration": calibration, "derived_rms": _image_rms(raw, geometry, background)}
        if background is not None:
            frame["background"] = {"object": store.put(background), "source_file_sha256": background_spec["sha256"],
                                   "provenance": _provenance(background_spec["provenance"])}
        if not start <= taken <= finish:
            frame["detail"] = "Frame outside the snapshot capture window"
            warnings.append(f"{row['screen']}: {frame['detail']}")
        frames.append(frame)
    bundle = {"schema": "digital_shadow_images_v1", "snapshot_id": snapshot.snapshot_id,
              "snapshot_hash": digest(snapshot_to_dict(snapshot)), "machine": snapshot.machine_id,
              "backend": snapshot.backend, "store_root": str(store.root), "frames": frames,
              "processing": "Native pixels retained; profile flip/ROI, optional background subtraction, RMS moments v1",
              "import_schema": SCHEMA, "source": spec["source"], "same_bunch_confirmed": False,
              "summary": {"requested": len(frames), "saved": len(frames),
                          "limit_bytes": store.limit_bytes, "warnings": warnings,
                          "status": "partial" if warnings else "complete"}}
    run_id = f"shadow_{uuid4().hex}"
    status = bundle["summary"]["status"]
    with TemporaryDirectory(dir=output, prefix=".profile-import-") as temp:
        run = Path(temp)
        shutil.copyfile(snapshot_file, run / "machine_snapshot.json")
        if file_digest(run / "machine_snapshot.json") != spec["snapshot"]["sha256"]:
            raise ValueError("Machine snapshot changed during import")
        write_runtime_state(run / "image_index.json", bundle)
        write_runtime_state(run / "profile-import.json", spec)
        result = {"kind": KIND, "run_id": run_id, "status": status, "comparisons": [],
                  "input_hash": digest({"spec": spec, "image_index": bundle})}
        write_runtime_state(run / "result.json", result)
        manifest = {"schema": "digital_shadow_run_v1", "kind": KIND, "run_id": run_id, "status": status,
                    "snapshot_id": snapshot.snapshot_id, "source": spec["source"],
                    "finished_at": datetime.now(timezone.utc).isoformat(), "input_hash": result["input_hash"],
                    "artifacts": {p.name: file_digest(p) for p in run.iterdir() if not p.name.endswith(".lock")}}
        write_runtime_state(run / "manifest.json", manifest)
        run.rename(output / run_id)
    return {"run_dir": str(output / run_id), "status": status, "source": spec["source"], "screens": len(frames)}
