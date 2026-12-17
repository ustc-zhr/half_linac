"""Convert existing emittance archives to SI measurement inputs."""
from copy import deepcopy
import math

from .matching import MeasurementBaseline, Point, Twiss


class NoValidMeasurement(ValueError):
    """A completed measurement supplied no usable plane."""


def measurement_from_dict(data):
    data = deepcopy(data)
    data["point"] = Point(**data["point"])
    data["planes"] = {p: Twiss(**t) for p, t in data["planes"].items()}
    return MeasurementBaseline(**data)


def _archive_metadata(value):
    # Failed fits can report NaN moments or infinite condition numbers. Only
    # sanitize the diagnostic copy, never the Twiss inputs or the K1 snapshot.
    if isinstance(value, dict):
        return {key: _archive_metadata(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_archive_metadata(item) for item in value]
    if isinstance(value, float) and not math.isfinite(value):
        return None
    return value


def import_measurement(payload, *, line=None, allow_partial=False, plane=None):
    if plane is not None and (not allow_partial or plane not in ("x", "y")):
        raise ValueError("Choose X or Y for a partial import")
    if payload.get("schema") == "emit_matching_v1":
        payload = payload["result"]["request"]["measurement"]
    if "planes" in payload and "point" in payload:
        if plane is not None:
            payload = dict(payload, planes={p: t for p, t in payload["planes"].items() if p == plane})
        measurement = measurement_from_dict(payload)
        if not measurement.planes or not measurement.planes.keys() <= {"x", "y"}:
            raise NoValidMeasurement("At least one valid X or Y measurement is required")
        if not allow_partial and len(measurement.planes) != 2:
            raise ValueError("Both planes are required for a new match")
        return measurement
    multi = payload.get("schema") == "emit_multi_screen_v1"
    if multi:
        fit = payload.get("reconstruction") or {}
        source = payload.get("reference_element")
        edge = "exit"  # MultiScreenOptics uses exit2exit maps.
    else:
        summaries = payload.get("fit_summary", {})
        fit = summaries
        if "xplane" not in summaries and "yplane" not in summaries:
            fit = summaries.get("leastSquares", summaries.get("parabolic", {}))
        source = payload.get("source_quad") or payload.get("quad")
        edge = "entrance"
    planes = {}
    for p in ("x", "y"):
        if plane is not None and p != plane:
            continue
        item = fit.get(p if multi else p + "plane") or {}
        failed_validation = item.get("validation_status") not in (None, "valid", "validated")
        if item.get("status") != "valid" or (allow_partial and failed_validation):
            if allow_partial:
                continue
            raise ValueError(f"Archive has no valid {p.upper()} fit; recalculate both planes first")
        if multi:
            emit = item["geometric_emittance_m_rad"]
        else:
            # Legacy scan fits operate on sigma^2 in mm^2. determinant retains
            # precision even when the displayed emittance was rounded to zero.
            det = item.get("determinant")
            emit = (math.sqrt(float(det)) if det is not None and float(det) > 0
                    else float(item["emittance"])) * 1e-6
        planes[p] = Twiss(float(item["beta_m" if multi else "beta"]), float(item["alpha"]), float(emit))
    if not planes:
        raise NoValidMeasurement("Neither plane has a valid measurement. Remeasure or enter a plane manually.")
    snapshot = payload.get("model_snapshot") or {}
    overrides = {}
    for item in snapshot.get("fields", []):
        overrides.setdefault(item["element_id"], {})[item["field_name"]] = item["value"]
    return MeasurementBaseline(
        Point(str(source or ""), edge), float(payload["energy_mev"]), planes,
        str(payload.get("machine", payload.get("machine_id", ""))), str(payload.get("backend", "")),
        str(line or payload.get("model_line", "")), overrides,
        {"kind": "multi_screen" if multi else "quad_scan", "archive": _archive_metadata(payload),
         "uncertainty": {p: _archive_metadata(fit[p if multi else p + "plane"]) for p in planes}},
        False)
