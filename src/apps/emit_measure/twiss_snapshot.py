"""Frozen K1 selections for Twiss transport. Reading a PV is always explicit."""
from copy import deepcopy
from datetime import datetime
import math

from half_linac.src.shared.machine_profile import (
    MachineProfileError, build_model_backend, build_model_snapshot, resolve_channel,
    resolve_model_snapshot_field_spec,
)
from .matching_model import ElegantMatchingModel


def design_k1(model):
    return {n: float(model.elements[n]["K1"]) for n in model.names
            if model.elements[n]["TYPE"].upper() == "QUAD" and "K1" in model.elements[n]}


def design_snapshot(context, model):
    return dict(source="design", machine_id=context.machine.id, control_backend=context.control_backend.name,
                line=model.backend.line_name, fingerprint=model.fingerprint,
                fields=[dict(element_id=n, field_name="K1", value=k, model_unit="1/m^2", source="design")
                        for n, k in design_k1(model).items()])


def read_current(context, model, names=None):
    names = list(design_k1(model) if names is None else names)
    if not names:
        return dict(fields=[], source="empty")
    data = build_model_snapshot(context, [(n, "K1") for n in names]).as_metadata()
    data.update(line=model.backend.line_name, fingerprint=model.fingerprint)
    return data


def _extend_real_snapshot(context, data, required, known, read_many):
    """Batch only extra channels. Use the same conversions as the local scan."""
    errors = dict(data.get("optional_k1_errors", {}))
    channels = {}
    for name in required:
        if name in known or name in errors:
            continue
        try:
            spec = resolve_model_snapshot_field_spec(context, name, "K1")
            channels[name] = resolve_channel(context.profile, name, spec["logical_channel"], "real")
        except (MachineProfileError, KeyError) as exc:
            errors[name] = str(exc)
    if channels:
        pvs = list(dict.fromkeys(channels.values()))
        values = read_many(pvs, connection_timeout=2.0, timeout=0.2)
        if len(values) != len(pvs):
            raise ValueError("Incomplete full-line K1 batch response")
        readings = dict(zip(pvs, values))
        for name in channels:
            try:
                extra = build_model_snapshot(context, [(name, "K1")], pv_reader=readings.__getitem__)
            except (MachineProfileError, KeyError) as exc:
                errors[name] = str(exc)
            else:
                data["fields"].extend(extra.as_metadata()["fields"])
    data.update(capture_scope="full_line", expected_k1_count=len(required), k1_errors=errors,
                completed_at=datetime.now().astimezone().isoformat())


def capture_baseline(context, local, elements, line=None, *, read_many=None):
    """Extend an existing scan without re-reading its quads or blocking on missing fields."""
    from .twiss_tracking import read_observation
    try:
        backend = build_model_backend(context)
        candidates = [item.name for item in backend.get_model_lines() if set(elements) <= item.elements]
        if not candidates:
            raise ValueError("No complete line contains these diagnostics")
        result = None
        if context.control_backend.name == "vm":
            result = read_observation(context, active=True)
            vm_names = result["input_state"]["usedline"]
            candidates = [n for n in candidates if
                          build_model_backend(context, line_name=n)._new_parser().build_runtime_state()["usedline"] == vm_names]
            if not candidates:
                raise ValueError("VM route does not cover these diagnostics")
        preferred = (line, backend.line_name)
        selected = next((n for n in preferred if n in candidates), candidates[0])
        model = ElegantMatchingModel(build_model_backend(context, line_name=selected))
        data = deepcopy(local or dict(fields=[], machine_id=context.machine.id,
                                     control_backend=context.control_backend.name,
                                     created_at=datetime.now().astimezone().isoformat()))
        if result is not None or line in candidates or len(candidates) == 1:
            data.update(line=selected, fingerprint=model.fingerprint)
        else:
            data["capture_warning"] = "Full line not recorded · local K1 only"
        required = design_k1(model)
        known = {f["element_id"]: f["value"] for f in data["fields"] if f["field_name"] == "K1"}
        # Only a user-requested real Quad-Scan supplies a batch reader.
        if (context.control_backend.name == "real" and read_many is not None
                and not data.get("capture_warning")):
            if not known.keys() <= required.keys():
                raise ValueError("Local scan K1 outside the selected full line")
            _extend_real_snapshot(context, data, required, known, read_many)
        if result is not None:
            state = result["input_state"]
            for n in required:
                value = float(state["lattice"][n]["K1"])
                if not math.isfinite(value) or (n in known and not math.isclose(
                        value, float(known[n]), abs_tol=1e-6, rel_tol=1e-6)):
                    raise ValueError(f"{n}: VM and scan K1 differ")
            data["fields"].extend(dict(element_id=n, field_name="K1", model_unit="1/m^2",
                                       value=float(state["lattice"][n]["K1"]), source="vm_input")
                                  for n in required if n not in known)
            data["vm_run"] = {k: result[k] for k in ("session", "calculation", "input_version")}
        return data
    except Exception as exc:
        return dict(local or {"fields": []}, capture_warning=str(exc))


def select_snapshot(context, model, data, fill=None):
    """Validate units and identity before resolving any optional missing values."""
    if not data:
        raise ValueError("No measurement snapshot. Select Design, Current or Load.")
    selected = deepcopy(data)
    required = design_k1(model)
    values, warnings = {}, list(data.get("warnings", []))
    selected["fields"] = []
    for snapshot in (data, fill):
        if snapshot is None:
            continue
        for key, expected in (("machine_id", context.machine.id), ("control_backend", context.control_backend.name),
                              ("line", model.backend.line_name), ("fingerprint", model.fingerprint)):
            if snapshot.get(key) and snapshot[key] != expected:
                if key == "line":
                    raise ValueError(f"Snapshot line {snapshot[key]} differs from {expected}. "
                                     f"Select {snapshot[key]} in Twiss or load a snapshot for {expected}.")
                raise ValueError(f"Incompatible snapshot {key}: {snapshot[key]}")
            if not snapshot.get(key):
                warnings.append(f"Unknown {key}")
        if snapshot.get("capture_warning"):
            warnings.append(snapshot["capture_warning"])
        seen = set()
        for field in snapshot["fields"]:
            n = field["element_id"]
            if field["field_name"] != "K1" or n not in required:
                continue
            if n in seen or field.get("status", "ok") != "ok":
                raise ValueError(f"{n}: duplicate or invalid K1")
            seen.add(n)
            if n in values:
                continue
            unit = field.get("model_unit")
            if unit and unit not in ("1/m^2", "m^-2", "m⁻²"):
                raise ValueError(f"{n}: unexpected K1 unit {unit}")
            if not unit:
                warnings.append("K1 units unrecorded")
            value = float(field["value"])
            if not math.isfinite(value):
                raise ValueError(f"{n}: invalid K1")
            values[n] = value
            selected["fields"].append(dict(field, value=value,
                selected_from=field.get("selected_from", field.get("source", snapshot.get("source", "unknown"))),
                captured_at=field.get("captured_at", snapshot.get("created_at"))))
            if snapshot is fill:
                selected["source"] = "mixed"
                warnings.append("Mixed K1 · hypothetical")
    selected.update(missing=[n for n in required if n not in values], design=required,
                    warnings=list(dict.fromkeys(warnings)))
    return selected


def interval(names, missing, reference):
    """Largest contiguous range of known elements touching a physical boundary."""
    start = stop = reference
    while start and names[start - 1] not in missing:
        start -= 1
    while stop < len(names) and names[stop] not in missing:
        stop += 1
    return start, stop
