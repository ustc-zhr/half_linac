"""Reconstruct two independently measured planes in one frozen optical state."""
from copy import deepcopy
from dataclasses import asdict, replace
import math

from .matching import Cancelled, Point, check_snapshot, positive
from .matching_import import NoValidMeasurement, import_measurement, measurement_from_dict


def k1_close(a, b):
    return math.isclose(float(a), float(b), abs_tol=1e-6, rel_tol=1e-6)


def _snapshot_elements(model, measurement, snapshot):
    for key, expected in (("machine_id", measurement.machine), ("control_backend", measurement.backend)):
        if snapshot.get(key) and snapshot[key] != expected:
            raise ValueError(f"Incompatible snapshot {key}: {snapshot[key]}")
    line = snapshot.get("line")
    fingerprint = snapshot.get("fingerprint")
    if not line or line == measurement.line:
        if fingerprint and fingerprint != model.fingerprint:
            raise ValueError(f"Incompatible snapshot fingerprint: {fingerprint}")
        return model.names

    # An upstream scan may be archived on a shorter line than the matching line.
    # Require the original diagnostics and model before reusing any of its K1.
    archive = measurement.provenance.get("archive") or {}
    screens = archive.get("observation_elements") or [archive.get("flag")]
    if (not hasattr(model, "shared_elements")
            or not snapshot.get("machine_id") or not snapshot.get("control_backend")
            or not fingerprint or snapshot.get("capture_warning") or not all(screens)):
        raise ValueError(f"Cannot verify snapshot line {line} against {measurement.line}. "
                         f"Select {line} in Measurement → Model line and reload the scan.")
    shared = model.shared_elements(line, fingerprint)
    for name in (measurement.point.element, *screens):
        if name not in shared:
            raise ValueError(f"{name} is outside the shared path of {line} and {measurement.line}. "
                             f"Select {line} in Measurement → Model line.")
    # import_measurement has already copied the scan-local fields into overrides.
    for field in (archive.get("model_snapshot") or {}).get("fields", []):
        if field["field_name"] == "K1" and field["element_id"] not in shared:
            raise ValueError(f"{field['element_id']}: scan K1 outside the shared path of "
                             f"{line} and {measurement.line}")
    return shared


def _add_snapshot(model, measurement, snapshot):
    elements = _snapshot_elements(model, measurement, snapshot)
    seen = set()
    for field in snapshot["fields"]:
        if field["field_name"] != "K1":
            continue
        name = field["element_id"]
        if name not in elements:
            continue
        if name in seen or field.get("status", "ok") != "ok":
            raise ValueError(f"{name}: duplicate or invalid K1")
        seen.add(name)
        if field.get("model_unit") not in (None, "1/m^2", "m^-2", "m⁻²"):
            raise ValueError(f"{name}: incompatible K1 unit")
        if "design" in (snapshot.get("source"), snapshot.get("origin_source"),
                        field.get("source"), field.get("selected_from")):
            raise ValueError(f"{name}: require measurement-state K1, not design values")
        value = float(field["value"])
        fields = measurement.overrides.setdefault(name, {})
        if not math.isfinite(value) or ("K1" in fields and not k1_close(fields["K1"], value)):
            raise ValueError(f"{name}: invalid or conflicting K1")
        fields.setdefault("K1", value)
    return seen


def supplement_snapshot(model, measurement, payload):
    snapshot = payload.get("full_line_snapshot") or payload.get("model_snapshot") or payload
    if not snapshot.get("machine_id") or not snapshot.get("control_backend"):
        raise ValueError("Supplemental snapshot requires machine_id and control_backend")
    result = deepcopy(measurement)
    if not _add_snapshot(model, result, snapshot):
        raise ValueError("No K1 values for this line")
    result.provenance.setdefault("k1_supplements", []).append(deepcopy(snapshot))
    return result


def import_scan_baseline(model, payload, *, allow_partial=False):
    """Use archived scan K1 on the verified route or its shared upstream path."""
    measurement = import_measurement(payload, line=model.backend.line_name, allow_partial=allow_partial)
    full = payload.get("full_line_snapshot") or {}
    real_scan = (measurement.backend == "real" and full.get("capture_scope") == "full_line"
                 and full.get("source") == "live_from_real")
    if ((measurement.backend != "vm" and not real_scan) or measurement.provenance.get("kind") != "quad_scan"
            or not full or full.get("capture_warning") or not full.get("fingerprint")
            or not full.get("line") or (full["line"] != measurement.line and not payload.get("flag"))):
        return measurement
    return supplement_snapshot(model, measurement, full)


def import_plane(model, payload, plane, machine, backend):
    if payload.get("schema") == "emit_matching_v1":
        raise ValueError("Load an original measurement, not a matching result")
    line = model.backend.line_name
    try:
        measurement = import_measurement(payload, line=line, allow_partial=True, plane=plane)
    except NoValidMeasurement as exc:
        raise ValueError(f"No valid {plane.upper()} fit") from exc
    if measurement.provenance.get("combination"):
        raise ValueError("Use the original measurements for A and B")
    if (measurement.machine, measurement.backend, measurement.line) != (machine, backend, line):
        raise ValueError("Measurement machine, backend or line differs from this workspace")
    model.position(measurement.point)
    positive(measurement.energy_mev, "measurement kinetic energy")
    archive = measurement.provenance.get("archive") or {}
    for key in ("model_snapshot", "full_line_snapshot"):
        if archive.get(key):
            _add_snapshot(model, measurement, archive[key])
    return measurement


def differences(model, inputs):
    if set(inputs) != {"x", "y"}:
        return []
    x, y = inputs["x"].overrides, inputs["y"].overrides
    return [n for n in model.names if "K1" in x.get(n, {}) and "K1" in y.get(n, {})
            and not k1_close(x[n]["K1"], y[n]["K1"])]


def manual_k1(measurement):
    """Only explicitly entered values still present in this baseline qualify."""
    provenance = measurement.provenance
    info = provenance.get("combination")
    if "manual_k1" not in provenance and info:
        provenance = info["inputs"][info["output"]]["provenance"]
    return {q: k for q, k in provenance.get("manual_k1", {}).items()
            if measurement.overrides.get(q, {}).get("K1") == k}


def refine_manual_k1(model, measurement, updates, previous, cancelled):
    """Rebuild affected optics on a copy. Leave scan archives and the old suggestion intact."""
    from . import matching_dual_state as dual

    def refine(m, q, change):
        if manual_k1(m).get(q) != change["entered"]:
            raise ValueError(f"{q} manual K1 changed. Recalculate from the current inputs.")
        m.overrides[q]["K1"] = change["readback"]
        m.provenance.setdefault("manual_k1", {}).pop(q, None)
        m.provenance.setdefault("k1_readbacks", {})[q] = deepcopy(change)

    result = deepcopy(measurement)
    result.provenance["manual_k1"] = manual_k1(result)
    for q, change in updates.items():
        refine(result, q, change)
    point = result.provenance.get("working_point")
    if point:
        for q, change in updates.items():
            if q in point["k1"]:
                point["k1"][q] = change["readback"]
                point["source"] = "readback"
    info = result.provenance.get("combination")
    if not info:
        return result
    inputs = {p: measurement_from_dict(data) for p, data in info["inputs"].items()}
    selected = inputs[info["output"]]
    guided = result.provenance.get("dual_state")
    roles = dual.quad_roles(model) if guided else {}
    for q, change in updates.items():
        if roles.get(q) == dual.SCAN_MAGNET:
            continue  # Keep the pre-scan setting independent of the QT02 working point.
        if manual_k1(selected).get(q) != change["entered"]:
            continue
        refine(selected, q, change)
        if (q != dual.COMMON.element and roles.get(q) in (dual.RECONSTRUCTION, dual.SCAN_OPTICS)
                and manual_k1(inputs["y"]).get(q) == change["entered"]):
            # Only an explicitly shared, manually entered setting can be refined on both sides.
            refine(inputs["y"], q, change)
    if guided:
        dual.check_pair(model, inputs, previous)
    rebuilt = combine_measurements(model, inputs, Point(**info["common"]), info["output"],
                                   confirmed=info["confirmed"], cancelled=cancelled)
    result.planes = rebuilt.planes
    result.provenance["combination"] = rebuilt.provenance["combination"]
    result.provenance["entered_values"] = {p: asdict(t) for p, t in result.planes.items()}
    return result


def combine_measurements(model, inputs, common, output, *, confirmed, cancelled=lambda: False):
    """Back-transport each plane separately, then transport in the requested optics."""
    if not confirmed:
        raise ValueError("Confirm stable incoming beam, RF and corresponding snapshots")
    if set(inputs) != {"x", "y"} or output not in inputs:
        raise ValueError("Select X, Y and output optics")
    index = model.position(common)
    if common.edge != "entrance" or any(model.position(m.point) < index for m in inputs.values()):
        raise ValueError("Choose a common entrance upstream of both measurements")
    inputs = deepcopy(inputs)
    selected = inputs[output]
    for p, m in inputs.items():
        if (m.machine, m.backend, m.line) != (selected.machine, selected.backend, model.backend.line_name):
            raise ValueError("Incompatible machine, backend or line")
        if set(m.planes) != {p} or m.provenance.get("combination"):
            raise ValueError(f"Require an original {p.upper()} measurement")
        m.same_state_declared = True
        try:
            check_snapshot(model, m, [common, m.point], allow_partial=True)
        except ValueError as exc:
            raise ValueError(f"{p.upper()}: {exc}") from exc
    changed = differences(model, inputs)
    for name in changed:
        if model.names.index(name) < index:
            raise ValueError(f"{name} differs upstream. Select {name} entrance or earlier.")
    model.assert_unchanged(model.fingerprint)
    planes, energies = {}, {}
    for p, m in inputs.items():
        if cancelled():
            raise Cancelled("Cancelled")
        values, energy = model.transport(m, common)
        planes[p] = values[p]
        energies[p] = positive(energy, "common entrance energy")
    if not math.isclose(energies["x"], energies["y"], abs_tol=1e-6, rel_tol=1e-6):
        raise ValueError(f"Different energies at {common.element} entrance: "
                         f"{energies['x']:.9g} / {energies['y']:.9g} MeV")
    if cancelled():
        raise Cancelled("Cancelled")
    initial = replace(selected, point=common, energy_mev=energies[output], planes=planes)
    result, energy = model.transport(initial, selected.point)
    if not math.isclose(energy, selected.energy_mev, abs_tol=1e-6, rel_tol=1e-6):
        raise ValueError("Transport failed to recover the selected reference energy")
    model.assert_unchanged(model.fingerprint)
    result[output] = selected.planes[output]  # Preserve the directly measured plane exactly.
    combination = dict(common=asdict(common), common_energy_mev=energies[output],
                       common_planes={p: asdict(t) for p, t in planes.items()},
                       output=output, fingerprint=model.fingerprint, different_k1=changed,
                       inputs={p: asdict(m) for p, m in inputs.items()}, confirmed=True,
                       output_planes={p: asdict(t) for p, t in result.items()})
    return replace(selected, planes=result, provenance={"kind": "combined_transport", "combination": combination})


def combination_label(combination):
    optics, plane = ("A", "Y") if combination["output"] == "x" else ("B", "X")
    return f"Optics {optics} · {plane} reconstructed via {combination['common']['element']} entrance"
