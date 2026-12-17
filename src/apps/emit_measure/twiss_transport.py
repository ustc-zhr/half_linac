"""Single-plane comparisons at physical boundaries, independent of Qt and EPICS."""
import math

from .matching import Point, TwissTarget, mismatch, positive
from .matching_model import MASS_MEV, momentum
from .twiss_snapshot import interval
from .twiss_tracking import tracking_profile

PAIRS = {"Beam Mismatch": ("current", "reconstructed"),
         "Lattice Change": ("design", "current"),
         "Design Comparison": ("design", "reconstructed"),
         "Tracking Validation": ("tracking", "reconstructed")}


def boundary(names, point, occurrence=None):
    indices = [i for i, name in enumerate(names) if name == point.element]
    if not indices or (occurrence is None and len(indices) != 1):
        raise ValueError(f"Select a unique occurrence of {point.element} on this line")
    if occurrence is not None and not 1 <= occurrence <= len(indices):
        raise ValueError(f"Unknown occurrence of {point.element}")
    return indices[(occurrence or 1) - 1] + (point.edge == "exit")


def entrance_energy(model):
    setup = model.state["control"]["run_setup"]
    pc = float(setup["p_central_mev"]) if "p_central_mev" in setup else float(setup["p_central"]) * MASS_MEV
    return math.hypot(pc, MASS_MEV) - MASS_MEV


def annotate(model, profile, start, energy, normalized, offset=0):
    rows = []
    for i, item in enumerate(profile.rows, start):
        if i > start:
            energy = model._energy_indices(energy, i-1, i, {})
        row = dict(item, index=i, distance_m=offset + item["distance_m"], energy_mev=energy)
        if normalized is not None:
            row.update(norm_um=normalized * 1e6,
                       rms_mm=1e3 * math.sqrt(row["beta"] * normalized * MASS_MEV / momentum(energy)))
        rows.append(row)
    return rows


def residuals(reference, comparison):
    by_index = {r["index"]: r for r in reference}
    differences = []
    for item in comparison:
        ref = by_index.get(item["index"])
        if ref is None or not math.isclose(ref["distance_m"], item["distance_m"], abs_tol=1e-6):
            continue
        row = dict(index=item["index"], distance_m=item["distance_m"],
                   beta_relative=item["beta"] / ref["beta"] - 1)
        if ref.get("alpha") is not None and item.get("alpha") is not None:
            a = TwissTarget(ref["beta"], ref["alpha"])
            b = TwissTarget(item["beta"], item["alpha"])
            row.update(delta_alpha=b.alpha - a.alpha, bmag=max(0., mismatch(a, b) - 1))
        differences.append(row)
    return differences


def compare(model, request, observation=None):
    names = model.names
    mode, plane = request["mode"], request["plane"]
    snapshot = request["snapshot"]
    warnings = list(snapshot["warnings"])
    overrides = {f["element_id"]: {"K1": f["value"]} for f in snapshot["fields"]}
    lattice_only = mode == "Lattice Change"
    design_energy = entrance_energy(model)
    energy = design_energy if lattice_only else positive(request["energy"], "Measurement energy")
    norm = None
    if not lattice_only and request.get("emittance") is not None:
        norm = positive(request["emittance"], "Geometric emittance") * momentum(energy) / MASS_MEV
    ref = 0 if lattice_only else boundary(names, Point(request["source"], request["edge"]),
                                         request.get("occurrence"))
    start, stop = interval(names, set(snapshot["missing"]), ref)
    if start == stop:
        raise ValueError("No K1 coverage at this point. Select or complete the snapshot.")
    if start or stop < len(names):
        warnings.append(f"Partial coverage: {names[start]} entrance to {names[stop-1]} exit")
    if not lattice_only and request.get("hypothetical"):
        warnings.append("Fixed reference · hypothetical")
    first_energy = model._energy_indices(energy, ref, start, {})
    if start == 0 and not math.isclose(first_energy, design_energy, rel_tol=1e-6, abs_tol=1e-6):
        warnings.append(f"Design entrance energy {design_energy:.6g} MeV differs")
    curves = {}
    try:
        design = model.backend.get_design_twiss_profile(plane)
        if [r["element_name"] for r in design.rows[1:]] != names:
            raise ValueError("design element order differs")
        curves["design"] = annotate(model, design, 0, design_energy, norm)
    except Exception as exc:
        warnings.append(f"Design unavailable: {exc}")

    def propagate(seed, anchor):
        return model.backend.get_twiss_segment(
            names, start, stop, anchor, seed, plane=plane,
            lattice_overrides=overrides, energy_mev=first_energy)

    if start == 0:
        tw = model.state["control"]["twiss_output"]
        try:
            current = propagate({"beta0": float(tw["beta_"+plane[0]]),
                                 "alpha0": float(tw["alpha_"+plane[0]])}, 0)
            curves["current"] = annotate(model, current, 0, first_energy, norm)
        except Exception as exc:
            if lattice_only:
                raise
            warnings.append(f"Current optics unavailable: {exc}")
    else:
        warnings.append("Upstream K1 missing · no entrance comparison")
    if lattice_only:
        primary = current
    else:
        primary = propagate({"beta0": request["beta"], "alpha0": request["alpha"]}, ref)
        offset = curves["design"][start]["distance_m"] if "design" in curves else sum(
            float(model.elements[n].get("L", 0)) for n in names[:start])
        curves["reconstructed"] = annotate(model, primary, start, first_energy, norm, offset)
    diagnostics = {}
    if not lattice_only:
        recovered = curves["reconstructed"][ref-start]
        diagnostics["closure"] = dict(beta_relative=recovered["beta"]/request["beta"]-1,
                                      delta_alpha=recovered["alpha"]-request["alpha"])
        if max(map(abs, diagnostics["closure"].values())) > 1e-5:
            warnings.append("Linear reference closure error · inspect the model")
        original = request.get("measurement_snapshot") or {}
        before = {f["element_id"]: f["value"] for f in original.get("fields", []) if f["field_name"] == "K1"}
        changed = [n for n in dict.fromkeys(names[:ref]) if n in before and n in overrides and not math.isclose(
            overrides[n]["K1"], float(before[n]), rel_tol=1e-6, abs_tol=1e-6)]
        if changed:
            diagnostics["changed_upstream"] = changed
            warnings.append("Upstream K₁ changed: " + ", ".join(changed[:4]))
    tracking = None
    if mode == "Tracking Validation":
        try:
            if not observation:
                raise ValueError(request.get("tracking_error", "No VM result"))
            rows, tracking = tracking_profile(observation, model, snapshot, plane, ref, energy,
                                              request.get("corrected", False))
            if not all(math.isclose(r["distance_m"], rows[r["index"]]["distance_m"], abs_tol=1e-6)
                       for r in curves["reconstructed"]):
                raise ValueError("Tracking and model boundaries differ")
            if request.get("hypothetical"):
                tracking["issues"].append("modified inputs")
            if tracking["issues"]:
                warnings.append("Tracking reference only: " + ", ".join(tracking["issues"]))
            curves["tracking"] = rows
        except Exception as exc:
            warnings.append(f"Tracking unavailable: {exc}")
    a, b = PAIRS[mode]
    delta = residuals(curves.get(a, []), curves.get(b, []))
    if tracking and tracking["issues"]:
        delta = []
    if mode == "Beam Mismatch" and delta:
        values = [d["bmag"] for d in delta]
        diagnostics["bmag_range"] = max(values) - min(values)
        if diagnostics["bmag_range"] > 1e-6 * (1 + max(values)):
            warnings.append("Bmag varies under common transport · check model assumptions")
    model.assert_unchanged(model.fingerprint)
    return dict(curves=curves, differences=delta, warnings=warnings, tracking=tracking, diagnostics=diagnostics,
                reference_index=None if lattice_only else ref, start=start, stop=stop,
                entrance_energy_mev=first_energy, entrance_element=names[start], end_element=names[stop-1],
                model_fingerprint=model.fingerprint, design_energy_mev=design_energy), primary.matrix
