"""Read a single completed VM calculation. Never launch or modify the VM."""
import json
import math

from half_linac.src.shared.machine_profile import resolve_machine_runtime
from half_linac.src.virtual_machine.workbench_data import observation_dir, input_version, tracked_twiss
from .matching_model import RF_TYPES


def read_observation(context, *, active=False):
    if context.control_backend.name != "vm":
        raise ValueError("VM tracking requires the VM backend")
    runtime = resolve_machine_runtime(context.profile).vm.runtime_json
    folder = observation_dir(runtime)
    status = folder / "status.json"
    before = json.loads(status.read_text())
    if before["phase"] not in (("Ready",) if active else ("Ready", "Stopped")):
        raise ValueError("VM result not ready")
    result = json.loads((folder / "result.json").read_text())
    if (before != json.loads(status.read_text()) or
            any(before[k] != result[k] for k in ("session", "calculation", "input_version")) or
            before["result_version"] != result["input_version"] or
            input_version(result["input_state"]) != result["input_version"]):
        raise ValueError("VM result changed or is stale")
    if active and input_version(json.loads(runtime.read_text())) != result["input_version"]:
        raise ValueError("VM input changed since tracking")
    return result


def tracking_profile(result, model, snapshot, plane, reference, energy, corrected=False):
    from .twiss_snapshot import design_k1
    state = result["input_state"]
    if state["usedline"] != model.names:
        raise ValueError("Tracking line differs from selected line")
    curves = result["curves"]
    beta = curves["Tracked Twiss"] if corrected else tracked_twiss(curves)
    if "error" in beta:
        raise ValueError(beta["error"])
    positions = beta["s"]
    if len(positions) != len(model.names) + 1:
        raise ValueError("Tracking output is missing element boundaries")
    axis = plane[0]
    def column(label, key=axis):
        curve = curves.get(label, {})
        if curve.get("s") != positions:
            return [None] * len(positions)
        return curve[key]

    alpha = column("Tracked Alpha (corrected)")
    cov = column("Position-slope covariance")
    emit = column("Geometric Emittance")
    norm = column("Normalized Emittance" + (" (corrected)" if corrected else ""))
    rms = column("Beam Size")
    transmission = column("Transmission", "x")
    energies = column("Kinetic Energy", "x")
    rows = []
    for i, (s, b) in enumerate(zip(positions, beta[axis], strict=True)):
        if b <= 0 or not math.isfinite(b):
            raise ValueError("Invalid tracked beta")
        a = alpha[i] if corrected else (
            -cov[i] / (emit[i] * 1e-6) if cov[i] is not None and emit[i] and emit[i] > 0 else None)
        rows.append(dict(index=i, distance_m=s, element_name=model.names[max(0, i-1)],
                         beta=b, alpha=a, gamma=(1+a*a)/b if a is not None else None,
                         rms_mm=None if corrected else rms[i], norm_um=norm[i],
                         transmission=transmission[i], energy_mev=energies[i]))
    issues = []
    run = {k: result[k] for k in ("session", "calculation", "input_version")}
    if snapshot.get("vm_run") != run:
        issues.append("measurement run / beam source unconfirmed")
    if snapshot.get("warnings"):
        issues.append("snapshot metadata incomplete")
    if snapshot.get("source") == "mixed" or snapshot.get("missing"):
        issues.append("mixed or partial K1")
    values = {f["element_id"]: f["value"] for f in snapshot["fields"]}
    for n in design_k1(model):
        if n not in values or not math.isclose(float(state["lattice"][n]["K1"]), values[n],
                                               rel_tol=1e-6, abs_tol=1e-6):
            issues.append(f"{n} K1 differs or unknown")
            break
    for name, item in model.snapshot["rf"].items():
        if item["TYPE"].upper() in RF_TYPES and any(
                float(item.get(k, 0)) != float(state["lattice"][name].get(k, 0)) for k in ("PHASE", "VOLT")):
            issues.append(f"{name} RF differs")
            break
    if not energies[reference] or not math.isclose(energies[reference], energy, rel_tol=1e-6, abs_tol=1e-6):
        issues.append("reference energy differs or unknown")
    if rows[reference]["alpha"] is None:
        issues.append("alpha unavailable")
    return rows, dict(run=run, issues=issues, definition="corrected" if corrected else "projected")
