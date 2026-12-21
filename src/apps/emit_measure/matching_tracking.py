"""Offline verification of a fixed Matching suggestion with original HALF VM particles."""
from copy import deepcopy
from datetime import datetime, timezone
import math
from pathlib import Path
import tempfile
from types import SimpleNamespace

import numpy as np

from . import twiss_particle_tracking as particles
from .matching import Cancelled, Point, TwissTarget, mismatch
from .matching_model import MASS_MEV, momentum


def _prepare(context, model, result, folder):
    measurement = result.request["measurement"]
    if (context.machine.id != "half" or context.control_backend.name != "vm"
            or measurement["machine"] != "half" or measurement["backend"] != "vm"
            or measurement["line"] != model.backend.line_name):
        raise ValueError("Verify Tracking requires a matching HALF VM suggestion on this line.")
    if result.status not in ("model_target_met", "model_improved"):
        raise ValueError("Calculate a usable suggestion first.")
    model.assert_unchanged(result.model["fingerprint"])
    start, target = Point(**result.start), Point(**result.request["target"])
    ref, stop = model.position(start), model.position(target)
    if stop <= ref:
        raise ValueError("Tracking target must be downstream of the matching entrance.")
    try:
        run = particles.read_observation(context)
    except FileNotFoundError as exc:
        raise ValueError("No completed HALF VM calculation found.") from exc
    state = deepcopy(run["input_state"])
    # A different downstream branch is immaterial. Include the named target in
    # the identity check even when tracking stops at its entrance.
    end = model.names.index(target.element) + 1
    lattice = state["lattice"]
    if (state["usedline"][:end] != model.names[:end]
            or any(lattice[n]["TYPE"].upper() != model.elements[n]["TYPE"].upper()
                   for n in model.names[:end])):
        raise ValueError(f"VM and matching paths differ through {target.element}. Check the selected line.")
    state["usedline"] = model.names[:stop]
    quads = set(model.required_quads([start, target]))
    overrides = measurement["overrides"]
    for name in quads:
        k1 = overrides.get(name, {}).get("K1")
        if k1 is None or not math.isfinite(float(k1)):
            raise ValueError(f"Missing or invalid matching snapshot K1 for {name}.")
        lattice[name]["K1"] = str(k1)
    for name, change in result.magnets.items():
        if (name not in quads or name in model.names[:ref]
                or float(lattice[name]["K1"]) != change["current"]
                or not math.isfinite(change["suggested"])):
            raise ValueError(f"Inconsistent matching suggestion for {name}. Recalculate first.")
    inputs = particles.freeze_vm_inputs(context, run, state, folder)
    inputs["beam"] = deepcopy(state["control"].get("sdds_beam"))
    inputs["segment_k1"] = {n: float(lattice[n]["K1"]) for n in sorted(quads)}
    inputs["upstream_k1"] = {n: float(lattice[n]["K1"]) for n in model.names[:ref]
                             if lattice[n]["TYPE"].upper() == "QUAD"}
    return state, ref, inputs


def _bmag(row, target):
    if row["beta"] is not None:
        return mismatch(TwissTarget(row["beta"], row["alpha"]), target)
    return None


def _stage(section, state, folder, ref, result, cancelled):
    cen, sigma = particles.run_particle_tracking(section, state, folder, cancelled)
    counts = cen["Particles"]
    if counts[ref] <= 0:
        raise ValueError("No particles reached the matching entrance.")
    maps = particles._segment_maps(section, state, folder, ref, cen, cancelled)
    profiles = particles.compare_tracking_profiles(state, cen, sigma, maps, ref)
    distances = np.asarray(cen["s"][ref:]) - cen["s"][ref]
    boundaries = [r for r in result.candidate["x"] if r["edge"] != "interior"]
    if len(boundaries) != len(distances) or not np.allclose(
            [r["s_m"] for r in boundaries], distances, rtol=0, atol=1e-7):
        raise ValueError("VM and matching boundary positions differ.")
    stage = dict(s_m=distances.tolist(), particles=int(counts[ref]), lost=int(counts[ref]-counts[-1]),
                 transmission=100*float(counts[-1])/counts[ref], pc=float(cen["pCentral"][ref]),
                 target_mev=MASS_MEV*(math.hypot(1, cen["pCentral"][-1])-1))
    for p, offset in (("x", 0), ("y", 2)):
        curves = profiles[p+"plane"]["curves"]
        rows = curves["tracking"][ref:]
        first, last = rows[0], rows[-1]
        peak = max((i for i, row in enumerate(rows) if row["rms_mm"] is not None),
                   key=lambda i: rows[i]["rms_mm"])
        # Either a position or an angle dependence on momentum changes the
        # projected ellipse. Suppress only this plane's 2D target comparison.
        dispersion = maps[-1, offset:offset+2, 5]
        dispersive = bool(np.any(np.abs(dispersion) > 1e-9))
        stage[p] = dict(
            beta=last["beta"], alpha=last["alpha"], rms_mm=last["rms_mm"], norm_um=last["norm_um"],
            growth_pct=100*(last["norm_um"]/first["norm_um"]-1) if last["norm_um"] else None,
            peak_mm=rows[peak]["rms_mm"], peak_m=float(distances[peak]),
            peak_at=boundaries[peak]["element"]+" "+boundaries[peak]["edge"],
            dispersion=dispersion.tolist() if dispersive else None,
            bmag=None if dispersive else _bmag(last, result.target_twiss[p]),
            entrance={k: first[k] for k in ("beta", "alpha", "norm_um", "rms_mm")},
            tracking=[row["rms_mm"] for row in rows],
            **{key: [row["rms_mm"] for row in curves[key]] for key in particles.LINEAR})
    return stage, sigma[ref]


def verify_tracking(context, model, result, cancelled=lambda: False):
    """Replay from the injector twice, using only the matching segment's frozen K1 values."""
    try:
        with tempfile.TemporaryDirectory(prefix="matching_tracking_") as tmp:
            folder = Path(tmp)
            state, ref, inputs = _prepare(context, model, result, folder)
            section = SimpleNamespace(backend=model.backend, names=state["usedline"])
            before, first = _stage(section, state, folder, ref, result, cancelled)
            for name, change in result.magnets.items():
                state["lattice"][name]["K1"] = str(change["suggested"])
            after, second = _stage(section, state, folder, ref, result, cancelled)
    except InterruptedError as exc:
        raise Cancelled("Tracking cancelled") from exc
    if (before["particles"] != after["particles"] or not math.isclose(before["pc"], after["pc"], rel_tol=1e-12)
            or not np.allclose(first, second, rtol=1e-9, atol=1e-18)):
        raise ValueError("Particle beam changed at the matching entrance. Cannot compare these runs.")
    model.assert_unchanged(result.model["fingerprint"])
    energy = result.initial["energy_mev"]
    entrance = dict(vm_mev=MASS_MEV*(math.hypot(1, before["pc"])-1), solver_mev=energy)
    for p in "xy":
        initial = result.initial["planes"][p]
        beam = before[p]["entrance"]
        norm = initial["emittance"]*momentum(energy)/MASS_MEV*1e6
        entrance[p] = dict(bmag=_bmag(beam, TwissTarget(initial["beta"], initial["alpha"])),
                           emit_delta_pct=100*(beam["norm_um"]/norm-1))
    inputs["suggested_k1"] = {n: float(state["lattice"][n]["K1"]) for n in inputs["segment_k1"]}
    return dict(schema="matching_tracking_v1", created_at=datetime.now(timezone.utc).isoformat(),
                record_id=result.record_id, fingerprint=result.model["fingerprint"],
                vm_run=inputs.pop("vm_run"), inputs=inputs, entrance=entrance,
                entrance_covariance=first.tolist(), before=before, after=after)


def optimize_tracking(context, model, result, options, cancelled=lambda: False, progress=lambda row: None):
    """Run a read-only local search with a single frozen VM injector observation."""
    from .algorithms.matching_blackbox import search
    from .matching import MagnetLimit

    def check():
        if cancelled():
            raise Cancelled("Tracking optimization cancelled")

    check()
    current = {n: m["current"] for n, m in result.magnets.items()}
    seed = {n: m["suggested"] for n, m in result.magnets.items()}
    bounds = {n: MagnetLimit(**limit).bounds(current[n]) for n, limit in result.request["magnets"].items()}
    with tempfile.TemporaryDirectory(prefix="matching_blackbox_") as tmp:
        folder = Path(tmp)
        state, ref, inputs = _prepare(context, model, result, folder)
        section = SimpleNamespace(backend=model.backend, names=state["usedline"])
        reference = covariance = None

        def evaluate(k1):
            nonlocal reference, covariance
            check()
            model.assert_unchanged(result.model["fingerprint"])
            for name, value in k1.items():
                state["lattice"][name]["K1"] = str(value)
            stage, sigma = _stage(section, state, folder, ref, result, cancelled)
            if reference is None:
                reference, covariance = stage, sigma.copy()
            elif (stage["particles"] != reference["particles"]
                  or not math.isclose(stage["pc"], reference["pc"], rel_tol=1e-12)
                  or not np.allclose(sigma, covariance, rtol=1e-9, atol=1e-18)):
                raise ValueError("Particle beam changed at the matching entrance. Search aborted.")
            return stage

        def notify(row):
            check()
            progress(row)

        try:
            report = search(options, current, seed, bounds, result.request["envelope_m"], evaluate, notify)
        except InterruptedError as exc:
            raise Cancelled("Tracking optimization cancelled") from exc
        check()
        model.assert_unchanged(result.model["fingerprint"])
        report.update(schema="matching_blackbox_v1", created_at=datetime.now(timezone.utc).isoformat(),
                      record_id=result.record_id, fingerprint=result.model["fingerprint"], inputs=inputs,
                      particles=reference["particles"], pc=reference["pc"], entrance_covariance=covariance.tolist(),
                      target=result.request["target"], tolerance=result.request["tolerance"],
                      target_twiss={p: dict(beta=t.beta, alpha=t.alpha) for p, t in result.target_twiss.items()})
        return report
