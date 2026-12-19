"""Read-only target comparisons. No beam or machine state is read on replay."""
import math

from .matching_model import MASS_MEV, momentum


def _normalized(twiss, energy):
    if energy is None:
        return None
    return twiss["emittance"] * momentum(energy) / MASS_MEV * 1e6


def target_rows(result, comparison):
    """Columns are target, linear solver, VM tracking and remeasurement."""
    report = result.tracking
    after = report["after"]
    measured = comparison["planes"] if comparison else {}
    energy = comparison["energy_mev"] if comparison else None
    rows = []
    for p, target in result.target_twiss.items():
        model = result.candidate[p][-1]
        tracked = after[p]
        check = measured.get(p, {})
        actual = check.get("measured")
        # Design RMS is scaled to the input normalized emittance. Custom
        # targets constrain only ellipse shape, so have no specified size.
        design_rms = (result.design[p][-1]["sigma_m"] * 1000
                      if result.request.get("target_twiss") is None else None)
        for label, key in (("β [m]", "beta"), ("α", "alpha")):
            rows.append((f"{p.upper()} {label}", getattr(target, key), model[key], tracked[key],
                         actual[key] if actual else None))
        rows.extend([
            (f"{p.upper()} Bmag", 1., result.diagnostics["after_bmag"][p], tracked["bmag"],
             check.get("bmag") if actual and tracked["dispersion"] is None else None),
            (f"{p.upper()} RMS [mm]", design_rms, model["sigma_m"]*1000, tracked["rms_mm"],
             math.sqrt(actual["beta"]*actual["emittance"])*1000 if actual else None),
            (f"{p.upper()} εₙ [µm]", None, _normalized(model, model.get("energy_mev")),
             tracked["norm_um"], _normalized(actual, energy) if actual else None),
        ])
    rows.extend([
        ("Energy [MeV]", None if result.request.get("target_twiss") else result.design["x"][-1].get("energy_mev"),
         result.candidate["x"][-1].get("energy_mev"), after.get("target_mev"), energy),
        ("Transmission [%]", None, None, after["transmission"], None),
    ])
    return rows


def _change(value, reference):
    return "—" if value is None or not reference else f"{100*(value/reference-1):+.3g}%"


def comparison_notes(result, comparison):
    """Keep model, conversion and actual-setting differences explicit."""
    report = result.tracking
    after = report["after"]
    residuals = []
    for p in "xy":
        plane = after[p]
        key = "linear6" if plane["dispersion"] is not None else "linear2"
        delta = _change(plane["rms_mm"], plane[key][-1])
        residuals.append(f"{p.upper()} vs {key[-1]}D {delta}")
    growth, peaks = [], []
    for p in "xy":
        change = after[p]["growth_pct"]
        growth.append("—" if change is None else f"{change:+.3g}%")
        peak = after[p]["peak_mm"]
        limit = result.request["envelope_m"].get(p)
        peaks.append(f"{peak:.4g}" + (f" (limit {1000*limit:.4g})" if limit else ""))
    notes = [f"Projected Δεₙ from entry X/Y {' / '.join(growth)} · Boundary peaks [mm] {' / '.join(peaks)}",
             "RMS with the same VM input · Tracking " + " / ".join(residuals)]
    if not comparison:
        notes.append("No remeasurement. Linear uses the solver input. Tracking uses the VM beam.")
        return notes
    kind = {"measured": "Direct", "remeasurement_transport": "Transported",
            "combined_transport": "Combined reconstruction"}[comparison["kind"]]
    actual = comparison["measurement"]["overrides"]
    expected = report["inputs"]["suggested_k1"]
    missing, changed = [], []
    for name, value in expected.items():
        k = actual.get(name, {}).get("K1")
        if k is None:
            missing.append(name)
        elif not math.isclose(float(k), value, rel_tol=1e-9, abs_tol=1e-12):
            changed.append(f"{name} {float(k)-value:+.4g}")
    if changed:
        notes.append("Executed − suggested K1 [m⁻²] · " + ", ".join(changed))
    if missing:
        notes.append("Unconfirmed segment K1 · " + ", ".join(missing))
    planes = "/".join(p.upper() for p in "xy" if comparison["planes"][p]["measured"])
    settings = "K1 differs or incomplete" if changed or missing else "Segment K1 agrees"
    notes.insert(2, f"{kind} · {planes} · {settings} · Remeasurement Bmag limit {1+comparison['tolerance']:.5g}")
    return notes


def history_rows(result, other):
    """Only compare the same physical boundaries, model and Twiss targets."""
    if not other.tracking:
        raise ValueError("This archive has no particle verification.")
    for key in ("machine", "backend", "line"):
        if result.request["measurement"][key] != other.request["measurement"][key]:
            raise ValueError("The machine, backend or model line differs.")
    if (result.model["fingerprint"] != other.model["fingerprint"] or result.start != other.start
            or result.request["target"] != other.request["target"] or result.target_twiss != other.target_twiss):
        raise ValueError("Select the same model, matching segment and Twiss target.")
    new, old = result.tracking, other.tracking
    inputs, previous = new["inputs"], old["inputs"]
    differences = []
    for key, label in (("beam", "beam settings"), ("upstream_k1", "upstream K1"), ("rf", "RF"),
                       ("charge", "charge"), ("segment_k1", "baseline K1"), ("suggested_k1", "suggested K1")):
        if inputs[key] != previous[key]:
            differences.append(label)
    if sorted(v["sha256"] for v in inputs["files"].values()) != sorted(
            v["sha256"] for v in previous["files"].values()):
        differences.append("particle/wake files")
    if (new["entrance_covariance"] != old["entrance_covariance"]
            or new["before"]["pc"] != old["before"]["pc"]
            or new["before"]["particles"] != old["before"]["particles"]):
        differences.append("VM entrance")
    rows = []
    for label, key in (("β [m]", "beta"), ("α", "alpha"), ("Bmag", "bmag"), ("RMS [mm]", "rms_mm"),
                       ("εₙ [µm]", "norm_um"), ("Δεₙ vs entry [%]", "growth_pct"), ("Peak RMS [mm]", "peak_mm")):
        rows.append((label, *(report["after"][p][key] for p in "xy" for report in (old, new))))
    return rows, differences
