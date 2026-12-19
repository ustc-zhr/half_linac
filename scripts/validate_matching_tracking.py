#!/usr/bin/env python3
"""V3.0 offline validation of HALF linear matching on original VM WATCH particles."""
import argparse
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict
import hashlib
import json
from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from scripts import validate_twiss_reconstruction as v2
from half_linac.src.apps.emit_measure import matching as match

CASES = {
    "QL": ("QL07", match.Point("QL12", "exit")),
    "QT": ("QT01", match.Point("QT06", "exit")),
    "RF": ("QL07", match.Point("QT01")),
    "ESA": ("QT01", match.Point("ENY", "exit")),
}


def source_data(base, start):
    cen = v2.chain.columns(base/"check.cen", ("ElementName", "pCentral", "Charge", "Particles"))
    i = cen["ElementName"].index("CHECK_"+start)
    beam = v2.load_beam(base/(start+".out"))
    if beam.shape[1] != cen["Particles"][i] or not np.isfinite(beam).all():
        raise ValueError("Incomplete WATCH sample at "+start)
    return beam, cen["pCentral"][i], cen["Charge"][i]


def prepare_model(base, folder, case):
    start, target = CASES[case]
    model = v2.chain.isolated_model(folder, line_name="ALL_ESA")
    state = json.loads((base/"check.json").read_text())
    if [n for n in state["usedline"] if not n.startswith("CHECK_")] != model.names:
        raise ValueError("Different validation and design routes")
    path = model.names[model.position(match.Point(start)):model.position(target)]
    overrides = {}
    for n in path:
        e = state["lattice"][n]
        if "K1" in e:
            overrides[n] = {"K1": float(e["K1"])}
        for key in ("L", "KICK", "VOLT", "PHASE", "FREQ", "ANGLE", "E1", "E2"):
            if float(e.get(key, 0)) != float(model.elements[n].get(key, 0)):
                raise ValueError(f"Different VM and model settings at {n}.{key}")
    return model, state, path, overrides


def solve(task):
    base, root, case = task
    folder = root/case
    folder.mkdir()
    start, target = CASES[case]
    model, _, path, overrides = prepare_model(base, folder, case)
    workflow = json.loads((base/"workflow.json").read_text())["matching"]
    group, = [g for g in workflow["magnet_groups"] if g[0] == start]
    if not set(group).issubset(path):
        raise ValueError("Matching group not contained in validation segment")
    beam, pc, _ = source_data(base, start)
    planes = {p: v2.chain.moments(beam[j:j+2]) for p, j in v2.chain.PLANES}
    energy = v2.chain.MASS_MEV*(np.hypot(pc, 1)-1)
    baseline = match.MeasurementBaseline(match.Point(start), energy, planes, "half", "vm", "ALL_ESA",
                                         overrides, same_state_declared=True)
    # Numerical search window only, not power supply or machine limits.
    limits = {}
    for n in group:
        k = overrides[n]["K1"]
        limits[n] = match.MagnetLimit(max(0., k-1) if k > 0 else k-1,
                                      min(0., k+1) if k < 0 else k+1, 1.)
    request = match.MatchingRequest(baseline, target, limits, tolerance=workflow["default_tolerance"],
        initial_evaluations=workflow["initial_evaluations"], max_evaluations=workflow["max_evaluations"])
    result = match.solve_matching(model, request)
    match.save_result(folder/"solution.json", result)
    print(case, result.status, result.diagnostics["evaluations"], result.diagnostics["before_bmag"],
          result.diagnostics["after_bmag"], flush=True)
    return case


def set_strengths(state, magnets, stage):
    if stage not in ("before", "after"):
        raise ValueError("Unknown matching stage")
    for name, change in magnets.items():
        if float(state["lattice"][name]["K1"]) != change["current"]:
            raise ValueError(f"Stale matching snapshot at {name}")
    if stage == "after":
        for name, change in magnets.items():
            state["lattice"][name]["K1"] = str(change["suggested"])


def track(task):
    base, root, case, stage = task
    folder = root/case/stage
    folder.mkdir()
    start, target = CASES[case]
    model, state, path, overrides = prepare_model(base, folder, case)
    solution, _ = match.load_result(root/case/"solution.json")
    model.assert_unchanged(solution.model["fingerprint"])
    if solution.request["measurement"]["overrides"] != overrides or solution.request["target"] != asdict(target):
        raise ValueError("Matching solution and tracking segment differ")
    set_strengths(state, solution.magnets, stage)
    # Track through all upstream apertures and RF from the same injector file.
    line = state["usedline"]
    end = line.index(target.element)+int(target.edge == "exit")
    state["usedline"] = line[:end]
    control = state["control"]
    control["sdds_beam"]["input"] = '"'+str((base/"input.sdds").resolve())+'"'
    for name in ("matrix_output", "twiss_output"):
        control.pop(name, None)
    for name in ("magnets", "bpm_centroid"):
        control["run_setup"].pop(name, None)
    section = SimpleNamespace(backend=model.backend, names=state["usedline"])
    cen, sig = v2.tracking.run_particle_tracking(section, state, folder, lambda: False)
    ref = cen["ElementName"].index("CHECK_"+start)
    first, pc, charge = source_data(base, start)
    charges = v2.chain.columns(folder/"tracking.cen", ("Charge",))["Charge"]
    np.testing.assert_allclose(charges[ref], charge, atol=0, rtol=1e-10)
    np.testing.assert_array_equal(v2.load_beam(folder/(start+".out")), first)
    np.testing.assert_allclose(cen["pCentral"][ref], pc, rtol=1e-12)
    if cen["Particles"][ref] != first.shape[1]:
        raise ValueError("Reference count changed")
    maps = v2.tracking._segment_maps(section, state, folder, ref, cen, lambda: False)
    indices = [ref]+[i for i in range(ref+1, len(sig)) if not cen["ElementName"][i].startswith("CHECK_")]
    if [cen["ElementName"][i] for i in indices[1:]] != path:
        raise ValueError("Tracking elements differ from matching path")
    linear = solution.current if stage == "before" else solution.candidate
    profiles = []
    for plane, j in v2.chain.PLANES:
        rows = [r for r in linear[plane] if r["edge"] != "interior"]
        cov6 = v2.tracking.build_linear_profiles(sig[ref], maps, j)["linear6"]
        for i, row in zip(indices, rows, strict=True):
            distance = cen["s"][i]-cen["s"][ref]
            np.testing.assert_allclose(row["s_m"], distance, atol=1e-8, rtol=0)
            name = cen["ElementName"][i]
            if i != ref and i != indices[-1] and row["element"] != name:
                raise ValueError("Linear and tracking profiles out of order")
            tracked = v2.tracking._moments(sig[i, j:j+2, j:j+2], cen["pCentral"][i])
            full = v2.tracking._moments(cov6[i-ref], cen["pCentral"][i])
            if tracked["beta"] is None or full["beta"] is None:
                raise ValueError(f"Invalid projected covariance at {name}")
            item = dict(case=case, stage=stage, plane=plane, element=row["element"], edge=row["edge"],
                        s_m=float(distance), particles=int(cen["Particles"][i]),
                        transmission_pct=float(100*cen["Particles"][i]/first.shape[1]),
                        model_beta=row["beta"], model_alpha=row["alpha"], model_rms_mm=row["sigma_m"]*1000,
                        model_norm_um=linear[plane][0]["emittance"]*pc*1e6)
            for prefix, data in (("linear6", full), ("tracking", tracked)):
                for key in ("beta", "alpha", "rms_mm", "norm_um"):
                    item[prefix+"_"+key] = float(data[key])
            if i == ref:
                for key in ("beta", "alpha", "rms_mm", "norm_um"):
                    np.testing.assert_allclose(item["tracking_"+key], item["model_"+key], rtol=1e-9, atol=1e-12)
            profiles.append(item)
    (folder/"profiles.json").write_text(json.dumps(profiles, allow_nan=False))
    print(case, stage, "particles", first.shape[1], profiles[-1]["particles"], flush=True)
    return profiles


def diagnostic(task):
    """After matching, vary one ingredient without using the result to tune K1."""
    base, root, case, variant = task
    folder = root/case/variant
    folder.mkdir()
    model, state, path, _ = prepare_model(base, folder, case)
    result, _ = match.load_result(root/case/"solution.json")
    set_strengths(state, result.magnets, "after")
    start = CASES[case][0]
    beam, pc, charge = source_data(base, start)
    if case == "RF":
        # Preserve the original RF arrival times and all upstream apertures.
        state["usedline"] = state["usedline"][:state["usedline"].index("QT01")]
        state["control"]["sdds_beam"]["input"] = '"'+str((base/"input.sdds").resolve())+'"'
        for name in ("twiss_output", "matrix_output"):
            state["control"].pop(name, None)
        remove = ["TRWAKEFILE", "WXCOLUMN", "WYCOLUMN"]
        if variant == "no_wakes":
            remove.extend(["ZWAKEFILE", "WZCOLUMN"])
        for name in set(path):
            element = state["lattice"][name]
            for key in remove:
                element.pop(key, None)
    else:
        state = v2.restart(state, start, pc, charge)
        state["usedline"] = ["C", *path]
        if variant == "mono":
            beam[5] = pc
        v2.write_beam(folder/"beam.sdds", beam)
    section = SimpleNamespace(backend=model.backend, names=state["usedline"])
    cen, sig = v2.tracking.run_particle_tracking(section, state, folder, lambda: False)
    if case == "RF":
        np.testing.assert_array_equal(v2.load_beam(folder/(start+".out")), beam)
    else:
        np.testing.assert_allclose(sig[1, :4, :4], np.cov(beam[:4], bias=True), atol=1e-20, rtol=1e-8)
    rows = []
    for p, j in v2.chain.PLANES:
        m = v2.tracking._moments(sig[-1, j:j+2, j:j+2], cen["pCentral"][-1])
        bmag = (match.mismatch(match.TwissTarget(m["beta"], m["alpha"]), result.target_twiss[p])
                if comparable(case, p) else None)
        rows.append(dict(case=case, variant=variant, plane=p, particles=int(cen["Particles"][-1]),
                         bmag_vs_design=bmag, **m))
    (folder/"diagnostic.json").write_text(json.dumps(rows, allow_nan=False))
    return rows


def diagnostics(base, root):
    return [(base, root, case, variant) for case in CASES for variant in
            (("no_transverse_wake", "no_wakes") if case == "RF" else ("restart", "mono"))]


def comparable(case, plane):
    # Matching uses 2D betatron Twiss. The ENY horizontal projection contains dispersion.
    return not (case == "ESA" and plane == "x")


def summarize(rows, solution):
    start, end = rows[0], rows[-1]
    case, stage, p = end["case"], end["stage"], end["plane"]
    target = solution.target_twiss[p]
    linear = (solution.current if stage == "before" else solution.candidate)[p]
    result = dict(case=case, stage=stage, plane=p, target_beta=target.beta, target_alpha=target.alpha,
                  tolerance=solution.request["tolerance"], particles_in=start["particles"],
                  particles_out=end["particles"], transmission_pct=end["transmission_pct"],
                  model_peak_with_quad_interiors_mm=1000*max(r["sigma_m"] for r in linear))
    for key in ("model", "linear6", "tracking"):
        for field in ("beta", "alpha", "rms_mm", "norm_um"):
            result[key+"_"+field] = end[key+"_"+field]
        peak = max(rows, key=lambda r: r[key+"_rms_mm"])
        result[key+"_peak_mm"] = peak[key+"_rms_mm"]
        result[key+"_peak_s_m"] = peak["s_m"]
        result[key+"_emit_growth_pct"] = 100*(end[key+"_norm_um"]/start[key+"_norm_um"]-1)
        twiss = match.TwissTarget(end[key+"_beta"], end[key+"_alpha"])
        result[key+"_bmag"] = (match.mismatch(twiss, target)
                                if key == "model" or comparable(case, p) else None)
    result["tracking_within_tolerance"] = (result["tracking_bmag"]-1 <= result["tolerance"]
                                            if comparable(case, p) else None)
    result["tracking_vs_model_rms_pct"] = (100*(end["tracking_rms_mm"]/end["model_rms_mm"]-1)
                                           if comparable(case, p) else None)
    result["tracking_vs_linear6_rms_pct"] = 100*(end["tracking_rms_mm"]/end["linear6_rms_mm"]-1)
    return result


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def collect(base, root):
    inputs = ["vm.json", "check.json", "workflow.json", "QL07.out", "QT01.out", "check.cen"]
    inputs += [p.name for p in sorted(base.glob("*.sdds"))]
    report = dict(sha256={n: digest(base/n) for n in inputs},
                  elegant=next(line.split(",")[0] for line in (base/"check.log").read_text().splitlines()
                               if "This is elegant" in line), cases={})
    profiles, summary, controls = [], [], []
    for case in CASES:
        solution, _ = match.load_result(root/case/"solution.json")
        report["cases"][case] = dict(status=solution.status, start=solution.start, target=solution.request["target"],
            model_fingerprint=solution.model["fingerprint"], magnets=solution.magnets,
            limits=solution.request["magnets"], energy_mev=solution.initial["energy_mev"],
            entrance=solution.initial["planes"], diagnostics=solution.diagnostics)
        for stage in ("before", "after"):
            rows = json.loads((root/case/stage/"profiles.json").read_text())
            profiles.extend(rows)
            for plane in "xy":
                selected = [r for r in rows if r["plane"] == plane]
                item = summarize(selected, solution)
                expected = solution.diagnostics[stage+"_bmag"][plane]
                np.testing.assert_allclose(item["model_bmag"], expected, atol=1e-12, rtol=1e-10)
                summary.append(item)
    for _, _, case, variant in diagnostics(base, root):
        for row in json.loads((root/case/variant/"diagnostic.json").read_text()):
            if variant == "restart":
                ref, = [s for s in summary if s["case"] == case and s["stage"] == "after"
                        and s["plane"] == row["plane"]]
                if row["particles"] != ref["particles_out"]:
                    raise ValueError("Restart particle count differs")
                for key in ("beta", "alpha", "norm_um", "rms_mm"):
                    np.testing.assert_allclose(row[key], ref["tracking_"+key], rtol=1e-7, atol=1e-11)
            controls.append(row)
    for name, rows in (("profiles", profiles), ("summary", summary), ("controls", controls)):
        v2.save_csv(root/(name+".csv"), rows)
    report.update(summary=summary, controls=controls)
    (root/"report.json").write_text(json.dumps(report, allow_nan=False, indent=2))
    return summary, profiles


def run(output, base, jobs):
    output.mkdir(exist_ok=True, parents=True)
    root = Path(tempfile.mkdtemp(prefix="matching_v30_", dir=output.resolve()))
    print("Output", root, flush=True)
    if base is None:
        base = root/"baseline"
        base.mkdir()
        v2.freeze(base)
    else:
        base = base.resolve()
        for name, expected in json.loads((base/"report.json").read_text())["sha256"].items():
            if digest(base/name) != expected:
                raise ValueError("Baseline input changed: "+name)
    with ProcessPoolExecutor(max_workers=jobs) as pool:
        list(pool.map(solve, [(base, root, case) for case in CASES]))
        list(pool.map(track, [(base, root, case, s) for case in CASES for s in ("before", "after")]))
        list(pool.map(diagnostic, diagnostics(base, root)))
    summary, profiles = collect(base, root)
    plot(root, summary, profiles)
    return root


def plot(folder, summary, profiles):
    from matplotlib.figure import Figure

    fig = Figure(figsize=(11, 7), layout="constrained")
    axes = fig.subplots(2, 2)
    names = ("QL07 to QL12", "QT01 to QT06", "QL07 to QT01   /   RF", "QT01 to ENY   /   Bend")
    for ax, case, title in zip(axes.flat, CASES, names, strict=True):
        for stage, key, label, ls, color in (
            ("before", "tracking", "Tracking before", ":", "#69798e"),
            ("after", "tracking", "Tracking after", "-", "#007969"),
            ("after", "model", "2D Matching after", "--", "#c24a19"),
            ("after", "linear6", "Linear 6D after", "-.", "#425db8"),
        ):
            if case != "ESA" and key == "linear6":
                continue
            rows = [r for r in profiles if r["plane"] == "x" and r["case"] == case and r["stage"] == stage]
            ax.plot([r["s_m"] for r in rows], [r[key+"_rms_mm"] for r in rows],
                    label=label, color=color, ls=ls, lw=1.9)
        ax.set_title(title, loc="left", fontweight="bold")
        row, = [r for r in summary if r["case"] == case and r["plane"] == "x" and r["stage"] == "after"]
        ax.set_title(f'End   {row["tracking_rms_mm"]:.3f} mm', loc="right", fontsize=10, color="#007969")
        ax.set(xlabel="Distance from matching entrance (m)", ylabel="Horizontal RMS (mm)")
        ax.set_ylim(bottom=0)
        ax.grid(axis="y", color="#e0e6eb")
        ax.spines[["top", "right"]].set_visible(False)
        ax.legend(loc="best", frameon=False, fontsize=8)
    fig.savefig(folder/"half_matching_tracking.png", dpi=150)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--baseline", type=Path, help="Reuse a completed V2.0 baseline")
    parser.add_argument("--output", type=Path, default=Path(tempfile.gettempdir()))
    parser.add_argument("--jobs", type=int, default=2)
    args = parser.parse_args()
    if args.jobs < 1:
        parser.error("jobs must be positive")
    run(args.output, args.baseline, args.jobs)
