#!/usr/bin/env python3
"""V3.21. Horizontal mismatch at QT06 and its downstream consequences on HALF ALL_MAIN."""
import argparse
from concurrent.futures import ProcessPoolExecutor
from copy import deepcopy
import csv
from functools import partial
from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from scripts import validate_matching_chromatic as source
from scripts import validate_matching_uncertainty as study

chain, v2, two = source.chain, source.v2, source.two
SCREENS = ("PRF10", "PRF11", "PRF12", "PRF13", "PRF14")
END = "WSEP1"
GOALS = (1.01, 1.02, 1.03)
PHASES = tuple(range(0, 360, 45))
CHECK_ANGLE = 282  # Near the PRF11 variance maximum inferred from the eight directions.
CLEAR_RADIUS_MM = 16.5  # Diagnostic at observed stations only, no clipping.
PLANES = (("x", 0), ("y", 2))
GROUPS = ("D", "linear", "T29-4")


def normalizer(beta, alpha):
    """Map unit normalized phase space to (x, x')."""
    if beta <= 0 or not np.isfinite([beta, alpha]).all():
        raise ValueError("Invalid Twiss parameters")
    return np.array([[beta, 0.], [-alpha, 1.]])/np.sqrt(beta)


def squeeze(bmag, angle):
    """Positive square root of the normalized unit-determinant covariance."""
    if bmag < 1 or not np.isfinite([angle, bmag]).all():
        raise ValueError("Invalid mismatch")
    c, s = np.cos(np.deg2rad(angle)), np.sin(np.deg2rad(angle))
    return (np.sqrt((bmag+1)/2)*np.eye(2)
            + np.sqrt((bmag-1)/2)*np.array([[c, s], [s, -c]]))


def matched(beam, target):
    """Set both projected Twiss ellipses to design, retaining charge, orbit and emittances."""
    result = beam.copy()
    for plane, j in PLANES:
        u = beam[j:j+2]
        mean = u.mean(axis=1, keepdims=True)
        tw = v2.tracking._moments(np.cov(u, bias=True), 1.)
        design = normalizer(target[plane+"_design_beta"], target[plane+"_design_alpha"])
        transform = design@np.linalg.inv(normalizer(tw["beta"], tw["alpha"]))
        result[j:j+2] = mean+transform@(u-mean)
    return result


def vary(beam, design, bmag, angle):
    result = beam.copy()
    mean = beam[:2].mean(axis=1, keepdims=True)
    result[:2] = mean+(design@squeeze(bmag, angle)@np.linalg.inv(design))@(beam[:2]-mean)
    return result


def propagate(model, state, folder, beam):
    line = SimpleNamespace(backend=model.backend, names=state["usedline"])
    v2.write_beam(folder/"beam.sdds", beam)
    cen, sig = v2.tracking.run_particle_tracking(line, state, folder, lambda: False)
    if min(cen["Particles"][1:]) != beam.shape[1]:
        raise ValueError("Beam lost particles, revisit paired comparisons")
    return line, cen, sig


def prepare(root, parents):
    main = chain.isolated_model(root, line_name="ALL_MAIN")
    start = main.names.index("QT06")
    names = main.names[start:]
    if names[-1] != END or tuple(n for n in names if n.startswith("PRF")) != SCREENS:
        raise ValueError("Unexpected downstream route")
    optics = main.backend.get_optics_profile(main.names[0], main.names[-1], seq="ent2exit", twiss_only=True)
    design = optics[start+1:]
    if [r["element_name"] for r in design] != names:
        raise ValueError("Design and tracking boundaries differ")
    manifest = dict(model=main.fingerprint, groups={}, names=names)
    fields = ("element_name", "s_m", "beta_x_m", "alpha_x", "beta_y_m", "alpha_y",
              "dx_m", "dxp_rad", "dy_m", "dyp_rad")
    source.env.write_table(root/"design.csv", [{k: row[k] for k in fields} for row in design])
    for group in GROUPS:
        beam, pc, target, state = study.parent(parents, group)
        for p, _ in PLANES:
            np.testing.assert_allclose([design[0][f"beta_{p}_m"], design[0][f"alpha_{p}"]],
                                       [target[p+"_design_beta"], target[p+"_design_alpha"]], rtol=1.e-9)
        if state["usedline"][1:] != main.names[main.names.index("QT02"):start+1]:
            raise ValueError("Upstream line differs between routes")
        state["lattice"]["OUT"] = dict(main.elements["PRF10"], NAME="OUT", FILENAME="out.sdds", DISABLE="0")
        state["usedline"].append("OUT")
        with tempfile.TemporaryDirectory(dir=root) as tmp:
            _, cen, sig = propagate(main, state, Path(tmp), beam)
            entrance = v2.load_beam(Path(tmp)/"out.sdds")
            np.testing.assert_allclose(sig[-1, :4, :4], np.cov(entrance[:4], bias=True), atol=1.e-20, rtol=1.e-9)
            np.testing.assert_allclose(cen["pCentral"][-1], pc, rtol=1.e-12)
        reference = matched(entrance, target)
        np.save(root/f"input_{group}.npy", reference)
        downstream = dict(state, usedline=["C", *names[1:]], lattice=deepcopy(main.elements))
        downstream["lattice"]["C"] = state["lattice"]["C"]
        for name in names[1:]:
            el = downstream["lattice"][name]
            if el["TYPE"] == "WATCH":
                el["DISABLE"] = "1"
        two.fb.save(root/f"section_{group}.json", downstream)
        manifest["groups"][group] = dict(particles=beam.shape[1], pc=pc, charge=float(state["lattice"]["C"]["TOTAL"]),
                                         orbit=reference[:4].mean(axis=1).tolist(),
                                         sigma_delta=reference[5].std()/pc)
    two.fb.save(root/"inputs.json", manifest)


def label(task):
    group, goal, phase = task
    return f"{group}_{goal:.2f}_{phase:03d}"


def track(task, root):
    group, goal, phase = task
    meta = two.read(root/"inputs.json")
    state = two.read(root/f"section_{group}.json")
    with (root/"design.csv").open() as stream:
        design = next(csv.DictReader(stream))
    a = normalizer(float(design["beta_x_m"]), float(design["alpha_x"]))
    ref = np.load(root/f"input_{group}.npy")
    u = vary(ref, a, goal, phase)
    with tempfile.TemporaryDirectory(dir=root) as tmp:
        folder = Path(tmp)
        model = chain.isolated_model(folder, line_name="ALL_MAIN")
        model.assert_unchanged(meta["model"])
        line, cen, sig = propagate(model, state, folder, u)
        orbit = chain.columns(folder/"tracking.cen", ("Cx", "Cy"))
        if goal == 1.:
            maps = v2.tracking._segment_maps(line, state, folder, 1, cen, lambda: False)
            np.save(root/f"maps_{group}.npy", maps)
        if cen["ElementName"][2:] != meta["names"][1:]:
            raise ValueError("Incorrect route")
        np.testing.assert_allclose(sig[1, :4, :4], np.cov(u[:4], bias=True), atol=1.e-20, rtol=1.e-9)
        np.savez(root/f"{label(task)}.npz", sig=sig[1:], pc=cen["pCentral"][1:], s=cen["s"][1:],
                 orbit=np.array([orbit["Cx"][1:], orbit["Cy"][1:]]))
    print("tracked", label(task), flush=True)


CONTROLS = ("centered", "no_csr", "no_rad", "mono", "mono_centered")


def control_beam(beam, state, mode):
    """Matched D diagnostics, one change at a time. No changes to the VM files."""
    if mode not in CONTROLS:
        raise ValueError("Invalid control")
    x = beam.copy()
    section = deepcopy(state)
    if mode in ("centered", "mono_centered"):
        x[:4] -= x[:4].mean(axis=1, keepdims=True)
    if mode in ("mono", "mono_centered"):
        x[5] = float(section["control"]["run_setup"]["p_central"])
    if mode != "centered":
        for name in section["usedline"]:
            el = section["lattice"][name]
            if el["TYPE"] == "CSRDRIFT":
                section["lattice"][name] = dict(NAME=name, TYPE="DRIF", L=el["L"])
            if el["TYPE"] == "CSRCSBEND":
                el["CSR"] = "0"
                if mode != "no_csr":
                    el.update(SYNCH_RAD="0", ISR="0")
    return x, section


def control(mode, root):
    beam, section = control_beam(np.load(root/"input_D.npy"), two.read(root/"section_D.json"), mode)
    with tempfile.TemporaryDirectory(dir=root) as tmp:
        folder = Path(tmp)
        model = chain.isolated_model(folder, line_name="ALL_MAIN")
        model.assert_unchanged(two.read(root/"inputs.json")["model"])
        _, cen, sig = propagate(model, section, folder, beam)
        np.savez(root/f"{mode}.npz", sig=sig[1:], pc=cen["pCentral"][1:], s=cen["s"][1:])
    print("control", mode, flush=True)


def tags(group, root):
    """Measure how particles labeled by their entrance delta enter downstream moments."""
    x = np.load(root/f"input_{group}.npy")
    section = two.read(root/f"section_{group}.json")
    pc = float(section["control"]["run_setup"]["p_central"])
    delta = x[5]/pc-1
    section["lattice"]["STARTID"] = dict(section["lattice"][SCREENS[0]], NAME="STARTID",
                                         FILENAME="start.out", DISABLE="0")
    section["usedline"].insert(1, "STARTID")
    for aperture in ("ES02", "ES03"):
        name = "W"+aperture
        section["lattice"][name] = dict(section["lattice"][SCREENS[0]], NAME=name,
                                        FILENAME=name+".out", DISABLE="0")
        section["usedline"].insert(section["usedline"].index(aperture), name)
    for name in (*SCREENS, END):
        section["lattice"][name].update(DISABLE="0", FILENAME=name+".out", MODE="coord")
    rows = []
    with tempfile.TemporaryDirectory(dir=root) as tmp:
        folder = Path(tmp)
        model = chain.isolated_model(folder, line_name="ALL_MAIN")
        model.assert_unchanged(two.read(root/"inputs.json")["model"])
        _, cen, sig = propagate(model, section, folder, x)
        entry = chain.columns(folder/"start.out", ("p", "particleID"))
        np.testing.assert_array_equal(entry["particleID"], np.arange(1, len(delta)+1))
        np.testing.assert_allclose(entry["p"], x[5], rtol=1.e-12)
        keep = [i for i, n in enumerate(cen["ElementName"]) if i >= 2 and n not in ("WES02", "WES03")]
        with np.load(root/f"{label((group, 1., 0))}.npz") as baseline:
            np.testing.assert_allclose(sig[keep], baseline["sig"], rtol=1.e-8, atol=1.e-18)
        ever_outside = np.zeros(len(delta), dtype=bool)
        for name in ("QT06", "WES02", *SCREENS[:3], "WES03", *SCREENS[3:], END):
            i = 2 if name == "QT06" else cen["ElementName"].index(name)
            block = x[:4]
            if name != "QT06":
                fields = ("x", "xp", "y", "yp")
                data = chain.columns(folder/(name+".out"), (*fields, "particleID"))
                ids = np.array(data["particleID"])
                idx = np.argsort(ids)
                np.testing.assert_array_equal(ids[idx], np.arange(1, len(ids)+1))
                block = np.array([data[k] for k in fields])[:, idx]
            np.testing.assert_allclose(np.cov(block, bias=True), sig[i, :4, :4], atol=1.e-18, rtol=1.e-8)
            power = (block[0]-block[0].mean())**2
            radius_mm = np.hypot(block[0], block[2])*1000
            outside = radius_mm > CLEAR_RADIUS_MM
            ever_outside |= outside
            for threshold in (-.008, -.02):
                tail = delta < threshold
                core = block[:2, ~tail]
                emit = np.sqrt(np.linalg.det(np.cov(core, bias=True)))*cen["pCentral"][i]*1.e6
                rows.append(dict(group=group, station=name, delta_cut_pct=threshold*100,
                                 tail_particles=int(tail.sum()), tail_pct=100*tail.mean(),
                                 tail_variance_pct=100*power[tail].sum()/power.sum(),
                                 max_r_mm=radius_mm.max(), outside_particles=int(outside.sum()),
                                 outside_tail_particles=int((outside & tail).sum()),
                                 outside_variance_pct=100*power[outside].sum()/power.sum(),
                                 ever_outside_particles=int(ever_outside.sum()),
                                 ever_outside_variance_pct=100*power[ever_outside].sum()/power.sum(),
                                 rest_rms_mm=1000*core[0].std(), rest_emit_um=emit))
    return rows


def moments(sig, pc):
    """Projected moments, including dispersion. Emittance normalized by central momentum."""
    result = {}
    for p, j in PLANES:
        cov = sig[:, j:j+2, j:j+2]
        emit = np.sqrt(np.linalg.det(cov))
        if not np.all(np.isfinite(emit) & (emit > 0)):
            raise ValueError("Degenerate projected covariance")
        result[f"rms_{p}_mm"] = 1.e3*np.sqrt(cov[:, 0, 0])
        result[f"emit_{p}_um"] = pc*emit*1.e6
        result[f"beta_{p}_m"] = cov[:, 0, 0]/emit
        result[f"alpha_{p}"] = -cov[:, 0, 1]/emit
    return result


def ideal_limit(tolerance):
    """Largest Bmag guaranteeing a symmetric fractional RMS tolerance in 2D linear optics."""
    if not np.isfinite(tolerance) or tolerance < 0:
        raise ValueError("Invalid fractional tolerance")
    ratio = (1+tolerance)**2
    return (ratio+1/ratio)/2


def check_input(m, design, goal):
    """Recover the mismatch from the tracked moments at the start of the section."""
    for p, _ in PLANES:
        a = normalizer(float(design[f"beta_{p}_m"]), float(design[f"alpha_{p}"]))
        actual = normalizer(m[f"beta_{p}_m"][0], m[f"alpha_{p}"][0])
        relative = np.linalg.solve(a, actual)
        measured = np.sum(relative**2)/2
        np.testing.assert_allclose(measured, goal if p == "x" else 1., rtol=1.e-9)


def jobs():
    for group in GROUPS:
        yield group, 1., 0
        for goal in GOALS:
            for phase in PHASES:
                yield group, goal, phase
        yield group, 1.02, CHECK_ANGLE


def report(root):
    with (root/"design.csv").open() as stream:
        design = list(csv.DictReader(stream))
    names = [r["element_name"] for r in design]
    screens = [names.index(n) for n in SCREENS]
    s = np.array([float(r["s_m"]) for r in design])
    s -= s[0]
    beta = np.array([float(r["beta_x_m"]) for r in design])
    a = normalizer(beta[0], float(design[0]["alpha_x"]))
    cases, stations, controls = [], [], []
    for task in jobs():
        group, goal, angle = task
        with np.load(root/f"{label(task)}.npz") as data:
            np.testing.assert_allclose(data["s"], s, atol=1.e-9, rtol=0)
            m = moments(data["sig"], data["pc"])
            orbit = 1000*data["orbit"]
        check_input(m, design[0], goal)
        if goal == 1.:
            ref = m
            row = np.load(root/f"maps_{group}.npy")[:, 0, :2]@a
            np.testing.assert_allclose((row**2).sum(axis=1), beta, rtol=1.e-8)
        linear = ((row@squeeze(goal, angle))**2).sum(axis=1)
        delta = {k+"_pct": 100*(v/ref[k]-1) for k, v in m.items() if not k.startswith("alpha")}
        beat = 100*(linear/beta-1)
        stamp = dict(group=group, bmag=goal, angle_deg=angle)
        case = dict(stamp, beta_x0_m=m["beta_x_m"][0], alpha_x0=m["alpha_x"][0],
                    max_linear_beta_error_pct=max(abs(beat[1:])))
        for k, (p, _) in enumerate(PLANES):
            rms = m[f"rms_{p}_mm"]
            envelope = abs(orbit[k])+3*rms
            worst = max(screens, key=lambda i: abs(delta[f"rms_{p}_mm_pct"][i]))
            case.update({
                f"worst_screen_{p}": names[worst],
                f"worst_screen_{p}_pct": abs(delta[f"rms_{p}_mm_pct"][worst]),
                f"peak_{p}_mm": max(rms[1:]),
                f"peak_{p}_pct": 100*(max(rms[1:])/max(ref[f"rms_{p}_mm"][1:])-1),
                f"envelope_{p}_mm": max(envelope[1:]),
                f"envelope_{p}_s_m": s[1+np.argmax(envelope[1:])],
                f"max_projected_beta_change_{p}_pct": max(abs(delta[f"beta_{p}_m_pct"][1:])),
                f"end_emit_{p}_pct": delta[f"emit_{p}_um_pct"][-1],
            })
        cases.append(case)
        for i in [0, *screens, len(names)-1]:
            stations.append(dict(stamp, station=names[i], s_m=s[i], orbit_x_mm=orbit[0, i],
                                 orbit_y_mm=orbit[1, i], linear_beta_x_m=linear[i],
                                 linear_beta_error_pct=beat[i],
                                 **{k: v[i] for k, v in {**m, **delta}.items()}))
    for mode in ("D_1.00_000", *CONTROLS):
        with np.load(root/f"{mode}.npz") as data:
            np.testing.assert_allclose(data["s"], s, atol=1.e-9, rtol=0)
            m = moments(data["sig"], data["pc"])
            controls.append(dict(mode=mode, **{k: v[-1] for k, v in m.items()}))
    for name, rows in (("cases", cases), ("stations", stations), ("controls", controls)):
        source.env.write_table(root/f"{name}.csv", rows)
    summary = {}
    for b in GOALS:
        selected = [r for r in cases if r["bmag"] == b and r["angle_deg"] in PHASES]
        shifts = [r["worst_screen_x_pct"] for r in selected]
        summary[b] = dict(trials=len(selected), best_pct=min(shifts), worst_pct=max(shifts),
                          within_pct={t: sum(int(v <= t) for v in shifts) for t in (5, 10, 15)},
                          screens_and_exit_emit_within_10_pct=sum(
                              int(r["worst_screen_x_pct"] <= 10 and abs(r["end_emit_x_pct"]) <= 10)
                              for r in selected))
    two.fb.save(root/"report.json", dict(inputs=two.read(root/"inputs.json"), screens=summary,
                                         extra_checks=[r for r in cases if r["angle_deg"] == CHECK_ANGLE],
                                         ideal_bmag={t: ideal_limit(t/100) for t in (5, 10, 15)}))
    return stations, controls


def plot(root, stations, controls):
    from matplotlib.figure import Figure

    fig = Figure(figsize=(12, 7.5), layout="constrained")
    (screens, phases), (tails, diagnostic) = fig.subplots(2, 2)
    blue, green, orange = "#235ca4", "#007c74", "#b85018"
    for ax in (screens, phases, tails, diagnostic):
        ax.spines[["top", "right"]].set_visible(False)
        ax.set_axisbelow(True)
        ax.grid(axis="y", color="#e1e8ed")
    points = (*SCREENS, END)
    x = np.arange(len(points))
    for j, (b, color) in enumerate(zip(GOALS, (blue, green, orange))):
        values = [max(abs(r["rms_x_mm_pct"]) for r in stations if r["station"] == name
                      and r["bmag"] == b and r["angle_deg"] in PHASES) for name in points]
        screens.bar(x+.26*(j-1), values, .25, label=f"{b:.2f}", color=color)
    screens.set(xticks=x, xticklabels=points, ylabel="Max |Δσx| relative to matched (%)",
                title="A    Three input beams × eight mismatch directions", ylim=(0, 15))
    screens.legend(frameon=False, ncol=3, loc="upper right")
    phases.axhline(0, color="gray", lw=.8)
    for name, color in zip(("PRF11", "PRF12", END), (blue, green, orange)):
        values = {r["angle_deg"]: r["rms_x_mm_pct"] for r in stations
                  if r["station"] == name and r["bmag"] == 1.02 and r["group"] == "D"}
        angles = sorted(values)
        phases.plot(angles, [values[p] for p in angles], "o-", ms=4, label=name, color=color)
    phases.set(xticks=PHASES, ylabel="Δσx relative to matched (%)", xlabel="Mismatch direction φ (deg)",
               title="B    Same Bmag = 1.02, different α and β   /   D", ylim=(-11, 14))
    phases.legend(frameon=False, loc="upper left", ncol=3)
    with (root/"tails.csv").open() as stream:
        rows = list(csv.DictReader(stream))
    for cut, color in ((-.8, green), (-2., blue)):
        values = [float(r["tail_variance_pct"]) for r in rows
                  if r["group"] == "D" and float(r["delta_cut_pct"]) == cut
                  and r["station"] in ("QT06", *points)]
        tails.bar(np.arange(len(values)), values, .65, color=color, label=f"δ at QT06 < {cut:g}%")
    tails.set(xticks=range(7), xticklabels=["QT06", *points], ylabel="Share of horizontal variance (%)",
              title="C    Contribution of nested momentum tails   /   matched D", ylim=(0, 107))
    tails.legend(frameon=False, loc="upper left")
    values = [r["emit_x_um"] for r in controls]
    bars = diagnostic.bar(x, values, .7, color=[orange, blue, blue, blue, green, green])
    diagnostic.bar_label(bars, fmt="%.1f", padding=3)
    diagnostic.set(xticks=x, xticklabels=["Full", "Centered", "No CSR", "No rad.", "Mono¹", "Mono¹\ncentered"],
                   ylabel="Projected normalized εx (µm)", ylim=(0, 170),
                   xlabel="¹ Mono also disables radiation effects",
                   title="D    SEP1 exit   /   matched D")
    fig.suptitle("HALF   /   QT06 → SEP1     ·     Horizontal mismatch on ALL_MAIN", weight="bold", size=15)
    fig.savefig(root/"comparison.png", dpi=140)


def run(output, parents, workers):
    output.mkdir(parents=True, exist_ok=True)
    root = Path(tempfile.mkdtemp(prefix="half_v321_", dir=output.resolve()))
    print("Output", root, flush=True)
    with ProcessPoolExecutor(max_workers=workers) as pool:
        if parents is None:
            parents = root
            study.prepare(root, pool)
        prepare(root, parents)
        list(pool.map(partial(track, root=root), jobs()))
        list(pool.map(partial(control, root=root), CONTROLS))
        rows = [r for group in pool.map(partial(tags, root=root), GROUPS) for r in group]
        source.env.write_table(root/"tails.csv", rows)
    plot(root, *report(root))
    return root


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=Path(tempfile.gettempdir()))
    parser.add_argument("--parents", type=Path, help="Reuse upstream inputs from V3.11")
    parser.add_argument("--jobs", type=int, default=4)
    args = parser.parse_args()
    run(args.output, args.parents, args.jobs)
