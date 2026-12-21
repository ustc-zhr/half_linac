#!/usr/bin/env python3
"""V3.22. Offline HALF aperture sensitivity from QT06 exit to WSEP1."""
import argparse
from concurrent.futures import ProcessPoolExecutor
import csv
from functools import partial
from itertools import chain, product
from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from scripts import validate_matching_downstream as prior

SCREENS, END = prior.SCREENS, prior.END
RADII = {"r16.5": prior.CLEAR_RADIUS_MM, "r14": 14., "r20": 20., "es03": prior.CLEAR_RADIUS_MM,
         "transparent": 100.}
GRID_MODES = ("native", "r14", "r16.5", "r20")


def jobs():
    for mode in RADII:
        for task in prior.jobs():
            if task[1] == 1. or mode in GRID_MODES:
                yield mode, task


def insert_stops(state, mode):
    """Add thin circular collimators to a private tracking state, preserving original boundaries."""
    lattice, line = state["lattice"], state["usedline"]
    radius = str(RADII[mode]*.001)
    route, original, stops = [], [], {}
    for i, name in enumerate(line):
        if mode == "es03" and name == "ES03":
            stops[len(route)] = i
            route.append("TESTAP")
        original.append(len(route))
        route.append(name)
        if mode != "es03" and (i == 0 or float(lattice[name].get("L", 0)) > 0):
            stops[len(route)] = i
            route.append("TESTAP")
    if not stops or "TESTAP" in lattice:
        raise ValueError("Missing or conflicting aperture location")
    lattice["TESTAP"] = dict(NAME="TESTAP", TYPE="ECOL", X_MAX=radius, Y_MAX=radius)
    state["usedline"] = route
    return original, stops


def survivors(ids, n, expected):
    ids = np.asarray(ids)
    if (expected <= 0 or len(ids) != expected or len(np.unique(ids)) != expected or not np.all(ids == np.floor(ids))
            or min(ids) < 1 or max(ids) > n):
        raise ValueError("Invalid exit particle IDs")
    mask = np.zeros(n, dtype=bool)
    mask[ids.astype(int)-1] = True
    return mask


def track(job, inputs, root):
    mode, task = job
    group, goal, angle = task
    state = prior.two.read(inputs/f"section_{group}.json")
    meta = prior.two.read(inputs/"inputs.json")
    if state["usedline"] != ["C", *meta["names"][1:]]:
        raise ValueError("Unexpected route")
    with (inputs/"design.csv").open() as stream:
        design = list(csv.DictReader(stream))
    a = prior.normalizer(float(design[0]["beta_x_m"]), float(design[0]["alpha_x"]))
    beam = prior.vary(np.load(inputs/f"input_{group}.npy"), a, goal, angle)
    n = beam.shape[1]
    original, stops = insert_stops(state, mode)
    sample = mode == "r16.5" and (goal == 1. or angle == prior.CHECK_ANGLE)
    if sample:
        state["lattice"]["PRF11"].update(DISABLE="0", FILENAME="check.out", MODE="coord")
    state["lattice"][END].update(DISABLE="0", FILENAME="end.out", MODE="coord")
    with tempfile.TemporaryDirectory(dir=root) as tmp:
        folder = Path(tmp)
        model = prior.chain.isolated_model(folder, line_name="ALL_MAIN")
        model.assert_unchanged(meta["model"])
        line = SimpleNamespace(backend=model.backend, names=state["usedline"])
        prior.v2.write_beam(folder/"beam.sdds", beam)
        cen, sig = prior.v2.tracking.run_particle_tracking(line, state, folder, lambda: False)
        counts = np.array(cen["Particles"][1:], dtype=int)
        if counts[0] != n or counts[-1] <= 2 or np.any(np.diff(counts) > 0):
            raise ValueError("Invalid survival history")
        data = prior.chain.columns(folder/"end.out", ("particleID", "x", "xp", "y", "yp"))
        kept = survivors(data["particleID"], n, counts[-1])
        coords = np.array([data[k] for k in ("x", "xp", "y", "yp")])
        np.testing.assert_allclose(np.cov(coords, bias=True), sig[-1, :4, :4], atol=1.e-18, rtol=1.e-8)
        if sample:
            data = prior.chain.columns(folder/"check.out", ("particleID", "x"))
            i = line.names.index("PRF11")
            survivors(data["particleID"], n, counts[i])
            x = np.full(n, np.nan)
            x[np.array(data["particleID"], dtype=int)-1] = data["x"]
            np.testing.assert_allclose(np.nanvar(x), sig[i+1, 0, 0], atol=1.e-18, rtol=1.e-8)
            np.save(root/f"check_{prior.label(task)}.npy", x)
    positions = np.array(cen["s"][1:])[original]
    s = np.array([float(r["s_m"]) for r in design])
    np.testing.assert_allclose(positions, s-s[0], atol=1.e-9, rtol=0)
    np.testing.assert_allclose(sig[1, :4, :4], np.cov(beam[:4], bias=True), atol=1.e-18, rtol=1.e-9)
    lost = np.zeros(len(original), dtype=int)
    for i in np.flatnonzero(np.diff(counts))+1:
        if i not in stops:
            raise ValueError(f"Unexpected native loss at {line.names[i]}")
        lost[stops[i]] += counts[i-1]-counts[i]
    after = np.array(original)
    for index, boundary in stops.items():
        after[boundary] = max(index, after[boundary])
    np.testing.assert_array_equal(n-lost.cumsum(), counts[after])
    key = mode+"_"+prior.label(task)
    np.savez(root/f"{key}.npz", sig=sig[1:][original], pc=np.array(cen["pCentral"][1:])[original],
             lost=lost, kept=kept)
    print(key, int(lost.sum()), flush=True)


def mismatch(beta, alpha, target_beta, target_alpha):
    design = prior.normalizer(target_beta, target_alpha)
    relative = np.linalg.solve(design, prior.normalizer(beta, alpha))
    return np.sum(relative**2)/2


def measurements(root, inputs, mode, task, design, meta):
    """Evaluate the transmitted beam and look up the same particles at QT06."""
    group, bmag, angle = task
    beam = np.load(inputs/f"input_{group}.npy")
    n = beam.shape[1]
    if n != meta["groups"][group]["particles"]:
        raise ValueError("Reference and input particle counts differ")
    a = prior.normalizer(float(design[0]["beta_x_m"]), float(design[0]["alpha_x"]))
    u = prior.vary(beam, a, bmag, angle)
    path = inputs if mode == "native" else root
    prefix = "" if mode == "native" else mode+"_"
    with np.load(path/f"{prefix}{prior.label(task)}.npz") as data:
        sig, pc = data["sig"], data["pc"]
        if mode == "native":
            kept = np.ones(n, dtype=bool)
            lost = np.zeros(len(design), dtype=int)
        else:
            kept, lost = data["kept"], data["lost"]
    if mode == "transparent":
        with np.load(inputs/f"{prior.label(task)}.npz") as native:
            np.testing.assert_allclose(sig, native["sig"], rtol=1.e-8, atol=1.e-18)
            np.testing.assert_allclose(pc, native["pc"], rtol=1.e-12)
        if not kept.all():
            raise ValueError("Control aperture clipped particles")
    m = prior.moments(sig, pc)
    prior.check_input(m, design[0], bmag)
    np.testing.assert_allclose(sig[0, :4, :4], np.cov(u[:4], bias=True), atol=1.e-18, rtol=1.e-9)
    np.testing.assert_allclose(pc[0], meta["groups"][group]["pc"], rtol=1.e-12)
    np.testing.assert_equal(kept.sum(), n-lost.sum())
    tail = u[5]/pc[0]-1 < -.008
    before = prior.moments(np.cov(u[:4, kept], bias=True)[None], pc[0])
    stamp = dict(mode=mode, group=group, bmag=bmag, angle_deg=angle)
    case = dict(stamp, particles=n, lost=int(lost.sum()), transmission_pct=100*kept.mean(),
                tail_in=int(tail.sum()), tail_out=int((tail & kept).sum()))
    for p, _ in prior.PLANES:
        key = f"emit_{p}_um"
        case[f"input_{key}"] = m[key][0]
        case[f"survivor_input_{key}"] = before[key][0]
        case[f"exit_{key}"] = m[key][-1]
        case[f"survivor_emit_{p}_change_pct"] = 100*(m[key][-1]/before[key][0]-1)
        case[f"exit_bmag_{p}"] = mismatch(m[f"beta_{p}_m"][-1], m[f"alpha_{p}"][-1],
                                         float(design[-1][f"beta_{p}_m"]), float(design[-1][f"alpha_{p}"]))
    stations, losses = [], []
    left = n-lost.cumsum()
    for i, row in enumerate(design):
        name = row["element_name"]
        s = float(row["s_m"])-float(design[0]["s_m"])
        if name in (*SCREENS, END):
            stations.append(dict(stamp, station=name, s_m=s, particles=int(left[i]),
                                 **{k: v[i] for k, v in m.items()}))
        if lost[i]:
            losses.append(dict(stamp, index=i, element=name, s_m=s, lost=int(lost[i]),
                               remaining=int(left[i])))
    if [r["station"] for r in stations] != [*SCREENS, END]:
        raise ValueError("Downstream screens changed")
    return case, stations, losses


def compare(case, stations, ref):
    """All relative tolerances refer to the same parent beam AND aperture."""
    for r, base in zip(stations, ref, strict=True):
        if any(r[k] != base[k] for k in ("station", "group", "mode")) or base["bmag"] != 1.:
            raise ValueError("Unpaired baseline")
        for p, _ in prior.PLANES:
            for qty, unit in (("rms", "mm"), ("emit", "um")):
                key = f"{qty}_{p}_{unit}"
                r[f"{qty}_{p}_pct"] = 100*(r[key]/base[key]-1)
    for p, _ in prior.PLANES:
        worst = max(stations[:-1], key=lambda r: abs(r[f"rms_{p}_pct"]))
        case[f"worst_screen_{p}"] = worst["station"]
        case[f"worst_screen_{p}_pct"] = abs(worst[f"rms_{p}_pct"])
        case[f"exit_emit_{p}_pct"] = stations[-1][f"emit_{p}_pct"]
    case["joint_pct"] = max(case["worst_screen_x_pct"], abs(case["exit_emit_x_pct"]))
    case["delta_lost"] = ref[-1]["particles"]-stations[-1]["particles"]


def rank(cases):
    """Order the 24 grid candidates for each group and aperture. Exclude 282° checks."""
    panels = {}
    for r in cases:
        r["rank"] = ""
        if r["bmag"] in prior.GOALS and r["angle_deg"] in prior.PHASES:
            panels.setdefault((r["mode"], r["group"]), []).append(r)
    results = []
    for (mode, group), rows in panels.items():
        grid = set(product(prior.GOALS, prior.PHASES))
        if len(rows) != len(grid) or {(r["bmag"], r["angle_deg"]) for r in rows} != grid:
            raise ValueError("Incomplete direction grid")
        rows.sort(key=lambda r: r["joint_pct"])
        for i, row in enumerate(rows, start=1):
            row["rank"] = i
        baseline = panels["native", group]
        initial = {(r["bmag"], r["angle_deg"]): r["rank"] for r in baseline}
        order = [initial[r["bmag"], r["angle_deg"]] for r in rows]
        flips = sum(a > b for j, a in enumerate(order) for b in order[j+1:])
        best = rows[0]
        results.append(dict(mode=mode, group=group, best_bmag=best["bmag"], best_angle=best["angle_deg"],
                            best_joint_pct=best["joint_pct"], native_best_rank=order.index(1)+1,
                            flips=flips, pairs=len(order)*(len(order)-1)//2))
    return results


def paired_check(base, probe, seed, draws=1000):
    """Resample common input IDs at fixed tracked coordinates. NaNs denote particles already lost."""
    if base.shape != probe.shape or base.ndim != 1:
        raise ValueError("Unpaired particle arrays")
    rng = np.random.default_rng(seed)
    shifts = []
    for start in range(0, draws, 32):
        idx = rng.integers(len(base), size=(min(32, draws-start), len(base)))
        shifts.extend(100*(np.nanstd(probe[idx], axis=1)/np.nanstd(base[idx], axis=1)-1))
    lo, hi = np.percentile(shifts, (5, 95))
    return dict(seed=seed, draws=draws, shift_pct=100*(np.nanstd(probe)/np.nanstd(base)-1),
                p05_pct=lo, p95_pct=hi)


def report(root, inputs):
    meta = prior.two.read(inputs/"inputs.json")
    with (inputs/"design.csv").open() as stream:
        design = list(csv.DictReader(stream))
    if [r["element_name"] for r in design] != meta["names"]:
        raise ValueError("Inconsistent element names")
    cases, stations, losses, refs = [], [], [], {}
    for mode, task in chain(product(["native"], prior.jobs()), jobs()):
        case, points, cuts = measurements(root, inputs, mode, task, design, meta)
        if mode == "transparent":
            continue
        key = (mode, task[0])
        if task[1] == 1.:
            refs[key] = points
        compare(case, points, refs[key])
        cases.append(case)
        stations.extend(points)
        losses.extend(cuts)
    checks = []
    for i, group in enumerate(prior.GROUPS):
        base, probe = [np.load(root/f"check_{prior.label(t)}.npy")
                       for t in ((group, 1., 0), (group, 1.02, prior.CHECK_ANGLE))]
        result = paired_check(base, probe, 322000+i)
        check = next(r for r in stations if r["mode"] == "r16.5" and r["group"] == group
                     and r["angle_deg"] == prior.CHECK_ANGLE and r["station"] == "PRF11")
        np.testing.assert_allclose(result["shift_pct"], check["rms_x_pct"], atol=1.e-8)
        checks.append(dict(group=group, **result))
    ranking = rank(cases)
    summary = []
    for mode in GRID_MODES:
        for goal in prior.GOALS:
            rows = [r for r in cases if r["mode"] == mode and r["bmag"] == goal
                    and r["angle_deg"] in prior.PHASES]
            summary.append(dict(mode=mode, bmag=goal, trials=len(rows),
                                max_width_pct=max(r["worst_screen_x_pct"] for r in rows),
                                max_emit_pct=max(abs(r["exit_emit_x_pct"]) for r in rows),
                                within_width_10=sum(int(r["worst_screen_x_pct"] <= 10) for r in rows),
                                within_joint_10=sum(int(r["joint_pct"] <= 10) for r in rows),
                                min_transmission_pct=min(r["transmission_pct"] for r in rows),
                                max_transmission_pct=max(r["transmission_pct"] for r in rows)))
    for name, rows in (("cases", cases), ("stations", stations), ("losses", losses),
                       ("ranking", ranking), ("summary", summary)):
        prior.source.env.write_table(root/f"{name}.csv", rows)
    prior.two.fb.save(root/"report.json", dict(model=meta["model"], groups=meta["groups"], radii_mm=RADII,
                                               controls_verified=list(prior.GROUPS), summary=summary,
                                               ranking=ranking, prf11_checks=checks))
    return cases, stations, losses


def plot(root, cases, stations, losses):
    from matplotlib.figure import Figure

    fig = Figure(figsize=(12, 7.4), layout="constrained")
    (cuts, widths), (emittance, scores) = fig.subplots(2, 2)
    colors = {"native": "#64748b", "r14": "#b45309", "r16.5": "#007c74", "r20": "#235ca4"}
    labels = ["Native", "14 mm", "16.5 mm", "20 mm"]
    for ax in (cuts, widths, emittance, scores):
        ax.spines[["top", "right"]].set_visible(False)
        ax.set_axisbelow(True)
        ax.grid(axis="y", color="#e1e8ed")

    def matched(rows, mode):
        return [r for r in rows if r["group"] == "D" and r["mode"] == mode and r["bmag"] == 1.]

    rows = matched(losses, "r16.5")
    bars = cuts.bar([r["element"] for r in rows], [r["lost"] for r in rows], color=colors["r16.5"])
    cuts.bar_label(bars, padding=2)
    cuts.set(title="A    First interception   /   16.5 mm, matched D", ylabel="Macroparticles")
    cuts.margins(y=.15)
    for mode, label in zip(GRID_MODES, labels):
        rows = matched(stations, mode)
        widths.plot([r["station"] for r in rows], [r["rms_x_mm"] for r in rows], "o-",
                    color=colors[mode], label=label)
        rows = [r for r in cases if r["mode"] == mode and r["group"] == "D" and r["bmag"] == 1.02]
        rows.sort(key=lambda r: r["angle_deg"])
        scores.plot([r["angle_deg"] for r in rows], [r["joint_pct"] for r in rows],
                    "o-", ms=4, color=colors[mode], label=label)
    widths.set(title="B    Horizontal width   /   matched D", ylabel="RMS (mm)", ylim=(0, 2.8))
    scores.axhline(10, ls="--", lw=1, color="#bb2935")
    scores.set(title="D    Worst deviation   /   D, Bmag = 1.02", xlabel="Mismatch direction φ (deg)",
               ylabel="Five screens and exit εnx (%)", xticks=prior.PHASES, ylim=(0, 14))
    for ax in (widths, scores):
        ax.legend(ncol=4, loc="upper center", fontsize=9, frameon=False)
    x = np.arange(len(labels))
    for offset, metric, label, color in ((-.18, "survivor_input", "QT06, same IDs", "#a2b5c8"),
                                         (.18, "exit", "WSEP1", "#235ca4")):
        values = [matched(cases, mode)[0][metric+"_emit_x_um"] for mode in GRID_MODES]
        bars = emittance.bar(x+offset, values, .35, color=color, label=label)
        emittance.bar_label(bars, fmt="%.1f", padding=2)
    emittance.set(xticks=x, xticklabels=labels, title="C    Transmitted particles   /   matched D",
                   ylabel="Projected normalized εx (µm)", ylim=(0, 170))
    emittance.legend(frameon=False, loc="upper right")
    fig.suptitle("HALF   /   QT06 → SEP1     ·     Aperture sensitivity on ALL_MAIN", weight="bold", size=15)
    fig.savefig(root/"comparison.png", dpi=140)


def run(output, reference, workers):
    output.mkdir(parents=True, exist_ok=True)
    root = Path(tempfile.mkdtemp(prefix="half_v322_", dir=output.resolve()))
    print("Output", root, flush=True)
    with ProcessPoolExecutor(max_workers=workers) as pool:
        if reference is None:
            reference = root
            prior.study.prepare(root, pool)
            prior.prepare(root, root)
            list(pool.map(partial(prior.track, root=root), prior.jobs()))
        list(pool.map(partial(track, inputs=reference, root=root), jobs()))
    plot(root, *report(root, reference))
    return root


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=Path(tempfile.gettempdir()))
    parser.add_argument("--reference", type=Path, help="Reuse V3.21 inputs and unmodified tracking results")
    parser.add_argument("--jobs", type=int, default=4)
    args = parser.parse_args()
    run(args.output, args.reference, args.jobs)
