#!/usr/bin/env python3
"""V3.6: offline HALF two-stage matching, with a new QT entrance after QL matching."""
import argparse
from concurrent.futures import ProcessPoolExecutor
import csv
import json
from pathlib import Path
import shutil
import sys
import tempfile
from types import SimpleNamespace

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from scripts import validate_matching_feedback as fb

study, match, v2 = fb.study, fb.match, fb.v2
PLANES = v2.chain.PLANES
DISPERSION_CUT = 1e-5
STATIONS = ("QL07_in", "QL12", "QT01_in", "QT06", "ENY")


def read(path):
    return json.loads(path.read_text())


def solve_stage(base, work, case):
    """Use the same initial window in both stages, then widen only QL as in V3.3."""
    work.mkdir()
    fb.prepare((base, work, case))
    method, window = ("inverse", 2) if case == "QL" else ("response", 1)
    run = fb.evaluate((base, work, case, method, 5, window))
    seed, _ = match.load_result(work/case/"solution.json")
    trials = [dict(step=0, k1={n: m["suggested"] for n, m in seed.magnets.items()},
                   observation=read(work/case/"initial"/"observation.json"))] + run["history"]
    best = min(trials, key=lambda t: max(t["observation"][p]["bmag"] for p, _ in PLANES))
    if max(best["observation"][p]["bmag"] for p, _ in PLANES) > 1+seed.request["tolerance"]:
        raise ValueError(f"{work.name} did not reach the exit tolerance")
    return dict(method=method, window=window, model=seed.model["fingerprint"],
                target=seed.request["target"], tolerance=seed.request["tolerance"],
                initial=seed.initial, trials=trials, selected=best["step"], k1=best["k1"])


def check_source(base, folder, cen, name):
    """Require the full incident particle ensemble used by this stage's solver."""
    beam, pc, charge = study.source_data(base, name)
    i = cen["ElementName"].index("CHECK_"+name)
    np.testing.assert_array_equal(v2.load_beam(folder/(name+".out")), beam)
    actual = v2.chain.columns(folder/"tracking.cen", ("Charge",))["Charge"][i]
    np.testing.assert_allclose(actual, charge, rtol=1e-10, atol=0)
    np.testing.assert_allclose(pc, cen["pCentral"][i], rtol=1e-12)
    if cen["Particles"][i] != beam.shape[1]:
        raise ValueError("Wrong entrance count at "+name)


def track(base, folder, qt_source, settings):
    """Always start from the same upstream injector. Keep all RF, wakes and apertures."""
    folder.mkdir()
    model, state, _, _ = study.prepare_model(base, folder, "QL")
    for n, k in settings.items():
        state["lattice"][n]["K1"] = str(k)
    control = state["control"]
    control["sdds_beam"]["input"] = '"'+str(base/"input.sdds")+'"'
    control.pop("matrix_output", None)
    for key in ("magnets", "bpm_centroid"):
        control["run_setup"].pop(key, None)
    section = SimpleNamespace(backend=model.backend, names=state["usedline"])
    cen, sig = v2.tracking.run_particle_tracking(section, state, folder, lambda: False)
    check_source(base, folder, cen, "QL07")
    if qt_source is not None:
        check_source(qt_source, folder, cen, "QT01")
    np.save(folder/"covariance.npy", sig)
    print(folder.name, "survivors", cen["Particles"][-1], flush=True)


def qt_inputs(base, branch, dest):
    """Pair B's QT01 WATCH and centroid with the QL settings that produced them."""
    dest.mkdir()
    for name in ("workflow.json", "input.sdds"):
        shutil.copyfile(base/name, dest/name)
    for src, name in (("tracking.json", "check.json"), ("tracking.cen", "check.cen"),
                      ("QT01.out", "QT01.out")):
        shutil.copyfile(branch/src, dest/name)
    # Wake file references still point to the common frozen inputs.
    return dest


def simulate(root):
    base = root/"inputs"
    base.mkdir()
    v2.freeze(base)
    hashes = fb.fingerprints(base)
    with ProcessPoolExecutor(max_workers=3) as pool:
        ql = pool.submit(solve_stage, base, root/"first", "QL")
        qt = pool.submit(solve_stage, base, root/"single", "QT")
        a = pool.submit(track, base, root/"A", base, {})
        first = ql.result()
        pool.submit(track, base, root/"B", None, first["k1"]).result()
        updated = qt_inputs(base, root/"B", root/"updated")
        second = pool.submit(solve_stage, updated, root/"second", "QT")
        single = qt.result()
        c = pool.submit(track, base, root/"C", base, single["k1"])
        combined = second.result()
        track(base, root/"D", updated, {**first["k1"], **combined["k1"]})
        a.result()
        c.result()
    if fb.fingerprints(base) != hashes:
        raise ValueError("Frozen VM inputs changed")
    fb.save(root/"stages.json", dict(inputs=hashes, first=first, single=single, second=combined))


def optics(block, pc, design, twi, i, plane, offset):
    m = v2.tracking._moments(block[offset:offset+2, offset:offset+2], pc)
    if m["beta"] is None:
        raise ValueError("Invalid projected beam moments")
    target = match.TwissTarget(design[f"beta_{plane}_m"], design[f"alpha_{plane}"])
    eta, slope = twi["eta"+plane][i], twi["eta"+plane+"p"][i]
    d_eta, d_slope = design[f"d{plane}_m"], design[f"d{plane}p_rad"]
    # A projected ellipse after BENY cannot be scored against the 2D betatron design.
    comparable = max(map(abs, (eta, slope, d_eta, d_slope))) <= DISPERSION_CUT
    bmag = match.mismatch(match.TwissTarget(m["beta"], m["alpha"]), target) if comparable else None
    values = dict(beta=m["beta"], alpha=m["alpha"], design_beta=target.beta, design_alpha=target.alpha,
                  bmag=bmag, norm_um=m["norm_um"], rms_mm=m["rms_mm"],
                  eta_m=eta, etap=slope, design_eta_m=d_eta, design_etap=d_slope,
                  delta_slope_m=block[offset, 5]/block[5, 5] if block[5, 5] > 0 else None)
    return {plane+"_"+k: None if v is None else float(v) for k, v in values.items()}


def profile(root, group, design):
    folder = root/group
    cen = v2.chain.columns(folder/"tracking.cen", ["ElementName", "s", "Particles", "pCentral"])
    twi = v2.chain.columns(folder/"tracking.twi", ["ElementName", "s", "etax", "etaxp", "etay", "etayp"])
    names = cen["ElementName"]
    if twi["ElementName"] != names:
        raise ValueError("Different optics and tracking routes")
    np.testing.assert_allclose(twi["s"], cen["s"], atol=1e-8, rtol=0)
    sig = np.load(folder/"covariance.npy")
    start = names.index("CHECK_QL07")
    rows = []
    index = 0
    for i, name in enumerate(names):
        if i and not name.startswith("CHECK_"):
            index += 1
            if design[index]["element_name"] != name:
                raise ValueError("Mismatched design element: "+name)
        if i < start or (name.startswith("CHECK_") and name not in ("CHECK_QL07", "CHECK_QT01")):
            continue
        if name.startswith("CHECK_"):
            name = name[6:]+"_in"
            if names[i+1] != name[:-3]:
                raise ValueError("Misplaced entrance WATCH")
        d = design[index]
        np.testing.assert_allclose(cen["s"][i], d["s_m"], atol=1e-8, rtol=0)
        row = dict(group=group, element=name, s_m=float(cen["s"][i]-cen["s"][start]),
                   particles=int(cen["Particles"][i]), lost=int(cen["Particles"][start]-cen["Particles"][i]),
                   sigma_delta=float(np.sqrt(sig[i, 5, 5])))
        for p, j in PLANES:
            row.update(optics(sig[i], cen["pCentral"][i], d, twi, i, p, j))
        rows.append(row)
    if index != len(design)-1 or rows[-1]["element"] != "ENY":
        raise ValueError("Incomplete ALL_ESA route")
    return rows


def summarize(rows):
    stations = {r["element"]: r for r in rows if r["element"] in STATIONS}
    if tuple(stations) != STATIONS or any(a["particles"] < b["particles"] for a, b in zip(rows, rows[1:])):
        raise ValueError("Missing stations or inconsistent transmission")
    peaks = {}
    for left, right in zip(STATIONS, STATIONS[1:]):
        section = rows[rows.index(stations[left]):rows.index(stations[right])+1]
        peaks[right] = {}
        for p, _ in PLANES:
            row = max(section, key=lambda r: r[p+"_rms_mm"])
            peaks[right][p] = dict(element=row["element"], s_m=row["s_m"], rms_mm=row[p+"_rms_mm"])
    losses = [dict(element=b["element"], s_m=b["s_m"], count=a["particles"]-b["particles"])
              for a, b in zip(rows, rows[1:]) if a["particles"] != b["particles"]]
    return dict(stations=stations, peaks=peaks, losses=losses)


def check_settings(original, actual, changes):
    """Only the intended quadrupoles may differ between the four full runs."""
    if original.keys() != actual.keys() or not changes.keys() <= original.keys():
        raise ValueError("Different lattice elements")
    for n, element in original.items():
        expected = dict(element)
        if n in changes:
            expected["K1"] = str(changes[n])
        if expected != actual[n]:
            raise ValueError("Unexpected lattice change at "+n)


def verify_replay(stages, groups):
    for key, group, entrance, exit_name in (("first", "B", "QL07_in", "QL12"),
                                            ("first", "D", "QL07_in", "QL12"),
                                            ("single", "C", "QT01_in", "QT06"),
                                            ("second", "D", "QT01_in", "QT06")):
        stage = stages[key]
        points = groups[group]["stations"]
        obs = stage["trials"][stage["selected"]]["observation"]
        if (stage["target"] != dict(element=exit_name, edge="exit")
                or points[entrance]["particles"] != obs["entering"]
                or points[exit_name]["particles"] != obs["entering"]-obs["lost"]):
            raise ValueError("Incorrect stage or particle counts")
        for p, _ in PLANES:
            for k in ("beta", "alpha"):
                np.testing.assert_allclose(points[entrance][p+"_"+k], stage["initial"]["planes"][p][k],
                                           rtol=1e-8, atol=1e-10)
            for k in ("bmag", "rms_mm", "norm_um"):
                np.testing.assert_allclose(points[exit_name][p+"_"+k], obs[p][k], rtol=1e-9, atol=1e-11)


def collect(root):
    stages = read(root/"stages.json")
    model = v2.chain.isolated_model(root, line_name="ALL_ESA")
    for key in ("first", "single", "second"):
        model.assert_unchanged(stages[key]["model"])
    original = read(root/"inputs"/"check.json")["lattice"]
    for g, keys in dict(A=(), B=("first",), C=("single",), D=("first", "second")).items():
        settings = {n: v for k in keys for n, v in stages[k]["k1"].items()}
        check_settings(original, read(root/g/"tracking.json")["lattice"], settings)
    design = model.backend.get_optics_profile(model.names[0], model.names[-1], seq="ent2exit", twiss_only=True)
    profiles = {g: profile(root, g, design) for g in "ABCD"}
    groups = {g: summarize(rows) for g, rows in profiles.items()}
    verify_replay(stages, groups)
    for before, after in ("AC", "BD"):
        for left, right in zip(profiles[before], profiles[after], strict=True):
            if {**left, "group": after} != right:
                raise ValueError("QT changes affected upstream statistics")
            if left["element"] == "QT01_in":
                break
    report = dict(stages=stages, groups=groups, dispersion_cut=DISPERSION_CUT,
                  original_k1={n: float(original[n]["K1"]) for k in ("first", "second")
                               for n in stages[k]["k1"]},
                  qt_watch_sha256={k: study.digest(root/k/"QT01.out") for k in ("inputs", "updated")})
    fb.save(root/"report.json", report)
    with (root/"profiles.csv").open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(profiles["A"][0]), lineterminator="\n")
        writer.writeheader()
        for rows in profiles.values():
            writer.writerows(rows)
    return profiles, report


def plot(root, profiles):
    from matplotlib.figure import Figure

    fig = Figure(figsize=(12, 10), layout="constrained")
    axes = fig.subplots(3, 2)
    colors = dict(A="#788699", B="#bd5c18", C="#376aa4", D="#00836c")
    labels = dict(A="A   Original", B="B   QL only", C="C   QT only", D="D   QL + refitted QT")
    at = {r["element"]: r["s_m"] for r in profiles["A"]}
    start, qt, end, bend = [at[n] for n in ("QL12", "QT01_in", "QT06", "BENY")]
    for ax, title in zip(axes.flat, ("A    Mismatch after QL12", "B    Losses before QT01",
                                     "C    Horizontal beta", "D    Vertical beta",
                                     "E    Horizontal envelope", "F    Vertical envelope")):
        ax.set_title(title, loc="left", size=12, weight="bold", color="#19354c")
        ax.spines[["top", "right"]].set_visible(False)
        ax.grid(alpha=.18)
        ax.set_axisbelow(True)
    mismatch, loss = axes[0]
    for g in "AB":
        rows = [r for r in profiles[g] if start <= r["s_m"] <= qt]
        s = [r["s_m"] for r in rows]
        pair = "A / C" if g == "A" else "B / D"
        for p, style in (("x", "-"), ("y", "--")):
            mismatch.plot(s, [r[p+"_bmag"] for r in rows], style, color=colors[g],
                          lw=2, label=pair+"   "+p.upper())
        loss.step(s, [r["lost"] for r in rows], where="post", color=colors[g], lw=2, label=pair)
        loss.annotate(str(rows[-1]["lost"]), (qt, rows[-1]["lost"]), xytext=(4, -3),
                      textcoords="offset points", color=colors[g], weight="bold")
    mismatch.axhline(1.01, color="#45586b", ls=":", lw=1)
    mismatch.set_ylabel("Bmag")
    loss.set_ylabel("Cumulative lost particles")
    for ax in axes[0]:
        ax.set_xlim(start, qt+14)
        ax.set_xlabel("Distance from QL07 entrance (m)")
        ax.legend(frameon=False, fontsize=9, ncol=2, loc="center right")
    for column, (p, _) in enumerate(PLANES):
        beta, rms = axes[1, column], axes[2, column]
        for g, profile_rows in profiles.items():
            rows = [r for r in profile_rows if qt <= r["s_m"] < bend]
            s = [r["s_m"] for r in rows]
            if g == "A":
                beta.plot(s, [r[p+"_design_beta"] for r in rows], "k:", lw=2, label="Design", zorder=5)
            beta.plot(s, [r[p+"_beta"] for r in rows], lw=1.8, color=colors[g], label=g)
            tail = [r for r in profile_rows if r["s_m"] >= end]
            rms.plot([r["s_m"] for r in tail], [r[p+"_rms_mm"] for r in tail], color=colors[g],
                     lw=2, marker=".", ms=4, label=labels[g])
        for ax, where, label in ((beta, end, "QT06 exit"), (rms, bend, "BENY exit")):
            ax.axvline(where, color="#647889", ls="--", lw=1)
            ax.text(where-.2, .95, label, transform=ax.get_xaxis_transform(), ha="right", va="top",
                    color="#45586b", fontsize=9)
            ax.set_xlabel("Distance from QL07 entrance (m)")
            ax.set_ylim(bottom=0)
        beta.set_ylabel("Projected beta (m)")
        rms.set_ylabel("Projected RMS (mm)")
    axes[1, 0].legend(frameon=False, fontsize=9, ncol=3, loc="lower left")
    axes[2, 1].legend(frameon=False, fontsize=9, loc="upper left")
    fig.suptitle("HALF    /    Two-stage tracking    ·    QL12 and QT06 exit targets", size=16, weight="bold")
    fig.savefig(root/"comparison.png", dpi=145)


def qt_reuse_check(root, profiles):
    """Compare an unchanged QT solution before and after QL tuning with a fresh QT fit."""
    stages = read(root/"stages.json")
    settings = {**stages["first"]["k1"], **stages["single"]["k1"]}
    track(root/"inputs", root/"E", root/"updated", settings)
    check_settings(read(root/"inputs"/"check.json")["lattice"],
                   read(root/"E"/"tracking.json")["lattice"], settings)
    model = v2.chain.isolated_model(root, line_name="ALL_ESA")
    design = model.backend.get_optics_profile(model.names[0], model.names[-1], seq="ent2exit", twiss_only=True)
    branches = {**profiles, "E": profile(root, "E", design)}
    report = {}
    for group in "BCED":
        source = root/("inputs" if group == "C" else "updated")
        beam, pc, _ = study.source_data(source, "QT01")
        np.testing.assert_array_equal(v2.load_beam(root/group/"QT01.out"), beam)
        lattice = read(root/group/"tracking.json")["lattice"]
        magnets = {n: {"K1": float(lattice[n]["K1"])} for n in stages["second"]["k1"]}
        initial = {p: v2.chain.moments(beam[j:j+2]) for p, j in PLANES}
        energy = v2.chain.MASS_MEV*(np.hypot(pc, 1)-1)
        linear = model.profile(match.Point("QT01"), match.Point("QT06", "exit"),
                               initial, energy, magnets, interiors=False)
        station = summarize(branches[group])["stations"]["QT06"]
        result = dict(qt01_particles=beam.shape[1], magnets=magnets)
        for p, _ in PLANES:
            end = linear[p][-1]
            goal = match.TwissTarget(station[p+"_design_beta"], station[p+"_design_alpha"])
            result[p] = dict(linear=match.mismatch(match.TwissTarget(end["beta"], end["alpha"]), goal),
                             tracking=station[p+"_bmag"])
        report[group] = result
    if report["C"]["magnets"] != report["E"]["magnets"]:
        raise ValueError("QT settings differ in the fixed-K1 comparison")
    fb.save(root/"qt_reuse.json", report)


def run(output, *, check_qt_reuse=False):
    output.mkdir(parents=True, exist_ok=True)
    root = Path(tempfile.mkdtemp(prefix="half_two_stage_", dir=output.resolve()))
    print("Output", root, flush=True)
    simulate(root)
    profiles, _ = collect(root)
    if check_qt_reuse:
        qt_reuse_check(root, profiles)
    plot(root, profiles)
    return root


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=Path(tempfile.gettempdir()))
    parser.add_argument("--check-qt-reuse", action="store_true",
                        help="Also replay the original QT solution after changing QL")
    args = parser.parse_args()
    run(args.output, check_qt_reuse=args.check_qt_reuse)
