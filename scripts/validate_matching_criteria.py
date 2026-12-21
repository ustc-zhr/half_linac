#!/usr/bin/env python3
"""V3.27. Audit frozen HALF matching settings against design, transmission and aperture."""
import argparse
from concurrent.futures import ProcessPoolExecutor
import csv
from functools import partial
from pathlib import Path
from shutil import copyfile
import sys
import tempfile
from types import SimpleNamespace

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from scripts import validate_matching_constrained as previous

joint, loop, stress, two = previous.joint, previous.loop, previous.stress, previous.two
d = joint.d
ARCHIVE = stress.REFERENCE.parent/"half_matching_constrained_cases.csv"
CONTROLS = ("A_repeat", "D")
REFERENCES = ("design", "nominal", "qt")
STAGES = ("all_qt", "kept_qt", "mono", "no_rad", "full")


def archived():
    with ARCHIVE.open() as stream:
        rows = list(csv.DictReader(stream))
    cases = {c["name"]: c for c in loop.scenarios() if c["family"] in ("combined", "fresh")}
    panel = [r for r in rows if r["case"] in cases]
    selected = {(r["case"], r["strategy"]): r for r in panel}
    if len(panel) != len(selected) or set(selected) != {(c, p) for c in cases for p in previous.POLICIES}:
        raise ValueError("Incomplete policy archive")
    return cases, selected


def settings(row):
    # V3.26 stores the actual K1, including the injected bias.
    return np.array([float(row[n]) for n in joint.QT])


def controls():
    cases, rows = archived()
    for name, case in cases.items():
        for policy in CONTROLS:
            yield case, policy, rows[name, policy]


def replay(task, root, records):
    """Recover the QT06 coordinates of the particles that reach WSEP1."""
    case, policy, row = task
    meta = two.read(records/"inputs.json")
    state = two.read(records/"D.json")
    pc = meta["groups"]["D"]["pc"]
    beam = stress.perturb(np.load(records/"D.npy"), pc, case)
    for key, k in zip(joint.QT, settings(row), strict=True):
        state["lattice"][key]["K1"] = str(k)
    section = dict(state, usedline=["C", *state["usedline"][state["usedline"].index("QT06")+1:]])
    joint.install(state, joint.MAIN)
    state["lattice"]["WSTART"] = dict(state["lattice"]["PRF10"], NAME="WSTART",
                                      FILENAME="start.out", DISABLE="0")
    start = state["usedline"].index("QT06")+1
    state["usedline"].insert(start, "WSTART")
    state["lattice"][d.END].update(FILENAME="end.out", DISABLE="0")
    with tempfile.TemporaryDirectory(dir=root) as tmp:
        folder = Path(tmp)
        model = d.chain.isolated_model(folder, line_name="ALL_MAIN")
        model.assert_unchanged(meta["model"])
        line = SimpleNamespace(backend=model.backend, names=state["usedline"])
        d.v2.write_beam(folder/"beam.sdds", beam)
        cen, sig = d.v2.tracking.run_particle_tracking(line, state, folder, lambda: False)
        ids = d.chain.columns(folder/"start.out", ("particleID",))["particleID"]
        np.testing.assert_array_equal(ids, np.arange(1, beam.shape[1]+1))
        entrance = d.v2.load_beam(folder/"start.out")
        end = d.chain.columns(folder/"end.out", ("particleID",))
        kept = joint.aperture.survivors(end["particleID"], len(ids), len(ids)-int(row["lost"]))
        np.testing.assert_allclose(cen["pCentral"][start+1], pc, rtol=1.e-10)
        with np.load(records/f"D_{joint.MAIN}_{row['trial']}.npz") as saved:
            i = joint.index(meta, "QT06")
            np.testing.assert_array_equal(saved["k"], settings(row))
            np.testing.assert_allclose(np.cov(entrance[:4], bias=True), saved["sig"][i, :4, :4],
                                       rtol=1.e-8, atol=1.e-18)
            np.testing.assert_allclose(sig[-1, :4, :4], saved["sig"][-1, :4, :4],
                                       rtol=1.e-8, atol=1.e-18)

    survivors = entrance[:, kept]
    values = dict(all_qt=np.cov(entrance[:4], bias=True), kept_qt=np.cov(survivors[:4], bias=True),
                  full=sig[-1, :4, :4], sigma_delta=entrance[5].std()/pc,
                  kept_sigma_delta=survivors[5].std()/pc, k=settings(row))
    section["lattice"][d.END]["DISABLE"] = "1"
    for mode in ("mono", "no_rad"):
        source, control = d.control_beam(survivors, section, mode)
        with tempfile.TemporaryDirectory(dir=root) as tmp:
            _, _, moments = d.propagate(model, control, Path(tmp), source)
            np.testing.assert_allclose(moments[1, :4, :4], values["kept_qt"], rtol=1.e-8, atol=1.e-18)
            values[mode] = moments[-1, :4, :4]
    label = case["name"]+"_"+policy
    np.savez(root/f"{label}.npz", **values)
    print(label, flush=True)


def frozen_jobs(meta):
    cases, rows = archived()
    commands = stress.settings(meta)
    yield next(loop.scenarios()), "joint", commands["joint"]
    for case in cases.values():
        yield case, "qt", commands["qt"]+case["dk"]
    seen = {}
    for (name, _), row in rows.items():
        trial = row["trial"]
        if not trial.startswith(name+"_"):
            raise ValueError("Inconsistent archive trial")
        if trial in seen:
            np.testing.assert_array_equal(seen[trial], settings(row))
            continue
        seen[trial] = settings(row)
        yield cases[name], trial[len(name)+1:], settings(row)


def load(records, trial, command):
    with np.load(records/f"D_{joint.MAIN}_{trial}.npz") as z:
        np.testing.assert_array_equal(z["k"], command)
        return {n: z[n] for n in ("sig", "orbit", "lost", "pc")}


def design_profile(root, meta):
    with tempfile.TemporaryDirectory(dir=root) as tmp:
        line = d.chain.isolated_model(Path(tmp), line_name="ALL_MAIN")
        line.assert_unchanged(meta["model"])
        profile = line.backend.get_optics_profile(line.names[0], line.names[-1], seq="ent2exit", twiss_only=True)
    result = profile[line.names.index(joint.QT[0]):]
    if [{k: r[k] for k in meta["design"][0]} for r in result] != meta["design"]:
        raise ValueError("Unexpected design optics")
    return result


def linear_widths(profile, cov):
    """One fixed design scale, with QT06 projected emittances and independent momentum."""
    result = []
    for p, j in d.PLANES:
        emit = np.sqrt(np.linalg.det(cov[j:j+2, j:j+2]))
        result.append([1.e3*np.sqrt(emit*r[f"beta_{p}_m"]+r[f"d{p}_m"]**2*cov[5, 5]) for r in profile])
    return np.array(result)


def widths(z, indices):
    return 1.e3*np.sqrt(np.diagonal(z["sig"][indices], axis1=1, axis2=2)[:, :4:2].T)


def radial_bound(z):
    """Conservative upper bound on the radius of the 3-sigma transverse covariance ellipse."""
    xy = z["sig"][:, :4:2, :4:2]
    eigenvalues = np.linalg.eigvalsh(xy)
    if np.min(eigenvalues) < 0 or not np.isfinite(eigenvalues).all() or not np.isfinite(z["orbit"]).all():
        raise ValueError("Invalid transverse moments")
    return 1.e3*(np.linalg.norm(z["orbit"], axis=0)+3*np.sqrt(eigenvalues[:, 1]))


def envelope(z):
    axes = np.diagonal(z["sig"], axis1=1, axis2=2)[:, :4:2].T
    return dict(lost=int(z["lost"].sum()), peak=1.e3*(abs(z["orbit"])+3*np.sqrt(axes)).max(axis=1))


def bmag(cov, target):
    return 1+(joint.residual(cov, target).reshape(2, 2)**2).sum(axis=1)


def evaluate(records, meta, profile):
    commands = stress.settings(meta)
    start = joint.index(meta, "QT06")
    screens = [joint.index(meta, n) for n in d.SCREENS]
    nominal = load(records, "nominal_joint", commands["joint"])
    cov = nominal["sig"][start]
    refs = dict(design=linear_widths([profile[i] for i in screens], cov), nominal=widths(nominal, screens))
    cases, archive = archived()
    n = meta["groups"]["D"]["particles"]
    rows, detail, locations = [], [], []
    for name, case in cases.items():
        qt = load(records, name+"_qt", commands["qt"]+case["dk"])
        refs["qt"] = widths(qt, screens)
        baseline = envelope(qt)
        for policy in previous.POLICIES:
            old = archive[name, policy]
            z = load(records, old["trial"], settings(old))
            entrance = bmag(z["sig"][start], profile[start])
            exit_ = bmag(z["sig"][-1], profile[-1])
            peak = radial_bound(z)
            i = start+int(np.argmax(peak[start:]))
            trial = envelope(z)
            lost = trial["lost"]
            if lost != int(old["lost"]) or z["lost"][:start].any():
                raise ValueError("Loss history differs from V3.26")
            for j in np.flatnonzero(z["lost"]):
                locations.append(dict(case=name, strategy=policy, element=profile[j]["element_name"],
                                      s_m=profile[j]["s_m"], lost=int(z["lost"][j])))
            data = widths(z, screens)
            row = dict(case=name, strategy=policy, qt_max=max(entrance), sep_max=max(exit_),
                       both_pass=bool(max(*entrance, *exit_) <= stress.DUAL_LIMIT),
                       radius_bound_mm=peak[i], margin_mm=d.CLEAR_RADIUS_MM-peak[i],
                       element=profile[i]["element_name"], s_m=profile[i]["s_m"],
                       lost=lost, transmission_pct=100*(1-lost/n), delta_lost=lost-baseline["lost"],
                       envelope_and_loss_ok=bool(joint.admissible(trial, baseline)))
            if row["envelope_and_loss_ok"] != (old["envelope_and_loss_ok"] == "True"):
                raise ValueError("Envelope check differs from V3.26")
            for key, ref in refs.items():
                delta = 100*(data/ref-1)
                j, k = np.unravel_index(np.argmax(abs(delta)), delta.shape)
                row[key+"_pct"] = abs(delta[j, k])
                row[key+"_worst"] = d.SCREENS[k]+"_"+("x", "y")[j]
            for j, (p, _) in enumerate(d.PLANES):
                for k, screen in enumerate(d.SCREENS):
                    detail.append(dict(case=name, strategy=policy, screen=screen, plane=p, rms_mm=data[j, k],
                                       **{key+"_mm": ref[j, k] for key, ref in refs.items()}))
            np.testing.assert_allclose([*entrance, *exit_, row["qt_pct"], row["transmission_pct"]],
                                       [float(old[key]) for key in ("qt_bmag_x", "qt_bmag_y", "sep_bmag_x",
                                        "sep_bmag_y", "width_pct", "transmission_pct")], atol=1.e-9, rtol=0)
            rows.append(row)
    return rows, detail, locations


def stages(root, meta):
    start = joint.index(meta, "QT06")
    result = []
    for case, policy, archived_row in controls():
        name = case["name"]
        with np.load(root/f"{name}_{policy}.npz") as z:
            np.testing.assert_array_equal(z["k"], settings(archived_row))
            for j, (p, _) in enumerate(d.PLANES):
                row = dict(case=name, strategy=policy, plane=p, lost=int(archived_row["lost"]),
                           sigma_delta_pct=100*float(z["sigma_delta"]),
                           kept_sigma_delta_pct=100*float(z["kept_sigma_delta"]))
                for key in STAGES:
                    target = meta["design"][start if key.endswith("_qt") else -1]
                    row[key] = bmag(z[key], target)[j]
                np.testing.assert_allclose([row["all_qt"], row["full"]],
                                           [float(archived_row[k+"_bmag_"+p]) for k in ("qt", "sep")],
                                           atol=1.e-8, rtol=0)
                result.append(row)
    return result


def stage_summary(matched):
    result = []
    for policy in CONTROLS:
        for plane, _ in d.PLANES:
            panel = [r for r in matched if r["strategy"] == policy and r["plane"] == plane]
            last = np.array([r[STAGES[0]] for r in panel])
            for stage in STAGES:
                values = np.array([r[stage] for r in panel])
                diff = values-last
                result.append(dict(strategy=policy, plane=plane, stage=stage, n=len(panel),
                                   median=np.median(values), minimum=min(values), maximum=max(values),
                                   above_limit=int(np.sum(values > stress.DUAL_LIMIT)),
                                   increased=int(np.sum(diff > 0)), median_change=np.median(diff),
                                   max_absolute_change=max(abs(diff))))
                last = values
    return result


def nominal_check(root, records, meta, profile):
    """At the frozen joint command compare nominal tracking with and without added stops."""
    command = stress.settings(meta)["joint"]
    indices = [joint.index(meta, s) for s in d.SCREENS]
    qt = joint.index(meta, "QT06")
    nominal = load(records, "nominal_joint", command)
    with np.load(root/"D_native_joint.npz") as native:
        np.testing.assert_array_equal(native["k"], command)
        np.testing.assert_allclose(native["sig"][qt], nominal["sig"][qt], rtol=1.e-10, atol=1.e-18)
        if native["lost"].sum():
            raise ValueError("Native tracking already lost particles")
        uncut = widths(native, indices)
    design = linear_widths([profile[i] for i in indices], nominal["sig"][qt])
    clipped = widths(nominal, indices)
    return [dict(screen=name, plane=p, dispersion_m=profile[indices[k]][f"d{p}_m"],
                 design_mm=design[j, k], native_mm=uncut[j, k], nominal_mm=clipped[j, k],
                 native_to_nominal_pct=100*(clipped[j, k]/uncut[j, k]-1))
            for j, (p, _) in enumerate(d.PLANES) for k, name in enumerate(d.SCREENS)]


def aggregate(rows):
    result = []
    for policy in previous.POLICIES:
        panel = [r for r in rows if r["strategy"] == policy]
        for ref in REFERENCES:
            passed = [r for r in panel if r[ref+"_pct"] <= stress.SCREEN_LIMIT]
            result.append(dict(strategy=policy, reference=ref, n=len(panel), width_pass=len(passed),
                               both_pass=sum(r["both_pass"] for r in panel),
                               combined=sum(r["both_pass"] and r["envelope_and_loss_ok"] for r in passed),
                               max_width_pct=max(r[ref+"_pct"] for r in panel),
                               margin_min_mm=min(r["margin_mm"] for r in panel),
                               transmission_min_pct=min(r["transmission_pct"] for r in panel),
                               transmission_max_pct=max(r["transmission_pct"] for r in panel),
                               median_lost=float(np.median([r["lost"] for r in panel]))))
    return result


def report(root, records):
    meta = two.read(records/"inputs.json")
    profile = design_profile(root, meta)
    rows, detail, locations = evaluate(records, meta, profile)
    summary = aggregate(rows)
    matched = stages(root, meta)
    scales = nominal_check(root, records, meta, profile)
    for name, data in (("summary", summary), ("cases", rows), ("screens", detail), ("losses", locations),
                       ("stages", matched), ("stage_summary", stage_summary(matched)), ("nominal", scales)):
        joint.env.write_table(root/f"{name}.csv", data)
    cov = load(records, "nominal_joint", stress.settings(meta)["joint"])["sig"][joint.index(meta, "QT06")]
    two.fb.save(root/"report.json", dict(model=meta["model"], group=meta["groups"]["D"],
                reference_k=stress.settings(meta)["joint"].tolist(), radius_mm=d.CLEAR_RADIUS_MM,
                screens=d.SCREENS, width_limit_pct=stress.SCREEN_LIMIT, dual_limit=stress.DUAL_LIMIT,
                geometric_emit_m=[np.sqrt(np.linalg.det(cov[j:j+2, j:j+2])) for _, j in d.PLANES],
                sigma_delta=np.sqrt(cov[5, 5]), summary=summary))
    return rows, matched, summary


def plot(root, rows, matched, summary):
    from matplotlib.figure import Figure
    from matplotlib.ticker import FormatStrFormatter

    fig = Figure(figsize=(12.8, 8), layout="constrained")
    (horizontal, vertical), (counts, clearance) = fig.subplots(2, 2)
    for ax in (horizontal, vertical, counts, clearance):
        ax.set_axisbelow(True)
        ax.grid(axis="y", color="#dde6ef")
        ax.spines[["top", "right"]].set_visible(False)
    colors = ["#2462a2", "#af4c1b"]
    policies = ["A + repeat", "D"]
    for ax, plane, label in ((horizontal, "x", "Horizontal"), (vertical, "y", "Vertical")):
        for i, p in enumerate(CONTROLS):
            group = [v for v in matched if v["strategy"] == p and v["plane"] == plane]
            values = np.array([[v[s] for s in STAGES] for v in group])
            x = np.arange(len(STAGES))+(i-.5)*.2
            ax.vlines(x, values.min(axis=0), values.max(axis=0), lw=2, color=colors[i], alpha=.6)
            ax.scatter(x, np.median(values, axis=0), color=colors[i], label=policies[i], zorder=3)
        ax.axhline(stress.DUAL_LIMIT, ls="--", color="#a3334c", lw=1)
        ax.axvline(1.5, color="#a1aab3", lw=1)
        ax.set(title=label+" Bmag   /   median and range", ylabel="Bmag", xticks=range(5),
               xticklabels=["QT06\nall", "QT06\nsurvivors", "SEP1\nmono", "SEP1\nno radiation", "SEP1\nfull"])
        ax.yaxis.set_major_formatter(FormatStrFormatter("%.3f"))
        ax.set_ylim(bottom=1., top=max(1.025, ax.get_ylim()[1]+.003))
        ax.legend(frameon=False, loc="upper left", ncol=2)
    for i, key in enumerate(REFERENCES):
        values = [r["combined"] for r in summary if r["reference"] == key]
        bars = counts.bar(np.arange(len(values))+(i-1)*.26, values, .26,
                          color=("#8492a0", "#008073", "#4169a9")[i],
                          label=("Linear design", "Nominal tracking", "QT06 only")[i])
        counts.bar_label(bars, padding=2)
    counts.set(title="All checks passed out of 24   /   10% width limit", ylim=(0, 30),
               xticks=range(5), xticklabels=["A", "A + repeat", "B", "C", "D"])
    counts.legend(frameon=False, ncol=3, loc="upper center")
    for p, color, name in zip((*CONTROLS, "C"), (*colors, "#008073"), (*policies, "C")):
        panel = [r for r in rows if r["strategy"] == p]
        clearance.scatter([r["margin_mm"] for r in panel], [100-r["transmission_pct"] for r in panel],
                          color=color, alpha=.7, label=name, s=27)
    clearance.set(title="Downstream envelope and losses   /   16.5 mm radius",
                  xlabel="Minimum clearance bound for 3σ ellipse (mm)", ylabel="Macroparticles lost (%)")
    clearance.legend(frameon=False, ncol=3, loc="upper right")
    fig.suptitle("HALF   /   What changes between QT06 and SEP1?", weight="bold", size=15)
    fig.savefig(root/"comparison.png", dpi=135)


def run(output, records, workers):
    output.mkdir(parents=True, exist_ok=True)
    root = Path(tempfile.mkdtemp(dir=output.resolve(), prefix="half_v327_"))
    print("Output", root, flush=True)
    with ProcessPoolExecutor(max_workers=workers) as pool:
        if records is None:
            records = root
            d.study.prepare(root, pool)
            joint.prepare(root, root)
            meta = two.read(root/"inputs.json")
            list(pool.map(partial(stress.track, root=root), frozen_jobs(meta)))
        else:
            for name in ("inputs.json", "D.json", "D.npy"):
                copyfile(records/name, root/name)
        command = stress.settings(two.read(root/"inputs.json"))["joint"]
        joint.track(("D", "native", "joint", command), root)
        list(pool.map(partial(replay, root=root, records=records), controls()))
    plot(root, *report(root, records))
    return root


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=Path(tempfile.gettempdir()))
    parser.add_argument("--records", type=Path, help="Reuse V3.26 tracking records")
    parser.add_argument("--jobs", type=int, default=4)
    args = parser.parse_args()
    run(args.output, args.records, args.jobs)
