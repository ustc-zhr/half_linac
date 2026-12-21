#!/usr/bin/env python3
"""V3.15. Fixed-BENY single-frame ENY optics and blind QT06 comparison."""
import argparse
from concurrent.futures import ProcessPoolExecutor
import csv
from functools import partial
from itertools import product
from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from scripts import validate_matching_stitch as stitch
from scripts import validate_twiss_optics_scan as optics

prev, prior, order = stitch.prev, stitch.prior, stitch.order
QE = optics.KNOBS[2:]
REACH = (3., 3.3, 3.5, 3.7, 4.4, 5.)  # low-side coverage targets in percent


def shortlist(knobs, dispersion, blur, sy, span):
    """Minimize the worst transverse contribution over the three parent groups."""
    allowed = (dispersion > 0) & (sy < .0013)
    choices = {}
    for label in ("N", "H"):
        target = prev.OPTICS[label]["k1"][-3:]
        choices[label] = int(np.flatnonzero(np.all(knobs == target, axis=1))[0])
    for pct in REACH:
        indices = np.flatnonzero(allowed & (dispersion*pct <= 100*span))
        if not len(indices):
            raise ValueError(f"No candidate for {pct}% coverage")
        choices[f"L{round(pct*10)}"] = int(indices[np.argmin(blur[indices])])
    return choices


def design(source, root, *, selector=shortlist):
    nominal, high = [prev.OPTICS[key]["k1"][-3:] for key in ("N", "H")]
    levels = [np.unique(np.r_[np.linspace(0, bound, 41), extra])
              for bound, extra in zip([*nominal[:2], high[-1]], high)]
    grid = np.array(list(product(*(range(len(level)) for level in levels))))
    knobs = np.column_stack([level[i] for level, i in zip(levels, grid.T)])
    model = prev.chain.isolated_model(root, line_name="ALL_ESA")
    model.assert_unchanged(prev.BASE["model"])
    # Build each QE transfer matrix once, with parent-specific upstream maps.
    options = {name: [] for name in QE}
    blur, sy = np.zeros((2, len(grid)))
    parents = []
    for group in prior.GROUPS:
        folder = prior.group_source(source, source/"stages", group)/stitch.study.PARENT
        full = prev.two.read(folder/"linear"/"tracking.json")
        _, pc, _, state, cov = prior.source_data(folder, prior.inputs(group)[stitch.study.PARENT])
        segment = prior.v2.restart(full, "PRF06", pc, float(state["lattice"]["C"]["TOTAL"]))
        names = segment["usedline"]
        fixed = [float(segment["lattice"][n]["K1"]) for n in optics.KNOBS[:2]]
        for j in range(1 if parents else max(map(len, levels))):
            values = fixed+[level[j % len(level)] for level in levels]
            mats = optics.linear(model, segment, root, values, individual=True)
            if not parents:
                for name in QE:
                    options[name].append(mats[names.index(name)])
        maps = np.eye(6)
        for n, mat in zip(names, mats, strict=True):
            if n in QE:
                mat = np.asarray(options[n])[grid[:, QE.index(n)]]
            maps = mat@maps
        if not parents:
            dispersion = -maps[:, 0, 5]
        np.testing.assert_allclose(-maps[:, 0, 5], dispersion, atol=1.e-9)
        sx = np.linalg.norm(maps[:, 0, :2]@np.linalg.cholesky(cov["PRF06"][:2, :2]), axis=1)
        sy = np.maximum(sy, np.linalg.norm(maps[:, 2, 2:4]@np.linalg.cholesky(cov["PRF06"][2:4, 2:4]), axis=1))
        blur = np.maximum(blur, sx/np.maximum(abs(dispersion), 1.e-12))
        parents.append((segment, fixed, maps))
    span = (prev.hybrid.PEAK_PX+.5)*optics.PIXEL
    choices = selector(knobs, dispersion, blur, sy, span)
    settings = {}
    for label, i in choices.items():
        qe = knobs[i].tolist()
        for segment, fixed, maps in parents:
            check = optics.linear(model, segment, root, fixed+qe, individual=False)
            np.testing.assert_allclose(check[-1, :4], maps[i, :4], rtol=1.e-9, atol=1.e-9)
        settings[label] = dict(k1=qe, eta_m=dispersion[i], linear_reach_pct=100*span/dispersion[i],
                               transverse_pct=100*blur[i], vertical_mm=sy[i]*1000)
    frontier = []
    for i in np.argsort(dispersion):
        if dispersion[i] < span/.08 or sy[i] >= .0013:
            continue
        if not frontier or 100*blur[i] < frontier[-1]["transverse_pct"]:
            frontier.append(dict(eta_m=dispersion[i], linear_reach_pct=100*span/dispersion[i],
                                 transverse_pct=100*blur[i], **dict(zip(QE, knobs[i]))))
    prior.env.write_table(root/"frontier.csv", frontier)
    prev.two.fb.save(root/"design.json", dict(grid=len(grid), settings=settings))
    return settings


def invert(cal, delta, px):
    """Trim folds only if the whole discarded branch stays off the sensor."""
    if not np.all(np.isfinite(px)):
        raise ValueError("Invalid dispersion probe")
    first = int(np.argmin(px))
    if np.any(px[:first+1] >= -.5) or np.any(np.diff(px[first:]) <= 0):
        return None
    return stitch.inverse_response(cal.width, px[first:], delta[first:])


def calibrations(root, settings):
    valid = {}
    with np.load(root/"probe.npz") as probe:
        delta = probe["delta"]
        for label, cfg in settings.items():
            cal = stitch.camera()
            px = cal.axis+cal.scale*probe[label]
            response = invert(cal, delta, px)
            turn = int(np.argmin(px))
            slope = np.interp(0., delta, np.gradient(px, delta))/abs(cal.scale)
            cfg.update(probe_eta_m=slope, min_pixel=px[turn], turn_pct=100*delta[turn] if turn else None,
                       low_pct=None, high_pct=None)
            if response is not None:
                cfg.update(low_pct=100*response["low"], high_pct=100*response["high"])
                cal.response[0] = response
                valid[label] = cal
    return valid


def track_fixed(task, root, settings, *, sample_qe02=False):
    """Track through BENY once, then use the same exit particles at every QE setting."""
    section, truth, beam, pc, target = stitch.segment(task)
    lattice, path = section["lattice"], section["usedline"]
    start = path.index("BENY")+1
    lattice["BENY"]["FSE"] = "0"
    lattice["EXIT315"] = dict(lattice["ENY"], NAME="EXIT315", FILENAME="exit.out")
    section["usedline"] = path[:start]+["EXIT315"]
    arrays = {}
    with tempfile.TemporaryDirectory(dir=root) as tmp:
        folder = Path(tmp)
        model = prev.chain.isolated_model(folder, line_name="ALL_ESA")
        model.assert_unchanged(prev.BASE["model"])
        line = SimpleNamespace(backend=model.backend, names=section["usedline"])
        prior.v2.write_beam(folder/"beam.sdds", beam)

        def transport():
            cen, sig = prior.v2.tracking.run_particle_tracking(line, section, folder, lambda: False)
            if min(cen["Particles"][1:]) != beam.shape[1]:
                raise ValueError("Loss in the fixed-field transport")
            xy = prev.chain.columns(folder/"tracking.cen", ("Cx", "Cy"))
            profile = np.column_stack((xy["Cx"], np.sqrt(sig[:, 0, 0]), xy["Cy"], np.sqrt(sig[:, 2, 2])))
            return cen, sig, profile

        cen, sig, before = transport()
        idx = cen["ElementName"].index("QT06")
        check = prior.moments(sig[idx, :2, :2], pc, target, "x")
        np.testing.assert_allclose(check["x_bmag"], truth, rtol=1.e-9)
        section["control"]["run_setup"]["p_central"] = str(cen["pCentral"][-1])
        section["control"]["sdds_beam"]["input"] = '"exit.out"'
        branch = ["C", *path[start:]]
        if sample_qe02:
            for marker, offset in (("Q2IN", 0), ("Q2OUT", 1)):
                lattice[marker] = dict(lattice["ENY"], NAME=marker, FILENAME=marker+".out")
                branch.insert(branch.index("QE02")+offset, marker)
        line.names = section["usedline"] = branch
        for label, cfg in settings.items():
            for name, k in zip(QE, cfg["k1"], strict=True):
                lattice[name]["K1"] = str(k)
            cen, _, after = transport()
            rows = [cen["ElementName"].index(q) for q in QE]
            points = [i for j in rows for i in (j-1, j)]+[-1]
            arrays["profile"+label] = np.vstack((before[-1], after[points]))
            columns = ("x", "y", "particleID") if sample_qe02 else ("x", "y")
            col = prev.chain.columns(folder/"ENY.out", columns)
            if sample_qe02:
                edges = []
                for marker in ("Q2IN", "Q2OUT"):
                    edge = prev.chain.columns(folder/(marker+".out"), ("x", "particleID"))
                    np.testing.assert_array_equal(edge["particleID"], col["particleID"])
                    edges.append(np.abs(edge["x"]))
                arrays["extent"+label] = np.maximum(*edges)
            arrays[label] = np.array([col["x"], col["y"]])
            if arrays[label].shape != (2, beam.shape[1]):
                raise ValueError("Incomplete ENY image")
    np.savez(root/f"frames_{task[-1]}.npz", **arrays)
    print("tracked", task[-1], flush=True)


def evaluate(task, root, cals):
    with np.load(root/f"frames_{task[-1]}.npz") as data:
        spectra = {k: stitch.variants({0: data[k]}, (0,), cal, task[-1]) for k, cal in cals.items()}
    stitch.fit_spectra(task, root, spectra)


def tune(pool, tasks, root):
    """Use one calibration beam from each group for a separate nonlinear check."""
    sample = [t for t in tasks if t[2] == "calibration"][::order.PER_GROUP]
    if tuple(t[3] for t in sample) != prior.GROUPS:
        raise ValueError("Missing calibration group")
    n = prev.OPTICS["N"]["k1"][-3:]
    levels = np.linspace(prev.OPTICS["H"]["k1"][-2], n[1], 9)
    options = {f"C{i}": dict(k1=[n[0], k, n[2]]) for i, k in enumerate(levels)}
    folder = root/"tuning"
    folder.mkdir()
    probe = pool.submit(stitch.track, sample[0], folder, settings=options, probe=True)
    list(pool.map(partial(stitch.track, root=folder, settings=options), sample))
    probe.result()
    cals = calibrations(folder, options)
    errors = {key: [] for key in cals}
    for task in sample:
        _, beam, pc, *_ = prev.load_case(task)
        with np.load(folder/f"frames_{task[-1]}.npz") as data:
            for key, cal in cals.items():
                hist = stitch.project(data[key], 0, cal, 0.)
                x, w = prev.normalized(stitch.CENTERS, hist*cal.response[0]["valid"])
                errors[key].append(100*(np.sqrt(w@x**2)/(beam[5]/pc).std()-1))
    winner = min(errors, key=lambda key: max(abs(e) for e in errors[key]))
    prev.two.fb.save(root/"tuning.json", dict(options=options, rms_bias_pct=errors,
                                             seeds=[t[-1] for t in sample], winner=winner))
    return winner, options[winner]


def profiles(root, settings, seeds):
    stations = ("BENY", "QE01_in", "QE01", "QE02_in", "QE02", "QE03_in", "QE03", "ENY")
    samples = {name: [] for name in settings}
    for seed in seeds:
        with np.load(root/f"frames_{seed}.npz") as data:
            for name in settings:
                samples[name].append(data["profile"+name])
    rows = []
    for name, measured in samples.items():
        values = np.array(measured)*1000
        if values.shape != (len(seeds), len(stations), 4):
            raise ValueError("Missing aperture sample")
        for i, station in enumerate(stations):
            x, sx, y, sy = values[:, i].T
            rows.append(dict(plan=name, station=station, max_abs_x_mm=max(abs(x)), max_abs_y_mm=max(abs(y)),
                             max_env_x_mm=max(abs(x)+3*sx), max_env_y_mm=max(abs(y)+3*sy)))
    return rows


def calibration_check(root, cals, settings, seeds):
    """Compare the local dispersion and the inverse probe map on identical pixels."""
    with (prev.ASSETS/"half_matching_scan_order_inputs.csv").open() as stream:
        inputs = {int(r["seed"]): r for r in csv.DictReader(stream)}
    rows = []
    for seed in seeds:
        sigma = float(inputs[seed]["sigma_delta"])
        with np.load(root/f"frames_{seed}.npz") as data:
            for label, cal in cals.items():
                x, y = data[label]
                col = np.rint(cal.axis+cal.scale*x).astype(int)
                row = np.rint(abs(cal.scale)*y).astype(int)+cal.height//2
                seen = (col >= 0) & (col < cal.width) & (row >= 0) & (row < cal.height)
                delta = cal.response[0]["delta"][col[seen]]
                linear = (col[seen]-cal.axis)/abs(cal.scale)/settings[label]["probe_eta_m"]
                rows.append(dict(seed=seed, split=inputs[seed]["split"], plan=label,
                                 missed=int((~seen).sum()), linear_pct=100*(linear.std()/sigma-1),
                                 probe_pct=100*(delta.std()/sigma-1)))
    prior.env.write_table(root/"calibration.csv", rows)


def stitch_reference(rows):
    """Compare like-for-like condition labels against the frozen V3.14 H replay."""
    path = prev.ASSETS/"half_matching_stitch.csv"
    with path.open() as stream:
        old = list(csv.DictReader(stream))

    def key(row):
        return row["split"], row["strategy"], row["method"], int(row["repeat"])

    single = {key(r): r for r in old if r["plan"] == "single"}
    current = {key(r): r for r in rows if r["plan"] == "H"}
    if current.keys() != single.keys():
        raise ValueError("Incomplete H reference")
    fields = ("settings", "true_pass", "invalid_fit", "confirmed", "false_pass", "false_fail", "review",
              "rms_bias_pct", "rms_abs_p90_pct", "error_p90", "delta_full_p90")
    for k, record in current.items():
        np.testing.assert_allclose([record[f] for f in fields], [float(single[k][f]) for f in fields],
                                   rtol=0, atol=1.e-9)
    return [dict(r, repeat=int(r["repeat"])) for r in old
            if r["plan"] in ("pair", "offset") and key(r) in single]


def report(root, settings):
    rows, seeds = stitch.comparisons(root)
    reference = stitch_reference(rows)
    cals = calibrations(root, settings)
    if len(rows) != len(cals)*len(reference)//2:
        raise ValueError("Missing single-frame comparison")
    orbit = profiles(root, settings, seeds)
    calibration_check(root, cals, settings, seeds)
    prior.env.write_table(root/"comparison.csv", rows+reference)
    prior.env.write_table(root/"profiles.csv", orbit)
    meta = dict(design=prev.two.read(root/"design.json"), tune=prev.two.read(root/"tuning.json"),
                settings=settings, budget=stitch.BUDGET, repeats=stitch.REPEATS,
                model=prev.BASE["model"], baseline=prev.two.study.digest(prev.ASSETS/"half_matching_stitch.csv"))
    prev.two.fb.save(root/"report.json", meta)
    plot(root, settings, rows+reference, orbit)


def run(output, source, parents, jobs):
    output.mkdir(parents=True, exist_ok=True)
    root = Path(tempfile.mkdtemp(prefix="half_v315_", dir=output.resolve()))
    print("Output", root, flush=True)
    with ProcessPoolExecutor(max_workers=jobs) as pool:
        if parents is None:
            if source is not None and (source/"stages").is_dir():
                parents = source
            else:
                parents = root
                stitch.study.prepare(root, pool)
        tasks = order.tasks(parents, source or root)
        if source is None:
            list(pool.map(order.simulate, tasks))
        settings = design(parents, root)
        label, candidate = tune(pool, tasks, root)
        settings[label] = candidate
        stitch.track(tasks[0], root, probe=True, settings=settings)
        cals = calibrations(root, settings)
        list(pool.map(partial(track_fixed, root=root, settings=settings), tasks))
        list(pool.map(partial(evaluate, root=root, cals=cals), tasks))
    report(root, settings)
    return root


def plot(root, settings, rows, orbit):
    from matplotlib.figure import Figure

    fig = Figure(figsize=(12, 8), layout="constrained")
    (response, envelope), (shift, passes) = fig.subplots(2, 2)
    colors = ["#6b7280", "#45608c", "#08735f", "#954478", "#987442", "#5b7c99",
              "#ba5818", "#ac3840", "#008b92"]
    titles = ("A    Probe response at the low-energy edge", "B    Worst horizontal envelope",
              "C    Prediction shift from the full spectrum", "D    Correctly accepted  /  99 true passes")
    for ax, title in zip(fig.axes, titles):
        ax.set_title(title, loc="left", weight="bold", pad=12)
        ax.grid(alpha=.16)
        ax.set_axisbelow(True)
        ax.spines[["top", "right"]].set_visible(False)
    cal = stitch.camera()
    response.axhspan(-.5, cal.width, color="#c7dbed", alpha=.35)
    response.axhline(-.5, color="#697689", lw=1.)
    stations = ["BENY", "Q1 in", "Q1 out", "Q2 in", "Q2 out", "Q3 in", "Q3 out", "ENY"]
    with np.load(root/"probe.npz") as probe:
        for (key, cfg), color in zip(settings.items(), colors, strict=True):
            if key in ("L33", "L35"):
                continue
            response.plot(100*probe["delta"], cal.axis+cal.scale*probe[key], label=key, color=color,
                          ls="--" if cfg["low_pct"] is None else "-")
            if cfg["low_pct"] is not None:
                values = [r["max_env_x_mm"] for r in orbit if r["plan"] == key]
                envelope.plot(stations, values, marker="o", ms=4, label=key, color=color)
    response.set(xlim=(-8, -1), ylim=(-180, 550), xlabel="Relative momentum (%)", ylabel="ENY column (px)")
    response.legend(frameon=False, fontsize=9, ncols=2, loc="upper left")
    envelope.set(ylabel="Max |mean x| + 3σx (mm)")
    envelope.tick_params(axis="x", labelsize=9)
    envelope.legend(frameon=False, fontsize=9, ncols=3, loc="lower left")
    names = [k for k in settings if settings[k]["low_pct"] is not None]+["pair", "offset"]
    positions = np.arange(len(names))
    for ax in (shift, passes):
        ax.axvspan(len(names)-2.5, len(names)-.5, color="#c7dbed", alpha=.35)
        ax.set_xticks(positions, names, fontsize=9)
        ax.set_xlim(-.5, len(names)-.5)
    observed = [r for r in rows if r["method"] == "monitor" and r["split"] != "calibration"]
    for i, (key, label, color) in enumerate((("test", "Resampled", "#45608c"), ("combined", "Halo + drift", "#ba5818"))):
        values = [max(float(r["delta_full_p90"]) for r in observed if r["plan"] == name and r["split"] == key)
                  for name in names]
        shift.scatter(positions+(i-.5)*.17, values, label=label, color=color)
    shift.set(yscale="log", ylabel="Worst P90 |ΔBmag|")
    shift.legend(frameon=False, loc="upper center", bbox_to_anchor=(.5, -.09), ncols=2)
    for i, (strategy, color) in enumerate(zip(prev.STRATEGIES, ("#08735f", "#45608c"))):
        values = np.array([[int(r["confirmed"]) for r in observed if r["split"] == "combined"
                            and r["plan"] == name and r["strategy"] == strategy] for name in names])
        mid = np.median(values, axis=1)
        passes.bar(positions+(i-.5)*.38, mid, width=.37, label=strategy.capitalize(), color=color,
                   yerr=[mid-values.min(axis=1), values.max(axis=1)-mid], capsize=2)
    passes.set(ylabel="Median and range, halo + drift")
    passes.legend(frameon=False, loc="upper center", bbox_to_anchor=(.5, -.09), ncols=2)
    fig.suptitle("HALF   /   Single-frame ENY optics at fixed BENY field", weight="bold", size=16)
    fig.savefig(root/"comparison.png", dpi=145)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=Path(tempfile.gettempdir()))
    parser.add_argument("--source", type=Path, help="Reuse the 192 V3.12 scan records")
    parser.add_argument("--parents", type=Path, help="Reuse V3.11 nominal inputs")
    parser.add_argument("--jobs", type=int, default=4)
    args = parser.parse_args()
    run(args.output, args.source, args.parents, args.jobs)
