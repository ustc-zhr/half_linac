#!/usr/bin/env python3
"""V3.9. Isolate momentum and orbit effects from QT02 entrance to QT06 exit."""
import argparse
from concurrent.futures import ProcessPoolExecutor
import csv
from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from scripts import validate_matching_reliability as study

env, two, chain, v2 = study.env, study.two, study.chain, study.v2
DATA = ROOT/"docs"/"analysis"/"assets"/"half_matching_reliability"
START, END = "QT02", "QT06"
CHECKS = ("PRF06", "PRF07", "PRF08", "PRF09", END)
SEEDS = tuple(range(3901, 3913))
NAMES = env.QT[1:]


def inputs(method="linear"):
    with DATA.with_suffix(".csv").open() as stream:
        return {r["scenario"]: r for r in csv.DictReader(stream) if r["method"] == method}


def rebuild(task):
    base, root, case, method = task
    name = case["name"]
    path = root/name
    path.mkdir()
    recipe = inputs(method)[name]
    settings = {n: float(recipe[n]) for n in study.NAMES}
    two.track(base/case["beam"], path/"linear", None, settings)


def prepare(root, source, pool):
    if source is not None:
        return source.resolve()
    base, _, _, _, hashes = env.prepare(root, None)
    stages = root/"stages"
    stages.mkdir()
    beam = v2.load_beam(base/"input.sdds")
    list(pool.map(study.freeze_variant, [(base, stages, n, b) for n, b in study.variants(beam)]))
    list(pool.map(rebuild, [(stages, stages, case, "linear") for case in study.scenarios()]))
    if hashes != two.fb.fingerprints(base):
        raise ValueError("Changed injector files")
    return stages


def variants(beam, pc, seeds=SEEDS):
    yield "original", 0, beam
    mono = beam.copy()
    mono[5] = pc
    yield "mono", 0, mono
    centered = beam.copy()
    centered[:2] -= centered[:2].mean(axis=1, keepdims=True)
    yield "center", 0, centered
    for seed in seeds:
        perm = np.random.default_rng(seed).permutation(beam.shape[1])
        sample = beam.copy()
        sample[5] = beam[5, perm]
        yield "shuffle", seed, sample
        if seed == seeds[0]:
            # Retain the entire longitudinal phase space as an additional control.
            sample = sample.copy()
            sample[4] = beam[4, perm]
            yield "shuffle_tp", seed, sample


def moments(cov, pc, target, plane):
    values = v2.tracking._moments(cov, pc)
    if values["beta"] is None:
        raise ValueError("Invalid projection")
    twiss = two.match.TwissTarget(values["beta"], values["alpha"])
    design = two.match.TwissTarget(target[plane+"_design_beta"], target[plane+"_design_alpha"])
    values["bmag"] = two.match.mismatch(twiss, design)
    return {plane+"_"+key: val for key, val in values.items() if key != "gamma"}


def track(model, state, folder, beam, pc, linear=False):
    folder.mkdir()
    v2.write_beam(folder/"beam.sdds", beam)
    section = SimpleNamespace(backend=model.backend, names=state["usedline"])
    cen, sig = v2.tracking.run_particle_tracking(section, state, folder, lambda: False)
    if (cen["ElementName"][-1] != END or min(cen["Particles"][1:]) != beam.shape[1]
            or max(cen["Particles"][1:]) != beam.shape[1]):
        raise ValueError("Lost particles or wrong target")
    np.testing.assert_allclose(cen["pCentral"][1:], pc, rtol=1e-12)
    np.testing.assert_allclose(sig[1, :4, :4], np.cov(beam[:4], bias=True), rtol=1e-9, atol=1e-21)
    maps = None
    if linear:
        maps = v2.tracking._segment_maps(section, state, folder, 1, cen, lambda: False)
    return cen, sig, maps


def source_data(folder, recipe):
    path = folder/"linear"
    state = two.read(path/"tracking.json")
    for name in study.NAMES:
        if float(state["lattice"][name]["K1"]) != float(recipe[name]):
            raise ValueError("Unexpected V3.8 K1 at "+name)
    cen = chain.columns(path/"tracking.cen", ("ElementName", "Particles", "pCentral", "Charge"))
    i = cen["ElementName"].index("CHECK_"+START)
    beam = v2.load_beam(path/(START+".out"))
    pc, charge = float(cen["pCentral"][i]), float(cen["Charge"][i])
    if beam.shape[1] != cen["Particles"][i] or beam.shape[1] != int(recipe["entering"])-int(recipe["lost"]):
        raise ValueError("Incompatible input count")
    original = np.load(path/"covariance.npy")
    target = two.read(env.REF)["groups"]["D"]["stations"][END]
    segment = v2.restart(state, START, pc, charge)
    segment["usedline"] = segment["usedline"][:segment["usedline"].index(END)+1]
    return beam, pc, target, segment, {n: original[cen["ElementName"].index(n)] for n in CHECKS}


def simulate(task):
    source, root, case, recipe, method_group = task
    folder = root/case
    folder.mkdir()
    beam, pc, target, state, original = source_data(source/case, recipe)
    model = chain.isolated_model(folder, line_name="ALL_ESA")
    model.assert_unchanged(two.read(DATA.with_suffix(".json"))["model"])
    delta = beam[5]/pc-1
    correlation = np.corrcoef(beam[:4], delta)[:4, -1].tolist()
    meta = dict(case=case, particles=beam.shape[1], pc=pc, sigma_delta=float(delta.std()),
                mean_delta=float(delta.mean()), centroid=beam[:4].mean(axis=1).tolist(),
                correlation=correlation, k1={n: float(recipe[n]) for n in NAMES},
                sha256=two.study.digest(source/case/"linear"/"QT02.out"))
    rows = []
    trials = variants(beam, pc) if method_group == "linear" else [("original", 0, beam)]
    for method, seed, sample in trials:
        with tempfile.TemporaryDirectory(dir=folder) as tmp:
            cen, sig, maps = track(model, state, Path(tmp)/"run", sample, pc, method == "original")
        names = cen["ElementName"]
        if method == "original":
            np.save(folder/"maps.npy", maps)
            np.save(folder/"covariance.npy", sig)
            two.fb.save(folder/"names.json", list(names))
            for n in CHECKS:
                np.testing.assert_allclose(sig[names.index(n), :4, :4], original[n][:4, :4],
                                           rtol=1e-8, atol=1e-20)
        row = dict(case=case, method=method, seed=seed)
        for p, j in chain.PLANES:
            row.update(moments(sig[-1, j:j+2, j:j+2], pc, target, p))
            if method == "original":
                np.testing.assert_allclose(row[p+"_bmag"], float(recipe["qt_"+p]), rtol=1e-9)
        for n in CHECKS[:-1]:
            row[n+"_x_mm"] = float(np.sqrt(sig[names.index(n), 0, 0])*1e3)
        rows.append(row)
    two.fb.save(folder/"meta.json", meta)
    two.fb.save(folder/"tracks.json", rows)
    print(case, "verified", len(rows), flush=True)


GROUPS = ("linear", "D", "T29-4")


def group_source(root, source, method):
    return source if method == "linear" else root/("inputs_"+method)


def run_group(root, source, method, pool):
    data = group_source(root, source, method)
    if method != "linear":
        data.mkdir()
        list(pool.map(rebuild, [(source, data, case, method) for case in study.scenarios()]))
    directory = root/method
    directory.mkdir()
    list(pool.map(simulate, [(data, directory, name, row, method) for name, row in inputs(method).items()]))


def chromatic_maps(state, plane, delta):
    """Momentum-dependent hard-edge maps for the static, uncoupled QT section."""
    delta = np.atleast_1d(delta)
    if not np.isfinite(delta).all() or min(delta) <= -1:
        raise ValueError("Invalid momentum")
    m = np.broadcast_to(np.eye(2), (len(delta), 2, 2)).copy()
    for n in state["usedline"][1:]:
        e = state["lattice"][n]
        length = float(e.get("L", 0.))
        if e["TYPE"] == "QUAD" and float(e["K1"]):
            k = float(e["K1"])*(1 if plane == "x" else -1)/(1+delta)
            w = np.sqrt(abs(k))
            c, s = ((np.cos(w*length), np.sin(w*length)/w) if k[0] > 0
                    else (np.cosh(w*length), np.sinh(w*length)/w))
            m = np.stack([c, s, -k*s, c], axis=1).reshape(-1, 2, 2) @ m
        elif e["TYPE"] in ("DRIF", "QUAD"):
            m[:, 0] += length*m[:, 1]
        elif length or float(e.get("KICK", 0)) or e["TYPE"] not in ("WATCH", "MONI", "HKICK", "VKICK"):
            raise ValueError("Not a static drift/quad section: "+n)
        if n in CHECKS:
            yield n, m.copy()


def mixture(maps, weights, delta, mean, cov, cross):
    """Total covariance with linear conditional centroid and constant slice covariance."""
    centered = delta-weights@delta
    var = weights@centered**2
    slope = cross/var if var > 0 else np.zeros(2)
    within = cov-var*np.outer(slope, slope)
    if (var == 0 and np.any(cross)) or np.linalg.eigvalsh(within)[0] < -1e-12*np.max(np.abs(cov)):
        raise ValueError("Incompatible momentum correlations")
    local = mean+centered[:, None]*slope
    projected = np.einsum("nij,nj->ni", maps, local)
    projected -= weights@projected
    return (np.einsum("n,nij->ij", weights, maps@within@maps.transpose(0, 2, 1))
            + (projected.T*weights)@projected)


def predictions(state, beam, pc, sigma, maps, names, plane, j):
    delta = beam[5]/pc-1
    x = beam[j:j+2].T
    mean = x.mean(axis=0)
    cov = np.cov(x, rowvar=False, bias=True)
    cross = (x-mean).T@(delta-delta.mean())/len(x)
    weights = np.full(len(delta), 1/len(delta))
    nodes, normal_weights = np.polynomial.hermite.hermgauss(12)
    normal = delta.mean()+np.sqrt(2)*delta.std()*nodes
    normal_weights /= np.sqrt(np.pi)
    profiles = v2.tracking.build_linear_profiles(sigma, maps, j)
    eps = 1.e-5
    actual = chromatic_maps(state, plane, delta)
    gaussian = chromatic_maps(state, plane, normal)
    derivative = chromatic_maps(state, plane, np.array([-eps, 0., eps]))
    for (name, a), (b, g), (c, h) in zip(actual, gaussian, derivative, strict=True):
        if name != b or name != c:
            raise ValueError("Different prediction stations")
        index = names.index(name)-1  # segment maps start after the charge marker
        r = maps[index, j:j+2, j:j+2]
        np.testing.assert_allclose(h[1], r, atol=1e-10, rtol=1e-10)
        jac = np.column_stack((r, (h[2]-h[0])@mean/(2*eps)))
        optics = {label: values[index] for label, values in profiles.items()}
        optics["orbit_jacobian"] = jac@sigma[np.ix_([j, j+1, 5], [j, j+1, 5])]@jac.T
        optics["spectrum_only"] = mixture(a, weights, delta, mean, cov, np.zeros(2))
        optics["rms_corr"] = mixture(g, normal_weights, normal, mean, cov, cross)
        optics["spectrum_corr"] = mixture(a, weights, delta, mean, cov, cross)
        projected = np.einsum("nij,nj->ni", a, x)
        optics["particle_chromatic"] = np.cov(projected, rowvar=False, bias=True)
        yield name, optics


def analyze(source, folder, case, recipe):
    beam, pc, target, state, _ = source_data(source/case, recipe)
    sig = np.load(folder/"covariance.npy")
    maps = np.load(folder/"maps.npy")
    names = two.read(folder/"names.json")
    rows = {}
    for p, j in chain.PLANES:
        for station, estimates in predictions(state, beam, pc, sig[1], maps, names, p, j):
            for method, cov in estimates.items():
                row = rows.setdefault(method, dict(case=case, method=method, seed=0))
                if station == END:
                    row.update(moments(cov, pc, target, p))
                elif p == "x":
                    row[station+"_x_mm"] = float(1e3*np.sqrt(cov[0, 0]))
    meta = two.read(folder/"meta.json")
    meta["x_max_external_map"] = float(np.max(abs(maps[:, :2, 2:])))
    return meta, two.read(folder/"tracks.json")+list(rows.values())


def collect(root, source):
    rows, cases = [], []
    for group in GROUPS:
        data = group_source(root, source, group)
        for case, recipe in inputs(group).items():
            meta, results = analyze(data, root/group/case, case, recipe)
            cases.append(dict(group=group, **meta))
            truth = results[0]
            if truth["method"] != "original":
                raise ValueError("Missing original tracking reference")
            for r in results:
                r.update(group=group, x_error=r["x_bmag"]-truth["x_bmag"],
                         x_pass=r["x_bmag"] <= env.LIMIT, x_truth_pass=truth["x_bmag"] <= env.LIMIT)
                for n in CHECKS[:-1]:
                    field = n+"_x_mm"
                    r[n+"_error_pct"] = 100*(r[field]/truth[field]-1)
                rows.append(r)
    env.write_table(root/"comparison.csv", rows)
    return cases, rows


def sensitivity(root, source, cases, rows):
    """Vary only the information supplied to the estimator, keeping the tracking reference fixed."""
    output = []
    nominal = next(c for c in cases if c["group"] == "linear" and c["case"] == "nominal_clean")
    prior = np.array(nominal["correlation"][:2])
    for meta in cases:
        group, case, pc = meta["group"], meta["case"], meta["pc"]
        data = group_source(root, source, group)
        beam, _, target, state, _ = source_data(data/case, inputs(group)[case])
        delta, x = beam[5]/pc-1, beam[:2].T
        mean, cov = x.mean(axis=0), np.cov(x, rowvar=False, bias=True)
        rho = np.array(meta["correlation"][:2])
        truth = next(r["x_bmag"] for r in rows if r["case"] == case and
                     r["group"] == group and r["method"] == "original")

        def append(label, spectrum, corr):
            sigma = spectrum.std()
            cross = np.sqrt(np.diag(cov))*sigma*corr
            weights = np.full(len(spectrum), 1/len(spectrum))
            *_, (_, a) = chromatic_maps(state, "x", spectrum)
            estimate = mixture(a, weights, spectrum, mean, cov, cross)
            value = moments(estimate, pc, target, "x")["x_bmag"]
            output.append(dict(group=group, case=case, variant=label,
                               fraction=len(spectrum)/len(delta), sigma_delta=float(sigma),
                               rho_x=float(corr[0]), rho_xp=float(corr[1]),
                               predicted=value, truth=truth, error=value-truth,
                               correct=(value <= env.LIMIT) == (truth <= env.LIMIT)))

        for cut in (.004, .008, .015):
            visible = delta[delta >= -cut]
            recentered = visible-visible.mean()+delta.mean()
            append(f"cut_{cut}", recentered, rho)
            if cut == .008:
                restored = (recentered-delta.mean())*delta.std()/visible.std()+delta.mean()
                append("cut_restore_rms", restored, rho)
        for scale in (.9, 1.1):
            append(f"rho_{scale}", delta, scale*rho)
        append("frozen_rho", delta, prior)
    env.write_table(root/"sensitivity.csv", output)
    return output


def scan_check(root, source, cases):
    """Replace only the transverse covariance with V3.8 PRF07 scan fits."""
    with DATA.with_name(DATA.stem+"_widths.csv").open() as stream:
        widths = [r for r in csv.DictReader(stream) if r["source"] == START]
    output = []
    for meta in cases:
        if meta["group"] != "linear":
            continue
        case, pc = meta["case"], meta["pc"]
        recipe = inputs()[case]
        beam, _, target, state, _ = source_data(source/case, recipe)
        delta = beam[5]/pc-1
        weights = np.full(len(delta), 1/len(delta))
        *_, (_, a) = chromatic_maps(state, "x", delta)
        grid = [r for r in widths if r["scenario"] == case]
        if len(grid) != 15:
            raise ValueError("Incomplete PRF07 grid")
        for method in ("particle", "image", "subset"):
            points = grid[study.scan_window(1, 0)] if method == "subset" else grid
            projections = [study.transport(state, START, "PRF07", {START: float(r["command"])}, "x")[0]
                           for r in points]
            key = "particle_x_mm" if method == "particle" else "image_x_mm"
            fit = chain.reconstruct_beam_matrix(projections, [float(r[key])*.001 for r in points])
            if not fit.valid:
                raise ValueError("V3.8 QT02 reconstruction changed")
            cov = np.asarray(fit.beam_matrix)
            cross = np.array(meta["correlation"][:2])*np.sqrt(np.diag(cov))*delta.std()
            within = cov-np.outer(cross, cross)/delta.var()
            value = None
            if np.linalg.eigvalsh(within)[0] >= 0:
                estimate = mixture(a, weights, delta, beam[:2].mean(axis=1), cov, cross)
                value = moments(estimate, pc, target, "x")["x_bmag"]
            output.append(dict(case=case, method=method, truth=float(recipe["qt_x"]),
                               predicted=value, compatible=value is not None))
    env.write_table(root/"scan.csv", output)
    return output


def accuracy(values):
    truth = np.array([a for a, _ in values])
    predicted = np.array([b for _, b in values])
    passed = truth <= env.LIMIT
    estimated = predicted <= env.LIMIT
    if not np.isfinite(predicted).all() or not np.isfinite(truth).all():
        raise ValueError("Missing Bmag")
    return dict(n=len(values), correct=int(sum(passed == estimated)),
                false_pass=int(sum(~passed & estimated)), false_fail=int(sum(passed & ~estimated)),
                median_abs_error=float(np.median(abs(predicted-truth))),
                max_abs_error=float(max(abs(predicted-truth))))


MODELS = ("linear2", "linear6", "orbit_jacobian", "spectrum_only",
          "rms_corr", "spectrum_corr", "particle_chromatic")


def report(root, source):
    cases, rows = collect(root, source)
    tests = sensitivity(root, source, cases, rows)
    scan_check(root, source, cases)
    truth = {(r["group"], r["case"]): r["x_bmag"] for r in rows if r["method"] == "original"}
    summary = {m: accuracy([(truth[r["group"], r["case"]], r["x_bmag"])
                            for r in rows if r["method"] == m]) for m in MODELS}
    effects = {k: accuracy([(t["truth"], t["predicted"]) for t in tests if t["variant"] == k])
               for k in dict.fromkeys(t["variant"] for t in tests)}
    meta = dict(model=two.read(DATA.with_suffix(".json"))["model"], seeds=SEEDS, threshold=env.LIMIT,
                reference=two.study.digest(DATA.with_suffix(".csv")),
                widths=two.study.digest(DATA.with_name(DATA.stem+"_widths.csv")), cases=cases, summary=summary,
                sensitivity=effects)
    two.fb.save(root/"report.json", meta)
    plot(root, rows, effects)
    return meta


def plot(root, rows, effects):
    from matplotlib.figure import Figure

    fig = Figure(figsize=(12, 8), layout="constrained")
    (control, screen), (prediction, stress) = fig.subplots(2, 2)
    blue, green, orange, grey = "#306aa3", "#007e67", "#b64b21", "#4f6173"
    for ax, title in zip(fig.axes, ("A    QT06 after changing the QT02 input", "B    Horizontal RMS prediction error",
                                    "C    QT06 prediction across 30 settings", "D    Sensitivity of the pass / fail decision")):
        ax.set_title(title, loc="left", fontsize=12, weight="bold", pad=10)
        ax.spines[["top", "right"]].set_visible(False)
        ax.grid(alpha=.18)
        ax.set_axisbelow(True)
    for i, (method, color) in enumerate(zip(("original", "mono", "center", "shuffle"),
                                            (orange, blue, green, grey))):
        g = [r for r in rows if r["group"] == "linear" and r["method"] == method]
        control.scatter(i+np.linspace(-.16, .16, len(g)), [r["x_bmag"] for r in g],
                        s=18 if i == 3 else 32, alpha=.65, color=color)
    control.axhline(env.LIMIT, color=orange, ls=":")
    control.set_xticks(range(4), ("Original", "One momentum", "Centered X", "Shuffled p"))
    control.set_ylabel("Tracked horizontal Bmag")
    for method, color, label, mark in (("linear6", grey, "First order", "o"),
                                       ("spectrum_only", orange, "Spectrum only", "^"),
                                       ("spectrum_corr", green, "Spectrum + correlations", "s"),
                                       ("particle_chromatic", blue, "Particle maps", "D")):
        g = [r for r in rows if r["method"] == method]
        if method != "particle_chromatic":
            prediction.scatter([r["x_bmag"]-r["x_error"] for r in g], [r["x_bmag"] for r in g],
                               s=26, marker=mark, color=color, alpha=.72)
        medians = [np.median([abs(r[n+"_error_pct"]) for r in g]) for n in CHECKS[:-1]]
        screen.plot(CHECKS[:-1], medians, color=color, marker=mark, label=label)
    screen.set_ylabel("Median absolute error (%)")
    screen.legend(frameon=False, fontsize=8, loc="upper left")
    prediction.axvline(env.LIMIT, ls=":", color=orange)
    prediction.axhline(env.LIMIT, ls=":", color=orange)
    prediction.plot([1., 1.056], [1., 1.056], color=grey, lw=1, ls="--")
    prediction.set(xlabel="Tracking Bmag X", ylabel="Predicted Bmag X")
    labels = ("Full input", "Fixed correlations", "Correlations × 0.9", "Correlations × 1.1",
              "Cut at −1.5%", "Cut at −0.8%", "Cut at −0.4%")
    keys = ("frozen_rho", "rho_0.9", "rho_1.1", "cut_0.015", "cut_0.008", "cut_0.004")
    hits = [sum(r["x_pass"] == r["x_truth_pass"] for r in rows if r["method"] == "spectrum_corr"),
            *(effects[key]["correct"] for key in keys)]
    stress.barh(labels, hits, color=[green]+[blue]*3+[orange]*3, height=.58)
    for i, val in enumerate(hits):
        stress.text(val+.4, i, str(val), va="center", fontsize=9)
    stress.set(xlabel="Correct decisions out of 30", xlim=(0, 33))
    stress.invert_yaxis()
    fig.suptitle("HALF   /   Momentum dependence from QT02 to QT06", weight="bold", size=16)
    fig.savefig(root/"comparison.png", dpi=145)


def run(output, source, jobs):
    output.mkdir(parents=True, exist_ok=True)
    root = Path(tempfile.mkdtemp(prefix="half_v39_", dir=output.resolve()))
    print("Output", root, flush=True)
    with ProcessPoolExecutor(max_workers=jobs) as pool:
        stages = prepare(root, source, pool)
        for group in GROUPS:
            run_group(root, stages, group, pool)
    report(root, stages)
    return root


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=Path(tempfile.gettempdir()))
    parser.add_argument("--source", type=Path, help="Existing V3.8 output to reuse the ten linear trajectories")
    parser.add_argument("--jobs", type=int, default=4)
    args = parser.parse_args()
    run(args.output, args.source, args.jobs)
