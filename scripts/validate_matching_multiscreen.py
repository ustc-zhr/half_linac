#!/usr/bin/env python3
"""V3.10. Infer QT02 moments from three screens and hold out PRF09 and QT06."""
import argparse
from concurrent.futures import ProcessPoolExecutor
import csv
from functools import partial
from pathlib import Path
import shutil
import sys
import tempfile

import numpy as np
from scipy.optimize import least_squares

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from scripts import validate_matching_chromatic as prior

chain, two = prior.chain, prior.two
SCREENS = prior.CHECKS[:3]
GRID = np.linspace(-1., 5., 15)


def camera(path, geom):
    """Use the VM camera geometry and the same RMS analysis as V3.8."""
    pitch = geom.pixel_width_mm
    x, y = (n*pitch/2 for n in geom.shape)
    raw = chain._load_watch_image_from_sdds(path, pixel_shape=geom.shape, pixel_width_mm=pitch)
    _, fit = chain.analyze_raw_beam_image(
        raw, pixel_shape=geom.shape, extent=(-x, x, -y, y), flip_y=geom.flip_y,
        analyzer=partial(chain.analyze_beam_image, method="RMS moments"))
    if not fit.valid or geom.model_to_image_x_sign != 1:
        raise ValueError("Unexpected horizontal image or geometry")
    return float(fit.x_projection.center), float(fit.sigx_mm), int(raw.sum())


def acquire(task):
    source, root, group, case = task
    name = case["name"]
    folder = prior.group_source(source, source/"stages", group)/name
    recipe = prior.inputs(group)[name]
    beam, pc, _, state, ref = prior.source_data(folder, recipe)
    state["control"]["matrix_output"] = {}
    context = chain.load_app_context("emit_measure", machine_id="half", control_backend="vm")
    geoms = {n: chain.resolve_element_image_geometry(context, n, "vm") for n in SCREENS}
    bias = case["offset"]["QT02"]
    settings = [float(recipe["QT02"])-bias, *GRID]
    rows = []
    with tempfile.TemporaryDirectory(dir=root) as tmp:
        work = Path(tmp)
        model = chain.isolated_model(work, line_name="ALL_ESA")
        model.assert_unchanged(two.read(prior.DATA.with_suffix(".json"))["model"])
        shutil.copyfile(folder/"linear"/"QT02.out", work/"QT02.out")
        for i, k in enumerate(settings):
            point = work/str(i)
            chain.track_segment(model, state, point, "QT02", SCREENS, k+bias, pc)
            cen = chain.columns(point/"point.cen", ("ElementName", "Cx", "Particles"))
            sig = chain.columns(point/"point.sig", ("ElementName", "Sx"))
            for n in SCREENS:
                j = cen["ElementName"].index(n)
                if cen["Particles"][j] != beam.shape[1] or sig["ElementName"][j] != n:
                    raise ValueError("Inconsistent scan population")
                width = float(sig["Sx"][j])
                if i == 0:
                    np.testing.assert_allclose(width**2, ref[n][0, 0], rtol=1e-8, atol=1e-20)
                center, rms, count = camera(point/(n+".out"), geoms[n])
                rows.append(dict(group=group, case=name, index=i, screen=n, command=k, actual=k+bias,
                                 x_mm=float(cen["Cx"][j])*1e3, rms_mm=width*1e3,
                                 image_x_mm=center, image_rms_mm=rms, fraction=count/beam.shape[1]))
    print(group, name, "verified", len(rows), flush=True)
    return rows


def tasks(source, root):
    return [(source, root, group, case) for group in prior.GROUPS for case in prior.study.scenarios()]


def collect(source, root, pool):
    scans = list(pool.map(acquire, tasks(source, root)))
    rows = [r for scan in scans for r in scan]
    with prior.DATA.with_name(prior.DATA.stem+"_widths.csv").open() as stream:
        stored = {(r["scenario"], float(r["actual"])): r for r in csv.DictReader(stream)
                  if r["source"] == "QT02"}
    for r in rows:
        if r["group"] == "linear" and r["index"] and r["screen"] == "PRF07":
            old = stored[r["case"], r["actual"]]
            np.testing.assert_allclose([r["rms_mm"], r["image_rms_mm"], r["fraction"]],
                                       [float(old[k]) for k in ("particle_x_mm", "image_x_mm", "in_frame")],
                                       rtol=1e-8)
    prior.env.write_table(root/"scans.csv", rows)


def spectrum(delta, mode):
    """Unpaired momentum samples only. The limited view assumes the mean is known."""
    delta = np.asarray(delta, dtype=float)
    if not delta.size or not np.all(np.isfinite(delta)) or np.any(delta <= -1):
        raise ValueError("Invalid relative momenta")
    if mode == "none":
        return np.zeros(1)
    if mode in ("limited", "binned"):
        if mode == "limited":
            visible = delta[delta >= -.008]
        else:
            counts, edges = np.histogram(delta, bins=32, range=(-.008, .008))
            visible = np.repeat((edges[:-1]+edges[1:])/2, counts)
        if not visible.size or not visible.std():
            raise ValueError("Insufficient spectral coverage")
        return visible-visible.mean()+delta.mean()
    if mode == "full":
        return delta.copy()
    raise ValueError(mode)


def at_strength(state, k):
    lattice = state["lattice"]
    return dict(state, lattice=dict(lattice, QT02=dict(lattice["QT02"], K1=k)))


def spectrum_weights(delta, weights):
    """Normalize bin masses and standardize momentum for slice moment integration."""
    weights = np.asarray(weights, dtype=float)
    if (weights.shape != delta.shape or np.any(weights < 0) or not np.all(np.isfinite(weights))
            or not np.isfinite(weights.sum()) or weights.sum() <= 0):
        raise ValueError("Invalid spectrum weights")
    weights = weights/weights.sum()
    centered = delta-weights@delta
    std = np.sqrt(weights@centered**2)
    if not np.isfinite(std) or std <= 0:
        raise ValueError("Missing momentum spread")
    return weights, centered/std


def coefficients(state, strengths, delta, weights=None):
    """Compress the projected first and second moments into quadratic forms.

    u = mu + b*z + L*e, where z is standardized momentum and e has unit
    covariance in every slice. All lengths and angles in the fit are mm, mrad.
    """
    if weights is None:
        z = (delta-delta.mean())/delta.std() if delta.std() else np.zeros_like(delta)
    else:
        weights, z = spectrum_weights(delta, weights)
    means, forms = [], []
    for k in strengths:
        maps = prior.chromatic_maps(at_strength(state, k), "x", delta)
        for screen in SCREENS:
            name, array = next(maps)
            if name != screen:
                raise ValueError("Unexpected screen order")
            r = array[:, 0]
            a = np.column_stack([r, r*z[:, None]])
            mean = a.mean(axis=0) if weights is None else weights@a
            a -= mean
            form = np.zeros((7, 7))
            form[:4, :4] = a.T@a/len(a) if weights is None else (a.T*weights)@a
            form[4:6, 4:6] = r.T@r/len(r) if weights is None else (r.T*weights)@r
            form[6, 6] = form[5, 5]
            means.append(np.r_[mean, 0., 0., 0.])
            forms.append(form)
    return np.array(means), np.array(forms)


def project(coeff, params):
    means, forms = coeff
    grad = forms@params
    rms = np.sqrt(np.maximum(grad@params, 1.e-24))
    return np.column_stack([means@params, rms]), np.stack([means, grad/rms[:, None]], axis=1)


def unpack(params):
    l = np.array([[params[4], 0.], [params[5], params[6]]])
    b = params[2:4]
    return params[:2], l@l.T+np.outer(b, b), b


def fit(coeff, observations, *, correlated=True):
    means, forms = coeff
    if correlated and (len(means) < 6 or np.unique(means[::3], axis=0).shape[0] < 2):
        raise ValueError("One optics setting cannot identify the correlations")
    if correlated and not np.any(forms[:, 2:4, 2:4]):
        raise ValueError("Cannot fit correlations without a momentum spread")
    if observations.shape != (len(means), 2) or not np.isfinite(observations).all() or np.any(observations[:, 1] <= 0):
        raise ValueError("Expected finite centroids and positive widths")
    # Seed the orbit and the transverse covariance with an uncorrelated fit.
    mu = np.linalg.lstsq(means[:, :2], observations[:, 0], rcond=None)[0]
    a = forms[:, 4:6, 4:6]
    design = np.column_stack([a[:, 0, 0], 2*a[:, 0, 1], a[:, 1, 1]])
    xx, xp, pp = np.linalg.lstsq(design, observations[:, 1]**2, rcond=None)[0]
    cov = np.array([[xx, xp], [xp, pp]])
    cov += np.eye(2)*max(0., 1.e-8-np.linalg.eigvalsh(cov)[0])
    l = np.linalg.cholesky(cov)
    start = np.r_[mu, 0., 0., l[0, 0], l[1, 0], l[1, 1]]
    free = np.arange(7) if correlated else np.array([0, 1, 4, 5, 6])

    def evaluate(x):
        p = start.copy()
        p[free] = x
        pred, jac = project(coeff, p)
        return (pred-observations).ravel(), jac.reshape(-1, 7)[:, free]

    result = least_squares(lambda x: evaluate(x)[0], start[free], jac=lambda x: evaluate(x)[1],
                           method="lm", ftol=1e-10, xtol=1e-10, gtol=1e-10, max_nfev=800)
    start[free] = result.x
    return start, result


def predict(state, delta, params, pc, target):
    mean, cov, b = unpack(params)
    maps = dict(prior.chromatic_maps(state, "x", delta))
    weights = np.full(len(delta), 1/len(delta))

    def projected(station):
        return prior.mixture(maps[station], weights, delta, mean, cov, b*delta.std())

    width = float(np.sqrt(projected("PRF09")[0, 0]))
    optics = prior.moments(projected("QT06")*1.e-6, pc, target, "x")
    return width, optics


def measurements(rows, mode):
    if mode == "particle":
        return np.array([[float(r["x_mm"]), float(r["rms_mm"])] for r in rows])
    image = np.array([[float(r["image_x_mm"]), float(r["image_rms_mm"])] for r in rows])
    if mode == "image":
        return image
    if mode != "pixel":
        raise ValueError(mode)
    # The app RMS axis spans the image edges. Undo that scale and estimate
    # the pixel variance in the high-resolution limit on fully contained spots.
    context = chain.load_app_context("emit_measure", machine_id="half", control_backend="vm")
    for n in SCREENS:
        geom = chain.resolve_element_image_geometry(context, n, "vm")
        mask = np.array([r["screen"] == n for r in rows])
        image[mask] *= (geom.shape[0]-1)/geom.shape[0]
        var = image[mask, 1]**2-geom.pixel_width_mm**2/12
        if np.any(var <= 0):
            raise ValueError("Unresolved spot")
        image[mask, 1] = np.sqrt(var)
    return image


# Index 0 is a separate observation with the unperturbed optics.
WINDOWS = {"single": (0,), "two": (6, 10), "five": tuple(range(6, 11)), "all": tuple(range(1, 16))}
# method, observations, grid, spectrum, fit correlations, K1 source
TRIALS = [
    ("single", "particle", "single", "none", False, "actual"),
    ("linear", "particle", "five", "none", False, "actual"),
    ("uncorrelated", "particle", "five", "full", False, "actual"),
    ("two", "particle", "two", "full", True, "actual"),
    ("all", "particle", "all", "full", True, "actual"),
    ("five", "particle", "five", "full", True, "actual"),
    ("limited", "particle", "five", "limited", True, "actual"),
    ("image_all", "image", "all", "full", True, "actual"),
    ("image", "image", "five", "full", True, "actual"),
    ("pixel_linear", "pixel", "five", "none", False, "actual"),
    ("pixel_limited", "pixel", "five", "limited", True, "actual"),
    ("pixel_binned", "pixel", "five", "binned", True, "actual"),
    ("pixel", "pixel", "five", "full", True, "actual"),
    ("command", "pixel", "five", "full", True, "command"),
]
SEEDS = tuple(range(31001, 31021))
CHECK_MODELS = ("pixel_linear", "five", "image", "pixel_limited", "pixel_binned", "pixel", "command")
OFFSETS = (-.03, -.02, -.01, .01, .02, .03)


def select(rows, window):
    keys = [(int(r["index"]), r["screen"]) for r in rows]
    if keys != [(i, n) for i in range(len(GRID)+1) for n in SCREENS]:
        raise ValueError("Expected ordered QT02 settings with PRF06–08 only")
    return np.array([i in WINDOWS[window] for i, _ in keys])


def evaluate(task):
    source, root, group, case = task
    name = case["name"]
    folder = prior.group_source(source, source/"stages", group)/name
    recipe = prior.inputs(group)[name]
    beam, pc, target, state, ref = prior.source_data(folder, recipe)
    with (root/"scans.csv").open() as stream:
        rows = [r for r in csv.DictReader(stream) if r["group"] == group and r["case"] == name]
    observations = {key: measurements(rows, key) for key in ("particle", "image", "pixel")}
    # Only the unpaired spectrum can enter the fit. Hold out downstream data.
    momentum = np.sort(beam[5]/pc-1)
    spectra = {key: spectrum(momentum, key) for key in ("full", "limited", "binned", "none")}
    models = {}
    for key in ("actual", "command"):
        bias = case["offset"] if key == "command" else dict.fromkeys(prior.NAMES, 0.)
        lattice = dict(state["lattice"])
        for n in prior.NAMES:
            lattice[n] = dict(lattice[n], K1=float(recipe[n])-bias[n])
        models[key] = dict(state, lattice=lattice)
    cache = {}
    results, predictions, ranks = [], [], {}
    for method, obs, window, mode, correlated, key in TRIALS:
        mask = select(rows, window)
        delta = spectra[mode]
        if (mode, key) not in cache:
            strengths = [float(r[key]) for r in rows[::3]]
            cache[mode, key] = coefficients(state, strengths, delta)
        coeff = tuple(x[mask] for x in cache[mode, key])
        values = observations[obs][mask]
        seeds = (0, *SEEDS) if method == "pixel" else (0,)
        for seed in seeds:
            data = values.copy()
            if seed:
                rng = np.random.default_rng(seed)
                data[:, 0] += rng.normal(0, .001, len(values))
                data[:, 1] *= rng.normal(1., .001, len(values))
            params, result = fit(coeff, data, correlated=correlated)
            if not result.success:
                raise ValueError(f"Fit failed for {group}/{name}/{method}/{seed}: {result.message}")
            if method == "five":
                _, jac = project(cache[mode, key], params)
                for w in WINDOWS:
                    sub = jac[select(rows, w)].reshape(-1, 7)
                    ranks[w] = int(np.linalg.matrix_rank(sub))
            if method in CHECK_MODELS and not seed:
                for offset in OFFSETS:
                    _, out = predict(shift(models[key], offset), delta, params, pc, target)
                    predictions.append(dict(group=group, case=name, method=method,
                                            offset=offset, bmag=out["x_bmag"]))
            mean, cov, b = unpack(params)
            rho = b/np.sqrt(np.diag(cov))
            within = cov-np.outer(b, b)
            ratio = np.linalg.det(within)/np.linalg.det(cov)
            width, optics = predict(models[key], delta, params, pc, target)
            results.append(dict(group=group, case=name, method=method, seed=seed,
                                success=bool(result.success), slice_det_ratio=ratio,
                                fit_um=np.sqrt(np.mean(result.fun**2))*1000,
                                condition=np.linalg.cond(result.jac),
                                mean_mm=mean[0], angle_mrad=mean[1], xx=cov[0, 0],
                                xxp=cov[0, 1], xpxp=cov[1, 1], rho_x=rho[0], rho_xp=rho[1],
                                prf09_mm=width, beta=optics["x_beta"], alpha=optics["x_alpha"],
                                bmag=optics["x_bmag"]))
    # Only now score against the paired particles, PRF09 and the QT06 exit.
    corr = np.corrcoef(beam[:2], beam[5])[:2, 2]
    truth = prior.moments(ref["QT06"][:2, :2], pc, target, "x")
    np.testing.assert_allclose(truth["x_bmag"], float(recipe["qt_x"]), rtol=1e-9)
    width = np.sqrt(ref["PRF09"][0, 0])*1e3
    for r in results:
        r.update(true_rho_x=corr[0], true_rho_xp=corr[1], true_prf09_mm=width,
                 prf09_pct=100*(r["prf09_mm"]/width-1), true_beta=truth["x_beta"],
                 true_alpha=truth["x_alpha"], truth=truth["x_bmag"])
    return results, predictions, ranks


def summarize(rows):
    stats = prior.accuracy([(r["truth"], r["bmag"]) for r in rows])
    stats.update(converged=sum(r["success"] for r in rows),
                 boundary=sum(int(r["slice_det_ratio"] < 1.e-6) for r in rows))
    for field in ("fit_um", "condition", "prf09_pct", "rho_x", "rho_xp"):
        errors = [abs(r[field]-r.get("true_"+field, 0.)) for r in rows]
        stats[field] = float(np.median(errors))
    return stats


def analyze(source, root, pool):
    groups = list(pool.map(evaluate, tasks(source, root)))
    output = [r for results, _, _ in groups for r in results]
    with (root/"holdout.csv").open() as stream:
        actual = {(r["group"], r["case"], float(r["offset"])): float(r["truth"])
                  for r in csv.DictReader(stream)}
    shifts = [dict(r, truth=actual[r["group"], r["case"], r["offset"]])
              for _, predictions, _ in groups for r in predictions]
    prior.env.write_table(root/"offsets.csv", shifts)
    checks = {key: prior.accuracy([(r["truth"], r["bmag"]) for r in shifts if r["method"] == key])
              for key in CHECK_MODELS}
    ranks = {w: sorted({rank[w] for _, _, rank in groups}) for w in WINDOWS}
    rows = [r for r in output if not r["seed"]]
    noisy = [r for r in output if r["seed"]]
    prior.env.write_table(root/"comparison.csv", rows)
    prior.env.write_table(root/"noise.csv", noisy)
    stats = {method: summarize([r for r in rows if r["method"] == method]) for method, *_ in TRIALS}
    stats["noise"] = summarize(noisy)
    meta = dict(ranks=ranks, offsets=OFFSETS, holdout=checks, threshold=prior.env.LIMIT, windows=WINDOWS, trials=TRIALS, seeds=SEEDS,
                reference=two.study.digest(prior.DATA.with_suffix(".csv")),
                scans=two.study.digest(root/"scans.csv"), stats=stats)
    two.fb.save(root/"report.json", meta)
    return rows, shifts, meta


def shift(state, offset):
    lattice = state["lattice"]
    k = float(lattice["QT06"]["K1"])+offset
    return dict(state, lattice=dict(lattice, QT06=dict(lattice["QT06"], K1=k)))


def holdout(task):
    """Move only the last quadrupole, downstream of every screen. Never refit."""
    source, root, group, case = task
    name = case["name"]
    folder = prior.group_source(source, source/"stages", group)/name
    beam, pc, target, state, ref = prior.source_data(folder, prior.inputs(group)[name])
    results = []
    with tempfile.TemporaryDirectory(dir=root) as tmp:
        work = Path(tmp)
        model = chain.isolated_model(work, line_name="ALL_ESA")
        model.assert_unchanged(two.read(prior.DATA.with_suffix(".json"))["model"])
        for i, offset in enumerate(OFFSETS):
            cen, sig, _ = prior.track(model, shift(state, offset), work/str(i), beam, pc)
            j = cen["ElementName"].index("PRF09")
            np.testing.assert_allclose(sig[j, :2, :2], ref["PRF09"][:2, :2], rtol=1e-8, atol=1e-20)
            optics = prior.moments(sig[-1, :2, :2], pc, target, "x")
            results.append(dict(group=group, case=name, offset=offset, truth=optics["x_bmag"]))
    return results


def validate_offsets(source, root, pool):
    points = [r for group in pool.map(holdout, tasks(source, root)) for r in group]
    prior.env.write_table(root/"holdout.csv", points)


def plot(root, rows, shifts, meta):
    from matplotlib.figure import Figure

    fig = Figure(figsize=(12, 8), layout="constrained")
    (window, correlation), (test, decisions) = fig.subplots(2, 2)
    green, orange, blue, gray = "#007e67", "#b64b21", "#306aa3", "#4f6173"
    titles = ("A    Camera coverage across 30 conditions", "B    Fitted correlations at QT02",
              "C    QT06 holdout near the threshold", "D    Errors across 180 QT06 changes")
    for ax, title in zip(fig.axes, titles):
        ax.set_title(title, loc="left", weight="bold", pad=10)
        ax.spines[["top", "right"]].set_visible(False)
        ax.grid(alpha=.17)
        ax.set_axisbelow(True)
    with (root/"scans.csv").open() as stream:
        scans = list(csv.DictReader(stream))
    window.axvspan(5.5, 10.5, color=green, alpha=.11)
    for n, color, marker in zip(SCREENS, (gray, blue, orange), ("o", "s", "^")):
        coverage = [min(float(r["fraction"]) for r in scans if r["screen"] == n and int(r["index"]) == i)
                    for i in range(1, 16)]
        window.plot(range(1, 16), np.array(coverage)*100, label=n, marker=marker, color=color, ms=5)
    window.set(xlabel="QT02 scan index", ylabel="Minimum in frame (%)", xticks=range(1, 16))
    window.legend(frameon=False, loc="lower center")
    for key, label, color, mark in (("five", "Particle moments", blue, "o"),
                                    ("pixel", "Corrected images", green, "s"),
                                    ("pixel_limited", "Corrected, limited spectrum", orange, "^")):
        sample = [r for r in rows if r["method"] == key]
        correlation.scatter([r["rho_x"] for r in sample], [r["rho_xp"] for r in sample],
                            marker=mark, color=color, alpha=.65, label=label, s=23)
    correlation.scatter([r["true_rho_x"] for r in sample], [r["true_rho_xp"] for r in sample],
                        marker="x", color=gray, label="Input particles", s=28)
    correlation.set(xlabel="Correlation of x with momentum", ylabel="Correlation of x′ with momentum")
    correlation.legend(frameon=False, fontsize=9, loc="upper left")
    limit = meta["threshold"]
    test.axvline(limit, ls=":", color=gray)
    test.axhline(limit, ls=":", color=gray)
    test.plot([1., 1.026], [1., 1.026], color=gray, lw=1, ls="--")
    for r in shifts:
        if r["method"] == "pixel":
            ok = (r["truth"] <= limit) == (r["bmag"] <= limit)
            test.scatter(r["truth"], r["bmag"], color=green if ok else orange,
                         marker="o" if ok else "X", s=21 if ok else 65, alpha=.7 if ok else 1)
    test.set(xlabel="Tracked horizontal Bmag", ylabel="Predicted Bmag, corrected images",
             xlim=(.999, 1.026), ylim=(.999, 1.026))
    checks = meta["holdout"]
    labels = ("Corrected, linear", "Particle moments", "Raw images", "Corrected, limited spectrum",
              "Corrected, 32 bins",
              "Corrected, full spectrum", "Corrected, commanded K1")
    fp = [checks[key]["false_pass"] for key in CHECK_MODELS]
    fn = [checks[key]["false_fail"] for key in CHECK_MODELS]
    decisions.barh(labels, fp, color=orange, label="False pass", height=.55)
    decisions.barh(labels, fn, left=fp, color=blue, label="False fail", height=.55)
    for i, num in enumerate(np.add(fp, fn)):
        decisions.text(num+1, i, str(num), va="center", fontsize=9)
    decisions.set(xlabel="Incorrect decisions", xlim=(0, 100))
    decisions.invert_yaxis()
    decisions.legend(frameon=False, loc="lower right", fontsize=9)
    fig.suptitle("HALF   /   Three-screen inversion and QT06 validation", size=16, weight="bold")
    fig.savefig(root/"comparison.png", dpi=145)


def run(output, source, jobs):
    output.mkdir(parents=True, exist_ok=True)
    root = Path(tempfile.mkdtemp(prefix="half_v310_", dir=output.resolve()))
    print("Output", root, flush=True)
    with ProcessPoolExecutor(max_workers=jobs) as pool:
        if source is None:
            source = root
            stages = prior.prepare(root, None, pool)
            for group in prior.GROUPS[1:]:
                dest = prior.group_source(root, stages, group)
                dest.mkdir()
                list(pool.map(prior.rebuild, [(stages, dest, case, group) for case in prior.study.scenarios()]))
        elif not (source/"stages").is_dir():
            raise ValueError("Expected a standalone V3.9 run with stages/ and inputs_D/, inputs_T29-4/")
        collect(source, root, pool)
        validate_offsets(source, root, pool)
        rows, shifts, meta = analyze(source, root, pool)
    plot(root, rows, shifts, meta)
    return root


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=Path(tempfile.gettempdir()))
    parser.add_argument("--source", type=Path, help="Reuse the upstream files from a standalone V3.9 run")
    parser.add_argument("--jobs", type=int, default=4)
    args = parser.parse_args()
    run(args.output, args.source, args.jobs)
