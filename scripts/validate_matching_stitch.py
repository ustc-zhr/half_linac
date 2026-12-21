#!/usr/bin/env python3
"""V3.14. Offline BENY field scans, ENY spectrum stitching and QT06 validation."""
import argparse
from concurrent.futures import ProcessPoolExecutor
from collections import defaultdict
from functools import partial
from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from scripts import validate_matching_spectrum as prev

order, study, prior = prev.order, prev.study, prev.prior
# BENY field errors, in per mille. All other optics stay fixed at H.
PLANS = {"single": (0,), "pair": (0, -23), "triple": (0, -23, -46),
         "offset": (-6, -30)}
FIELDS = sorted(set().union(*PLANS.values()), reverse=True)
STATIONS = ("BENY", "QE01", "QE02", "QE03", "ENY")


def segment(task):
    source, _, _, group, seed = task
    data, beam, pc, target, state, bias = prev.load_case(task)
    parent = prior.group_source(source, source/"stages", group)/study.PARENT
    full = prev.two.read(parent/"linear"/"tracking.json")
    section = prior.v2.restart(full, "QT02", pc, float(state["lattice"]["C"]["TOTAL"]))
    section = study.with_bias(section, bias)
    lattice = section["lattice"]
    if section["usedline"][-1] != "ENY" or lattice["BENY"]["TYPE"] != "CSRCSBEND":
        raise ValueError("Expected ALL_ESA with a CSRCSBEND spectrometer")
    lattice["ENY"].update(DISABLE="0", MODE="coord", FILENAME="ENY.out")
    return section, data["truth"][study.OFFSETS.index(0.)], beam, pc, target


def track(task, root, *, probe=False, settings=None):
    seed = task[-1]
    section, truth, beam, pc, target = segment(task)
    lattice = section["lattice"]
    if settings is None:
        settings = {f: dict(field=f, k1=prev.OPTICS["H"]["k1"][-3:]) for f in FIELDS}
    arrays = {}
    if probe:
        # Symmetric so that the run_setup energy reference remains at p0.
        delta = np.linspace(-.08, .08, 1601)
        beam = np.zeros((6, len(delta)))
        beam[5] = pc*(1+delta)
        beam[4] = np.linspace(0., 1.e-12, len(delta))
        lattice["BENY"].update(CSR="0", ISR="0")
        arrays["delta"] = delta
    with tempfile.TemporaryDirectory(dir=root) as tmp:
        work = Path(tmp)
        model = prev.chain.isolated_model(work, line_name="ALL_ESA")
        model.assert_unchanged(prev.BASE["model"])
        line = SimpleNamespace(backend=model.backend, names=section["usedline"])
        for field, setting in settings.items():
            folder = work/str(field)
            folder.mkdir()
            lattice["BENY"]["FSE"] = str(setting.get("field", 0)/1000)
            for n, k in zip(STATIONS[1:4], setting["k1"], strict=True):
                lattice[n]["K1"] = str(k)
            prior.v2.write_beam(folder/"beam.sdds", beam)
            cen, sig = prior.v2.tracking.run_particle_tracking(line, section, folder, lambda: False)
            if min(cen["Particles"][1:]) != beam.shape[1]:
                raise ValueError("Particle loss before ENY")
            cols = prev.chain.columns(folder/"ENY.out", ("x", "y", "particleID"))
            xy = np.array([cols["x"], cols["y"]])
            if xy.shape != (2, beam.shape[1]):
                raise ValueError("Incomplete ENY output")
            if probe:
                np.testing.assert_array_equal(cols["particleID"], np.arange(1, len(delta)+1))
                arrays[str(field)] = xy[0]
            else:
                idx = cen["ElementName"].index("QT06")
                check = prior.moments(sig[idx, :2, :2], pc, target, "x")
                np.testing.assert_allclose(check["x_bmag"], truth, rtol=1.e-9)
                cx = prev.chain.columns(folder/"tracking.cen", ("Cx",))["Cx"]
                indices = [cen["ElementName"].index(n) for n in STATIONS]
                arrays["orbit"+str(field)] = np.array([[cx[i], np.sqrt(sig[i, 0, 0])] for i in indices])
                arrays[str(field)] = xy
    np.savez(root/("probe.npz" if probe else f"frames_{seed}.npz"), **arrays)
    print("tracked", "probe" if probe else seed, flush=True)


# Only use bins fully inside the camera. The +0.8% cutoff matches V3.13.
EDGES = np.arange(-130, 17)*prev.STEP
CENTERS = (EDGES[1:]+EDGES[:-1])/2
BUDGET = 300000
MIN_OVERLAP = 100
REPEATS = 4


def camera():
    geom = prev.geometry()
    width, height = geom.shape
    scale = geom.model_to_image_x_sign/(geom.pixel_width_mm*.001)
    return SimpleNamespace(response={}, scale=scale, axis=prev.hybrid.PEAK_PX, width=width, height=height)


def inverse_response(width, px, delta):
    cols = np.r_[[-.5], np.arange(width), [width-.5]]
    if np.any(np.diff(px) <= 0) or px[0] > cols[0] or px[-1] < cols[-1]:
        raise ValueError("Noninvertible or incomplete ENY calibration")
    offsets = np.interp(cols, px, delta)
    valid = (EDGES[:-1] >= offsets[0]) & (EDGES[1:] <= offsets[-1])
    return dict(delta=offsets[1:-1], valid=valid, low=offsets[0], high=offsets[-1])


def calibration(root):
    cal = camera()
    with np.load(root/"probe.npz") as probe:
        for f in FIELDS:
            px = cal.axis+cal.scale*probe[str(f)]
            cal.response[f] = inverse_response(cal.width, px, probe["delta"])
    return cal


def project(xy, field, cal, drift):
    x, y = xy
    col = np.rint(cal.axis+cal.scale*x+drift).astype(int)
    row = np.rint(abs(cal.scale)*y).astype(int)+cal.height//2
    seen = (col >= 0) & (col < cal.width) & (row >= 0) & (row < cal.height)
    values = cal.response[field]["delta"][col[seen]]
    return np.histogram(values, EDGES)[0]/len(x)


def combine(frames, masks, overlap=False):
    """Frames ordered from core to tail. Average only the bins measured twice."""
    total = np.zeros_like(frames[0], dtype=float)
    visits = np.zeros(len(total), dtype=int)
    common = []
    for frame, mask in zip(frames, masks, strict=True):
        if not np.any(mask):
            raise ValueError("Empty spectral window")
        if visits.any():
            shared = (visits > 0) & mask
            if not np.any(shared):
                raise ValueError("Disjoint spectral windows")
            left = (total[shared]/visits[shared]).sum()
            right = frame[shared].sum()
            common.append(float(min(left, right)))
            if overlap:
                if min(left, right) < MIN_OVERLAP:
                    return None, common
                frame = frame*(left/right)
        total[mask] += frame[mask]
        visits[mask] += 1
    return total/np.maximum(visits, 1), common


def exposures(images, fields, cal, seed, trial):
    # Identical random inputs for the paired comparisons. No per-image centering.
    n = BUDGET//len(fields)
    clean, shifted, counts, gains, monitor, noise = [], [], [], [], [], []
    for i, f in enumerate(fields):
        rng = np.random.default_rng([seed, 314, trial, -f])
        drift, gain, residual, background = rng.uniform(-1., 1., 4)
        dark = (rng.normal(size=len(CENTERS))+background)*.2*n
        clean.append(project(images[f], f, cal, 0.)*n)
        shifted.append(project(images[f], f, cal, 5*drift if i else 0.)*n)
        gains.append(1+.2*gain)
        monitor.append((1+.2*gain)*(1+.05*residual))
        counts.append(rng.poisson(shifted[-1]*gains[-1]).astype(float))
        noise.append(dark)
    return (np.array(clean), np.array(shifted), np.array(counts), np.array(gains)[:, None],
            np.array(monitor)[:, None], np.array(noise))


def variants(images, fields, cal, seed):
    masks = [cal.response[f]["valid"] for f in fields]
    for trial in range(1, REPEATS+1):
        clean, shifted, counts, gain, monitor, noise = exposures(images, fields, cal, seed, trial)
        if trial == 1:
            yield "clean", 0, *combine(clean, masks)
        if len(fields) > 1:
            yield "drift", trial, *combine(shifted, masks)
            yield "gain", trial, *combine(clean*gain, masks)
        observed = np.maximum(counts+noise*1.e-5, 0.)
        yield "counted", trial, *combine(counts/gain, masks)
        precise = gain+.2*(monitor-gain)
        yield "precise", trial, *combine(np.maximum(counts+noise*1.e-6, 0.)/precise, masks)
        yield "monitor", trial, *combine(observed/monitor, masks)
        yield "dark", trial, *combine(np.maximum(counts+noise*1.e-4, 0.)/monitor, masks)
        if len(fields) > 1:
            yield "raw", trial, *combine(observed, masks)
            yield "overlap", trial, *combine(observed, masks, overlap=True)


def evaluate(task, root):
    cal = calibration(root)
    with np.load(root/f"frames_{task[-1]}.npz") as archived:
        images = {f: archived[str(f)] for f in FIELDS}
    fit_spectra(task, root, {p: variants(images, fields, cal, task[-1]) for p, fields in PLANS.items()})


def fit_spectra(task, root, spectra):
    _, _, split, _, seed = task
    data, beam, pc, target, state, _ = prev.load_case(task)
    observations = {}
    for curved in order.profiles(split):
        panel = "curved" if split == "test" and curved else split
        for strategy in prev.STRATEGIES:
            observations[panel, strategy] = order.observe(data, order.ORDERS[strategy], curved)
    results = []
    for plan, cases in spectra.items():
        for method, trial, hist, common in cases:
            row = dict(plan=plan, method=method, trial=trial, common=common, fits={}, bias=None)
            if hist is not None:
                delta, w = prev.normalized(CENTERS, hist)
                row["bias"] = float(100*(np.sqrt(w@delta**2)/(beam[5]/pc).std()-1))
                coeff = prev.scan.coefficients(state, study.GRID, delta, w)
                forms = order.exit_forms(state, delta, w)
                for (panel, strategy), obs in observations.items():
                    params, fit = order.fit_order(order.ordered(coeff, order.ORDERS[strategy]), obs, True)
                    _, cov, _ = prev.scan.unpack(params)
                    ratio = (params[4]*params[6])**2/np.linalg.det(cov)
                    valid = bool(fit.success and np.isfinite(ratio) and ratio >= 1.e-6)
                    row["fits"][panel+"_"+strategy] = dict(valid=valid, pred=order.predict(forms, params, pc, target))
            results.append(row)
    prev.two.fb.save(root/f"fit_{seed}.json", dict(seed=seed, split=split, truth=data["truth"], results=results))
    print("fit", seed, flush=True)


def orbit_rows(root, seeds):
    cal = calibration(root)
    samples = defaultdict(list)
    visible = defaultdict(list)
    for seed in seeds:
        with np.load(root/f"frames_{seed}.npz") as data:
            for f in FIELDS:
                samples[f].append(data["orbit"+str(f)])
                x, y = data[str(f)]
                col = np.rint(cal.axis+cal.scale*x)
                row = np.rint(abs(cal.scale)*y)+cal.height//2
                inside = (col >= 0) & (col < cal.width) & (row >= 0) & (row < cal.height)
                visible[f].append(int(inside.sum()))
    rows = []
    for f, values in samples.items():
        response = cal.response[f]
        a = np.asarray(values)*1000
        for i, station in enumerate(STATIONS):
            cx, rms = a[:, i].T
            rows.append(dict(field_permille=f, low_pct=100*response["low"], high_pct=100*response["high"],
                             station=station, cx_median_mm=np.median(cx), cx_abs_max_mm=max(abs(cx)),
                             envelope_max_mm=max(abs(cx)+3*rms),
                             visible_median=np.median(visible[f]) if station == "ENY" else None,
                             empty_frames=visible[f].count(0) if station == "ENY" else None))
    return rows


def summary(records, label, baseline):
    """Each comparison retains all 7 settings. Missing spectra are always reviews."""
    split, strategy, plan, method, trial = label
    truth = np.array([data["truth"] for data, _ in records])
    reference = np.array([[float(baseline[data["seed"], split, strategy+"_fit"][f"pred_{i}"])
                           for i in range(len(study.OFFSETS))] for data, _ in records])
    key = split+"_"+strategy
    fits = [r["fits"].get(key) for _, r in records]
    available = np.array([fit is not None for fit in fits])
    valid = np.array([fit is not None and fit["valid"] for fit in fits])
    pred = np.full_like(truth, np.nan, dtype=float)
    for i, fit in enumerate(fits):
        if fit is not None:
            pred[i] = fit["pred"]
    q = prev.BASE["radii"][strategy+"_fit"]
    counts = prev.counts(pred, truth, valid, q)
    errors = [r["bias"] for _, r in records if r["bias"] is not None]
    common = [min(r["common"]) for _, r in records if r["common"]]
    shift = np.abs(pred[available]-reference[available])
    error = np.abs(pred[available]-truth[available])
    return dict(split=split, strategy=strategy, plan=plan, method=method, repeat=trial,
                beams=len(records), settings=truth.size, true_pass=int((truth <= study.LIMIT).sum()),
                missing=int(sum(~available)), invalid_fit=int(sum(available & ~valid)),
                overlap_median=np.median(common) if common else None,
                overlap_weak=sum(x < MIN_OVERLAP for x in common),
                rms_bias_pct=np.median(errors) if errors else None,
                rms_abs_p90_pct=np.quantile(np.abs(errors), .9) if errors else None,
                delta_full_p90=np.quantile(shift, .9) if shift.size else None,
                error_p90=np.quantile(error, .9) if error.size else None, **counts)


def comparisons(root):
    baseline = prev.baseline()
    grouped = defaultdict(list)
    seeds = []
    for _, _, split, _, seed in order.tasks(None, None):
        data = prev.two.read(root/f"fit_{seed}.json")
        if data["seed"] != seed or data["split"] != split:
            raise ValueError("Incompatible input record")
        seeds.append(seed)
        for r in data["results"]:
            for curved in order.profiles(split):
                panel = "curved" if split == "test" and curved else split
                for strategy in prev.STRATEGIES:
                    label = (panel, strategy, r["plan"], r["method"], r["trial"])
                    grouped[label].append((data, r))
    rows = []
    for key, records in grouped.items():
        if len({data["seed"] for data, _ in records}) != len(records) or len(records) != order.PER_GROUP*len(prior.GROUPS):
            raise ValueError("Incomplete or repeated scan")
        rows.append(summary(records, key, baseline))
    return rows, seeds


def report(root):
    rows, seeds = comparisons(root)
    orbit = orbit_rows(root, seeds)
    prior.env.write_table(root/"comparison.csv", rows)
    prior.env.write_table(root/"orbit.csv", orbit)
    meta = dict(plans_permille=PLANS, axis_px=calibration(root).axis, step=prev.STEP, nominal_counts=BUDGET,
                repeats=REPEATS, min_overlap=MIN_OVERLAP, optics=prev.OPTICS["H"], model=prev.BASE["model"],
                q={s: prev.BASE["radii"][s+"_fit"] for s in prev.STRATEGIES},
                seeds=seeds, baseline=prev.two.study.digest(prev.ASSETS/"half_matching_scan_order.csv"))
    prev.two.fb.save(root/"report.json", meta)
    return rows, orbit


def run(output, source, parents, jobs):
    output.mkdir(parents=True, exist_ok=True)
    root = Path(tempfile.mkdtemp(prefix="half_v314_", dir=output.resolve()))
    print("Output", root, flush=True)
    with ProcessPoolExecutor(max_workers=jobs) as pool:
        if parents is None:
            if source is not None and (source/"stages").is_dir():
                parents = source
            else:
                parents = root
                study.prepare(root, pool)
        tasks = order.tasks(parents, source or root)
        if source is None:
            list(pool.map(order.simulate, tasks))
        track(tasks[0], root, probe=True)
        list(pool.map(partial(track, root=root), tasks))
        list(pool.map(partial(evaluate, root=root), tasks))
    plot(root, *report(root))
    return root


def plot(root, rows, orbit):
    from matplotlib.figure import Figure

    fig = Figure(figsize=(12, 8), layout="constrained")
    (coverage, excursions), (shift, passes) = fig.subplots(2, 2)
    colors = ["#445367", "#008069", "#b0622b", "#335c9d", "#922f50"]
    titles = ("A    Calibrated ENY fields", "B    Maximum horizontal centroid offset",
              "C    QT06 shift vs. full spectrum", "D    Correctly accepted  /  99 true passes")
    for ax, title in zip(fig.axes, titles):
        ax.set_title(title, loc="left", weight="bold", pad=12)
        ax.grid(alpha=.16)
        ax.set_axisbelow(True)
        ax.spines[["top", "right"]].set_visible(False)
    for i, (f, color) in enumerate(zip(FIELDS, colors, strict=True)):
        field = [r for r in orbit if r["field_permille"] == f]
        low, high = field[0]["low_pct"], field[0]["high_pct"]
        coverage.barh(i, high-low, left=low, color=color, height=.56)
        coverage.text((low+high)/2, i, f"{low:.2f}  to  {high:+.2f}", ha="center",
                      va="center", color="white", weight="bold", fontsize=9)
        excursions.plot(STATIONS, [r["cx_abs_max_mm"] for r in field], color=color, marker="o",
                        label=f"{f/10:g}%")
    coverage.set_yticks(range(len(FIELDS)), [f"{f/10:g}%" for f in FIELDS])
    coverage.invert_yaxis()
    coverage.set(xlabel="Relative momentum (%)", ylabel="BENY field change", xlim=(-6.25, 1.8))
    excursions.set(ylabel="Max |x| at exit (mm)")
    excursions.legend(frameon=False, ncols=2, fontsize=9)
    order_plans = ["single", "pair", "offset", "triple"]
    labels = ["Single", "Pair", "Offset pair", "Triple"]
    combined = [r for r in rows if r["split"] == "combined"]
    for i, (method, label, color) in enumerate(zip(("clean", "precise", "monitor", "dark"),
                                                   ("Clean", "Precise", "Monitor", "Higher background"), colors)):
        values = np.array([[r["delta_full_p90"] for r in combined if r["plan"] == p and r["method"] == method]
                           for p in order_plans])
        lo, hi = values.min(axis=1), values.max(axis=1)
        mid = np.median(values, axis=1)
        shift.errorbar(np.arange(4)+(i-1.5)*.16, mid, yerr=[mid-lo, hi-mid], fmt="o", capsize=3,
                       label=label, color=color)
    shift.set(yscale="log", ylabel="P90 |ΔBmag|, median and range", xticks=range(4), xticklabels=labels)
    shift.legend(frameon=False, ncols=2, fontsize=9, loc="upper center", bbox_to_anchor=(.5, -.09))
    for i, (strategy, color) in enumerate(zip(prev.STRATEGIES, colors[1::2])):
        values = np.array([[r["confirmed"] for r in combined if r["plan"] == p and
                            r["strategy"] == strategy and r["method"] == "monitor"] for p in order_plans])
        lo, hi = values.min(axis=1), values.max(axis=1)
        mid = np.median(values, axis=1)
        passes.bar(np.arange(4)+(i-.5)*.36, mid, width=.35, label=strategy.capitalize(), color=color,
                   yerr=[mid-lo, hi-mid], capsize=3)
    passes.set(ylabel="Median and range, monitor normalization", xticks=range(4), xticklabels=labels)
    passes.legend(frameon=False, ncols=2, loc="upper center", bbox_to_anchor=(.5, -.09))
    fig.suptitle("HALF   /   ENY spectrum stitching and QT06 decisions", weight="bold", size=16)
    fig.savefig(root/"comparison.png", dpi=145)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=Path(tempfile.gettempdir()))
    parser.add_argument("--source", type=Path, help="Reuse the 192 V3.12 scan records")
    parser.add_argument("--parents", type=Path, help="Reuse V3.11 nominal inputs")
    parser.add_argument("--jobs", type=int, default=4)
    args = parser.parse_args()
    run(args.output, args.source, args.parents, args.jobs)
