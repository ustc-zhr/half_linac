#!/usr/bin/env python3
"""V3.13. Spectral acceptance, tail precision and ENY projection tests for QT06."""
import argparse
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
import csv
from functools import partial
from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from scripts import validate_matching_scan_order as order
from scripts import validate_twiss_hybrid as hybrid

study, scan, prior, chain, two = order.study, order.scan, order.prior, order.chain, order.two
ASSETS = ROOT/"docs"/"analysis"/"assets"
OPTICS = two.read(ASSETS/"half_twiss_optics_scan.json")["design"]["settings"]
BASE = two.read(ASSETS/"half_matching_scan_order.json")
STRATEGIES = ("interleaved", "reference")


def geometry():
    context = chain.load_app_context("emit_measure", machine_id="half", control_backend="vm")
    return chain.resolve_element_image_geometry(context, "ENY", "real")


def site_frames(site):
    geom = geometry()
    if geom.model_to_image_x_sign != -1 or geom.pixel_width_mm != hybrid.PIXEL_MM:
        raise ValueError("Check ENY image scale and sign")
    roi = geom.default_roi
    with (ASSETS/"half_twiss_eny_20261218.csv").open() as stream:
        frames = list(csv.DictReader(stream))
    rows = []
    for frame in frames:
        file = frame["file"]
        if site is not None:
            if hybrid.digest(site/file) != frame["sha256"]:
                raise ValueError("Unexpected site frame: "+file)
            result = hybrid.site_image(np.load(site/file))
            for key in ("peak_px", "core_saturated"):
                if result[key] != int(frame[key]):
                    raise ValueError("Archived site measurements changed")
        peak = int(frame["peak_px"])
        # The observed image dispersion was +2.167 m. Do not substitute the design value.
        scale = geom.pixel_width_mm/2167*100
        rows.append(dict(file=file, peak_px=peak, saturated=int(frame["core_saturated"]),
                         low_roi_pct=(roi["x"]-peak)*scale, low_full_pct=-peak*scale,
                         high_full_pct=(geom.shape[0]-1-peak)*scale))
    return rows


def load_case(task):
    source, scans, split, group, seed = task
    record = two.read(scans/f"{seed}.json")
    base, pc, target, state = study.parent(source, group)
    beam, bias, _, info = order.beam_for_split(base, pc, split, seed)
    if (record["split"], record["group"], record["seed"], record["info"]) != (split, group, seed, {**info, **bias}):
        raise ValueError("Incompatible V3.12 inputs")
    return record, beam, pc, target, state, bias


def track_eny(task, root):
    source, _, _, group, seed = task
    data, beam, pc, target, state, bias = load_case(task)
    parent = prior.group_source(source, source/"stages", group)/study.PARENT
    full = two.read(parent/"linear"/"tracking.json")
    section = prior.v2.restart(full, "QT02", pc, float(state["lattice"]["C"]["TOTAL"]))
    section = study.with_bias(section, bias)
    if section["usedline"][-1] != "ENY":
        raise ValueError("Expected ALL_ESA")
    section["lattice"]["ENY"].update(DISABLE="0", MODE="coord", FILENAME="ENY.out")
    images = {}
    with tempfile.TemporaryDirectory(dir=root) as tmp:
        work = Path(tmp)
        model = chain.isolated_model(work, line_name="ALL_ESA")
        model.assert_unchanged(BASE["model"])
        line = SimpleNamespace(backend=model.backend, names=section["usedline"])
        for label in ("N", "H"):
            for n, k in zip(("QE01", "QE02", "QE03"), OPTICS[label]["k1"][-3:]):
                section["lattice"][n]["K1"] = str(k)
            folder = work/label
            folder.mkdir()
            prior.v2.write_beam(folder/"beam.sdds", beam)
            cen, sig = prior.v2.tracking.run_particle_tracking(line, section, folder, lambda: False)
            if min(cen["Particles"][1:]) != beam.shape[1]:
                raise ValueError("Particle loss before ENY")
            index = cen["ElementName"].index("QT06")
            check = prior.moments(sig[index, :2, :2], pc, target, "x")
            np.testing.assert_allclose(check["x_bmag"], data["truth"][study.OFFSETS.index(0.)], rtol=1.e-9)
            xy = chain.columns(folder/"ENY.out", ("x", "y"))
            images[label] = np.array([xy["x"], xy["y"]], dtype=float)
            if images[label].shape != (2, beam.shape[1]):
                raise ValueError("Inconsistent ENY sample")
    np.savez(root/f"eny_{seed}.npz", **images)
    print("ENY", seed, flush=True)


# Momentum offsets in fractions. The fixed step is 0.05 percentage points.
STEP = .0005
CUTS = (8, 10, 15, 20, 25, 30, 35, 40, 50, 60)  # tenths of a percent
COUNTS = (10000, 100000, 1000000, 10000000)
REPEATS = 4


def histogram(delta, low=.05, step=STEP):
    left, right = round(low/step), round(.008/step)
    edges = np.arange(-left, right+1)*step
    return (edges[:-1]+edges[1:])/2, np.histogram(delta, bins=edges)[0].astype(float)


def normalized(centers, counts):
    keep = counts > 0
    if np.count_nonzero(keep) < 2:
        raise ValueError("Spectrum has no resolved width")
    weights = counts[keep]/counts[keep].sum()
    x = centers[keep]
    # Same assumption as V3.12: reference momentum and the true mean coincide.
    return x-weights@x, weights


def variants(delta, seed):
    for cut in CUTS:
        yield f"window_{cut}", 0, *histogram(delta, cut/1000)
    yield "fine", 0, *histogram(delta, .05, .0001)
    x, h = histogram(delta)
    for ratio in (100, 300, 1000, 3000, 5000, 10000):
        yield f"range_{ratio}", 0, x, np.where(h*ratio >= h.max(), h, 0.)
    for factor in (.8, .9, .95, 1.05, 1.1, 1.2):
        yield f"tail_{factor:g}", 0, x, np.where(x < -.008, factor*h, h)
    for sign in (-1, 1):
        for power in (4, 5, 6):
            yield f"bias_{sign}e-{power}", 0, x, np.maximum(h+sign*10.**(-power)*h.max(), 0.)
    for trial in range(1, REPEATS+1):
        rng = np.random.default_rng([seed, 313, trial])
        noise = rng.standard_normal(len(h))
        for power in (4, 5, 6):
            yield f"noise_1e-{power}", trial, x, np.maximum(h+noise*10.**(-power)*h.max(), 0.)
        for n in COUNTS:
            yield f"counts_{n}", trial, x, rng.multinomial(n, h/h.sum())
        # Same random realization for the two signs of a tail normalization error.
        for n, power in ((100000, 5), (1000000, 6)):
            sample = rng.multinomial(n, h/h.sum())
            for sign in (-1, 1):
                y = sample*np.where(x < -.008, 1+sign*.05, 1.)
                y = np.maximum(y+sample.max()*(noise+sign)*10.**(-power), 0.)
                yield f"joint_{n}_{sign}", trial, x, np.where(y*10000 >= y.max(), y, 0.)


def camera_variants(xy, label, geom):
    """Ideal unsaturated pixelated projections, keeping the transverse broadening."""
    x, y = xy
    pitch = geom.pixel_width_mm*.001
    sign = geom.model_to_image_x_sign
    eta = OPTICS[label]["r"][-1]*sign
    ix = np.rint(sign*(x-x.mean())/pitch).astype(int)
    iy = np.rint((y-y.mean())/pitch).astype(int)+geom.shape[1]//2
    profile = np.bincount(ix-ix.min())
    peak = hybrid.gaussian_filter1d(profile.astype(float), 5).argmax()+ix.min()
    col = ix-peak+hybrid.PEAK_PX
    roi = geom.default_roi
    frame = (col >= 0) & (col < geom.shape[0]) & (iy >= 0) & (iy < geom.shape[1])
    crop = ((col >= roi["x"]) & (col < roi["x"]+roi["width"])
            & (iy >= roi["y"]) & (iy < roi["y"]+roi["height"]))
    masks = dict(unbounded=np.ones_like(frame), frame=frame, roi=crop)
    if label == "H":
        # Ideal union of adjacent fields on the same projected beam. Count overlap only once.
        for tiles in (2, 3):
            extra = (tiles-1)*round(.8*geom.shape[0])
            masks[f"span{tiles}"] = ((col >= -extra) & (col < geom.shape[0])
                                    & (iy >= 0) & (iy < geom.shape[1]))
    for key, mask in masks.items():
        values, counts = np.unique(ix[mask], return_counts=True)
        yield f"{label}_{key}", 0, values*pitch/eta, counts


def baseline():
    """Check each regenerated fit against the previously archived unpaired spectrum result."""
    with (ASSETS/"half_matching_scan_order.csv").open() as stream:
        return {(int(r["seed"]), r["split"], r["method"]): r for r in csv.DictReader(stream)
                if r["method"] in {s+k for s in STRATEGIES for k in ("_fit", "_limited")}}


def evaluate(task, root):
    _, _, split, group, seed = task
    data, beam, pc, target, state, _ = load_case(task)
    delta = np.sort(beam[5]/pc-1)
    observations = {}
    for curved in order.profiles(split):
        panel = "curved" if split == "test" and curved else split
        for strategy in STRATEGIES:
            observations[panel, strategy] = order.observe(data, order.ORDERS[strategy], curved)
    cases = [("full", 0, delta, None), *variants(delta, seed)]
    geom = geometry()
    with np.load(root/f"eny_{seed}.npz") as images:
        for label in ("N", "H"):
            cases.extend(camera_variants(images[label], label, geom))
    results, measurements = [], []
    for name, repeat, x, count in cases:
        if count is None:
            d, w, sigma, tail = delta, None, delta.std(), (delta < -.008).mean()
        else:
            d, w = normalized(x, count)
            sigma, tail = np.sqrt(w@d**2), w[d < -.008].sum()
        measurements.append(dict(seed=seed, trial=name, repeat=repeat, sigma_delta=float(sigma),
                                 tail=float(tail), rms_error_pct=float(100*(sigma/delta.std()-1)),
                                 captured=float(count.sum()/len(delta)) if name.startswith(("N_", "H_", "window_")) else None))
        coeff = scan.coefficients(state, study.GRID, d, w)
        forms = order.exit_forms(state, d, w)
        for (panel, strategy), values in observations.items():
            params, fit = order.fit_order(order.ordered(coeff, order.ORDERS[strategy]), values, True)
            _, cov, _ = scan.unpack(params)
            ratio = (params[4]*params[6])**2/np.linalg.det(cov)
            if not np.isfinite(ratio):
                raise ValueError("Invalid fitted covariance")
            estimates = order.predict(forms, params, pc, target)
            results.append(dict(seed=seed, split=panel, strategy=strategy, trial=name, repeat=repeat,
                                success=bool(fit.success), ratio=float(ratio), predicted=estimates))
    print("fit", seed, flush=True)
    _, h = histogram(delta)
    source_info = dict(seed=seed, split=split, group=group, particles=len(delta), peak=int(h.max()),
                       peak_to_min=float(h.max()/h[h > 0].min()), low_pct=float(100*delta.min()),
                       **{f"below_{cut}": int((delta < -cut/1000).sum()) for cut in (8, 20, 30, 40, 50)})
    two.fb.save(root/f"fit_{seed}.json", dict(truth=data["truth"], measurements=measurements,
                                             source=source_info, results=results))


def counts(predicted, truth, valid, radius):
    z = np.sqrt(np.maximum(predicted-1., 0.))
    accepted = (1+(z+radius)**2 <= study.LIMIT) & valid[:, None]
    failed = (1+np.maximum(z-radius, 0.)**2 > study.LIMIT) & valid[:, None]
    goal = truth <= study.LIMIT
    return dict(confirmed=int((accepted & goal).sum()), false_pass=int((accepted & ~goal).sum()),
                false_fail=int((failed & goal).sum()), review=int((~(accepted | failed)).sum()))


def summarize(rows, reference, q, recalibrated):
    predicted = np.array([r["predicted"] for r in rows])
    truth = np.array([r["truth"] for r in rows])
    valid = np.array([r["success"] and r["ratio"] >= 1.e-6 for r in rows])
    original = np.array([reference[r["seed"], "full"] for r in rows])
    window = np.array([reference[r["seed"], "window_50"] for r in rows])
    calibrated = counts(predicted, truth, valid, recalibrated)
    return dict(beams=len(rows), settings=truth.size, true_pass=int((truth <= study.LIMIT).sum()),
                invalid=int((~valid).sum()), delta_full_p90=float(np.quantile(abs(predicted-original), .9)),
                delta_window_p90=float(np.quantile(abs(predicted-window), .9)),
                error_p90=float(np.quantile(abs(predicted-truth), .9)),
                error_median=float(np.median(abs(predicted-truth))),
                q=q, **counts(predicted, truth, valid, q), new_q=recalibrated,
                **{"new_"+k: v for k, v in calibrated.items()})


def report(root, site=None):
    old = baseline()
    inputs = []
    ref = defaultdict(dict)
    grouped, spectral = defaultdict(list), defaultdict(list)
    differences = defaultdict(list)
    for _, _, split, _, seed in order.tasks(None, None):
        data = two.read(root/f"fit_{seed}.json")
        inputs.append(data["source"])
        for measure in data["measurements"]:
            spectral[split, measure["trial"], measure["repeat"]].append(measure)
        for r in data["results"]:
            panel, strategy, name = r["split"], r["strategy"], r["trial"]
            if panel not in (split, "curved") or (panel == "curved" and split != "test") or seed != r["seed"]:
                raise ValueError("Invalid V3.12 split")
            grouped[strategy, name, r["repeat"], panel].append(dict(r, truth=data["truth"]))
            if name in ("full", "window_50"):
                ref[strategy, panel][seed, name] = r["predicted"]
            if name in ("full", "window_8"):
                key = strategy+("_fit" if name == "full" else "_limited")
                stored = old[seed, panel, key]
                pred = [float(stored[f"pred_{i}"]) for i in range(len(study.OFFSETS))]
                differences[name].append(float(max(abs(np.array(r["predicted"])-pred))))
    if max(differences["full"]) > 1.e-8:
        raise ValueError("Full-spectrum results differ from V3.12")
    results = []
    for (strategy, name, trial, panel), rows in grouped.items():
        calibration = grouped[strategy, name, trial, "calibration"]
        n_beams = order.PER_GROUP*len(prior.GROUPS)
        if len({r["seed"] for r in rows}) != n_beams or len(rows) != n_beams:
            raise ValueError("Missing or repeated beam")
        scores = sorted(study.score(r["truth"], r["predicted"]) for r in calibration)
        new_q = scores[int(np.ceil((len(scores)+1)*study.LEVEL))-1]
        q = BASE["radii"][strategy+"_fit"]
        stats = summarize(rows, ref[strategy, panel], q, new_q)
        results.append(dict(split=panel, strategy=strategy, trial=name, repeat=trial, **stats))
    optics = []
    for (split, name, trial), rows in spectral.items():
        errors = np.array([r["rms_error_pct"] for r in rows])
        capture = [r["captured"] for r in rows if r["captured"] is not None]
        optics.append(dict(split=split, trial=name, repeat=trial, rms_bias_pct=np.median(errors),
                           rms_abs_p90_pct=np.quantile(abs(errors), .9),
                           median_tail_fraction=np.median([r["tail"] for r in rows]),
                           median_captured=np.median(capture) if capture else None))
    prior.env.write_table(root/"comparison.csv", results)
    prior.env.write_table(root/"spectra.csv", optics)
    prior.env.write_table(root/"particles.csv", inputs)
    meta = dict(site=site_frames(site), eta_m={k: OPTICS[k]["r"][-1] for k in ("N", "H")},
                placement_px=hybrid.PEAK_PX, bin_step=STEP, cuts_tenths_pct=CUTS, counts=COUNTS,
                repeats=REPEATS, max_replay_error={k: max(v) for k, v in differences.items()},
                model=BASE["model"], baseline=two.study.digest(ASSETS/"half_matching_scan_order.json"))
    two.fb.save(root/"report.json", meta)
    return results, optics, meta


def run(output, source, parents, jobs, site):
    output.mkdir(parents=True, exist_ok=True)
    root = Path(tempfile.mkdtemp(prefix="half_v313_", dir=output.resolve()))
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
        list(pool.map(partial(track_eny, root=root), tasks))
        list(pool.map(partial(evaluate, root=root), tasks))
    results, optics, meta = report(root, site)
    plot(root, results, optics, meta)
    return root


def plot(root, results, optics, meta):
    from matplotlib.figure import Figure

    fig = Figure(figsize=(12, 8), layout="constrained")
    (window, error), (counts_ax, camera) = fig.subplots(2, 2)
    blue, green, orange, grey = "#32679c", "#04785f", "#b64b21", "#445367"
    titles = ("A    Momentum spread bias vs. low-side coverage",
              "B    QT06 prediction shift from the full spectrum",
              "C    Count noise at fixed spectral acceptance",
              "D    ENY projection  /  combined stress test")
    for ax, title in zip(fig.axes, titles):
        ax.set_title(title, loc="left", weight="bold", pad=12)
        ax.grid(alpha=.16)
        ax.set_axisbelow(True)
        ax.spines[["top", "right"]].set_visible(False)
    frame = [-r["low_full_pct"] for r in meta["site"]]
    window.axvspan(min(frame), max(frame), color=grey, alpha=.14, label="Site frame edges")
    x = np.array(CUTS)/10
    for panel, label, color in (("test", "Resampled", blue), ("combined", "Halo + curved drift", orange)):
        series = {r["trial"]: r for r in optics if r["split"] == panel}
        window.plot(x, [series[f"window_{k}"]["rms_bias_pct"] for k in CUTS], marker="o",
                    color=color, label=label)
        for strategy, style in zip(STRATEGIES, ("-", "--")):
            series = {r["trial"]: r for r in results if r["split"] == panel and r["strategy"] == strategy}
            error.semilogy(x, [series[f"window_{k}"]["delta_full_p90"] for k in CUTS],
                           color=color, ls=style, marker="o" if style == "-" else "s", ms=4,
                           label=f"{label}, {strategy}")
    window.axhline(0., color=grey, lw=.8)
    window.set(ylabel="Median relative RMS error (%)", xlabel="Low-side reach |δ| (%)")
    window.legend(frameon=False, fontsize=9, loc="lower right")
    error.set(ylabel="P90 |ΔBmag|", xlabel="Low-side reach |δ| (%)")
    error.legend(frameon=False, fontsize=8, loc="upper right")
    for split, color, label in (("test", blue, "Resampled"), ("combined", orange, "Halo + curved drift")):
        values = [[r["delta_window_p90"] for r in results if r["trial"] == f"counts_{n}"
                   and r["split"] == split] for n in COUNTS]
        counts_ax.loglog(COUNTS, np.median(values, axis=1), marker="o", color=color, label=label)
        counts_ax.fill_between(COUNTS, np.min(values, axis=1), np.max(values, axis=1), color=color, alpha=.15)
    counts_ax.set(xlabel="Effective counts in the window", ylabel="P90 |ΔBmag| vs. noiseless bins")
    counts_ax.legend(frameon=False, fontsize=9)
    keys = ("N_frame", "H_roi", "H_frame", "H_span2", "H_span3", "H_unbounded", "full")
    labels = ("N full frame", "H default ROI", "H full frame", "H ideal 2 fields",
              "H ideal 3 fields", "H unbounded", "True spectrum")
    for i, (strategy, color) in enumerate(zip(STRATEGIES, (green, blue))):
        vals = {r["trial"]: r["confirmed"] for r in results
                if r["split"] == "combined" and r["strategy"] == strategy}
        bars = camera.barh(np.arange(len(keys))+(i-.5)*.36, [vals[k] for k in keys], height=.33,
                           color=color, label=strategy.capitalize())
        camera.bar_label(bars, padding=3, fontsize=8)
    camera.set_yticks(range(len(keys)), labels)
    camera.invert_yaxis()
    camera.set(xlabel="Correctly accepted out of 99 true passes", xlim=(0, 35))
    camera.legend(frameon=False, loc="upper center", bbox_to_anchor=(.5, -.15), ncol=2, fontsize=9)
    fig.suptitle("HALF   /   Low-energy tail measurements and QT06 predictions", weight="bold", size=16)
    fig.savefig(root/"comparison.png", dpi=145)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=Path(tempfile.gettempdir()))
    parser.add_argument("--source", type=Path, help="Reuse the 192 archived V3.12 scan records")
    parser.add_argument("--parents", type=Path, help="Reuse the three nominal V3.11 inputs")
    parser.add_argument("--site-dir", type=Path, help="Verify the archived ENY geometry from the original frames")
    parser.add_argument("--jobs", type=int, default=4)
    args = parser.parse_args()
    run(args.output, args.source, args.parents, args.jobs, args.site_dir)
