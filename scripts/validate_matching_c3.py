#!/usr/bin/env python3
"""V3.16. Fixed-field C3 measurement errors, QE02 clipping and QT06 decisions."""
import argparse
from concurrent.futures import ProcessPoolExecutor
import csv
from functools import partial
from pathlib import Path
import sys
import tempfile

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from scripts import validate_matching_single_frame as single

stitch, prev, order = single.stitch, single.prev, single.order
ARCHIVE = prev.ASSETS/"half_matching_single_frame.json"
C3 = prev.two.read(ARCHIVE)["settings"]["C3"]["k1"]
PER_MILLE = (0, -1, 1, -5, 5, -10, 10)


def settings():
    first, middle, last = C3
    return {str(i): dict(k1=[first, middle*(1+i/1000), last]) for i in PER_MILLE}


def track(task, root):
    single.track_fixed(task, root, settings(), sample_qe02=True)


# Signed extrema of three hypothetical error bounds. No hardware limits implied.
BOUNDS = {"tight": (1, 2, 1), "medium": (5, 10, 5), "wide": (10, 30, 10)}
APERTURES = (20, 25, 28, 30, 35, 40, 50, 60, 70, 80, 90, 100, 120)
JOINT_APERTURES = (0, 30, 50, 70, 90)
REPEATS = (1, 2)


def scenarios():
    """0 mm is a sentinel for the unmasked control."""
    from itertools import product
    cases = {}

    def add(name, kind, k=0, px=0, scale=0, aperture=0, corrected=False):
        cases[name] = dict(kind=kind, k_permille=k, shift_px=px, scale_permille=scale,
                           half_mm=aperture, corrected=corrected)

    add("C3", "reference")
    for a in APERTURES:
        add(f"cut_{a}", "aperture", aperture=a)
    for label, (k, px, scale) in BOUNDS.items():
        for sign in (-1, 1):
            add(f"k_{sign*k}", "k", k=sign*k)
            add(f"remap_{sign*k}", "remap", k=sign*k, corrected=True)
            add(f"shift_{sign*px}", "shift", px=sign*px)
            add(f"scale_{sign*scale}", "scale", scale=sign*scale)
        for a in JOINT_APERTURES:
            for index, (u, v, w) in enumerate(product((-1, 1), repeat=3)):
                add(f"{label}_{a}_{index}", label, u*k, v*px, w*scale, a)
    return cases


def calibrations(root):
    """Keep the true field, the camera translation and the inferred dispersion separate."""
    cals = {}
    with np.load(root/"probe.npz") as probe:
        for case in scenarios().values():
            key = (case["k_permille"] if case["corrected"] else 0, case["scale_permille"])
            if key in cals:
                continue
            cal = stitch.camera()
            px = cal.axis+cal.scale*probe[str(key[0])]*(1+key[1]/1000)
            cal.response[0] = stitch.inverse_response(cal.width, px, probe["delta"])
            cals[key] = cal
    return cals


def image_histogram(xy, extent, cal, half_mm, drift):
    """Clip at either QE02 face and keep normalization to the incident charge."""
    if not half_mm:
        return stitch.project(xy, 0, cal, drift)
    keep = extent <= half_mm*.001
    if not keep.any():
        return np.zeros_like(stitch.CENTERS)
    return stitch.project(xy[:, keep], 0, cal, drift)*keep.mean()


def trial_spectra(hist, valid, kind, seed):
    n = stitch.BUDGET
    if kind not in BOUNDS:
        yield "clean", 0, n*hist*valid, []
        if kind != "reference":
            return
    repeats = range(1, stitch.REPEATS+1) if kind == "reference" else REPEATS
    for trial in repeats:
        # Same shot, gain and background model as V3.14, including empty tail bins.
        rng = np.random.default_rng([seed, 314, trial, 0])
        _, gain, residual, background = rng.uniform(-1., 1., 4)
        noise = (rng.normal(size=len(hist))+background)*.2*n
        gain = 1+.2*gain
        counts = rng.poisson(hist*n*gain)
        observed = np.maximum(counts+noise*1.e-5, 0.)/(gain*(1+.05*residual))
        yield "monitor", trial, observed*valid, []


def evaluate(task, root, cals):
    seed = task[-1]
    with np.load(root/f"frames_{seed}.npz") as data:
        frames = {k: (data[str(k)], data["extent"+str(k)]) for k in PER_MILLE}
    spectra = {}
    for name, case in scenarios().items():
        k = case["k_permille"]
        cal = cals[k if case["corrected"] else 0, case["scale_permille"]]
        hist = image_histogram(*frames[k], cal, case["half_mm"], case["shift_px"])
        spectra[name] = trial_spectra(hist, cal.response[0]["valid"], case["kind"], seed)
    stitch.fit_spectra(task, root, spectra)


def decisions(pred, valid, q):
    """1 pass, -1 mismatch, 0 review. Keep V3.12's interval in sqrt(Bmag-1)."""
    z = np.sqrt(np.maximum(pred-1., 0.))
    status = np.zeros(z.shape, dtype=np.int8)
    status[1+(z+q)**2 <= stitch.study.LIMIT] = 1
    status[1+np.maximum(z-q, 0.)**2 > stitch.study.LIMIT] = -1
    return np.where(valid[:, None], status, 0)


def consensus(status, truth):
    """Offline stability across the nominal and the eight signed stress cases."""
    if len(status) != 9:
        raise ValueError("Expected nominal and all eight corners")
    status = np.stack(status)
    goal = truth <= stitch.study.LIMIT
    confirmed = np.all(status == 1, axis=0)
    failed = np.all(status == -1, axis=0)
    review = ~(confirmed | failed)
    return dict(confirmed=int((confirmed & goal).sum()), false_pass=int((confirmed & ~goal).sum()),
                false_fail=int((failed & goal).sum()), review=int(review.sum()),
                extra_review=int((review & (status[0] != 0)).sum()),
                any_false_pass=int(((status == 1).any(axis=0) & ~goal).sum()),
                any_false_fail=int(((status == -1).any(axis=0) & goal).sum()))


def losses(root, seeds, split):
    """Keep the aperture diagnostic independent of the ENY camera cut."""
    samples = []
    for seed in seeds:
        with np.load(root/f"frames_{seed}.npz") as data:
            samples.append(data["extent0"]*1000)
    rows = []
    for half in APERTURES:
        fraction = np.array([(x > half).mean()*100 for x in samples])
        rows.append(dict(split=split, half_mm=half, median_lost_pct=np.median(fraction),
                         p90_lost_pct=np.quantile(fraction, .9), max_lost_pct=max(fraction),
                         affected_beams=int((fraction > 0).sum())))
    return rows


def compare(records, split, strategy, baseline, cases, incidents):
    rows, checks = [], []
    truth = np.array([d["truth"] for d in records])
    label = split+"_"+strategy
    q = prev.BASE["radii"][strategy+"_fit"]
    ref, votes = {}, {}
    for i, case in enumerate(records[0]["results"]):
        name, method, trial = case["plan"], case["method"], case["trial"]
        cfg = cases[name]
        batch = [(d, d["results"][i]) for d in records]
        if any((r["plan"], r["method"], r["trial"]) != (name, method, trial) for _, r in batch):
            raise ValueError("Mismatched perturbation order")
        fits = [r["fits"][label] for _, r in batch]
        pred = np.array([f["pred"] for f in fits])
        valid = np.array([f["valid"] for f in fits])
        if name == "C3":
            ref[trial] = pred
        summary = stitch.summary(batch, (split, strategy, name, method, trial), baseline)
        for key in ("overlap_median", "overlap_weak", "missing"):
            summary.pop(key)
        summary.update(cfg, delta_c3_p90=np.quantile(abs(pred-ref[trial]), .9))
        rows.append(summary)
        status = decisions(pred, valid, q)
        for i, j in zip(*np.where((status == 1) & (truth > stitch.study.LIMIT))):
            incidents.append(dict(split=split, strategy=strategy, plan=name, repeat=trial,
                                  seed=records[i]["seed"], offset=stitch.study.OFFSETS[j],
                                  truth=truth[i, j], prediction=pred[i, j], nominal=ref[trial][i, j],
                                  upper=1+(np.sqrt(max(pred[i, j]-1, 0))+q)**2))
        if method == "monitor":
            votes[name, trial] = status
    for bound in BOUNDS:
        for half in JOINT_APERTURES:
            group = [n for n, c in cases.items() if c["kind"] == bound and c["half_mm"] == half]
            for trial in REPEATS:
                all_votes = [votes[n, trial] for n in ["C3", *group]]
                checks.append(dict(split=split, strategy=strategy, bound=bound, half_mm=half,
                                   repeat=trial, settings=truth.size,
                                   true_pass=int((truth <= stitch.study.LIMIT).sum()),
                                   **consensus(all_votes, truth)))
    return rows, checks


def replay(rows):
    with (prev.ASSETS/"half_matching_single_frame.csv").open() as stream:
        old = {(r["split"], r["strategy"], r["method"], int(r["repeat"])): r for r in csv.DictReader(stream)
               if r["plan"] == "C3" and r["method"] in ("clean", "monitor")}
    fields = ("confirmed", "false_pass", "false_fail", "review", "invalid_fit",
              "rms_bias_pct", "rms_abs_p90_pct", "error_p90", "delta_full_p90")
    for r in rows:
        if r["plan"] != "C3":
            continue
        previous = old.pop((r["split"], r["strategy"], r["method"], r["repeat"]))
        np.testing.assert_allclose([r[k] for k in fields], [float(previous[k]) for k in fields],
                                   rtol=0, atol=1.e-9)
    if old:
        raise ValueError("Incomplete V3.15 baseline")


def report(root):
    cases = scenarios()
    reference = prev.baseline()
    rows, checks, cut, incidents = [], [], [], []
    for split in order.SPLITS:
        seeds = [t[-1] for t in order.tasks(None, None) if t[2] == split]
        cut.extend(losses(root, seeds, split))
        records = [prev.two.read(root/f"fit_{s}.json") for s in seeds]
        for seed, d in zip(seeds, records):
            if d["seed"] != seed or d["split"] != split or {r["plan"] for r in d["results"]} != set(cases):
                raise ValueError("Incomplete beam record")
        for curved in order.profiles(split):
            panel = "curved" if curved and split == "test" else split
            for strategy in prev.STRATEGIES:
                comparisons, votes = compare(records, panel, strategy, reference, cases, incidents)
                rows.extend(comparisons)
                checks.extend(votes)
    replay(rows)
    if len(incidents) != sum(r["false_pass"] for r in rows):
        raise ValueError("False-pass trace does not match the decision summary")
    if incidents:
        single.prior.env.write_table(root/"false_pass.csv", incidents)
    for name, table in (("comparison", rows), ("consensus", checks), ("losses", cut)):
        single.prior.env.write_table(root/(name+".csv"), table)
    probes = {str(k): c.response[0]["low"]*100 for (k, scale), c in calibrations(root).items() if not scale}
    meta = dict(settings=settings(), bounds=BOUNDS, half_mm=APERTURES, joint_half_mm=JOINT_APERTURES,
                repeats=REPEATS, low_pct=probes, model=prev.BASE["model"],
                reference=prev.two.study.digest(ARCHIVE))
    prev.two.fb.save(root/"report.json", meta)
    plot(root, rows, checks, cut)


def run(output, source, parents, jobs):
    output.mkdir(parents=True, exist_ok=True)
    root = Path(tempfile.mkdtemp(prefix="half_v316_", dir=output.resolve()))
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
        stitch.track(tasks[0], root, probe=True, settings=settings())
        cals = calibrations(root)
        list(pool.map(partial(track, root=root), tasks))
        list(pool.map(partial(evaluate, root=root, cals=cals), tasks))
    report(root)
    return root


def plot(root, rows, checks, cut):
    from matplotlib.figure import Figure

    fig = Figure(figsize=(12, 8), layout="constrained")
    (loss, rms), (errors, votes) = fig.subplots(2, 2)
    titles = ("A    Particles clipped at QE02", "B    Reconstructed momentum spread",
              "C    Effect of the QE02 field error", "D    Stable QT06 passes  /  99 true passes")
    blue, orange, green = "#335e93", "#b95a21", "#08735f"
    for ax, title in zip(fig.axes, titles):
        ax.set_title(title, loc="left", weight="bold", pad=12)
        ax.grid(alpha=.16)
        ax.set_axisbelow(True)
        ax.spines[["top", "right"]].set_visible(False)
    for split, label, color in (("test", "Resampled", blue), ("combined", "Halo + drift", orange)):
        subset = [r for r in cut if r["split"] == split]
        loss.plot(APERTURES, [r["median_lost_pct"] for r in subset], "o-", ms=4, color=color, label=label)
        loss.plot(APERTURES, [r["p90_lost_pct"] for r in subset], "--", color=color)
        data = {r["plan"]: r for r in rows if r["split"] == split and r["strategy"] == "interleaved"
                and r["method"] == "clean"}
        rms.plot(APERTURES, [data[f"cut_{a}"]["rms_bias_pct"] for a in APERTURES],
                 "o-", ms=4, color=color, label=label)
        rms.axhline(data["C3"]["rms_bias_pct"], color=color, ls="--")
    loss.set_yscale("symlog", linthresh=.01)
    loss.set(xlabel="Horizontal half-aperture (mm)",
             ylabel="Lost (%)  /  solid median, dashed P90")
    rms.set(xlabel="Horizontal half-aperture (mm)", ylabel="Median bias (%)  /  dashed unmasked")
    loss.set_yticks([0., .01, .1, 1., 5.], ["0", "0.01", "0.1", "1", "5"])
    for ax in (loss, rms):
        ax.legend(frameon=False)
    for kind, label, color in (("k", "Nominal map", orange), ("remap", "Updated map", green)):
        offsets = sorted(PER_MILLE)
        values = [max(r["delta_c3_p90"] for r in rows if r["kind"] == kind
                      and r["k_permille"] == k and r["split"] != "calibration") if k else 0 for k in offsets]
        errors.plot(np.array(offsets)/10, values, "o-", color=color, label=label)
    errors.set(xlabel="QE02 relative K1 error (%)", ylabel="Worst P90 |ΔBmag| vs. nominal C3")
    errors.legend(frameon=False)
    for bound, color in zip(BOUNDS, (green, blue, orange)):
        x = (*JOINT_APERTURES[1:], 0)
        counts = [min(r["confirmed"] for r in checks if r["split"] == "combined" and
                      r["strategy"] == "interleaved" and r["bound"] == bound and r["half_mm"] == a) for a in x]
        votes.plot(range(len(x)), counts, "o-", color=color, label=bound.capitalize())
    votes.set(xticks=range(len(x)), xticklabels=[str(a) if a else "Unmasked" for a in x],
              xlabel="Horizontal half-aperture (mm)", ylabel="Minimum over repeats, interleaved", ylim=(0, 34))
    votes.legend(frameon=False, loc="lower right")
    fig.suptitle("HALF   /   C3 sensitivity and QT06 decisions", weight="bold", size=16)
    fig.savefig(root/"comparison.png", dpi=145)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=Path(tempfile.gettempdir()))
    parser.add_argument("--source", type=Path, help="Reuse V3.12 scan records")
    parser.add_argument("--parents", type=Path, help="Reuse V3.11 upstream inputs")
    parser.add_argument("--jobs", type=int, default=4)
    args = parser.parse_args()
    run(args.output, args.source, args.parents, args.jobs)
