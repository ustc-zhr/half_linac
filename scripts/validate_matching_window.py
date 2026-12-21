#!/usr/bin/env python3
"""V3.18. Offline finite-window ENY spectra and QT06 decisions with missing tails."""
import argparse
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
import csv
from functools import partial
from pathlib import Path
import sys
import tempfile

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from scripts import validate_matching_acceptance as acc

stitch, prev, order = acc.stitch, acc.prev, acc.order
write_table = acc.prior.env.write_table
EDGES, X = stitch.EDGES, stitch.CENTERS
TAIL = X < acc.TAIL
BINS = np.r_[-np.inf, np.arange(-25, 9)*.001, np.inf]
GRID = {f"p{f}_s{s}": (f/1000, s/1000) for f in (9, 12, 15) for s in (4, 6, 8)}
BAND = ("scaled_low", "scaled", "scaled_high")
ARCHIVE = prev.ASSETS/"half_matching_acceptance.json"


def extract(task, tracks, cal):
    seed = task[-1]
    with np.load(tracks/f"input_{seed}.npz") as data, np.load(tracks/f"path_{seed}.npz") as paths:
        d, path = data["delta"], paths["A"]
        masks = acc.acceptance(data["radial"], path)
        # Validate the association before using the scans and truth from V3.12.
        _, beam, pc, *_ = prev.load_case(task)
        np.testing.assert_array_equal(d, beam[5]/pc-1)
        hist = acc.measured(path[-1], masks[-1], cal)
        qe02 = masks[acc.STATIONS.index("DQ2")]
        bins = np.stack([np.histogram(a, BINS)[0] for a in (d, d[qe02], d[masks[-1]])])
        return dict(seed=seed, split=task[2], bins=bins, image=hist,
                    entrance=np.histogram(d, EDGES)[0]/len(d))


def efficiency(records):
    rows = []
    for split in order.SPLITS:
        group = [r["bins"] for r in records if r["split"] == split]
        counts = np.sum(group, axis=0)
        for j, (n, q, a) in enumerate(counts.T):
            rows.append(dict(split=split, low_pct=round(100*BINS[j], 2), high_pct=round(100*BINS[j+1], 2),
                             beams=sum(int(b[0, j] > 0) for b in group), particles=n,
                             qe02_in=q, eny=a, pct=100*a/n if n else None))
    return rows


def window(rows):
    """Find the contiguous, populated high-transmission region below the reference."""
    lower = 0.
    for row in reversed(rows):
        if row["split"] != "calibration" or row["high_pct"] > 0:
            continue
        if (row["high_pct"] != lower or row["particles"] < 100 or
                row["beams"] < 24 or row["pct"] < 99):
            break
        lower = row["low_pct"]
    return lower


def unit(a):
    if not np.isfinite(a).all() or np.any(a < 0) or a.sum() <= 0:
        raise ValueError("Invalid spectrum")
    return a/a.sum()


def relative_tail(hist):
    if not np.isfinite(hist).all() or np.any(hist < 0) or hist[~TAIL].sum() <= 0:
        raise ValueError("Invalid measured core")
    return hist[TAIL].sum()/hist[~TAIL].sum()


def calibrate(records):
    if not records or any(r["split"] != "calibration" for r in records):
        raise ValueError("Calibration requires calibration beams only")
    if len({r["seed"] for r in records}) != len(records):
        raise ValueError("Duplicate calibration seed")
    shapes, ratios, factors = [], [], []
    for r in records:
        h = r["entrance"]
        shapes.append(unit(h[TAIL]))
        ratios.append(relative_tail(h))
        observed = relative_tail(r["image"])
        if observed <= 0:
            raise ValueError("No projected calibration tail")
        factors.append(ratios[-1]/observed)
    return dict(shape=np.mean(shapes, axis=0), fixed=np.median(ratios),
                core=np.mean([unit(r["entrance"][~TAIL]) for r in records], axis=0),
                factors=np.quantile(factors, [.1, .5, .9]))


def complete(image, shape, ratio):
    """Keep the visible shape fixed, set the low-side mass relative to visible charge."""
    if not np.isfinite(ratio) or ratio < 0:
        raise ValueError("Invalid tail ratio")
    out = np.empty_like(X)
    out[~TAIL] = unit(image[~TAIL])
    out[TAIL] = ratio*unit(shape)
    return out


def candidates(image, model):
    yield "observed", image
    yield "core", np.where(TAIL, 0., image)
    for name, (fraction, length) in GRID.items():
        # Equal bin widths make these proportional to integrated exponential masses.
        shape = np.exp((X[TAIL]-acc.TAIL)/length)
        yield name, complete(image, shape, fraction/(1-fraction))
    yield "fixed", complete(image, model["shape"], model["fixed"])
    for name, factor in zip(BAND, model["factors"], strict=True):
        yield name, complete(image, model["shape"], factor*relative_tail(image))


def spectra(record, model, valid):
    for method, repeat, image, _ in acc.c3.trial_spectra(record["image"], valid, "reference", record["seed"]):
        if method == "clean":
            for name, h in candidates(image, model):
                yield name, 0, h, []
            template = np.zeros_like(X)
            template[~TAIL] = model["core"]
            yield "prior_only", 0, complete(template, model["shape"], model["fixed"]), []
            # Diagnostic only. Never used to construct or select a candidate.
            truth = record["entrance"]
            yield "known_tail", 0, complete(image, truth[TAIL], relative_tail(truth)), []
        else:
            for name, h in candidates(image, model):
                if name in GRID or name in ("scaled", "fixed"):
                    yield name, repeat, h, []


def fit(pair, root, model, valid):
    task, record = pair
    if record["seed"] != task[-1]:
        raise ValueError("Misaligned scans")
    stitch.fit_spectra(task, root, {"A": spectra(record, model, valid)})


def estimate(root, tracks, tasks, pool):
    meta = prev.two.read(ARCHIVE)
    if prev.two.read(tracks/"settings.json")["A"] != meta["settings"]["A"] or meta["model"] != prev.BASE["model"]:
        raise ValueError("Incompatible V3.17 optics")
    cal = acc.single.calibrations(tracks, {"A": {}})["A"]
    records = list(pool.map(partial(extract, tracks=tracks, cal=cal), tasks))
    rows = efficiency(records)
    write_table(root/"efficiency.csv", rows)
    if not np.isclose(window(rows), 100*acc.TAIL):
        raise ValueError("Revisit the low-energy window before fitting")
    model = calibrate([r for r in records if r["split"] == "calibration"])
    prev.two.fb.save(root/"model.json", dict(shape=model["shape"].tolist(), fixed=model["fixed"],
                                            factors=model["factors"].tolist(), lower_pct=window(rows),
                                            core=model["core"].tolist(), centers=X.tolist(),
                                            grid=GRID, optics=meta["settings"]["A"],
                                            acceptance=prev.two.study.digest(ARCHIVE)))
    list(pool.map(partial(fit, root=root, model=model, valid=cal.response[0]["valid"]), zip(tasks, records)))


def envelope(fits, radius):
    """One bad fit invalidates the whole set, including otherwise unanimous votes."""
    if not fits or not np.isfinite(radius) or radius < 0:
        raise ValueError("Invalid envelope")
    predictions = np.array([f["pred"] for f in fits])
    if not np.isfinite(predictions).all() or (predictions < 1-1.e-10).any():
        raise ValueError("Invalid Bmag")
    valid = all(f["valid"] for f in fits)
    lo, hi = predictions.min(axis=0), predictions.max(axis=0)
    lower = 1+np.maximum(np.sqrt(np.maximum(lo-1, 0))-radius, 0)**2
    upper = 1+(np.sqrt(np.maximum(hi-1, 0))+radius)**2
    votes = "".join({"pass": "P", "fail": "F", "review": "R"}[order.study.decide(a, b, valid)]
                    for a, b in zip(lower, upper, strict=True))
    return valid, lo, hi, votes


def envelopes(root, seeds):
    groups = defaultdict(list)
    details = []
    for seed in seeds:
        record = prev.two.read(root/f"fit_{seed}.json")
        index = {(r["method"], r["trial"]): r["fits"] for r in record["results"]}
        if len(index) != len(record["results"]):
            raise ValueError("Duplicate spectrum")
        for key in index["observed", 0]:
            split, strategy = key.split("_")
            radius = prev.BASE["radii"][strategy+"_fit"]
            cases = [("band", 0, [(name, 0) for name in BAND])]
            for trial in range(stitch.REPEATS+1):
                cases.append(("grid", trial, [(name, trial) for name in GRID]))
            cases.append(("grid_all", 0, [(name, t) for name in GRID for t in range(stitch.REPEATS+1)]))
            for label, trial, members in cases:
                fits = [index[k][key] for k in members]
                valid, lo, hi, votes = envelope(fits, radius)
                if not trial and label == "grid" and strategy == "interleaved":
                    details.append(dict(split=split, seed=seed, valid=int(valid), decisions=votes,
                                        **{f"{s}_{i}": v for s, a in (("min", lo), ("max", hi),
                                                                     ("truth", record["truth"]))
                                           for i, v in enumerate(a)}))
                groups[split, strategy, label, trial].append((valid, lo, hi, votes, record["truth"]))
    result = []
    for (split, strategy, label, repeat), values in groups.items():
        valid, lo, hi, votes, truth = zip(*values)
        good = np.array(valid)
        low, high = np.array(lo), np.array(hi)
        yes = np.array(truth) <= order.study.LIMIT
        decisions = np.array([list(d) for d in votes])
        spreads = (high-low)[good]
        result.append(dict(split=split, strategy=strategy, method=label, repeat=repeat,
                           invalid_fit=int(sum(~good)), true_pass=int(yes.sum()),
                           point_flips=int(((low <= order.study.LIMIT) & (high > order.study.LIMIT)
                                            & good[:, None]).sum()),
                           span_p90=np.quantile(spreads, .9) if spreads.size else None,
                           confirmed=int(((decisions == "P") & yes).sum()),
                           false_pass=int(((decisions == "P") & ~yes).sum()),
                           false_fail=int(((decisions == "F") & yes).sum()),
                           review=int((decisions == "R").sum())))
    write_table(root/"decisions.csv", details)
    write_table(root/"envelopes.csv", result)
    return result


def replay(rows):
    with (prev.ASSETS/"half_matching_acceptance.csv").open() as stream:
        archive = {(r["split"], r["strategy"]): r for r in csv.DictReader(stream)
                   if r["plan"] == "A" and r["method"] == "clean"}
    fields = ("confirmed", "false_pass", "false_fail", "review", "invalid_fit", "rms_bias_pct", "error_p90")
    for r in rows:
        if r["method"] == "observed":
            old = archive.pop((r["split"], r["strategy"]))
            np.testing.assert_allclose([r[k] for k in fields], [float(old[k]) for k in fields], atol=1.e-9, rtol=0.)
    if archive:
        raise ValueError("Incomplete V3.17 replay")


def report(root):
    rows, seeds = stitch.comparisons(root)
    replay(rows)
    for row in rows:
        for name in ("overlap_weak", "overlap_median", "missing", "plan"):
            row.pop(name)
    write_table(root/"comparison.csv", rows)
    return rows, envelopes(root, seeds)


def run(output, source, parents, tracks, jobs):
    output.mkdir(parents=True, exist_ok=True)
    root = Path(tempfile.mkdtemp(prefix="half_v318_", dir=output.resolve()))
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
        if tracks is None:
            tracks = root
            settings = {"A": prev.two.read(ARCHIVE)["settings"]["A"]}
            prev.two.fb.save(root/"settings.json", settings)
            stitch.track(tasks[0], root, settings=settings, probe=True)
            list(pool.map(partial(acc.upstream, root=root), tasks))
            list(pool.map(partial(acc.downstream, root=root, settings=settings), tasks))
        estimate(root, tracks, tasks, pool)
        strengths(root, tasks, pool)
    plot(root, *report(root))
    return root


def check_strengths(task):
    """Full unpaired entrance spectrum. Change the assumed K1, never the observation."""
    data, beam, pc, target, state, bias = prev.load_case(task)
    _, _, split, _, seed = task
    sequence = order.ORDERS["interleaved"]
    obs = order.observe(data, sequence, split == "combined")
    actual = order.study.with_bias(state, bias)
    delta = np.sort(beam[5]/pc-1)
    results = {}
    for name, model, grid in (("command", state, order.study.GRID),
                              ("actual", actual, order.study.GRID+bias["QT02"])):
        coeff = order.scan.coefficients(model, grid, delta)
        params, fit = order.fit_order(order.ordered(coeff, sequence), obs, True)
        _, cov, _ = order.scan.unpack(params)
        ratio = (params[4]*params[6])**2/np.linalg.det(cov)
        forms = order.exit_forms(model, delta)
        pred = order.predict(forms, params, pc, target)
        results[name] = dict(pred=pred, valid=bool(fit.success and np.isfinite(ratio) and ratio >= 1.e-6))
    return split, seed, data["truth"], results


def strengths(root, tasks, pool):
    baseline = prev.baseline()
    rows = []
    for split, seed, truth, results in pool.map(check_strengths, tasks):
        old = baseline[seed, split, "interleaved_fit"]
        for name, item in results.items():
            _, _, _, decisions = envelope([item], prev.BASE["radii"]["interleaved_fit"])
            if name == "command":
                if decisions != old["decisions"]:
                    raise ValueError("Full spectrum replay failed")
                np.testing.assert_allclose(item["pred"], [float(old[f"pred_{i}"]) for i in range(len(truth))],
                                           rtol=0, atol=1.e-9)
            rows.append(dict(split=split, seed=seed, strengths=name, decisions=decisions,
                             **{f"pred_{i}": p for i, p in enumerate(item["pred"])},
                             **{f"truth_{i}": t for i, t in enumerate(truth)}))
    write_table(root/"strengths.csv", rows)


def plot(root, rows, bounds):
    from matplotlib.figure import Figure
    fig = Figure(figsize=(12, 7.8), layout="constrained")
    (trans, spread), (counts, errors) = fig.subplots(2, 2)
    blue, orange, green = "#255b93", "#c66120", "#008073"
    for ax, title in zip((trans, spread, counts, errors), (
            "A   Geometric transmission to ENY", "B   RMS spread bias, combined test",
            "C   QT06 decisions, combined test", "D   Full spectrum, same three-screen data")):
        ax.set_title(title, loc="left", pad=11, weight="bold")
        ax.grid(axis="y", alpha=.22)
        ax.set_axisbelow(True)
        ax.spines[["top", "right"]].set_visible(False)
    with (root/"efficiency.csv").open() as stream:
        bins = list(csv.DictReader(stream))
    for split, color in (("calibration", blue), ("test", orange), ("combined", green)):
        selected = [r for r in bins if r["split"] == split and -1.8 <= float(r["low_pct"]) < 0]
        trans.plot([float(r["low_pct"])+.05 for r in selected], [float(r["pct"]) for r in selected],
                   "o-", color=color, ms=4, label=split.capitalize())
    trans.axvline(-.8, color="#555555", ls="--")
    trans.set(xlabel="QT02 momentum offset (%)", ylabel="Particles retained (%)", xlim=(-1.8, 0))
    trans.legend(frameon=False, loc="lower right")
    data = {r["method"]: r for r in rows+bounds if r["split"] == "combined"
            and r["strategy"] == "interleaved" and r["repeat"] == 0}
    methods = ("observed", "core", "prior_only", "fixed", "scaled", "known_tail")
    labels = ("Image", "Core", "Prior", "Fixed", "Scaled", "Known tail")
    for i, key in enumerate(methods):
        val = data[key]["rms_bias_pct"]
        spread.bar(i, val, color=orange if val < -10 else blue, width=.58)
        spread.text(i, val-1 if val < -10 else val+1, f"{val:+.1f}", ha="center",
                    va="top" if val < -10 else "bottom")
    spread.axhline(0, color="#555555", lw=.8)
    spread.set(xticks=range(len(methods)), xticklabels=labels, ylabel="Median bias (%)", ylim=(-49, 9))
    keys = ("observed", "prior_only", "fixed", "scaled", "band", "grid_all")
    for k, field, label, color in ((-1, "confirmed", "Correct passes", green),
                                    (0, "false_pass", "False passes", orange),
                                    (1, "false_fail", "False rejections", blue)):
        counts.bar(np.arange(len(keys))+.24*k, [data[m][field] for m in keys], .23, color=color, label=label)
    counts.set(xticks=range(len(keys)), xticklabels=["Image", "Prior", "Fixed", "Scaled", "Band", "9 tails"],
               ylabel="Settings out of 336", ylim=(0, 40))
    counts.legend(frameon=False, ncol=3, fontsize=9, loc="upper center")
    with (root/"strengths.csv").open() as stream:
        records = list(csv.DictReader(stream))
    for k, name, label, color in ((-.17, "command", "Commanded K1", blue),
                                   (.17, "actual", "Simulated K1", green)):
        values = []
        for split in order.SPLITS[1:]:
            differences = [abs(float(r[f"pred_{i}"])-float(r[f"truth_{i}"])) for r in records
                           if r["split"] == split and r["strengths"] == name for i in range(7)]
            values.append(np.quantile(differences, .9))
        errors.bar(np.arange(len(values))+k, values, .33, color=color, label=label)
    errors.set(xticks=range(3), xticklabels=["Resampled", "Halo", "Combined"],
               ylabel="P90 |Bmag prediction − tracking|", ylim=(0, .024))
    errors.legend(frameon=False, ncol=2, loc="upper center")
    fig.suptitle("HALF   /   Finite ENY window     ·     Optics A, interleaved scan", weight="bold", size=15)
    fig.savefig(root/"comparison.png", dpi=140)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=Path(tempfile.gettempdir()))
    parser.add_argument("--source", type=Path, help="Reuse V3.12 scan records")
    parser.add_argument("--parents", type=Path, help="Reuse V3.11 upstream inputs")
    parser.add_argument("--tracks", type=Path, help="Reuse V3.17 trajectories and probe")
    parser.add_argument("--jobs", type=int, default=4)
    args = parser.parse_args()
    run(args.output, args.source, args.parents, args.tracks, args.jobs)
