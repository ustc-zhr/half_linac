#!/usr/bin/env python3
"""V3.20. Paired offline QT02 frame budgets, K1 errors and QT06 decision limits."""
import argparse
from concurrent.futures import ProcessPoolExecutor
import csv
from functools import partial
import math
from pathlib import Path
import sys
import tempfile

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from scripts import validate_matching_attribution as prior

order, study, scan, chain = prior.order, prior.study, prior.scan, prior.chain
BASE = "5x2x2"
SPLITS = ("combined", "holdout", "fresh")
LIMITS = (1.01, 1.02, 1.03)
REPEATS = 8
GRID5 = study.GRID
GRID10 = np.linspace(GRID5[0], GRID5[-1], 10)
GRID = np.unique(np.r_[GRID5, GRID10])


def schedules():
    """Keys denote unique strengths, passes, frames per visit."""
    plans = {}
    for grid, passes in ((GRID5, (1, 2, 4)), (GRID10, (1, 2))):
        lo = np.arange(len(grid))
        zigzag = np.column_stack([lo, lo[::-1]]).ravel()[:len(grid)]
        first = np.searchsorted(GRID, grid[zigzag])
        other = np.searchsorted(GRID, grid[len(grid)-1-zigzag])
        for count in passes:
            visits = np.concatenate([first if i % 2 == 0 else other for i in range(count)])
            frames = 20//len(visits)
            plans[f"{len(grid)}x{count}x{frames}"] = visits, frames
    return plans


PLANS = schedules()


def jobs(parents):
    source = [t for t in prior.jobs(parents, None) if t[2] in SPLITS]
    return source+[(parents, None, "fresh", t[3], 320000+i)
                   for i, t in enumerate(source) if t[2] == "combined"]


def inputs(task):
    parents, _, split, group, seed = task
    return prior.inputs((parents, None, "combined", group, seed))


def trajectory(drift, seed, size):
    """Identical endpoints and mid-scan excursion at all visit counts."""
    remaining = np.linspace(1., 0., size)
    linear = remaining[:, None]*drift*(order.SLOTS-1)/(len(GRID5)-1)
    bend = np.random.default_rng([seed, 2]).uniform(-1., 1., 3)*[.010, .002, .002]
    return linear+(4*remaining*(1-remaining))[:, None]*bend


def track(task, root, reference):
    split, seed = task[2], task[-1]
    beam, pc, target, state, bias, drift = inputs(task)
    actual = study.with_bias(state, bias)
    section = dict(actual, control=dict(actual["control"], matrix_output={}))
    context = chain.load_app_context("emit_measure", machine_id="half", control_backend="vm")
    geoms = {n: chain.resolve_element_image_geometry(context, n, "vm") for n in order.SCREENS}
    steps = {len(seq): trajectory(drift, seed, len(seq)) for seq, _ in PLANS.values()}
    readings = {}
    with tempfile.TemporaryDirectory(dir=root) as tmp:
        work = Path(tmp)
        model = chain.isolated_model(work, line_name="ALL_ESA")
        model.assert_unchanged(prior.prev.BASE["model"])
        for index, k in enumerate(GRID):
            keys = sorted({(len(seq), i) for seq, _ in PLANS.values() for i in np.flatnonzero(seq == index)})
            # Group snapshots by strength in the static, charge-independent section.
            samples = [study.drifted(beam, steps[n][i], 1.) if i < n-1 else beam for n, i in keys]
            prior.prior.v2.write_beam(work/"QT02.out", np.hstack(samples))
            point = work/str(index)
            chain.track_segment(model, section, point, "QT02", order.SCREENS, k+bias["QT02"], pc)
            for name, geom in geoms.items():
                xy = prior.window.acc.coordinates(point/(name+".out"), len(keys)*beam.shape[1])
                for key, block in zip(keys, np.split(xy, len(keys), axis=1), strict=True):
                    readings[index, key, name] = prior.screen_values(block, geom)[2:]
        if split == "fresh" or reference is None:
            truth = []
            for j, offset in enumerate(study.OFFSETS):
                _, sig, _ = prior.prior.track(model, scan.shift(actual, offset), work/f"end{j}", beam, pc)
                truth.append(prior.prior.moments(sig[-1, :2, :2], pc, target, "x")["x_bmag"])
        else:
            with np.load(reference/f"scans_{seed}.npz") as ref:
                truth = ref["truth"]
    arrays = {label: np.array([readings[index, (len(seq), i), n]
                               for i, index in enumerate(seq) for n in order.SCREENS])
              for label, (seq, _) in PLANS.items()}
    if split != "fresh" and reference is not None:
        with np.load(reference/f"scans_{seed}.npz") as ref:
            np.testing.assert_allclose(arrays[BASE][:, :2], ref["curved"][:, 2:4], atol=1.e-11, rtol=0.)
    np.savez(root/f"scan_{seed}.npz", **arrays, truth=truth, seed=seed)
    print("tracked", split, seed, flush=True)


def draws(seed, trial):
    """Pair the 20 chronological draws and preserve the V3.19 first frame at each visit."""
    rng = np.random.default_rng([seed, 320, trial])
    samples = rng.standard_normal((10, 8, len(order.SCREENS), 2))
    old = np.random.default_rng([seed, 1] if trial == 0 else [seed, 319, trial])
    samples[:, 0] = old.standard_normal((2, 10*len(order.SCREENS))).T.reshape(10, -1, 2)
    return samples


def averaged_noise(samples, visits, frames, rho):
    if not 0 <= rho < 1 or frames < 1:
        raise ValueError("Invalid readout parameters")
    if visits == 10:
        blocks = samples[:, :frames]
    elif visits*frames == 20:
        blocks = samples[:, :2].reshape(visits, frames, len(order.SCREENS), 2)
    else:
        raise ValueError("Unexpected frame budget")
    if blocks.shape[1] != frames:
        raise ValueError("Insufficient frames")
    # An equicorrelated block within each visit. Different visits remain independent.
    mixing = np.linalg.cholesky((1-rho)*np.eye(frames)+rho)
    avg = np.einsum("f,vfsc->vsc", mixing.mean(axis=0), blocks)
    return .001*avg.reshape(-1, 2)


def measurements(images, seed):
    for trial in range(REPEATS):
        samples = draws(seed, trial)
        for label, (seq, n) in PLANS.items():
            for frames in ((1, 2, 4, 8) if label == BASE else (n,)):
                for rho in ((0., .5) if frames > 1 else (0.,)):
                    err = averaged_noise(samples, len(seq), frames, rho)
                    values = images[label][:, :2].copy()
                    values[:, 0] += err[:, 0]
                    values[:, 1] *= 1+err[:, 1]
                    yield (label, frames, rho, trial), values


def fit(coeff, values, forms, pc, target):
    p, result = order.fit_order(coeff, values, True, slots=len(values)//len(order.SCREENS))
    _, cov, _ = scan.unpack(p)
    ratio = (p[4]*p[6])**2/np.linalg.det(cov)
    valid = bool(result.success and np.isfinite(ratio) and ratio >= 1.e-6)
    return [valid, *order.predict(forms, p, pc, target)]


def analyze(task, root, observations):
    seed = task[-1]
    beam, pc, target, state, bias, _ = inputs(task)
    delta = np.sort(beam[5]/pc-1)
    with np.load(observations/f"scan_{seed}.npz") as raw:
        if raw["seed"] != seed:
            raise ValueError("Wrong scan seed")
        data = dict(raw)
    readings = dict(measurements(data, seed))
    rows = []
    for source, fraction in (("command", 0.), ("half", .5), ("actual", 1.)):
        corrected = {k: fraction*v for k, v in bias.items()}
        model = study.with_bias(state, corrected)
        coeff = scan.coefficients(model, GRID+corrected["QT02"], delta)
        plans = {key: order.ordered(coeff, seq) for key, (seq, _) in PLANS.items()}
        forms = order.exit_forms(model, delta)
        for (name, frames, rho, trial), values in readings.items():
            result = fit(plans[name], values, forms, pc, target)
            rows.append([source, name, frames, rho, trial, *result])
    minimum = min(float(data[name][:, 2].min()) for name in PLANS)
    prior.prev.two.fb.save(root/f"fits_{seed}.json", dict(seed=seed, split=task[2], truth=data["truth"].tolist(),
                                                        minimum=minimum, fits=rows))
    print("fit", seed, flush=True)


def replay(records):
    """Require the single-frame arm to reproduce the previous interleaved study."""
    path = prior.prev.ASSETS/"half_matching_attribution_predictions.csv"
    sources = {s+"_drift_pixel_noise": s for s in ("command", "actual")}
    with path.open() as stream:
        reference = {(int(r["seed"]), sources[r["method"]]): r for r in csv.DictReader(stream)
                     if r["split"] in SPLITS[:2] and r["method"] in sources}
    for r in records:
        if r["split"] == "fresh":
            continue
        for source, name, frames, rho, trial, valid, *pred in r["fits"]:
            if (name, frames, rho, trial) != (BASE, 1, 0., 0) or source == "half":
                continue
            old = reference.pop((r["seed"], source))
            if bool(int(old["valid"])) != valid or old["split"] != r["split"]:
                raise ValueError("Different baseline fit or input")
            for field, values in (("truth", r["truth"]), ("pred", pred)):
                np.testing.assert_allclose(values, [float(old[f"{field}_{i}"]) for i in range(len(study.OFFSETS))],
                                           atol=1.e-9, rtol=0.)
    if reference:
        raise ValueError("Incomplete baseline replay")


def decisions(truth, pred, valid, limit, q=prior.Q):
    """Apply the same V3.12 radius to each goal, for each noise repeat separately."""
    if pred.shape != (REPEATS, len(truth), len(study.OFFSETS)) or valid.shape != pred.shape[:2]:
        raise ValueError("Incomplete QT06 sweep")
    if (not np.isfinite(pred).all() or not np.isfinite(truth).all()
            or not np.isfinite([q, limit]).all() or q < 0 or limit < 1):
        raise ValueError("Invalid decision data")
    z = np.sqrt(np.maximum(pred-1., 0.))
    passed = (1+(z+q)**2 <= limit) & valid[:, :, None]
    failed = (1+np.maximum(z-q, 0.)**2 > limit) & valid[:, :, None]
    goal = truth <= limit
    counts = dict(confirmed=passed & goal, false_pass=passed & ~goal, false_fail=failed & goal,
                  review=~(passed | failed), above_strict=passed & goal & (truth > LIMITS[0]))
    row = dict(limit=limit, q=q, true_pass=int(goal.sum()), settings=truth.size,
               stable_pass=int((passed.all(axis=0) & goal).sum()),
               ever_false_pass=int((passed.any(axis=0) & ~goal).sum()),
               ever_false_fail=int((failed.any(axis=0) & goal).sum()))
    for key, mask in counts.items():
        totals = mask.sum(axis=(1, 2))
        row[key] = float(np.mean(totals))
        row[key+"_max"] = int(max(totals))
    return row


def stress_radius(truth, pred):
    """One worst error per development beam, across seven offsets and all repeats."""
    distances = np.sqrt(np.maximum(pred-1., 0.))
    target = np.sqrt(np.maximum(truth-1., 0.))
    scores = np.max(abs(distances-target), axis=(0, 2))
    rank = math.ceil((len(scores)+1)*.90)
    if rank > len(scores) or not np.isfinite(scores).all():
        raise ValueError("Invalid development panel")
    return max(prior.Q, float(np.sort(scores)[rank-1]))


def paired_change(truth, baseline, candidate):
    """Resample entire beams within each parent, pairing both plans and all repeats."""
    blocks = order.PER_GROUP
    groups = len(truth)//blocks
    if groups*blocks != len(truth):
        raise ValueError("Incomplete parent group")
    rng = np.random.default_rng(320)
    errors = np.stack([np.abs(pred-truth) for pred in (baseline, candidate)])
    changes = []
    for _ in range(20):
        indices = rng.integers(blocks, size=(50, groups, blocks))
        indices += np.arange(groups)[None, :, None]*blocks
        samples = errors[:, :, indices.reshape(50, -1), :]
        scores = np.median(np.quantile(samples, .9, axis=(3, 4)), axis=1)
        changes.extend(scores[1]-scores[0])
    return np.percentile(changes, [2.5, 97.5])


def summarize(records, radii):
    if len(records) != 48 or len({r["seed"] for r in records}) != 48 or len({r["split"] for r in records}) != 1:
        raise ValueError("Expected one panel of 48 distinct beams")
    truth = np.array([r["truth"] for r in records])
    fits = {}
    for i, r in enumerate(records):
        for source, label, frames, rho, t, ok, *pred in r["fits"]:
            for corr in ((0., .5) if frames == 1 else (rho,)):
                key = source, label, frames, corr
                if key not in fits:
                    fits[key] = (np.full((REPEATS, *truth.shape), np.nan), np.zeros((REPEATS, len(truth)), bool))
                values, valid = fits[key]
                if not 0 <= t < REPEATS or not np.isnan(values[t, i]).all():
                    raise ValueError("Duplicate or invalid trial")
                values[t, i], valid[t, i] = pred, ok
    if len(fits) != 3*2*(len(PLANS)+3):
        raise ValueError("Missing frame allocation or K1 source")
    summary, votes = [], []
    for (source, label, frames, rho), (pred, valid) in fits.items():
        key = source, label, frames, rho
        order_idx = PLANS[label][0]
        k = GRID[order_idx]
        params = dict(split=records[0]["split"], source=source, strengths=len(np.unique(k)),
                      visits=len(k), frames=frames, total_frames=len(k)*frames, rho=rho)
        p90 = np.quantile(np.abs(pred-truth), .9, axis=(1, 2))
        lower, upper = None, None
        if source == "command" and rho == 0. and params["total_frames"] == 20:
            baseline = fits[source, BASE, 2, rho][0]
            lower, upper = paired_change(truth, baseline, pred) if label != BASE else (0., 0.)
        summary.append(dict(**params, median_p90=np.median(p90), min_p90=min(p90), max_p90=max(p90),
                            change_low=lower, change_high=upper,
                            mean_invalid=np.mean((~valid).sum(axis=1)), step_sum=np.abs(np.diff(k)).sum(),
                            width_noise_pct=.1*np.sqrt(rho+(1-rho)/frames)))
        if records[0]["split"] == "combined":
            radii[key] = stress_radius(truth, pred)
        for limit in LIMITS:
            votes.append(dict(**params, rule="fixed", **decisions(truth, pred, valid, limit)))
            if records[0]["split"] != "combined":
                votes.append(dict(**params, rule="stress", **decisions(truth, pred, valid, limit, radii[key])))
    return summary, votes


def report(root):
    records = []
    for _, _, split, _, seed in jobs(None):
        r = prior.prev.two.read(root/f"fits_{seed}.json")
        if (r["seed"], r["split"]) != (seed, split):
            raise ValueError("Incompatible seed or split")
        records.append(r)
    replay(records)
    summary, votes, radii = [], [], {}
    for split in SPLITS:
        rows, decisions_by_goal = summarize([r for r in records if r["split"] == split], radii)
        summary.extend(rows)
        votes.extend(decisions_by_goal)
    prior.window.write_table(root/"comparison.csv", summary)
    prior.window.write_table(root/"decisions.csv", votes)
    schedules_meta = {k: dict(visits=GRID[seq].tolist(), frames=n) for k, (seq, n) in PLANS.items()}
    meta = dict(schedules=schedules_meta, offsets=study.OFFSETS, limits=LIMITS, radius=prior.Q,
                model=prior.prev.BASE["model"], repeats=REPEATS,
                seeds={s: [r["seed"] for r in records if r["split"] == s] for s in SPLITS},
                min_fraction=min(r["minimum"] for r in records),
                baseline=prior.prev.two.study.digest(prior.prev.ASSETS/"half_matching_attribution_predictions.csv"))
    prior.prev.two.fb.save(root/"report.json", meta)
    return summary, votes


def plot(root, summary, votes):
    from matplotlib.figure import Figure
    fig = Figure(figsize=(12, 8), layout="constrained")
    (plans, precision), (noise, goals) = fig.subplots(2, 2)
    blue, green, orange = "#255e96", "#008378", "#c26222"
    for ax, title in zip((plans, precision, noise, goals), (
            "A   Same budget, 20 frames per screen", "B   K1 correction, fresh sample",
            "C   Repeated frames, 5 strengths in 2 passes", "D   Thresholds, 10 strengths in 1 pass")):
        ax.set_title(title, loc="left", pad=12, weight="bold")
        ax.grid(axis="y", alpha=.22)
        ax.set_axisbelow(True)
        ax.spines[["top", "right"]].set_visible(False)
    x = np.arange(len(PLANS))
    labels = [k.replace("x", "×") for k in PLANS]

    def errors(split, source, rho):
        return {(r["strengths"], r["visits"], r["frames"]): r["median_p90"] for r in summary
                if (r["split"], r["source"], r["rho"]) == (split, source, rho)}

    keys = [(len(np.unique(seq)), len(seq), frames) for seq, frames in PLANS.values()]
    for i, (split, label, color) in enumerate(zip(SPLITS, ("Original", "V3.19", "Fresh"), (blue, orange, green))):
        values = errors(split, "command", 0.)
        plans.bar(x+(i-1)*.25, [values[k] for k in keys], .24, label=label, color=color)
    for source, label, color in (("command", "Command", blue), ("half", "Half corrected", orange),
                                 ("actual", "Actual", green)):
        values = errors("fresh", source, 0.)
        precision.plot(x, [values[k] for k in keys], "o-", label=label, color=color)
    for ax in (plans, precision):
        ax.set(xticks=x, xticklabels=labels, ylabel="P90 absolute Bmag error", ylim=(0, .03))
        ax.legend(frameon=False, ncol=3, fontsize=9, loc="upper center")
    for source, name, color in (("command", "Command", blue), ("actual", "Actual", green)):
        for rho, style in ((0., "o-"), (.5, "s--")):
            values = errors("fresh", source, rho)
            noise.plot([1, 2, 4, 8], [values[5, 10, n] for n in (1, 2, 4, 8)], style,
                       label=f"{name}, ρ={rho:g}", color=color)
    noise.set(xticks=[1, 2, 4, 8], xlabel="Frames per visit", ylabel="P90 absolute Bmag error", ylim=(0, .027))
    noise.legend(frameon=False, fontsize=9, ncol=2, loc="upper center")
    chosen = [r for r in votes if r["split"] == "fresh" and r["source"] == "command" and
              r["strengths"] == 10 and r["visits"] == 10 and r["rho"] == 0 and r["rule"] == "fixed"]
    strict = np.array([r["confirmed"]-r["above_strict"] for r in chosen])
    extra = [r["above_strict"] for r in chosen]
    x = np.arange(len(chosen))
    goals.bar(x, strict, .53, color=green, label="True Bmag ≤ 1.01")
    goals.bar(x, extra, .53, bottom=strict, color=orange, label="Above 1.01, within new limit")
    goals.set(xticks=x, xticklabels=[r["limit"] for r in chosen], xlabel="Decision threshold",
              ylabel="Mean correct passes out of 336", ylim=(0, 1.35*max(strict+extra)))
    goals.legend(loc="upper left", frameon=False, fontsize=9)
    fig.suptitle("HALF   /   QT02 scan budget     ·     Strengths × passes × frames per visit",
                 weight="bold", size=15)
    fig.savefig(root/"comparison.png", dpi=140)


def run(output, parents, reference, observations, workers):
    output.mkdir(parents=True, exist_ok=True)
    root = Path(tempfile.mkdtemp(prefix="half_v320_", dir=output.resolve()))
    print("Output", root, flush=True)
    with ProcessPoolExecutor(max_workers=workers) as pool:
        if parents is None:
            parents = root
            study.prepare(root, pool)
        tasks = jobs(parents)
        if observations is None:
            list(pool.map(partial(track, root=root, reference=reference), tasks))
        list(pool.map(partial(analyze, root=root, observations=observations or root), tasks))
    plot(root, *report(root))
    return root


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=Path(tempfile.gettempdir()))
    parser.add_argument("--parents", type=Path, help="Reuse upstream inputs from V3.11")
    parser.add_argument("--reference", type=Path, help="Reuse V3.19 QT06 truth and verify matching frames")
    parser.add_argument("--observations", type=Path, help="Reuse all V3.20 trajectories")
    parser.add_argument("--jobs", type=int, default=4)
    args = parser.parse_args()
    run(args.output, args.parents, args.reference, args.observations, args.jobs)
