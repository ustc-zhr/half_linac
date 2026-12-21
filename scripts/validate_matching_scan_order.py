#!/usr/bin/env python3
"""V3.12. Fixed-budget QT02 acquisition order and end-of-scan drift fits."""
import argparse
from concurrent.futures import ProcessPoolExecutor
import math
from pathlib import Path
import sys
import tempfile

import numpy as np
from scipy.optimize import least_squares

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from scripts import validate_matching_uncertainty as study

scan, prior, chain, two = study.scan, study.prior, study.chain, study.two
SEED = 312000
PER_GROUP = 16
SPLITS = (*study.SPLITS, "combined")
ORDERS = {
    "repeat": (0, 1, 2, 3, 4, 0, 1, 2, 3, 4),
    "paired": (0, 1, 2, 3, 4, 4, 3, 2, 1, 0),
    "interleaved": (0, 4, 1, 3, 2, 4, 0, 3, 1, 2),
    "reference": (2, 0, 4, 2, 1, 3, 2, 4, 0, 2),
}
SLOTS = len(ORDERS["repeat"])
SINGLE = tuple(range(len(study.GRID)))
SCREENS = scan.SCREENS


def tasks(source, root):
    cases = [(split, group) for split in SPLITS for group in prior.GROUPS for _ in range(PER_GROUP)]
    return [(source, root, split, group, SEED+i) for i, (split, group) in enumerate(cases)]


def profiles(split):
    if split == "test":
        return (False, True)
    return (split == "combined",)


def beam_for_split(base, pc, split, seed):
    return study.vary(base, pc, "stress" if split == "combined" else split, seed)


def trajectory(drift, seed, curved=False):
    """Linear change per slot as in V3.11, with an optional independent mid-scan excursion."""
    remaining = np.linspace(1., 0., SLOTS)
    path = remaining[:, None]*drift*(SLOTS-1)/(len(study.GRID)-1)
    if curved:
        bend = np.random.default_rng([seed, 2]).uniform(-1., 1., 3)*[.010, .002, .002]
        path += (4*remaining*(1-remaining))[:, None]*bend
    return path


def acquire(model, section, work, pc, sample, k, key, geoms):
    prior.v2.write_beam(work/"QT02.out", sample)
    point = work/key
    chain.track_segment(model, section, point, "QT02", SCREENS, k, pc)
    cen = chain.columns(point/"point.cen", ("ElementName", "Particles"))
    values = []
    for n in SCREENS:
        if cen["Particles"][cen["ElementName"].index(n)] != sample.shape[1]:
            raise ValueError("Particle loss during scan")
        x, rms, count = scan.camera(point/(n+".out"), geoms[n])
        values.append(dict(screen=n, image_x_mm=x, image_rms_mm=rms, fraction=count/sample.shape[1]))
    return values


def simulate(task):
    source, root, split, group, seed = task
    base, pc, target, state = study.parent(source, group)
    beam, bias, drift, info = beam_for_split(base, pc, split, seed)
    actual = study.with_bias(state, bias)
    context = chain.load_app_context("emit_measure", machine_id="half", control_backend="vm")
    geoms = {n: chain.resolve_element_image_geometry(context, n, "vm") for n in SCREENS}
    values, truth = {}, []
    with tempfile.TemporaryDirectory(dir=root) as temp:
        work = Path(temp)
        model = chain.isolated_model(work, line_name="ALL_ESA")
        model.assert_unchanged(two.read(prior.DATA.with_suffix(".json"))["model"])
        section = dict(actual, control=dict(actual["control"], matrix_output={}))
        for curved in profiles(split):
            path = trajectory(drift, seed, curved)
            for slot, step in enumerate(path):
                if curved and split == "test" and slot in (0, SLOTS-1):
                    continue
                sample = study.drifted(beam, step, 1.) if slot < SLOTS-1 else beam
                # Share identical (time, strength) observations across schedules.
                for index in sorted({order[slot] for order in ORDERS.values()}):
                    key = f"{int(curved and 0 < slot < SLOTS-1)}_{slot}_{index}"
                    k = study.GRID[index]+bias["QT02"]
                    values[key] = acquire(model, section, work, pc, sample, k, key, geoms)
        for j, offset in enumerate(study.OFFSETS):
            _, sig, _ = prior.track(model, scan.shift(actual, offset), work/f"end{j}", beam, pc)
            truth.append(prior.moments(sig[-1, :2, :2], pc, target, "x")["x_bmag"])
    record = dict(seed=seed, group=group, split=split, info={**info, **bias}, scans=values, truth=truth)
    two.fb.save(root/f"{seed}.json", record)
    print(split, group, seed, len(values), flush=True)


# The last five slots of the repeated scan also give a same-beam V3.11 baseline.
METHODS = [("single", SINGLE, False, "full")]
for label, sequence in ORDERS.items():
    METHODS.extend([(label, sequence, False, "full"),
                    (label+"_fit", sequence, True, "full"),
                    (label+"_limited", sequence, True, "binned")])


def observe(data, order, curved):
    rows = []
    for slot, index in enumerate(order, SLOTS-len(order)):
        use_bend = curved and 0 < slot < SLOTS-1
        frame = data["scans"][f"{int(use_bend)}_{slot}_{index}"]
        if tuple(r["screen"] for r in frame) != SCREENS:
            raise ValueError("Unexpected screen order")
        rows.extend(frame)
    values = scan.measurements(rows, "pixel")
    # Same additive and fractional errors at each time and screen for every arm.
    rng = np.random.default_rng([data["seed"], 1])
    errors = rng.normal(0., .001, (2, SLOTS*len(SCREENS)))[:, -len(values):]
    values[:, 0] += errors[0]
    values[:, 1] *= 1+errors[1]
    return values


def ordered(coeff, order):
    index = (np.array(order)[:, None]*len(SCREENS)+np.arange(len(SCREENS))).ravel()
    return tuple(a[index] for a in coeff)


def dynamic_projection(coeff, params, remaining):
    """Fit the final beam plus linear drift in x, x' and a common width scale."""
    means, forms = coeff
    scale = 1+params[9]*remaining
    local = np.tile(params[:7], (len(remaining), 1))
    local[:, :2] += remaining[:, None]*params[7:9]
    local[:, 2:] *= scale[:, None]
    center = (means*local).sum(axis=1)
    grad = (forms@local[:, :, None])[:, :, 0]
    rms = np.sqrt(np.maximum((local*grad).sum(axis=1), 1.e-24))
    jac = np.stack([means, grad/rms[:, None]], axis=1)
    change = np.empty((len(remaining), 2, 3))
    change[:, :, :2] = jac[:, :, :2]
    change[:, :, 2] = jac[:, :, 2:]@params[2:7]
    change *= remaining[:, None, None]
    jac[:, :, 2:] *= scale[:, None, None]
    return np.column_stack([center, rms]), np.concatenate([jac, change], axis=2)


def fit_order(coeff, values, dynamic, *, slots=SLOTS):
    initial, result = scan.fit(coeff, values)
    if not dynamic:
        return initial, result
    remaining = np.repeat(np.linspace(1., 0., slots), len(SCREENS))
    if len(values) != len(remaining):
        raise ValueError(f"Expected {slots} acquisition slots")

    def evaluate(p):
        prediction, jac = dynamic_projection(coeff, p, remaining)
        return (prediction-values).ravel(), jac.reshape(-1, 10)

    result = least_squares(lambda p: evaluate(p)[0], np.r_[initial, 0., 0., 0.],
                           jac=lambda p: evaluate(p)[1], method="lm",
                           ftol=1.e-10, xtol=1.e-10, gtol=1.e-10, max_nfev=800)
    return result.x[:7], result


def exit_forms(state, delta, weights=None):
    """Cache QT06 covariance as a quadratic form for each of seven fixed offsets."""
    if weights is None:
        z = (delta-delta.mean())/delta.std()
    else:
        weights, z = scan.spectrum_weights(delta, weights)
    forms = np.zeros((len(study.OFFSETS), 2, 2, 7, 7))
    for form, offset in zip(forms, study.OFFSETS):
        maps = dict(prior.chromatic_maps(scan.shift(state, offset), "x", delta))
        m = maps["QT06"].transpose(1, 0, 2)
        a = np.concatenate([m, m*z[None, :, None]], axis=2)
        a -= a.mean(axis=1, keepdims=True) if weights is None else (weights@a)[:, None, :]
        if weights is not None:
            scale = np.sqrt(weights*len(delta))[None, :, None]
            a *= scale
            m = m*scale
        for i in range(2):
            for j in range(2):
                # Spread of slice centroids plus the two columns of the slice Cholesky factor.
                block = form[i, j]
                block[:4, :4] = a[i].T@a[j]/len(delta)
                block[4:6, 4:6] = m[i].T@m[j]/len(delta)
                block[6, 6] = block[5, 5]
    return forms


def predict(forms, params, pc, target):
    covs = np.einsum("a,kijab,b->kij", params, forms, params)*1.e-6
    return [prior.moments(cov, pc, target, "x")["x_bmag"] for cov in covs]


def estimate(task):
    source, root, split, group, seed = task
    data = two.read(root/f"{seed}.json")
    base, pc, target, state = study.parent(source, group)
    beam, bias, _, info = beam_for_split(base, pc, split, seed)
    if (data["split"], data["group"], data["seed"], data["info"]) != (split, group, seed, {**info, **bias}):
        raise ValueError("Input changed since tracking")
    # No actual magnet errors, transverse coordinates, drift or truth enter the fit.
    cache = {}
    for mode in ("full", "binned"):
        delta = scan.spectrum(np.sort(beam[5]/pc-1), mode)
        cache[mode] = scan.coefficients(state, study.GRID, delta), exit_forms(state, delta)
    records = []
    for curved in profiles(split):
        observations = {seq: observe(data, seq, curved) for seq in (SINGLE, *ORDERS.values())}
        estimates = []
        for method, order, dynamic, mode in METHODS:
            coeff, forms = cache[mode]
            params, fit = fit_order(ordered(coeff, order), observations[order], dynamic)
            _, cov, _ = scan.unpack(params)
            ratio = (params[4]*params[6])**2/np.linalg.det(cov)
            if not np.isfinite(ratio):
                raise ValueError("Invalid fitted beam")
            estimates.append(dict(method=method, ratio=float(ratio), success=bool(fit.success),
                                  fit_um=float(np.sqrt(np.mean(fit.fun**2))*1000),
                                  predicted=predict(forms, params, pc, target)))
        records.append(dict(split="curved" if split == "test" and curved else split, group=group, seed=seed,
                            estimates=estimates, truth=data["truth"]))
    return records


def summarize(records, radii):
    decisions = study.classify(records, radii)
    result = {}
    for name in radii:
        selected = [r for r in decisions if r["method"] == name]
        stats = study.summarize(selected)
        stats["median_error"] = float(np.median([abs(r["predicted"]-r["truth"]) for r in selected]))
        stats["median_fit_um"] = float(np.median([r["fit_um"] for r in selected]))
        result[name] = stats
    return result, decisions


def export(root, sampled, decisions):
    # One row per beam/strategy. Labels are in increasing QT06 offset order.
    sources, fits = [], []
    for r in sampled:
        data = two.read(root/f"{r['seed']}.json")
        sources.append(dict(seed=r["seed"], split=r["split"], group=r["group"], **data["info"],
                            tracks=len(data["scans"])+len(study.OFFSETS),
                            min_fraction=min(f["fraction"] for frames in data["scans"].values() for f in frames),
                            **{f"truth_{i}": x for i, x in enumerate(r["truth"])}))
    labels = {"pass": "P", "fail": "F", "review": "R"}
    size = len(study.OFFSETS)
    for start in range(0, len(decisions), size):
        block = decisions[start:start+size]
        first = block[0]
        if tuple(r["offset"] for r in block) != study.OFFSETS:
            raise ValueError("Incomplete QT06 sweep")
        fits.append(dict(**{k: first[k] for k in ("seed", "split", "group", "method", "quality", "ratio", "fit_um")},
                         **{f"pred_{i}": r["predicted"] for i, r in enumerate(block)},
                         decisions="".join(labels[r["decision"]] for r in block)))
    prior.env.write_table(root/"inputs.csv", sources)
    prior.env.write_table(root/"comparison.csv", fits)
    return sum(r["tracks"] for r in sources)


def calibration_sensitivity(sets, repeats=1000):
    """Resample whole calibration beams within each optics family. Keep predictions fixed."""
    rng = np.random.default_rng(312)
    groups = prior.GROUPS
    draw = rng.integers(0, PER_GROUP, (repeats, len(groups), PER_GROUP))
    draw += (np.arange(len(groups))*PER_GROUP)[None, :, None]
    draw = draw.reshape(repeats, -1)
    rank = math.ceil((draw.shape[1]+1)*study.LEVEL)
    output = {}
    for i, (name, _, dynamic, mode) in enumerate(METHODS):
        if not dynamic or mode != "full":
            continue
        scores = []
        for group in groups:
            family = [r for r in sets["calibration"] if r["group"] == group]
            if len(family) != PER_GROUP:
                raise ValueError("Unbalanced calibration set")
            scores.extend(study.score(r["truth"], r["estimates"][i]["predicted"]) for r in family)
        radii = np.sort(np.array(scores)[draw], axis=1)[:, rank-1]
        result = dict(q05_q95=np.quantile(radii, [.05, .95]).tolist())
        for split, records in sets.items():
            if split == "calibration":
                continue
            fits = [r["estimates"][i] for r in records]
            valid = np.array([f["success"] and f["ratio"] >= 1.e-6 for f in fits])
            z = np.array([[study.distance(x) for x in f["predicted"]] for f in fits])
            accepted = (1+(z+radii[:, None, None])**2 <= study.LIMIT) & valid[None, :, None]
            outside = np.array([r["truth"] for r in records]) > study.LIMIT
            result[split] = dict(with_false_pass=int((accepted & outside).any(axis=(1, 2)).sum()),
                                 pass_p05_p95=np.quantile(accepted.sum(axis=(1, 2)), [.05, .95]).tolist())
        output[name] = result
    return dict(seed=312, repeats=repeats, methods=output)


def analyze(source, root, pool):
    groups = list(pool.map(estimate, tasks(source, root)))
    original = [g[0] for g in groups]
    if len({r["seed"] for r in original}) != len(original):
        raise ValueError("Repeated beam across splits")
    sets = {s: [r for r in original if r["split"] == s] for s in SPLITS}
    sets["curved"] = [g[1] for g in groups if len(g) == 2]
    if [r["seed"] for r in sets["test"]] != [r["seed"] for r in sets["curved"]]:
        raise ValueError("Bend test must reuse exactly the test beams")
    radii = study.calibrate(sets["calibration"], methods=METHODS)
    # Separate order effects from differences in the estimated interval widths.
    common = {name: radii["repeat"] for name in radii if not name.endswith("_limited")}
    common.update({name: q for name, q in radii.items() if name not in common})
    stats, fixed, decisions = {}, {}, []
    for split, records in sets.items():
        stats[split], rows = summarize(records, radii)
        decisions.extend(rows)
        if split != "calibration":
            summary, _ = summarize(records, common)
            fixed[split] = {k: s["decision"] for k, s in summary.items() if not k.endswith("_limited")}
    count = export(root, original, decisions)
    meta = dict(level=study.LEVEL, limit=study.LIMIT, offsets=study.OFFSETS, grid=study.GRID.tolist(),
                methods=METHODS, tracks=count, model=two.read(prior.DATA.with_suffix(".json"))["model"],
                reference=two.study.digest(prior.DATA.with_suffix(".csv")), radii=radii,
                stats=stats, fixed_repeat_radius=fixed, calibration_sensitivity=calibration_sensitivity(sets))
    two.fb.save(root/"report.json", meta)
    return meta


def plot(root, meta):
    from matplotlib.figure import Figure

    fig = Figure(figsize=(12, 8), layout="constrained")
    (schedule, reviews), (passes, errors) = fig.subplots(2, 2)
    labels = ("Repeat", "Forward / reverse", "Interleaved", "Reference")
    names = list(ORDERS)
    for ax, title in zip(fig.axes, ("A    QT02 strength index by acquisition slot",
                                    "B    Reviews out of 336  /  linear drift",
                                    "C    Correctly accepted  /  with drift fit",
                                    "D    False passes  /  with drift fit")):
        ax.set_title(title, loc="left", weight="bold", fontsize=12, pad=12)
        ax.spines[:].set_visible(False)
        ax.set_yticks(range(4), labels)
        ax.tick_params(length=0, pad=6)
    index = np.array(list(ORDERS.values()))+1
    schedule.imshow(index, cmap="Blues", vmin=0, vmax=6, aspect="auto")
    schedule.set_xticks(range(SLOTS), range(1, SLOTS+1))
    for (i, j), k in np.ndenumerate(index):
        schedule.text(j, i, str(k), color="white" if k > 3 else "#21384f", ha="center", va="center")
    stats = meta["stats"]
    for i, (key, label, color) in enumerate((("", "Static", "#7891a6"), ("_fit", "Linear drift fit", "#027b68"))):
        nums = [stats["test"][n+key]["decision"]["review"] for n in names]
        bars = reviews.barh(np.arange(4)+(i-.5)*.32, nums, height=.29, color=color, label=label)
        reviews.bar_label(bars, padding=4)
    reviews.invert_yaxis()
    reviews.set(xlim=(0, 260), xticks=[])
    reviews.legend(frameon=False, loc="upper center", ncol=2, bbox_to_anchor=(.5, .035), fontsize=9)
    splits = ("test", "curved", "stress", "combined")
    columns = ("Linear", "Curved", "Halo", "Halo + curve")
    for ax, cmap in ((passes, "Greens"), (errors, "Oranges")):
        z = np.zeros((len(names), len(splits)), dtype=int)
        for (i, j), _ in np.ndenumerate(z):
            row = stats[splits[j]][names[i]+"_fit"]["decision"]
            z[i, j] = row["false_pass"] if ax is errors else row["passed"]-row["false_pass"]
        peak = max(z.max(), 1)
        ax.imshow(z, cmap=cmap, vmin=0, vmax=peak*1.08, aspect="auto")
        ax.set_xticks(range(4), columns, fontsize=9)
        for (i, j), val in np.ndenumerate(z):
            ax.text(j, i, str(val), color="white" if val > .65*peak else "#21384f",
                    ha="center", va="center", fontsize=12, weight="bold")
    fig.suptitle("HALF   /   QT02 scan order and QT06 end-of-scan predictions", weight="bold", size=16)
    fig.savefig(root/"comparison.png", dpi=145)


def run(output, source, jobs):
    output.mkdir(parents=True, exist_ok=True)
    root = Path(tempfile.mkdtemp(prefix="half_v312_", dir=output.resolve()))
    print("Output", root, flush=True)
    with ProcessPoolExecutor(max_workers=jobs) as pool:
        if source is None:
            source = root
            study.prepare(root, pool)
        list(pool.map(simulate, tasks(source, root)))
        meta = analyze(source, root, pool)
    plot(root, meta)
    return root


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=Path(tempfile.gettempdir()))
    parser.add_argument("--source", type=Path, help="Reuse the three nominal inputs from a standalone V3.11 run")
    parser.add_argument("--jobs", type=int, default=4)
    args = parser.parse_args()
    run(args.output, args.source, args.jobs)
