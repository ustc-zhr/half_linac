#!/usr/bin/env python3
"""V3.11. Offline, beam-level calibration of QT06 horizontal mismatch intervals."""
import argparse
from concurrent.futures import ProcessPoolExecutor
import math
from pathlib import Path
import sys
import tempfile

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from scripts import validate_matching_multiscreen as scan

prior, chain, two = scan.prior, scan.chain, scan.two
PARENT = "nominal_clean"
SPLITS = ("calibration", "test", "stress")
PER_GROUP = 12
GRID = scan.GRID[np.array(scan.WINDOWS["five"])-1]
OFFSETS = tuple(sorted((0., *scan.OFFSETS)))
LIMIT = prior.env.LIMIT
LEVEL = .90
SEED = 311000


def cases():
    for split in SPLITS:
        for group in prior.GROUPS:
            for _ in range(PER_GROUP):
                yield split, group


def tasks(source, root):
    return [(source, root, split, group, SEED+i) for i, (split, group) in enumerate(cases())]


def parent(source, group):
    folder = prior.group_source(source, source/"stages", group)/PARENT
    return prior.source_data(folder, prior.inputs(group)[PARENT])[:4]


def prepare(root, pool):
    base, *_ = prior.env.prepare(root, None)
    stages = root/"stages"
    stages.mkdir()
    case = next(c for c in prior.study.scenarios() if c["name"] == PARENT)
    prior.study.freeze_variant((base, stages, "nominal", prior.v2.load_beam(base/"input.sdds")))
    jobs = []
    for group in prior.GROUPS:
        data = prior.group_source(root, stages, group)
        data.mkdir(exist_ok=True)
        jobs.append((stages, data, case, group))
    list(pool.map(prior.rebuild, jobs))


def synthetic(beam, pc, rng):
    """New horizontal and momentum samples with a halo and exponential low-energy tail."""
    n = beam.shape[1]
    original = beam[5]/pc-1
    z = (original-original.mean())/original.std()
    u = beam[:2]-beam[:2].mean(axis=1, keepdims=True)
    b = u@z/n
    within = np.cov(u, bias=True)-np.outer(b, b)
    tail = rng.random(n) < .04
    delta = rng.normal(0., .0009, n)-tail*rng.exponential(.006, n)
    delta = (delta-delta.mean())/delta.std()
    halo = np.where(rng.random(n) < .05, 2.5, 1.)
    residual = rng.normal(size=(2, n))*halo/np.sqrt(.95+.05*2.5**2)
    result = beam.copy()
    result[5] = pc*(1+original.std()*delta)
    result[:2] = (beam[:2].mean(axis=1, keepdims=True)+np.outer(b, delta)
                  + np.linalg.cholesky(within)@residual)
    return result


def vary(beam, pc, split, seed):
    rng = np.random.default_rng(seed)
    if split == "stress":
        sample = synthetic(beam, pc, rng)
    else:
        sample = beam[:, rng.integers(beam.shape[1], size=beam.shape[1])]
    # Vary the waist and shear around the fitted orbit without rescaling the emittance.
    x, xp = sample[:2]
    dx, dxp = rng.uniform(-1., 1., 2)*[.18, .025]
    scale = rng.uniform(.97, 1.03)
    shear = rng.uniform(-.002, .002)
    slope = np.cov(x, xp, bias=True)[0, 1]/x.var()
    x0, xp0 = x.mean(), xp.mean()
    residual = xp-xp0-slope*(x-x0)
    x[:] = x0+dx*.001+scale*(x-x0)
    xp[:] = xp0+dxp*.001+(slope+shear)*(x-x.mean())+residual/scale
    tail = rng.uniform(.8, 1.2)
    delta = sample[5]/pc-1
    delta += (tail-1)*np.minimum(delta+.004, 0.)
    sample[5] = pc*(1+delta-delta.mean())
    bias = rng.uniform(-.002, .002, len(prior.NAMES))
    drift = rng.uniform(-1., 1., 3)*[.010, .002, .002]
    info = dict(dx_mm=dx, dxp_mrad=dxp, scale=scale, shear=shear, tail=tail,
                drift_mm=drift[0], drift_mrad=drift[1], drift_size=drift[2],
                sigma_delta=delta.std(), low_fraction=float((sample[5]/pc-1 < -.008).mean()))
    return sample, dict(zip(prior.NAMES, bias)), drift, info


def with_bias(state, bias):
    lattice = dict(state["lattice"])
    for n, diff in bias.items():
        lattice[n] = dict(lattice[n], K1=float(lattice[n]["K1"])+diff)
    return dict(state, lattice=lattice)


def drifted(beam, drift, remaining):
    result = beam.copy()
    u = result[:2]
    mu = u.mean(axis=1, keepdims=True)
    u[:] = mu+(1+remaining*drift[2])*(u-mu)+remaining*drift[:2, None]*.001
    return result


def simulate(task):
    source, root, split, group, seed = task
    base, pc, target, state = parent(source, group)
    beam, bias, drift, info = vary(base, pc, split, seed)
    actual = with_bias(state, bias)
    context = chain.load_app_context("emit_measure", machine_id="half", control_backend="vm")
    geoms = {n: chain.resolve_element_image_geometry(context, n, "vm") for n in scan.SCREENS}
    scans, truth = [], []
    with tempfile.TemporaryDirectory(dir=root) as tmp:
        work = Path(tmp)
        model = chain.isolated_model(work, line_name="ALL_ESA")
        model.assert_unchanged(two.read(prior.DATA.with_suffix(".json"))["model"])
        section = dict(actual, control=dict(actual["control"], matrix_output={}))
        for i, k in enumerate(GRID):
            for moving in (False, True):
                if moving and i == len(GRID)-1:
                    # Both scans end on the beam used for the held-out settings.
                    scans.extend([dict(r, moving=True) for r in scans[-len(scan.SCREENS):]])
                    continue
                point = work/f"scan_{i}_{int(moving)}"
                sample = drifted(beam, drift, 1-i/(len(GRID)-1)) if moving else beam
                prior.v2.write_beam(work/"QT02.out", sample)
                chain.track_segment(model, section, point, "QT02", scan.SCREENS, k+bias["QT02"], pc)
                cen = chain.columns(point/"point.cen", ("ElementName", "Particles"))
                for n in scan.SCREENS:
                    if cen["Particles"][cen["ElementName"].index(n)] != beam.shape[1]:
                        raise ValueError("Particle loss during scan")
                    x, rms, count = scan.camera(point/(n+".out"), geoms[n])
                    scans.append(dict(moving=moving, screen=n, command=float(k), image_x_mm=x,
                                      image_rms_mm=rms, fraction=count/beam.shape[1]))
        for j, offset in enumerate(OFFSETS):
            _, sig, _ = prior.track(model, scan.shift(actual, offset), work/f"end{j}", beam, pc)
            truth.append(prior.moments(sig[-1, :2, :2], pc, target, "x")["x_bmag"])
    info.update(bias)
    record = dict(seed=seed, split=split, group=group, info=info, scans=scans, truth=truth)
    two.fb.save(root/f"{seed}.json", record)
    print(split, group, seed, flush=True)


# Each row changes just one input relative to the preceding row.
# name, use commanded K1, add readout noise, include drift, spectrum
METHODS = (
    ("stable", False, False, False, "full"),
    ("command", True, False, False, "full"),
    ("noise", True, True, False, "full"),
    ("drift", True, True, True, "full"),
    ("limited", True, True, True, "binned"),
)


def observe(rows, moving, seed):
    selected = [r for r in rows if r["moving"] == moving]
    if [(r["command"], r["screen"]) for r in selected] != [(k, n) for k in GRID for n in scan.SCREENS]:
        raise ValueError("Missing or reordered five-point scan")
    values = scan.measurements(selected, "pixel")
    if seed is not None:
        rng = np.random.default_rng([seed, 1])
        values[:, 0] += rng.normal(0., .001, len(values))
        values[:, 1] *= rng.normal(1., .001, len(values))
    return values


def estimate(task):
    source, root, split, group, seed = task
    data = two.read(root/f"{seed}.json")
    base, pc, target, state = parent(source, group)
    beam, bias, _, info = vary(base, pc, split, seed)
    if (data["split"], data["group"], data["seed"], data["info"]) != (split, group, seed, {**info, **bias}):
        raise ValueError("Input changed since tracking")
    momentum = np.sort(beam[5]/pc-1)
    estimates = []
    for name, commanded, noisy, moving, mode in METHODS:
        delta = scan.spectrum(momentum, mode)
        model = state if commanded else with_bias(state, bias)
        grid = GRID if commanded else GRID+bias["QT02"]
        observations = observe(data["scans"], moving, seed if noisy else None)
        params, fit = scan.fit(scan.coefficients(model, grid, delta), observations)
        _, cov, _ = scan.unpack(params)
        # det(LL^T) / det(Sigma) vanishes as the fitted slice collapses.
        ratio = (params[4]*params[6])**2/np.linalg.det(cov)
        if not np.isfinite(ratio):
            raise ValueError("Invalid fitted beam")
        predicted = []
        for offset in OFFSETS:
            _, optics = scan.predict(scan.shift(model, offset), delta, params, pc, target)
            predicted.append(optics["x_bmag"])
        estimates.append(dict(method=name, success=bool(fit.success), ratio=float(ratio),
                              fit_um=float(np.sqrt(np.mean(fit.fun**2))*1e3), predicted=predicted))
    return dict(split=split, group=group, seed=seed, estimates=estimates, truth=data["truth"])


def distance(bmag):
    if not math.isfinite(bmag) or bmag < 1-1.e-10:
        raise ValueError("Invalid Bmag")
    return math.sqrt(max(bmag-1., 0.))


def score(truth, predicted):
    """Use one worst-case score per beam, not seven independent draws."""
    if len(truth) != len(OFFSETS) or len(predicted) != len(OFFSETS):
        raise ValueError("Incomplete QT06 sweep")
    return max(abs(distance(t)-distance(p)) for t, p in zip(truth, predicted))


def calibrate(records, level=LEVEL, *, methods=METHODS):
    if not records or not 0 < level < 1:
        raise ValueError("Invalid calibration")
    scores = {name: [] for name, *_ in methods}
    ids = set()
    for r in records:
        if r["split"] != "calibration" or r["seed"] in ids:
            raise ValueError("Expected distinct calibration beams only")
        ids.add(r["seed"])
        if [e["method"] for e in r["estimates"]] != list(scores):
            raise ValueError("Incomplete comparison")
        for e in r["estimates"]:
            scores[e["method"]].append(score(r["truth"], e["predicted"]))
    rank = math.ceil((len(records)+1)*level)
    if rank > len(records):
        raise ValueError("Too few independent beams for the requested quantile")
    return {name: sorted(values)[rank-1] for name, values in scores.items()}


def interval(value, radius):
    if not math.isfinite(radius) or radius < 0:
        raise ValueError("Invalid calibration radius")
    z = distance(value)
    return 1+max(0., z-radius)**2, 1+(z+radius)**2


def decide(low, high, valid=True):
    if not valid or not (1 <= low <= high < math.inf):
        return "review"
    if high <= LIMIT:
        return "pass"
    if low > LIMIT:
        return "fail"
    return "review"


def classify(records, radii):
    if len({r["seed"] for r in records}) != len(records):
        raise ValueError("Repeated beam across splits")
    rows = []
    for r in records:
        for e in r["estimates"]:
            quality = "ok" if e["ratio"] >= 1.e-6 else "singular"
            if not e["success"]:
                quality = "failed"
            for offset, t, p in zip(OFFSETS, r["truth"], e["predicted"], strict=True):
                lo, hi = interval(p, radii[e["method"]])
                rows.append(dict(split=r["split"], group=r["group"], seed=r["seed"], offset=offset,
                                 method=e["method"], fit_um=e["fit_um"], ratio=e["ratio"], quality=quality,
                                 truth=t, predicted=p, low=lo, high=hi, covered=lo <= t <= hi,
                                 point=decide(p, p), decision=decide(lo, hi, quality == "ok")))
    return rows


def summarize(rows):
    seeds = {r["seed"] for r in rows}
    uncovered = {r["seed"] for r in rows if not r["covered"]}
    result = dict(n=len(rows), beams=len(seeds), covered_beams=len(seeds-uncovered),
                  covered=sum(r["covered"] for r in rows),
                  width=float(np.median([r["high"]-r["low"] for r in rows])),
                  invalid_beams=len({r["seed"] for r in rows if r["quality"] != "ok"}),
                  true_pass=sum(r["truth"] <= LIMIT for r in rows))
    for key in ("point", "decision"):
        result[key] = dict(passed=sum(r[key] == "pass" for r in rows),
                           failed=sum(r[key] == "fail" for r in rows),
                           review=sum(r[key] == "review" for r in rows),
                           false_pass=sum(r[key] == "pass" and r["truth"] > LIMIT for r in rows),
                           false_fail=sum(r[key] == "fail" and r["truth"] <= LIMIT for r in rows))
    return result


def analyze(source, root, pool):
    records = list(pool.map(estimate, tasks(source, root)))
    calibration = [r for r in records if r["split"] == "calibration"]
    radii = calibrate(calibration)
    rows = classify(records, radii)
    stats = {split: {name: summarize([r for r in rows if r["split"] == split and r["method"] == name])
                     for name in radii} for split in SPLITS}
    prior.env.write_table(root/"intervals.csv", rows)
    alternatives = {}
    for level in (.80, LEVEL, .95):
        params = calibrate(calibration, level)
        trials = classify(records, params)
        alternatives[str(level)] = dict(radius=params["drift"], **{
            split: summarize([r for r in trials if r["method"] == "drift" and r["split"] == split])
            for split in SPLITS[1:]})
    inputs, images = [], []
    for r in records:
        data = two.read(root/f"{r['seed']}.json")
        inputs.append(dict(split=r["split"], group=r["group"], seed=r["seed"], **data["info"]))
        images.extend(dict(seed=r["seed"], **row) for row in data["scans"])
    prior.env.write_table(root/"inputs.csv", inputs)
    prior.env.write_table(root/"scans.csv", images)
    meta = dict(alternatives=alternatives, level=LEVEL, threshold=LIMIT, offsets=OFFSETS, grid=GRID.tolist(), methods=METHODS,
                model=two.read(prior.DATA.with_suffix(".json"))["model"],
                reference=two.study.digest(prior.DATA.with_suffix(".csv")), radii=radii, stats=stats)
    two.fb.save(root/"report.json", meta)
    return rows, meta


def plot(root, rows, meta):
    from matplotlib.figure import Figure
    from matplotlib.ticker import FormatStrFormatter

    fig = Figure(figsize=(12, 7.8), layout="constrained")
    (example, counts), (misses, coverage) = fig.subplots(2, 2)
    green, blue, orange, gray = "#04785f", "#32679c", "#b64b21", "#e3e9ef"
    titles = ("A    Beam 311049  /  full spectrum with drift", "B    Decisions on 252 test settings",
              "C    False passes on the test settings", "D    Beams covered at all seven settings")
    for ax, title in zip(fig.axes, titles):
        ax.set_title(title, loc="left", weight="bold", pad=10)
        ax.spines[["top", "right"]].set_visible(False)
        ax.grid(alpha=.16)
        ax.set_axisbelow(True)
    sample = [r for r in rows if r["seed"] == 311049 and r["method"] == "drift"]
    for r in sample:
        k = r["offset"]
        color = {"pass": green, "fail": blue, "review": "#8796a5"}[r["decision"]]
        example.plot([k, k], [r["low"], r["high"]], lw=6, color=color, alpha=.55)
    example.scatter(OFFSETS, [r["predicted"] for r in sample], label="Fit", color="#23384d", zorder=3)
    example.scatter(OFFSETS, [r["truth"] for r in sample], label="Tracking", color=orange, marker="x", zorder=4)
    example.axhline(LIMIT, color=orange, ls=":", lw=1.5, label="Limit")
    example.set(xlabel="QT06 change in K₁ (m⁻²)", ylabel="Horizontal Bmag", xticks=OFFSETS)
    example.yaxis.set_major_formatter(FormatStrFormatter("%.3f"))
    example.legend(frameon=False, fontsize=9, loc="upper left")
    labels = ["Actual K₁", "Command K₁", "+ readout noise", "+ scan drift", "+ limited spectrum"]
    methods = [m[0] for m in METHODS]
    stats = meta["stats"]
    idx = np.arange(len(labels))
    start = np.zeros(len(labels))
    for key, color, label in (("passed", green, "Pass"), ("failed", blue, "Fail"), ("review", gray, "Review")):
        values = np.array([stats["test"][m]["decision"][key] for m in methods])
        counts.barh(idx, values, left=start, color=color, label=label, height=.63)
        for j, val in enumerate(values):
            if val:
                counts.text(start[j]+val/2, j, str(val), ha="center", va="center", fontsize=9,
                            color="white" if key != "review" else "#23384d")
        start += values
    counts.set(xlim=(0, max(start)), xticks=[])
    counts.legend(frameon=False, ncol=3, loc="upper center", bbox_to_anchor=(.5, .02), fontsize=9)
    for ax in (counts, misses, coverage):
        ax.set_yticks(idx, labels)
        ax.invert_yaxis()
    for i, (key, label, color) in enumerate((("point", "Point estimate", orange), ("decision", "Interval + checks", green))):
        values = [stats["test"][m][key]["false_pass"] for m in methods]
        bars = misses.barh(idx+(i-.5)*.36, values, height=.32, color=color, label=label)
        misses.bar_label(bars, padding=3, fontsize=9)
    misses.set(xlabel="Misclassified as passing", xlim=(0, 23))
    misses.legend(frameon=False, fontsize=9, loc="upper right")
    for i, (split, label, color) in enumerate((("test", "Resampled", blue), ("stress", "Synthetic", orange))):
        values = [stats[split][m]["covered_beams"] for m in methods]
        bars = coverage.barh(idx+(i-.5)*.36, values, height=.32, color=color, label=label)
        for bar, value in zip(bars, values):
            coverage.text(1., bar.get_y()+bar.get_height()/2, str(value), va="center",
                          fontsize=9, color="white")
    coverage.axvline(LEVEL*PER_GROUP*len(prior.GROUPS), color="#23384d", ls=":")
    coverage.set(xlabel="Covered beams out of 36", xlim=(0, 37))
    coverage.legend(frameon=False, fontsize=9, loc="upper center", bbox_to_anchor=(.5, -.14), ncol=2)
    fig.suptitle("HALF   /   QT06 prediction intervals and decisions", weight="bold", size=16)
    fig.savefig(root/"comparison.png", dpi=145)


def run(output, source, jobs):
    output.mkdir(parents=True, exist_ok=True)
    root = Path(tempfile.mkdtemp(prefix="half_v311_", dir=output.resolve()))
    print("Output", root, flush=True)
    with ProcessPoolExecutor(max_workers=jobs) as pool:
        if source is None:
            source = root
            prepare(root, pool)
        list(pool.map(simulate, tasks(source, root)))
        rows, meta = analyze(source, root, pool)
    plot(root, rows, meta)
    return root


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=Path(tempfile.gettempdir()))
    parser.add_argument("--source", type=Path, help="Reuse the three nominal inputs from a standalone V3.10 run")
    parser.add_argument("--jobs", type=int, default=4)
    args = parser.parse_args()
    run(args.output, args.source, args.jobs)
