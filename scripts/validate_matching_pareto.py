#!/usr/bin/env python3
"""V3.5: sampled Pareto sets and local reachability for the frozen HALF RF segment."""
import argparse
from concurrent.futures import ProcessPoolExecutor
import csv
import json
import math
from pathlib import Path
import sys
import tempfile

import numpy as np
import scipy
from scipy.interpolate import RBFInterpolator
from scipy.optimize import minimize

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from scripts import validate_matching_blackbox as bb

fb = bb.fb
DATA = ROOT/"docs"/"analysis"/"assets"/"half_matching_blackbox"
NAMES = tuple(f"QL{i:02d}" for i in range(7, 13))
PLANES = ("x", "y")
FIELDS = ("beta", "alpha", "bmag", "norm_um", "rms_mm", "peak_mm", "peak_m")
STEPS = (.002, .01)
RADII = (.35, .24, .15, .09, .05, .025, .012)
REFINEMENT = (.025, .007)
CAPS = (1.001, 1.005, 1.01, 1.02, 1.03, 1.05, 1.08, 1.10, 1.12, 1.15, 1.18, 1.22)
LIMIT = 1.05


def vector(row):
    return np.array([row[n] for n in NAMES])


def key(k):
    return tuple(np.round(k, 10))


def metrics(row, initial):
    row["M"] = max(row[p+"_bmag"] for p in PLANES)
    for field, output in (("norm_um", "E"), ("peak_mm", "P")):
        row[output] = max(row[p+"_"+field]/initial[p][field] for p in PLANES)
    return row


def load_prior(info):
    unique = {}
    with DATA.with_suffix(".csv").open() as f:
        for i, data in enumerate(csv.DictReader(f), 1):
            row = dict(id=f"V34-{i:03d}", source="archive", energy_mev=float(data["energy_mev"]),
                       entering=int(data["entering"]), lost=int(data["lost"]))
            row.update({n: float(data[n]) for n in NAMES})
            for p in PLANES:
                for name in FIELDS:
                    row[p+"_"+name] = float(data[p+"_"+name])
            row = metrics(row, info["initial"])
            old = unique.setdefault(key(vector(row)), row)
            if old is not row:
                np.testing.assert_allclose([row[n] for n in ("lost", "M", "E", "P")],
                                           [old[n] for n in ("lost", "M", "E", "P")], rtol=1e-8)
    return list(unique.values())


def settings(info):
    return np.array([info["magnets"][n]["suggested"] for n in NAMES])


def bounds(info):
    return np.array([fb.match.MagnetLimit(**info["limits"][n]).bounds(info["magnets"][n]["current"])
                     for n in NAMES]).T


def residual(row, info):
    values = []
    for p in PLANES:
        t = info["target_twiss"][p]
        ratio = row[p+"_beta"]/t["beta"]
        values.extend([math.log(ratio), row[p+"_alpha"]-t["alpha"]*ratio])
    return np.array(values)


def anchors(rows, info):
    return dict(initial=next(r for r in rows if key(vector(r)) == key(settings(info))),
                optical=min(rows, key=lambda r: r["M"]),
                quality=min((r for r in rows if r["P"] <= LIMIT and r["E"] <= LIMIT
                             and r["lost"] <= info["initial"]["lost"]), key=lambda r: r["M"]))


def perturb(k, i, h, lo, hi):
    left, right = k.copy(), k.copy()
    left[i] = max(k[i]-h, lo[i])
    right[i] = min(k[i]+h, hi[i])
    return left, right


def probes(centers, info):
    lo, hi = bounds(info)
    for label, row in centers.items():
        k = vector(row)
        for h in STEPS:
            for i in range(len(k)):
                for point in perturb(k, i, h, lo, hi):
                    yield "probe_"+label, point


def track(task):
    source, work, label, values = task
    base = source/"inputs"
    with tempfile.TemporaryDirectory(dir=work) as tmp:
        model, _, _, _ = fb.study.prepare_model(base, Path(tmp), bb.CASE)
        solution, _ = fb.match.load_result(source/bb.CASE/"solution.json")
        model.assert_unchanged(solution.model["fingerprint"])
        original = {n: solution.magnets[n]["current"] for n in NAMES}
        k = dict(zip(NAMES, map(float, values), strict=True))
        fb.snap_zero(solution, original, k)
        fb.validate_step(solution, original, k)
        obs = fb.observe(base, Path(tmp)/"sample", bb.CASE, model, solution, k)
    row = dict(source=label, energy_mev=obs["energy_mev"], entering=obs["entering"], lost=obs["lost"], **k)
    for p in PLANES:
        for field in FIELDS:
            row[p+"_"+field] = (
                obs[p]["twiss"][field] if field in ("alpha", "beta") else obs[p][field])
    return row


def batch(pool, source, root, rows, proposals, info, tag):
    seen = {key(vector(row)) for row in rows}
    tasks = []
    for label, point in proposals:
        if key(point) not in seen:
            tasks.append((source, root, label, point))
            seen.add(key(point))
    results = []
    for index, row in enumerate(pool.map(track, tasks), 1):
        results.append(dict(id=f"{tag}-{index:03d}", **metrics(row, info["initial"])))
    fb.save(root/(tag+".json"), results)
    rows.extend(results)
    print(tag, len(results), "new settings", len(rows), "total", flush=True)


def verify_source(source, root, info):
    hashes = bb.check_source(source, root)
    for name, digest in info["sha256"].items():
        # Generated file headers and absolute temporary paths change on a fresh run.
        if name not in ("check.json", "QL07.out", "QT01.out", "check.cen") and hashes[name] != digest:
            raise ValueError("Different V3.4 input: "+name)
    solution, _ = fb.match.load_result(source/bb.CASE/"solution.json")
    if (solution.model["fingerprint"] != info["model_fingerprint"] or solution.magnets != info["magnets"]
            or solution.request["magnets"] != info["limits"]
            or {p: vars(t) for p, t in solution.target_twiss.items()} != info["target_twiss"]
            or json.loads((root/"check"/"observation.json").read_text()) != info["initial"]):
        raise ValueError("Incompatible V3.4 matching baseline")
    return hashes


def outputs(row, info):
    ref = info["initial"]
    ratios = [row[p+"_"+k]/ref[p][k] for k in ("norm_um", "peak_mm") for p in PLANES]
    return np.r_[residual(row, info), np.log(ratios), math.log1p(row["lost"])]


def objectives(prediction):
    """Recover both Bmag values exactly from the two target-relative residuals."""
    z = np.asarray(prediction)
    u = np.clip(z[..., [0, 2]], -20, 20)
    v = z[..., [1, 3]]
    bmag = np.cosh(u) + .5*v*v*np.exp(-u)
    return np.concatenate((bmag, z[..., 4:]), axis=-1)


def goals(info):
    # A bound for each objective group. None denotes the quantity to minimize.
    for cap in CAPS:
        for name, limits in (("emit", (cap, None, np.inf)), ("loss", (cap, np.inf, None))):
            yield f"{name}_{cap}", limits, LIMIT
    for cap in (1.001, 1.01):
        yield f"raw_emit_{cap}", (cap, None, np.inf), np.inf
        yield f"raw_loss_{cap}", (cap, np.inf, None), np.inf
    for limit in (1., LIMIT):
        yield f"quality_{limit}", (None, limit, info["initial"]["lost"]), limit
    yield "shape", (None, np.inf, np.inf), LIMIT
    yield "raw_shape", (None, np.inf, np.inf), np.inf


def propose(rows, info, radius, *, refine=False):
    """Use a surrogate only for choosing queries. Score every proposal by full tracking."""
    points = np.stack([vector(r) for r in rows])
    training = np.stack([outputs(r, info) for r in rows])
    surface = RBFInterpolator(points, training, smoothing=max(1e-6, radius**2*.002))
    scores = objectives(training)
    lower, upper = bounds(info)
    used = {key(k) for k in points}
    requests = list(goals(info))
    if refine:
        requests.append(("both", (None, LIMIT, info["initial"]["lost"]), LIMIT))
    for label, limits, peak in requests:
        shape, emit, loss = limits
        if refine:
            # Leave slack for prediction errors near the acceptance thresholds.
            if shape is not None:
                shape -= min(.0006, .25*(shape-1))
            if emit is not None:
                emit -= .003
            peak = max(1., peak-.001)
        caps = np.array([shape or np.inf]*2 + [math.log(emit or np.inf)]*2 +
                        [math.log(peak)]*2 + [math.log1p(np.inf if loss is None else loss)])
        if label == "both":
            caps[:2] = [info["initial"][p]["bmag"]-.001 for p in PLANES]
        fixed = np.isfinite(caps)
        target = ([0, 1], [2, 3], [6])[limits.index(None)]
        # Prefer close feasible starts, then a second basin to avoid dependence on one seed.
        violation = np.max(np.maximum(scores[:, fixed]-caps[fixed], 0.), axis=1, initial=0.)
        scale = (1., 1., .1)[limits.index(None)]
        rank = np.argsort(100*violation + scale*np.max(scores[:, target], axis=1))
        starts = []
        proposals = []
        for i in rank:
            start = points[i]
            if any(np.linalg.norm(start-other) < radius*.7 for other in starts):
                continue
            starts.append(start)

            def constraints(x):
                predicted = objectives(surface(x[None, :-1])[0])
                return np.r_[caps[fixed]-predicted[fixed], x[-1]-predicted[target]]

            lo, hi = np.maximum(lower, start-radius), np.minimum(upper, start+radius)
            fit = minimize(lambda x: x[-1], np.r_[start, max(scores[i, target])], method="SLSQP",
                           bounds=[*zip(lo, hi), (None, None)],
                           constraints={"type": "ineq", "fun": constraints},
                           options={"ftol": 1e-8, "maxiter": 60})
            # An infeasible prediction may still give a useful probe near a difficult boundary.
            if np.isfinite(fit.x).all():
                guess = np.clip(fit.x[:-1], lo, hi)
                pred = objectives(surface(guess[None, :])[0])
                risk = np.max(np.maximum(pred[fixed]-caps[fixed], 0.), initial=0.)
                proposals.append((100*risk + scale*max(pred[target]), guess))
            if len(starts) == 2:
                break
        for _, guess in sorted(proposals, key=lambda x: x[0]):
            if key(guess) not in used:
                used.add(key(guess))
                yield label, guess
                break


def responses(rows, centers, info):
    lookup = {key(vector(r)): r for r in rows}
    result = {}
    for name, row in centers.items():
        k = vector(row)
        item = dict(id=row["id"], differences=[])
        matrices = []
        for h in STEPS:
            cols, losses = [], []
            for i in range(len(k)):
                left, right = perturb(k, i, h, *bounds(info))
                a, b = lookup[key(left)], lookup[key(right)]
                cols.append((residual(b, info)-residual(a, info))/(right[i]-left[i]))
                losses.append(b["lost"]-a["lost"])
            jac = np.array(cols).T
            matrices.append(jac)
            s = np.linalg.svd(jac, compute_uv=False)
            item["differences"].append(dict(h=h, jacobian=jac.tolist(), singular=s.tolist(),
                rank=int(np.sum(s > max(1e-10, 1e-6*s[0]))),
                condition=float(s[0]/s[-1]) if s[-1] > 0 else None, loss_differences=losses))
        item["relative_change"] = float(np.linalg.norm(matrices[0]-matrices[1]) /
                                        max(1e-15, np.linalg.norm(matrices[1])))
        result[name] = item
    return result


def frontier(rows):
    """Exact nondominance on observed triples. Keep equal scores at different K1."""
    if not rows:
        return []
    costs = np.array([[r[k] for k in ("M", "E", "lost")] for r in rows])
    if not np.isfinite(costs).all():
        raise ValueError("Non-finite objectives")
    return [r for r, v in zip(rows, costs, strict=True)
            if not np.any(np.all(costs <= v, axis=1) & np.any(costs < v, axis=1))]


def choices(rows, info):
    ref = info["initial"]
    limits = [r for r in rows if r["P"] <= LIMIT]
    quality = [r for r in limits if r["lost"] <= ref["lost"] and r["E"] <= LIMIT]
    strict = [r for r in quality if r["E"] <= 1 and r["P"] <= 1]
    both = [r for r in quality if all(r[p+"_bmag"] < ref[p]["bmag"] for p in PLANES)]
    return {name: min(pool, key=lambda r: r["M"], default=None)
            for name, pool in (("all", rows), ("envelope", limits), ("quality", quality),
                               ("strict", strict), ("both_improve", both))}


def scan_limits(rows, info):
    for ceiling in (LIMIT, None):
        for cap in CAPS:
            group = [r for r in rows if r["M"] <= cap and (ceiling is None or r["P"] <= ceiling)]
            record = dict(peak_cap=ceiling, bmag_cap=cap, count=len(group))
            for k in ("E", "lost", "x_norm_um", "y_norm_um"):
                winner = min(group, key=lambda r: (r[k], r["E"], r["lost"], r["M"]), default=None)
                record["min_"+k] = winner[k] if winner else None
                record[k+"_id"] = winner["id"] if winner else None
            record["joint_count"] = sum(r["E"] <= LIMIT and r["lost"] <= info["initial"]["lost"]
                                        and r["P"] <= LIMIT for r in group)
            yield record


def save_csv(path, rows):
    with path.open("w", newline="") as out:
        writer = csv.DictWriter(out, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def sensitivity_summary(path, info):
    groups = {}
    with path.open() as stream:
        for row in csv.DictReader(stream):
            name = row["source"].split("/")[0]
            point = {k: float(row[k]) for k in ("M", "E", "P", "lost", "x_bmag", "y_bmag")}
            groups.setdefault(name, []).append(point)
    return {name: dict(count=len(points), **{
                rule: sum(choices([point], info)[rule] is not None for point in points)
                for rule in ("quality", "strict", "both_improve")})
            for name, points in groups.items()}


def collect(root, rows, info, centers, hashes):
    if len({key(vector(r)) for r in rows}) != len(rows):
        raise ValueError("Duplicate candidate settings")
    lo, hi = bounds(info)
    for row in rows:
        k = vector(row)
        if not (np.all(lo <= k) and np.all(k <= hi) and row["entering"] == info["initial"]["entering"]
                and 0 <= row["lost"] < row["entering"]):
            raise ValueError("Incompatible sample: "+row["id"])
        np.testing.assert_allclose(objectives(outputs(row, info))[:2], [row["x_bmag"], row["y_bmag"]],
                                   atol=1e-11, rtol=1e-10)
    gated = [r for r in rows if r["P"] <= LIMIT]
    archive = [r for r in rows if r["source"] == "archive"]
    all_ids = {r["id"] for r in frontier(rows)}
    gate_ids = {r["id"] for r in frontier(gated)}
    samples = [dict(**r, pareto=r["id"] in all_ids, envelope_pareto=r["id"] in gate_ids) for r in rows]
    table = list(scan_limits(rows, info))
    report = dict(inputs=hashes, archive_sha256=fb.study.digest(DATA.with_suffix(".csv")),
                  archive_elegant=info["elegant"], scipy=scipy.__version__, numpy=np.__version__,
                  sensitivity=sensitivity_summary(root/"sensitivity.csv", info),
                  replayed=json.loads((root/"replayed.json").read_text()),
                  model_fingerprint=info["model_fingerprint"], target=info["target_twiss"],
                  baseline=info["initial"], magnets=info["magnets"], limits=info["limits"],
                  radii=RADII, refinement=REFINEMENT, ratio_limit=LIMIT, samples=len(rows), prior=len(archive),
                  gated=len(gated), pareto=len(all_ids), envelope_pareto=len(gate_ids),
                  response=responses(rows, centers, info), before=choices(archive, info),
                  after=choices(rows, info), thresholds=table)
    fb.save(root/"report.json", report)
    save_csv(root/"samples.csv", samples)
    save_csv(root/"thresholds.csv", table)
    plot(root, samples, report)
    return report


def replay(pool, source, root, rows, info):
    # Independent fresh Elegant processes. Do not give these checks to the surrogate.
    selected = choices(rows, info)
    for row in scan_limits(rows, info):
        if row["bmag_cap"] == 1.01 and row["peak_cap"] == LIMIT and row["count"]:
            for k in ("E", "lost"):
                selected[k] = next(r for r in rows if r["id"] == row[k+"_id"])
    points = {r["id"]: r for r in selected.values() if r}
    tasks = [(source, root, name, vector(r)) for name, r in points.items()]
    for check in pool.map(track, tasks):
        sample = points[check["source"]]
        for k, val in check.items():
            if k != "source":
                np.testing.assert_allclose(val, sample[k], rtol=1e-10, atol=1e-12)
    fb.save(root/"replayed.json", list(points))
    return list(points)


def sensitivity(pool, source, root, rows, info):
    """Hold out single-magnet perturbations from search and ranking."""
    tests = []
    selected = choices(rows, info)
    for name in ("quality", "strict", "both_improve"):
        row = selected[name]
        if row is None:
            continue
        k = vector(row)
        for i, magnet in enumerate(NAMES):
            for point in perturb(k, i, STEPS[0], *bounds(info)):
                if key(k) != key(point):
                    tests.append((source, root, f"{name}/{magnet}/{point[i]-k[i]:+.6f}", point))
    checks = [metrics(r, info["initial"]) for r in pool.map(track, tests)]
    save_csv(root/"sensitivity.csv", checks)
    return checks


def run(output, source, jobs):
    if jobs < 1:
        raise ValueError("Positive worker count required")
    output.mkdir(exist_ok=True, parents=True)
    root = Path(tempfile.mkdtemp(prefix="matching_v35_", dir=output.resolve()))
    print("Output", root, flush=True)
    if source is None:
        source = root
        (root/"inputs").mkdir()
        fb.v2.freeze(root/"inputs")
        fb.prepare((root/"inputs", root, bb.CASE))
    source = source.resolve()
    info = json.loads(DATA.with_suffix(".json").read_text())
    hashes = verify_source(source, root, info)
    rows = load_prior(info)
    centers = anchors(rows, info)
    with ProcessPoolExecutor(max_workers=jobs) as pool:
        batch(pool, source, root, rows, probes(centers, info), info, "probe")
        for tag, radii in (("round", RADII), ("refine", REFINEMENT)):
            for i, radius in enumerate(radii, 1):
                queries = propose(rows, info, radius, refine=tag == "refine")
                batch(pool, source, root, rows, queries, info, f"{tag}{i}")
        replay(pool, source, root, rows, info)
        sensitivity(pool, source, root, rows, info)
    if hashes != fb.fingerprints(source/"inputs"):
        raise ValueError("Frozen inputs changed")
    collect(root, rows, info, centers, hashes)
    return root


def plot(root, rows, report):
    from matplotlib.figure import Figure
    from matplotlib.ticker import ScalarFormatter

    fig = Figure(figsize=(11.4, 7.6), layout="constrained")
    (emit, loss), (trade, planes) = fig.subplots(2, 2)
    ref = report["baseline"]
    gated = [r for r in rows if r["P"] <= LIMIT and r["M"] <= 1.22]
    front = [r for r in gated if r["envelope_pareto"]]
    teal, blue, amber = "#00836c", "#2365a2", "#b44818"
    panels = [(emit, "A    Projected emittance"), (loss, "B    Particle loss"),
              (trade, "C    Pareto set within the envelope limit"), (planes, "D    Both planes within quality limits")]
    for ax, title in panels:
        ax.set_title(title, loc="left", weight="bold", color="#17344b", fontsize=12, pad=8)
        ax.grid(alpha=.18)
        ax.set_axisbelow(True)
        ax.spines[["top", "right"]].set_visible(False)
    for ax, field, limit, label in ((emit, "E", LIMIT, "Larger emittance ratio to start"),
                                    (loss, "lost", ref["lost"], "Lost particles")):
        ax.scatter([r["M"] for r in gated], [r[field] for r in gated], s=10, color="#a5b7c5", alpha=.48)
        ax.scatter([r["M"] for r in front], [r[field] for r in front], s=12, color=teal, alpha=.7)
        ordered = sorted(gated, key=lambda r: r["M"])
        ax.step([r["M"] for r in ordered]+[1.22],
                np.minimum.accumulate([r[field] for r in ordered]+[np.inf]), where="post", lw=2, color=blue)
        ax.axvline(1.01, color=amber, ls=":", lw=1.4)
        ax.axhline(limit, color=amber, ls=":", lw=1.4)
        ax.set_ylabel(label)
        ax.set_xlim(.997, 1.223)
        ax.set_xlabel("max(Bmag X, Y)")
    loss.set_yscale("log")
    loss.set_yticks([25, 50, 100, 200, 400, 800])
    loss.yaxis.set_major_formatter(ScalarFormatter())
    dots = trade.scatter([r["lost"] for r in front], [r["E"] for r in front],
                         c=[r["M"] for r in front], s=20, cmap="viridis_r")
    fig.colorbar(dots, ax=trade, label="max(Bmag X, Y)")
    trade.axhline(LIMIT, color=amber, ls=":")
    trade.axvline(ref["lost"], color=amber, ls=":")
    trade.set_xlabel("Lost particles")
    trade.set_ylabel("Larger emittance ratio to start")
    qualified = [r for r in gated if r["lost"] <= ref["lost"] and r["E"] <= LIMIT]
    planes.scatter([r["x_bmag"] for r in qualified], [r["y_bmag"] for r in qualified],
                   s=14, color="#95b5c5", alpha=.7)
    planes.axhline(ref["y"]["bmag"], color=amber, ls=":")
    planes.axvline(ref["x"]["bmag"], color=amber, ls=":")
    for name, marker, color, label in (("quality", "o", teal, "Best maximum"),
                                       ("strict", "s", blue, "Zero growth"),
                                       ("both_improve", "D", amber, "Both improve")):
        r = report["after"][name]
        if r:
            planes.scatter(r["x_bmag"], r["y_bmag"], s=65, color=color, marker=marker, label=label)
    planes.set_xlabel("Bmag X")
    planes.set_ylabel("Bmag Y")
    planes.legend(frameon=False, fontsize=8)
    fig.suptitle("HALF   /   QL07 to QT01     ·     Tracking trade-offs across RF", fontsize=15, weight="bold")
    fig.savefig(root/"tradeoffs.png", dpi=155)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=Path(tempfile.gettempdir()))
    parser.add_argument("--feedback", type=Path, help="reuse the frozen V3.3 RF input directory")
    parser.add_argument("--jobs", type=int, default=4)
    args = parser.parse_args()
    run(args.output, args.feedback, args.jobs)
