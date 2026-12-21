#!/usr/bin/env python3
"""V1.1 offline HALF dump optics selection and held-out QT06 scoring."""
import argparse
from concurrent.futures import ProcessPoolExecutor
from functools import partial
from pathlib import Path
import shutil
import sys
import tempfile

import numpy as np
from scipy.stats import spearmanr

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from scripts import validate_matching_dump_feedback as dump

chain, sw, two = dump.chain, dump.sw, dump.two
QT = dump.steps.QT
# Synthetic K1 in m^-2. Both signs follow the positive dump lattice templates.
Q1 = [(a, 1.) for a in (1.6, 1.9, 2.1, 2.2, 2.25, 2.3, 2.5, 2.8)]
Q2 = [(1., b) for b in (0., .1, .16, .2, .23, .28, .4, .6)]
GRID = Q1 + Q2 + [(0., .5), (0., .56), (.5, .48), (.75, .4), (1.1, .05),
                 (1.15, 0.), (1.6, 1.4), (2.8, .9), (3., .8), (3., 1.)]
TRAIN = 48
EXTRA = 32
BO_FILE = dump.ASSETS/"half_matching_dump_joint_bo.json"
NOISE = .01
MAX_POINTS = 6
REPEATS = 200
SHIFTS = {"minus": -.001, "plus": .001}


def cases(base):
    """Reserve previous scan paths, local tests and frozen BO proposals for validation."""
    archive = two.read(BO_FILE)
    solution, _ = sw.match.load_result(base/"second/QT/solution.json")
    current = {q: solution.magnets[q]["current"] for q in QT}
    seed = {q: solution.magnets[q]["suggested"] for q in QT}
    if (current != archive["current"] or seed != archive["linear"]
            or len(archive["trials"]) != archive["options"]["budget"]):
        raise ValueError("BO and matching snapshots differ")
    for label, size, random_seed in (("train", TRAIN, 113), ("extra", EXTRA, 207)):
        rng = np.random.default_rng(random_seed)
        for i in range(size):
            center = dump.steps.interpolate(current, seed, rng.uniform(0, 1.25))
            yield f"{label}_{i:02d}", {q: center[q]+float(rng.uniform(-.02, .02)) for q in QT}
    yield from dump.cases(base)
    for row in archive["trials"]:
        yield row["tag"], row["k1"]


def scan(item, base, root):
    tag, strengths = item
    context = chain.load_app_context("emit_measure", machine_id="half", control_backend="vm")
    geometry = chain.resolve_element_image_geometry(context, "PRFD", "real")
    x, y = np.array(geometry.shape)*geometry.pixel_width_mm/2
    rows = []
    with tempfile.TemporaryDirectory(dir=root) as tmp:
        folder = Path(tmp)
        model = chain.isolated_model(folder, line_name="ALL_DUMP")
        state, pc, count, truth = dump.start(model, base, strengths, folder)
        for i, (a, b) in enumerate(GRID):
            state["lattice"]["QDU02"]["K1"] = str(b)
            point = folder/str(i)
            chain.track_segment(model, state, point, "QDU01", ["PRFD"], a, pc)
            end = chain.columns(point/"point.cen", ("ElementName", "Particles"))
            if end["ElementName"][-1] != "PRFD" or end["Particles"][-1] != count:
                raise ValueError(f"Scan loss or route mismatch for {tag}, optics {i}")
            mat = chain.columns(point/"point.mat", ("ElementName", *chain.MATRIX))
            matrix = np.array([mat[k][-1] for k in chain.MATRIX]).reshape(4, 4)
            raw = chain._load_watch_image_from_sdds(point/"PRFD.out", pixel_shape=geometry.shape,
                                                    pixel_width_mm=geometry.pixel_width_mm)
            fit = chain.fit_beam_image(raw.reshape(geometry.shape[::-1]), extent=(-x, x, -y, y),
                                       method="RMS moments")
            if not fit.valid:
                raise ValueError(f"Invalid image for {tag}, optics {i}")
            rows.append(dict(k=a, qdu02=b, image=[fit.sigx_mm, fit.sigy_mm], captured=float(raw.sum()/count),
                             maps=[matrix[0, :2].tolist(), matrix[2, 2:].tolist()]))
    two.fb.save(root/(tag+".json"), dict(k1=strengths, pc=pc, count=count, truth=truth, rows=rows,
                                         fingerprint=model.fingerprint, pitch_mm=geometry.pixel_width_mm))
    print(tag, flush=True)


def residuals(truth, target):
    """Coordinates (beta/beta0 - 1, alpha - alpha0*beta/beta0) for each plane."""
    result = []
    for p in "xy":
        ratio = truth[p]["beta"]/target[p].beta
        result.extend((ratio-1, truth[p]["alpha"]-target[p].alpha*ratio))
    return result


def bmag(residual):
    u, v = residual[..., ::2], residual[..., 1::2]
    if not np.all(np.isfinite(residual)) or np.any(u <= -1):
        raise ValueError("Invalid projected Twiss estimate")
    return 1+(u*u+v*v)/(2*(1+u))


def features(rows, grid):
    if [(r["k"], r["qdu02"]) for r in rows] != [tuple(pair) for pair in grid]:
        raise ValueError("Mismatched dump optics")
    widths = np.array([r["image"] for r in rows], dtype=float)
    if widths.shape != (len(grid), 2) or not np.all(np.isfinite(widths) & (widths > 0)):
        raise ValueError("Invalid PRFD widths")
    return np.log(widths)


def fit(x, y):
    """Ridge calibration with independent log-width error of standard deviation NOISE."""
    x0, y0 = x.mean(axis=0), y.mean(axis=0)
    dx = x-x0
    weights = np.linalg.solve(dx.T@dx + len(x)*NOISE**2*np.eye(x.shape[1]), dx.T@(y-y0))
    return weights, y0-x0@weights


def cv_error(x, y):
    error = 0.
    for fold in range(6):
        mask = np.arange(len(x)) % 6 == fold
        weights, offset = fit(x[~mask], y[~mask])
        residual = x[mask]@weights+offset-y[mask]
        error += np.sum(residual**2) + mask.sum()*NOISE**2*np.sum(weights**2)
    return float(np.sqrt(error/y.size))


def design(x, y, captured, pitch):
    """Greedily minimize expected error on calibration data only."""
    usable = (captured.min(axis=0) >= .9999) & (np.exp(x.min(axis=(0, 2))) >= 2*pitch)
    groups = {"QDU01": range(len(Q1)), "QDU02": range(len(Q1), len(Q1)+len(Q2)),
              "joint": range(len(GRID))}
    designs = {}
    for name, group in groups.items():
        remaining = [i for i in group if usable[i]]
        selected = []
        for count in range(1, min(MAX_POINTS, len(remaining))+1):
            error, index = min((cv_error(x[:, selected+[i]].reshape(len(x), -1), y), i) for i in remaining)
            selected.append(index)
            remaining.remove(index)
            weights, offset = fit(x[:, selected].reshape(len(x), -1), y)
            designs[f"{name}_{count}"] = dict(indices=selected.copy(), cv=error,
                                              optics=[GRID[i] for i in selected],
                                              weights=weights.tolist(), offset=offset.tolist())
    return designs


def predict(x, model):
    """Only the chosen settings enter the prediction, in their calibrated order."""
    if x.shape[-2:] != (len(model["optics"]), 2):
        raise ValueError("Expected only the selected PRFD settings")
    return bmag(x.reshape(*x.shape[:-2], -1)@model["weights"]+model["offset"])


def score_images(rows, model):
    return predict(features(rows, model["optics"]), model)


def scan_shifted(base, root, pool):
    """Repeat the same 16 local settings with different physical momenta at fixed reference."""
    beam, _, _ = two.study.source_data(base/"updated", "QT01")
    local = [(tag, k) for tag, k in cases(base) if tag.startswith("test_")]
    for label, delta in SHIFTS.items():
        target = root/label
        updated = target/"updated"
        updated.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(base/"updated/check.cen", updated/"check.cen")
        state = two.read(base/"updated/check.json")
        state["control"]["run_setup"]["always_change_p0"] = "0"
        two.fb.save(updated/"check.json", state)
        shifted = beam.copy()
        shifted[5] *= 1+delta
        two.v2.write_beam(updated/"QT01.out", shifted)
        list(pool.map(partial(scan, base=target, root=target), local))


def load(root, base, target):
    records = {}
    settings = dict(cases(base))
    for label in SHIFTS:
        settings.update({f"{label}/{t}": k for t, k in list(settings.items()) if t.startswith("test_")})
    anchor = two.read(root/"B.json")
    for tag, strengths in settings.items():
        r = two.read(root/(tag+".json"))
        if r["k1"] != strengths or any(r[k] != anchor[k] for k in ("fingerprint", "pc", "count", "pitch_mm")):
            raise ValueError(f"Input mismatch at {tag}")
        records[tag] = r
    x = np.stack([features(r["rows"], GRID) for r in records.values()])
    y = np.stack([residuals(r["truth"], target) for r in records.values()])
    captured = np.array([[s["captured"] for s in r["rows"]] for r in records.values()])
    truth = bmag(y)
    for row in two.read(BO_FILE)["trials"]:
        i = list(records).index(row["tag"])
        np.testing.assert_allclose(truth[i].max(), row["worst"], rtol=1e-7)
    return records, x, y, captured


def groups(tags):
    names = {"wide": "extra_", "local": "test_", "BO": "bo_", **{k: k+"/" for k in SHIFTS}}
    return {name: [i for i, tag in enumerate(tags) if tag.startswith(prefix)] for name, prefix in names.items()}


def metrics(predicted, actual):
    """Rows in each draw are alternative QT settings. Select with PRFD alone."""
    predicted = np.atleast_2d(predicted)
    i = np.argmin(predicted, axis=-1)
    selected = actual[i]
    return dict(median_pick=float(np.median(selected)), p90_pick=float(np.quantile(selected, .9)),
                false_pass=float(np.mean(np.sum((predicted <= sw.LIMIT) & (actual > sw.LIMIT), axis=-1))),
                missed=float(np.mean(np.sum((predicted > sw.LIMIT) & (actual <= sw.LIMIT), axis=-1))))


def rank(scores, truth):
    return float(spearmanr(scores, truth).statistic)


def compare(tags, estimates, actual, eligible):
    """Use archived tracking constraints only in the separate quality-screened BO replay."""
    worst = actual.max(axis=-1)
    scores = estimates.max(axis=-1)
    ranking = {}
    for label, indices in groups(tags).items():
        s, y = scores[indices], worst[indices]
        ranking[label] = dict(n=len(indices), actual_pass=int(np.sum(y <= sw.LIMIT)),
                              rho=rank(s, y), best_possible=float(y.min()), **metrics(s, y))
    paths = {}
    for start in "BD":
        for source in dump.SOURCES:
            path = start+"_"+source
            indices = [tags.index(start)] + [tags.index(f"{path}_{f:g}") for f in dump.FRACTIONS[1:]]
            i = int(np.argmin(scores[indices]))
            paths[path] = dict(fraction=dump.FRACTIONS[i], actual=float(worst[indices[i]]))
    picked = min(eligible, key=lambda i: scores[i])
    raw = min(groups(tags)["BO"], key=lambda i: scores[i])
    return dict(groups=ranking, paths=paths, bo_pick=tags[picked], bo_actual=float(worst[picked]),
                raw_pick=tags[raw], raw_quality_ok=raw in eligible)


def stress(inputs, model, errors, std, actual, eligible, reference, holdout, trials):
    noisy = predict(inputs+std*errors, model).max(axis=-1)
    picks = np.array(eligible)[np.argmin(noisy[:, eligible], axis=1)]
    raw = np.array(trials)[np.argmin(noisy[:, trials], axis=1)]
    return dict(**metrics(noisy[:, holdout], actual[holdout]),
                bo_median=float(np.median(actual[picks])), bo_p90=float(np.quantile(actual[picks], .9)),
                raw_rejected=float(np.mean(~np.isin(raw, eligible))),
                bo_exact=float(np.mean(picks == reference)))


def control(records, indices, target, inverse):
    """Uncalibrated beam-matrix reconstruction using the same settings."""
    energy = chain.MASS_MEV*(np.hypot(records["D"]["pc"], 1.)-1)
    values = []
    for r in records.values():
        rows = [r["rows"][i] for i in indices]
        pair = dump.reconstruct(rows, "image", energy, inverse, target)
        values.append(pair if pair else [np.nan]*2)
    return np.array(values)


def report(root, base):
    ref = two.read(base/"report.json")
    target = sw.target_at(ref, "QT06")
    records, x, y, captured = load(root, base, target)
    tags = list(records)
    anchor = records["B"]
    train = np.array([tag.startswith("train_") for tag in tags])
    designs = design(x[train], y[train], captured[train], anchor["pitch_mm"])
    truth = bmag(y)
    actual = truth.max(axis=-1)
    indices = groups(tags)
    holdout = indices["wide"]+indices["local"]+indices["BO"]
    eligible = [tags.index("B")]+[tags.index(row["tag"]) for row in two.read(BO_FILE)["trials"]
                                  if not row["violations"]]
    reference = min(eligible, key=lambda i: actual[i])
    rng = np.random.default_rng(725)
    noise = rng.normal(size=(REPEATS, len(tags), len(GRID), 2))
    repeated = np.stack([noise, rng.normal(size=noise.shape), rng.normal(size=noise.shape)])
    summary = dict(grid=GRID, train=TRAIN, noise=NOISE, repeats=REPEATS, limit=sw.LIMIT,
                   target={p: dict(beta=t.beta, alpha=t.alpha) for p, t in target.items()},
                   shifts=SHIFTS, designs=designs, results={}, controls={},
                   tracking=compare(tags, truth, truth, eligible), quality_best=tags[reference],
                   **{k: anchor[k] for k in ("pc", "count", "pitch_mm", "fingerprint")})
    output, predictions = [], {}
    for name, model in designs.items():
        idx = model["indices"]
        inputs = x[:, idx]
        estimated = predictions[name] = predict(inputs, model)
        checked = compare(tags, estimated, truth, eligible)
        checked["stress"] = {str(std): stress(inputs, model, noise[:, :, idx], std, actual, eligible,
                                              reference, holdout, indices["BO"]) for std in (.005, NOISE, .02)}
        if len(idx) in (2, 3, 6):
            errors = repeated[:6//len(idx)].mean(axis=0)[:, :, idx]
            checked["six_images"] = stress(inputs, model, errors, NOISE, actual, eligible, reference,
                                           holdout, indices["BO"])
        summary["results"][name] = checked
        pred = estimated[holdout].max(axis=-1)
        obs = actual[holdout]
        error = estimated[holdout]-truth[holdout]
        output.append(dict(method=name, points=len(idx), optics=" ".join(map(str, idx)),
                           min_capture=float(captured[~train][:, idx].min()),
                           min_rms_px=float(np.exp(x[~train][:, idx].min())/anchor["pitch_mm"]),
                           mae_x=float(np.mean(abs(error[:, 0]))), mae_y=float(np.mean(abs(error[:, 1]))),
                           **{label: r["rho"] for label, r in checked["groups"].items()},
                           **metrics(pred, obs), bo_pick=checked["bo_pick"], bo_actual=checked["bo_actual"],
                           noise_false_pass=checked["stress"][str(NOISE)]["false_pass"],
                           noise_bo_p90=checked["stress"][str(NOISE)]["bo_p90"]))
    with tempfile.TemporaryDirectory(dir=root) as tmp:
        model = chain.isolated_model(Path(tmp), line_name="ALL_DUMP")
        if model.fingerprint != anchor["fingerprint"]:
            raise ValueError("Different dump model")
        inverse = model._map(sw.match.Point("QDU01"), dump.steps.END,
                             chain.MASS_MEV*(np.hypot(anchor["pc"], 1.)-1), {})
    for name in ("QDU01_3", "QDU02_3", "QDU02_4", "joint_3", "joint_6"):
        idx = designs[name]["indices"]
        direct = control(records, idx, target, inverse)
        delta = x[:, idx]-x[tags.index("D"), idx]
        curve = np.sqrt(np.mean(delta**2, axis=(1, 2)))
        controls = summary["controls"][name] = {}
        for label, ids in indices.items():
            valid = [i for i in ids if np.isfinite(direct[i]).all()]
            controls[label] = dict(valid=len(valid), curve_rho=rank(curve[ids], actual[ids]),
                                   direct_rho=rank(direct[valid].max(axis=1), actual[valid]) if len(valid)>1 else None,
                                   direct_mae=float(np.mean(abs(direct[valid].max(axis=1)-actual[valid]))) if valid else None)
    rows = []
    for i, tag in enumerate(tags):
        row = dict(tag=tag, **records[tag]["k1"], actual_x=truth[i, 0], actual_y=truth[i, 1])
        for name, values in predictions.items():
            row[name+"_x"], row[name+"_y"] = values[i]
        rows.append(row)
    two.fb.save(root/"summary.json", summary)
    sw.env.write_table(root/"methods.csv", output)
    sw.env.write_table(root/"estimates.csv", rows)
    plot(root, summary)
    return summary


def plot(root, summary):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(1, 3, figsize=(12, 3.8), layout="constrained")
    for method, color in (("QDU01", "#50699b"), ("QDU02", "#cb701d"), ("joint", "#008570")):
        series = [summary["results"][f"{method}_{i}"] for i in range(1, MAX_POINTS+1)]
        axes[0].plot(range(1, MAX_POINTS+1), [r["groups"]["BO"]["rho"] for r in series],
                     "o-", color=color, label=method)
        axes[1].plot(range(3), [100*r["six_images"]["bo_exact"] for r in series if "six_images" in r],
                     "o-", color=color)
        axes[2].plot([-.1, 0, .1], [series[2]["groups"][k]["rho"] for k in ("minus", "local", "plus")],
                     "o-", color=color)
    axes[0].set(title="24 BO trials · nominal", xlabel="Number of optics settings",
                ylabel="Rank correlation", xticks=range(1, MAX_POINTS+1), ylim=(.72, 1.02))
    axes[0].legend(frameon=False, fontsize=9)
    axes[1].set(title="Six images · 1% width error", xlabel="Settings × images per setting",
                ylabel="Best feasible point selected (%)", ylim=(0, 65))
    axes[1].set_xticks(range(3), ["2 × 3", "3 × 2", "6 × 1"])
    axes[2].set(title="16 local trials · 3 settings", xlabel="Momentum shift (%)",
                ylabel="Rank correlation", xticks=[-.1, 0, .1], ylim=(-.5, 1.05))
    axes[2].axhline(0, color="0.6", ls="--", lw=.8)
    for ax in axes:
        ax.spines[["top", "right"]].set_visible(False)
        ax.grid(alpha=.18)
    fig.savefig(root/"joint.png", dpi=165)
    plt.close(fig)


def run(output, base, jobs):
    output.mkdir(parents=True, exist_ok=True)
    root = Path(tempfile.mkdtemp(prefix="half_joint_v11_", dir=output.resolve()))
    print(root, flush=True)
    if base is None:
        base = two.run(root)
    with ProcessPoolExecutor(max_workers=jobs) as pool:
        list(pool.map(partial(scan, base=base, root=root), cases(base)))
        scan_shifted(base, root, pool)
    report(root, base)
    return root


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base", type=Path, help="Existing two-stage validation directory")
    parser.add_argument("--output", type=Path, default=Path(tempfile.gettempdir()))
    parser.add_argument("--jobs", type=int, default=4)
    args = parser.parse_args()
    run(args.output, args.base, args.jobs)
