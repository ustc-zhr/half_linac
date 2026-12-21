#!/usr/bin/env python3
"""V3.19. Paired offline error attribution for the QT02 three-screen reconstruction."""
import argparse
from concurrent.futures import ProcessPoolExecutor
import csv
from functools import partial
from pathlib import Path
import sys
import tempfile

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from scripts import validate_matching_window as window

order, prev = window.order, window.prev
study, scan, prior, chain = order.study, order.scan, order.prior, order.chain
SEQ = order.ORDERS["interleaved"]
Q = prev.BASE["radii"]["interleaved_fit"]
NEW = "holdout"
SEED = 319000
SPLITS = (*order.SPLITS, NEW)
WIDTH_PCT = (0., .025, .05, .1, .2)
REPEATS = 8


def jobs(parents, scans):
    tasks = order.tasks(parents, scans)
    groups = [t[3] for t in tasks if t[2] == "combined"]
    extra = [(parents, scans, NEW, group, SEED+i) for i, group in enumerate(groups)]
    return tasks+extra


def inputs(task):
    source, _, split, group, seed = task
    base, pc, target, state = study.parent(source, group)
    beam, bias, drift, _ = order.beam_for_split(base, pc, "combined" if split == NEW else split, seed)
    return beam, pc, target, state, bias, drift


def schedules(beam, drift, seed, curved):
    samples = {"frozen": beam}
    for mode in (("linear", "curved") if curved else ("linear",)):
        for slot, step in enumerate(order.trajectory(drift, seed, mode == "curved")):
            if slot == len(SEQ)-1 or (mode == "curved" and slot == 0):
                continue
            samples[mode+str(slot)] = study.drifted(beam, step, 1.)
    return samples


def sample_label(mode, slot):
    if slot == len(SEQ)-1 or mode == "frozen":
        return "frozen"
    return ("linear" if slot == 0 else mode)+str(slot)


def screen_values(xy, geom):
    """Evaluate the original RMS image algorithm on one particle-ID block."""
    pitch = geom.pixel_width_mm
    x, y = (n*pitch/2 for n in geom.shape)
    hist, *_ = np.histogram2d(*xy, bins=geom.shape, range=[[-x*.001, x*.001], [-y*.001, y*.001]])
    _, fit = chain.analyze_raw_beam_image(
        hist.T.ravel(), pixel_shape=geom.shape, extent=(-x, x, -y, y), flip_y=geom.flip_y,
        analyzer=partial(chain.analyze_beam_image, method="RMS moments"))
    if not fit.valid or geom.model_to_image_x_sign != 1:
        raise ValueError("Invalid image")
    scale = (geom.shape[0]-1)/geom.shape[0]
    var = (fit.sigx_mm*scale)**2-pitch**2/12
    if var <= 0:
        raise ValueError("Unresolved spot")
    return [xy[0].mean()*1000, xy[0].std()*1000, fit.x_projection.center*scale,
            np.sqrt(var), hist.sum()/len(xy[0])]


def track(task, root):
    split, seed = task[2], task[-1]
    curved = split in ("combined", NEW)
    beam, pc, target, state, bias, drift = inputs(task)
    actual = study.with_bias(state, bias)
    section = dict(actual, control=dict(actual["control"], matrix_output={}))
    samples = schedules(beam, drift, seed, curved)
    context = chain.load_app_context("emit_measure", machine_id="half", control_backend="vm")
    geoms = {n: chain.resolve_element_image_geometry(context, n, "vm") for n in order.SCREENS}
    modes = ("frozen", "linear", "curved") if curved else ("frozen", "linear")
    readings = {}
    with tempfile.TemporaryDirectory(dir=root) as tmp:
        work = Path(tmp)
        model = chain.isolated_model(work, line_name="ALL_ESA")
        model.assert_unchanged(prev.BASE["model"])
        # All elements in the restarted section are static and independent of charge.
        # Batch only snapshots at the same QT02 strength and split by particleID.
        for index, k in enumerate(study.GRID):
            slots = [i for i, point in enumerate(SEQ) if point == index]
            keys = list(dict.fromkeys(sample_label(m, i) for m in modes for i in slots))
            batched = np.hstack([samples[key] for key in keys])
            prior.v2.write_beam(work/"QT02.out", batched)
            point = work/str(index)
            chain.track_segment(model, section, point, "QT02", order.SCREENS, k+bias["QT02"], pc)
            for name, geom in geoms.items():
                xy = window.acc.coordinates(point/(name+".out"), batched.shape[1])
                for key, block in zip(keys, np.split(xy, len(keys), axis=1), strict=True):
                    readings[key, index, name] = screen_values(block, geom)
        if split == NEW:
            truth = []
            for j, offset in enumerate(study.OFFSETS):
                _, sig, _ = prior.track(model, scan.shift(actual, offset), work/f"end{j}", beam, pc)
                truth.append(prior.moments(sig[-1, :2, :2], pc, target, "x")["x_bmag"])
        else:
            record = prev.load_case(task)[0]
            truth = record["truth"]
    arrays = {m: np.array([readings[sample_label(m, i), index, n]
                           for i, index in enumerate(SEQ) for n in order.SCREENS]) for m in modes}
    if split != NEW:
        original = order.observe(record, SEQ, curved)
        np.testing.assert_allclose(noisy(arrays[modes[-1]][:, 2:4], seed), original, rtol=0., atol=1.e-11)
    np.savez(root/f"scans_{seed}.npz", **arrays, truth=truth)
    print("tracked", seed, flush=True)


def noisy(values, seed, center=True, width_pct=.1, trial=0):
    """Pair random draws across all noise amplitudes within each beam and repeat."""
    rng = np.random.default_rng([seed, 1] if trial == 0 else [seed, 319, trial])
    dx, scale = rng.normal(0., .001, (2, len(values)))
    result = values.copy()
    if center:
        result[:, 0] += dx
    result[:, 1] *= 1+scale*(width_pct/.1)
    return result


def quadratic_projection(coeff, p):
    """Fit a mid-scan excursion in addition to the linear endpoint drift."""
    means, forms = coeff
    t = np.repeat(np.linspace(1., 0., len(SEQ)), len(order.SCREENS))
    basis = np.column_stack([t, 4*t*(1-t)])
    move = basis@p[7:].reshape(2, 3)
    local = np.tile(p[:7], (len(t), 1))
    local[:, :2] += move[:, :2]
    local[:, 2:] *= 1+move[:, 2:]
    width_grad = (forms@local[:, :, None])[:, :, 0]
    width = np.sqrt(np.maximum((local*width_grad).sum(axis=1), 1.e-24))
    jac = np.stack([means, width_grad/width[:, None]], axis=1)
    change = np.concatenate((jac[:, :, :2], (jac[:, :, 2:]@p[2:7])[:, :, None]), axis=2)
    jac[:, :, 2:] *= 1+move[:, None, 2:]
    extra = (basis[:, None, :, None]*change[:, :, None, :]).reshape(len(t), 2, 6)
    pred = np.column_stack([(means*local).sum(axis=1), width])
    return pred, np.concatenate([jac, extra], axis=2)


def reconstruct(coeff, values, quadratic=False):
    from scipy.optimize import least_squares
    p, result = order.fit_order(coeff, values, True)
    if quadratic:
        def residual(params):
            return (quadratic_projection(coeff, params)[0]-values).ravel()

        result = least_squares(residual, np.r_[result.x, 0., 0., 0.], method="lm",
                               jac=lambda x: quadratic_projection(coeff, x)[1].reshape(-1, 13),
                               ftol=1.e-10, xtol=1.e-10, gtol=1.e-10, max_nfev=800)
        p = result.x[:7]
    _, cov, _ = scan.unpack(p)
    ratio = (p[4]*p[6])**2/np.linalg.det(cov)
    valid = bool(result.success and np.isfinite(ratio) and ratio >= 1.e-6)
    return p, valid, float(np.sqrt(np.mean(result.fun**2))*1000)


def inlet(beam, delta):
    """Known moments for the model-only diagnostic, in mm and mrad."""
    u = beam[:2]*1000
    z = (delta-delta.mean())/delta.std()
    b = (u-u.mean(axis=1, keepdims=True))@z/len(z)
    l = np.linalg.cholesky(np.cov(u, bias=True)-np.outer(b, b))
    return np.r_[u.mean(axis=1), b, l[0, 0], l[1, :]]


def paired(state, beam, delta, pc, target):
    """Retain individual particle associations as a transport diagnostic."""
    values = []
    for offset in study.OFFSETS:
        maps = dict(prior.chromatic_maps(scan.shift(state, offset), "x", delta))
        out = np.einsum("nij,jn->in", maps["QT06"], beam[:2])
        values.append(prior.moments(np.cov(out, bias=True), pc, target, "x")["x_bmag"])
    return values


def cases(data):
    current = data["curved"] if "curved" in data else data["linear"]
    for when, a in (("drift", current), ("fixed", data["frozen"])):
        for kind, values in (("pixel", a[:, 2:4]), ("particle", a[:, :2])):
            yield when+"_"+kind+"_noise", noisy(values, data["seed"]), False
            yield when+"_"+kind+"_clean", values, False
    values = current[:, 2:4]
    yield "center_noise", noisy(values, data["seed"], width_pct=0.), False
    yield "width_noise", noisy(values, data["seed"], center=False), False
    yield "linear_only", data["linear"][:, :2], False
    yield "quadratic", noisy(values, data["seed"]), True
    yield "quadratic_clean", current[:, :2], True


def sensitivity(data, coeff, forms, pc, target):
    """Change only the fractional RMS error, retaining the same draw at each level."""
    samples = []
    for trial in range(REPEATS):
        for width in WIDTH_PCT:
            values = noisy(data["curved"][:, 2:4], data["seed"], width_pct=width, trial=trial)
            for quadratic in (False, True):
                p, valid, _ = reconstruct(coeff, values, quadratic)
                samples.append(dict(trial=trial, width_pct=width, quadratic=quadratic, valid=valid,
                                    pred=order.predict(forms, p, pc, target)))
    return samples


def analyze(task, root, observations):
    beam, pc, target, state, bias, _ = inputs(task)
    actual = study.with_bias(state, bias)
    split, seed = task[2], task[-1]
    with np.load(observations/f"scans_{seed}.npz") as raw:
        data = dict(raw, seed=seed)
    if ("curved" in data) != (split in ("combined", NEW)):
        raise ValueError("Incompatible drift profile")
    delta = beam[5]/pc-1
    sorted_delta = np.sort(delta)
    rows, sweep = [], []

    def record(name, pred, valid=True, residual=None):
        _, _, _, decisions = window.envelope([dict(pred=pred, valid=valid)], Q)
        rows.append(dict(method=name, valid=valid, residual=residual, pred=pred, decisions=decisions))

    for source, model, grid in (("command", state, study.GRID), ("actual", actual, study.GRID+bias["QT02"])):
        coeff = order.ordered(scan.coefficients(model, grid, sorted_delta), SEQ)
        forms = order.exit_forms(model, sorted_delta)
        for name, values, quadratic in cases(data):
            p, valid, residual = reconstruct(coeff, values, quadratic)
            record(source+"_"+name, order.predict(forms, p, pc, target), valid, residual)
        if source == "actual":
            if "curved" in data:
                sweep = sensitivity(data, coeff, forms, pc, target)
            params = inlet(beam, delta)
            record("known_moments", order.predict(forms, params, pc, target))
            transverse = np.linalg.cholesky(np.cov(beam[:2]*1000, bias=True))
            independent = np.r_[params[:2], 0., 0., transverse[np.tril_indices(2)]]
            record("uncorrelated", order.predict(forms, independent, pc, target))
            record("paired", paired(model, beam, delta, pc, target))
            # Self-consistency control. Compare the inverse with its own forward prediction.
            y = scan.project(coeff, params)[0]
            estimate, valid, residual = reconstruct(coeff, y)
            record("model_closure", order.predict(forms, estimate, pc, target), valid, residual)
    result = dict(split=split, seed=seed, truth=data["truth"].tolist(), estimates=rows, sweep=sweep,
                  min_fraction=float(min(data[m][:, 4].min() for m in data if m not in ("seed", "truth"))))
    prev.two.fb.save(root/f"results_{seed}.json", result)
    print("fit", seed, flush=True)


def replay(records):
    path = prev.ASSETS/"half_matching_window_strengths.csv"
    with path.open() as stream:
        old = {(int(r["seed"]), r["strengths"]): r for r in csv.DictReader(stream)}
    for r in records:
        if r["split"] == NEW:
            continue
        for source in ("command", "actual"):
            reference = old.pop((r["seed"], source))
            e = r["index"][source+"_drift_pixel_noise"]
            if r["split"] != reference["split"] or e["decisions"] != reference["decisions"]:
                raise ValueError("Inconsistent V3.18 replay")
            for key, values in (("pred", e["pred"]), ("truth", r["truth"])):
                expected = [float(reference[f"{key}_{i}"]) for i in range(len(study.OFFSETS))]
                np.testing.assert_allclose(values, expected, rtol=0., atol=1.e-9)
    if old:
        raise ValueError("Incomplete V3.18 replay")


def metrics(truth, predicted, valid, q):
    z = np.sqrt(np.maximum(predicted-1, 0))
    ztrue = np.sqrt(np.maximum(truth-1, 0))
    err = np.abs(predicted-truth)
    counts = prev.counts(predicted, truth, valid, q)
    return dict(true_pass=int((truth <= study.LIMIT).sum()), invalid=int((~valid).sum()),
                median=np.median(err), p90=np.quantile(err, .9),
                covered_beams=int((valid & (np.max(abs(z-ztrue), axis=1) <= q)).sum()),
                point_fp=int(((predicted <= study.LIMIT) & (truth > study.LIMIT) & valid[:, None]).sum()),
                point_fn=int(((predicted > study.LIMIT) & (truth <= study.LIMIT) & valid[:, None]).sum()),
                **counts)


def summarize(records):
    methods = list(records[0]["index"])
    if any(list(r["index"]) != methods for r in records):
        raise ValueError("Different methods across beams")
    summary, checks = [], []
    for split in SPLITS:
        group = [r for r in records if r["split"] == split]
        if len(group) != 48 or len({r["seed"] for r in group}) != len(group):
            raise ValueError("Expected 48 different beams")
        truth = np.array([r["truth"] for r in group])
        for method in methods:
            fits = [r["index"][method] for r in group]
            pred = np.array([e["pred"] for e in fits])
            valid = np.array([e["valid"] for e in fits])
            residual = [e["residual"] for e in fits if e["residual"] is not None]
            result = metrics(truth, pred, valid, Q)
            if method == "model_closure":
                # This is a numerical self-test, not a prediction of the tracked beam.
                expected = np.array([r["index"]["known_moments"]["pred"] for r in group])
                checks.append(dict(split=split, max_closure_error=float(np.max(abs(pred-expected))),
                                   invalid=result["invalid"], min_in_frame=min(r["min_fraction"] for r in group)))
            else:
                summary.append(dict(split=split, method=method,
                                    median_residual_um=np.median(residual) if residual else None, **result))
    return summary, checks


def width_summary(records):
    rows = []
    for split in ("combined", NEW):
        group = [r for r in records if r["split"] == split]
        truth = np.array([r["truth"] for r in group])
        for fits in zip(*(r["sweep"] for r in group), strict=True):
            key = {(f["trial"], f["width_pct"], f["quadratic"]) for f in fits}
            if len(key) != 1:
                raise ValueError("Misaligned noise sweep")
            trial, width, quadratic = key.pop()
            pred = np.array([e["pred"] for e in fits])
            valid = np.array([e["valid"] for e in fits])
            if trial == 0 and width == .1:
                name = "actual_quadratic" if quadratic else "actual_drift_pixel_noise"
                np.testing.assert_allclose(pred, [r["index"][name]["pred"] for r in group], atol=1.e-12, rtol=0.)
            rows.append(dict(split=split, trial=trial, width_pct=width, quadratic=int(quadratic),
                             **metrics(truth, pred, valid, Q)))
    if len(rows) != 4*REPEATS*len(WIDTH_PCT):
        raise ValueError("Incomplete noise sweep")
    return rows


def report(root):
    records = []
    for _, _, split, _, seed in jobs(None, None):
        r = prev.two.read(root/f"results_{seed}.json")
        if r["seed"] != seed or r["split"] != split:
            raise ValueError("Unexpected seed or split")
        r["index"] = {e["method"]: e for e in r["estimates"]}
        records.append(r)
    replay(records)
    summary, checks = summarize(records)
    widths = width_summary(records)
    window.write_table(root/"widths.csv", widths)
    window.write_table(root/"comparison.csv", summary)
    subset = ("command_drift_pixel_noise", "command_quadratic", "actual_drift_pixel_noise", "actual_quadratic",
              "actual_fixed_particle_clean", "actual_drift_particle_clean", "paired")
    details = []
    for r in records:
        for label, e in r["index"].items():
            if (label in subset or r["seed"] == 312174) and label != "model_closure":
                details.append(dict(split=r["split"], seed=r["seed"], method=label, valid=int(e["valid"]),
                                    decisions=e["decisions"], residual_um=e["residual"],
                                    **{f"pred_{i}": p for i, p in enumerate(e["pred"])},
                                    **{f"truth_{i}": t for i, t in enumerate(r["truth"])}))
    window.write_table(root/"predictions.csv", details)
    prev.two.fb.save(root/"report.json", dict(checks=checks, radius=Q, limit=study.LIMIT, sequence=SEQ,
                                             offsets=study.OFFSETS, model=prev.BASE["model"],
                                             holdout_seed=SEED, baseline=prev.two.study.digest(
                                                 prev.ASSETS/"half_matching_window_strengths.csv")))
    return summary, widths


def plot(root, summary, widths):
    from matplotlib.figure import Figure
    fig = Figure(figsize=(12, 8), layout="constrained")
    (effects, example), (first, second) = fig.subplots(2, 2)
    colors = ("#285d9c", "#008378")
    for ax, title in zip((effects, example, first, second), (
            "A   Paired changes to the measurement", "B   QT06 at −0.02 m⁻², seed 312174",
            "C   Width noise, original combined sample", "D   Width noise, new combined sample")):
        ax.set_title(title, weight="bold", loc="left", pad=10)
        ax.spines[["top", "right"]].set_visible(False)
        ax.set_axisbelow(True)
    methods = ("command_drift_pixel_noise", "actual_drift_pixel_noise", "actual_drift_pixel_clean",
               "actual_drift_particle_clean", "actual_fixed_particle_clean")
    labels = ("Command, pixels + noise", "Actual, pixels + noise", "Actual, pixels",
              "Actual, particles", "Actual, particles, fixed beam")
    y = np.arange(len(labels))
    for i, (split, name) in enumerate((("combined", "Original"), (NEW, "New"))):
        values = {r["method"]: r["p90"] for r in summary if r["split"] == split}
        effects.barh(y+(i-.5)*.36, [values[k] for k in methods], height=.35, color=colors[i], label=name)
    effects.set(yticks=y, yticklabels=labels, xlabel="P90 |Bmag prediction − tracking|",
                xticks=np.arange(0., .021, .005))
    effects.invert_yaxis()
    effects.grid(axis="x", alpha=.25)
    effects.legend(frameon=False, loc="lower right")
    case = prev.two.read(root/"results_312174.json")
    j = study.OFFSETS.index(-.02)
    values = {e["method"]: e["pred"][j] for e in case["estimates"]}
    x = np.arange(6)
    example.plot(x, [values[k] for k in (*methods, "actual_quadratic")], "o", color=colors[0], ms=8)
    example.axhline(case["truth"][j], color=colors[1], label="Tracking")
    example.axhline(study.LIMIT, color="#c26222", ls="--", label="Threshold")
    example.set(xticks=x, xticklabels=["Cmd", "Actual", "No noise", "Particles", "Fixed", "Quadratic"],
                ylabel="Predicted Bmag", ylim=(1.004, 1.032))
    example.tick_params(axis="x", labelrotation=20)
    example.legend(frameon=False, loc="upper right")
    for split, ax in (("combined", first), (NEW, second)):
        for mode, label in enumerate(("Linear drift", "Quadratic drift")):
            points = [[r["p90"] for r in widths if r["split"] == split and r["quadratic"] == mode
                       and r["width_pct"] == level] for level in WIDTH_PCT]
            low, mid, high = np.percentile(points, [0, 50, 100], axis=1)
            ax.fill_between(WIDTH_PCT, low, high, color=colors[mode], alpha=.14)
            ax.plot(WIDTH_PCT, mid, marker=("o", "^")[mode], label=label, color=colors[mode])
        ax.set(xlabel="Added relative RMS width noise (%)", ylabel="P90 |Bmag prediction − tracking|",
               xticks=WIDTH_PCT, xticklabels=["0", "0.025", "0.05", "0.1", "0.2"], ylim=(0, .034))
        ax.legend(frameon=False, loc="upper left")
        ax.grid(axis="y", alpha=.25)
    fig.suptitle("HALF   /   QT06 error sources     ·     Full entrance momentum spectrum",
                 weight="bold", size=15)
    fig.savefig(root/"comparison.png", dpi=140)


def run(output, parents, source, observations, workers):
    output.mkdir(parents=True, exist_ok=True)
    root = Path(tempfile.mkdtemp(prefix="half_v319_", dir=output.resolve()))
    print("Output", root, flush=True)
    with ProcessPoolExecutor(max_workers=workers) as pool:
        if parents is None:
            if source is not None and (source/"stages").is_dir():
                parents = source
            else:
                parents = root
                study.prepare(root, pool)
        tasks = jobs(parents, source or root)
        if observations is None:
            if source is None:
                list(pool.map(order.simulate, order.tasks(parents, root)))
            list(pool.map(partial(track, root=root), tasks))
        list(pool.map(partial(analyze, root=root, observations=observations or root), tasks))
    plot(root, *report(root))
    return root


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=Path(tempfile.gettempdir()))
    parser.add_argument("--source", type=Path, help="Reuse V3.12 scans and QT06 truth")
    parser.add_argument("--parents", type=Path, help="Reuse V3.11 upstream inputs")
    parser.add_argument("--observations", type=Path, help="Reuse V3.19 paired three-screen runs")
    parser.add_argument("--jobs", type=int, default=4)
    args = parser.parse_args()
    run(args.output, args.parents, args.source, args.observations, args.jobs)
