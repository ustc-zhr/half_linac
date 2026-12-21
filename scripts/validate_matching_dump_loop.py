#!/usr/bin/env python3
"""V1.2. Closed-loop QT06 BO using a frozen PRFD calibration and independent audit."""
import argparse
from concurrent.futures import ProcessPoolExecutor
from functools import partial
import math
from pathlib import Path
import sys
import tempfile

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from scripts import validate_matching_dump_joint as joint
from half_linac.src.apps.emit_measure.algorithms import emittance_bo, matching_blackbox as bb

dump, two, chain, sw = joint.dump, joint.two, joint.chain, joint.sw
QT = joint.QT
CALIBRATION = dump.ASSETS/"half_matching_dump_joint.json"
SEEDS = (17, 29, 43, 71, 101)
BUDGET = 26  # includes baseline and any initial suggestion
RADIUS = .02
# Centre as a fraction of the linear correction, feedback source, log-width noise.
ARMS = {
    "tracking_current": (0., None, 0.),
    "tracking_half": (.5, None, 0.),
    "tracking_linear": (1., None, 0.),
    "measurement": (0., "QDU02_4", 0.),
    "hybrid_half": (.5, "QDU02_4", 0.),
    "hybrid_linear": (1., "QDU02_4", 0.),
    "joint_linear": (1., "joint_3", 0.),
    "noisy_current": (0., "QDU02_4", .01),
    "noisy_half": (.5, "QDU02_4", .01),
    "noisy_linear": (1., "QDU02_4", .01),
    "joint_half": (.5, "joint_3", 0.),
    "noisy_joint_half": (.5, "joint_3", .01),
}


def inputs(base):
    calibration = two.read(CALIBRATION)
    r, _ = sw.match.load_result(base/"second/QT/solution.json")
    snapshot = two.read(joint.BO_FILE)
    for key in ("current", "suggested"):
        if {n: r.magnets[n][key] for n in QT} != snapshot["current" if key == "current" else "linear"]:
            raise ValueError("Linear match differs from V1.1 calibration")
    if (r.request["target"] != dict(element="QT06", edge="exit")
            or any(not math.isclose(calibration["target"][p][key], getattr(t, key), rel_tol=1e-12)
                   for p, t in r.target_twiss.items() for key in ("beta", "alpha"))
            or 1+r.request["tolerance"] != calibration["limit"]):
        raise ValueError("Target differs from V1.1 calibration")
    limits = {n: sw.match.MagnetLimit(**r.request["magnets"][n]).bounds(snapshot["current"][n]) for n in QT}
    return calibration, r.target_twiss, snapshot["current"], snapshot["linear"], limits, r.request["envelope_m"]


def search(current, center, limits, seed, feedback, *, budget=None, prepare_point=None):
    """The optimizer receives only two observed Bmag values, including for final selection."""
    if budget is None:
        budget = BUDGET
    start = np.array([center[n] for n in QT])
    lo, hi = np.array([limits[n] for n in QT]).T
    low, high = np.maximum(lo, start-RADIUS), np.minimum(hi, start+RADIUS)
    if not np.all((low <= start) & (start <= high) & (low < high)):
        raise ValueError("Invalid local search center")
    rows = []

    def sample(point):
        values = np.array(point, dtype=float)
        if rows and not np.all((values >= low-1e-12) & (values <= high+1e-12)):
            raise ValueError("BO point outside local bounds")
        if not np.all((values >= lo) & (values <= hi)):
            raise ValueError("K1 outside matching limits")
        k = dict(zip(QT, map(float, values)))
        observed = np.asarray(feedback(k))
        if observed.shape != (2,) or not np.all(np.isfinite(observed) & (observed >= 1-1e-9)):
            raise ValueError("Invalid feedback")
        rows.append(dict(k1=k, observed=observed.tolist(), score=float(max(observed))))
        return math.log(rows[-1]["score"])

    score = sample([current[n] for n in QT])
    if current != center:
        score = sample(start)
    emittance_bo.optimize_currents(sample, low, high, start, budget-len(rows), initial_samples=7,
                                    exploration=.0001, random_seed=seed, seed_observations=[(start, score, ())],
                                    prepare_point=prepare_point)
    if len(rows) != budget:
        raise ValueError("Unequal evaluation budgets")
    return rows, min(range(len(rows)), key=lambda i: rows[i]["score"])


def image_rows(model, folder, state, pc, count, geometry, optics):
    x, y = np.array(geometry.shape)*geometry.pixel_width_mm/2
    rows = []
    for i, (a, b) in enumerate(optics):
        state["lattice"]["QDU02"]["K1"] = str(b)
        point = folder/str(i)
        chain.track_segment(model, state, point, "QDU01", ["PRFD"], a, pc)
        end = chain.columns(point/"point.cen", ("ElementName", "Particles"))
        if end["ElementName"][-1] != "PRFD" or end["Particles"][-1] != count:
            raise ValueError("Unexpected PRFD route or particle loss")
        raw = chain._load_watch_image_from_sdds(point/"PRFD.out", pixel_shape=geometry.shape,
                                                pixel_width_mm=geometry.pixel_width_mm)
        fit = chain.fit_beam_image(raw.reshape(geometry.shape[::-1]), extent=(-x, x, -y, y),
                                   method="RMS moments")
        if not fit.valid:
            raise ValueError("PRFD image fit failed")
        rows.append(dict(k=a, qdu02=b, image=[fit.sigx_mm, fit.sigy_mm], captured=float(raw.sum()/count)))
    return rows


def observe(rows, design, noise, rng):
    measured = []
    for row in rows:
        widths = np.array(row["image"])*np.exp(rng.normal(0, noise, 2))
        measured.append(dict(k=row["k"], qdu02=row["qdu02"], image=widths.tolist()))
    return joint.score_images(measured, design), measured


def trial(task, base, root, *, budget=None, prepare_point=None, width_noise=None):
    arm, seed = task
    fraction, method, noise = ARMS[arm]
    if width_noise is not None:
        if not method or not math.isfinite(width_noise) or width_noise < 0:
            raise ValueError("Invalid PRFD noise")
        noise = width_noise
    cal, target, current, linear, limits, envelope = inputs(base)
    center = dump.steps.interpolate(current, linear, fraction)
    design = cal["designs"][method] if method else None
    rng = np.random.default_rng(8000+seed)
    context = chain.load_app_context("emit_measure", machine_id="half", control_backend="vm")
    geometry = chain.resolve_element_image_geometry(context, "PRFD", "real")
    audit = []
    with tempfile.TemporaryDirectory(dir=root) as tmp:
        model = chain.isolated_model(Path(tmp), line_name="ALL_DUMP")
        if model.fingerprint != cal["fingerprint"] or geometry.pixel_width_mm != cal["pitch_mm"]:
            raise ValueError("Calibration route or camera mismatch")

        def feedback(k):
            with tempfile.TemporaryDirectory(dir=tmp) as work:
                folder = Path(work)
                state, pc, count, truth = dump.start(model, base, k, folder)
                if count != cal["count"] or pc != cal["pc"]:
                    raise ValueError("Entrance beam differs from calibration")
                sig = chain.columns(folder/"tracking.sig", ("ElementName", "Sx", "Sy"))
                first = sig["ElementName"].index("QT01")-1
                end = sig["ElementName"].index("QT06")
                for p in "xy":
                    truth[p]["peak_mm"] = float(max(sig["S"+p][first:end+1])*1000)
                    truth[p]["bmag"] = sw.match.mismatch(
                        sw.match.TwissTarget(truth[p]["beta"], truth[p]["alpha"]), target[p])
                # dump.start already enforces source particle count at every boundary.
                record = dict(**truth, lost=0, particles=count)
                audit.append(record)
                if design is None:
                    return [truth[p]["bmag"] for p in "xy"]
                images = image_rows(model, folder, state, pc, count, geometry, design["optics"])
                estimate, measured = observe(images, design, noise, rng)
                record.update(images=images, measured=measured)
                return estimate

        rows, picked = search(current, center, limits, seed, feedback, budget=budget, prepare_point=prepare_point)
    # Unblind only after the selected index has been frozen.
    quality = bb.quality_limits(audit[0], envelope, .05)
    for row, stage in zip(rows, audit, strict=True):
        row.update(stage=stage, actual=max(stage[p]["bmag"] for p in "xy"),
                   violations=bb.assess(stage, quality)[1])
    record = dict(arm=arm, seed=seed, method=method, fraction=fraction, noise=noise,
                  picked=picked, rows=rows, quality=quality)
    two.fb.save(root/f"{arm}_{seed}.json", record)
    winner = rows[picked]
    print(arm, seed, picked, round(winner["score"], 5), round(winner["actual"], 5),
          winner["violations"], flush=True)


def simulate(root, base, jobs):
    tasks = [(arm, seed) for seed in SEEDS for arm in ARMS]
    with ProcessPoolExecutor(max_workers=jobs) as pool:
        list(pool.map(partial(trial, base=base, root=root), tasks))


def replay_candidate(chosen, base, root):
    """Independently replay a candidate from the original injector on the ESA route."""
    r, _ = sw.match.load_result(base/"second/QT/solution.json")
    with tempfile.TemporaryDirectory(dir=root) as tmp:
        folder = Path(tmp)
        model = chain.isolated_model(folder, line_name="ALL_ESA")
        model.assert_unchanged(r.model["fingerprint"])
        replay = two.fb.observe(base/"updated", folder/"replay", "QT", model, r, chosen["k1"])
    stage = chosen["stage"]
    if replay["lost"] != stage["lost"] or replay["entering"] != stage["particles"]:
        raise ValueError("Injector and local replay counts differ")
    errors = [abs(stage[p][metric]-replay[p][metric]) for p in "xy"
              for metric in ("bmag", "norm_um", "peak_mm")]
    np.testing.assert_allclose(errors, 0, atol=1e-8, rtol=0)
    return dict(k1=chosen["k1"], replay=replay)


def verify_winner(path, base):
    run = two.read(path)
    audit = replay_candidate(run["rows"][run["picked"]], base, path.parent)
    two.fb.save(path.with_suffix(".audit.json"), audit)
    print("Verified", path.stem, flush=True)


def validate(run, audit, setup, *, budget=BUDGET, seeds=SEEDS, width_noise=None):
    cal, target, current, linear, limits, envelope = setup
    fraction, method, noise = ARMS[run["arm"]]
    if width_noise is not None:
        noise = width_noise
    rows = run["rows"]
    if (len(rows) != budget or run["seed"] not in seeds
            or (run["fraction"], run["method"], run["noise"]) != (fraction, method, noise)):
        raise ValueError("Wrong search configuration")
    center = dump.steps.interpolate(current, linear, fraction)
    if rows[0]["k1"] != current or rows[int(bool(fraction))]["k1"] != center:
        raise ValueError("Inconsistent starting point")
    quality = bb.quality_limits(rows[0]["stage"], envelope, .05)
    rng = np.random.default_rng(8000+run["seed"])
    for i, row in enumerate(rows):
        k1, stage = row["k1"], row["stage"]
        if set(k1) != set(QT) or any(not limits[q][0] <= k1[q] <= limits[q][1] or
                                   (i and abs(k1[q]-center[q]) > RADIUS+1e-12) for q in QT):
            raise ValueError("Out-of-range archived point")
        bb.validate_metrics(stage, cal["count"])
        if stage["particles"] != cal["count"] or bb.assess(stage, quality)[1] != row["violations"]:
            raise ValueError("Inconsistent quality audit")
        actual = joint.bmag(np.array(joint.residuals(stage, target)))
        np.testing.assert_allclose(actual, [stage[p]["bmag"] for p in "xy"], atol=1e-11, rtol=0)
        observed = actual
        if method:
            observed, measured = observe(stage["images"], cal["designs"][method], noise, rng)
            if measured != stage["measured"]:
                raise ValueError("PRFD observation changed")
        np.testing.assert_allclose(observed, row["observed"], atol=1e-11, rtol=0)
        np.testing.assert_allclose([max(observed), max(actual)], [row["score"], row["actual"]],
                                   atol=1e-11, rtol=0)
    winner = min(rows, key=lambda r: r["score"])
    if rows[run["picked"]] is not winner or audit["k1"] != winner["k1"]:
        raise ValueError("Final selection differs from the observed minimum")
    replay = audit["replay"]
    for p in "xy":
        for metric in ("bmag", "norm_um", "peak_mm"):
            np.testing.assert_allclose(replay[p][metric], winner["stage"][p][metric], atol=1e-8, rtol=0)


def decision(run):
    """Report the chosen point, then diagnose whether a quality veto would have helped."""
    rows = run["rows"]
    chosen = rows[run["picked"]]
    accepted = [r for r in rows if not r["violations"]]
    screened = min(accepted, key=lambda r: r["score"])
    initial = min(rows[:7+int(bool(run["fraction"]))], key=lambda r: r["score"])
    stage = chosen["stage"]
    return dict(arm=run["arm"], seed=run["seed"], evaluation=run["picked"]+1,
                images=sum(len(r["stage"].get("images", [])) for r in rows),
                estimate=chosen["score"], actual=chosen["actual"], x=stage["x"]["bmag"], y=stage["y"]["bmag"],
                actual_pass=chosen["actual"] <= sw.LIMIT, predicted_pass=chosen["score"] <= sw.LIMIT,
                quality_ok=not chosen["violations"], joint_pass=not chosen["violations"] and chosen["actual"] <= sw.LIMIT,
                rejected_by=", ".join(chosen["violations"]), peak_x_mm=stage["x"]["peak_mm"],
                peak_y_mm=stage["y"]["peak_mm"], rejected_trials=len(rows)-len(accepted),
                design_actual=initial["actual"], design_pass=not initial["violations"] and initial["actual"] <= sw.LIMIT,
                veto_actual=screened["actual"], any_joint_pass=any(r["actual"] <= sw.LIMIT for r in accepted),
                **chosen["k1"])


def prefix_pass(rows, count):
    """Truncate a path without peeking at later proposals or using truth to select."""
    chosen = min(rows[:count], key=lambda r: r["score"])
    return not chosen["violations"] and chosen["actual"] <= sw.LIMIT


def aggregate(results):
    return dict(runs=len(results), median=float(np.median([r["actual"] for r in results])),
                minimum=min(r["actual"] for r in results), maximum=max(r["actual"] for r in results),
                optical=sum(r["actual_pass"] for r in results), quality=sum(r["quality_ok"] for r in results),
                passed=sum(r["joint_pass"] for r in results),
                false_optical=sum(r["predicted_pass"] and not r["actual_pass"] for r in results),
                missed_optical=sum(not r["predicted_pass"] and r["actual_pass"] for r in results),
                initial_pass=sum(r["design_pass"] for r in results),
                initial_median=float(np.median([r["design_actual"] for r in results])),
                veto_pass=sum(r["veto_actual"] <= sw.LIMIT for r in results),
                available=sum(r["any_joint_pass"] for r in results))


def report(root, base):
    setup = inputs(base)
    cal = setup[0]
    runs, choices, history = {}, [], []
    for arm in ARMS:
        for seed in SEEDS:
            path = root/f"{arm}_{seed}.json"
            run = two.read(path)
            if (run["arm"], run["seed"]) != (arm, seed):
                raise ValueError("Mismatched arm or seed")
            validate(run, two.read(path.with_suffix(".audit.json")), setup)
            choices.append(decision(run))
            runs[arm, seed] = run
            for i, row in enumerate(run["rows"]):
                stage = row["stage"]
                widths = [v for r in stage.get("measured", []) for v in r["image"]]
                history.append(dict(arm=arm, seed=seed, evaluation=i+1, chosen=i == run["picked"],
                                    estimated_x=row["observed"][0], estimated_y=row["observed"][1],
                                    actual_x=stage["x"]["bmag"], actual_y=stage["y"]["bmag"],
                                    peak_x_mm=stage["x"]["peak_mm"], peak_y_mm=stage["y"]["peak_mm"],
                                    emit_x_um=stage["x"]["norm_um"], emit_y_um=stage["y"]["norm_um"],
                                    rejected_by=", ".join(row["violations"]), **row["k1"],
                                    **{f"width_{j//2+1}_{'xy'[j%2]}_mm": v
                                       for j, v in enumerate(widths+[None]*(8-len(widths)))}))
    # Same seed, centre and initial Latin hypercube. Subsequent choices may diverge.
    for (arm, seed), run in runs.items():
        ref = {0.: "tracking_current", .5: "tracking_half", 1.: "tracking_linear"}[ARMS[arm][0]]
        end = 7+int(bool(ARMS[arm][0]))
        for a, b in zip(run["rows"][:end], runs[ref, seed]["rows"][:end]):
            if a["k1"] != b["k1"] or a["actual"] != b["actual"]:
                raise ValueError("Initial designs are not paired")
    results = {arm: aggregate([r for r in choices if r["arm"] == arm]) for arm in ARMS}
    for arm, stats in results.items():
        stats["passes_by_budget"] = {
            str(count): sum(prefix_pass(runs[arm, seed]["rows"], count) for seed in SEEDS)
            for count in (8, 12, 16, 20, BUDGET)}
    images = [img for run in runs.values() for row in run["rows"] for img in row["stage"].get("images", [])]
    summary = dict(results=results, arms=ARMS, seeds=SEEDS, budget=BUDGET, radius=RADIUS,
                   rejected_evaluations=sum(bool(r["rejected_by"]) for r in history),
                   limit=sw.LIMIT, quality=runs["measurement", SEEDS[0]]["quality"],
                   min_capture=min(img["captured"] for img in images), images=len(images),
                   min_rms_px=min(min(img["image"]) for img in images)/cal["pitch_mm"],
                   target=cal["target"], fingerprint=cal["fingerprint"], particles=cal["count"],
                   settings={m: cal["designs"][m]["optics"] for m in ("QDU02_4", "joint_3")})
    sw.env.write_table(root/"choices.csv", choices)
    sw.env.write_table(root/"history.csv", history)
    two.fb.save(root/"summary.json", summary)
    plot(root, runs, results)
    return summary


def incumbent(rows):
    """Actual M of each prefix's choice, never the minimum of hidden M."""
    best, trace = None, []
    for r in rows:
        if best is None or r["score"] < best["score"]:
            best = r
        trace.append(best["actual"])
    return trace


def plot(root, runs, results):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(1, 3, figsize=(13, 4.1), layout="constrained")
    palette = ["#406494", "#008772", "#ca6721"]
    for name, color, label in zip(("measurement", "hybrid_half", "hybrid_linear"), palette,
                                  ("Current", "Half", "Full")):
        traces = [incumbent(runs[name, seed]["rows"]) for seed in SEEDS]
        axes[0].plot(range(1, BUDGET+1), np.median(traces, axis=0), label=label, color=color, lw=2)
    axes[0].axhline(sw.LIMIT, ls="--", color="0.4", lw=1)
    axes[0].set(xlabel="Evaluations incl. baseline", ylabel="Actual max Bmag · median",
                title="4 settings · selected so far", xlim=(1, BUDGET))
    axes[0].legend(frameon=False)
    for name, color, label in zip(("tracking_half", "hybrid_half", "noisy_half"), palette,
                                  ("Tracking", "4 settings", "4 settings + 1%")):
        rows = [r["rows"][r["picked"]] for r in [runs[name, seed] for seed in SEEDS]]
        axes[1].scatter([r["actual"] for r in rows], [r["stage"]["x"]["peak_mm"] for r in rows],
                        color=color, label=label, s=40, alpha=.8)
    axes[1].axvline(sw.LIMIT, color="0.4", ls="--", lw=1)
    axes[1].axhline(runs["tracking_half", SEEDS[0]]["quality"]["x"]["peak_mm"], color="0.4", ls="--", lw=1)
    axes[1].set(xlabel="Actual max Bmag", ylabel="X peak RMS (mm)", title="Half step · final choices")
    axes[1].legend(frameon=False, fontsize=8)
    arms = ["measurement", "hybrid_linear", "hybrid_half", "noisy_half", "joint_half", "noisy_joint_half"]
    positions = np.arange(len(arms))
    for key, color, label in (("optical", "#bfcde2", "Optics"), ("passed", palette[1], "Optics + quality")):
        axes[2].barh(positions, [results[a][key] for a in arms], color=color, label=label, height=.62)
    axes[2].set_yticks(positions, ["Current · 4", "Full · 4", "Half · 4", "Half · 4 + 1%", "Half · 3", "Half · 3 + 1%"])
    axes[2].set(xticks=range(len(SEEDS)+1), xlabel="Passes across five seeds", title="Final choices · PRFD")
    axes[2].set_ylim(len(arms)+.4, -.6)
    axes[2].legend(frameon=False, loc="lower left", ncol=2, fontsize=8)
    for ax in axes:
        ax.spines[["top", "right"]].set_visible(False)
        ax.grid(alpha=.18)
    fig.savefig(root/"loop.png", dpi=160)
    plt.close(fig)


def run(output, base, jobs):
    output.mkdir(parents=True, exist_ok=True)
    root = Path(tempfile.mkdtemp(prefix="half_dump_loop_", dir=output.resolve()))
    print(root, flush=True)
    if base is None:
        base = two.run(root)
    base = base.resolve()
    simulate(root, base, jobs)
    paths = [root/f"{arm}_{seed}.json" for seed in SEEDS for arm in ARMS]
    with ProcessPoolExecutor(max_workers=jobs) as pool:
        list(pool.map(partial(verify_winner, base=base), paths))
    report(root, base)
    return root


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base", type=Path, help="Existing two-stage validation directory")
    parser.add_argument("--output", type=Path, default=Path(tempfile.gettempdir()))
    parser.add_argument("--jobs", type=int, default=4)
    args = parser.parse_args()
    run(args.output, args.base, args.jobs)
