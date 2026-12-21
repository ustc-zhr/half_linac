#!/usr/bin/env python3
"""V3.25. Offline paired screen feedback at QT06 and SEP1 using frozen HALF inputs."""
import argparse
from concurrent.futures import ProcessPoolExecutor
from functools import partial
from pathlib import Path
import sys
import tempfile

import numpy as np
from scipy.optimize import lsq_linear

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from scripts import validate_matching_robustness as stress

joint, two = stress.joint, stress.two
SCREENS = ("PRF06", "PRF07", "PRF08", "PRF09", *joint.d.SCREENS)
SEED = 325000
ROUNDS = 3
N_FRESH = 12
FACTORS = (*stress.LIMITS, *joint.QT)
NOISE = np.tile([.005, .005, .005, .005], len(SCREENS))  # log widths, then centroids in mm
BIAS = np.tile([.002, .002, .002, .002], len(SCREENS))
STEP, TOTAL, GAIN, PENALTY = .012, .025, .8, 1.
MIN_GAIN = .001
SAMPLES = 512


def scenarios():
    initial = next(stress.scenarios())
    yield from (c for c in stress.scenarios() if c["family"] in ("nominal", "combined", "transfer"))
    rng = np.random.default_rng(SEED)
    for i in range(N_FRESH):
        u = rng.uniform(-1, 1, len(FACTORS))
        yield dict(initial, family="fresh", name=f"fresh{i:02d}",
                   dk=(u[-6:]*stress.K_ERROR).tolist(),
                   **{key: v*stress.LIMITS[key] for key, v in zip(stress.LIMITS, u[:-6], strict=True)})


def initial_jobs(meta):
    settings = stress.settings(meta)
    for c in stress.scenarios():
        if c["family"] in ("magnet", "twiss", "spectrum", "orbit"):
            yield c, "joint", settings["joint"]+c["dk"]
    for c in scenarios():
        for name in ("qt", "joint"):
            yield c, name, settings[name]+c["dk"]


def observe(z, indices):
    """Only log RMS and centroid at the nine PRF screens enter the observation."""
    diag = np.diagonal(z["sig"], axis1=1, axis2=2)[indices, :4:2]
    centers = z["orbit"].T[indices]*1.e3
    if not np.all(np.isfinite(diag) & (diag > 0) & np.isfinite(centers)):
        raise ValueError("Invalid screen data")
    return np.column_stack((.5*np.log(diag*1.e6), centers)).ravel()


def screens(root, meta, case, label):
    group = case["group"]
    key = case["name"]+"_"+label
    with np.load(root/f"{group}_{joint.MAIN}_{key}.npz") as data:
        return observe(data, [joint.index(meta, name) for name in SCREENS])


def calibrate(root, meta):
    """Fit local sensitivities on nominal and single-factor runs only."""
    reference = stress.settings(meta)["joint"]
    cases = {c["name"]: c for c in stress.scenarios()}

    def sample(name):
        case = cases[name]
        row = joint.evaluate(root, meta, case["group"], name+"_joint")
        np.testing.assert_array_equal(row["k"], reference+case["dk"])
        return np.r_[screens(root, meta, case, "joint"), row["error"]]

    pair = np.column_stack([.5*(sample(key+"_plus")-sample(key+"_minus")) for key in FACTORS])
    base = sample("nominal")
    return dict(obs=base[:-8], error=base[-8:], H=pair[:-8], R=pair[-8:],
                Hk=pair[:-8, -6:]/stress.K_ERROR, J=pair[-8:, -6:]/stress.K_ERROR)


def noise(index, iteration):
    """Same fixed bias across rounds, independent frame errors shared across policies."""
    def draw(i):
        return np.random.default_rng([SEED+1, index, i]).standard_normal(len(NOISE))

    return BIAS*draw(0)+NOISE*draw(iteration)


def posterior(model, history):
    # Each entry is already corrected for the commanded change in K1.
    h = model["H"]
    variance = BIAS**2+NOISE**2/len(history)
    precision = 3*np.eye(h.shape[1])+h.T@(h/variance[:, None])
    cov = np.linalg.inv(precision)
    state = cov@h.T@(np.mean(history, axis=0)/variance)
    return state, cov


def estimate(model, history, offset):
    state, cov = posterior(model, history)
    return model["error"]+model["J"]@offset+model["R"]@state, cov


def risk(errors):
    bmag = 1+(errors.reshape(-1, 4, 2)**2).sum(axis=2)
    return float(np.quantile(bmag.max(axis=1), .9))


def correction(model, error, offset):
    step = lsq_linear(np.vstack((model["J"], PENALTY*np.eye(6))),
                      np.r_[GAIN*(model["error"]-error), np.zeros(6)],
                      bounds=(np.maximum(-STEP, -TOTAL-offset), np.minimum(STEP, TOTAL-offset)))
    if not step.success:
        raise ValueError("Correction solver failed")
    return step.x


def samples_for(model, error, cov):
    draws = np.random.default_rng(SEED+2).standard_normal((SAMPLES, len(FACTORS)))
    return error+draws@np.linalg.cholesky(cov).T@model["R"].T


def decide(model, history, offset, robust):
    """Use screen data and known commands only. Target the nominal joint compromise."""
    error, cov = estimate(model, history if robust else history[-1:], offset)
    step = correction(model, error, offset)
    samples = samples_for(model, error, cov)
    before, after = risk(samples), risk(samples+model["J"]@step)
    reason = "apply"
    if robust:
        if before <= stress.DUAL_LIMIT:
            reason = "within_limit"
        elif before-after < MIN_GAIN:
            reason = "small_gain"
    return (step if reason == "apply" else np.zeros(6)), dict(
        action=reason, predicted=risk(error), p90_before=before, p90_proposed=after)


def simulate(pool, root, meta):
    reference = stress.settings(meta)["joint"]
    model = calibrate(root, meta)
    trace, active = [], {}
    for i, case in enumerate(scenarios()):
        for branch in (("C", "D", "quiet") if case["family"] == "fresh" else ("C", "D")):
            active[i, branch] = (case, "joint", np.zeros(6), [])
    for iteration in range(1, ROUNDS+1):
        jobs = []
        for (i, branch), (case, label, offset, history) in list(active.items()):
            obs = screens(root, meta, case, label)
            if branch != "quiet":
                obs += noise(i, iteration)
            history.append(obs-model["obs"]-model["Hk"]@offset)
            step, decision = decide(model, history, offset, branch == "D")
            if decision["action"] == "apply":
                offset = offset+step
                # B and the first step of C and an active D are identical.
                if branch == "D" and iteration == 1:
                    label = "C1"
                else:
                    label = f"{branch}{iteration}"
                    jobs.append((case, label, reference+offset+case["dk"]))
                active[i, branch] = (case, label, offset, history)
            else:
                del active[i, branch]
            trace.append(dict(case=case["name"], branch=branch, iteration=iteration, label=label,
                              step_max=max(abs(step)), **decision, **dict(zip(joint.QT, reference+offset))))
        list(pool.map(partial(stress.track, root=root), jobs))
        two.fb.save(root/"trace.json", trace)
    return trace


def score(meta, case, strategy, trial, baseline, steps):
    row = joint.summary(meta, case["group"], joint.MAIN, strategy, trial, baseline)
    width = max(row["screen_x_pct"], row["screen_y_pct"])
    plane = "x" if row["screen_x_pct"] >= row["screen_y_pct"] else "y"
    screen = row["worst_screen_"+plane]
    index = joint.index(meta, screen)
    field = f"rms_{plane}_mm"
    row.update(width_screen=screen, width_plane=plane,
               width_ref_mm=baseline["moments"][field][index], width_mm=trial["moments"][field][index])
    dual = bool(row["worst_bmag"] <= stress.DUAL_LIMIT)
    row.update(case=case["name"], family=case["family"], steps=steps, width_pct=width,
               qt_pass=bool(max(trial["bmag"][:2]) <= joint.env.LIMIT), both_pass=dual,
               joint_pass=dual and row["envelope_and_loss_ok"] and bool(width <= stress.SCREEN_LIMIT))
    return row


def replay(root, meta, case, trace, settings):
    """Score every applied command after the loop, including rejected moves as holds."""
    def checked(label, command):
        result = joint.evaluate(root, meta, case["group"], case["name"]+"_"+label)
        np.testing.assert_array_equal(result["k"], command+case["dk"])
        return result

    baseline = checked("qt", settings["qt"])
    initial = checked("joint", settings["joint"])
    rows = [score(meta, case, "A", initial, baseline, 0)]
    history = []
    for branch in ("C", "D", "quiet"):
        if branch == "quiet" and case["family"] != "fresh":
            continue
        events = [t for t in trace if t["case"] == case["name"] and t["branch"] == branch]
        previous = initial
        steps = 0
        if not events or len(events) > ROUNDS or (
                len(events) < ROUNDS and (branch != "D" or events[-1]["action"] == "apply")):
            raise ValueError("Incomplete iteration history")
        for i, event in enumerate(events, 1):
            if event["iteration"] != i or (event["action"] != "apply" and i != len(events)):
                raise ValueError("Unexpected event after stop or missing iteration")
            command = np.array([event[n] for n in joint.QT])
            trial = checked(event["label"], command)
            if event["action"] != "apply":
                np.testing.assert_array_equal(previous["k"], trial["k"])
            steps += int(event["action"] == "apply")
            history.append(dict(event, true_before=max(previous["bmag"]), true_after=max(trial["bmag"])))
            previous = trial
            if branch == "D" and i != len(events):
                continue
            name = {"C": ("B", "C2", "C")[i-1], "D": "D", "quiet": f"quiet{i}"}[branch]
            rows.append(score(meta, case, name, trial, baseline, steps))
    return rows, history


def aggregate(rows):
    result = []
    for family in ("mixed", "combined", "fresh", "nominal", "transfer"):
        selected = [r for r in rows if r["family"] == family or
                    (family == "mixed" and r["family"] in ("fresh", "combined"))]
        ref = {r["case"]: r for r in selected if r["strategy"] == "A"}
        for strategy in dict.fromkeys(r["strategy"] for r in selected):
            panel = [r for r in selected if r["strategy"] == strategy]
            if strategy.startswith("quiet") and family == "mixed":
                continue
            if len(panel) != len(ref) or {r["case"] for r in panel} != set(ref):
                raise ValueError("Unpaired policy comparison")
            worst = [r["worst_bmag"] for r in panel]
            result.append(dict(family=family, strategy=strategy, n=len(panel),
                               steps=sum(r["steps"] for r in panel),
                               qt_pass=sum(r["qt_pass"] for r in panel),
                               both_pass=sum(r["both_pass"] for r in panel),
                               joint_pass=sum(r["joint_pass"] for r in panel),
                               gained=sum(r["both_pass"] and not ref[r["case"]]["both_pass"] for r in panel),
                               lost=sum(not r["both_pass"] and ref[r["case"]]["both_pass"] for r in panel),
                               median=float(np.median(worst)), maximum=max(worst),
                               width_pct=max(r["width_pct"] for r in panel)))
    return result


def report(root):
    meta = two.read(root/"inputs.json")
    settings = stress.settings(meta)
    trace = two.read(root/"trace.json")
    rows, history = [], []
    for case in scenarios():
        results, events = replay(root, meta, case, trace, settings)
        rows.extend(results)
        history.extend(events)
    metrics = aggregate(rows)
    for name, data in (("cases", rows), ("history", history), ("summary", metrics)):
        joint.env.write_table(root/f"{name}.csv", data)
    response = calibrate(root, meta)
    two.fb.save(root/"report.json", dict(
        model=meta["model"], groups=meta["groups"], seed=SEED, combined_seed=stress.SEED,
        scenarios=list(scenarios()), limits=stress.LIMITS, k_error=stress.K_ERROR,
        reference={s: dict(zip(joint.QT, settings[s])) for s in ("joint", "qt")},
        targets=joint.TARGETS, screens=SCREENS, factors=FACTORS,
        response={k: v.tolist() for k, v in response.items() if k in ("obs", "error", "H", "R")},
        noise=NOISE[:4].tolist(), bias=BIAS[:4].tolist(), samples=SAMPLES, rounds=ROUNDS,
        gain=GAIN, penalty=PENALTY, step=STEP, total=TOTAL, minimum_gain=MIN_GAIN,
        aperture=joint.MAIN, qt_limit=joint.env.LIMIT, both_limit=stress.DUAL_LIMIT,
        screen_limit_pct=stress.SCREEN_LIMIT, peak_factor=joint.PEAK_FACTOR,
        mixed=[r for r in metrics if r["family"] == "mixed"]))
    return rows, metrics


def plot(root, rows, metrics):
    from matplotlib.figure import Figure
    from matplotlib.ticker import FormatStrFormatter

    fig = Figure(figsize=(12, 7.2), layout="constrained")
    (counts, path), (scatter, controls) = fig.subplots(2, 2)
    blue, green, amber = "#2864a6", "#00836e", "#b64b1b"
    for ax in (counts, path, scatter, controls):
        ax.spines[["top", "right"]].set_visible(False)
        ax.set_axisbelow(True)
        ax.grid(axis="y", color="#dde6ef")
        if ax is not counts:
            ax.axhline(stress.DUAL_LIMIT, ls="--", lw=1, color="#ac334b")
            ax.yaxis.set_major_formatter(FormatStrFormatter("%.3f"))
            ax.set_ylabel("Worst Bmag")
    stats = [r for r in metrics if r["family"] == "mixed"]
    for i, (key, label, color) in enumerate((("both_pass", "Both exits", blue),
                                            ("joint_pass", "All checks", green))):
        bars = counts.bar(np.arange(5)+(i-.5)*.36, [r[key] for r in stats], .36, color=color, label=label)
        counts.bar_label(bars, padding=2)
    counts.set(title="Passed cases out of 24", xticks=range(5), ylim=(0, 30),
               xticklabels=["A   Fixed", "B   Once", "Twice", "C   Three", "D   Stop rule"])
    counts.legend(frameon=False, loc="upper left", ncol=2)
    groups = {r["case"]: {} for r in rows if r["family"] in ("combined", "fresh")}
    for r in rows:
        if r["case"] in groups:
            groups[r["case"]][r["strategy"]] = r
    curves = np.array([[g[s]["worst_bmag"] for s in ("A", "B", "C2", "C")] for g in groups.values()])
    path.plot(curves.T, color="#a3b7ce", lw=1, alpha=.7)
    path.plot(np.median(curves, axis=0), "o-", color=blue, lw=2.5, label="Median")
    path.set(title="Always applying the next correction", xticks=range(4), xlabel="Corrections")
    path.legend(frameon=False)
    for s, marker, color in (("B", "o", blue), ("C", "x", amber), ("D", "+", green)):
        scatter.scatter(*zip(*[(g[s]["width_pct"], g[s]["worst_bmag"]) for g in groups.values()]),
                        marker=marker, color=color, label=s, alpha=.8)
    scatter.axvline(stress.SCREEN_LIMIT, ls="--", lw=1, color="#ac334b")
    scatter.set(title="Beam-size changes vs QT06-only reference", xlabel="Largest |Δσ| at PRF10–14 (%)")
    scatter.legend(frameon=False, ncol=3, loc="upper right")
    for key, label, color in (("C", "Noisy", amber), ("quiet3", "Noise off", blue)):
        controls.plot([g[key]["worst_bmag"] for g in groups.values() if "quiet3" in g],
                      "o-", ms=4, label=label, color=color)
    controls.set(title="After three corrections on 12 new cases", xticks=range(N_FRESH), xlabel="Fresh case ID")
    controls.legend(frameon=False, ncol=2)
    fig.suptitle("HALF   /   Screen feedback at QT06 and SEP1   ·   16.5 mm reference aperture",
                 weight="bold", size=15)
    fig.savefig(root/"comparison.png", dpi=130)


def run(output, parents, workers):
    output.mkdir(parents=True, exist_ok=True)
    root = Path(tempfile.mkdtemp(dir=output.resolve(), prefix="half_v325_"))
    print("Output", root, flush=True)
    with ProcessPoolExecutor(max_workers=workers) as pool:
        if parents is None:
            parents = root
            joint.d.study.prepare(root, pool)
        joint.prepare(root, parents)
        meta = two.read(root/"inputs.json")
        list(pool.map(partial(stress.track, root=root), initial_jobs(meta)))
        simulate(pool, root, meta)
    plot(root, *report(root))
    return root


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=Path(tempfile.gettempdir()))
    parser.add_argument("--parents", type=Path, help="Reuse V3.11 upstream particle records")
    parser.add_argument("--jobs", type=int, default=4)
    args = parser.parse_args()
    run(args.output, args.parents, args.jobs)
