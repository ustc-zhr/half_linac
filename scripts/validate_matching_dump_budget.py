#!/usr/bin/env python3
"""V1.7 offline PRFD-driven QT06 matching with bounded search and independent checks."""
import argparse
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from functools import partial
from pathlib import Path
import sys
import tempfile

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from scripts import validate_matching_dump_guard as guard, validate_matching_dump_screens as screens
from half_linac.src.apps.emit_measure.algorithms import matching_review as review

loop, two = guard.loop, guard.two
ARM = "noisy_joint_half"
SEEDS = tuple(range(301, 311))
MODELS = ("nominal", "high")
NOISES = (.01, .02, .04)
CAPS = (30, 48, 72)
REPEATS = 2
POINTS = 3
SEARCH = max(CAPS)//POINTS-REPEATS
DRAWS = 500
LIMIT = guard.prev.LIMIT

# First review, require both fresh scores, final predicted peak growth limit.
POLICIES = {
    "pooled": (None, False, .05),
    "both": (None, True, .05),
    "early_pooled": (8, False, .05),
    "early": (8, True, .05),
    "reserve": (8, True, .04),
}


def tasks():
    return [(model, noise, seed) for seed in SEEDS for noise in NOISES for model in MODELS]


def directory(root, model, noise):
    return root/f"{model}_{round(noise*100)}pct"


def generate(task, root, base):
    model, noise, seed = task
    out = directory(root, model, noise)
    path = out/f"{ARM}_{seed}.json"
    _, _, current, linear, _, envelope = loop.inputs(base)
    center = loop.dump.steps.interpolate(current, linear, .5)
    with tempfile.TemporaryDirectory(dir=out) as tmp:
        predictor = guard.Predictor(base, Path(tmp), guard.BIASES[model])
        gate = guard.Guard(predictor.track, current, center, envelope)
        loop.trial((ARM, seed), base, out, budget=SEARCH, prepare_point=gate, width_noise=noise)
        record = dict(bias=predictor.bias, baseline=gate.baseline, limits=gate.limits, history=gate.history)
        two.fb.save(path.with_suffix(".guard.json"), record)
    loop.verify_winner(path, base)
    print(model, noise, seed, "checks", len(gate.history), flush=True)


def simulate(root, base, jobs):
    for model in MODELS:
        for noise in NOISES:
            directory(root, model, noise).mkdir()
    with ProcessPoolExecutor(max_workers=jobs) as pool:
        list(pool.map(partial(generate, root=root, base=base), tasks()))


def candidates(run, record, margin):
    """Expose observed PRFD scores and accepted model peaks only."""
    estimates = [record["baseline"]]+[r["model"] for r in record["history"] if not r["failed"]]
    return [review.Candidate(tuple(row["k1"][q] for q in guard.QT), row["score"],
                             all(model[p]["peak_mm"] <= record["baseline"][p]["peak_mm"]*(1+margin)
                                 for p in "xy"))
            for row, model in zip(run["rows"], estimates, strict=True)]


def choose(observations, cap, policy, remeasure):
    early, both, _ = POLICIES[policy]
    if cap % POINTS:
        raise ValueError("Not a complete joint scan")
    return review.review(observations, remeasure, budget=cap//POINTS, limit=LIMIT,
                         early_after=early, require_both=both)


def possible(run, record):
    # The first success terminates the policy. Force failures only to enumerate
    # every reachable review position for the independent, post-search audit.
    rejected = review.Confirmation(2., 2., 2.)
    return {i for policy, (_, _, margin) in POLICIES.items() for cap in CAPS
            for i in choose(candidates(run, record, margin), cap, policy, lambda _: rejected).reviewed}


def audit(task, root, base):
    model, noise, seed = task
    path = directory(root, model, noise)/f"{ARM}_{seed}.json"
    run = two.read(path)
    record = two.read(path.with_suffix(".guard.json"))
    checked = {}
    for i in sorted(possible(run, record)):
        if i == run["picked"]:
            checked[str(i)] = two.read(path.with_suffix(".audit.json"))
        else:
            checked[str(i)] = loop.replay_candidate(run["rows"][i], base, root)
    two.fb.save(path.with_suffix(".reviews.json"), checked)
    print("Audit", model, noise, seed, len(checked), flush=True)


def confirmations(images, design, noise, seed, index):
    """Pair fresh readouts across policies for the same candidate position."""
    x = loop.joint.features(images, design["optics"])
    rng = np.random.default_rng([1717, seed, index])
    fresh = x+rng.normal(0., noise, (DRAWS, REPEATS, *x.shape))
    scores = loop.joint.predict(fresh, design).max(axis=-1)
    pooled = loop.joint.predict(fresh.mean(axis=1), design).max(axis=-1)
    return [review.Confirmation(float(m), float(a), float(b)) for m, (a, b) in zip(pooled, scores, strict=True)]


def check_path(task, root, setup, anchors):
    model, noise, seed = task
    path = directory(root, model, noise)/f"{ARM}_{seed}.json"
    run = two.read(path)
    if (run["arm"], run["seed"]) != (ARM, seed):
        raise ValueError("Unexpected search path")
    loop.validate(run, two.read(path.with_suffix(".audit.json")), setup,
                  budget=SEARCH, seeds=SEEDS, width_noise=noise)
    record = two.read(path.with_suffix(".guard.json"))
    screens.validate_history(run, record, model, 1., anchors)
    if any(frame["captured"] != 1 for r in run["rows"] for frame in r["stage"]["images"]):
        raise ValueError("Incomplete PRFD frame")
    checked = two.read(path.with_suffix(".reviews.json"))
    indices = possible(run, record)
    if set(checked) != {str(i) for i in indices}:
        raise ValueError("Missing independent candidate audit")
    for key, item in checked.items():
        row = run["rows"][int(key)]
        replay = item["replay"]
        if item["k1"] != row["k1"] or replay["entering"] != row["stage"]["particles"]:
            raise ValueError("Inconsistent injector audit")
        guard.compare_metrics(row["stage"], replay)
    return run, record, indices


def evaluate(observations, cap, policy, fresh, rows, *, include_exposure=False):
    """Retrospective scoring only after the online decision has stopped."""
    decisions = Counter(choose(observations, cap, policy, lambda i: fresh[i][draw]) for draw in range(DRAWS))
    total = Counter()
    for decision, n in decisions.items():
        if decision.scans*POINTS > cap:
            raise ValueError("PRFD image budget exceeded")
        count = decision.evaluations
        history = rows[1:count]
        total["images"] += n*decision.scans*POINTS
        total["evaluations"] += n*count
        total["reviews"] += n*len(decision.reviewed)
        total["second_review"] += n*(len(decision.reviewed) == 2)
        violations = sum(bool(row["violations"]) for row in history)
        total["over_limit"] += n*violations
        total["exposed"] += n*(violations > 0)
        total["available"] += n*any(not r["violations"] and r["actual"] <= LIMIT for r in history)
        if decision.selected is None:
            total["hold"] += n
            total["no_candidate"] += n*(decision.reason == "no_candidate")
            continue
        chosen = rows[decision.selected]
        quality = not chosen["violations"]
        correct = chosen["actual"] <= LIMIT and quality
        total["passed"] += n*correct
        total["clean_pass"] += n*(correct and not violations)
        total["wrong"] += n*(not correct)
        total["wrong_quality"] += n*(not quality)
        total["wrong_optics"] += n*(chosen["actual"] > LIMIT)
        total["half_step"] += n*(decision.selected == 1)
        total["early_stop"] += n*(decision.scans*POINTS < cap)
    metrics = METRICS + ("exposed", "clean_pass") if include_exposure else METRICS
    return {key: total[key]/DRAWS for key in metrics}


METRICS = ("passed", "wrong", "hold", "wrong_quality", "wrong_optics", "half_step", "no_candidate",
           "available", "early_stop", "images", "evaluations", "reviews", "second_review", "over_limit")


def collect(root, base):
    setup = loop.inputs(base)
    design = setup[0]["designs"][loop.ARMS[ARM][1]]
    if len(design["optics"]) != POINTS:
        raise ValueError("Expected joint three-point optics")
    reference = two.read(loop.dump.ASSETS/"half_matching_dump_guard.json")
    anchors = {r["bias"]: r["baseline"]["x"] for r in reference["stress"]}
    paths, audits = [], []
    for model, noise, seed in tasks():
        run, record, indices = check_path((model, noise, seed), root, setup, anchors)
        rows = run["rows"]
        fresh = {}
        for i in sorted(indices):
            row = rows[i]
            fresh[i] = confirmations(row["stage"]["images"], design, noise, seed, i)
            audits.append(dict(model=model, noise=noise, seed=seed, evaluation=i+1, score=row["score"],
                               actual=row["actual"], quality=not row["violations"],
                               pooled=np.mean([r.pooled <= LIMIT for r in fresh[i]]),
                               both=np.mean([max(r.first, r.second) <= LIMIT for r in fresh[i]]), **row["k1"]))
        for policy, (_, _, margin) in POLICIES.items():
            observations = candidates(run, record, margin)
            for cap in CAPS:
                values = evaluate(observations, cap, policy, fresh, rows)
                paths.append(dict(model=model, noise=noise, seed=seed, cap=cap, policy=policy, **values))

    def group(model, noise, cap, policy):
        return [r for r in paths if (r["model"], r["noise"], r["cap"], r["policy"]) == (model, noise, cap, policy)]

    aggregate = []
    changes = []
    for model in MODELS:
        for noise in NOISES:
            for cap in CAPS:
                for policy in POLICIES:
                    selected = group(model, noise, cap, policy)
                    aggregate.append(dict(model=model, noise=noise, cap=cap, policy=policy,
                                          **{k: float(np.mean([r[k] for r in selected])) for k in METRICS}))
            for a, b in (("both", "pooled"), ("early", "both"), ("early", "early_pooled"), ("reserve", "early")):
                changes.append(dict(model=model, noise=noise, left=a, right=b, cap=max(CAPS),
                                    **{k: guard.prev.paired_change(group(model, noise, max(CAPS), a),
                                                                  group(model, noise, max(CAPS), b), k)
                                       for k in ("images", "passed", "wrong")}))
    summary = dict(seeds=SEEDS, repeats=REPEATS, draws=DRAWS, limit=LIMIT, review_candidates=len(audits),
                   search_evaluations=SEARCH*len(tasks()), results=aggregate, changes=changes)
    loop.sw.env.write_table(root/"paths.csv", paths)
    loop.sw.env.write_table(root/"audits.csv", audits)
    two.fb.save(root/"summary.json", summary)
    plot(root, aggregate)
    return summary


def plot(root, results):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(1, 2, figsize=(11.2, 7.2), layout="constrained", sharey=True)
    labels = ["Fixed, pooled", "Fixed, both", "Early, pooled", "Early, both", "Early, both + 4% limit"]
    for ax, model, title in zip(axes, MODELS, ("Nominal prediction", "Prediction K1 × 1.005")):
        rows = [r for r in results if r["model"] == model and r["cap"] == max(CAPS)]
        y = np.arange(len(rows))
        left = np.zeros(len(rows))
        for field, color, label in (("passed", "#00846f", "Valid"), ("wrong", "#c34d21", "Invalid"),
                                    ("hold", "#dee5ed", "Hold")):
            width = np.array([r[field]*100 for r in rows])
            ax.barh(y, width, height=.72, left=left, color=color, label=label)
            for i, v in enumerate(width):
                if v >= 10:
                    ax.text(left[i]+v/2, i, f"{v:.1f}", color="#233449" if field == "hold" else "white",
                            ha="center", va="center", fontsize=8)
            left += width
        for i, r in enumerate(rows):
            ax.text(104, i, f'{r["images"]:.1f}', ha="left", va="center", fontsize=9)
        ax.text(104, -.85, "Frames", fontsize=8, ha="left")
        for i in range(1, len(NOISES)):
            ax.axhline(i*len(labels)-.5, color="#a4b1be", linewidth=.9)
        ax.set_yticks(y, [f"{n:.0%}    {name}" for n in NOISES for name in labels])
        ax.set(xlim=(0, 119), ylim=(len(y)-.4, -1.2), xlabel="Share of decisions (%)", title=title)
        ax.tick_params(length=0, pad=5)
        ax.spines[:].set_visible(False)
    axes[0].legend(loc="upper left", bbox_to_anchor=(0, -.09), frameon=False, ncol=3)
    fig.savefig(root/"budget.png", dpi=155)
    plt.close(fig)


def run(output, base, jobs):
    output.mkdir(parents=True, exist_ok=True)
    root = Path(tempfile.mkdtemp(prefix="half_dump_budget_", dir=output.resolve()))
    print(root, flush=True)
    base = two.run(root) if base is None else base.resolve()
    simulate(root, base, jobs)
    with ProcessPoolExecutor(max_workers=jobs) as pool:
        list(pool.map(partial(audit, root=root, base=base), tasks()))
    collect(root, base)
    return root


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base", type=Path, help="Existing two-stage validation directory")
    parser.add_argument("--output", type=Path, default=Path(tempfile.gettempdir()))
    parser.add_argument("--jobs", type=int, default=4)
    args = parser.parse_args()
    run(args.output, args.base, args.jobs)
