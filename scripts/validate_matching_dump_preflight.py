#!/usr/bin/env python3
"""V1.8 offline QT06 trial exposure with a tighter pre-measurement envelope check."""
import argparse
from concurrent.futures import ProcessPoolExecutor
from functools import partial
from pathlib import Path
import sys
import tempfile

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from scripts import validate_matching_dump_budget as budget

guard, loop, two = budget.guard, budget.loop, budget.two
SEEDS = tuple(range(401, 411))
BIASES = {**guard.BIASES, "stress": .01}
MARGINS = (.05, .04)
# Name, pre-measurement limit, additional review filter.
STRATEGIES = (("standard", .05, False), ("review", .05, True), ("preflight", .04, False))
NOISE = .01
CAP = 72
POLICY = "early_pooled"


def tasks():
    return [(label, margin, seed) for seed in SEEDS for label in BIASES for margin in MARGINS]


def path_for(root, task):
    label, margin, seed = task
    return root/f"peak_{round(margin*100)}"/label/f"{budget.ARM}_{seed}.json"


def reachable(rows, record=None):
    if record is None:
        observations = [budget.review.Candidate(tuple(row["k1"][q] for q in guard.QT), row["score"])
                        for row in rows]
    else:
        observations = budget.candidates({"rows": rows}, record, .04)
    # Success stops immediately. Forced failure enumerates both possible reviews.
    reject = budget.review.Confirmation(2., 2., 2.)
    return observations, budget.choose(observations, CAP, POLICY, lambda _: reject).reviewed


def audit_review_filter(task, root, base):
    """Reuse the standard search. Audit only additional reachable review candidates."""
    path = path_for(root, task)
    rows = two.read(path)["rows"]
    _, indices = reachable(rows, two.read(path.with_suffix(".guard.json")))
    checked = two.read(path.with_suffix(".reviews.json"))
    extra = {str(i): loop.replay_candidate(rows[i], base, path.parent)
             for i in indices if str(i) not in checked}
    two.fb.save(path.with_suffix(".extra.json"), extra)


def generate(task, root, base):
    label, margin, seed = task
    path = path_for(root, task)
    _, _, current, linear, _, envelope = loop.inputs(base)
    center = loop.dump.steps.interpolate(current, linear, .5)
    with tempfile.TemporaryDirectory(dir=path.parent) as tmp:
        predictor = guard.Predictor(base, Path(tmp), BIASES[label])
        try:
            gate = guard.Guard(predictor.track, current, center, envelope, peak_margin=margin)
        except guard.CenterRejected as stop:
            two.fb.save(path.with_suffix(".stop.json"), dict(bias=predictor.bias, margin=margin,
                        baseline=stop.baseline, prediction=stop.prediction))
            print("Stopped before PRFD", task, flush=True)
            return
        loop.trial((budget.ARM, seed), base, path.parent, budget=budget.SEARCH,
                   prepare_point=gate, width_noise=NOISE)
        two.fb.save(path.with_suffix(".guard.json"), dict(bias=predictor.bias, baseline=gate.baseline,
                    limits=gate.limits, history=gate.history))
    loop.verify_winner(path, base)
    run = two.read(path)
    _, indices = reachable(run["rows"])
    checks = {str(i): (two.read(path.with_suffix(".audit.json")) if i == run["picked"] else
                       loop.replay_candidate(run["rows"][i], base, path.parent)) for i in indices}
    two.fb.save(path.with_suffix(".reviews.json"), checks)
    guard.audit_rejections(path, base)
    print("Completed", task, flush=True)


def simulate(root, base, jobs):
    for task in tasks():
        path_for(root, task).parent.mkdir(exist_ok=True, parents=True)
    with ProcessPoolExecutor(max_workers=jobs) as pool:
        list(pool.map(partial(generate, root=root, base=base), tasks()))
        list(pool.map(partial(audit_review_filter, root=root, base=base), [t for t in tasks() if t[1] == .05]))


def check_center(record, anchor, setup, margin, *, stopped):
    _, _, current, linear, _, envelope = setup
    center = loop.dump.steps.interpolate(current, linear, .5)
    prediction = record["prediction"] if stopped else record["history"][0]
    if (record["bias"] != anchor["bias"] or prediction["k1"] != center
            or (prediction["visit"], prediction["attempt"]) != (1, 0)):
        raise ValueError("Unexpected half step or predictor")
    guard.compare_metrics(record["baseline"], anchor["baseline"])
    guard.compare_metrics(prediction["model"], anchor["half"])
    limits = guard.prediction_limits(record["baseline"], envelope, margin)
    failed = guard.bb.assess(prediction["model"], limits)[1]
    if failed != prediction["failed"] or bool(failed) != stopped or (stopped and record["margin"] != margin):
        raise ValueError("Unexpected half-step verdict")


DECISIONS = ("images", "evaluations", "reviews", "over_limit", "exposed", "clean_pass",
             "passed", "wrong", "wrong_quality", "wrong_optics", "hold")
FULL = ("visits", "violations", "rejected", "blocked_good", "review_candidates")


def evaluate_path(task, root, setup, anchors, *, filter_review=False):
    label, margin, seed = task
    path = path_for(root, task)
    stop = path.with_suffix(".stop.json")
    bias = BIASES[label]
    if stop.exists():
        if path.exists() or path.with_suffix(".guard.json").exists():
            raise ValueError("Conflicting search and preflight stop")
        check_center(two.read(stop), anchors[bias], setup, margin, stopped=True)
        return dict(dict.fromkeys(DECISIONS+FULL, 0), stopped=1, hold=1, max_x_growth=None, max_x_gap=None)

    run = two.read(path)
    if (run["arm"], run["seed"]) != (budget.ARM, seed):
        raise ValueError("Mislabeled search")
    loop.validate(run, two.read(path.with_suffix(".audit.json")), setup,
                  budget=budget.SEARCH, seeds=SEEDS, width_noise=NOISE)
    record = two.read(path.with_suffix(".guard.json"))
    check_center(record, anchors[bias], setup, margin, stopped=False)
    rejected = two.read(path.with_suffix(".blocked.json"))
    proposals = guard.inspect_guard(run, record, rejected, bias, setup[-1], peak_margin=margin)
    rows = run["rows"]
    design = setup[0]["designs"][run["method"]]
    if len(design["optics"]) != budget.POINTS or any(
            frame["captured"] != 1 for row in rows for frame in row["stage"]["images"]):
        raise ValueError("Incomplete joint PRFD scan")
    observations, indices = reachable(rows, record if filter_review else None)
    checked = two.read(path.with_suffix(".reviews.json"))
    if filter_review:
        extra = two.read(path.with_suffix(".extra.json"))
        if set(extra) != set(map(str, indices))-set(checked):
            raise ValueError("Inconsistent additional review audits")
        checked.update(extra)
    elif set(checked) != set(map(str, indices)):
        raise ValueError("Missing candidate audit")
    fresh = {}
    for i in indices:
        item, row = checked[str(i)], rows[i]
        if item["k1"] != row["k1"] or item["replay"]["entering"] != row["stage"]["particles"]:
            raise ValueError("Mismatched injector audit")
        guard.compare_metrics(row["stage"], item["replay"])
        fresh[i] = budget.confirmations(row["stage"]["images"], design, NOISE, seed, i)
    results = budget.evaluate(observations, CAP, POLICY, fresh, rows, include_exposure=True)
    # Compare relative changes using each model's own reference, after the decision.
    measured = [r for r in proposals if not r["blocked"]]
    actual = np.array([r["actual_x_mm"] for r in measured])/rows[0]["stage"]["x"]["peak_mm"]
    predicted = np.array([r["model_x_mm"] for r in measured])/record["baseline"]["x"]["peak_mm"]
    return dict(stopped=0, visits=len(rows)-1, violations=sum(bool(r["violations"]) for r in rows[1:]),
                max_x_growth=float(max(actual)-1), max_x_gap=float(max(actual-predicted)),
                rejected=len(rejected), blocked_good=sum(r["blocked"] and r["good"] for r in proposals),
                review_candidates=len(indices), **{k: results[k] for k in DECISIONS})


def collect(root, base):
    setup = loop.inputs(base)
    anchors = {r["bias"]: r for r in two.read(loop.dump.ASSETS/"half_matching_dump_guard.json")["stress"]}
    paths = [dict(model=label, strategy=name, margin=margin, seed=seed,
                  **evaluate_path((label, margin, seed), root, setup, anchors, filter_review=filtered))
             for label in BIASES for name, margin, filtered in STRATEGIES for seed in SEEDS]
    results, changes = [], []
    for label, bias in BIASES.items():
        groups = {}
        for name, margin, _ in STRATEGIES:
            group = groups[name] = [r for r in paths if r["model"] == label and r["strategy"] == name]
            results.append(dict(model=label, bias=bias, strategy=name, margin=margin,
                                **{k: sum(r[k] for r in group) for k in FULL+("stopped",)},
                                **{k: max((r[k] for r in group if not r["stopped"]), default=None)
                                   for k in ("max_x_growth", "max_x_gap")},
                                **{k: float(np.mean([r[k] for r in group])) for k in DECISIONS}))
        for reference in ("standard", "review"):
            changes.append(dict(model=label, reference=reference,
                                **{k: guard.prev.paired_change(groups["preflight"], groups[reference], k)
                                   for k in ("images", "exposed", "clean_pass", "passed", "wrong")}))
    summary = dict(seeds=SEEDS, width_noise=NOISE, policy=POLICY, cap=CAP, draws=budget.DRAWS,
                   limit=budget.LIMIT, results=results, preflight_minus_reference=changes)
    loop.sw.env.write_table(root/"paths.csv", paths)
    two.fb.save(root/"summary.json", summary)
    plot(root, results)
    return summary


def plot(root, results):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(1, 3, figsize=(11, 4.8), sharey=True, layout="constrained")
    y = np.arange(len(BIASES))
    for ax, (key, title) in zip(axes, (("exposed", "Any trial violation (%)"),
                                      ("clean_pass", "Valid with no trial violation (%)"),
                                      ("images", "Mean PRFD frames"))):
        for name, offset, color, legend in (("standard", -.26, "#495c81", "5% baseline"),
                                             ("review", 0., "#cb712f", "4% at review"),
                                             ("preflight", .26, "#008573", "4% before trial")):
            rows = [r for r in results if r["strategy"] == name]
            widths = [r[key]*(1 if key == "images" else 100) for r in rows]
            ax.barh(y+offset, widths, height=.23, color=color, label=legend)
            for i, (w, r) in enumerate(zip(widths, rows)):
                text = "Preflight stop" if r["stopped"] == len(SEEDS) else f"{w:.1f}"
                ax.text(w+2, i+offset, text, va="center", fontsize=9)
        ax.set_yticks(y, [f"{1+bias:.3f}" for bias in BIASES.values()])
        ax.set(title=title, xlim=(0, 90 if key == "images" else 124), ylim=(len(y)-.5, -.5))
        ax.tick_params(length=0)
        ax.spines[:].set_visible(False)
    axes[0].set_ylabel("Prediction K1 multiplier")
    axes[1].legend(loc="upper center", bbox_to_anchor=(.5, -.08), ncol=3, frameon=False)
    fig.savefig(root/"preflight.png", dpi=160)
    plt.close(fig)


def run(output, base, jobs):
    output.mkdir(parents=True, exist_ok=True)
    root = Path(tempfile.mkdtemp(prefix="half_dump_preflight_", dir=output.resolve()))
    print(root, flush=True)
    base = two.run(root) if base is None else base.resolve()
    simulate(root, base, jobs)
    collect(root, base)
    return root


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base", type=Path, help="Existing two-stage validation directory")
    parser.add_argument("--output", type=Path, default=Path(tempfile.gettempdir()))
    parser.add_argument("--jobs", type=int, default=4)
    args = parser.parse_args()
    run(args.output, args.base, args.jobs)
