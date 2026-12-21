#!/usr/bin/env python3
"""V1.3 offline QT06 selection with fresh PRFD width errors and a fixed image budget."""
import argparse
from concurrent.futures import ProcessPoolExecutor
from functools import partial
from pathlib import Path
import sys
import tempfile

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from scripts import validate_matching_dump_loop as loop

joint, two = loop.joint, loop.two
ARMS = ("noisy_half", "noisy_joint_half")
SEEDS = tuple(range(211, 231))
PREFIX = 16
TOP = 3
IMAGES = 96
DRAWS = 500
LIMIT = loop.sw.LIMIT


def generate(task, base, root):
    arm, seed = task
    cal = two.read(loop.CALIBRATION)
    optics = cal["designs"][loop.ARMS[arm][1]]["optics"]
    loop.trial(task, base, root, budget=IMAGES//len(optics))
    path = root/f"{arm}_{seed}.json"
    loop.verify_winner(path, base)


def simulate(root, base, jobs):
    tasks = [(arm, seed) for seed in SEEDS for arm in ARMS]
    with ProcessPoolExecutor(max_workers=jobs) as pool:
        list(pool.map(partial(generate, base=base, root=root), tasks))


def shortlist(scores):
    """Rank the available prefix using only the original noisy PRFD scores."""
    values = np.asarray(scores, dtype=float)
    if values.ndim != 1 or len(values) < TOP or not np.all(np.isfinite(values)):
        raise ValueError("Incomplete search scores")
    return np.argsort(values, kind="stable")[:TOP].tolist()


def pools(run):
    scores = [r["score"] for r in run["rows"]]
    if len(scores) < PREFIX:
        raise ValueError("Insufficient search budget")
    return shortlist(scores[:PREFIX]), shortlist(scores)


def screened_pool(rows):
    """Exploratory control with a simulated quality check at every setting."""
    viable = [i for i, row in enumerate(rows) if not row["violations"]]
    return sorted(viable, key=lambda i: rows[i]["score"])[:TOP]


def audit_indices(run):
    early, full = pools(run)
    rows = run["rows"]
    return set(early+full+screened_pool(rows[:PREFIX])+screened_pool(rows)[:1])


def audit_shortlists(path, base):
    run = two.read(path)
    _, full = pools(run)
    winner = two.read(path.with_suffix(".audit.json"))
    if run["picked"] != full[0] or winner["k1"] != run["rows"][full[0]]["k1"]:
        raise ValueError("Incorrect winner audit")
    output = path.with_suffix(".shortlist.json")
    checked = two.read(output) if output.exists() else {str(full[0]): winner}
    for i in sorted(audit_indices(run)-set(map(int, checked))):
        checked[str(i)] = loop.replay_candidate(run["rows"][i], base, path.parent)
    two.fb.save(output, checked)
    print("Shortlist", path.stem, len(checked), flush=True)


def schedule(optics, strategy):
    """Alternate scan direction. Extra frames at a given setting need no magnet change."""
    points = len(optics)
    if not points or IMAGES % points:
        raise ValueError("Incomplete scan in image budget")
    if strategy == "long":
        scans, repeats = IMAGES//points, 0
    elif strategy == "prefix":
        scans, repeats = PREFIX, 0
    else:
        repeats, remainder = divmod(IMAGES//points-PREFIX, TOP+1)
        if remainder or repeats < 1 or strategy not in ("repeat", "confirm"):
            raise ValueError("Invalid remeasurement budget")
        scans = PREFIX+TOP+int(strategy == "confirm")
    moves = np.count_nonzero(np.diff(np.asarray(optics), axis=0), axis=0)*scans
    frames = points*(scans if not repeats else PREFIX+(scans-PREFIX)*repeats)
    return dict(image_cap=frames, qt_visits=scans, qdu01_changes=int(moves[0]),
                qdu02_changes=int(moves[1]), repeats=repeats)


def remeasure(images, design, repeats, noise, seed, draws=DRAWS):
    """Fresh log-width errors. Never average in the discovery observation."""
    if len(images) != TOP or repeats < 1:
        raise ValueError("Incomplete candidate set")
    x = np.stack([joint.features(group, design["optics"]) for group in images])
    rng = np.random.default_rng(seed)
    # The second batch is held out. Only the winner's confirmation is queried.
    errors = rng.normal(0, noise, size=(2, draws, repeats, *x.shape)).mean(axis=2)
    return joint.predict(x+errors, design).max(axis=-1)


def recommend(scores, eligible, confirm=None):
    """Return a column index or -1 to hold the baseline. No hidden optics are used."""
    scores = np.atleast_2d(scores)
    valid = np.asarray(eligible, dtype=bool)
    if scores.ndim != 2 or scores.shape[1] != TOP or valid.shape != (TOP,) or not np.all(np.isfinite(scores)):
        raise ValueError("Invalid shortlist")
    index = np.argmin(np.where(valid, scores, np.inf), axis=1)
    at = (np.arange(len(index)), index)
    passed = valid[index] & (scores[at] <= LIMIT)
    if confirm is not None:
        confirm = np.atleast_2d(confirm)
        if confirm.shape != scores.shape:
            raise ValueError("Mismatched confirmation")
        passed &= np.isfinite(confirm[at]) & (confirm[at] <= LIMIT)
    return np.where(passed, index, -1)


def outcomes(index, actual, quality):
    """Audit after selection. Holds do not count as successful matches."""
    go = index >= 0
    optical = np.asarray(actual)[index] <= LIMIT
    clean = np.asarray(quality)[index]
    valid = go & optical & clean
    return dict(passed=float(valid.mean()), wrong=float((go & ~valid).mean()),
                hold=float((~go).mean()), bad_optics=float((go & ~optical).mean()),
                bad_quality=float((go & ~clean).mean()),
                **{f"rank_{i+1}": float((index == i).mean()) for i in range(TOP)})


def checked_candidates(run, checked):
    """Verify the independent injector replay before exposing only its quality flags."""
    if set(checked) != {str(i) for i in audit_indices(run)}:
        raise ValueError("Missing or extra injector replays")
    flags = {}
    for key, data in checked.items():
        i = int(key)
        row = run["rows"][i]
        replay = data["replay"]
        if (row["k1"] != data["k1"] or replay["entering"] != row["stage"]["particles"]
                or replay["lost"] != row["stage"]["lost"]):
            raise ValueError("Mismatched injector replay")
        for p in "xy":
            for metric in ("bmag", "peak_mm", "norm_um"):
                np.testing.assert_allclose(replay[p][metric], row["stage"][p][metric], atol=1e-8, rtol=0)
        _, failed = loop.bb.assess(replay, run["quality"])
        if failed != row["violations"]:
            raise ValueError("Quality verdict differs between routes")
        flags[i] = not failed
    return flags


def evaluate(run, flags, design):
    early, full = pools(run)
    seed, arm = run["seed"], run["arm"]
    rows = run["rows"]
    repeats = schedule(design["optics"], "confirm")["repeats"]
    records = []

    def record(strategy, gate, indices, scores=None, check=None):
        if scores is None:
            scores = [rows[i]["score"] for i in indices]
        clean = [flags[i] for i in indices]
        selected = recommend(scores, [True]*TOP if gate == "raw" else clean, check)
        result = outcomes(selected, [rows[i]["actual"] for i in indices], clean)
        records.append(dict(arm=arm, seed=seed, strategy=strategy, gate=gate, **result))

    # The exploratory control uses extra model information. Pad any vacancies with
    # rejected entries, masked at selection, to keep the same noise draws per rank.
    filtered = screened_pool(rows[:PREFIX])
    padded = (filtered+[i for i in early if i not in filtered])[:TOP]
    for indices, gates in ((early, ("raw", "screened")), (padded, ("before",))):
        ranking, confirmation = remeasure([rows[i]["stage"]["images"] for i in indices], design,
                                          repeats, run["noise"], [1313, seed, len(design["optics"])])
        for gate in gates:
            record("prefix", gate, indices)
            record("repeat", gate, indices, ranking)
            record("confirm", gate, indices, ranking, confirmation)
    for gate in ("raw", "screened"):
        record("long", gate, full)
    # Without a repeat the best eligible setting is the only one needed.
    first = screened_pool(rows)[:1]
    record("long", "before", (first+[i for i in full if i not in first])[:TOP])
    return records


def summarize(rows):
    keys = ("passed", "wrong", "hold", "bad_optics", "bad_quality", "rank_1", "rank_2", "rank_3")
    return {key: float(np.mean([r[key] for r in rows])) for key in keys}


def paired_change(a, b, metric):
    """Paired bootstrap of search seeds, not of repeated draws on the same three settings."""
    left = {r["seed"]: r[metric] for r in a}
    right = {r["seed"]: r[metric] for r in b}
    if left.keys() != right.keys() or len(left) != len(a) or len(right) != len(b):
        raise ValueError("Unpaired seed sets")
    delta = np.array([left[k]-right[k] for k in sorted(left)])
    sample = np.random.default_rng(124).choice(delta, size=(10000, len(delta))).mean(axis=1)
    return dict(mean=float(delta.mean()), interval=np.quantile(sample, [.025, .975]).tolist())


def collect(root, base):
    setup = loop.inputs(base)
    cal = setup[0]
    all_rows, candidates = [], []
    summary = dict(seeds=SEEDS, limit=LIMIT, prefix=PREFIX, top=TOP, draws=DRAWS, image_cap=IMAGES,
                   quality_margin=.05, noise=.01, results={}, comparisons={})

    def group(arm, strategy, gate="screened"):
        return [r for r in all_rows if r["arm"] == arm and r["strategy"] == strategy and r["gate"] == gate]

    for arm in ARMS:
        design = cal["designs"][loop.ARMS[arm][1]]
        budget = IMAGES//len(design["optics"])
        diagnostic = dict(available=0, retained=0, empty=0, filtered=0, long_available=0,
                          evaluations=0, images=0, quality_rejected=0)
        for seed in SEEDS:
            path = root/f"{arm}_{seed}.json"
            run = two.read(path)
            if (run["arm"], run["seed"]) != (arm, seed):
                raise ValueError("Incorrect arm or seed")
            loop.validate(run, two.read(path.with_suffix(".audit.json")), setup, budget=budget, seeds=SEEDS)
            expected = loop.bb.quality_limits(run["rows"][0]["stage"], setup[-1], summary["quality_margin"])
            if run["quality"] != expected:
                raise ValueError("Inconsistent quality gate")
            flags = checked_candidates(run, two.read(path.with_suffix(".shortlist.json")))
            all_rows.extend(evaluate(run, flags, design))
            early, full = pools(run)
            rows = run["rows"]
            diagnostic["evaluations"] += len(rows)
            diagnostic["images"] += sum(len(row["stage"]["images"]) for row in rows)
            diagnostic["quality_rejected"] += sum(bool(row["violations"]) for row in rows)
            filtered = screened_pool(rows[:PREFIX])
            good = {i for i, row in enumerate(rows) if row["actual"] <= LIMIT and not row["violations"]}
            diagnostic["available"] += int(any(i < PREFIX for i in good))
            diagnostic["retained"] += int(bool(good.intersection(early)))
            diagnostic["empty"] += int(not any(flags[i] for i in early))
            diagnostic["filtered"] += int(bool(good.intersection(filtered)))
            diagnostic["long_available"] += int(bool(good))
            for i in sorted(flags):
                row = run["rows"][i]
                stage = row["stage"]
                widths = [v for item in stage["images"] for v in item["image"]]
                candidates.append(dict(arm=arm, seed=seed, evaluation=i+1,
                                       early_rank=early.index(i)+1 if i in early else None,
                                       long_rank=full.index(i)+1 if i in full else None,
                                       filtered_rank=filtered.index(i)+1 if i in filtered else None,
                                       filtered_long=i in screened_pool(rows)[:1],
                                       score=row["score"], actual=row["actual"], quality=flags[i],
                                       rejected_by=", ".join(row["violations"]), **row["k1"],
                                       **{f"clean_{j//2+1}_{'xy'[j%2]}_mm": v
                                          for j, v in enumerate(widths+[None]*(8-len(widths)))}))
        summary["results"][arm] = result = dict(diagnostic=diagnostic)
        for strategy in ("prefix", "long", "repeat", "confirm"):
            result[strategy] = schedule(design["optics"], strategy)
            for gate in ("raw", "screened", "before"):
                result[strategy][gate] = summarize(group(arm, strategy, gate))

    for arm in ARMS:
        for a, b in (("repeat", "prefix"), ("repeat", "long"), ("confirm", "long"), ("confirm", "repeat")):
            summary["comparisons"][arm+"_"+a+"_minus_"+b] = {
                metric: paired_change(group(arm, a), group(arm, b), metric)
                for metric in ("passed", "wrong")}
    for strategy in ("repeat", "confirm", "long"):
        summary["comparisons"][strategy+"_joint_minus_four"] = {
            metric: paired_change(group(ARMS[1], strategy), group(ARMS[0], strategy), metric)
            for metric in ("passed", "wrong")}
    summary["injector_replays"] = len(candidates)
    loop.sw.env.write_table(root/"outcomes.csv", all_rows)
    loop.sw.env.write_table(root/"candidates.csv", candidates)
    two.fb.save(root/"summary.json", summary)
    plot(root, summary)
    return summary


def plot(root, summary):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(1, 2, figsize=(11.8, 4.6), layout="constrained", sharey=True)
    labels = ["16 evaluations", "Longer BO", "16 + remeasure", "16 + remeasure + confirm",
              "Pre-filter · longer BO", "Pre-filter · remeasure", "Pre-filter · remeasure + confirm"]
    for ax, arm, title in zip(axes, ARMS, ("QDU02 · four settings", "Joint · three settings")):
        result = summary["results"][arm]
        rows = [result[name]["screened"] for name in ("prefix", "long", "repeat", "confirm")]
        rows += [result[name]["before"] for name in ("long", "repeat", "confirm")]
        y = np.arange(len(rows))
        start = np.zeros(len(rows))
        for field, color, label in (("passed", "#00846f", "Valid match"), ("wrong", "#cc561f", "Invalid choice"),
                                    ("hold", "#dbe2eb", "Hold")):
            values = np.array([r[field]*100 for r in rows])
            ax.barh(y, values, left=start, height=.68, color=color, label=label)
            for i, value in enumerate(values):
                if value >= 9:
                    ax.text(start[i]+value/2, i, f"{value:.1f}", ha="center", va="center", fontsize=9,
                            color="#24374b" if field == "hold" else "white")
            start += values
        ax.axhline(3.5, ls="--", color="#92a0ad", lw=1)
        ax.set_yticks(y, labels)
        ax.set(xlabel="Share of decisions (%)", title=title, xlim=(0, 100), ylim=(len(rows)-.4, -.65))
        ax.tick_params(length=0, pad=6)
        ax.spines[:].set_visible(False)
    axes[0].legend(loc="upper left", bbox_to_anchor=(0, -.15), ncol=3, frameon=False, fontsize=9)
    fig.savefig(root/"recheck.png", dpi=160)
    plt.close(fig)


def run(output, base, jobs):
    output.mkdir(parents=True, exist_ok=True)
    root = Path(tempfile.mkdtemp(prefix="half_dump_recheck_", dir=output.resolve()))
    print(root, flush=True)
    if base is None:
        base = two.run(root)
    base = base.resolve()
    simulate(root, base, jobs)
    paths = [root/f"{arm}_{seed}.json" for seed in SEEDS for arm in ARMS]
    with ProcessPoolExecutor(max_workers=jobs) as pool:
        list(pool.map(partial(audit_shortlists, base=base), paths))
    collect(root, base)
    return root


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base", type=Path, help="Existing two-stage validation directory")
    parser.add_argument("--output", type=Path, default=Path(tempfile.gettempdir()))
    parser.add_argument("--jobs", type=int, default=4)
    args = parser.parse_args()
    run(args.output, args.base, args.jobs)
