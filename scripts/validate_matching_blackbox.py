#!/usr/bin/env python3
"""V3.4. Offline, paired RF Matching on the same HALF injector sample as V3.3."""
import argparse
from concurrent.futures import ProcessPoolExecutor
import csv
import json
import math
from pathlib import Path
import sys
import tempfile

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from scripts import validate_matching_feedback as fb
from half_linac.src.apps.emit_measure.algorithms import emittance_bo, emittance_constrained_bo, emittance_rcds

MARGIN = .05
LOCAL = .2
SEEDS = (17, 29, 43)
BUDGET = 48
CASE = "RF"


def quality(obs, reference):
    """Positive log ratios mean degradation. Use the worse plane for each constraint."""
    if obs["entering"] != reference["entering"]:
        raise ValueError("Different entrance particle counts")
    changes = [math.log((obs["lost"]+1)/(reference["lost"]+1))]
    for key in ("norm_um", "peak_mm"):
        changes.append(math.log(max(obs[p][key]/reference[p][key] for p in "xy")))
    return tuple(changes)


def feasible(obs, reference, margin=MARGIN):
    loss, emit, peak = quality(obs, reference)
    return loss <= 0 and max(emit, peak) <= math.log(1. + margin)


def worst(obs):
    return max(obs[p]["bmag"] for p in "xy")


def objective(obs):
    return math.log(worst(obs))


def probes(initial, low, high):
    """One inward 0.08 m^-2 probe per magnet. Charge each to both BO budgets."""
    for i in range(len(initial)):
        point = initial.copy()
        if high[i]-point[i] >= point[i]-low[i]:
            point[i] = min(high[i], point[i]+.08)
        else:
            point[i] = max(low[i], point[i]-.08)
        yield point


def search(kind, random_seed, budget, initial, low, high, reference, evaluate, *, local=False):
    """Each evaluation is independent. The known common solution is free to every method."""
    if kind == "rcds":
        first = True

        def rcds_score(point):
            nonlocal first
            if first:
                np.testing.assert_allclose(point, initial, rtol=0, atol=1e-12)
                first = False
                return objective(reference)
            return objective(evaluate(point))

        emittance_rcds.optimize_currents(rcds_score, low, high, initial, budget+1,
                                         initial_step=.1, noise=0.)
        return
    if kind not in ("bo", "cbo"):
        raise ValueError(kind)
    constrained = kind == "cbo"

    def sample(point, obs):
        return point, objective(obs), quality(obs, reference) if constrained else ()

    def score(point):
        _, value, constraints = sample(point, evaluate(point))
        return (value, constraints) if constrained else value

    design = [sample(initial, reference)]
    for point in probes(initial, low, high):
        design.append(sample(point, evaluate(point)))
    if local:
        low, high = np.maximum(low, initial-LOCAL), np.minimum(high, initial+LOCAL)
    remaining = budget-len(initial)
    # Shared start, six coordinate probes and six Latin hypercube samples.
    options = dict(initial_samples=13, exploration=.001, random_seed=random_seed,
                   seed_observations=design)
    if constrained:
        bounds = [(None, 0.), (None, math.log(1. + MARGIN)), (None, math.log(1. + MARGIN))]
        emittance_constrained_bo.optimize_currents(score, low, high, initial, remaining,
                                                   constraint_bounds=bounds, **options)
    else:
        emittance_bo.optimize_currents(score, low, high, initial, remaining, **options)


def trial(task):
    source, output, kind, seed, budget, local = task
    label = kind if seed is None else f"{kind}_{seed}"
    if local:
        label = "local_" + label
    work = output/label
    work.mkdir()
    base = source/"inputs"
    model, _, _, overrides = fb.study.prepare_model(base, work, CASE)
    solution, _ = fb.match.load_result(source/CASE/"solution.json")
    model.assert_unchanged(solution.model["fingerprint"])
    if overrides != solution.request["measurement"]["overrides"]:
        raise ValueError("Snapshot differs from frozen VM")
    names = list(solution.magnets)
    original = {n: solution.magnets[n]["current"] for n in names}
    initial = {n: solution.magnets[n]["suggested"] for n in names}
    limits = solution.request["magnets"]
    low, high = np.array([fb.match.MagnetLimit(**limits[n]).bounds(original[n]) for n in names]).T
    reference = json.loads((source/CASE/"initial/observation.json").read_text())
    rows = [dict(step=0, k1=initial, observation=reference)]
    cache = {tuple(initial.values()): reference}

    def evaluate(point):
        step = len(rows)
        if step > budget:
            raise ValueError("Evaluation budget exceeded")
        values = dict(zip(names, map(float, point), strict=True))
        fb.snap_zero(solution, original, values)
        # Each trial starts from the original VM state, never from the previous query.
        fb.validate_step(solution, original, values)
        key = tuple(values.values())
        cached = key in cache
        if not cached:
            with tempfile.TemporaryDirectory(dir=work) as folder:
                cache[key] = fb.observe(base, Path(folder)/"sample", CASE, model, solution, values)
        obs = cache[key]
        rows.append(dict(step=step, k1=values, observation=obs, cached=cached))
        fb.save(work/f"step_{step:03d}.json", rows[-1])
        if step % 8 == 0 or kind == "response":
            print(label, step, "best", round(min(worst(r["observation"]) for r in rows), 6),
                  "feasible", round(min(worst(r["observation"]) for r in rows
                                        if feasible(r["observation"], reference)), 6), flush=True)
        return obs

    if kind == "grid":
        # Post-hoc check of the narrow feasible region. No results enter BO.
        for x in range(5):
            for y in range(5):
                if x or y:
                    settings = dict(initial, QL07=initial["QL07"]+.02*x, QL11=initial["QL11"]+.02*y)
                    evaluate([settings[n] for n in names])
    elif kind == "response":
        current, observed = initial, reference
        for _ in range(budget):
            if worst(observed)-1 <= solution.request["tolerance"]:
                break
            values, info = fb.response_step(model, solution, current, observed)
            if values is None:
                break
            fb.snap_zero(solution, current, values)
            fb.validate_step(solution, current, values)
            observed = evaluate([values[n] for n in names])
            rows[-1]["model_evaluations"] = info["evaluations"]
            current = values
    else:
        search(kind, seed, budget, np.array(list(initial.values())), low, high, reference, evaluate, local=local)
    model.assert_unchanged(solution.model["fingerprint"])
    record = dict(kind=kind, seed=seed, local=local, rows=rows)
    fb.save(work/"trial.json", record)
    return record


def experiments(source, root, budget, seeds):
    for local in (False, True):
        for seed in seeds:
            for kind in ("bo", "cbo"):
                yield source, root, kind, seed, budget, local
    for kind in ("rcds", "response"):
        yield source, root, kind, None, budget, False


def best(rows, margin=None):
    """Include the original suggestion. An optimizer need not beat this fallback."""
    ref = rows[0]["observation"]
    choices = (r for r in rows if margin is None or feasible(r["observation"], ref, margin))
    return min(choices, key=lambda r: worst(r["observation"]))


def summarize(record, tolerance):
    rows = record["rows"]
    reference = rows[0]["observation"]
    attempts = rows[1:]
    eligible = [r for r in attempts if feasible(r["observation"], reference)]
    improved = [r for r in eligible if all(r["observation"][p]["bmag"] < reference[p]["bmag"]
                                          for p in "xy")]
    targets = [r for r in attempts if worst(r["observation"])-1 <= tolerance]
    return dict(kind=record["kind"], local=record["local"], seed=record["seed"],
                calls=len(attempts), cached=sum(r["cached"] for r in attempts),
                valid_calls=len(eligible), optics_hits=len(targets),
                both_improved_calls=len(improved),
                both_improved=min(improved, key=lambda r: worst(r["observation"]), default=None),
                joint_hits=sum(feasible(r["observation"], reference) for r in targets),
                peak_loss=max((r["observation"]["lost"] for r in attempts), default=0),
                optical=best(rows), accepted=best(rows, MARGIN), strict=best(rows, 0.))


def verify_records(records, solution, reference, budget):
    """Check paired BO starts before comparing any method."""
    settings = {n: m["suggested"] for n, m in solution.magnets.items()}
    original = {n: m["current"] for n, m in solution.magnets.items()}
    paired = {}
    for record in records:
        rows, kind = record["rows"], record["kind"]
        if len(rows)-1 > (24 if kind == "grid" else budget):
            raise ValueError("Too many trial rows")
        if rows[0]["k1"] != settings or rows[0]["observation"] != reference:
            raise ValueError("Different initial beam or K1")
        if kind in ("bo", "cbo"):
            if len(rows) != budget+1:
                raise ValueError("Incomplete BO budget")
            start = [(r["k1"], r["observation"]) for r in rows[:13]]
            key = record["local"], record["seed"]
            if paired.setdefault(key, start) != start:
                raise ValueError("Paired BO initial samples differ")
        for i, row in enumerate(rows):
            obs = row["observation"]
            if row["step"] != i or not math.isfinite(objective(obs)):
                raise ValueError("Invalid trial sequence or Bmag")
            fb.validate_step(solution, original, row["k1"])
            if record["local"] and any(abs(k-settings[n]) > LOCAL+1e-12 for n, k in row["k1"].items()):
                raise ValueError("Local trial left its search region")
            if obs["entering"] != reference["entering"] or not 0 <= obs["lost"] < obs["entering"]:
                raise ValueError("Inconsistent particle counts")


def export(root, source, records, hashes, budget, seeds):
    solution, _ = fb.match.load_result(source/CASE/"solution.json")
    reference = json.loads((source/CASE/"initial/observation.json").read_text())
    verify_records(records, solution, reference, budget)
    if hashes != fb.fingerprints(source/"inputs"):
        raise ValueError("Frozen inputs changed")
    tol = solution.request["tolerance"]
    version = next(s.split(",")[0] for s in (root/"check"/"tracking.log").read_text().splitlines()
                   if "This is elegant" in s)
    summary = dict(elegant=version, sha256=hashes, model_fingerprint=solution.model["fingerprint"],
                   tolerance=tol, budget=budget, random_seeds=list(seeds), local_radius=LOCAL,
                   margin=MARGIN, initial=reference, magnets=solution.magnets,
                   limits=solution.request["magnets"], target=solution.request["target"],
                   target_twiss={p: vars(target) for p, target in solution.target_twiss.items()},
                   results=[summarize(r, tol) for r in records])
    fb.save(root/"summary.json", summary)
    data = []
    for run in records:
        for r in run["rows"]:
            o = r["observation"]
            row = dict(method=run["kind"], local=run["local"], seed=run["seed"],
                       step=r["step"], cached=r.get("cached", False), **r["k1"],
                       worst_bmag=worst(o), optics_met=worst(o)-1 <= tol,
                       quality_met=feasible(o, reference), strict=feasible(o, reference, 0.),
                       entering=o["entering"], lost=o["lost"], transmission_pct=o["transmission_pct"],
                       energy_mev=o["energy_mev"])
            for p in "xy":
                row.update({p+"_"+k: v for k, v in o[p]["twiss"].items()})
                for k in ("bmag", "rms_mm", "norm_um", "peak_mm", "peak_m"):
                    row[p+"_"+k] = o[p][k]
            data.append(row)
    with (root/"trials.csv").open("w", newline="") as out:
        writer = csv.DictWriter(out, fieldnames=list(data[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(data)
    plot(root, records, reference, tol)
    return summary


def check_source(source, root):
    """Replay and compare the start point, even when using a previous V3.3 directory."""
    base = source/"inputs"
    hashes = fb.fingerprints(base)
    if (source/"report.json").exists():
        report = json.loads((source/"report.json").read_text())
        if hashes != report["sha256"]:
            raise ValueError("V3.3 input fingerprint mismatch")
    solution, _ = fb.match.load_result(source/CASE/"solution.json")
    model, _, _, overrides = fb.study.prepare_model(base, root, CASE)
    model.assert_unchanged(solution.model["fingerprint"])
    if (solution.status not in ("model_target_met", "model_improved")
            or overrides != solution.request["measurement"]["overrides"]
            or solution.start != vars(fb.match.Point("QL07"))
            or solution.request["target"] != vars(fb.match.Point("QT01"))):
        raise ValueError("Incompatible RF matching solution")
    initial = {n: m["suggested"] for n, m in solution.magnets.items()}
    observed = fb.observe(base, root/"check", CASE, model, solution, initial)
    if observed != json.loads((source/CASE/"initial/observation.json").read_text()):
        raise ValueError("Cannot reproduce the common initial observation")
    return hashes


def run(output, source, budget, seeds, jobs):
    if budget < 18 or jobs < 1 or not seeds or min(seeds) < 0 or len(set(seeds)) != len(seeds):
        raise ValueError("Use at least 18 evaluations, positive workers and distinct nonnegative seeds")
    output.mkdir(exist_ok=True, parents=True)
    root = Path(tempfile.mkdtemp(prefix="matching_v34_", dir=output.resolve()))
    print("Output", root, flush=True)
    if source is None:
        source = root
        (root/"inputs").mkdir()
        fb.v2.freeze(root/"inputs")
        fb.prepare((root/"inputs", root, CASE))
    source = source.resolve()
    hashes = check_source(source, root)
    tasks = list(experiments(source, root, budget, seeds))
    tasks.append((source, root, "grid", None, 24, False))
    with ProcessPoolExecutor(max_workers=jobs) as pool:
        records = list(pool.map(trial, tasks))
    export(root, source, records, hashes, budget, seeds)
    return root


def plot(root, records, reference, tol):
    from matplotlib.figure import Figure
    from matplotlib.ticker import MaxNLocator

    fig = Figure(figsize=(11.6, 7.6), layout="constrained")
    (raw, accepted), (compare, trade) = fig.subplots(2, 2)
    names = dict(response="Response", rcds="RCDS", bo="BO", cbo="Constrained BO")
    colors = dict(response="#a64d24", rcds="#8760a9", bo="#285ca6", cbo="#008474")
    panels = [(raw, "A    Full range   /   Best optics"),
              (accepted, "B    Local range   /   Best within quality limits"),
              (compare, "C    Best optics vs. best within limits"),
              (trade, "D    Local trials passing all quality limits")]
    for ax, title in panels:
        ax.set_title(title, fontsize=12, loc="left", color="#17344b", weight="bold", pad=9)
        ax.spines[["top", "right"]].set_visible(False)
        ax.grid(axis="y", color="#e0e7ee")
        ax.set_axisbelow(True)
        ax.tick_params(labelsize=9)
    for ax, local in ((raw, False), (accepted, True)):
        ax.set_xlabel("Additional evaluations")
        ax.set_ylabel("Best max(Bmag X, Y)")
        ax.xaxis.set_major_locator(MaxNLocator(integer=True))
        for kind in names:
            series = []
            for run in records:
                if run["local"] != local or run["kind"] != kind:
                    continue
                values = [worst(r["observation"]) if not local or feasible(r["observation"], reference)
                          else np.inf for r in run["rows"]]
                series.append(np.minimum.accumulate(values))
            if not series:
                continue
            x = np.arange(len(series[0]))
            y = np.median(series, axis=0)
            if len(series) > 1:
                ax.fill_between(x, np.min(series, axis=0), np.max(series, axis=0),
                                alpha=.10, color=colors[kind])
            ax.plot(x, y, lw=2, color=colors[kind], label=names[kind])
            ax.scatter(x[-1], y[-1], s=18, color=colors[kind])
        if not local:
            ax.axhline(1+tol, ls=":", lw=1.2, color="#617284")
        ax.legend(loc="best", fontsize=8, ncol=2, frameon=False)

    labels = []
    for kind, local in [(k, False) for k in names] + [("bo", True), ("cbo", True)]:
        runs = [r for r in records if r["kind"] == kind and r["local"] == local]
        x = len(labels)
        labels.append(("Local " if local else "") + ("CBO" if kind == "cbo" else names[kind]))
        scores = [np.median([worst(best(r["rows"], m)["observation"]) for r in runs])
                  for m in (None, MARGIN)]
        compare.plot([x, x], scores, color="#bdc9d3", lw=3)
        for score, color, label in zip(scores, ("#ad5026", "#008474"), ("Optics only", "Quality required")):
            compare.scatter(x, score, color=color, s=42, zorder=3, label=label if x == 0 else None)
        if local:
            points = [row["observation"] for run in runs for row in run["rows"][1:]
                      if feasible(row["observation"], reference)]
            trade.scatter([o["lost"] for o in points], [worst(o) for o in points],
                          s=23, alpha=.72, color=colors[kind], label=names[kind])
    compare.set_xticks(range(len(labels)), labels, rotation=18)
    compare.set_ylabel("Best max(Bmag X, Y)")
    compare.margins(y=.17)
    compare.legend(loc="upper center", ncol=2, fontsize=8, frameon=False)
    trade.scatter(reference["lost"], worst(reference), marker="*", s=115, c="#ad5026", label="Start")
    trade.set_xlabel("Lost particles")
    trade.set_ylabel("max(Bmag X, Y)")
    trade.legend(loc="best", fontsize=8, frameon=False)
    fig.suptitle("HALF   /   Matching across RF     ·     QL07 to QT01", size=15, weight="bold")
    fig.savefig(root/"comparison.png", dpi=150)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--feedback", type=Path, help="reuse the frozen inputs and solution of a V3.3 run")
    parser.add_argument("--output", type=Path, default=Path(tempfile.gettempdir()))
    parser.add_argument("--budget", type=int, default=BUDGET, help="additional trials per optimizer")
    parser.add_argument("--seeds", type=int, nargs="+", default=SEEDS)
    parser.add_argument("--jobs", type=int, default=4)
    args = parser.parse_args()
    run(args.output, args.feedback, args.budget, args.seeds, args.jobs)
