#!/usr/bin/env python3
"""Compare QT06 stop rules and fractional re-solves with paired offline HALF scans."""
import argparse
from concurrent.futures import ProcessPoolExecutor
from functools import partial
from pathlib import Path
import sys
import tempfile

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from scripts import validate_matching_scan_workflow as sw

SCREENS = {"PRF07": "subset", "PRF08": "image"}
STARTS = {"B": 0., "M50": .5, "M75": .75, "D": 1., "M125": 1.25}
GAINS = (.25, .5, 1.)
STOPS = (sw.LIMIT, 1.02, 1.04)
BUDGET = 6
QT = sw.env.QT
START = sw.match.Point("QT01")
END = sw.match.Point("QT06", "exit")


def interpolate(current, goal, factor):
    if set(current) != set(QT) or set(goal) != set(QT):
        raise ValueError("Incomplete QT snapshot")
    return {n: current[n]+factor*(goal[n]-current[n]) for n in QT}


def stop(values, threshold, previous=None):
    """No full-beam observations enter the decision."""
    if (set(values) != set(SCREENS)
            or any(v is None or not np.isfinite(v) for v in values.values())):
        return "invalid"
    if max(values.values()) <= sw.LIMIT:
        return "both_in_band"
    if min(values.values()) <= threshold:
        return "review"
    if previous is not None and any(values[s] >= previous[s] for s in SCREENS):
        return "no_progress"
    return None


def replay(base, folder, current):
    changes = {**sw.snapshot(base, "B", sw.env.QL), **current}
    sw.two.track(base/"inputs", folder, base/"updated", changes)
    sw.two.check_settings(sw.two.read(base/"inputs/check.json")["lattice"],
                          sw.two.read(folder/"tracking.json")["lattice"], changes)


def estimate(model, measurement, target, k):
    initial, energy, _ = sw.match.prepare_matching_initial(model, measurement, START)
    matrix = model._map(START, END, energy, {n: {"K1": v} for n, v in k.items()})
    return max(sw.match.mismatch(sw.match.propagate(initial[p], matrix[j:j+2, j:j+2]), target[p])
               for p, j in sw.chain.PLANES)


def measure(base, folder, current, target, model, work):
    if sw.snapshot(folder.parent, folder.name, QT) != current:
        raise ValueError("Scan K1 differs from replay")
    energy = sw.scan_energy(folder, "QT02")
    inputs, values = {}, {}
    for flag, method in SCREENS.items():
        rows = sw.scan(("QT02", flag, QT, folder.name), base, work, replay=folder)
        sw.two.fb.save(work/(flag+".json"), rows)
        summary = sw.fit_summary(rows, flag, method, energy)
        if not all(v["status"] == "valid" for v in summary.values()):
            continue
        m = sw.measurement(model, "QT02", flag, energy, summary, current)
        sw.match.check_snapshot(model, m, [m.point, START, END])
        inputs[flag] = m
        values[flag] = estimate(model, m, target, current)
    return inputs, values


def solve(base, folder, current, inputs, values, model, primary, ref):
    cfg = sw.two.read(base/"inputs/workflow.json")["matching"]
    request = sw.match.MatchingRequest(inputs[primary], END, sw.limits(current, ref["original_k1"]),
                                       tolerance=sw.LIMIT-1, initial_evaluations=cfg["initial_evaluations"],
                                       max_evaluations=cfg["max_evaluations"])
    result = sw.match.solve_matching(model, request)
    sw.match.save_result(folder/("solution_"+primary+".json"), result)
    if result.status not in ("model_improved", "model_target_met"):
        return None
    for p, goal in sw.target_at(ref, "QT06").items():
        actual = result.target_twiss[p]
        np.testing.assert_allclose([actual.beta, actual.alpha], [goal.beta, goal.alpha], rtol=1e-10)
    np.testing.assert_allclose(max(result.diagnostics["before_bmag"].values()), values[primary], rtol=1e-7)
    if {n: v["current"] for n, v in result.magnets.items()} != current:
        raise ValueError("Solver changed baseline K1")
    return {n: v["suggested"] for n, v in result.magnets.items()}


def move(model, inputs, values, target, current, goal, gain):
    if goal is None:
        return None
    proposal = interpolate(current, goal, gain)
    if not all(estimate(model, inputs[s], target, proposal) < values[s] for s in SCREENS):
        return None
    return proposal


def initial(group, base, root):
    folder = root/group
    folder.mkdir()
    if group in ("B", "D"):
        source = base/group
        current = sw.snapshot(base, group, QT)
    else:
        current = interpolate(sw.snapshot(base, "B", QT), sw.snapshot(base, "D", QT), STARTS[group])
        source = folder/"replay"
        replay(base, source, current)
    # Keep measurements and optics output outside the original reference directory.
    ref = sw.two.read(base/"report.json")
    target = sw.target_at(ref, "QT06")
    model = sw.chain.isolated_model(folder, line_name="ALL_ESA")
    model.assert_unchanged(ref["stages"]["first"]["model"])
    inputs, values = measure(base, source, current, target, model, folder)
    proposals = {}
    if not stop(values, sw.LIMIT):
        for s in SCREENS:
            goal = solve(base, folder, current, inputs, values, model, s, ref)
            for gain in GAINS:
                proposals[s, gain] = move(model, inputs, values, target, current, goal, gain)
    print(group, values, flush=True)
    return source, current, values, proposals


def trajectory(job, base, root):
    group, primary, gain, first = job
    source, current, values, proposals = first
    ref = sw.two.read(base/"report.json")
    target = sw.target_at(ref, "QT06")
    path = root/group/f"{primary}_{gain}"
    path.mkdir()
    model = sw.chain.isolated_model(path, line_name="ALL_ESA")
    model.assert_unchanged(ref["stages"]["first"]["model"])
    history = []
    previous = None
    for step in range(BUDGET+1):
        if step:
            source = path/str(step)
            replay(base, source, current)
            inputs, values = measure(base, source, current, target, model, source)
        reason = stop(values, sw.LIMIT, previous)
        if not reason and step == BUDGET:
            reason = "budget"
        if not reason:
            if step == 0:
                proposal = proposals[primary, gain]
            else:
                goal = solve(base, source, current, inputs, values, model, primary, ref)
                proposal = move(model, inputs, values, target, current, goal, gain)
            if proposal is None:
                reason = "no_joint_improvement"
        history.append((source, dict(group=group, primary=primary, gain=gain, step=step,
                                     action=reason or "step", **{s: values.get(s) for s in SCREENS}, **current)))
        if reason:
            break
        previous, current = values, proposal
    # Score the frozen sequence only after every action has been decided.
    for folder, row in history:
        actual = sw.tracked(folder, target, "QT06")
        row.update(truth_x=actual["x"], truth_y=actual["y"])
    print(group, primary, gain, step, reason, flush=True)
    return [row for _, row in history]


def endpoint(history, threshold):
    """A wider pause band can only shorten a path. Never select its best tracked round."""
    previous = None
    for row in history:
        values = {s: row[s] for s in SCREENS}
        reason = stop(values, threshold, previous)
        if reason or row["action"] != "step":
            return row, reason or row["action"]
        previous = values
    raise ValueError("Unfinished trajectory")


def summarize(history, threshold):
    row, reason = endpoint(history, threshold)
    first = history[0]
    before, after = (max(r["truth_x"], r["truth_y"]) for r in (first, row))
    return dict(group=row["group"], primary=row["primary"], gain=row["gain"], pause=threshold,
                steps=row["step"], reason=reason, before=before, after=after,
                initial_met=int(before <= sw.LIMIT), final_met=int(after <= sw.LIMIT),
                lost_match=int(before <= sw.LIMIT < after),
                missed_start=int(not row["step"] and before > sw.LIMIT),
                worse=int(after > before), max_delta_k1=max(abs(row[n]-first[n]) for n in QT))


def plot(root, results):
    from matplotlib.colors import ListedColormap
    from matplotlib.figure import Figure

    columns = [(group, s) for group in STARTS for s in SCREENS]
    rules = [(t, g) for t in STOPS for g in GAINS]
    lookup = {(r["pause"], r["gain"], r["group"], r["primary"]): r for r in results}
    cells = [[lookup[t, g, group, s] for group, s in columns] for t, g in rules]
    fig = Figure(figsize=(12, 6.4))
    ax = fig.add_axes([.14, .09, .84, .68])
    colors = ["#daf3e9", "#ffebcc", "#ffd1cf"]
    codes = [[2 if r["lost_match"] else 1-r["final_met"] for r in row] for row in cells]
    ax.imshow(codes, cmap=ListedColormap(colors), vmin=0, vmax=2, aspect="auto")
    for i, row in enumerate(cells):
        for j, r in enumerate(row):
            ax.text(j, i, f'{r["after"]:.5f}', ha="center", va="center", color="#16324a", fontsize=10)
    ax.set_xticks(range(len(columns)), [f"{group} / {s[-2:]}" for group, s in columns])
    ax.set_yticks(range(len(rules)), [f"{t:.2f}    /    {g:>4.0%}" for t, g in rules])
    ax.xaxis.tick_top()
    ax.tick_params(length=0, pad=8)
    for i in range(2, len(columns), 2):
        ax.axvline(i-.5, color="white", lw=3)
    for i in range(3, len(rules), 3):
        ax.axhline(i-.5, color="white", lw=3)
    ax.spines[:].set_visible(False)
    fig.text(.02, .93, "QT06 exit    /    Final tracked Bmag, larger of X and Y", size=16, weight="bold")
    fig.text(.02, .875, "Rows show pause threshold and step fraction. Columns pair each start with PRF07 or PRF08.")
    for x, label, color in zip((.02, .21, .43), ("Within 1.01", "Still above 1.01", "Lost an existing match"), colors):
        fig.text(x, .022, label, bbox=dict(fc=color, ec="none", pad=4))
    fig.savefig(root/"comparison.png", dpi=140)


def report(root, histories):
    sw.env.write_table(root/"history.csv", [row for h in histories for row in h])
    results = [summarize(h, threshold) for threshold in STOPS for h in histories]
    sw.env.write_table(root/"outcomes.csv", results)
    plot(root, results)
    for threshold in STOPS:
        for gain in GAINS:
            rows = [r for r in results if r["pause"] == threshold and r["gain"] == gain]
            print(threshold, gain, {k: sum(r[k] for r in rows)
                                    for k in ("steps", "final_met", "lost_match", "missed_start", "worse")})


def run(output, base, jobs):
    output.mkdir(parents=True, exist_ok=True)
    root = Path(tempfile.mkdtemp(prefix="half_steps_", dir=output.resolve()))
    print("Output", root, flush=True)
    if base is None:
        base = sw.two.run(root)
    if sw.snapshot(base, "B", sw.env.QL) != sw.snapshot(base, "D", sw.env.QL):
        raise ValueError("B and D need the same QL settings")
    sw.reliability.paired_qt(base/"B", base/"D")
    with ProcessPoolExecutor(max_workers=jobs) as pool:
        first = list(pool.map(partial(initial, base=base, root=root), STARTS))
        tasks = [(g, s, gain, f) for g, f in zip(STARTS, first, strict=True) for s in SCREENS for gain in GAINS]
        histories = list(pool.map(partial(trajectory, base=base, root=root), tasks))
    report(root, histories)
    return root


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base", type=Path, help="Existing two-stage study directory")
    parser.add_argument("--output", type=Path, default=Path(tempfile.gettempdir()))
    parser.add_argument("--jobs", type=int, default=4)
    args = parser.parse_args()
    run(args.output, args.base, args.jobs)
