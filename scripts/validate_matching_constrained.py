#!/usr/bin/env python3
"""V3.26. Paired, offline screen feedback with downstream width and QT06 limits."""
import argparse
import csv
from concurrent.futures import ProcessPoolExecutor
from functools import partial
from pathlib import Path
import sys
import tempfile

import numpy as np
from scipy.optimize import minimize

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from scripts import validate_matching_closed_loop as loop

stress, joint, two = loop.stress, loop.joint, loop.two
POLICIES = ("A", "A_repeat", "B", "C", "D")
WIDTHS = [loop.SCREENS.index(n)*4+j for n in joint.d.SCREENS for j in (0, 1)]
GUARD = .095
QT_TARGET = 1.0085
BAND = .0006


def initial_jobs(meta):
    qt = stress.settings(meta)["qt"]
    for case, label, k in loop.initial_jobs(meta):
        yield case, label, k
        if case["family"] in ("magnet", "twiss", "spectrum", "orbit"):
            yield case, "qt", qt+case["dk"]


def calibrate(root, meta):
    """Predict the counterfactual QT-only widths without using a test-case replay."""
    model = loop.calibrate(root, meta)
    qt = stress.settings(meta)["qt"]
    cases = {c["name"]: c for c in stress.scenarios()}

    def sample(name):
        case = cases[name]
        trial = joint.evaluate(root, meta, case["group"], name+"_qt")
        np.testing.assert_array_equal(trial["k"], qt+case["dk"])
        return loop.screens(root, meta, case, "qt")[WIDTHS]

    response = np.column_stack([.5*(sample(k+"_plus")-sample(k+"_minus")) for k in loop.FACTORS])
    model.update(ratio=model["obs"][WIDTHS]-sample("nominal"),
                 diff=model["H"][WIDTHS]-response, W=model["Hk"][WIDTHS])
    return model


def width_ratio(model, history, offset):
    state, _ = loop.posterior(model, history)
    return model["ratio"]+model["diff"]@state+model["W"]@offset


def selected(policy):
    if policy == "B":
        return slice(-2, None)
    if policy in ("C", "D"):
        return slice(None)
    if policy in ("A", "A_repeat"):
        return slice(0, 0)
    raise ValueError(f"Unknown feedback policy {policy}")


def width_max(ratios):
    return float(np.max(np.abs(np.expm1(ratios)), initial=0.))


def risk(samples, strict):
    if strict:
        return float(1+np.quantile((samples[:, :4].reshape(-1, 2, 2)**2).sum(axis=2).max(axis=1), .9))
    return loop.risk(samples)


def constrained_step(model, error, offset, ratio, policy, plain):
    """Use the same least squares as V3.25 for B/C, prioritize QT06 for D."""
    jac = model["J"]
    w = model["W"][selected(policy)]
    strict = policy == "D"
    if not strict and width_max(ratio+w@plain) <= GUARD:
        return plain
    lo = np.maximum(-loop.STEP, -loop.TOTAL-offset)
    hi = np.minimum(loop.STEP, loop.TOTAL-offset)

    def cost(u):
        step = u*loop.STEP
        if strict:
            value, grad = joint.merit(error+jac@step, "sep")
            return 100*(value+step@step), 100*loop.STEP*(jac.T@grad+2*step)
        diff = jac@step+loop.GAIN*(error-model["error"])
        penalty = loop.PENALTY**2
        return 100*(diff@diff+penalty*(step@step)), 200*loop.STEP*(jac.T@diff+penalty*step)

    def margins(u):
        step = u*loop.STEP
        ratio_next = ratio+w@step
        limits = np.r_[ratio_next-np.log1p(-GUARD), np.log1p(GUARD)-ratio_next]
        if strict:
            qt = (error+jac@step)[:4].reshape(2, 2)
            limits = np.r_[limits, QT_TARGET-1-(qt**2).sum(axis=1)]
        return 100*limits

    def solve(initial, tolerance):
        return minimize(cost, initial, jac=True, method="SLSQP",
                        bounds=list(zip(lo/loop.STEP, hi/loop.STEP)),
                        constraints=dict(type="ineq", fun=margins),
                        options=dict(ftol=tolerance, maxiter=200))

    result = solve(np.zeros(6), 1.e-10)
    # SLSQP can stall at an active bound within roundoff of the feasible side.
    if result.status == 8 and min(margins(result.x)) >= -1.e-7:
        result = solve(result.x, 1.e-8)
    if not result.success or min(margins(result.x)) < -1.e-7:
        return None
    return result.x*loop.STEP


def decide(model, history, offset, policy):
    error, cov = loop.estimate(model, history, offset)
    plain = loop.correction(model, error, offset)
    samples = loop.samples_for(model, error, cov)
    strict = policy == "D"
    ratio = width_ratio(model, history, offset)
    r = ratio[selected(policy)]
    limit = joint.env.LIMIT if strict else stress.DUAL_LIMIT
    before = risk(samples, strict)
    action = "apply"
    step = plain
    if before <= limit and width_max(r) <= GUARD:
        action = "within_limit"
    elif r.size:
        step = constrained_step(model, error, offset, r, policy, plain)
        if step is None:
            action = "solver_hold"
            step = np.zeros(6)
    after = before
    if action == "apply":
        after = risk(samples+model["J"]@step, strict)
        if before-after < loop.MIN_GAIN and width_max(r) <= GUARD:
            action = "small_gain"
    if action != "apply":
        step = np.zeros(6)
    return step, dict(action=action, risk_before=before, risk_proposed=after,
                      predicted_width_pct=100*width_max(ratio+model["W"]@step))


def feedback(model, history, offset, policy, index, iteration, obs):
    def read(frame):
        return obs+loop.noise(index, frame)-model["obs"]-model["Hk"]@offset

    history.append(read(iteration))
    step, info = decide(model, history, offset, policy)
    initial = info["action"]
    first_risk = info["risk_before"]
    limit = joint.env.LIMIT if policy == "D" else stress.DUAL_LIMIT
    repeat = policy != "A" and abs(first_risk-limit) <= BAND
    if repeat:
        # A second frame at the same command shares the fixed instrument bias.
        history.append(read(100+iteration))
        step, info = decide(model, history, offset, policy)
    return step, dict(info, repeat=repeat, first_action=initial, first_risk=first_risk)


def simulate(pool, root, meta):
    model = calibrate(root, meta)
    reference = stress.settings(meta)["joint"]
    active = {(i, p): (c, "joint", np.zeros(6), [])
              for i, c in enumerate(loop.scenarios()) for p in POLICIES}
    trace = []
    for iteration in range(1, loop.ROUNDS+1):
        jobs = {}
        for (i, p), (c, label, offset, history) in list(active.items()):
            obs = loop.screens(root, meta, c, label)
            step, event = feedback(model, history, offset, p, i, iteration, obs)
            offset = offset+step
            command = reference+offset
            if event["action"] == "apply":
                key = (i, tuple(command))
                if key not in jobs:
                    jobs[key] = (c, f"{p}{iteration}", command+c["dk"])
                label = jobs[key][1]
                active[i, p] = (c, label, offset, history)
            else:
                del active[i, p]
            trace.append(dict(case=c["name"], strategy=p, iteration=iteration, label=label,
                              step_max=max(abs(step)), **event, **dict(zip(joint.QT, command))))
        list(pool.map(partial(stress.track, root=root), jobs.values()))
        two.fb.save(root/"trace.json", trace)
    return trace


def measure(root, meta, case, policy, events, settings, baseline):
    """Read hidden tracking outcomes after the last decision, without selecting the best round."""
    def checked(label, command):
        result = joint.evaluate(root, meta, case["group"], case["name"]+"_"+label)
        np.testing.assert_array_equal(result["k"], command+case["dk"])
        return result

    if not 1 <= len(events) <= loop.ROUNDS:
        raise ValueError("Missing or excessive decisions")
    previous = checked("joint", settings["joint"])
    history = []
    steps = 0
    for i, event in enumerate(events, 1):
        apply = event["action"] == "apply"
        if (event["iteration"] != i or (not apply and i != len(events)) or
                (apply and i == len(events) and i < loop.ROUNDS)):
            raise ValueError("Incomplete or inconsistent control history")
        command = np.array([event[n] for n in joint.QT])
        result = checked(event["label"], command)
        if not apply:
            np.testing.assert_array_equal(previous["k"], result["k"])
        steps += int(apply)
        row = loop.score(meta, case, policy, result, baseline, steps)
        before = previous["bmag"][:2] if policy == "D" else previous["bmag"]
        after = result["bmag"][:2] if policy == "D" else result["bmag"]
        history.append(dict(event, true_before=max(before), true_after=max(after),
                            actual_width_pct=row["width_pct"], both_pass=row["both_pass"],
                            joint_pass=row["joint_pass"], qt_pass=row["qt_pass"]))
        previous = result
    row.update(repeats=sum(t["repeat"] for t in events),
               changed=sum(t["action"] != t["first_action"] for t in events),
               stop=events[-1]["action"] if not apply else "round_limit",
               qt_max=max(previous["bmag"][:2]), sep_max=max(previous["bmag"][2:]),
               predicted_width_pct=events[-1]["predicted_width_pct"],
               width_ok=bool(row["width_pct"] <= stress.SCREEN_LIMIT),
               strict_pass=row["joint_pass"] and row["qt_pass"])
    return row, history


def aggregate(rows):
    summary = []
    for family in ("mixed", "combined", "fresh", "nominal", "transfer"):
        panel = [r for r in rows if r["family"] == family or
                 (family == "mixed" and r["family"] in ("combined", "fresh"))]
        baseline = {r["case"]: r for r in panel if r["strategy"] == "A"}
        for policy in POLICIES:
            data = [r for r in panel if r["strategy"] == policy]
            if not data or len(data) != len(baseline) or {r["case"] for r in data} != set(baseline):
                raise ValueError("Unpaired results")
            counts = {k: sum(r[k] for r in data) for k in (
                "steps", "repeats", "changed", "qt_pass", "both_pass", "width_ok",
                "envelope_and_loss_ok", "joint_pass", "strict_pass")}
            summary.append(dict(family=family, strategy=policy, n=len(data), **counts,
                                gained=sum(r["joint_pass"] and not baseline[r["case"]]["joint_pass"] for r in data),
                                lost=sum(not r["joint_pass"] and baseline[r["case"]]["joint_pass"] for r in data),
                                qt_max=max(r["qt_max"] for r in data), sep_max=max(r["sep_max"] for r in data),
                                width_max_pct=max(r["width_pct"] for r in data),
                                width_mae_pct=float(np.mean([abs(r["predicted_width_pct"]-r["width_pct"])
                                                             for r in data]))))
    return summary


def sensitivity(rows):
    """Rescore fixed trajectories only. No refit or re-selection at different limits."""
    for policy in POLICIES:
        panel = [r for r in rows if r["family"] in ("fresh", "combined") and r["strategy"] == policy]
        for width in (9., 9.5, 10., 11., 12., 15., 17.):
            yield dict(strategy=policy, width_limit_pct=width, n=len(panel),
                       passed=sum(r["both_pass"] and r["envelope_and_loss_ok"] and r["width_pct"] <= width
                                  for r in panel))


def report(root):
    trace = two.read(root/"trace.json")
    meta = two.read(root/"inputs.json")
    settings = stress.settings(meta)
    rows, history = [], []
    for case in loop.scenarios():
        name = case["name"]
        baseline = joint.evaluate(root, meta, case["group"], name+"_qt")
        np.testing.assert_array_equal(baseline["k"], settings["qt"]+case["dk"])
        for policy in POLICIES:
            events = [t for t in trace if t["case"] == name and t["strategy"] == policy]
            row, h = measure(root, meta, case, policy, events, settings, baseline)
            rows.append(row)
            history.extend(h)
    if len(history) != len(trace):
        raise ValueError("Unexpected trace records")
    check_reference(rows)
    stats = aggregate(rows)
    for name, data in (("cases", rows), ("summary", stats), ("history", history),
                       ("sensitivity", list(sensitivity(rows)))):
        joint.env.write_table(root/f"{name}.csv", data)
    model = calibrate(root, meta)
    two.fb.save(root/"report.json", dict(
        model=meta["model"], groups=meta["groups"], targets=joint.TARGETS,
        aperture=joint.MAIN, seed=loop.SEED, policies=POLICIES,
        reference={s: dict(zip(joint.QT, settings[s])) for s in ("joint", "qt")},
        factors=loop.FACTORS, screens=joint.d.SCREENS, band=BAND, width_guard=GUARD,
        qt_target=QT_TARGET, qt_limit=joint.env.LIMIT, both_limit=stress.DUAL_LIMIT,
        screen_limit_pct=stress.SCREEN_LIMIT, peak_factor=joint.PEAK_FACTOR,
        response={k: model[k].tolist() for k in ("ratio", "diff", "W")},
        mixed=[r for r in stats if r["family"] == "mixed"]))
    return rows, stats


def check_reference(rows):
    """Require the A arm to reproduce V3.25 D, including the actual K1 and stop count."""
    with (stress.REFERENCE.parent/"half_matching_closed_loop_cases.csv").open() as stream:
        prior = {r["case"]: r for r in csv.DictReader(stream) if r["strategy"] == "D"}
    columns = (*joint.QT, "steps", "worst_bmag", "width_pct", "lost")
    for row in rows:
        if row["strategy"] == "A":
            ref = prior.pop(row["case"])
            np.testing.assert_allclose([row[k] for k in columns], [float(ref[k]) for k in columns],
                                       rtol=0, atol=1.e-9)
    if prior:
        raise ValueError("Missing V3.25 reference cases")


def plot(root, rows, stats):
    from matplotlib.figure import Figure
    from matplotlib.ticker import FormatStrFormatter

    fig = Figure(figsize=(12, 7.4), layout="constrained")
    (counts, trade), (width, panels) = fig.subplots(2, 2)
    labels = ["A", "A + repeat", "B", "C", "D"]
    colors = ["#6a7585", "#2963ab", "#81589c", "#007c6e", "#ba4c19"]
    for ax in (counts, trade, width, panels):
        ax.spines[["top", "right"]].set_visible(False)
        ax.set_axisbelow(True)
        ax.grid(axis="y", color="#dde6ef")
    mixed = [r for r in stats if r["family"] == "mixed"]
    x = np.arange(len(POLICIES))
    for i, (key, name, color) in enumerate((("both_pass", "Both exits", colors[1]),
                                           ("joint_pass", "All checks", colors[3]),
                                           ("qt_pass", "QT06 ≤ 1.01", colors[4]))):
        bars = counts.bar(x+(i-1)*.26, [r[key] for r in mixed], .26, label=name, color=color)
        counts.bar_label(bars, padding=2, fontsize=9)
    counts.set(title="Pass counts across 24 paired cases", xticks=x, xticklabels=labels, ylim=(0, 30))
    counts.legend(loc="upper center", frameon=False, ncol=3)
    scores = list(sensitivity(rows))
    for i, p in enumerate(POLICIES):
        group = [r for r in rows if r["strategy"] == p and r["family"] in ("combined", "fresh")]
        if p in ("A_repeat", "C", "D"):
            trade.scatter([r["qt_max"] for r in group], [r["sep_max"] for r in group],
                          color=colors[i], alpha=.8, label=labels[i], s=28)
        values = sorted(r["width_pct"] for r in group)
        width.scatter(i+np.linspace(-.18, .18, len(values)), values, s=19, color=colors[i], alpha=.8)
        if p in ("A", "A_repeat", "C"):
            points = [(r["width_limit_pct"], r["passed"]) for r in scores if r["strategy"] == p]
            panels.plot(*zip(*points), "o-", color=colors[i], label=labels[i], ms=4)
    trade.axvline(joint.env.LIMIT, color=colors[4], ls="--", lw=1)
    trade.axhline(stress.DUAL_LIMIT, color=colors[1], ls="--", lw=1)
    trade.set(title="Exit trade-off", xlabel="QT06 max Bmag", ylabel="SEP1 max Bmag")
    trade.xaxis.set_major_formatter(FormatStrFormatter("%.3f"))
    trade.legend(loc="upper right", frameon=False)
    width.axhline(stress.SCREEN_LIMIT, color="#ac334b", ls="--", lw=1)
    width.set(title="Largest RMS change vs QT06-only reference", ylabel="Absolute change (%)",
              xticks=x, xticklabels=labels)
    panels.axvline(stress.SCREEN_LIMIT, color="#ac334b", ls="--", lw=1)
    panels.set(title="Same settings scored at different width limits", xlabel="Width limit (%)",
               ylabel="All checks passed (out of 24)", ylim=(10, 25))
    panels.legend(frameon=False, ncol=3, loc="lower right")
    fig.suptitle("HALF   /   Downstream constraints on QT01–06 feedback", weight="bold", size=15)
    fig.savefig(root/"comparison.png", dpi=130)


def run(output, parents, workers):
    output.mkdir(parents=True, exist_ok=True)
    root = Path(tempfile.mkdtemp(dir=output.resolve(), prefix="half_v326_"))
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
