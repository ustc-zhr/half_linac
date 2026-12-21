#!/usr/bin/env python3
"""V3.24. Paired offline stress tests for fixed QT01–06 settings on HALF ALL_MAIN."""
import argparse
from concurrent.futures import ProcessPoolExecutor
from functools import partial
from pathlib import Path
import sys
import tempfile

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from scripts import validate_matching_joint as joint

d, two = joint.d, joint.two
STRATEGIES = (*joint.STRATEGIES, "qt_cap")
REFERENCE = Path(__file__).resolve().parents[1]/"docs/analysis/assets/half_matching_joint.json"
SEED = 324000
LIMITS = dict(beta_x=.05, alpha_x=.05, beta_y=.05, alpha_y=.05,
              x_mm=.1, xp_mrad=.01, y_mm=.1, yp_mrad=.01, spread=.1, tail=.2)
K_ERROR = .002
STRESS = ("k1", "twiss", "orbit", "spectrum", "combined")
DUAL_LIMIT = 1.02
SCREEN_LIMIT = 10.


def scenarios():
    def case(name, family, group="D", **changes):
        return dict(name=name, family=family, group=group, dk=[0.]*6,
                    **{key: 0. for key in LIMITS}) | changes

    yield case("nominal", "nominal")
    for group in d.GROUPS[1:]:
        yield case("beam_"+group, "transfer", group)
    for sign, suffix in ((-1, "minus"), (1, "plus")):
        for tag, direction in (("offset", np.ones(6)), ("polarity", np.array([-1, 1, -1, 1, 1, -1]))):
            yield case(tag+"_"+suffix, "k1", dk=(sign*K_ERROR*direction).tolist())
        for key, limit in LIMITS.items():
            family = ("twiss" if key.startswith(("beta", "alpha")) else
                      "spectrum" if key in ("spread", "tail") else "orbit")
            yield case(key+"_"+suffix, family, **{key: sign*limit})
    rng = np.random.default_rng(SEED)
    for i in range(6):
        vector = rng.uniform(-1, 1, 6+len(LIMITS))
        for sign, suffix in ((-1, "minus"), (1, "plus")):
            yield case(f"mix{i}_{suffix}", "combined", dk=(sign*K_ERROR*vector[:6]).tolist(),
                       **{key: sign*limit*v for (key, limit), v in zip(LIMITS.items(), vector[6:])})
    # Calibration diagnostics are excluded from the primary stress grid.
    for scale in (-.75, -.5, -.25, -.125, .125, .25, .5, .75):
        yield case(f"sweep{int(scale*1000):+d}", "sweep", dk=[scale*K_ERROR]*6)
    for name, direction in zip(joint.QT, np.eye(6)):
        for sign, suffix in ((-1, "minus"), (1, "plus")):
            yield case(name+"_"+suffix, "magnet", dk=(sign*K_ERROR*direction).tolist())


def perturb(beam, pc, case):
    """Change projected Twiss at fixed orbit and area, then vary orbit and momentum separately."""
    u = beam.copy()
    for p, j in d.PLANES:
        db, da = case["beta_"+p], case["alpha_"+p]
        block = u[j:j+2]
        if db or da:
            mean = block.mean(axis=1, keepdims=True)
            m = d.v2.tracking._moments(np.cov(block, bias=True), pc)
            old = d.normalizer(m["beta"], m["alpha"])
            new = d.normalizer(m["beta"]*(1+db), m["alpha"]+da)
            block[:] = mean+(new@np.linalg.inv(old))@(block-mean)
        block[0] += case[p+"_mm"]*1.e-3
        block[1] += case[p+"p_mrad"]*1.e-3
    if case["spread"] or case["tail"]:
        # Keep mean momentum and particle IDs. Vary the depth of the original low-p tail.
        delta = beam[5]/pc-1
        stretch = np.minimum(delta+.008, 0.)
        u[5] += pc*(case["spread"]*(delta-delta.mean())+case["tail"]*(stretch-stretch.mean()))
    return u


def settings(meta):
    ref = two.read(REFERENCE)
    if meta["model"] != ref["model"] or meta["groups"] != ref["groups"]:
        raise ValueError("Upstream data or model differs from V3.23")
    for name, target in ref["targets"].items():
        if meta["design"][joint.index(meta, name)] != target:
            raise ValueError("Design target changed")
    return {row["strategy"]: np.array([row[n] for n in joint.QT])
            for row in ref["selected"] if row["group"] == "D"}


def jobs(meta):
    commands = settings(meta)
    for case in scenarios():
        for strategy in STRATEGIES:
            yield case, strategy, commands[strategy]+case["dk"]


def track(task, root):
    case, strategy, k = task
    group = case["group"]
    pc = two.read(root/"inputs.json")["groups"][group]["pc"]
    beam = perturb(np.load(root/f"{group}.npy"), pc, case)
    joint.track((group, joint.MAIN, case["name"]+"_"+strategy, k), root, beam=beam)


def input_row(case, meta, root):
    group = case["group"]
    pc = meta["groups"][group]["pc"]
    u = perturb(np.load(root/f"{group}.npy"), pc, case)
    delta = u[5]/pc-1
    row = dict(case=case["name"], family=case["family"], group=group,
               **{f"dk_{n}": v for n, v in zip(joint.QT, case["dk"], strict=True)},
               **{key: case[key] for key in LIMITS}, particles=u.shape[1],
               mean_delta_pct=100*delta.mean(), sigma_delta_pct=100*delta.std(),
               tail_count=int(np.count_nonzero(delta < -.008)), min_delta_pct=100*min(delta))
    for p, j in d.PLANES:
        m = d.v2.tracking._moments(np.cov(u[j:j+2], bias=True), pc)
        row.update({f"input_beta_{p}_m": m["beta"], f"input_alpha_{p}": m["alpha"],
                    f"input_emit_{p}_um": m["norm_um"]})
    return row


def measure(root, meta, case, commands):
    """Compare strategies with the same beam and physical K1 offset in each row."""
    name, group = case["name"], case["group"]
    results = {s: joint.evaluate(root, meta, group, name+"_"+s) for s in STRATEGIES}
    rows = []
    for strategy, r in results.items():
        np.testing.assert_array_equal(r["k"], commands[strategy]+case["dk"])
        row = joint.summary(meta, group, joint.MAIN, strategy, r, results["qt"])
        row.update(case=name, family=case["family"], qt_max=max(r["bmag"][:2]), sep_max=max(r["bmag"][2:]),
                   width_pct=max(row["screen_x_pct"], row["screen_y_pct"]))
        row["qt_pass"] = bool(row["qt_max"] <= joint.env.LIMIT)
        row["both_pass"] = bool(row["worst_bmag"] <= DUAL_LIMIT)
        screen_ok = row["width_pct"] <= SCREEN_LIMIT and row["envelope_and_loss_ok"]
        row["joint_pass"] = row["both_pass"] and screen_ok
        row["cap_pass"] = row["qt_pass"] and screen_ok
        row["strict_pass"] = row["joint_pass"] and row["qt_pass"]
        rows.append(row)
    return rows


def check_nominal(rows):
    ref = {r["strategy"]: r for r in two.read(REFERENCE)["selected"] if r["group"] == "D"}
    for row in rows:
        for key in ("qt_bmag_x", "qt_bmag_y", "sep_bmag_x", "sep_bmag_y",
                    "peak_x_mm", "peak_y_mm", "lost", "screen_x_pct", "screen_y_pct"):
            np.testing.assert_allclose(row[key], ref[row["strategy"]][key], rtol=1.e-9, atol=1.e-10)


def measurement_bias(rows):
    """The same eight shifted ellipses serve as biased model inputs for nominal physical D."""
    actual = {r["strategy"]: r for r in rows if r["family"] == "nominal"}
    records = []
    for predicted in rows:
        if predicted["family"] != "twiss":
            continue
        truth = actual[predicted["strategy"]]
        record = dict(case=predicted["case"], strategy=predicted["strategy"])
        for key in ("qt_max", "sep_max", "worst_bmag", "qt_pass", "both_pass"):
            record["predicted_"+key] = predicted[key]
            record["actual_"+key] = truth[key]
        records.append(record)
    return records


def aggregate(rows):
    metrics = []
    for family in ("transfer", *STRESS, "stress", "magnet", "sweep"):
        for strategy in STRATEGIES:
            subset = [r for r in rows if r["strategy"] == strategy and
                      (r["family"] in STRESS if family == "stress" else r["family"] == family)]
            worst = max(subset, key=lambda r: r["worst_bmag"])
            metrics.append(dict(family=family, strategy=strategy, trials=len(subset),
                                **{k: sum(int(r[k]) for r in subset)
                                   for k in ("qt_pass", "both_pass", "joint_pass", "cap_pass",
                                             "strict_pass", "envelope_and_loss_ok")},
                                worst_case=worst["case"], max_bmag=worst["worst_bmag"],
                                max_qt=max(r["qt_max"] for r in subset), max_sep=max(r["sep_max"] for r in subset),
                                max_width_pct=max(r["width_pct"] for r in subset),
                                min_transmission_pct=min(r["transmission_pct"] for r in subset),
                                max_extra_lost=max(r["lost_difference"] for r in subset)))
    return metrics


def report(root):
    meta = two.read(root/"inputs.json")
    commands = settings(meta)
    inputs, rows = [], []
    for case in scenarios():
        inputs.append(input_row(case, meta, root))
        panel = measure(root, meta, case, commands)
        if case["family"] == "nominal":
            check_nominal(panel)
        rows.extend(panel)
    metrics = aggregate(rows)
    for name, data in (("inputs", inputs), ("cases", rows), ("summary", metrics),
                       ("measurement", measurement_bias(rows))):
        joint.env.write_table(root/f"{name}.csv", data)
    two.fb.save(root/"report.json", dict(model=meta["model"], groups=meta["groups"], seed=SEED,
                                         commands={s: dict(zip(joint.QT, k)) for s, k in commands.items()},
                                         limits=LIMITS, k_error=K_ERROR, aperture=joint.MAIN,
                                         qt_limit=joint.env.LIMIT, both_limit=DUAL_LIMIT,
                                         screen_limit_pct=SCREEN_LIMIT, peak_factor=joint.PEAK_FACTOR,
                                         stress=[r for r in metrics if r["family"] == "stress"]))
    return rows, metrics


def plot(root, rows, metrics):
    from matplotlib.figure import Figure
    from matplotlib.ticker import FormatStrFormatter

    fig = Figure(figsize=(12.2, 8), layout="constrained")
    (stress, transfer), (sweep, magnets) = fig.subplots(2, 2)
    colors = ("#3168ae", "#bd5520", "#00806c", "#844d99")
    labels = ("QT06 only", "SEP1 only", "Joint", "Joint, nominal QT06 ≤ 1.01")
    for ax in (stress, transfer, sweep, magnets):
        ax.spines[["top", "right"]].set_visible(False)
        ax.set_axisbelow(True)
        ax.grid(axis="y", color="#dfe7ef")
        ax.axhline(DUAL_LIMIT, ls="--", lw=1, color="#a53441")
        ax.yaxis.set_major_formatter(FormatStrFormatter("%.3f"))
        ax.set_ylabel("Worst Bmag across both exits")
    for i, (strategy, color, label) in enumerate(zip(STRATEGIES, colors, labels)):
        stats = {r["family"]: r for r in metrics if r["strategy"] == strategy}
        data = {r["case"]: r for r in rows if r["strategy"] == strategy}
        offset = (i-1.5)*.2
        values = [stats[f]["max_bmag"] for f in STRESS]
        stress.scatter(np.arange(len(values))+offset, values, color=color, s=45, label=label)
        values = [data[n]["worst_bmag"] for n in ("nominal", "beam_linear", "beam_T29-4")]
        transfer.bar(np.arange(len(values))+offset, np.array(values)-1, .18, bottom=1, color=color)
        if strategy in ("joint", "qt_cap"):
            curve = sorted((case["dk"][0]*1.e3, data[case["name"]]["worst_bmag"])
                           for case in scenarios() if case["family"] in ("nominal", "sweep")
                           or case["name"].startswith("offset_"))
            sweep.plot(*zip(*curve), "o-", color=color, ms=4, label=label)
            for suffix, marker in (("minus", "v"), ("plus", "^")):
                values = [data[n+"_"+suffix]["worst_bmag"] for n in joint.QT]
                magnets.scatter(np.arange(len(values))+(i-2.5)*.23, values, marker=marker, color=color, s=46)
    stress.set(title="A    Largest deviation in each stress family", xticks=range(5),
               xticklabels=["K₁", "Twiss", "Orbit", "Spectrum", "Combined"], ylim=(1., None))
    transfer.set(title="B    Same D settings, three input beams", xticks=range(3),
                 xticklabels=["D", "linear", "T29-4"], ylim=(1., None))
    sweep.set(title="C    Equal additive error on all six magnets",
              xlabel="ΔK₁  (10⁻³ m⁻²)", ylim=(1.01, None))
    magnets.set(title="D    One magnet at a time, ±0.002 m⁻²", xticks=range(6),
                xticklabels=joint.QT, xlabel="▼  Negative error       ▲  Positive error")
    fig.legend(*stress.get_legend_handles_labels(), loc="outside lower center", ncol=4, frameon=False)
    fig.suptitle("HALF   /   Fixed QT01–QT06 settings   ·   16.5 mm reference aperture", weight="bold", size=15)
    fig.savefig(root/"comparison.png", dpi=140)


def run(output, parents, workers):
    output.mkdir(parents=True, exist_ok=True)
    root = Path(tempfile.mkdtemp(dir=output.resolve(), prefix="half_v324_"))
    print("Output", root, flush=True)
    with ProcessPoolExecutor(max_workers=workers) as pool:
        if parents is None:
            parents = root
            d.study.prepare(root, pool)
        joint.prepare(root, parents)
        list(pool.map(partial(track, root=root), jobs(two.read(root/"inputs.json"))))
    plot(root, *report(root))
    return root


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=Path(tempfile.gettempdir()))
    parser.add_argument("--parents", type=Path, help="Reuse V3.11 upstream particle records")
    parser.add_argument("--jobs", type=int, default=4)
    args = parser.parse_args()
    run(args.output, args.parents, args.jobs)
