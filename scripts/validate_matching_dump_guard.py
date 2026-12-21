#!/usr/bin/env python3
"""V1.4 offline QT06 proposal checks with a separate, biased tracking model."""
import argparse
from concurrent.futures import ProcessPoolExecutor
from functools import partial
from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from scripts import validate_matching_dump_recheck as prev

loop, two = prev.loop, prev.two
QT, bb = loop.QT, loop.bb
BIASES = {"low": -.005, "nominal": 0., "high": .005}
SEEDS = prev.SEEDS[:10]
CONFIRM = 2
MAX_HALVINGS = 8
TIGHT_PEAK = .04


class Predictor:
    """Track from QT01 to QT06 only. Scale K1 in this model, never in the PRFD simulation."""

    def __init__(self, base, folder, bias):
        model = loop.chain.isolated_model(folder, line_name="ALL_ESA")
        match, _ = loop.sw.match.load_result(base/"second/QT/solution.json")
        model.assert_unchanged(match.model["fingerprint"])
        self.folder = folder
        self.bias = bias
        beam, self.pc, charge = two.study.source_data(base/"updated", "QT01")
        self.count = beam.shape[1]
        state = two.read(base/"updated/check.json")
        self.state = two.v2.restart(state, "QT01", self.pc, charge)
        line = self.state["usedline"]
        del line[line.index("QT06")+1:]
        self.segment = SimpleNamespace(backend=model.backend, names=line)
        two.v2.write_beam(folder/"beam.sdds", beam)

    def track(self, k1, *, audit_target=None):
        if set(k1) != set(QT) or not np.isfinite(list(k1.values())).all():
            raise ValueError("Invalid QT setpoints")
        for name, value in k1.items():
            self.state["lattice"][name]["K1"] = str(value*(1+self.bias))
        cen, sigma = two.v2.tracking.run_particle_tracking(self.segment, self.state, self.folder, lambda: False)
        if cen["Particles"][1] != self.count or not np.allclose(cen["pCentral"][1:], self.pc, rtol=1e-12):
            raise ValueError("Unexpected QT01 source or momentum")
        record = dict(lost=int(self.count-cen["Particles"][-1]))
        for p, j in loop.chain.PLANES:
            block = sigma[-1, j:j+2, j:j+2]
            moments = two.v2.tracking._moments(block, self.pc)
            norm = moments["norm_um"]
            peak = float(np.sqrt(np.max(sigma[1:, j, j]))*1000)
            if norm is None or not np.isfinite([norm, peak]).all() or min(norm, peak) <= 0:
                raise ValueError("Invalid prediction")
            record[p] = dict(norm_um=norm, peak_mm=peak)
            if audit_target is not None:
                twiss = loop.sw.match.TwissTarget(moments["beta"], moments["alpha"])
                record[p]["bmag"] = loop.sw.match.mismatch(twiss, audit_target[p])
        return record


def settings(point):
    return dict(zip(QT, map(float, point), strict=True))


def prediction_limits(baseline, envelope, peak_margin):
    """Tighten predicted RMS peaks without changing the emittance or loss limits."""
    if not 0 <= peak_margin <= .05:
        raise ValueError("Invalid peak margin")
    limits = bb.quality_limits(baseline, envelope, .05)
    for p in "xy":
        limits[p]["peak_mm"] = min(limits[p]["peak_mm"], baseline[p]["peak_mm"]*(1+peak_margin))
    return limits


class CenterRejected(ValueError):
    def __init__(self, baseline, prediction):
        super().__init__("Half step rejected by predictive model")
        self.baseline = baseline
        self.prediction = prediction


class Guard:
    """Check the center up front and shorten each rejected step towards it."""
    def __init__(self, predict, current, center, envelope, *, peak_margin=.05):
        self.predict = predict
        self.center = np.array([center[n] for n in QT])
        self.baseline = predict(current)
        self.limits = prediction_limits(self.baseline, envelope, peak_margin)
        self.history = []
        if self.check(center, 1, 0):
            raise CenterRejected(self.baseline, self.history[0])

    def check(self, k1, visit, attempt):
        model = self.predict(k1)
        failed = bb.assess(model, self.limits)[1]
        self.history.append(dict(visit=visit, attempt=attempt, k1=k1, model=model, failed=failed))
        return failed

    def __call__(self, point):
        visit = self.history[-1]["visit"]+1
        point = np.array(point)
        for attempt in range(MAX_HALVINGS+1):
            if not self.check(settings(point), visit, attempt):
                return point
            point = (point+self.center)/2
        raise ValueError("No feasible step towards center")


def budget(arm):
    design = two.read(loop.CALIBRATION)["designs"][loop.ARMS[arm][1]]
    return prev.IMAGES//len(design["optics"])-CONFIRM


def generate(task, base, root):
    arm, seed, label = task
    _, _, current, linear, _, envelope = loop.inputs(base)
    center = loop.dump.steps.interpolate(current, linear, .5)
    directory = root/label
    path = directory/f"{arm}_{seed}.json"
    with tempfile.TemporaryDirectory(dir=directory) as tmp:
        predictor = Predictor(base, Path(tmp), BIASES[label])
        guard = Guard(predictor.track, current, center, envelope)
        loop.trial((arm, seed), base, directory, budget=budget(arm), prepare_point=guard)
        record = dict(bias=BIASES[label], baseline=guard.baseline, limits=guard.limits, history=guard.history)
        two.fb.save(path.with_suffix(".guard.json"), record)
    loop.verify_winner(path, base)
    print(label, path.stem, "checks", len(guard.history), flush=True)


def simulate(root, base, jobs):
    for label in BIASES:
        (root/label).mkdir()
    tasks = [(arm, seed, label) for seed in SEEDS for arm in reversed(prev.ARMS) for label in BIASES]
    with ProcessPoolExecutor(max_workers=jobs) as pool:
        list(pool.map(partial(generate, base=base, root=root), tasks))


def audit_rejections(path, base):
    """After the search, track rejected settings without bias or PRFD imaging."""
    target = loop.inputs(base)[1]
    guard = two.read(path.with_suffix(".guard.json"))
    run = two.read(path)
    with tempfile.TemporaryDirectory(dir=path.parent) as tmp:
        model = Predictor(base, Path(tmp), 0.)
        reference = run["rows"][0]
        check = model.track(reference["k1"], audit_target=target)
        compare_metrics(reference["stage"], check)
        rejected = []
        for entry in guard["history"]:
            if entry["failed"]:
                replay = model.track(entry["k1"], audit_target=target)
                rejected.append(dict(k1=entry["k1"], replay=replay))
    two.fb.save(path.with_suffix(".blocked.json"), rejected)
    print("Audited", path.parent.name, path.stem, len(rejected), flush=True)


def compare_metrics(stage, replay):
    if stage["lost"] != replay["lost"]:
        raise ValueError("Loss count differs between tracking routes")
    for p in "xy":
        for key in ("norm_um", "peak_mm", "bmag"):
            if key in replay[p]:
                np.testing.assert_allclose(stage[p][key], replay[p][key], rtol=0, atol=1e-8)


def reference(task, base, root, archive):
    arm, seed = task
    path = root/"off"/f"{arm}_{seed}.json"
    if archive is None:
        loop.trial(task, base, path.parent, budget=budget(arm))
    else:
        source = archive/path.name
        run = two.read(source)
        if (run["arm"], run["seed"]) != task:
            raise ValueError("Wrong reference path")
        loop.validate(run, two.read(source.with_suffix(".audit.json")), loop.inputs(base),
                      budget=budget(arm)+CONFIRM, seeds=SEEDS)
        run["rows"] = run["rows"][:budget(arm)]
        run["picked"] = min(range(len(run["rows"])), key=lambda i: run["rows"][i]["score"])
        two.fb.save(path, run)
    loop.verify_winner(path, base)


def stress(base, root):
    _, _, current, linear, _, envelope = loop.inputs(base)
    center = loop.dump.steps.interpolate(current, linear, .5)
    rows = []
    with tempfile.TemporaryDirectory(dir=root) as tmp:
        predictor = Predictor(base, Path(tmp), 0.)
        for bias in (-.01, -.005, 0., .005, .01):
            predictor.bias = bias
            baseline, half = predictor.track(current), predictor.track(center)
            limits = bb.quality_limits(baseline, envelope, .05)
            rows.append(dict(bias=bias, baseline=baseline, half=half, failed=bb.assess(half, limits)[1]))
    return rows


def inspect_guard(run, guard, rejected, bias, envelope, *, peak_margin=.05):
    """Reconstruct the proposal sequence and assign costs and audit outcomes."""
    rows = run["rows"]
    limits = prediction_limits(guard["baseline"], envelope, peak_margin)
    if guard["bias"] != bias or guard["limits"] != limits:
        raise ValueError("Wrong model or quality limits")
    if not bias:
        compare_metrics(rows[0]["stage"], guard["baseline"])
    tight = prediction_limits(guard["baseline"], envelope, TIGHT_PEAK)
    center = rows[1]["k1"]
    records = []
    visit, attempt, blocked = 1, 0, 0
    for entry in guard["history"]:
        point = entry["k1"]
        model = entry["model"]
        if (entry["visit"], entry["attempt"]) != (visit, attempt) or attempt > MAX_HALVINGS:
            raise ValueError("Incomplete sequence of predictions")
        if set(point) != set(QT) or not all(abs(v-center[k]) <= loop.RADIUS+1e-12 for k, v in point.items()):
            raise ValueError("Invalid local proposal")
        if attempt and point != {k: (last[k]+center[k])/2 for k in QT}:
            raise ValueError("Invalid backtracking step")
        last = point
        failed = bb.assess(model, limits)[1]
        if failed != entry["failed"]:
            raise ValueError("Wrong predicted quality verdict")
        if failed:
            source = rejected[blocked]
            actual = source["replay"]
            blocked += 1
        else:
            source = rows[visit]
            actual = source["stage"]
        if source["k1"] != point:
            raise ValueError("Setting differs from checked proposal")
        if not bias:
            compare_metrics(actual, model)
        violations = bb.assess(actual, run["quality"])[1]
        score = max(actual[p]["bmag"] for p in "xy")
        records.append(dict(visit=visit, attempt=attempt, blocked=bool(failed),
                            tight_blocked=bool(bb.assess(model, tight)[1]),
                            quality_ok=not violations, good=not violations and score <= prev.LIMIT,
                            actual=score, model_x_mm=model["x"]["peak_mm"], actual_x_mm=actual["x"]["peak_mm"],
                            predicted_failure=", ".join(failed), actual_failure=", ".join(violations), **point))
        if failed:
            attempt += 1
        else:
            visit, attempt = visit+1, 0
    if visit != len(rows) or blocked != len(rejected) or attempt:
        raise ValueError("Guard does not cover the search")
    return records


def confirm(images, design, noise, seed):
    """Use independent readouts for the frozen winner, without mixing discovery frames."""
    x = loop.joint.features(images, design["optics"])
    rng = np.random.default_rng([1414, seed, len(images)])
    errors = rng.normal(0, noise, (prev.DRAWS, CONFIRM, *x.shape)).mean(axis=1)
    return loop.joint.predict(x+errors, design).max(axis=-1)


def decision(run, design, label, checks):
    rows = run["rows"]
    chosen = rows[run["picked"]]
    fresh = confirm(chosen["stage"]["images"], design, run["noise"], run["seed"])
    initial = chosen["score"] <= prev.LIMIT
    recommended = initial & (fresh <= prev.LIMIT)
    correct = chosen["actual"] <= prev.LIMIT and not chosen["violations"]
    blocked = [c for c in checks if c["blocked"]]
    admitted = [c for c in checks if not c["blocked"]]
    good = sum(r["actual"] <= prev.LIMIT and not r["violations"] for r in rows[1:])
    return dict(arm=run["arm"], seed=run["seed"], model=label, visits=len(rows)-1,
                violations=sum(bool(r["violations"]) for r in rows[1:]), checks=len(checks),
                shortened=sum(c["attempt"] == 0 for c in blocked),
                blocked=len(blocked), rejected_clean=sum(c["quality_ok"] for c in blocked),
                rejected_good=sum(c["good"] for c in blocked),
                tight_stopped=int(bool(admitted) and admitted[0]["tight_blocked"]),
                tight_missed=sum(not c["quality_ok"] and not c["tight_blocked"] for c in admitted),
                tight_cost=sum(c["good"] and c["tight_blocked"] for c in admitted),
                admitted_good=good, available=int(good > 0),
                picked=run["picked"], score=chosen["score"], actual=chosen["actual"],
                failure=", ".join(chosen["violations"]), before_pass=int(initial and correct),
                before_wrong=int(initial and not correct), passed=float(recommended.mean())*int(correct),
                wrong=float(recommended.mean())*int(not correct), hold=float((~recommended).mean()),
                wrong_quality=float(recommended.mean())*int(bool(chosen["violations"])))


def summarize(rows):
    totals = ("visits", "violations", "checks", "shortened", "blocked", "rejected_clean", "rejected_good",
              "available", "before_pass", "before_wrong", "tight_stopped", "tight_missed",
              "tight_cost", "admitted_good")
    result = {k: sum(r[k] for r in rows) for k in totals}
    for key in ("passed", "wrong", "hold", "wrong_quality"):
        result[key] = float(np.mean([r[key] for r in rows]))
    return result


def collect(root, base):
    setup = loop.inputs(base)
    summary = dict(seeds=SEEDS, biases=BIASES, image_cap=prev.IMAGES, confirm=CONFIRM, draws=prev.DRAWS,
                   limit=prev.LIMIT, noise=.01, margin=.05, tight_peak=TIGHT_PEAK,
                   stress=stress(base, root), results={})
    paths, proposals = [], []
    for arm in prev.ARMS:
        design = setup[0]["designs"][loop.ARMS[arm][1]]
        scans = budget(arm)
        if (scans+CONFIRM)*len(design["optics"]) != prev.IMAGES:
            raise ValueError("Unequal image budget")
        summary["results"][arm] = result = dict(scans=scans, models={})
        for label in ("off", *BIASES):
            group = []
            for seed in SEEDS:
                path = root/label/f"{arm}_{seed}.json"
                run = two.read(path)
                audit = two.read(path.with_suffix(".audit.json"))
                if (run["arm"], run["seed"]) != (arm, seed):
                    raise ValueError("Mismatched search history")
                loop.validate(run, audit, setup, budget=scans, seeds=SEEDS)
                rows = run["rows"]
                if run["quality"] != bb.quality_limits(rows[0]["stage"], setup[-1], .05):
                    raise ValueError("Inconsistent underlying limits")
                if any(frame["captured"] != 1 for row in rows for frame in row["stage"]["images"]):
                    raise ValueError("PRFD image clipped")
                chosen = rows[run["picked"]]["stage"]
                if audit["replay"]["entering"] != chosen["particles"]:
                    raise ValueError("Unexpected source count")
                compare_metrics(chosen, audit["replay"])
                checks = []
                if label != "off":
                    guard = two.read(path.with_suffix(".guard.json"))
                    blocked = two.read(path.with_suffix(".blocked.json"))
                    checks = inspect_guard(run, guard, blocked, BIASES[label], setup[-1])
                    proposals.extend(dict(arm=arm, seed=seed, model=label, **c) for c in checks)
                group.append(decision(run, design, label, checks))
            paths.extend(group)
            values = summarize(group)
            if label == "off":
                reference_rows = group
            else:
                values["change_vs_off"] = {k: prev.paired_change(group, reference_rows, k)
                                           for k in ("passed", "wrong", "violations")}
            result["models"][label] = values
    loop.sw.env.write_table(root/"paths.csv", paths)
    loop.sw.env.write_table(root/"proposals.csv", proposals)
    two.fb.save(root/"summary.json", summary)
    plot(root, summary)
    return summary


def plot(root, summary):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(1, 2, figsize=(10, 4.2), layout="constrained")
    labels = ["No check", "K1 −0.5%", "Nominal", "K1 +0.5%"]
    y = np.arange(len(labels))
    for arm, color, name, offset in zip(prev.ARMS, ("#2162a0", "#00846f"), ("Four settings", "Joint three"),
                                        (-.18, .18)):
        models = summary["results"][arm]["models"]
        rows = [models[label] for label in ("off", *BIASES)]
        for ax, values in zip(axes, ([100*r["violations"]/r["visits"] for r in rows],
                                     [100*r["passed"] for r in rows])):
            bars = ax.barh(y+offset, values, height=.33, color=color, label=name)
            ax.bar_label(bars, fmt="%.1f", padding=3, fontsize=9)
    for ax, title, maximum in zip(axes, ("Measured settings over limits (%)", "Valid final recommendations (%)"),
                                  (max(50, axes[0].get_xlim()[1]+5), 116)):
        ax.set_yticks(y, labels)
        ax.set(title=title, xlim=(0, maximum), ylim=(3.55, -.6))
        ax.spines[:].set_visible(False)
        ax.tick_params(length=0, pad=5)
    axes[0].legend(loc="upper left", bbox_to_anchor=(0, -.1), ncol=2, frameon=False)
    fig.savefig(root/"guard.png", dpi=160)
    plt.close(fig)


def run(output, base, archive, jobs):
    output.mkdir(parents=True, exist_ok=True)
    root = Path(tempfile.mkdtemp(prefix="half_dump_guard_", dir=output.resolve()))
    print(root, flush=True)
    base = two.run(root) if base is None else base.resolve()
    (root/"off").mkdir()
    simulate(root, base, jobs)
    pairs = [(arm, seed) for seed in SEEDS for arm in prev.ARMS]
    with ProcessPoolExecutor(max_workers=jobs) as pool:
        list(pool.map(partial(reference, base=base, root=root, archive=archive), pairs))
        paths = [root/label/f"{arm}_{seed}.json" for arm, seed in pairs for label in BIASES]
        list(pool.map(partial(audit_rejections, base=base), paths))
    collect(root, base)
    return root


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base", type=Path, help="Existing two-stage validation directory")
    parser.add_argument("--archive", type=Path, help="Reuse the initial segment of validated V1.3 control paths")
    parser.add_argument("--output", type=Path, default=Path(tempfile.gettempdir()))
    parser.add_argument("--jobs", type=int, default=4)
    args = parser.parse_args()
    run(args.output, args.base, args.archive, args.jobs)
