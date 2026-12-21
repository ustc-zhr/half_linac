#!/usr/bin/env python3
"""V1.5 offline diagnostics of the QT01-QT06 peak using PRF06-09."""
import argparse
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
import csv
from functools import partial
from pathlib import Path
import sys
import tempfile

import numpy as np
from scipy.special import ndtr

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from scripts import validate_matching_dump_guard as guard

loop, two = guard.loop, guard.two
SCREENS = ("PRF06", "PRF07", "PRF08", "PRF09")
ARM = "noisy_joint_half"
ASSETS = loop.dump.ASSETS
ARCHIVE = ASSETS/"half_matching_dump_guard_proposals.csv"
TRAIN = guard.SEEDS[:5]
TEST = guard.SEEDS[5:]
NEW_SEEDS = tuple(range(221, 231))
BASE_FRAMES = 12
FINAL_FRAMES = 6
WIDTH_NOISE = .01
SCREEN = "PRF09"
SHORT = (guard.prev.IMAGES-BASE_FRAMES-FINAL_FRAMES)//3-guard.CONFIRM
EVERY = (SHORT*3+1)//4  # baseline has no additional single-shot check


def proposals():
    with ARCHIVE.open() as stream:
        rows = [row for row in csv.DictReader(stream) if row["arm"] == ARM]
    return [dict(seed=int(r["seed"]), model=r["model"], visit=int(r["visit"]), attempt=int(r["attempt"]),
                 blocked=r["blocked"] == "True", good=r["good"] == "True", actual=float(r["actual_x_mm"]),
                 predicted=float(r["model_x_mm"]), k=tuple(float(r[n]) for n in guard.QT)) for r in rows]


def geometry():
    context = loop.chain.load_app_context("emit_measure", machine_id="half", control_backend="vm")
    return {n: loop.chain.resolve_element_image_geometry(context, n, "real") for n in SCREENS}


def screen_width(path, camera, count):
    """X projection of the full simulated detector. Reject any clipping."""
    raw = loop.chain._load_watch_image_from_sdds(path, pixel_shape=camera.shape,
                                                pixel_width_mm=camera.pixel_width_mm)
    profile = raw.reshape(camera.shape[::-1]).sum(axis=0)
    if profile.sum() != count:
        raise ValueError("Clipped PRF frame")
    x = np.arange(len(profile))*camera.pixel_width_mm
    width = np.sqrt(np.average((x-np.average(x, weights=profile))**2, weights=profile))
    if not np.isfinite(width) or width <= 0:
        raise ValueError("Invalid horizontal width")
    return float(width)


def profile(predictor, k, cameras, bias):
    predictor.bias = bias
    model = predictor.track(guard.settings(k))
    if model["lost"]:
        raise ValueError("Beam loss in diagnostic segment")
    data = loop.chain.columns(predictor.folder/"tracking.sig", ("ElementName", "s", "Sx"))
    x = np.asarray(data["Sx"])*1000
    peak = 1+int(np.argmax(x[1:]))
    np.testing.assert_allclose(model["x"]["peak_mm"], x[peak], rtol=0, atol=1e-9)
    result = dict(peak_mm=float(x[peak]), peak_at=data["ElementName"][peak],
                  peak_s=float(data["s"][peak]), **guard.settings(k))
    for n, cam in cameras.items():
        i = data["ElementName"].index(n)
        result[n] = screen_width(predictor.folder/(n+".out"), cam, predictor.count)
        result[n+"_s"] = float(data["s"][i])
    return result


def batch(points, base, root, names=SCREENS):
    with tempfile.TemporaryDirectory(dir=root) as tmp:
        predictor = guard.Predictor(base, Path(tmp), 0.)
        all_cameras = geometry()
        cameras = {n: all_cameras[n] for n in names}
        for n in names:
            predictor.state["lattice"][n]["DISABLE"] = "0"
        return [dict(bias=b, **profile(predictor, k, cameras, b)) for k, b in points]


def simulate(root, base, jobs):
    rows = proposals()
    _, _, current, linear, _, _ = loop.inputs(base)
    half = loop.dump.steps.interpolate(current, linear, .5)
    points = [(tuple(snapshot[n] for n in guard.QT), b) for snapshot in (current, half)
              for b in (-.01, -.005, 0., .005, .01)]
    points += [(row["k"], 0.) for row in rows if not row["blocked"]]
    points = list(dict.fromkeys(points))
    groups = [points[i:i+12] for i in range(0, len(points), 12)]
    print(len(points), "profiles", flush=True)
    with ProcessPoolExecutor(max_workers=jobs) as pool:
        records = []
        for group in pool.map(partial(batch, base=base, root=root), groups):
            records.extend(group)
            print("Checked", len(records), flush=True)
    two.fb.save(root/"profiles.json", records)


def read_profiles(root, base):
    data = two.read(root/"profiles.json")
    keyed = {(tuple(r[n] for n in guard.QT), r["bias"]): r for r in data}
    if len(keyed) != len(data):
        raise ValueError("Repeated diagnostic profile")
    _, _, current, linear, _, _ = loop.inputs(base)
    keys = [tuple(k[n] for n in guard.QT) for k in (current, loop.dump.steps.interpolate(current, linear, .5))]
    anchor, half = [{b: keyed[k, b] for b in (-.01, -.005, 0., .005, .01)} for k in keys]
    measured = {k: r for (k, b), r in keyed.items() if not b}
    for row in proposals():
        if not row["blocked"]:
            np.testing.assert_allclose(measured[row["k"]]["peak_mm"], row["actual"], atol=1e-8, rtol=0)
    return measured, anchor, half


def fit_offset(rows, anchor):
    """Fit the bias in log peak growth near the 5% limit, using development paths only."""
    x, y = [], []
    for row in rows:
        if row["seed"] not in TRAIN or row["visit"] == 1:
            continue
        predicted = anchor[guard.BIASES[row["model"]]]
        ratio = row["predicted"]/predicted["peak_mm"]
        if abs(ratio-1.05) <= .02:
            x.append(np.log(anchor[0.][SCREEN]/predicted[SCREEN]))
            y.append(np.log((row["actual"]/anchor[0.]["peak_mm"])/ratio))
    if not x or np.dot(x, x) <= 0:
        raise ValueError("Insufficient baseline variation")
    return float(np.dot(x, y)/np.dot(x, x))


def log_reading(width, seed, frames):
    if not np.isfinite(width) or width <= 0 or frames < 1:
        raise ValueError("Invalid diagnostic width or frame count")
    errors = np.random.default_rng([1515, seed]).normal(0, WIDTH_NOISE, frames)
    return float(np.log(width)+errors.mean())


def correction(log_width, model_width, slope):
    if not np.isfinite(model_width) or model_width <= 0:
        raise ValueError("Invalid model width")
    factor = float(np.exp(slope*(log_width-np.log(model_width))))
    if not np.isfinite(factor) or factor <= 0:
        raise ValueError("Invalid correction")
    return factor


def adjusted_prediction(predict, current, factor):
    """Keep the model baseline fixed. Modify only the X peak in the proposal check."""
    def checked(k):
        result = predict(k)
        if k != current:
            result["x"]["peak_mm"] *= factor
        return result
    return checked


def trial(task, root, base, anchor, slope):
    label, seed, mode = task
    bias = guard.BIASES[label]
    directory = root/mode/label
    if mode == "control":
        guard.generate((ARM, seed, label), base, root/mode)
        return
    _, _, current, linear, _, envelope = loop.inputs(base)
    center = loop.dump.steps.interpolate(current, linear, .5)
    log_width = log_reading(anchor[0.][SCREEN], seed, BASE_FRAMES)
    factor = correction(log_width, anchor[bias][SCREEN], slope)
    path = directory/f"{ARM}_{seed}.json"
    with tempfile.TemporaryDirectory(dir=directory) as tmp:
        predictor = guard.Predictor(base, Path(tmp), bias)
        predict = adjusted_prediction(predictor.track, current, factor)
        precheck = guard.Guard(predict, current, center, envelope)
        loop.trial((ARM, seed), base, directory, budget=SHORT, prepare_point=precheck)
        record = dict(bias=bias, baseline=precheck.baseline, limits=precheck.limits,
                      history=precheck.history, factor=factor, log_width=log_width)
        two.fb.save(path.with_suffix(".guard.json"), record)
    loop.verify_winner(path, base)
    print(mode, label, seed, factor, flush=True)


def search(root, base, jobs):
    _, anchor, _ = read_profiles(root, base)
    slope = fit_offset(proposals(), anchor)
    for mode in ("control", "adjusted"):
        for label in guard.BIASES:
            (root/mode/label).mkdir(parents=True)
    tasks = [(label, seed, mode) for seed in NEW_SEEDS for label in guard.BIASES
             for mode in ("adjusted", "control")]
    with ProcessPoolExecutor(max_workers=jobs) as pool:
        list(pool.map(partial(trial, root=root, base=base, anchor=anchor, slope=slope), tasks))


def split(rows):
    """One weight per distinct K1 setting. Withhold the common half-step anchor."""
    def keys(seeds):
        return list(dict.fromkeys(r["k"] for r in rows if r["seed"] in seeds and
                                  not r["blocked"] and r["visit"] > 1))
    train, test = keys(TRAIN), keys(TEST)
    if not train or not test or set(train).intersection(test):
        raise ValueError("Missing or overlapping diagnostic samples")
    return train, test


def screen_fit(train, anchor, screen):
    # The baseline peak is upstream. Fit the moving branch only, using the
    # peak position from the development simulations, never from the test point.
    active = [p for p in train if p["peak_at"] == "DMTE2"]
    x = np.log([p[screen]/anchor[screen] for p in active])
    y = np.log([p["peak_mm"]/anchor["peak_mm"] for p in active])
    if len(x) < 3 or np.ptp(x) == 0:
        raise ValueError("Insufficient screen excitation")
    slope, offset = np.polyfit(x, y, 1)
    return dict(slope=float(slope), offset=float(offset))


def peak_ratio(log_change, fit):
    return np.maximum(1., np.exp(fit["slope"]*log_change+fit["offset"]))


def diagnostic(rows, profiles, anchor):
    train, test = split(rows)
    development, held = ([profiles[k] for k in keys] for keys in (train, test))
    truth = np.array([p["peak_mm"]/anchor["peak_mm"] for p in held])
    result = dict(train=len(train), test=len(test), excess=int(sum(truth > 1.05)),
                  locations=dict(Counter(p["peak_at"] for p in held)), screens={})
    for name in SCREENS:
        fit = screen_fit(development, anchor, name)
        x = np.log([p[name]/anchor[name] for p in held])
        estimate = peak_ratio(x, fit)
        sigma = WIDTH_NOISE*np.sqrt(1/BASE_FRAMES+1/FINAL_FRAMES)
        accept = screen_acceptance(x, fit, sigma)
        result["screens"][name] = dict(
            fit=fit, s=anchor[name+"_s"], corr=float(np.corrcoef(np.exp(x), truth)[0, 1]),
            rmse_pp=float(np.sqrt(np.mean((estimate-truth)**2))*100),
            missed=int(sum((estimate <= 1.05) & (truth > 1.05))),
            rejected=int(sum((estimate > 1.05) & (truth <= 1.05))),
            noisy_miss_rate=float(accept[truth > 1.05].mean()),
            noisy_reject_rate=float(1-accept[truth <= 1.05].mean()))
    return result


def screen_acceptance(change, fit, sigma):
    """Probability that the predicted peak passes, for Gaussian log-width noise."""
    if sigma <= 0 or not np.isfinite(sigma) or not fit["slope"]:
        raise ValueError("Invalid observation noise or fit")
    margin = np.log(1.05)-fit["offset"]-fit["slope"]*change
    return ndtr(margin/(abs(fit["slope"])*sigma))


def sensitivity(rows, anchor, slope):
    """Expected veto errors over fresh baseline noise, on fixed held-out proposals."""
    result = {}
    for label, bias in guard.BIASES.items():
        samples = [r for r in rows if r["seed"] in TEST and r["model"] == label and r["visit"] > 1]
        estimated = np.array([r["predicted"]/anchor[bias]["peak_mm"] for r in samples])
        unsafe = np.array([r["actual"]/anchor[0.]["peak_mm"] > 1.05 for r in samples])
        good = np.array([r["good"] for r in samples])
        opts = {}
        for gain in (None, -.005, 0., .005):
            if gain is None:
                pass_prob = (estimated <= 1.05).astype(float)
            else:
                width = np.log(anchor[0.][SCREEN]*(1+gain))
                factor = correction(width, anchor[bias][SCREEN], slope)
                sigma = abs(slope)*WIDTH_NOISE/np.sqrt(BASE_FRAMES)
                pass_prob = ndtr(np.log(1.05/(estimated*factor))/sigma)
            opts["none" if gain is None else str(gain)] = dict(
                missed=float(pass_prob[unsafe].mean()), rejected_good=float(1-pass_prob[good].mean()))
        result[label] = dict(n=len(samples), unsafe=int(sum(unsafe)), good=int(sum(good)), estimates=opts)
    return result


def review_profiles(task, root, base):
    mode, label, seed = task
    path = root/mode/label/f"{ARM}_{seed}.json"
    run = two.read(path)
    best = min(range(SHORT), key=lambda i: run["rows"][i]["score"])
    indices = sorted(set(range(1, EVERY)) | {best}) if mode == "adjusted" else [best]
    selected = [run["rows"][i] for i in indices]
    settings = [(tuple(row["k1"][n] for n in guard.QT), 0.) for row in selected]
    records = batch(settings, base, root, (SCREEN,))
    for record, row in zip(records, selected, strict=True):
        np.testing.assert_allclose(record["peak_mm"], row["stage"]["x"]["peak_mm"], atol=1e-8, rtol=0)
    two.fb.save(path.with_suffix(".screen.json"), dict(zip(map(str, indices), records, strict=True)))


def verify(root, base, jobs, modes=("control", "adjusted")):
    tasks = [(mode, label, seed) for mode in modes for label in guard.BIASES for seed in NEW_SEEDS]
    with ProcessPoolExecutor(max_workers=jobs) as pool:
        list(pool.map(partial(review_profiles, root=root, base=base), tasks))


def validate_history(run, record, label, factor, anchor):
    bias = guard.BIASES[label]
    baseline = record["baseline"]
    if record["bias"] != bias or abs(baseline["x"]["peak_mm"]-anchor[bias]["peak_mm"]) > 1e-8:
        raise ValueError("Inconsistent baseline prediction")
    if record["limits"] != guard.bb.quality_limits(baseline, {}, .05):
        raise ValueError("Unexpected guard limits")
    if record.get("factor", 1.) != factor:
        raise ValueError("Wrong correction")
    accepted = []
    for entry in record["history"]:
        if entry["visit"] != 1+len(accepted):
            raise ValueError("Out-of-order prediction")
        failure = guard.bb.assess(entry["model"], record["limits"])[1]
        if entry["failed"] != failure:
            raise ValueError("Inconsistent guard verdict")
        if not failure:
            accepted.append(entry["k1"])
    if accepted != [r["k1"] for r in run["rows"][1:]] or record["history"][-1]["failed"]:
        raise ValueError("Measurement did not follow the accepted predictions")


def decide(rows, seed, design, *, screen=None, baseline=None, fit=None):
    """The independent PRF09 observation can veto only the frozen PRFD winner."""
    winner = min(rows, key=lambda row: row["score"])
    fresh = guard.confirm(winner["stage"]["images"], design, WIDTH_NOISE, seed)
    keep = (winner["score"] <= guard.prev.LIMIT) & (fresh <= guard.prev.LIMIT)
    if screen is not None:
        rng = np.random.default_rng([1516, seed])
        errors = rng.normal(0, WIDTH_NOISE, (len(fresh), FINAL_FRAMES)).mean(axis=1)
        keep &= peak_ratio(np.log(screen)+errors-baseline, fit) <= 1.05
    clean = not winner["violations"]
    correct = winner["actual"] <= guard.prev.LIMIT and clean
    return dict(visits=len(rows)-1, violations=sum(bool(r["violations"]) for r in rows[1:]),
                winner=rows.index(winner), score=winner["score"], actual=winner["actual"],
                winner_peak=winner["stage"]["x"]["peak_mm"], winner_clean=clean,
                passed=float(keep.mean())*int(correct), wrong=float(keep.mean())*int(not correct),
                wrong_quality=float(keep.mean())*int(not clean), hold=float((~keep).mean()))


def monitor(rows, screens, baseline, fit, decision):
    """Stop at the first single-shot alarm. A shot can only prevent later visits."""
    survive, visits, violations = 1., 0., 0.
    for index, row in enumerate(rows[1:], 1):
        visits += survive
        violations += survive*bool(row["violations"])
        change = np.log(screens[index])-baseline
        survive *= float(screen_acceptance(change, fit, WIDTH_NOISE))
    return dict(decision, visits=visits, violations=violations, stop=1-survive,
                passed=survive*decision["passed"], wrong=survive*decision["wrong"],
                wrong_quality=survive*decision["wrong_quality"], hold=1-survive*(1-decision["hold"]))


def compare(root, setup, anchor, slope, fit, label, seed, mode):
    path = root/mode/label/f"{ARM}_{seed}.json"
    run = two.read(path)
    rows = run["rows"]
    if (run["arm"], run["seed"]) != (ARM, seed):
        raise ValueError("Unexpected search path")
    size = SHORT if mode == "adjusted" else guard.budget(ARM)
    audit = two.read(path.with_suffix(".audit.json"))
    loop.validate(run, audit, setup, budget=size, seeds=NEW_SEEDS)
    chosen = rows[run["picked"]]["stage"]
    guard.compare_metrics(chosen, audit["replay"])
    if audit["replay"]["entering"] != chosen["particles"]:
        raise ValueError("Changed injector count")
    log_width = log_reading(anchor[0.][SCREEN], seed, BASE_FRAMES)
    model_width = anchor[guard.BIASES[label]][SCREEN]
    factor = correction(log_width, model_width, slope) if mode == "adjusted" else 1.
    record = two.read(path.with_suffix(".guard.json"))
    validate_history(run, record, label, factor, anchor)
    design = setup[0]["designs"][run["method"]]
    if len(design["optics"]) != 3 or any(frame["captured"] != 1 for row in rows for frame in row["stage"]["images"]):
        raise ValueError("Incomplete joint PRFD scan")

    def outcome(tag, data, frames, **options):
        return dict(model=label, seed=seed, strategy=tag, image_cap=3*(len(data)+guard.CONFIRM)+frames,
                    factor=factor, baseline_mm=float(np.exp(log_width)) if frames else None,
                    stop=0., **decide(data, seed, design, **options))

    if mode == "adjusted" and record["log_width"] != log_width:
        raise ValueError("Incorrect baseline reading")
    screens = {}
    for index, item in two.read(path.with_suffix(".screen.json")).items():
        row = rows[int(index)]
        if {n: item[n] for n in guard.QT} != row["k1"]:
            raise ValueError("Unexpected PRF09 setting")
        np.testing.assert_allclose(item["peak_mm"], row["stage"]["x"]["peak_mm"], atol=1e-8, rtol=0)
        screens[int(index)] = item[SCREEN]

    def review(tag, data):
        best = min(range(len(data)), key=lambda i: data[i]["score"])
        width = screens[best] if best else anchor[0.][SCREEN]
        return outcome(tag, data, BASE_FRAMES+FINAL_FRAMES, baseline=log_width, fit=fit, screen=width)

    if mode == "control":
        return [outcome("control", rows, 0), outcome("control_short", rows[:SHORT], 0),
                review("final_only", rows[:SHORT])]
    shorter = review("short_final", rows[:EVERY])
    every = monitor(rows[:EVERY], screens, log_width, fit, shorter)
    every.update(strategy="every", image_cap=shorter["image_cap"]+EVERY-1)
    return [outcome("adjusted", rows, BASE_FRAMES), review("final", rows), shorter, every]


def collect(root, base):
    profiles, anchor, half = read_profiles(root, base)
    samples, setup = proposals(), loop.inputs(base)
    slope = fit_offset(samples, anchor)
    diag = diagnostic(samples, profiles, anchor[0.])
    fit = diag["screens"][SCREEN]["fit"]
    summary = dict(train=TRAIN, test=TEST, seeds=NEW_SEEDS, baseline_frames=BASE_FRAMES,
                   final_frames=FINAL_FRAMES, log_noise=WIDTH_NOISE, screen=SCREEN,
                   slope=slope, diagnostics=diag, sensitivity=sensitivity(samples, anchor, slope),
                   reference=[dict(bias=b, current=anchor[b], half=half[b]) for b in anchor], results={})
    paths = []
    for label in guard.BIASES:
        for seed in NEW_SEEDS:
            for mode in ("control", "adjusted"):
                paths.extend(compare(root, setup, anchor, slope, fit, label, seed, mode))
        result = summary["results"][label] = {}
        for tag in ("control", "control_short", "final_only", "adjusted", "final", "short_final", "every"):
            group = [r for r in paths if r["model"] == label and r["strategy"] == tag]
            result[tag] = dict(image_cap=group[0]["image_cap"])
            for key in ("violations", "visits", "passed", "wrong", "wrong_quality", "hold", "stop"):
                result[tag][key] = float(np.mean([r[key] for r in group]))
    if max(r["image_cap"] for r in paths) > guard.prev.IMAGES:
        raise ValueError("Image budget exceeded")
    train, test = split(samples)
    screens = [dict(group=group, **profiles[k]) for group, keys in (("train", train), ("test", test)) for k in keys]
    loop.sw.env.write_table(root/"diagnostics.csv", screens)
    loop.sw.env.write_table(root/"paths.csv", paths)
    two.fb.save(root/"summary.json", summary)
    plot(root, summary, [profiles[k] for k in test], anchor[0.])
    return summary


def plot(root, summary, held, anchor):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(1, 2, figsize=(10.8, 4.4), layout="constrained")
    ax = axes[0]
    for station, color, label in (("QT02", "#be541c", "QT02 exit"), ("DMTE2", "#17669a", "QT05 entrance")):
        points = [p for p in held if p["peak_at"] == station]
        ax.scatter([p[SCREEN] for p in points], [p["peak_mm"] for p in points], s=10, alpha=.65,
                   label=label, color=color)
    x = np.linspace(min(p[SCREEN] for p in held), max(p[SCREEN] for p in held), 200)
    fit = summary["diagnostics"]["screens"][SCREEN]["fit"]
    ax.plot(x, anchor["peak_mm"]*peak_ratio(np.log(x/anchor[SCREEN]), fit), lw=1.3, color="#112439", label="Fit")
    ax.axhline(1.05*anchor["peak_mm"], ls="--", lw=1, color="#ad392f", label="+5% limit")
    ax.set(title="Peak location on held-out settings", xlabel="PRF09 horizontal RMS (mm)",
           ylabel="Peak horizontal RMS (mm)")
    ax.legend(fontsize=8, frameon=False)
    ax = axes[1]
    series = list(summary["results"].values())
    y = np.arange(len(series))
    for idx, (tag, name, color) in enumerate((("control", "No PRF09", "#66798a"),
                                             ("final_only", "Final check only", "#943e75"),
                                             ("adjusted", "Baseline correction", "#156ba0"),
                                             ("final", "Correction + final check", "#00846f"),
                                             ("every", "Check after every trial", "#c46529"))):
        vals = [r[tag]["passed"]*100 for r in series]
        bars = ax.barh(y+.16*(idx-2), vals, height=.14, color=color, label=name)
        ax.bar_label(bars, fmt="%.1f", padding=3, fontsize=8)
    ax.set_yticks(y, ["K1 −0.5%", "Nominal", "K1 +0.5%"])
    ax.set(title="Valid final recommendations", xlabel="Share of all decisions (%)", xlim=(0, 115))
    ax.invert_yaxis()
    ax.legend(loc="upper center", bbox_to_anchor=(.5, -.16), fontsize=8, frameon=False, ncol=2)
    for ax in axes:
        ax.spines[["top", "right"]].set_visible(False)
    fig.savefig(root/"screens.png", dpi=155)
    plt.close(fig)


def run(output, base, jobs):
    output.mkdir(parents=True, exist_ok=True)
    root = Path(tempfile.mkdtemp(prefix="half_dump_screens_", dir=output.resolve()))
    print(root, flush=True)
    base = two.run(root) if base is None else base.resolve()
    simulate(root, base, jobs)
    search(root, base, jobs)
    verify(root, base, jobs)
    collect(root, base)
    return root


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base", type=Path, help="Existing two-stage validation directory")
    parser.add_argument("--output", type=Path, default=Path(tempfile.gettempdir()))
    parser.add_argument("--jobs", type=int, default=4)
    args = parser.parse_args()
    run(args.output, args.base, args.jobs)
