#!/usr/bin/env python3
"""V2.2 offline HALF study. Fit ENY projections, then score withheld predictions."""
import argparse
from concurrent.futures import ProcessPoolExecutor
import json
from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace

import numpy as np
from scipy.ndimage import gaussian_filter1d

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from scripts import validate_twiss_hybrid as hybrid

v2 = hybrid.v2
SOURCE = "PRF06"
CORE = (.3, .5, .7, .8, .9, 1., 1.1, 1.2)
TAIL = (.5, 1., 1.5)
# Common camera window in percentage points relative to the smoothed peak.
EDGES = np.arange(-16, 17)*.05
CENTERS = .5*(EDGES[1:]+EDGES[:-1])
PX_PERCENT = 100*hybrid.PIXEL_MM/2167
TRAIN = slice(4, 12)  # [-0.60%, -0.20%)
TEST = slice(0, 4)    # [-0.80%, -0.60%)


def deform(delta, core, tail):
    """Monotone piecewise-linear deformation with a kink at -0.4% before centering."""
    if min(core, tail) <= 0:
        raise ValueError("Positive momentum slopes required")
    shifted = core*delta + (tail-core)*np.minimum(delta+.004, 0.)
    return shifted-shifted.mean()


def candidates():
    for core in CORE:
        for tail in TAIL:
            for corr in (1, 0, -1):
                yield f"c{core:.1f}_t{tail:.1f}_r{corr:+d}", core, tail, corr


def generate(beam, target, spec, seed):
    name, core, tail, corr = spec
    delta = beam[5]/beam[5].mean()-1
    if name == "original":
        return beam
    if name == "shifted":
        # A separate off-grid stress case preserves the original transverse particles.
        shifted = beam.copy()
        shifted[5] = beam[5].mean()*(1+deform(delta, core, tail))
        return shifted
    cov = np.cov(beam, bias=True)
    t = hybrid.transverse_map(cov, target)
    prior = t @ cov @ t.T
    if name == "gaussian":
        return next(v2.gaussian_samples(beam, {name: prior}, seed))[1]
    if corr == 0:
        prior[:2, 2:] = 0.
        prior[2:, :2] = 0.
    if corr == -1:
        prior[:2, 2:] *= -1
        prior[2:, :2] *= -1
    return hybrid.from_spectrum(beam, prior, deform(delta, core, tail), seed)


def projection(x, y):
    """Pixelize the simulated camera and apply the same vertical sidebands as ENY."""
    x = np.rint(-(x-x.mean())*1000/hybrid.PIXEL_MM).astype(int)
    y = np.rint((y-y.mean())*1000/hybrid.PIXEL_MM).astype(int)
    weights = ((y >= -20) & (y < 20)).astype(float)
    for start in (-70, 30):
        weights[(y >= start) & (y < start+40)] = -.5
    profile = np.bincount(x-x.min(), weights=weights)
    peak = gaussian_filter1d(profile, 5, mode="constant").argmax()
    return histogram(profile, peak)


def histogram(profile, peak):
    positions = (np.arange(len(profile))-peak)*PX_PERCENT
    return np.histogram(positions, EDGES, weights=profile)[0]


def track(folder, model, state, meta, beam, probe):
    segment = v2.restart(state, SOURCE, meta["pc"], meta["charge_C"])
    if probe:
        for name, k1 in hybrid.PROBE.items():
            segment["lattice"][name]["K1"] = str(k1)
        segment["lattice"]["ENY"].update(DISABLE="0", MODE="coord", FILENAME="ENY.out")
    section = SimpleNamespace(backend=model.backend, names=segment["usedline"])
    with tempfile.TemporaryDirectory(dir=folder) as tmp:
        run = Path(tmp)
        v2.write_beam(run/"beam.sdds", beam)
        cen, sig = v2.tracking.run_particle_tracking(section, segment, run, lambda: False)
        if min(cen["Particles"][1:]) != beam.shape[1]:
            raise ValueError("Particle losses in the validation segment")
        if probe:
            xy = v2.chain.columns(run/"ENY.out", ("x", "y"))
            if len(xy["x"]) != beam.shape[1]:
                raise ValueError("Incomplete ENY sample")
            return projection(np.asarray(xy["x"]), np.asarray(xy["y"])).tolist()
        np.testing.assert_allclose(sig[1, :4, :4], np.cov(beam[:4], bias=True), atol=1e-20, rtol=1e-8)
        return {name: float(1000*np.sqrt(sig[cen["ElementName"].index(name), 0, 0]))
                for name in v2.CHECKS}


def trial(task):
    base, folder, spec, seed = task
    meta = json.loads((base/"report.json").read_text())["sources"][SOURCE]
    state = json.loads((base/"check.json").read_text())
    target = np.asarray(meta["covariances"]["D-multi"])
    beam = generate(v2.load_beam(base/(SOURCE+".out")), target, spec, seed)
    name, core, tail, corr = spec
    if seed is not None:
        cov = np.cov(beam, bias=True)
        for j in (0, 2):
            block = np.s_[j:j+2, j:j+2]
            np.testing.assert_allclose(cov[block], target[block], atol=1e-21, rtol=1e-8)
    with tempfile.TemporaryDirectory(dir=folder) as tmp:
        model = v2.chain.isolated_model(Path(tmp), line_name="ALL_ESA")
        profile = track(folder, model, state, meta, beam, True)
        rms = track(folder, model, state, meta, beam, False)
    return dict(name=name, core=core, tail=tail, corr=corr, seed=seed,
                dp_pct=float(100*beam[5].std()/beam[5].mean()), profile=profile, **rms)


def simulate(base, folder, seeds, jobs):
    baseline = json.loads((base/"report.json").read_text())
    for file, expected in baseline["sha256"].items():
        if hybrid.digest(base/file) != expected:
            raise ValueError(f"Changed baseline input {file}")
    meta = baseline["sources"][SOURCE]
    b = v2.load_beam(base/(SOURCE+".out"))
    np.testing.assert_allclose(np.cov(b, bias=True), meta["covariances"]["B"], rtol=1e-10, atol=0)
    controls = [("original", 1., 1., None), ("shifted", .85, 1.3, None)]
    tasks = [(base, folder, spec, None) for spec in controls]
    for spec in [("gaussian", None, None, 1), *candidates()]:
        tasks.extend((base, folder, spec, seed) for seed in seeds)
    records = []
    with ProcessPoolExecutor(max_workers=jobs) as workers:
        for i, result in enumerate(workers.map(trial, tasks), 1):
            records.append(result)
            if i % 10 == 0 or i == len(tasks):
                print(i, "of", len(tasks), flush=True)
    report = dict(sha256={**baseline["sha256"], **{k: hybrid.digest(base/k)
                  for k in ("check.json", "report.json")}}, seeds=seeds, probe_K1=hybrid.PROBE,
                  edges_pct=EDGES.tolist(), source=SOURCE, elegant=baseline["elegant"], records=records)
    (folder/"tracks.json").write_text(json.dumps(report, indent=2, allow_nan=False))
    return records


def pool_models(records):
    """Pool raw intensities across seeds before normalizing in a chosen window."""
    result = {}
    for name in dict.fromkeys(r["name"] for r in records):
        rows = [r for r in records if r["name"] == name]
        result[name] = {k: np.mean([r[k] for r in rows], axis=0)
                        for k in ("profile", "dp_pct", *v2.CHECKS)}
    return result


def normalize(profile, window):
    mass = profile[window].sum()
    if mass <= 0 or not np.isfinite(profile).all():
        raise ValueError("Unusable spectrum in the fit window")
    return profile/mass


def rank(models, observation, window):
    """Use only the projected shape inside the training window for selection."""
    measured = normalize(observation, window)[window]
    scores = {}
    for name, model in models.items():
        p = model["profile"]
        if p[window].sum() <= 0:
            continue
        scores[name] = .5*np.abs(normalize(p, window)[window]-measured).sum()
    if not scores:
        raise ValueError("No usable candidate")
    return sorted(scores.items(), key=lambda item: item[1])


def predict(models, observation, window):
    """Report withheld values after ranking. Simulation errors are relative percentages."""
    result = []
    for name, score in rank(models, observation["profile"], window):
        row = dict(model=name, score=score, dp_pct=models[name]["dp_pct"])
        for key in ("dp_pct", *v2.CHECKS):
            field = "dp" if key == "dp_pct" else key
            row[field+"_error_pct"] = 100*(models[name][key]/observation[key]-1)
        result.append(row)
    return result


def extrapolate(models, profile):
    """Compare a separate low-side band, keeping the training amplitude fixed."""
    measured = normalize(profile, TRAIN)
    result = []
    for name, score in rank(models, profile, TRAIN):
        predicted = normalize(models[name]["profile"], TRAIN)
        result.append(dict(model=name, score=score, observed_ratio=measured[TEST].sum(),
                           predicted_ratio=predicted[TEST].sum(),
                           holdout_l1=np.abs(measured[TEST]-predicted[TEST]).sum()))
    return result


def exponential(profile):
    """Descriptive reference fitted to the same eight low-side bins."""
    if np.any(profile[TRAIN] <= 0):
        raise ValueError("Exponential reference requires positive training bins")
    slope, intercept = np.polyfit(CENTERS[TRAIN], np.log(profile[TRAIN]), 1)
    return normalize(np.exp(slope*CENTERS+intercept), TRAIN)


def analyze(folder, records, site=None):
    models = pool_models(records)
    controls = {k: models.pop(k) for k in ("original", "shifted")}
    sim_rows = []
    for case, observation in controls.items():
        for mode, window in (("wide", slice(None)), ("tail", TRAIN)):
            ranked = predict(models, observation, window)
            sim_rows.extend(dict(case=case, mode=mode, **r) for r in ranked)
            if mode == "wide":
                # Secondary analysis only. ENY at nominal optics is now an input.
                sim_rows.extend(dict(case=case, mode="joint", **r) for r in ranked
                                if abs(r["ENY_error_pct"]) <= 2.)
    v2.save_csv(folder/"validation.csv", sim_rows)
    site_rows, profiles = [], {}
    if site:
        seeds = sorted({r["seed"] for r in records if r["seed"] is not None})
        per_seed = [pool_models([r for r in records if r["seed"] == seed]) for seed in seeds]
        for path in sorted(site.glob("ENY_raw_20261218_*_ICT1-*nC.npy")):
            sha = hybrid.digest(path)
            for i, (peak, p, _, saturated) in enumerate(hybrid.site_profiles(np.load(path))):
                observed = histogram(p, peak)
                fit = extrapolate(models, observed)
                reference = exponential(observed)
                measured = normalize(observed, TRAIN)
                ratios = [extrapolate(m, observed)[0]["predicted_ratio"] for m in per_seed]
                if i == 0:
                    profiles[path.name] = (measured, normalize(models[fit[0]["model"]]["profile"], TRAIN),
                                           reference)
                site_rows.append(dict(file=path.name, sha256=sha, variant=i, peak_px=peak,
                                      saturated=saturated, **fit[0],
                                      seed_min_ratio=min(ratios), seed_max_ratio=max(ratios),
                                      exponential_ratio=reference[TEST].sum(),
                                      exponential_l1=np.abs(measured[TEST]-reference[TEST]).sum()))
        if not site_rows:
            raise ValueError("No 2026-12-18 ENY frames found")
        v2.save_csv(folder/"site_predictions.csv", site_rows)
    return sim_rows, site_rows, profiles


def plot(folder, rows, profiles):
    from matplotlib.figure import Figure

    def style(ax):
        ax.grid(axis="y", color="#e1e5ec")
        ax.set_axisbelow(True)
        ax.spines[["top", "right"]].set_visible(False)

    fig = Figure(figsize=(11, 4.2), layout="constrained")
    for ax, case, title in zip(fig.subplots(1, 2), ("original", "shifted"),
                               ("Original VM particles", "Modified VM spectrum"), strict=True):
        data = [r for r in rows if r["mode"] == "wide" and r["case"] == case]
        for suffix, label, color in (("r+1", "VM prior", "#007b71"), ("r+0", "Decoupled x", "#df742e"),
                                     ("r-1", "Reversed x", "#435ba0"), ("gaussian", "Gaussian", "#9c487d")):
            group = [r for r in data if r["model"].endswith(suffix)]
            ax.scatter([r["score"] for r in group], [r["ENY_error_pct"] for r in group],
                       s=29, color=color, alpha=.8, label=label)
        ax.scatter(data[0]["score"], data[0]["ENY_error_pct"], color="none", edgecolors="k",
                   s=125, linewidths=1.5, label="Selected")
        ax.axhline(0., lw=.8, color="#49586d")
        ax.set(xlabel="Shape distance at high dispersion", ylabel="Held-out ENY horizontal RMS error (%)")
        ax.set_title(title, loc="left", fontweight="bold")
        style(ax)
    fig.axes[0].legend(frameon=False, fontsize=8, ncol=2, loc="upper right")
    fig.savefig(folder/"half_twiss_spectrum.png", dpi=150)

    if not profiles:
        return
    fig = Figure(figsize=(4.3*len(profiles), 4), layout="constrained")
    axes = fig.subplots(1, len(profiles), squeeze=False)[0]
    for ax, file in zip(axes, sorted(profiles, reverse=True), strict=True):
        ax.axvspan(-.8, -.6, color="#eceff6")
        ax.axvline(-.6, color="#687995", ls="--", lw=.9)
        for p, label, color, marker in zip(profiles[file], ("Image", "Tracking", "Exponential"),
                                           ("#182337", "#bf4a18", "#007b71"), ("o", "s", ""),
                                           strict=True):
            ax.plot(CENTERS[:12], p[:12]*100, marker=marker, ms=4, lw=1.6, label=label, color=color)
        ax.set(xlim=(-.8, -.2), xlabel="Offset from peak (%)")
        ax.set_title("ICT1   "+file.split("ICT1-")[1].replace("nC.npy", " nC"), loc="left", fontweight="bold")
        style(ax)
    axes[0].set_ylabel("Bin signal / fitted window signal (%)")
    axes[0].legend(frameon=False, fontsize=9, loc="upper left")
    fig.savefig(folder/"half_twiss_spectrum_site.png", dpi=150)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    inputs = parser.add_mutually_exclusive_group()
    inputs.add_argument("--baseline", type=Path, help="V2.0 output directory (otherwise generated)")
    inputs.add_argument("--replay", type=Path, help="Reanalyze an existing tracks.json without Elegant")
    parser.add_argument("--output", type=Path, default=Path(tempfile.gettempdir()))
    parser.add_argument("--site-dir", type=Path, help="Optional 2026-12-18 ENY archive")
    parser.add_argument("--jobs", type=int, default=2)
    parser.add_argument("--trials", type=int, default=3)
    args = parser.parse_args()
    if min(args.trials, args.jobs) < 1:
        parser.error("jobs and trials must be positive")
    args.output.mkdir(exist_ok=True, parents=True)
    destination = Path(tempfile.mkdtemp(prefix="twiss_spectrum_", dir=args.output.resolve()))
    print("Output", destination, flush=True)
    if args.replay:
        archived = json.loads(args.replay.read_text())
        if archived["source"] != SOURCE or archived["probe_K1"] != hybrid.PROBE or archived["edges_pct"] != EDGES.tolist():
            parser.error("Incompatible source, optics or spectrum bins")
        records = archived["records"]
    else:
        baseline = args.baseline or v2.run(args.output, trials=1)
        records = simulate(baseline, destination, list(range(42, 42+args.trials)), args.jobs)
    validation, site_rows, profiles = analyze(destination, records, args.site_dir)
    plot(destination, validation, profiles)
