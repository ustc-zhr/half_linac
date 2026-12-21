#!/usr/bin/env python3
"""HALF V2.3. Offline ENY optics design, particle validation and blind comparison."""
import argparse
from concurrent.futures import ProcessPoolExecutor
from itertools import combinations, product
import json
from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from scripts import validate_twiss_spectrum as spectrum

v2 = spectrum.v2
KNOBS = ("QT05", "QT06", "QE01", "QE02", "QE03")
P_SCALE = .002
PIXEL = spectrum.hybrid.PIXEL_MM * .001
# Each control uses the original PRF06 particles, never the candidate generator.
# Columns give core slope, deep-tail slope and fraction of momenta to reshuffle.
CONTROLS = {
    "original": (1., 1., 0.), "shifted": (.85, 1.3, 0.),
    "narrow_tail": (1.15, .65, 0.), "wide_tail": (.95, 1.4, 0.),
    "partial": (1., 1., .5), "uncorrelated": (1., 1., 1.),
    "mixed": (.75, 1.2, .5), "reversed": (1., 1., 0.),
}


def response(maps, measured):
    """Linear rows for Cov(u, z), Cov(v, z), Var(z). (u,v) are whitened x,x'."""
    lx = np.linalg.cholesky(measured[:2, :2])
    ly = np.linalg.cholesky(measured[2:4, 2:4])
    ab = maps[:, 0, :2] @ lx
    d = maps[:, 0, 5] * P_SCALE
    variance = (ab**2).sum(axis=1) + d*d
    rows = np.column_stack((2*ab, d))*d[:, None]/variance[:, None]
    sy = np.linalg.norm(maps[:, 2, 2:4] @ ly, axis=1)
    return rows, np.sqrt(variance), sy


def configure(segment, values):
    for name, k in zip(KNOBS, values, strict=True):
        segment["lattice"][name]["K1"] = str(k)


def linear(model, segment, folder, values, *, individual):
    configure(segment, values)
    ctrl = segment["control"]
    ctrl.pop("sdds_beam", None)
    ctrl["matrix_output"] = dict(SDDS_output="%s.mat", individual_matrices=str(int(individual)),
                                 full_matrix_only="0", SDDS_output_order="1")
    path = v2.tracking._run(model, segment, folder, "maps", lambda: False, track=False)
    data = v2.chain.columns(path.with_suffix(".mat"), ["ElementName", *v2.tracking._R])
    if data["ElementName"][1:] != segment["usedline"]:
        raise ValueError("Different element ordering in transfer matrices")
    return np.stack([data[k] for k in v2.tracking._R], axis=1).reshape(-1, 6, 6)[1:]


def design(folder, state, meta):
    """Construct the grid from individual Elegant matrices, then verify selected full maps."""
    model = v2.chain.isolated_model(folder, line_name="ALL_ESA")

    def new_segment():
        return v2.restart(state, spectrum.SOURCE, meta["pc"], meta["charge_C"])

    nominal = tuple(float(state["lattice"][key]["K1"]) for key in KNOBS)
    high = nominal[:2]+tuple(spectrum.hybrid.PROBE[k] for k in KNOBS[2:])
    levels = [sorted(set(np.linspace(.81*k, 1.19*k, 5)) | {k}) for k in nominal[:2]]
    levels += [sorted(set(np.linspace(0, k, 6)) | {probe}) for k, probe in
               zip((nominal[2], nominal[3], high[4]), high[2:], strict=True)]
    names = new_segment()["usedline"]
    options = {n: {} for n in KNOBS}
    for j in range(max(map(len, levels))):
        values = tuple(level[j % len(level)] for level in levels)
        mats = linear(model, new_segment(), folder, values, individual=True)
        for n, value in zip(KNOBS, values, strict=True):
            options[n][value] = mats[names.index(n)]
    grid = [k for k in product(*levels) if k[0] == nominal[0] or k[1] == nominal[1]]
    maps = np.tile(np.eye(6), (len(grid), 1, 1))
    for n, mat in zip(names, mats, strict=True):
        if n in KNOBS:
            mat = np.stack([options[n][k[KNOBS.index(n)]] for k in grid])
        maps = mat @ maps
    measured = np.asarray(meta["covariances"]["D-multi"])
    rows, sx, sy = response(maps, measured)
    eligible = (sx > .0003) & (sx < .0019) & (sy < .0013) & (abs(maps[:, 0, 5]) > .12)
    qe_only = np.array([k[:2] == nominal[:2] for k in grid])
    first = grid.index(nominal)
    if not eligible[first]:
        raise ValueError("The frozen nominal setting falls outside the width design window")
    choices = [i for i in np.flatnonzero(eligible) if i != first]

    def best_pair(indices, rank):
        triples = np.array([(first, i, j) for i, j in combinations(indices, 2)])
        sv = np.linalg.svd(rows[triples], compute_uv=False)
        i, j = triples[np.argmax(sv[:, rank-1]), 1:]
        return sorted((i, j), key=lambda a: -np.linalg.svd(rows[[first, a]], compute_uv=False)[1])

    q, r = best_pair([i for i in choices if qe_only[i]], 2)
    b, c = best_pair(choices, 3)
    # A distinct upstream perturbation, held out of every fit.
    unused = [i for i in choices if i not in (q, r, b, c) and grid[i][1] != nominal[1]]
    check = max(unused, key=lambda i: np.linalg.svd(rows[[first, b, c, i]], compute_uv=False)[-1])
    selected = dict(N=first, Q=q, R=r, B=b, C=c, V=check, H=grid.index(high))
    settings = {}
    for label, i in selected.items():
        verified = linear(model, new_segment(), folder, grid[i], individual=False)
        np.testing.assert_allclose(maps[i][:4], verified[-1, :4], atol=1e-9, rtol=1e-9)
        settings[label] = dict(k1=grid[i], row=rows[i].tolist(), sx_mm=sx[i]*1000, sy_mm=sy[i]*1000,
                               r=maps[i, 0, [0, 1, 5]].tolist())
    return dict(grid=len(grid), eligible=int(eligible.sum()), qe_count=int(qe_only.sum()),
                measured_x=measured[:2, :2].tolist(),
                qe_singular=np.linalg.svd(rows[qe_only], compute_uv=False).tolist(), settings=settings)


def control(beam, name):
    core, tail, fraction = CONTROLS[name]
    b = beam.copy()
    p0 = b[5].mean()
    if core != 1. or tail != 1.:
        b[5] = p0*(1+spectrum.deform(b[5]/p0-1, core, tail))
    if fraction:
        rng = np.random.default_rng(192)
        idx = rng.permutation(b.shape[1])[:round(fraction*b.shape[1])]
        b[5, idx] = rng.permutation(b[5, idx])
    if name == "reversed":
        b[:2] = 2*beam[:2].mean(axis=1, keepdims=True)-beam[:2]
    return b


def camera(x, y):
    """Pixelated centered image; report both full sensor and default ROI."""
    ix = np.rint(-(x-np.mean(x))/PIXEL)
    iy = np.rint((y-np.mean(y))/PIXEL)
    result = {}
    for key, w, h in (("frame", 720, 540), ("roi", 500, 165)):
        seen = (ix >= -w) & (ix < w) & (iy >= -h) & (iy < h)
        if seen.sum() < 2:
            raise ValueError("Empty ENY image")
        result[key] = float(ix[seen].std()*PIXEL*1000)
        result[key+"_lost"] = int((~seen).sum())
    return result


def track(folder, model, segment, beam, label, setting):
    configure(segment, setting["k1"])
    segment["lattice"]["ENY"].update(DISABLE="0", MODE="coord", FILENAME="ENY.out")
    section = SimpleNamespace(backend=model.backend, names=segment["usedline"])
    with tempfile.TemporaryDirectory(dir=folder) as tmp:
        run = Path(tmp)
        v2.write_beam(run/"beam.sdds", beam)
        cen, sig = v2.tracking.run_particle_tracking(section, segment, run, lambda: False)
        if min(cen["Particles"][1:]) != beam.shape[1]:
            raise ValueError("Particle losses in validation segment")
        xy = v2.chain.columns(run/"ENY.out", ("x", "y"))
    x, y = (np.asarray(xy[k]) for k in ("x", "y"))
    if x.size != beam.shape[1]:
        raise ValueError("Incomplete ENY sample")
    np.testing.assert_allclose(x.std()**2, sig[-1, 0, 0], rtol=1e-8, atol=1e-19)
    result = dict(full=float(x.std()*1000), **camera(x, y))
    if label == "H":
        result["profile"] = spectrum.projection(x, y).tolist()
    if label == "N":
        for key in ("PRF09", "BENY"):
            result[key] = float(1000*np.sqrt(sig[cen["ElementName"].index(key), 0, 0]))
    return result


def trial(args):
    base, folder, settings, spec, seed = args
    meta = json.loads((base/"report.json").read_text())["sources"][spectrum.SOURCE]
    state = json.loads((base/"check.json").read_text())
    raw = v2.load_beam(base/"PRF06.out")
    target = np.array(meta["covariances"]["D-multi"])
    name = spec[0]
    if seed is None:
        beam = control(raw, name)
    elif name.startswith("probe_"):
        _, core, tail, factor = spec
        prior = np.cov(raw, bias=True)
        t = spectrum.hybrid.transverse_map(prior, target)
        cov = t @ prior @ t.T
        cov[:2, 2:] *= factor
        cov[2:, :2] *= factor
        delta = spectrum.deform(raw[5]/raw[5].mean()-1, core, tail)
        beam = spectrum.hybrid.from_spectrum(raw, cov, delta, seed)
    else:
        beam = spectrum.generate(raw, target, spec, seed)
    if seed is not None:
        np.testing.assert_allclose(np.cov(beam[:2], bias=True), target[:2, :2], rtol=1e-9, atol=1e-20)
    result = dict(name=name, seed=seed, dp=float(100*beam[5].std()/beam[5].mean()),
                  correlations=np.corrcoef(beam)[:2, 5].tolist())
    with tempfile.TemporaryDirectory(dir=folder) as tmp:
        model = v2.chain.isolated_model(Path(tmp), line_name="ALL_ESA")
        for label, setting in settings.items():
            segment = v2.restart(state, spectrum.SOURCE, meta["pc"], meta["charge_C"])
            result[label] = track(folder, model, segment, beam, label, setting)
    return result


def probe_tasks(base, folder, settings):
    for core, tail in ((1., 1.), (.7, 1.5)):
        for factor in (-.75, -.5, -.25, .25, .5, .75):
            spec = (f"probe_c{core:.1f}_t{tail:.1f}_r{factor:+.2f}", core, tail, factor)
            yield base, folder, settings, spec, 42


def simulate(base, folder, jobs, trials=1):
    report = json.loads((base/"report.json").read_text())
    for name, value in report["sha256"].items():
        if spectrum.hybrid.digest(base/name) != value:
            raise ValueError(f"Changed V2.0 input {name}")
    state = json.loads((base/"check.json").read_text())
    meta = report["sources"][spectrum.SOURCE]
    setup = design(folder, state, meta)
    print(json.dumps(setup, indent=2), flush=True)
    specs = [("gaussian", None, None, 1), *spectrum.candidates()]
    tasks = [(base, folder, setup["settings"], (name,), None) for name in CONTROLS]
    tasks += [(base, folder, setup["settings"], spec, seed) for seed in range(42, 42+trials) for spec in specs]
    data = dict(design=setup, particles=meta["count"], elegant=report["elegant"],
                sha256={**report["sha256"], **{n: spectrum.hybrid.digest(base/n)
                        for n in ("check.json", "report.json")}}, records=[])
    with ProcessPoolExecutor(max_workers=jobs) as workers:
        for i, result in enumerate(workers.map(trial, tasks), 1):
            data["records"].append(result)
            if i % 5 == 0 or i == len(tasks):
                print(i, "of", len(tasks), flush=True)
        data["probes"] = list(workers.map(trial, probe_tasks(base, folder, setup["settings"])))
    (folder/"optics.json").write_text(json.dumps(data, allow_nan=False))
    return data


# N is nominal. V stays out of all fits. H contributes shape only to particle selection.
GROUPS = ("H", "N", "HN", "NQ", "NQR", "NB", "NC", "NQB", "NBC", "NQBC", "HNBC")
NOISE_DRAWS = 1000


def width_system(settings, labels):
    rows = np.array([settings[k]["row"] for k in labels])
    scales = np.array([settings[k]["sx_mm"] for k in labels])
    return rows, scales


def invert_widths(settings, labels, widths):
    """Unconstrained first-order solution. Report unphysical estimates explicitly."""
    a, scales = width_system(settings, labels)
    if np.linalg.matrix_rank(a) < 3:
        raise ValueError("Cannot identify three longitudinal moments")
    rhs = (np.asarray(widths)/scales)**2 - 1 + a[:, 2]
    theta = rhs @ np.linalg.pinv(a).T
    physical = theta[..., 2] > (theta[..., :2]**2).sum(axis=-1)
    return theta, physical


def linear_checks(design, observations):
    settings = design["settings"]
    lx = np.linalg.cholesky(design["measured_x"])
    unit = lx/np.linalg.norm(lx, axis=1, keepdims=True)
    rows = []
    for labels in ("HN", "NQR", "HNB", "NQB", "NBC", "NQBC", "HNBC"):
        a, _ = width_system(settings, labels)
        sv = np.linalg.svd(a, compute_uv=False)
        rank = int(np.linalg.matrix_rank(a))
        for obs in observations:
            for mode in ("full", "frame", "roi"):
                row = dict(group=labels, case=obs["name"], mode=mode, rank=rank,
                           smallest_sv=sv[-1] if rank == 3 else 0.,
                           condition=sv[0]/sv[-1] if rank == 3 else None,
                           physical=None, dp_pct=None, dp_error_pct=None, V_error_pct=None,
                           rho_x_error=None, rho_xp_error=None)
                if rank == 3:
                    theta, valid = invert_widths(settings, labels, [obs[k][mode] for k in labels])
                    row["physical"] = bool(valid)
                    if valid:
                        row["dp_pct"] = np.sqrt(theta[2])*P_SCALE*100
                        row["dp_error_pct"] = (row["dp_pct"]/obs["dp"]-1)*100
                        rho = unit @ theta[:2]/np.sqrt(theta[2])
                        row["rho_x_error"], row["rho_xp_error"] = rho-obs["correlations"]
                        v = settings["V"]
                        width = v["sx_mm"]*np.sqrt(1-v["row"][2]+v["row"] @ theta)
                        row["V_error_pct"] = 100*(width/obs["V"]["full"]-1)
                rows.append(row)
    return rows


def pool(records):
    """Aggregate model predictions over generation seeds, never across observations."""
    names = list(dict.fromkeys(r["name"] for r in records if r["seed"] is not None))
    models = []
    for name in names:
        group = [r for r in records if r["name"] == name]
        avg = dict(name=name, dp=np.mean([r["dp"] for r in group]),
                   correlations=np.mean([r["correlations"] for r in group], axis=0))
        for label in "NQRBCVH":
            avg[label] = {key: np.mean([r[label][key] for r in group], axis=0) for key in group[0][label]}
        models.append(avg)
    return models


def interpolate(models):
    """Sensitivity check only. Interpolate centered variances, not particle tracks."""
    by_name = {m["name"]: m for m in models}
    expanded = list(models)
    for base in models:
        if not base["name"].endswith("r+0"):
            continue
        prefix = base["name"][:-2]
        for sign in (1, -1):
            end = by_name[prefix+f"{sign:+d}"]
            for f in (.25, .5, .75):
                mid = dict(name=prefix+f"{sign*f:+.2f}", dp=base["dp"],
                           correlations=(1-f)*base["correlations"]+f*end["correlations"])
                for key in "NQRBCVH":
                    mid[key] = {}
                    for field in ("frame", "roi", "full", "BENY", "PRF09", "profile"):
                        if field in base[key]:
                            a, b = base[key][field], end[key][field]
                            mid[key][field] = ((1-f)*a+f*b if field == "profile" else
                                               np.sqrt((1-f)*a*a+f*b*b))
                expanded.append(mid)
    return expanded


def select(labels, models, obs, mode, noise):
    """Equal weights on log-width residuals and, if included, H shape distance."""
    residual = np.zeros((len(noise["N"]), len(models)))
    for k in labels:
        if k == "H":
            window = slice(None)
            shape = spectrum.normalize(np.array(obs["H"]["profile"]), window)
            distance = [.5*np.abs(spectrum.normalize(m["H"]["profile"], window)-shape).sum()
                        for m in models]
            residual += np.square(distance)
        else:
            ratios = np.array([np.log(m[k][mode]/obs[k][mode]) for m in models])
            residual += (ratios[None, :] - noise[k][:, None])**2
    return np.argmin(residual, axis=1)


def evaluate(records, *, interpolated=False):
    """Use the same perturbations for every combination. The first draw has zero noise."""
    models = pool(records)
    if interpolated:
        models = interpolate(models)
    rng = np.random.default_rng(20261218)
    observations = [r for r in records if r["seed"] is None]
    rows = []
    errors = {}
    for obs in observations:
        noise = {k: np.r_[0., rng.normal(0., .01, NOISE_DRAWS)] for k in "NQRBC"}
        for labels in GROUPS:
            for mode in ("frame", "roi"):
                choices = select(labels, models, obs, mode, noise)
                row = dict(case=obs["name"], group=labels, mode=mode, model=models[choices[0]]["name"])
                for name, get in (("dp", lambda r: r["dp"]), ("V", lambda r: r["V"]["full"]),
                                  ("BENY", lambda r: r["N"]["BENY"]), ("PRF09", lambda r: r["N"]["PRF09"])):
                    delta = 100*(np.array([get(m) for m in models])[choices]/get(obs)-1)
                    row[name+"_error_pct"] = delta[0]
                    errors.setdefault((labels, mode, name), []).append(delta)
                rho = np.array([m["correlations"] for m in models])[choices]-obs["correlations"]
                row["rho_x_error"], row["rho_xp_error"] = rho[0]
                errors.setdefault((labels, mode, "rho"), []).append(np.abs(rho).max(axis=1))
                rows.append(row)
    summary = []
    for labels in GROUPS:
        for mode in ("frame", "roi"):
            row = dict(group=labels, mode=mode)
            for name in ("dp", "V", "BENY", "PRF09"):
                absolute = np.abs(errors[labels, mode, name])
                row[name+"_median_pct"] = np.median(absolute[:, 0])
                row[name+"_worst_pct"] = np.max(absolute[:, 0])
                row[name+"_noise_median_pct"] = np.median(absolute[:, 1:])
                row[name+"_noise_p90_pct"] = np.percentile(absolute[:, 1:], 90)
            rho = np.asarray(errors[labels, mode, "rho"])
            row["rho_median"] = np.median(rho[:, 0])
            row["rho_noise_p90"] = np.percentile(rho[:, 1:], 90)
            summary.append(row)
    return rows, summary


def plot(folder, summary, settings):
    from matplotlib.figure import Figure
    fig = Figure(figsize=(12, 4.6), layout="constrained")
    left, right = fig.subplots(1, 2, gridspec_kw={"width_ratios": [1, 1.5]})
    groups = ("NQR", "HNB", "NQB", "NBC", "NQBC")
    values = [np.linalg.svd(width_system(settings, g)[0], compute_uv=False)[-1] for g in groups]
    bars = left.bar(groups, values, width=.62, color=["#8998af", "#bd6a31", "#50739b", "#007c72", "#50739b"])
    left.bar_label(bars, fmt="%.3f", padding=4, fontsize=9)
    left.set(ylim=(0, max(values)*1.2), ylabel="Smallest singular value")
    left.set_title("First-order width response", loc="left", fontweight="bold")
    data = [r for r in summary if r["mode"] == "frame" and
            r["group"] in ("N", "NQ", "NQR", "NB", "NC", "NQB", "NBC", "NQBC", "HNBC")]
    for i, (quantity, label, color) in enumerate((("dp", "Momentum RMS", "#bd6a31"),
                                                 ("BENY", "BENY exit", "#50739b"),
                                                 ("V", "ENY at V", "#007c72"))):
        right.bar(np.arange(len(data))+.25*(i-1), [r[quantity+"_noise_p90_pct"] for r in data],
                  .23, color=color, label=label)
    right.set_xticks(np.arange(len(data)), [r["group"] for r in data])
    right.set(ylabel="90th percentile absolute error (%)")
    right.set_title("Particle predictions with 1% width noise", loc="left", fontweight="bold")
    right.legend(frameon=False, ncol=3, fontsize=9)
    right.set_ylim(top=right.get_ylim()[1]*1.18)
    for ax in (left, right):
        ax.spines[["top", "right"]].set_visible(False)
        ax.set_axisbelow(True)
        ax.grid(axis="y", color="#dfe5ea")
    fig.savefig(folder/"half_twiss_optics_scan.png", dpi=150)


def analyze(folder, data):
    records = data["records"]
    settings = data["design"]["settings"]
    observations = [r for r in records if r["seed"] is None]
    if {r["name"] for r in observations} != set(CONTROLS):
        raise ValueError("Incomplete observation set")
    rows, summary = evaluate(records)
    v2.save_csv(folder/"validation.csv", rows)
    v2.save_csv(folder/"summary.csv", summary)
    _, sensitivity = evaluate(records, interpolated=True)
    v2.save_csv(folder/"interpolated.csv", sensitivity)
    if data.get("probes"):
        # Check interpolated widths separately, without adding probes to the fit.
        seed42 = pool([r for r in records if r["seed"] == 42])
        estimates = {r["name"]: r for r in interpolate(seed42)}
        probes = []
        for probe in data["probes"]:
            estimate = estimates[probe["name"].removeprefix("probe_")]
            row = dict(model=estimate["name"])
            np.testing.assert_allclose(probe["correlations"], estimate["correlations"], atol=1e-10)
            for label in "NQRBCV":
                row[label+"_error_pct"] = 100*(estimate[label]["frame"]/probe[label]["frame"]-1)
            row["BENY_error_pct"] = 100*(estimate["N"]["BENY"]/probe["N"]["BENY"]-1)
            probes.append(row)
        v2.save_csv(folder/"probes.csv", probes)
    v2.save_csv(folder/"inversion.csv", linear_checks(data["design"], observations))
    plot(folder, summary, settings)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    inputs = parser.add_mutually_exclusive_group()
    inputs.add_argument("--baseline", type=Path, help="V2.0 folder (generated if omitted)")
    inputs.add_argument("--replay", type=Path, help="Replay frozen optics.json without tracking")
    parser.add_argument("--output", type=Path, default=Path(tempfile.gettempdir()))
    parser.add_argument("--jobs", type=int, default=2)
    parser.add_argument("--trials", type=int, default=1)
    args = parser.parse_args()
    if min(args.jobs, args.trials) < 1:
        parser.error("jobs and trials must be positive")
    args.output.mkdir(exist_ok=True, parents=True)
    dest = Path(tempfile.mkdtemp(prefix="twiss_optics_", dir=args.output.resolve()))
    print("Output", dest, flush=True)
    if args.replay:
        data = json.loads(args.replay.read_text())
    else:
        base = args.baseline or v2.run(args.output, trials=1)
        data = simulate(base, dest, args.jobs, args.trials)
    analyze(dest, data)
