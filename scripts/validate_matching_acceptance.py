#!/usr/bin/env python3
"""V3.17. Offline clear-region study for ALL_ESA from QT02 to ENY."""
import argparse
from concurrent.futures import ProcessPoolExecutor
import csv
from functools import partial
from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from scripts import validate_matching_c3 as c3

single, stitch, prev, order = c3.single, c3.stitch, c3.prev, c3.order
prior = single.prior
RADIUS = .0165
HALF = .025
QE = single.QE
TAIL = -.008
DRIFT_M = 1.3  # DQ1 + unpowered QE01 + DQ2, checked against tracking below
EXITS = ("BENY", "DQ1", "QE01", "DQ2", "QE02", "DQ3", "QE03", "ENY")


def markers(section, names):
    lattice = section["lattice"]
    line = []
    for n in section["usedline"]:
        line.append(n)
        if n in names:
            key = "OBS_"+n
            lattice[key] = dict(lattice["ENY"], NAME=key, FILENAME=key+".out")
            line.append(key)
    section["usedline"] = line


def transport(section, work, count):
    model = prev.chain.isolated_model(work, line_name="ALL_ESA")
    model.assert_unchanged(prev.BASE["model"])
    line = SimpleNamespace(backend=model.backend, names=section["usedline"])
    cen, sig = prior.v2.tracking.run_particle_tracking(line, section, work, lambda: False)
    if min(cen["Particles"][1:]) != count:
        raise ValueError("Particle loss before the offline aperture mask")
    return cen, sig


def coordinates(path, count, names=("x", "y")):
    data = prev.chain.columns(path, (*names, "particleID"))
    ids = np.array(data["particleID"])
    idx = np.argsort(ids)
    np.testing.assert_array_equal(ids[idx], np.arange(1, count+1))
    return np.array([data[n] for n in names])[:, idx]


def upstream(task, root):
    seed = task[-1]
    section, truth, beam, pc, target = stitch.segment(task)
    names = section["usedline"]
    section["usedline"] = names[:names.index("BENY")+1]
    stations = [n for n in section["usedline"] if float(section["lattice"][n].get("L", 0)) > 0]
    markers(section, stations)
    with tempfile.TemporaryDirectory(dir=root) as folder:
        work = Path(folder)
        prior.v2.write_beam(work/"beam.sdds", beam)
        cen, sig = transport(section, work, beam.shape[1])
        idx = cen["ElementName"].index("QT06")
        check = prior.moments(sig[idx, :2, :2], pc, target, "x")
        np.testing.assert_allclose(check["x_bmag"], truth, rtol=1.e-9)
        radial = [np.hypot(beam[0], beam[2])]
        for n in stations[:-1]:
            xy = coordinates(work/f"OBS_{n}.out", beam.shape[1])
            radial.append(np.hypot(*xy))
        bend = coordinates(work/"OBS_BENY.out", beam.shape[1], ("x", "xp", "y", "yp", "t", "p"))
        np.savez(root/f"input_{seed}.npz", radial=np.max(radial, axis=0), bend=bend,
                 delta=beam[5]/pc-1, pc=cen["pCentral"][-1])
    print("BENY", seed, flush=True)


def quadrupole(x, xp, strength, length):
    """Horizontal hard-edge approximation, used only for the initial ranking."""
    w = np.sqrt(abs(strength))
    u = length*w
    a = np.where(strength >= 0, np.cos(u), np.cosh(u))
    b = np.where(strength >= 0, np.sin(u), np.sinh(u))/np.where(w == 0, 1., w)
    b = np.where(w == 0, length, b)
    return a*x+b*xp, -strength*b*x+a*xp


def tail_score(data, knobs, lengths):
    """Fraction of the injected low tail's second moment surviving each setting."""
    use = data["delta"] < TAIL
    d = data["delta"][use]
    weights = d*d/np.sum(d*d)
    x0, xp0, _, _, _, p = data["bend"][:, use]
    rigidity = data["pc"]/p
    scores = np.empty(len(knobs))
    for start in range(0, len(knobs), 384):
        group = knobs[start:start+384]
        x, xp = x0, xp0
        kept = abs(x) <= HALF
        for j, name in enumerate(QE):
            x = x+lengths["DQ"+str(j+1)]*xp
            kept = kept & (abs(x) <= HALF)
            x, xp = quadrupole(x, xp, group[:, j, None]*rigidity, lengths[name])
            kept = kept & (abs(x) <= HALF)
        kept &= abs(x+lengths["DQ4"]*xp) <= HALF
        scores[start:start+len(group)] = kept@weights
    return scores


def optimize(tasks, root):
    sample = [t for t in tasks if t[2] == "calibration"][::order.PER_GROUP]
    if tuple(t[3] for t in sample) != prior.GROUPS:
        raise ValueError("Expected one frozen calibration beam per group")
    section = stitch.segment(sample[0])[0]
    lattice = section["lattice"]
    lengths = {n: float(lattice[n]["L"]) for n in section["usedline"] if n.startswith("DQ") or n in QE}
    if section["usedline"][-8:] != ["DQ1", "QE01", "DQ2", "QE02", "DQ3", "QE03", "DQ4", "ENY"]:
        raise ValueError("Unexpected spectrometer layout")

    def select(knobs, dispersion, blur, sy, span):
        # Same resolution constraints for every group. No QT06 judgments enter selection.
        choices = {}
        for key in ("N", "H"):
            match = knobs == prev.OPTICS[key]["k1"][-3:]
            choices[key] = int(np.flatnonzero(np.all(match, axis=1))[0])
        eligible = (dispersion >= span/.08) & (dispersion <= span/.013) & (sy < .0013)
        indices = np.flatnonzero(eligible)
        scores = []
        for task in sample:
            with np.load(root/f"input_{task[-1]}.npz") as data:
                scores.append(tail_score(data, knobs[indices], lengths))
        worst = np.min(scores, axis=0)
        ranking = np.lexsort((blur[indices], -worst))
        selected = []
        for label, limit in (("A", .0001), ("B", .0002), ("D", .0005)):
            subset = [i for i in ranking if blur[indices[i]] <= limit]
            if not subset:
                raise ValueError("No feasible optics for "+label)
            i = subset[0]
            choices[label] = int(indices[i])
            selected.append(dict(plan=label, blur_limit_pct=100*limit, eligible=len(subset),
                                 min_retained_pct=100*worst[i]))
        prev.two.fb.save(root/"search.json", dict(shortlist=selected, eligible=len(indices),
                                                seeds=[t[-1] for t in sample]))
        return choices

    settings = single.design(sample[0][0], root, selector=select)
    settings["C3"] = dict(k1=c3.C3)
    stitch.track(sample[0], root, settings=settings, probe=True)
    cals = single.calibrations(root, settings)
    prev.two.fb.save(root/"settings.json", settings)
    return settings, cals


def downstream(task, root, settings):
    seed = task[-1]
    section = stitch.segment(task)[0]
    lattice, path = section["lattice"], section["usedline"]
    section["usedline"] = ["C", *path[path.index("BENY")+1:]]
    markers(section, EXITS[1:-1])
    with np.load(root/f"input_{seed}.npz") as data:
        beam = data["bend"]
        section["control"]["run_setup"]["p_central"] = str(float(data["pc"]))
    images = {}
    with tempfile.TemporaryDirectory(dir=root) as tmp:
        work = Path(tmp)
        prior.v2.write_beam(work/"beam.sdds", beam)
        for label, cfg in settings.items():
            for n, strength in zip(QE, cfg["k1"], strict=True):
                lattice[n]["K1"] = str(strength)
            transport(section, work, beam.shape[1])
            samples = [beam[[0, 2]]]
            for n in EXITS[1:]:
                file = "ENY.out" if n == "ENY" else f"OBS_{n}.out"
                samples.append(coordinates(work/file, beam.shape[1]))
            images[label] = np.stack(samples)
    np.savez(root/f"path_{seed}.npz", **images)
    print("ENY", seed, flush=True)


def acceptance(radial, path, half=HALF, vertical=RADIUS):
    """Nested masks. Each particle contributes to at most one first-loss station."""
    if (path.shape != (len(EXITS), 2, len(radial))
            or not np.isfinite(path).all() or not np.isfinite(radial).all()):
        raise ValueError("Invalid aperture samples")
    keep = (abs(path[:, 0]) <= half) & (abs(path[:, 1]) <= vertical)
    return np.logical_and.accumulate(np.vstack((radial <= RADIUS, keep)))


def metrics(delta, keep):
    tail = delta < TAIL
    power = delta[tail]**2
    if not tail.any() or not keep.any():
        raise ValueError("Empty tail or empty projection")
    return dict(transmission_pct=100*keep.mean(), tail_pct=100*keep[tail].mean(),
                tail_moment_pct=100*power[keep[tail]].sum()/power.sum(),
                surviving_rms_pct=100*(delta[keep].std()/delta.std()-1))


def measured(xy, keep, cal):
    # The statistical normalization uses the upstream charge even if a mask rejects particles.
    return stitch.project(xy[:, keep], 0, cal, 0.)*keep.mean()


def variants(path, masks, delta, cal, seed, alternatives):
    valid = cal.response[0]["valid"]
    hist = measured(path[-1], masks[-1], cal)
    yield from c3.trial_spectra(hist, valid, "reference", seed)
    for name, keep in alternatives.items():
        h = measured(path[-1], keep, cal)
        yield name, 0, h*stitch.BUDGET*valid, []
    # Best-case knowledge of the surviving particles' entrance momenta; no camera projection.
    yield "survivors", 0, np.histogram(delta[masks[-1]], stitch.EDGES)[0], []


WIDTHS = (20, 30, 35, 40, 50, 70, 90)
STATIONS = ("upstream", *EXITS)


def evaluate(task, root, cals):
    seed = task[-1]
    with np.load(root/f"input_{seed}.npz") as data:
        delta, radial = data["delta"], data["radial"]
        x, xp = data["bend"][:2]
        tail = delta < TAIL
        if np.any(x[tail] <= 0) or np.any(xp[tail] <= 0):
            raise ValueError("Revisit the QE01 drift bound for this tail")
    stats, spectra = [], {}
    with np.load(root/f"path_{seed}.npz") as archive:
        for label in archive.files:
            path = archive[label]
            masks = acceptance(radial, path)
            if label == "H":
                np.testing.assert_allclose(path[3, 0], x+DRIFT_M*xp, rtol=0., atol=1.e-10)
            previous = np.ones(len(delta), dtype=bool)

            def record(key, mask, before):
                stats.append(dict(seed=seed, split=task[2], plan=label, stage=key,
                                  first_lost=int((before & ~mask).sum()),
                                  first_tail_lost=int((before & ~mask & tail).sum()),
                                  **metrics(delta, mask)))

            for key, keep in zip(STATIONS, masks, strict=True):
                record(key, keep, previous)
                previous = keep
            alternatives = {"uncut": np.ones_like(tail),
                            "qe02_only": np.all(abs(path[3:5, 0]) <= HALF, axis=0),
                            "through_qe03": masks[-2],
                            "no_vertical": acceptance(radial, path, vertical=np.inf)[-1],
                            "vertical10": acceptance(radial, path, vertical=.010)[-1],
                            "round_beny": masks[-1] & (np.hypot(*path[0]) <= RADIUS)}
            for width in WIDTHS:
                alternatives[f"width_{width}"] = acceptance(radial, path, half=width*.001)[-1]
            for key, keep in alternatives.items():
                record(key, keep, np.ones_like(keep))
            if label in cals:
                spectra[label] = variants(path, masks, delta, cals[label], seed, alternatives)
    prior.env.write_table(root/f"transmission_{seed}.csv", stats)
    stitch.fit_spectra(task, root, spectra)


def summarize(root, seeds):
    from collections import defaultdict
    groups = defaultdict(list)
    limits = []
    for seed in seeds:
        with (root/f"transmission_{seed}.csv").open() as stream:
            for row in csv.DictReader(stream):
                groups[row["split"], row["plan"], row["stage"]].append(row)
        with np.load(root/f"input_{seed}.npz") as data:
            x, xp = data["bend"][:2]
            delta = data["delta"]
            tail = delta < TAIL
            deep = delta < -.02
            incoming = (data["radial"] <= RADIUS) & (abs(x) <= HALF)
            drift = incoming & (abs(x+DRIFT_M*xp) <= HALF)
            limits.append(dict(seed=seed, max_radius_mm=1000*max(data["radial"]),
                               tail_min_x_mm=1000*min(x[tail]), tail_min_xp_mrad=1000*min(xp[tail]),
                               deep=int(deep.sum()), deep_at_bend=int((deep & incoming).sum()),
                               deep_at_qe02=int((deep & drift).sum()), min_delta_pct=100*min(delta[drift])))
    summary = []
    for (split, plan, stage), group in groups.items():
        if len({r["seed"] for r in group}) != 48 or len(group) != 48:
            raise ValueError("Expected 48 distinct beams per panel")
        result = dict(split=split, plan=plan, stage=stage)
        for key in ("transmission_pct", "tail_pct", "tail_moment_pct", "surviving_rms_pct"):
            result[key] = np.median([float(r[key]) for r in group])
        for key in ("first_lost", "first_tail_lost"):
            result[key] = sum(int(r[key]) for r in group) if stage in STATIONS else None
        summary.append(result)
    prior.env.write_table(root/"transmission.csv", summary)
    prior.env.write_table(root/"limits.csv", limits)
    return summary


def replay(rows):
    """C3 without apertures and with QE02 faces alone must reproduce V3.16."""
    def key(r):
        return r["split"], r["strategy"]
    with (prev.ASSETS/"half_matching_c3.csv").open() as stream:
        archive = {(key(r), r["plan"]): r for r in csv.DictReader(stream)
                   if r["method"] == "clean" and r["plan"] in ("C3", "cut_25")}
    names = {"uncut": "C3", "qe02_only": "cut_25"}
    fields = ("confirmed", "false_pass", "false_fail", "review", "invalid_fit", "rms_bias_pct", "error_p90")
    for r in rows:
        if r["plan"] == "C3" and r["method"] in names:
            old = archive.pop((key(r), names[r["method"]]))
            np.testing.assert_allclose([r[k] for k in fields], [float(old[k]) for k in fields], atol=1.e-9, rtol=0.)
    if archive:
        raise ValueError("Incomplete C3 replay")


def report(root):
    rows, seeds = stitch.comparisons(root)
    replay(rows)
    summary = summarize(root, seeds)
    for row in rows:
        for field in ("overlap_weak", "overlap_median", "missing"):
            row.pop(field)
    prior.env.write_table(root/"comparison.csv", rows)
    meta = dict(grid=prev.two.read(root/"design.json")["grid"], search=prev.two.read(root/"search.json"),
                settings=prev.two.read(root/"settings.json"), radius_m=RADIUS, horizontal_half_m=HALF,
                vertical_assumption_m=RADIUS, tail=TAIL, stations=STATIONS, model=prev.BASE["model"],
                drift_m=DRIFT_M, deep_tail=-.02, width_sweep_mm=sorted((*WIDTHS, 25)),
                reference=prev.two.study.digest(prev.ASSETS/"half_matching_c3.csv"))
    prev.two.fb.save(root/"report.json", meta)
    return rows, summary


def run(output, source, parents, jobs):
    output.mkdir(parents=True, exist_ok=True)
    root = Path(tempfile.mkdtemp(prefix="half_v317_", dir=output.resolve()))
    print("Output", root, flush=True)
    with ProcessPoolExecutor(max_workers=jobs) as pool:
        if parents is None:
            if source is not None and (source/"stages").is_dir():
                parents = source
            else:
                parents = root
                stitch.study.prepare(root, pool)
        tasks = order.tasks(parents, source or root)
        if source is None:
            list(pool.map(order.simulate, tasks))
        list(pool.map(partial(upstream, root=root), tasks))
        settings, cals = optimize(tasks, root)
        list(pool.map(partial(downstream, root=root, settings=settings), tasks))
        list(pool.map(partial(evaluate, root=root, cals=cals), tasks))
    plot(root, *report(root))
    return root


def plot(root, rows, summary):
    from matplotlib.figure import Figure
    fig = Figure(figsize=(12, 7.6), layout="constrained")
    (counts, moment), (bias, votes) = fig.subplots(2, 2)
    stats = {(r["plan"], r["stage"]): r for r in summary if r["split"] == "combined"}
    results = {(r["plan"], r["method"]): r for r in rows if r["split"] == "combined"
               and r["strategy"] == "interleaved" and r["repeat"] == 0}
    labels = ("Bend in", "Bend out", "Q1 in", "Q1 out", "Q2 in", "Q2 out", "Q3 in", "Q3 out", "ENY")
    widths = sorted((*WIDTHS, 25))
    blue, orange, green = "#285d9c", "#c26222", "#008378"
    for ax, title in zip((counts, moment, bias, votes), (
            "A   Low-energy tail particles", "B   Low-energy tail second moment",
            "C   Reconstructed RMS spread", "D   Correctly confirmed QT06 settings")):
        ax.set_title(title, loc="left", weight="bold", pad=12)
        ax.grid(axis="y", alpha=.25)
        ax.set_axisbelow(True)
        ax.spines[["top", "right"]].set_visible(False)
    for plan, color, mark in (("C3", blue, "o"), ("H", orange, "s"), ("A", green, "^")):
        for ax, key in ((counts, "tail_pct"), (moment, "tail_moment_pct")):
            ax.plot(labels, [stats[plan, n][key] for n in STATIONS], marker=mark, label=plan, color=color)
        values = [results[plan, "clean" if w == 25 else f"width_{w}"]["rms_bias_pct"] for w in widths]
        bias.plot(widths, values, marker=mark, label=plan, color=color)
    for ax in (counts, moment):
        ax.set(ylabel="Median retained at ±25 mm (%)", ylim=(-3, 104))
        ax.tick_params(axis="x", labelrotation=30, labelsize=9)
        ax.legend(frameon=False)
    bias.axvline(25, color="#555555", ls="--", lw=1)
    bias.set(xlabel="Assumed horizontal half-width (mm)", ylabel="Median bias (%)", xticks=widths)
    bias.legend(frameon=False, loc="lower right")
    plans = ("C3", "N", "H", "A", "B", "D")
    for shift, method, color, name in ((-.25, "clean", blue, "Camera, ±25 mm"),
                                       (0., "survivors", green, "Survivor momenta, ±25 mm"),
                                       (.25, "uncut", "#abb6c6", "Camera, masks off")):
        votes.bar(np.arange(len(plans))+shift, [results[p, method]["confirmed"] for p in plans],
                  width=.24, color=color, label=name)
    votes.set(xticks=range(len(plans)), xticklabels=plans, ylabel="Confirmed out of 99", ylim=(0, 40))
    votes.legend(frameon=False, ncol=2, fontsize=9, loc="upper center")
    fig.suptitle("HALF   /   Spectrometer acceptance     ·     Combined test, interleaved scan", weight="bold", size=15)
    fig.savefig(root/"comparison.png", dpi=145)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=Path(tempfile.gettempdir()))
    parser.add_argument("--source", type=Path, help="Reuse V3.12 scan records")
    parser.add_argument("--parents", type=Path, help="Reuse V3.11 upstream inputs")
    parser.add_argument("--jobs", type=int, default=4)
    args = parser.parse_args()
    run(args.output, args.source, args.parents, args.jobs)
