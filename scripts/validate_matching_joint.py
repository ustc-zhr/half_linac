#!/usr/bin/env python3
"""V3.23. Compare QT06, SEP1 and joint matching with six bounded quadrupoles."""
import argparse
from concurrent.futures import ProcessPoolExecutor
from functools import partial
from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace

import numpy as np
from scipy.optimize import minimize

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from scripts import validate_matching_aperture as aperture

d = aperture.prior
env, two = d.source.env, d.two
QT = env.QT
MAIN = "r16.5"
TARGETS = ("QT06", d.END)
STRATEGIES = ("qt", "sep", "joint")
STEP = .004
ROUNDS = 4
PEAK_FACTOR = 1.05
REPLAYS = ("r14", "r20", "native")


def prepare(root, parents):
    main = d.chain.isolated_model(root, line_name="ALL_MAIN")
    start = main.names.index(QT[0])
    names = main.names[start:]
    optics = main.backend.get_optics_profile(main.names[0], main.names[-1], seq="ent2exit", twiss_only=True)
    design = optics[start:]
    if [row["element_name"] for row in design[1:]] != names or names[-1] != d.END:
        raise ValueError("Unexpected route")
    fields = ("element_name", "s_m", "beta_x_m", "alpha_x", "beta_y_m", "alpha_y")
    original = [float(main.elements[n]["K1"]) for n in QT]
    np.testing.assert_array_equal(original, env.strengths(two.read(env.REF)["original_k1"], QT))
    meta = dict(model=main.fingerprint, original=original, groups={},
                design=[{k: row[k] for k in fields} for row in design])
    for group in d.GROUPS:
        path = d.source.group_source(parents, parents/"stages", group)/d.study.PARENT/"linear"
        old = two.read(path/"tracking.json")
        recipe = d.source.inputs(group)[d.study.PARENT]
        for name in d.source.study.NAMES:
            if float(old["lattice"][name]["K1"]) != float(recipe[name]):
                raise ValueError("Unexpected upstream recipe")
        cen = d.chain.columns(path/"tracking.cen", ("ElementName", "Particles", "pCentral", "Charge"))
        i = cen["ElementName"].index("CHECK_QT01")
        beam = d.v2.load_beam(path/"QT01.out")
        if beam.shape[1] != cen["Particles"][i] or cen["ElementName"][i+1] != QT[0]:
            raise ValueError("Wrong QT01 entrance")
        state = d.v2.restart(old, QT[0], cen["pCentral"][i], cen["Charge"][i])
        if state["usedline"][1:state["usedline"].index("QT06")+1] != names[:names.index("QT06")+1]:
            raise ValueError("Inconsistent QT route")
        state["usedline"] = ["C", *names]
        state["lattice"] = {**main.elements, "C": state["lattice"]["C"]}
        for name in names:
            el = state["lattice"][name]
            if el["TYPE"] == "WATCH":
                state["lattice"][name] = dict(el, DISABLE="1")
        two.fb.save(root/f"{group}.json", state)
        np.save(root/f"{group}.npy", beam)
        meta["groups"][group] = dict(seed=[float(recipe[n]) for n in QT], particles=beam.shape[1],
                                    charge=cen["Charge"][i], pc=cen["pCentral"][i],
                                    sha256=two.study.digest(path/"QT01.out"))
        np.save(root/f"ref_{group}.npy", np.load(path/"covariance.npy")[cen["ElementName"].index("QT06")])
    two.fb.save(root/"inputs.json", meta)


def install(state, mode):
    """Keep QT01 to QT06 unchanged in length. Apply V3.22 apertures from QT06 exit."""
    names = state["usedline"]
    if mode == "native":
        return list(range(len(names))), {}
    i = names.index("QT06")
    section = dict(lattice=state["lattice"], usedline=names[i:])
    original, stops = aperture.insert_stops(section, mode)
    state["usedline"] = names[:i]+section["usedline"]
    return list(range(i))+[i+j for j in original], {i+k: i+v for k, v in stops.items()}


def bounds(meta):
    return env.window(np.array(meta["original"]), 1.)


def track(job, root, *, beam=None):
    group, mode, label, k = job
    meta = two.read(root/"inputs.json")
    lo, hi = bounds(meta)
    if not np.all((lo <= k) & (k <= hi)):
        raise ValueError("K1 outside fixed window")
    state = two.read(root/f"{group}.json")
    for n, value in zip(QT, k, strict=True):
        state["lattice"][n]["K1"] = str(float(value))
    ids, stops = install(state, mode)
    if beam is None:
        beam = np.load(root/f"{group}.npy")
    with tempfile.TemporaryDirectory(dir=root) as tmp:
        folder = Path(tmp)
        model = d.chain.isolated_model(folder, line_name="ALL_MAIN")
        model.assert_unchanged(meta["model"])
        line = SimpleNamespace(backend=model.backend, names=state["usedline"])
        d.v2.write_beam(folder/"beam.sdds", beam)
        cen, sig = d.v2.tracking.run_particle_tracking(line, state, folder, lambda: False)
        orbit = d.chain.columns(folder/"tracking.cen", ("Cx", "Cy", "Charge"))
    counts = np.array(cen["Particles"][1:], dtype=int)
    if counts[0] != beam.shape[1] or np.any(np.diff(counts) > 0) or counts[-1] <= 2:
        raise ValueError("Invalid transmission history")
    lost = np.zeros(len(ids), dtype=int)
    for i in np.flatnonzero(np.diff(counts))+1:
        if i not in stops:
            raise ValueError("Unexpected loss at "+line.names[i])
        lost[stops[i]] += counts[i-1]-counts[i]
    design = meta["design"]
    s = np.array([r["s_m"] for r in design])
    np.testing.assert_allclose(np.array(cen["s"][1:])[ids], s-s[0], atol=1.e-9, rtol=0)
    np.testing.assert_allclose(sig[1, :4, :4], np.cov(beam[:4], bias=True), atol=1.e-18, rtol=1.e-9)
    np.testing.assert_allclose(orbit["Charge"][1], meta["groups"][group]["charge"], rtol=1.e-10, atol=0)
    sigma = sig[1:][ids]
    if label == "seed":
        j = line.names.index("QT06")
        np.testing.assert_allclose(sigma[j, :4, :4], np.load(root/f"ref_{group}.npy")[:4, :4],
                                   atol=1.e-18, rtol=1.e-8)
    key = f"{group}_{mode}_{label}"
    np.savez(root/f"{key}.npz", sig=sigma, pc=np.array(cen["pCentral"][1:])[ids], lost=lost, k=k,
             orbit=np.array([orbit["Cx"][1:], orbit["Cy"][1:]])[:, ids])
    print(key, int(lost.sum()), flush=True)


def probes(group, seed):
    yield group, MAIN, "seed", seed
    for i, direction in enumerate(np.eye(len(QT))):
        for sign in (-1, 1):
            yield group, MAIN, f"p{i}_{sign}", seed+sign*STEP*direction


def residual(cov, target):
    """Two signed components per plane, with squared norm equal to Bmag - 1."""
    result = []
    for p, j in d.PLANES:
        a = d.normalizer(target[f"beta_{p}_m"], target[f"alpha_{p}"])
        block = cov[j:j+2, j:j+2]
        inv = np.linalg.inv(a)
        c = inv@block@inv.T/np.sqrt(np.linalg.det(block))
        result.extend(np.array([.5*(c[0, 0]-c[1, 1]), c[0, 1]])/np.sqrt(1+.5*np.trace(c)))
    return np.array(result)


def index(meta, name):
    return next(i for i, row in enumerate(meta["design"]) if row["element_name"] == name)


def evaluate(root, meta, group, label, mode=MAIN):
    with np.load(root/f"{group}_{mode}_{label}.npz") as z:
        sig, lost, orbit, pc, k = (z[key] for key in ("sig", "lost", "orbit", "pc", "k"))
    indices = [index(meta, name) for name in TARGETS]
    error = np.hstack([residual(sig[i], meta["design"][i]) for i in indices])
    bmag = 1+(error.reshape(4, 2)**2).sum(axis=1)
    m = d.moments(sig, pc)
    env_mm = np.abs(orbit)*1.e3+3*np.array([m["rms_x_mm"], m["rms_y_mm"]])
    if not np.isfinite(error).all() or not np.isfinite(env_mm).all():
        raise ValueError("Invalid tracked moments")
    return dict(label=label, k=k, error=error, bmag=bmag, peak=env_mm.max(axis=1),
                lost=int(lost.sum()), env=env_mm, moments=m, losses=lost)


def response(root, meta, group):
    base = evaluate(root, meta, group, "seed")
    probes_data = [evaluate(root, meta, group, job[2])
                   for job in list(probes(group, base["k"]))[1:]]
    jac = np.array([r["error"] for r in probes_data]).reshape(6, 2, 8)
    return base, ((jac[:, 1]-jac[:, 0])/(2*STEP)).T


def merit(error, strategy):
    """Value and gradient of the squared mismatch cost in residual coordinates."""
    u = error.reshape(4, 2)
    excess = np.sum(u**2, axis=1)
    if strategy == "qt":
        weights = np.array([1., 1., 0., 0.])
    elif strategy == "sep":
        weights = np.array([0., 0., 1., 1.])
    elif strategy == "joint":
        weights = (excess/max(np.linalg.norm(excess, ord=4), 1.e-30))**3
    else:
        raise ValueError(strategy)
    return weights@excess, (2*weights[:, None]*u).ravel()


def propose(meta, start, jac, strategy):
    lo, hi = bounds(meta)
    lo = np.maximum(lo-start["k"], -.06)
    hi = np.minimum(hi-start["k"], .06)

    def cost(step):
        value, grad = merit(start["error"]+jac@step, strategy)
        return value+.35**2*(step@step), jac.T@grad+2*.35**2*step

    fit = minimize(cost, np.zeros(len(QT)), method="L-BFGS-B", jac=True, bounds=list(zip(lo, hi)),
                   options={"ftol": 1.e-13, "gtol": 1.e-9})
    if not fit.success:
        raise ValueError("Local K1 fit failed")
    return start["k"]+fit.x


def correct(jac, before, after):
    """Secant update in the direction tested by the full tracking run."""
    step = after["k"]-before["k"]
    if step@step < 1.e-14:
        return jac
    return jac+np.outer(after["error"]-before["error"]-jac@step, step)/(step@step)


def corrections(root, meta, group, iteration):
    seed, response0 = response(root, meta, group)
    for strategy in STRATEGIES:
        start, jac = seed, response0
        for j in range(iteration):
            new = evaluate(root, meta, group, f"{strategy}{j}")
            jac = correct(jac, start, new)
            start = new
        yield group, MAIN, f"{strategy}{iteration}", propose(meta, start, jac, strategy)


def admissible(trial, reference):
    return trial["lost"] <= reference["lost"] and np.all(trial["peak"] <= PEAK_FACTOR*reference["peak"])


def candidates(root, meta, group):
    return [evaluate(root, meta, group, label) for label in
            ["seed", *(f"{s}{i}" for i in range(ROUNDS) for s in STRATEGIES)]]


def select(trials):
    """Rank only fully tracked candidates. Use QT-only as the common envelope and loss reference."""
    qt = min(trials, key=lambda r: max(r["bmag"][:2]))
    sep = min(trials, key=lambda r: max(r["bmag"][2:]))
    feasible = [r for r in trials if admissible(r, qt)]
    joint = min(feasible, key=lambda r: max(r["bmag"]))
    return dict(qt=qt, sep=sep, joint=joint)


def interpolations(root, meta, group):
    results = select(candidates(root, meta, group))
    qt, joint = results["qt"], results["joint"]
    for fraction in (.6, .75, .8, .9):
        k = qt["k"]+fraction*(joint["k"]-qt["k"])
        yield group, MAIN, f"mix{round(100*fraction)}", k


def solutions(root, meta, group):
    trials = candidates(root, meta, group)
    trials.extend(evaluate(root, meta, group, j[2]) for j in interpolations(root, meta, group))
    results = select(trials)
    cap = [r for r in trials if admissible(r, results["qt"]) and max(r["bmag"][:2]) <= env.LIMIT]
    if cap:
        results["qt_cap"] = min(cap, key=lambda r: max(r["bmag"][2:]))
    return trials, results


def replays(root, meta, group):
    _, picks = solutions(root, meta, group)
    for mode in REPLAYS:
        for strategy, trial in picks.items():
            yield group, mode, strategy, trial["k"]


def summary(meta, group, mode, name, trial, baseline):
    m = trial["moments"]
    i = index(meta, "QT06")
    screens = [index(meta, n) for n in d.SCREENS]
    n = meta["groups"][group]["particles"]
    row = dict(group=group, mode=mode, strategy=name, trial=trial["label"],
               **dict(zip(QT, trial["k"])), particles=n, lost=trial["lost"],
               transmission_pct=100*(1-trial["lost"]/n), lost_difference=trial["lost"]-baseline["lost"],
               envelope_and_loss_ok=bool(admissible(trial, baseline)), worst_bmag=max(trial["bmag"]))
    for j, (p, _) in enumerate(d.PLANES):
        rms = f"rms_{p}_mm"
        shift = 100*(m[rms][screens]/baseline["moments"][rms][screens]-1)
        peak = trial["peak"][j]
        row.update({f"qt_bmag_{p}": trial["bmag"][j], f"sep_bmag_{p}": trial["bmag"][j+2],
                    f"peak_{p}_mm": peak, f"peak_{p}_pct": 100*(peak/baseline["peak"][j]-1),
                    f"qt_peak_{p}_mm": max(trial["env"][j, :i+1]),
                    f"sep_emit_{p}_um": m[f"emit_{p}_um"][-1],
                    f"worst_screen_{p}": d.SCREENS[np.argmax(abs(shift))],
                    f"screen_{p}_pct": max(abs(shift))})
    return row


def profile(meta, group, strategy, trial):
    rows = []
    design = meta["design"]
    n = meta["groups"][group]["particles"]
    for i, target in enumerate(design):
        cut = int(trial["losses"][i])
        rows.append(dict(group=group, strategy=strategy,
                         station=target["element_name"] if i else "QT01_in",
                         s_m=target["s_m"]-design[0]["s_m"], particles=n, lost_after=cut,
                         envelope_x_mm=trial["env"][0, i], envelope_y_mm=trial["env"][1, i],
                         **{k: v[i] for k, v in trial["moments"].items()}))
        n -= cut
    return rows


def report(root):
    meta = two.read(root/"inputs.json")
    overview, history, profiles, crosscheck = [], [], [], []
    for group in d.GROUPS:
        trials, picks = solutions(root, meta, group)
        for r in trials:
            history.append(summary(meta, group, MAIN, "candidate", r, picks["qt"]))
        for strategy, r in picks.items():
            overview.append(summary(meta, group, MAIN, strategy, r, picks["qt"]))
            profiles.extend(profile(meta, group, strategy, r))
            full = two.read(root/f"full_{group}_{strategy}.json")
            if full["QT06_count"] != meta["groups"][group]["particles"] or full["lost"] != r["lost"]:
                raise ValueError("Transmission differs after QT01 restart")
            values = [full[f"{n}_bmag_{p}"] for n in TARGETS for p, _ in d.PLANES]
            np.testing.assert_allclose(values, r["bmag"], rtol=0, atol=1.e-6)
            full["max_abs_restart_error"] = max(abs(r["bmag"]-values))
            crosscheck.append(full)
        for mode in REPLAYS:
            checks = {s: evaluate(root, meta, group, s, mode) for s in picks}
            for strategy, r in checks.items():
                ref = picks[strategy]
                np.testing.assert_array_equal(r["k"], ref["k"])
                np.testing.assert_allclose(r["bmag"][:2], ref["bmag"][:2], rtol=1.e-10)
                r["label"] = ref["label"]
                overview.append(summary(meta, group, mode, strategy, r, checks["qt"]))
    for name, rows in (("summary", overview), ("history", history), ("profiles", profiles),
                       ("full", crosscheck)):
        env.write_table(root/f"{name}.csv", rows)
    two.fb.save(root/"report.json", dict(model=meta["model"], groups=meta["groups"], original=meta["original"],
                                         steps=ROUNDS, probe=STEP, peak_factor=PEAK_FACTOR,
                                         targets={n: meta["design"][index(meta, n)] for n in TARGETS},
                                         selected=[r for r in overview if r["mode"] == MAIN]))
    return overview, profiles


def run(output, parents, workers):
    output.mkdir(parents=True, exist_ok=True)
    root = Path(tempfile.mkdtemp(dir=output.resolve(), prefix="half_v323_"))
    print("Output", root, flush=True)
    with ProcessPoolExecutor(max_workers=workers) as pool:
        if parents is None:
            parents = root
            d.study.prepare(root, pool)
        prepare(root, parents)
        meta = two.read(root/"inputs.json")

        def batch(tasks):
            list(pool.map(partial(track, root=root), tasks))

        batch(job for g, data in meta["groups"].items() for job in probes(g, np.array(data["seed"])))
        for i in range(ROUNDS):
            batch(job for g in d.GROUPS for job in corrections(root, meta, g, i))
        for phase in (interpolations, replays):
            batch(job for g in d.GROUPS for job in phase(root, meta, g))
        checks = [(g, name, r["k"]) for g in d.GROUPS for name, r in solutions(root, meta, g)[1].items()]
        list(pool.map(partial(full_line, root=root, parents=parents), checks))
    plot(root, *report(root))
    return root


def full_line(job, root, parents):
    """Cross-check selected settings from the injector, without a QT01 restart."""
    group, strategy, k = job
    path = d.source.group_source(parents, parents/"stages", group)/d.study.PARENT/"linear"
    state = two.read(path/"tracking.json")
    segment = two.read(root/f"{group}.json")
    meta = two.read(root/"inputs.json")
    line = state["usedline"]
    line = line[:line.index("QT06")+1]
    for name in segment["usedline"][segment["usedline"].index("QT06")+1:]:
        state["lattice"][name] = segment["lattice"][name]
        line.append(name)
    state["usedline"] = line
    for n, value in zip(QT, k, strict=True):
        state["lattice"][n]["K1"] = str(float(value))
    with tempfile.TemporaryDirectory(dir=root) as tmp:
        folder = Path(tmp)
        model = d.chain.isolated_model(folder, line_name="ALL_MAIN")
        model.assert_unchanged(meta["model"])
        if [n for n in line if not n.startswith("CHECK_")] != model.names:
            raise ValueError("Full injector route differs from ALL_MAIN")
        install(state, MAIN)
        section = SimpleNamespace(backend=model.backend, names=state["usedline"])
        cen, sig = d.v2.tracking.run_particle_tracking(section, state, folder, lambda: False)
        np.testing.assert_array_equal(d.v2.load_beam(folder/"QT01.out"), np.load(root/f"{group}.npy"))
    result = dict(group=group, strategy=strategy)
    for n in TARGETS:
        i = cen["ElementName"].index(n)
        e = residual(sig[i], meta["design"][index(meta, n)])
        for j, p in enumerate(("x", "y")):
            result[f"{n}_bmag_{p}"] = 1+np.sum(e.reshape(2, 2)[j]**2)
        result[n+"_count"] = int(cen["Particles"][i])
    result["lost"] = result["QT06_count"]-result["WSEP1_count"]
    two.fb.save(root/f"full_{group}_{strategy}.json", result)
    print("full", group, strategy, result["lost"], flush=True)


def plot(root, overview, profiles):
    from matplotlib.figure import Figure
    from matplotlib.ticker import FormatStrFormatter

    fig = Figure(figsize=(12, 8), layout="constrained")
    (trade, widths), (profile_ax, replay) = fig.subplots(2, 2)
    styles = (("qt", "QT06 only", "#3168ae"), ("sep", "SEP1 only", "#bd5520"),
              ("joint", "Joint", "#00806c"), ("qt_cap", "Joint, QT06 ≤ 1.01", "#844d99"))
    for ax in (trade, widths, profile_ax, replay):
        ax.spines[["top", "right"]].set_visible(False)
        ax.set_axisbelow(True)
        ax.grid(axis="y", color="#e1e8ed")
    trade.axhspan(1., 1.02, color="#e8f6f2", zorder=-1)
    trade.axvline(1.01, ls=":", color="#64748b")
    widths.axhline(10, ls="--", lw=1, color="#a53441")
    x = np.arange(len(d.GROUPS))
    modes = ("r14", MAIN, "r20")
    for j, (strategy, label, color) in enumerate(styles):
        rows = [r for r in overview if r["strategy"] == strategy and r["mode"] == MAIN]
        if not rows:
            continue
        q = [max(r["qt_bmag_x"], r["qt_bmag_y"]) for r in rows]
        s = [max(r["sep_bmag_x"], r["sep_bmag_y"]) for r in rows]
        trade.scatter(q, s, s=55, color=color, edgecolors="white", linewidth=.6, label=label)
        widths.bar([d.GROUPS.index(r["group"])+.19*(j-1.5) for r in rows],
                   [max(r["screen_x_pct"], r["screen_y_pct"]) for r in rows], .18, color=color)
        points = [r for r in profiles if r["group"] == "D" and r["strategy"] == strategy]
        profile_ax.plot([r["s_m"] for r in points], [r["envelope_x_mm"] for r in points],
                        lw=1.6, color=color, label=label)
        for i, mode in enumerate(modes):
            values = [r["worst_bmag"] for r in overview if r["strategy"] == strategy and r["mode"] == mode]
            if values:
                replay.scatter([i+.19*(j-1.5)]*len(values), values, color=color, s=38, linewidth=.5,
                               edgecolors="white")
    trade.set(title="A    Two exits   /   16.5 mm, three input beams", xlabel="QT06   max Bmag (x, y)",
              ylabel="SEP1   max Bmag (x, y)", xlim=(.997, 1.08), ylim=(.997, 1.065))
    trade.xaxis.set_major_formatter(FormatStrFormatter("%.2f"))
    trade.yaxis.set_major_formatter(FormatStrFormatter("%.2f"))
    trade.legend(loc="upper right", frameon=False, fontsize=9)
    widths.set(title="B    Five screens   /   16.5 mm", ylabel="Max |ΔRMS| vs QT06 only (%)",
               xticks=x, xticklabels=d.GROUPS, ylim=(0, 23))
    profile_ax.set(title="C    Horizontal envelope   /   16.5 mm, D", xlabel="From QT01 entrance (m)",
                   ylabel="|Centroid| + 3σx (mm)", xlim=(0, 157), ylim=(0, 12))
    profile_ax.legend(frameon=False, ncol=2, loc="upper center", fontsize=9)
    replay.axhline(1.02, color="#64748b", ls=":", lw=1)
    replay.set(title="D    Same K₁ at different radii   /   three input beams", ylabel="Worst Bmag across both exits",
               xticks=range(3), xticklabels=["14 mm", "16.5 mm", "20 mm"], xlim=(-.55, 2.55))
    replay.yaxis.set_major_formatter(FormatStrFormatter("%.2f"))
    fig.suptitle("HALF   /   QT01–QT06 matching     ·     Tracking to SEP1", weight="bold", size=15)
    fig.savefig(root/"comparison.png", dpi=140)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=Path(tempfile.gettempdir()))
    parser.add_argument("--parents", type=Path, help="Reuse the V3.11 upstream tracking directory")
    parser.add_argument("--jobs", type=int, default=4)
    args = parser.parse_args()
    run(args.output, args.parents, args.jobs)
