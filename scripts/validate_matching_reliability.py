#!/usr/bin/env python3
"""V3.8: paired offline two-stage tests with Quad-Scan and particle feedback."""
import argparse
from concurrent.futures import ProcessPoolExecutor
import csv
from pathlib import Path
import shutil
import sys
import tempfile

import numpy as np
from scipy.optimize import least_squares

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from scripts import validate_matching_envelope as env

two = env.two
v2, chain = two.v2, two.v2.chain
GROUPS = (env.QL, env.QT)
NAMES = env.QL+env.QT
SCANS = (("QL09", "PRF03"), ("QT02", "PRF07"))
BEAMS = ("nominal", "half1", "half2", "wide_x", "wide_y")
RECIPES = ("D", "T29-0", "T29-1", "T29-4")
SEED = 3801
ERROR = .002


def variants(beam):
    """Retain complete 6D tuples on splitting. Preserve centroids and area on squeezing."""
    yield "nominal", beam
    order = np.random.default_rng(SEED).permutation(beam.shape[1])
    for i, ids in enumerate(np.array_split(order, 2)):
        yield BEAMS[1+i], beam[:, np.sort(ids)]
    for name, factor in (("wide_x", 1.05), ("wide_y", 1/1.05)):
        result = beam.copy()
        for i, scale in enumerate((factor, 1/factor, 1/factor, factor)):
            center = beam[i].mean()
            result[i] = center+(beam[i]-center)*scale
        yield name, result


def freeze_variant(task):
    source, root, name, beam = task
    path = root/name
    path.mkdir()
    state = two.read(source/"check.json")
    if name == "nominal":
        shutil.copyfile(source/"input.sdds", path/"input.sdds")
    else:
        v2.write_beam(path/"input.sdds", beam)
    shutil.copyfile(source/"workflow.json", path/"workflow.json")
    shutil.copyfile(source/"vm.json", path/"vm.json")
    model = chain.isolated_model(path, line_name="ALL_ESA")
    v2.tracking._run(model, state, path, "check", lambda: False, track=True)
    count = v2.load_beam(path/"QL07.out").shape[1]
    return dict(beam=name, injected=beam.shape[1], entering=count, inputs=two.fb.fingerprints(path))


def recipes():
    with env.REF.with_name("half_matching_envelope.csv").open() as stream:
        data = {r["id"]: {n: float(r[n]) for n in NAMES} for r in csv.DictReader(stream)
                if r["id"] in RECIPES}
    return {name: data[name] for name in RECIPES}


def scenarios():
    rng = np.random.default_rng(SEED+1)
    for i, beam in enumerate(BEAMS):
        bias = rng.uniform(-ERROR, ERROR, len(NAMES))
        for tag, values in (("clean", np.zeros(len(NAMES))), ("joint", bias)):
            yield dict(name=f"{beam}_{tag}", beam=beam, offset=dict(zip(NAMES, map(float, values))),
                       seed=SEED+10+i)


def actual(settings, case):
    return {n: k+case["offset"][n] for n, k in settings.items()}


def fixed(task):
    root, design, name, settings, case = task
    result = env.evaluate((root/case["beam"], root, design, actual(settings, case), name))
    result["scenario"] = case["name"]
    return result


def freeze(pool, source, root, design):
    cases = list(scenarios())
    beam = v2.load_beam(source/"input.sdds")
    inputs = list(pool.map(freeze_variant, [(source, root, n, b) for n, b in variants(beam)]))
    np.testing.assert_array_equal(v2.load_beam(source/"QL07.out"), v2.load_beam(root/"nominal"/"QL07.out"))
    two.fb.save(root/"sources.json", dict(inputs=inputs, cases=cases))
    tasks = [(root, design, n, k, c) for c in cases for n, k in recipes().items()]
    rows = list(pool.map(fixed, tasks))
    two.fb.save(root/"fixed.json", rows)
    return rows


def update(stage, state, ref, entrance, current, error=None):
    """Bounded, damped correction using nominal commanded K1 only."""
    names = GROUPS[stage]
    geometry = env.geometry(state, names)
    target = ref["groups"]["D"]["stations"][names[-1]]
    seed = env.strengths(current, names)
    original = env.strengths(ref["original_k1"], names)
    lo, hi = env.window(original, 2. if stage == 0 else 1.)

    def optics(k):
        return env.predict(k, geometry, entrance, target)

    if error is None:
        # Same linear initialization for every feedback comparison.
        seed = env.strengths(ref["stages"][("first", "second")[stage]]["trials"][0]["k1"], names)
        goal = np.zeros(4)
    else:
        goal = optics(seed)-.8*error
        lo, hi = np.maximum(lo, seed-.2), np.minimum(hi, seed+.2)
    fit = least_squares(lambda k: np.r_[optics(k)-goal, .025*(k-seed)], seed, bounds=(lo, hi))
    if not fit.success or not np.isfinite(fit.x).all():
        raise ValueError("Linear optics fit failed")
    return {**current, **dict(zip(names, map(float, fit.x)))}


def track(root, folder, case, design, settings):
    values = actual(settings, case)
    two.track(root/case["beam"], folder, None, values)
    rows = two.profile(folder.parent, folder.name, design)
    result = two.summarize(rows)
    result.update(k1=values, commands=settings, name=folder.name)
    return result


def paired_qt(before, after):
    np.testing.assert_array_equal(v2.load_beam(before/"QT01.out"), v2.load_beam(after/"QT01.out"))


def linear(task):
    root, design, ref, case = task
    base = root/case["beam"]
    state = two.read(base/"check.json")
    directory = root/case["name"]
    directory.mkdir()
    shutil.copyfile(base/"workflow.json", directory/"workflow.json")
    beam = v2.load_beam(base/"QL07.out")
    entrance = plane_data([chain.moments(beam[j:j+2]) for _, j in chain.PLANES])
    ql = update(0, state, ref, entrance, ref["original_k1"])
    with tempfile.TemporaryDirectory(dir=directory) as temp:
        bridge = Path(temp)/"bridge"
        mid = track(root, bridge, case, design, ql)
        settings = update(1, state, ref, mid["stations"]["QT01_in"], ql)
        result = track(root, directory/"linear", case, design, settings)
        paired_qt(bridge, directory/"linear")
    two.fb.save(directory/"linear.json", result)
    for stage in range(2):
        widths(directory/"linear", stage, case, settings)
    print(case["name"], "linear", env.score(result, ref)["M"], flush=True)


def plane_data(twiss):
    return {p+"_"+field: float(getattr(t, field)) for p, t in zip(env.PLANES, twiss, strict=True)
            for field in ("beta", "alpha")}


def correction(folder, stage, method, case, ref, result, seed):
    state = two.read(folder/"tracking.json")
    names = GROUPS[stage]
    if method == "oracle":
        entrance = result["stations"][names[0]+"_in"]
        error = env.residual(result["stations"][names[-1]])
        info = dict(valid=True, predicted=env.bmag(error).tolist())
    else:
        entrance, error, info = scan(folder, stage, method, case, ref, result, seed)
        if not info["valid"]:
            return result["commands"], info
    return update(stage, state, ref, entrance, result["commands"], error), info


def feedback(task):
    root, design, ref, case, method = task
    directory = root/case["name"]
    before = directory/"linear"
    current = two.read(directory/"linear.json")
    history = []
    with tempfile.TemporaryDirectory(dir=directory) as temp:
        shutil.copyfile(root/case["beam"]/"workflow.json", Path(temp)/"workflow.json")
        for step in range(1, 4):
            seed = case["seed"]+step*100
            ql, left = correction(before, 0, method, case, ref, current, seed)
            if left["valid"]:
                bridge = Path(temp)/f"ql{step}"
                mid = track(root, bridge, case, design, ql)
            else:
                bridge, mid = before, current
            qt, right = correction(bridge, 1, method, case, ref, mid, seed+1)
            if right["valid"]:
                before = Path(temp)/f"qt{step}"
                current = track(root, before, case, design, qt)
                paired_qt(bridge, before)
            else:
                before, current = bridge, mid
            history.append(dict(step=step, ql=left, qt=right, result=current))
            print(case["name"], method, step, left["valid"], right["valid"],
                  round(env.score(current, ref)["M"], 6), flush=True)
            two.fb.save(directory/(method+".json"), history)
    return case["name"], method


def transport(state, first, last, strengths, plane):
    """Nominal thick-lens map between two entrances on a static scan/matching segment."""
    line = state["usedline"]
    matrix = np.eye(2)
    for n in line[line.index(first):line.index(last)]:
        e = state["lattice"][n]
        length = float(e.get("L", 0.))
        k = 0.
        if e["TYPE"] == "QUAD":
            k = strengths[n]*(1 if plane == "x" else -1)
        elif e["TYPE"] != "DRIF" and (length or float(e.get("KICK", 0))):
            raise ValueError("Not a static quad section: "+n)
        if not k:
            u, v = 1., length
        elif k > 0:
            w = np.sqrt(k)
            u, v = np.cos(w*length), np.sin(w*length)/w
        else:
            w = np.sqrt(-k)
            u, v = np.cosh(w*length), np.sinh(w*length)/w
        matrix = np.array([[u, v], [-k*v, u]]) @ matrix
    return matrix


def image_rms(path, geom):
    from functools import partial
    pitch = geom.pixel_width_mm
    x, y = (n*pitch/2 for n in geom.shape)
    raw = chain._load_watch_image_from_sdds(path, pixel_shape=geom.shape, pixel_width_mm=pitch)
    _, fit = chain.analyze_raw_beam_image(
        raw, pixel_shape=geom.shape, extent=(-x, x, -y, y), flip_y=geom.flip_y,
        analyzer=partial(chain.analyze_beam_image, method="RMS moments"))
    if not fit.valid:
        return [np.nan, np.nan], int(raw.sum())
    return [fit.sigx_mm*1e-3, fit.sigy_mm*1e-3], int(raw.sum())


def widths(folder, stage, case, commands):
    source, flag = SCANS[stage]
    state = two.read(folder/"tracking.json")
    state["control"]["matrix_output"] = {}
    cen = chain.columns(folder/"tracking.cen", ("ElementName", "pCentral", "Particles"))
    i = cen["ElementName"].index("CHECK_"+source)
    pc = float(cen["pCentral"][i])
    workflow = two.read(folder.parent/"workflow.json")
    preset, = [p for p in workflow["presets"] if (p["quad"], p["flag"]) == (source, flag)]
    grid = preset["scan"]["quadrupole"]
    if grid["mode"] != "absolute" or grid["unit"] != "1/m^2" or grid["steps"] != 15:
        raise ValueError("Expected an absolute scan")
    context = chain.load_app_context("emit_measure", machine_id="half", control_backend="vm")
    geom = chain.resolve_element_image_geometry(context, flag, "vm")
    data = []
    with tempfile.TemporaryDirectory(dir=folder) as temp:
        work = Path(temp)
        shutil.copyfile(folder/(source+".out"), work/(source+".out"))
        model = chain.isolated_model(work, line_name="ALL_ESA")
        for index, k in enumerate(np.linspace(grid["low"], grid["high"], grid["steps"])):
            point = work/str(index)
            chain.track_segment(model, state, point, source, [flag], k+case["offset"][source], pc)
            values = chain.columns(point/"point.sig", ("ElementName", "Sx", "Sy"))
            j = values["ElementName"].index(flag)
            particle = [values["Sx"][j], values["Sy"][j]]
            image, count = image_rms(point/(flag+".out"), geom)
            maps = [transport(state, source, flag, {**commands, source: k}, p)[0] for p in env.PLANES]
            if not any(case["offset"].values()):
                mat = chain.columns(point/"point.mat", chain.MATRIX)
                m = np.array([mat[n][j] for n in chain.MATRIX]).reshape(4, 4)
                np.testing.assert_allclose(maps, [m[0, :2], m[2, 2:]], atol=1e-10)
            data.append(dict(k=float(k), maps=np.array(maps).tolist(), particle=particle,
                             image=image, fraction=float(count/cen["Particles"][i])))
    if folder.name == "linear":
        two.fb.save(folder.parent/f"widths_{stage}.json", data)
    return data


def scan(folder, stage, method, case, ref, result, seed):
    names = GROUPS[stage]
    source, _ = SCANS[stage]
    state = two.read(folder/"tracking.json")
    commands = result["commands"]
    cache = folder.parent/f"widths_{stage}.json"
    data = two.read(cache) if folder.name == "linear" and cache.exists() else widths(folder, stage, case, commands)
    sizes = np.array([r["particle" if method == "particle" else "image"] for r in data])
    if method == "noise":
        sizes *= 1+np.random.default_rng(seed).normal(0, .001, sizes.shape)
    truth = v2.load_beam(folder/(source+".out"))
    fits = []
    info = dict(valid=True, min_fraction=min(r["fraction"] for r in data))
    for i, (p, j) in enumerate(chain.PLANES):
        window = slice(None)
        if method in ("subset", "noise"):
            window = scan_window(stage, i)
        fit = chain.reconstruct_beam_matrix([r["maps"][i] for r in data[window]], sizes[window, i])
        info[p] = dict(status=fit.status)
        if not fit.valid:
            info["valid"] = False
            continue
        actual_twiss = chain.moments(truth[j:j+2])
        measured = chain.Twiss(fit.beta_m, fit.alpha, fit.geometric_emittance_m_rad)
        info[p].update(bmag=chain.mismatch(measured, actual_twiss),
                       emit_ratio=measured.emittance/actual_twiss.emittance)
        prefix = transport(state, names[0], source, commands, p)
        fits.append(chain.propagate(measured, np.linalg.inv(prefix)))
    if not info["valid"]:
        return None, None, info
    entrance = plane_data(fits)
    error = env.predict(env.strengths(commands, names), env.geometry(state, names),
                        entrance, ref["groups"]["D"]["stations"][names[-1]])
    info.update(predicted=env.bmag(error).tolist(), entrance=entrance)
    return entrance, error, info


def scan_window(stage, plane):
    # Fixed indices on the two 15-point presets. Never select using the current truth.
    if stage == 1:
        return slice(4, 13)
    return slice(8, 15) if plane == 0 else slice(3, 11)


METHODS = ("oracle", "particle", "image", "subset", "noise")


def record(sample, case, ref, method, step, feedback=None):
    row = env.score(sample, ref)
    row.pop("id")
    row = dict(scenario=case["name"], beam=case["beam"], method=method, step=step, **row)
    row["entering"] = sample["stations"]["QL07_in"]["particles"]
    row["transmission_pct"] = 100*(1-row["lost"]/row["entering"])
    row["optics"] = row["M"] <= env.LIMIT
    for stage in ("ql", "qt"):
        row[stage+"_valid"] = feedback[stage]["valid"] if feedback is not None else None
    return row


def summarize(rows):
    def stats(k):
        return dict(zip(("min", "median", "max"),
                        np.percentile([r[k] for r in rows], [0, 50, 100]).tolist()))
    return dict(count=len(rows), hits=sum(r["optics"] for r in rows),
                ql_hits=sum(max(r["ql_x"], r["ql_y"]) <= env.LIMIT for r in rows),
                qt_hits=sum(max(r["qt_x"], r["qt_y"]) <= env.LIMIT for r in rows),
                failed_ql_fits=sum(r["ql_valid"] is False for r in rows),
                failed_qt_fits=sum(r["qt_valid"] is False for r in rows),
                **{key: stats(key) for key in ("M", "transmission_pct", "ql_y_mm", "rf_y_mm",
                                              "tail_x_mm", "x_norm_um", "y_norm_um", "eny_x_mm")})


def source_control(folder, stage, ref, commands):
    """Diagnostic only: bypass the entire measurement using the scan entrance WATCH."""
    names = GROUPS[stage]
    source = SCANS[stage][0]
    beam = v2.load_beam(folder/(source+".out"))
    state = two.read(folder/"tracking.json")
    incident = []
    for p, j in chain.PLANES:
        prefix = transport(state, names[0], source, commands, p)
        incident.append(chain.propagate(chain.moments(beam[j:j+2]), np.linalg.inv(prefix)))
    error = env.predict(env.strengths(commands, names), env.geometry(state, names),
                        plane_data(incident), ref["groups"]["D"]["stations"][names[-1]])
    return env.bmag(error)


def initial_measurements(root, ref, case, initial):
    """Compare measurement routes at exactly the same settings before any correction."""
    directory = root/case["name"]
    for stage, names in enumerate(GROUPS):
        exit_point = initial["stations"][names[-1]]
        control = source_control(directory/"linear", stage, ref, initial["commands"])
        for method in ("image", "subset", "particle"):
            _, _, fit = scan(directory/"linear", stage, method, case, ref, initial, case["seed"])
            row = dict(scenario=case["name"], source=SCANS[stage][0], screen=SCANS[stage][1],
                       method=method, valid=fit["valid"], min_fraction=fit["min_fraction"])
            for i, p in enumerate(env.PLANES):
                row[p+"_status"] = fit[p]["status"]
                row[p+"_source_bmag"] = fit[p].get("bmag")
                row[p+"_emit_ratio"] = fit[p].get("emit_ratio")
                row[p+"_exit_estimate"] = fit["predicted"][i] if fit["valid"] else None
                row[p+"_exit_from_source_truth"] = float(control[i])
                row[p+"_exit_truth"] = exit_point[p+"_bmag"]
            yield row


def collect(root, ref):
    sources = two.read(root/"sources.json")
    cases = sources["cases"]
    for item in sources["inputs"]:
        if item["inputs"] != two.fb.fingerprints(root/item["beam"]):
            raise ValueError("Changed inputs: "+item["beam"])
    rows, fits, grids = [], [], []
    fixed = two.read(root/"fixed.json")
    if fixed[0]["stations"] != ref["groups"]["D"]["stations"]:
        raise ValueError("Cannot reproduce the V3.6 baseline")
    for case in cases:
        directory = root/case["name"]
        initial = two.read(directory/"linear.json")
        fits.extend(initial_measurements(root, ref, case, initial))
        for i, (source, screen) in enumerate(SCANS):
            for point in two.read(directory/f"widths_{i}.json"):
                grids.append(dict(scenario=case["name"], source=source, screen=screen,
                                  command=point["k"], actual=point["k"]+case["offset"][source],
                                  in_frame=point["fraction"],
                                  **{key+"_"+p+"_mm": 1000*point[key][axis]
                                     for key in ("particle", "image") for axis, p in enumerate(env.PLANES)}))
        group = [s for s in fixed if s["scenario"] == case["name"]]
        if tuple(s["name"] for s in group) != RECIPES:
            raise ValueError("Incomplete paired settings")
        for s in group:
            rows.append(record(s, case, ref, s["name"], 0))
        rows.append(record(initial, case, ref, "linear", 0))
        for method in METHODS:
            history = two.read(directory/(method+".json"))
            if [h["step"] for h in history] != [1, 2, 3]:
                raise ValueError("Incomplete correction history")
            for h in history:
                sample = h["result"]
                if actual(sample["commands"], case) != sample["k1"]:
                    raise ValueError("Changed magnet error during feedback")
                rows.append(record(sample, case, ref, method, h["step"], h))
    summary = {}
    for row in rows:
        key = f"{row['method']}_{row['step']}"
        summary.setdefault(key, []).append(row)
    for key, group in summary.items():
        if [r["scenario"] for r in group] != [c["name"] for c in cases]:
            raise ValueError("Unpaired cases: "+key)
    report = dict(**sources, seed=SEED, error=ERROR, rms_noise=.001, tolerance=env.LIMIT,
                  model=ref["stages"]["first"]["model"], summary={k: summarize(g) for k, g in summary.items()})
    two.fb.save(root/"report.json", report)
    env.write_table(root/"results.csv", rows)
    env.write_table(root/"measurements.csv", fits)
    env.write_table(root/"widths.csv", grids)
    plot(root, summary, fits)
    return report


def run(output, source, jobs):
    output.mkdir(parents=True, exist_ok=True)
    root = Path(tempfile.mkdtemp(prefix="half_v38_", dir=output.resolve()))
    print("Output", root, flush=True)
    base, ref, _, design, hashes = env.prepare(root, source)
    with ProcessPoolExecutor(max_workers=jobs) as pool:
        freeze(pool, base, root, design)
        tasks = [(root, design, ref, case) for case in scenarios()]
        list(pool.map(linear, tasks))
        list(pool.map(feedback, [(*task, method) for method in METHODS for task in tasks]))
    if two.fb.fingerprints(base) != hashes:
        raise ValueError("Frozen inputs changed")
    collect(root, ref)
    return root


def plot(root, summary, fits):
    from matplotlib.figure import Figure

    fig = Figure(figsize=(12, 8.4), layout="constrained")
    (fixed_ax, camera), (compare, trend) = fig.subplots(2, 2)
    blue, green, red, gold, grey = "#2868a0", "#00866a", "#bc4c27", "#bd8b19", "#435062"
    for ax, title in zip(fig.axes, ("A    Fixed settings across ten cases", "B    Initial scan on PRF07",
                                   "C    QT06 horizontal mismatch before correction",
                                   "D    Feedback over three rounds")):
        ax.set_title(title, loc="left", fontsize=12, weight="bold", color="#19354c", pad=10)
        ax.grid(alpha=.18)
        ax.spines[["top", "right"]].set_visible(False)
        ax.set_axisbelow(True)
    indices = np.arange(10)
    for i, (name, color, marker) in enumerate(zip(RECIPES, (grey, green, blue, gold), "os^D")):
        fixed_ax.scatter(indices+(i-1.5)*.16, [r["M"] for r in summary[name+"_0"]],
                         s=32, color=color, marker=marker, label=name)
    fixed_ax.axhline(env.LIMIT, ls=":", color=red)
    fixed_ax.set_xticks(indices, ["N", "N*", "H1", "H1*", "H2", "H2*", "X", "X*", "Y", "Y*"])
    fixed_ax.set_ylabel("Largest exit Bmag")
    fixed_ax.legend(frameon=False, ncol=2, loc="upper left", fontsize=9)
    data = two.read(root/"nominal_clean"/"widths_1.json")
    x = [r["k"] for r in data]
    for key, label, style, color in (("particle", "All particles", "o-", blue), ("image", "VM image", "s--", red)):
        camera.plot(x, [1000*r[key][0] for r in data], style, color=color, label=label, ms=4)
    camera.axvspan(x[4], x[12], color=green, alpha=.12, label="Subset")
    camera.set(xlabel="QT02 scan strength (m⁻²)", ylabel="Horizontal RMS (mm)")
    camera.legend(frameon=False, fontsize=9)
    for i, (key, color) in enumerate(zip(("truth", "source", "particle", "image", "subset"),
                                         (grey, gold, blue, red, green))):
        points = [r for r in fits if r["source"] == "QT02" and r["method"] == ("particle" if i < 2 else key)]
        field = dict(truth="x_exit_truth", source="x_exit_from_source_truth").get(key, "x_exit_estimate")
        values = np.array([r[field] for r in points])-1
        compare.scatter(i+np.linspace(-.16, .16, len(values)), values, s=27, color=color, alpha=.8)
    compare.set_xticks(range(5), ["Tracking", "QT02 truth", "All particles", "VM image", "Subset"])
    compare.set_ylabel("Horizontal Bmag − 1")
    compare.set_yscale("log")
    compare.axhline(.01, color=red, ls=":")
    for key, label, color, marker in zip(METHODS, ("Exit truth", "All particles", "VM image", "Subset", "Subset + noise"),
                                         (grey, blue, red, green, gold), "os^Dv"):
        medians = [np.median([r["M"] for r in summary[k]])-1
                   for k in ("linear_0", *(key+"_"+str(i) for i in (1, 2, 3)))]
        trend.plot(range(4), medians, marker=marker, label=label, color=color, lw=1.7, ms=5)
    trend.set_xticks(range(4), ["Linear", "1", "2", "3"])
    trend.set_ylabel("Median of largest exit Bmag − 1")
    trend.set_yscale("log")
    trend.axhline(.01, color=red, ls=":")
    trend.legend(frameon=False, fontsize=8, loc="lower left")
    fig.suptitle("HALF    /    Two-stage matching with simulated Quad-Scan feedback", fontsize=15, weight="bold")
    fig.savefig(root/"comparison.png", dpi=145)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=Path(tempfile.gettempdir()))
    parser.add_argument("--source", type=Path, help="V3.6 directory with frozen HALF inputs")
    parser.add_argument("--jobs", type=int, default=4)
    args = parser.parse_args()
    run(args.output, args.source, args.jobs)
