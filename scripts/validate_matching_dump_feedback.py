#!/usr/bin/env python3
"""Offline HALF test of QDU01/PRFD feedback for local black-box QT06 matching."""
import argparse
from concurrent.futures import ProcessPoolExecutor
from copy import deepcopy
from functools import partial
from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace

import numpy as np
from scipy.stats import spearmanr

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from scripts import validate_matching_steps as steps

sw = steps.sw
chain, two = sw.chain, sw.two
ASSETS = ROOT/"docs/analysis/assets"
SOURCES = ("PRF07_subset", "PRF08_image")
FRACTIONS = (0., .25, .5, .75, 1.)
HOLDOUT = 16
# Synthetic magnet strengths only. No real power-supply calibration is assumed.
GRID = np.unique(np.round(np.r_[np.arange(0, 3.01, .2), .05, .1, .15, 2.1, 2.15, 2.25, 2.3, 2.35], 3))
WINDOWS = ((1.6, 2.8), (0., 1.2))
FITS = ("image", "split", "particle", "mono")


def cases(base):
    settings = two.read(ASSETS/"half_matching_scan_workflow_settings.json")["snapshots"]
    b, d = (sw.snapshot(base, g, steps.QT) for g in "BD")
    for group, factor in steps.STARTS.items():
        yield group, steps.interpolate(b, d, factor)
    for group, current in (("B", b), ("D", d)):
        for source in SOURCES:
            record = settings[group+"_"+source]
            if record["current"] != current:
                raise ValueError("Archived suggestions and source do not share a baseline")
            for f in FRACTIONS[1:]:
                yield f"{group}_{source}_{f:g}", steps.interpolate(current, record["suggested"], f)
    # Additional directions for ranking only. Never use these to tune the feedback.
    rng = np.random.default_rng(4217)
    for i in range(HOLDOUT):
        yield f"test_{i:02d}", {n: d[n]+float(rng.uniform(-.01, .01)) for n in steps.QT}


def start(model, base, strengths, folder):
    """Use a common QT01 entrance and the dump branch after the shared QT06 exit."""
    original = two.read(base/"updated/check.json")
    state = deepcopy(model.state)
    state["control"] = original["control"]
    beam, pc, charge = two.study.source_data(base/"updated", "QT01")
    state = two.v2.restart(state, "QT01", pc, charge)
    line = state["usedline"]
    path = line[1:line.index("QT06")+1]
    shared = [n for n in original["usedline"] if not n.startswith("CHECK_")]
    if path != shared[shared.index("QT01"):shared.index("QT06")+1]:
        raise ValueError("QT segment differs between routes")
    for n in path:
        state["lattice"][n] = original["lattice"][n]
    for n, value in strengths.items():
        state["lattice"][n]["K1"] = str(value)
    line.insert(line.index("QDU01"), "CHECK_QDU01")
    state["lattice"]["CHECK_QDU01"] = dict(NAME="CHECK_QDU01", TYPE="WATCH", MODE="coord",
                                            FILENAME="QDU01.out")
    state["lattice"]["PRFD"]["DISABLE"] = "1"
    two.v2.write_beam(folder/"beam.sdds", beam)
    section = SimpleNamespace(backend=model.backend, names=line)
    cen, sig = two.v2.tracking.run_particle_tracking(section, state, folder, lambda: False)
    if min(cen["Particles"][1:]) != beam.shape[1]:
        raise ValueError("Unexpected loss before PRFD")
    np.testing.assert_allclose(cen["pCentral"][1:], pc, rtol=1e-12)
    i = cen["ElementName"].index("QT06")
    truth = {p: two.v2.tracking._moments(sig[i, j:j+2, j:j+2], pc) for p, j in chain.PLANES}
    state["control"]["matrix_output"] = {}
    return state, pc, beam.shape[1], truth


def scan(item, base, root):
    tag, strengths = item
    context = chain.load_app_context("emit_measure", machine_id="half", control_backend="vm")
    # Only read camera geometry from configuration. Generate all frames from the simulated WATCH.
    geometry = chain.resolve_element_image_geometry(context, "PRFD", "real")
    rows = []
    with tempfile.TemporaryDirectory(dir=root) as tmp:
        folder = Path(tmp)
        model = chain.isolated_model(folder, line_name="ALL_DUMP")
        state, pc, count, truth = start(model, base, strengths, folder)
        mono = two.v2.load_beam(folder/"QDU01.out")
        if mono.shape[1] != count:
            raise ValueError("Incomplete scan source")
        mono[5] = pc
        two.v2.write_beam(folder/"QDU01_mono.out", mono)
        for index, k in enumerate(GRID):
            point = folder/str(index)
            chain.track_segment(model, state, point, "QDU01", ["PRFD"], k, pc)
            mat = chain.columns(point/"point.mat", ("ElementName", *chain.MATRIX))
            sig = chain.columns(point/"point.sig", ("ElementName", "Sx", "Sy"))
            if sig["ElementName"][-1] != "PRFD" or mat["ElementName"][-1] != "PRFD":
                raise ValueError("Unexpected scan endpoint")
            matrix = np.array([mat[n][-1] for n in chain.MATRIX]).reshape(4, 4)
            control = folder/f"mono_{index}"
            chain.track_segment(model, state, control, "QDU01", ["PRFD"], k, pc, mono=True)
            cold = chain.columns(control/"point.sig", ("Sx", "Sy"))
            for directory in (point, control):
                end = chain.columns(directory/"point.cen", ("ElementName", "Particles"))
                if end["ElementName"][-1] != "PRFD" or end["Particles"][-1] != count:
                    raise ValueError(f"Unexpected scan endpoint or particle loss at {tag}, K1={k}")
            raw = chain._load_watch_image_from_sdds(point/"PRFD.out", pixel_shape=geometry.shape,
                                                  pixel_width_mm=geometry.pixel_width_mm)
            x, y = np.array(geometry.shape)*geometry.pixel_width_mm/2
            image = raw.reshape(geometry.shape[::-1])
            fit = chain.fit_beam_image(image, extent=(-x, x, -y, y), method="RMS moments")
            rows.append(dict(k=k, maps=[matrix[0, :2].tolist(), matrix[2, 2:].tolist()],
                             image=[fit.sigx_mm, fit.sigy_mm] if fit.valid else [None, None],
                             particle=[sig["Sx"][-1]*1000, sig["Sy"][-1]*1000],
                             mono=[cold["Sx"][-1]*1000, cold["Sy"][-1]*1000],
                             captured=float(raw.sum()/count)))
        record = dict(k1=strengths, pc=pc, count=count, truth=truth, rows=rows, fingerprint=model.fingerprint,
                      qdu02=float(state["lattice"]["QDU02"]["K1"]), pitch_mm=geometry.pixel_width_mm)
    two.fb.save(root/(tag+".json"), record)
    print(tag, "min captured", round(min(r["captured"] for r in rows), 5), flush=True)


def window(rows, bounds):
    return [r for r in rows if bounds[0] <= r["k"] <= bounds[1]]


def curve_score(rows, reference):
    """Require a complete common grid and both RMS widths. Lower is better."""
    expected = GRID[(GRID >= WINDOWS[0][0]) & (GRID <= WINDOWS[0][1])]
    traces = []
    for scan_rows in (rows, reference):
        selected = window(scan_rows, WINDOWS[0])
        if not np.array_equal([r["k"] for r in selected], expected):
            return None
        widths = np.asarray([r["image"] for r in selected], dtype=float)
        if widths.shape != (len(expected), 2) or not np.all(np.isfinite(widths) & (widths > 0)):
            return None
        traces.append(np.log(widths))
    return float(np.sqrt(np.mean(np.square(traces[0]-traces[1]))))


def reconstruct(rows, method, energy, inverse, target):
    values = []
    for i, (plane, j) in enumerate(chain.PLANES):
        selected = window(rows, WINDOWS[i]) if method == "split" else rows
        field = "image" if method == "split" else method
        widths = np.asarray([r[field][i] for r in selected], dtype=float)
        if len(selected) < 3 or not np.all(np.isfinite(widths) & (widths > 0)):
            return None
        matrix = chain.build_measurement_matrix([r["maps"][i] for r in selected])
        fit = chain.solve_beam_matrix(matrix, [r["k"] for r in selected], np.square(widths), energy)
        if fit.status != "valid":
            return None
        source = sw.match.Twiss(fit.beta, fit.alpha, np.sqrt(fit.determinant)*1e-6)
        end = sw.match.propagate(source, inverse[j:j+2, j:j+2])
        values.append(sw.match.mismatch(end, target[plane]))
    return values


def loss(pair):
    return None if pair is None else float(np.hypot(pair[0]-1, pair[1]-1))


def choose(scores):
    valid = [tag for tag, value in scores.items() if value is not None and np.isfinite(value)]
    return min(valid, key=scores.get, default=None)


def compare(table):
    """Freeze selections before looking up their independent QT06 results."""
    methods = (*FITS, "curve_D", "curve_M75", "truth")
    paths = {}
    for start in ("B", "D"):
        for source in SOURCES:
            path = start+"_"+source
            tags = [start]+[f"{path}_{f:g}" for f in FRACTIONS[1:]]
            paths[path] = {}
            for method in methods:
                picked = choose({t: table[t][method] for t in tags})
                if picked is None:
                    paths[path][method] = None
                    continue
                row = table[picked]
                paths[path][method] = dict(fraction=FRACTIONS[tags.index(picked)],
                                           actual_max=max(row["truth_x"], row["truth_y"]))
    tests = [t for t in table if t.startswith("test_")]
    ranking = {}
    for method in methods:
        scores = {t: table[t][method] for t in tests}
        picked = choose(scores)
        valid = [t for t, v in scores.items() if v is not None and np.isfinite(v)]
        rho = spearmanr([scores[t] for t in valid], [table[t]["truth"] for t in valid]).statistic
        ranking[method] = dict(n=len(valid), rho=float(rho) if np.isfinite(rho) else None, picked=picked,
                               actual_max=max(table[picked]["truth_x"], table[picked]["truth_y"]) if picked else None)
    return dict(paths=paths, holdout=ranking,
                holdout_pass=sum(max(table[t]["truth_x"], table[t]["truth_y"]) <= sw.LIMIT for t in tests))


def plot(root, table):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(1, 3, figsize=(12, 3.7), layout="constrained")
    for ax, source in zip(axes[:2], SOURCES):
        rows = [table["B"]]+[table[f"B_{source}_{f:g}"] for f in FRACTIONS[1:]]
        for name, label, color in (("truth", "QT06 tracking", "#104677"),
                                   ("curve_D", "PRFD vs D", "#05806a"),
                                   ("curve_M75", "PRFD vs M75", "#c76020")):
            ax.plot(np.array(FRACTIONS)*100, [r[name] for r in rows], "o-", label=label, color=color)
        ax.set(title="B  /  "+source.split("_")[0], xlabel="Fraction of proposed change (%)",
               xticks=[0, 25, 50, 75, 100], ylim=(-.006, .14))
    axes[0].set_ylabel("Objective (lower is better)")
    axes[1].legend(frameon=False, fontsize=9)
    ax = axes[2]
    tests = [row for tag, row in table.items() if tag.startswith("test_")]
    ax.scatter([r["curve_D"] for r in tests], [r["truth"] for r in tests], color="#05806a")
    ax.set(title="16 independent QT settings", xlabel="PRFD score vs D", ylabel="QT06 tracking loss")
    for ax in axes:
        ax.spines[["right", "top"]].set_visible(False)
        ax.grid(alpha=.18)
    fig.savefig(root/"feedback.png", dpi=165)
    plt.close(fig)


def report(root, base):
    ref = two.read(base/"report.json")
    target = sw.target_at(ref, "QT06")
    records = {tag: two.read(root/(tag+".json")) for tag, _ in cases(base)}
    anchor = records["D"]
    energy = chain.MASS_MEV*(np.hypot(anchor["pc"], 1.)-1.)
    with tempfile.TemporaryDirectory(dir=root) as tmp:
        model = chain.isolated_model(Path(tmp), line_name="ALL_DUMP")
        inverse = model._map(sw.match.Point("QDU01"), steps.END, energy, {})
    table = {}
    for tag, current in cases(base):
        record = records[tag]
        rows = record["rows"]
        if (record["k1"] != current or record["fingerprint"] != model.fingerprint
                or any(record[k] != anchor[k] for k in ("pc", "count", "qdu02", "pitch_mm"))
                or not np.array_equal([r["k"] for r in rows], GRID)):
            raise ValueError(f"Inconsistent run for {tag}")
        row = table[tag] = dict(tag=tag, **current, min_captured=min(r["captured"] for r in rows),
                                curve_captured=min(r["captured"] for r in window(rows, WINDOWS[0])))
        for i, p in enumerate("xy"):
            minimum = min(rows, key=lambda r: r["image"][i] if r["image"][i] is not None else np.inf)
            row["min_k_"+p] = minimum["k"]
            row["bracketed_"+p] = GRID[0] < minimum["k"] < GRID[-1]
        for method in FITS:
            pair = reconstruct(rows, method, energy, inverse, target)
            row[method+"_x"], row[method+"_y"] = pair or (None, None)
            row[method] = loss(pair)
        for name in ("D", "M75"):
            row["curve_"+name] = curve_score(rows, records[name]["rows"])
        truth = record["truth"]
        values = [sw.match.mismatch(sw.match.TwissTarget(truth[p]["beta"], truth[p]["alpha"]), target[p])
                  for p in "xy"]
        row["truth_x"], row["truth_y"] = values
        row["truth"] = loss(values)
        if tag in ("B", "D"):
            expected = ref["groups"][tag]["stations"]["QT06"]
            np.testing.assert_allclose(values, [expected[p+"_bmag"] for p in "xy"], rtol=1e-7)
    summary = compare(table)
    summary.update(grid=GRID.tolist(), windows=WINDOWS, limit=sw.LIMIT, cases=len(table),
                   **{k: anchor[k] for k in ("pc", "count", "qdu02", "pitch_mm", "fingerprint")})
    sw.env.write_table(root/"feedback.csv", list(table.values()))
    two.fb.save(root/"summary.json", summary)
    plot(root, table)
    return summary


def run(output, base, jobs):
    output.mkdir(parents=True, exist_ok=True)
    root = Path(tempfile.mkdtemp(prefix="half_dump_feedback_", dir=output.resolve()))
    print(root, flush=True)
    if base is None:
        base = two.run(root)
    with ProcessPoolExecutor(max_workers=jobs) as pool:
        list(pool.map(partial(scan, base=base, root=root), cases(base)))
    report(root, base)
    return root


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base", type=Path)
    parser.add_argument("--output", type=Path, default=Path(tempfile.gettempdir()))
    parser.add_argument("--jobs", type=int, default=4)
    args = parser.parse_args()
    run(args.output, args.base, args.jobs)
