#!/usr/bin/env python3
"""Offline HALF emittance audit from frozen WATCH particles through reconstruction."""
import argparse
from copy import deepcopy
import csv
from functools import partial
import hashlib
import json
import math
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from scripts.validate_twiss_transport import VM, isolated_model, prepare
from half_linac.src.apps.emit_measure.matching import Twiss, mismatch, propagate
from half_linac.src.apps.emit_measure.matching_model import MASS_MEV
from half_linac.src.apps.emit_measure.measurement_service import solve_beam_matrix
from half_linac.src.apps.emit_measure.multi_screen import (
    BeamSizeSample, MultiScreenAcquisition, build_multi_screen_optics,
    reconstruct_multi_screen_measurement,
)
from half_linac.src.shared.beam_diagnostics.image_fit import (
    analyze_beam_image, analyze_raw_beam_image, assess_projection_quality, fit_beam_image,
)
from half_linac.src.shared.beam_matrix import build_measurement_matrix, reconstruct_beam_matrix
from half_linac.src.shared.elegant_backend.parser import _load_watch_image_from_sdds
from half_linac.src.shared.elegant_runtime import run_elegant_input
from half_linac.src.shared.machine_profile import load_app_context, resolve_element_image_geometry
from half_linac.src.shared.machine_profile.model_backend import _load_sdds_columns as columns

CONFIG = ROOT / "configs/machines/half/apps/emit_measure.json"
PLANES = (("x", 0), ("y", 2))
MATRIX = tuple(f"R{i}{j}" for i in range(1, 5) for j in range(1, 5))


def track_segment(model, state, directory, source, screens, k1, pc, *, mono=False):
    """Restart from the same WATCH file for every strength, keeping the actual lattice."""
    directory.mkdir()
    segment = deepcopy(state)
    line = segment["usedline"]
    first, last = line.index(source), line.index(screens[-1])
    line = [n for n in line[first:last+1] if not n.startswith("CHECK_")]
    segment["usedline"] = line
    lattice, control = segment["lattice"], segment["control"]
    for n in line:
        element = lattice[n]
        if element["TYPE"].upper() not in ("QUAD", "DRIF", "WATCH", "HKICK", "VKICK", "MONI", "MARK"):
            raise ValueError(f"Unexpected element on static scan section: {n} {element['TYPE']}")
        if n in screens:
            if element["TYPE"].upper() != "WATCH":
                raise ValueError(f"{n} must be a WATCH")
            element.update(DISABLE="0", MODE="coord", FILENAME=n+".out")
    lattice[source]["K1"] = str(k1)
    suffix = "_mono" if mono else ""
    control["sdds_beam"]["input"] = f'"../{source}{suffix}.out"'
    control["run_setup"]["p_central"] = str(pc)
    control["matrix_output"].update(full_matrix_only="0", individual_matrices="0", SDDS_output="%s.mat")
    path = directory / "point.json"
    path.write_text(json.dumps(segment))
    model.backend._new_parser().json_to_lte_ele(directory / "point.lte", directory / "point.ele", path)
    run_elegant_input("point.ele", "point.log", workdir=directory)


def track(root):
    shutil.copyfile(CONFIG, root / "workflow.json")
    config = json.loads((root / "workflow.json").read_text())
    shutil.copyfile(VM / "halflinac.json", root / "vm.json")
    vm = json.loads((root / "vm.json").read_text())
    model = isolated_model(root)
    state = prepare(model, root, "vm", vm_state=vm)
    cen = columns(root / "check.cen", ("ElementName", "pCentral", "Particles"))
    multi = config["multi_screen"]["presets"][0]
    screens = multi["screens"]
    if multi["reference"] != "PRF06" or screens != ["PRF06", "PRF07", "PRF08", "PRF09"]:
        raise ValueError("Expected the HALF PRF06–PRF09 multi-screen preset")
    points = []
    for source, flags in (("QL09", ["PRF03"]), ("QT02", screens)):
        i = list(cen["ElementName"]).index("CHECK_"+source)
        pc = float(cen["pCentral"][i])
        baseline = float(state["lattice"][source]["K1"])
        scans = {"baseline": [baseline]}
        for p in config["presets"]:
            if p["quad"] == source and p["flag"] in flags:
                q = p["scan"]["quadrupole"]
                if q["mode"] != "absolute" or q["unit"] != "1/m^2":
                    raise ValueError("Expected an absolute K1 grid")
                scans[p["flag"]] = np.linspace(q["low"], q["high"], q["steps"])
        for name, grid in scans.items():
            print("Tracking", source, name, len(grid), flush=True)
            for index, k1 in enumerate(grid):
                directory = root / f"{source}_{name}_{index:02d}"
                track_segment(model, state, directory, source, flags, k1, pc)
                points.append(dict(directory=directory.name, source=source, grid=name, flags=flags,
                                   k1=k1, pc=pc, count=int(cen["Particles"][i])))
    (root / "points.json").write_text(json.dumps(points, indent=2))
    track_mono(root)


def track_mono(root):
    state = json.loads((root / "check.json").read_text())
    model = isolated_model(root)
    for item in json.loads((root / "points.json").read_text()):
        source = item["source"]
        if item["grid"] == "baseline":
            print("Fixed momentum", source, flush=True)
            subprocess.run(["sddsprocess", source+".out", source+"_mono.out",
                            f'-redefine=column,p,{item["pc"]}'], cwd=root, check=True)
            np.testing.assert_array_equal(particles(root / (source+"_mono.out")), particles(root / (source+".out")))
            pc = columns(root / (source+"_mono.out"), ("p",))["p"]
            np.testing.assert_allclose(pc, item["pc"], rtol=1e-12)
        track_segment(model, state, root / ("mono_"+item["directory"]), source, item["flags"],
                      item["k1"], item["pc"], mono=True)


def particles(path):
    data = columns(path, ("x", "xp", "y", "yp"))
    return np.array([data[k] for k in ("x", "xp", "y", "yp")])


def moments(coords):
    cov = np.cov(coords, bias=True)
    emit = math.sqrt(np.linalg.det(cov))
    return Twiss(cov[0, 0] / emit, -cov[0, 1] / emit, emit)


def image_widths(path, geometry, scale=1):
    shape = tuple(scale*n for n in geometry.shape)
    pitch = geometry.pixel_width_mm / scale
    x, y = (n*pitch/2 for n in shape)
    extent = (-x, x, -y, y)
    raw = _load_watch_image_from_sdds(path, pixel_shape=shape, pixel_width_mm=pitch)
    values = {}
    for key, method in (("image", "RMS moments"), ("gaussian", "Gaussian fit"),
                        ("robust", "Robust RMS moments")):
        image, fit = analyze_raw_beam_image(
            raw, pixel_shape=shape, extent=extent, flip_y=geometry.flip_y,
            analyzer=partial(analyze_beam_image, method=method))
        values[key] = (fit.sigx_mm, fit.sigy_mm) if fit.valid else (None, None)
        if key == "image":
            quality = [assess_projection_quality(projection) for projection in (fit.x_projection, fit.y_projection)]
            values["quality"] = [q["status"] for q in quality]
            values["both_usable"] = [all(q["usable"] for q in quality)] * 2
    center = fit_beam_image(image, extent=extent, method="RMS moments", pixel_centers=True)
    values["centers"] = (center.sigx_mm, center.sigy_mm) if center.valid else (None, None)
    return values, int(raw.sum())


def measure(root):
    ctx = load_app_context("emit_measure", machine_id="half", control_backend="vm")
    rows = []
    starts = {}
    for item in json.loads((root / "points.json").read_text()):
        source = item["source"]
        if source not in starts:
            starts[source] = particles(root / (source+".out"))
        start = starts[source]
        directory = root / item["directory"]
        table = columns(directory / "point.mat", ("ElementName", *MATRIX))
        sig = columns(directory / "point.sig", ("ElementName", "Sx", "Sy"))
        mono = columns(root / ("mono_"+item["directory"]) / "point.sig", ("ElementName", "Sx", "Sy", "Sdelta"))
        if sig["ElementName"] != table["ElementName"] or sig["ElementName"] != mono["ElementName"]:
            raise ValueError("Mismatch between tracking and matrix element order")
        np.testing.assert_allclose(mono["Sdelta"][0], 0, atol=1e-10)
        np.testing.assert_allclose([sig["Sx"][0], sig["Sy"][0]], start[::2].std(axis=1), rtol=1e-9)
        for flag in item["flags"]:
            if item["grid"] != "baseline" and not (
                    flag == item["grid"] or (flag == "PRF08" and item["grid"] == "PRF07")):
                continue
            path = directory / (flag+".out")
            i = list(table["ElementName"]).index(flag)
            matrix = np.array([table[k][i] for k in MATRIX]).reshape(4, 4)
            tracked = particles(path)
            direct = root / (flag+".out")
            if item["grid"] == "baseline" and direct.exists():
                np.testing.assert_allclose(tracked, particles(direct), atol=1e-14, rtol=1e-9)
            np.testing.assert_allclose([sig["Sx"][i], sig["Sy"][i]], tracked[::2].std(axis=1), rtol=1e-9)
            geom = resolve_element_image_geometry(ctx, flag, "vm")
            limits = np.array(geom.shape) * geom.pixel_width_mm / 2
            xy_mm = tracked[::2]*1e3
            inside = np.all(np.abs(xy_mm) <= limits[:, None], axis=0)
            values, count = image_widths(path, geom)
            fine, fine_count = image_widths(path, geom, scale=2)
            if fine_count != count or count != inside.sum():
                raise ValueError("Changing pixel pitch must preserve the field of view")
            values.update(linear=(matrix @ start)[::2].std(axis=1)*1e3,
                          particle=xy_mm.std(axis=1), fine=fine["image"],
                          mono=[mono[k][i]*1e3 for k in ("Sx", "Sy")],
                          cropped=xy_mm[:, inside].std(axis=1),
                          wide=np.floor(xy_mm/geom.pixel_width_mm).std(axis=1)*geom.pixel_width_mm)
            for axis, (p, j) in enumerate(PLANES):
                rows.append(dict(source=source, grid=item["grid"], screen=flag, k1=item["k1"],
                                 pc=item["pc"], plane=p, r1=matrix[j, j], r2=matrix[j, j+1],
                                 particles=tracked.shape[1], transmission=tracked.shape[1]/item["count"],
                                 in_frame=count/tracked.shape[1], pitch_mm=geom.pixel_width_mm,
                                 centroid_mm=xy_mm[axis].mean(), half_fov_mm=limits[axis],
                                 **{key: widths[axis] for key, widths in values.items()}))
    with (root / "widths_mm.csv").open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=rows[0])
        writer.writeheader()
        writer.writerows(rows)
    return rows


METHODS = ("linear", "mono", "particle", "cropped", "image", "gaussian", "robust", "centers", "fine", "wide")


def sensitivity(projections, widths, *, trials=5000, seed=42):
    """Stress the same unweighted fit with independent 0.1% RMS-size perturbations."""
    design = build_measurement_matrix(projections)
    rng = np.random.default_rng(seed)
    sizes = np.asarray(widths) * (1 + rng.normal(0, 0.001, (trials, len(widths))))
    a, b, c = np.linalg.pinv(design) @ (sizes**2).T
    det = a*c-b*b
    valid = (det > 0) & (a > 0)
    emits = np.sqrt(det[valid])
    return dict(trials=trials, valid_fraction=valid.mean(),
                emit_cv=emits.std()/emits.mean() if emits.size else None)


def metrics(value, truth):
    return dict(beta=value.beta, alpha=value.alpha, emit_m_rad=value.emittance,
                emit_error=value.emittance/truth.emittance-1,
                bmag_minus_one=mismatch(value, truth)-1)


def compare_plane(rows, projections, results, truth, to_source, entrance, holdout):
    out = dict(truth=metrics(truth, truth), source_truth=metrics(entrance, entrance),
               count=len(rows), min_in_frame=min(r["in_frame"] for r in rows),
               noise=sensitivity(projections, [r["particle"] for r in rows]), fits={})
    for method, fit in results.items():
        if fit is None:
            out["fits"][method] = dict(status="invalid_width")
            continue
        entry = dict(status=fit.status, condition=fit.condition_number)
        if fit.valid:
            value = Twiss(fit.beta_m, fit.alpha, fit.geometric_emittance_m_rad)
            back = propagate(value, to_source)
            entry.update(metrics(value, truth))
            entry["source"] = metrics(back, entrance)
            entry["emit_n_mm_mrad"] = value.emittance*rows[0]["pc"]*1e6
            if holdout is not None:
                a, b = holdout["r1"], holdout["r2"]
                variance = back.emittance*(a*a*back.beta - 2*a*b*back.alpha + b*b*back.gamma)
                entry["holdout"] = holdout["screen"]
                entry["holdout_rms_error"] = math.sqrt(variance)*1000/holdout["particle"]-1
        out["fits"][method] = entry
    linear = out["fits"]["linear"]
    if linear["status"] != "valid" or abs(linear["source"]["emit_error"]) > 1e-7:
        raise ValueError("Linear control must recover the projected entrance moments")
    return out


def quad_fits(rows):
    projections = [(r["r1"], r["r2"]) for r in rows]
    design = build_measurement_matrix(projections)
    energy = MASS_MEV * (math.hypot(rows[0]["pc"], 1)-1)
    fits = {}
    for method in METHODS:
        widths = [r[method] for r in rows]
        if None in widths:
            fits[method] = None
            continue
        app = solve_beam_matrix(design, [r["k1"] for r in rows], np.square(widths), energy)
        # The GUI rounds Twiss values. Check its solver, then compare unrounded moments.
        fit = reconstruct_beam_matrix(projections, np.asarray(widths)*1e-3)
        if app.status != fit.status:
            raise ValueError(f"Quad and matrix solvers disagree: {app.status}, {fit.status}")
        if fit.valid:
            np.testing.assert_allclose(math.sqrt(app.determinant)*1e-6,
                                       fit.geometric_emittance_m_rad, rtol=1e-7, atol=0)
            np.testing.assert_allclose([app.beta, app.alpha], [fit.beta_m, fit.alpha], atol=.00501)
        fits[method] = fit
    return projections, fits


def quadratic_check(rows, length, m12, truth):
    """Independent unrounded check of the GUI's quadratic-fit discriminant."""
    field = np.array([r["k1"] for r in rows]) * length
    fits = {}
    for method in ("linear", "particle", "image", "gaussian"):
        widths = [r[method] for r in rows]
        if None in widths:
            fits[method] = dict(status="invalid_width")
            continue
        a, b, c = np.polyfit(field, np.square(widths), 2)
        det = 4*a*c-b*b
        if det <= 0 or m12 == 0:
            fits[method] = dict(status="non_physical")
            continue
        emit = math.sqrt(det)/(2*m12**2)*1e-6
        fits[method] = dict(status="valid", emit_m_rad=emit, emit_error=emit/truth.emittance-1)
    return fits


def multi_fits(optics, rows):
    fits = {}
    for method in METHODS:
        if any(row[method] is None for row in rows):
            fits[method] = None
            continue
        sizes = {(r["screen"], r["plane"]): r[method]*1e-3 for r in rows}
        samples = tuple(BeamSizeSample(n, sizes[n, "x"], sizes[n, "y"]) for n in optics.observation_elements)
        data = MultiScreenAcquisition(optics.observation_elements, 1, samples).aggregate()
        fits[method] = reconstruct_multi_screen_measurement(optics, data)
    return fits


def reconstruct(root, rows):
    state = json.loads((root / "check.json").read_text())
    config = json.loads((root / "workflow.json").read_text())
    override = {n: {"K1": float(e["K1"])} for n, e in state["lattice"].items() if "K1" in e}
    backend = isolated_model(root).backend
    report = {}
    for source, grid, screen, label in (
        ("QL09", "PRF03", "PRF03", "QL09-03"),
        ("QT02", "PRF07", "PRF07", "QT02-07"),
        ("QT02", "PRF08", "PRF08", "QT02-08"),
        ("QT02", "PRF07", "PRF08", "QT02-08-wide"),
    ):
        coords = particles(root / (source+".out"))
        data = [r for r in rows if r["grid"] == grid and r["screen"] == screen]
        backend.energy_mev = MASS_MEV*(math.hypot(data[0]["pc"], 1)-1)
        exit_map = backend.get_map(source, screen, lattice_overrides=override, seq="exit2exit", twiss_only=True)
        length = float(state["lattice"][source]["L"])
        for p, j in PLANES:
            sample = [r for r in data if r["plane"] == p]
            for r in (sample[0], sample[-1]):
                matrix = backend.get_map(source, screen, k1=r["k1"], lattice_overrides=override,
                                         seq="ent2exit", twiss_only=True)
                np.testing.assert_allclose(matrix[j, j:j+2], [r["r1"], r["r2"]], atol=1e-10)
            truth = moments(coords[j:j+2])
            holdout = next(r for r in rows if r["grid"] == "baseline" and r["plane"] == p and
                           r["screen"] == ("PRF03" if source == "QL09" else "PRF09"))
            kept = [r for r in sample if r["in_frame"] == 1]
            approved = [r for r in sample if r["both_usable"]]
            for suffix, group in (("", sample), ("-contained", kept), ("-quality", approved)):
                if suffix and (len(group) < 3 or len(group) == len(sample)):
                    continue
                slopes, fits = quad_fits(group)
                entry = compare_plane(group, slopes, fits, truth, np.eye(2), truth, holdout)
                entry["k1"] = [r["k1"] for r in group]
                entry["quadratic"] = quadratic_check(group, length, exit_map[j, j+1], truth)
                report.setdefault(label+suffix, {})[p] = entry

    preset = config["multi_screen"]["presets"][0]
    entrance = particles(root / "QT02.out")
    reference = particles(root / "PRF06.out")
    nominal = [r for r in rows if r["grid"] == "baseline" and r["source"] == "QT02"]
    backend.energy_mev = MASS_MEV*(math.hypot(nominal[0]["pc"], 1)-1)
    first = backend.get_map("QT02", "PRF06", lattice_overrides=override, seq="ent2exit", twiss_only=True)
    for n in (3, 4):
        screens = preset["screens"][:n]
        optics = build_multi_screen_optics(backend, preset["reference"], screens, lattice_overrides=override)
        data = [r for r in nominal if r["screen"] in screens]
        results = multi_fits(optics, data)
        for p, j in PLANES:
            sample = [r for r in data if r["plane"] == p]
            projections = getattr(optics, p+"_projections")
            block = first[j:j+2, j:j+2]
            np.testing.assert_allclose(projections @ block, [[r["r1"], r["r2"]] for r in sample], atol=1e-10)
            fits = {key: getattr(fit, p) if fit else None for key, fit in results.items()}
            holdout = next((r for r in nominal if r["screen"] not in screens and r["plane"] == p), None)
            entry = compare_plane(sample, projections, fits, moments(reference[j:j+2]),
                                  np.linalg.inv(block), moments(entrance[j:j+2]), holdout)
            entry["screens"] = screens
            report.setdefault(f"multi-{n}", {})[p] = entry
    (root / "report.json").write_text(json.dumps(report, indent=2, allow_nan=False))
    return report


def plot(root, rows, report):
    from matplotlib.figure import Figure

    fig = Figure(figsize=(11, 4.4), layout="constrained")
    left, right = fig.subplots(1, 2)
    points = [r for r in rows if r["grid"] == r["screen"] == "PRF07" and r["plane"] == "x"]
    x = [r["k1"] for r in points]
    for key, label, color, marker in (("particle", "Particle RMS", "#244d93", "o"),
                                       ("image", "Image RMS", "#d65a27", "x"),
                                       ("gaussian", "Gaussian fit", "#008578", "^")):
        left.plot(x, [r[key] for r in points], label=label, color=color, marker=marker, ms=5)
    left.set(xlabel="QT02  K₁ (m⁻²)", ylabel="Horizontal width (mm)")
    left.set_title("PRF07   /   Same tracked particles", loc="left", fontweight="bold")
    left.legend(frameon=False)
    cases = [("mono", "Fixed momentum"), ("particle", "Particle RMS"),
             ("cropped", "In-frame particle RMS"), ("image", "Image RMS"),
             ("fine", "Image RMS, half pitch"), ("gaussian", "Gaussian fit")]
    fits = report["QT02-07"]["x"]["fits"]
    values = [100*fits[k]["emit_error"] if fits[k]["status"] == "valid" else np.nan for k, _ in cases]
    right.barh(np.arange(len(cases)), values, height=.56,
               color=["#637489", "#244d93", "#d89931", "#d65a27", "#d65a27", "#008578"])
    right.set_yticks(range(len(cases)), [label for _, label in cases], fontsize=9)
    right.invert_yaxis()
    right.axvline(0, color="#536170", lw=.8)
    right.margins(x=.25)
    for i, value in enumerate(values):
        label = f"{value:+.2f}%" if np.isfinite(value) else "Invalid"
        right.text(value+5 if np.isfinite(value) and value > 0 else 5, i, label, va="center", fontsize=9)
    right.set_xlabel("Horizontal emittance error (%)")
    right.set_title("QT02   /   All 15 scan points", loc="left", fontweight="bold")
    for ax in (left, right):
        ax.spines[["top", "right"]].set_visible(False)
        ax.set_axisbelow(True)
        ax.grid(axis="y" if ax is left else "x", color="#dfe5e9")
    fig.savefig(root / "half_emittance_chain.png", dpi=150)


def run(output):
    output.mkdir(parents=True, exist_ok=True)
    root = Path(tempfile.mkdtemp(prefix="emit_chain_", dir=output.resolve()))
    print(root, flush=True)
    track(root)
    files = ["vm.json", "workflow.json", "input.sdds", "QL09.out", "QT02.out"]
    hashes = {name: hashlib.sha256((root / name).read_bytes()).hexdigest() for name in files}
    (root / "sha256.json").write_text(json.dumps(hashes, indent=2))
    rows = measure(root)
    report = reconstruct(root, rows)
    plot(root, rows, report)
    print("Saved", root / "report.json", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=Path(tempfile.gettempdir()))
    run(parser.parse_args().output)
