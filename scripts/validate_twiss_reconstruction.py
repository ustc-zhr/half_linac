#!/usr/bin/env python3
"""HALF V2.0: paired downstream tracking from a WATCH sample and three Gaussian models."""
import argparse
from copy import deepcopy
import csv
import hashlib
import json
import math
from pathlib import Path
import shutil
import sys
import tempfile
from types import SimpleNamespace

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from scripts import validate_emittance_chain as chain
from half_linac.src.apps.emit_measure import twiss_particle_tracking as tracking
from half_linac.src.apps.emit_measure.matching import TwissTarget, mismatch
from half_linac.src.shared.machine_profile.model_backend import _WAKE_FIELDS

COORDS = ("x", "xp", "y", "yp", "t", "p")
TRAIN = ("PRF06", "PRF07", "PRF08")
CHECKS = ("PRF09", "BENY", "ENY")
SOURCES = ("QT02", "PRF06")


def freeze(folder):
    """Preserve the actual VM route, not the model's default branch."""
    for src, name in ((chain.CONFIG, "workflow.json"), (chain.VM / "halflinac.json", "vm.json")):
        shutil.copyfile(src, folder / name)
    state = json.loads((folder / "vm.json").read_text())
    model = chain.isolated_model(folder, line_name="ALL_ESA")
    if state["usedline"] != model.names:
        raise ValueError("This experiment requires the HALF ALL_ESA route")
    if (int(state["control"]["sdds_beam"].get("sample_interval", 1)) != 1 or
            float(state["control"].get("error_element", {}).get("amplitude", 0)) != 0):
        raise ValueError("Use every particle and a frozen lattice without random magnet errors")
    if float(state["lattice"]["PRF06"].get("L", 0)) != 0:
        raise ValueError("The PRF06 entrance WATCH must coincide with its exit")
    for element in state["lattice"].values():
        for field in _WAKE_FIELDS.intersection(element):
            raw = chain.VM / "elegant" / element[field].strip('"')
            frozen = folder / raw.name
            if not frozen.exists():
                shutil.copyfile(raw, frozen)
            element[field] = str(frozen)
    return model, chain.prepare(model, folder, "vm", vm_state=state, full_line=True)


def load_beam(path):
    data = chain.columns(path, COORDS)
    return np.array([data[k] for k in COORDS], dtype=float)


def write_beam(path, beam):
    import sdds
    if not np.isfinite(beam).all() or np.min(beam[5]) <= 0:
        raise ValueError("Invalid particle coordinates")
    dataset = sdds.SDDS(0)
    dataset.mode = sdds.SDDS_BINARY
    for name, units, values in zip(COORDS, ("m", "", "m", "", "s", "m$be$nc"), beam, strict=True):
        dataset.defineColumn(name, units=units, type=sdds.SDDS_DOUBLE)
        dataset.setColumnValueLists(name, [values.tolist()])
    dataset.save(str(path))


def targets(cov, fits):
    """C and D keep the t,p covariance but remove all cross-plane blocks."""
    independent = np.zeros_like(cov)
    for j in (0, 2, 4):
        independent[j:j+2, j:j+2] = cov[j:j+2, j:j+2]
    result = {"B": cov, "C": independent}
    for name, planes in fits.items():
        measured = independent.copy()
        for axis, j in chain.PLANES:
            fit = planes[axis]
            if not fit.valid:
                raise ValueError(f"{name} {axis} reconstruction failed: {fit.status}")
            measured[j:j+2, j:j+2] = fit.beam_matrix
        result[name] = measured
    return result


def gaussian_samples(beam, covariances, seed):
    """Exactly match finite-sample moments. Factor longitudinal coordinates first."""
    rng = np.random.default_rng(seed)
    z = rng.standard_normal(beam.shape)
    z -= z.mean(axis=1, keepdims=True)
    z = np.linalg.solve(np.linalg.cholesky(np.cov(z, bias=True)), z)
    order = [4, 5, 0, 1, 2, 3]
    center = beam.mean(axis=1, keepdims=True)
    for name, cov in covariances.items():
        scale = np.sqrt(np.diag(cov))
        corr = cov / np.outer(scale, scale)
        u = np.empty_like(z)
        u[order] = np.linalg.cholesky(corr[np.ix_(order, order)]) @ z
        sample = center + u * scale[:, None]
        np.testing.assert_allclose((sample.mean(axis=1)-center[:, 0])/scale, 0, atol=1e-9)
        np.testing.assert_allclose(np.cov(sample, bias=True)/np.outer(scale, scale), corr, atol=1e-9, rtol=0)
        yield name, sample


def preserve_longitudinal(beam, seed):
    """B-long diagnostic: empirical (t,p) and Gaussian residuals for transverse coordinates."""
    center = beam.mean(axis=1, keepdims=True)
    scale = beam.std(axis=1, keepdims=True)
    u = (beam-center)/scale
    # Work on standardized coordinates to avoid the disparate scales of t and p.
    design = np.column_stack((np.ones(beam.shape[1]), u[4:].T))
    q, _ = np.linalg.qr(design)
    linear = (u[:4] @ q) @ q.T
    residual = u[:4] - linear
    z = np.random.default_rng(seed).standard_normal(beam.shape)[2:]
    z -= (z @ q) @ q.T
    z = np.linalg.solve(np.linalg.cholesky(np.cov(z, bias=True)), z)
    sample = beam.copy()
    sample[:4] = center[:4] + scale[:4]*(linear + np.linalg.cholesky(np.cov(residual, bias=True)) @ z)
    np.testing.assert_allclose(np.cov(sample, bias=True)/(scale @ scale.T), np.corrcoef(beam), atol=1e-9, rtol=0)
    return sample


def image(context, path, screen):
    geom = chain.resolve_element_image_geometry(context, screen, "vm")
    data, count = chain.image_widths(path, geom)
    if None in data["image"]:
        raise ValueError(f"No valid RMS at {screen}")
    return np.array(data["image"])*1e-3, count


def reconstruct(folder, model, state, pc, count):
    """Measure simulated images. No held-out screen enters any reconstruction."""
    context = chain.load_app_context("emit_measure", machine_id="half", control_backend="vm")
    workflow = json.loads((folder / "workflow.json").read_text())
    fits = {src: {} for src in SOURCES}
    measurements = []
    for screen in ("PRF07", "PRF08"):
        preset = next(p for p in workflow["presets"] if p["quad"] == "QT02" and p["flag"] == screen)
        grid = preset["scan"]["quadrupole"]
        if (grid["mode"], grid["unit"]) != ("absolute", "1/m^2"):
            raise ValueError("Expected absolute K1 grid")
        points = []
        for i, k1 in enumerate(np.linspace(grid["low"], grid["high"], grid["steps"])):
            run = folder / f"scan_{screen}_{i:02d}"
            chain.track_segment(model, state, run, "QT02", [screen], k1, pc)
            mat = chain.columns(run/"point.mat", ("ElementName", "R11", "R12", "R33", "R34"))
            if mat["ElementName"][-1] != screen:
                raise ValueError("Incorrect scan boundary")
            widths, inside = image(context, run/(screen+".out"), screen)
            slopes = [[mat[k][-1] for k in pair] for pair in (("R11", "R12"), ("R33", "R34"))]
            points.append(dict(screen=screen, k1=k1, rms_m=widths.tolist(), in_frame=inside/count, slopes=slopes))
        measurements.extend(points)
        groups = {"D-"+screen: points}
        if screen == "PRF07":
            groups["D-contained"] = [p for p in points if p["in_frame"] == 1]
        for label, group in groups.items():
            if len(group) < 3:
                raise ValueError(f"Too few scan points for {label}")
            fits["QT02"][label] = {
                axis: chain.reconstruct_beam_matrix([p["slopes"][j] for p in group],
                                                    [p["rms_m"][j] for p in group])
                for j, axis in enumerate("xy")}

    preset = workflow["multi_screen"]["presets"][0]
    if preset["reference"] != TRAIN[0] or tuple(preset["screens"][:3]) != TRAIN:
        raise ValueError("Expected PRF06–08 training screens")
    override = {n: {"K1": float(e["K1"])} for n, e in state["lattice"].items() if "K1" in e}
    model.backend.energy_mev = chain.MASS_MEV*(math.hypot(pc, 1)-1)
    optics = chain.build_multi_screen_optics(model.backend, TRAIN[0], TRAIN, lattice_overrides=override)
    samples = []
    # PRF08 is not a CHECK marker in the full-line run. Get all three images from
    # the same nominal restart and verify PRF06 against the original WATCH.
    run = folder/"nominal"
    chain.track_segment(model, state, run, "QT02", TRAIN, override["QT02"]["K1"], pc)
    np.testing.assert_allclose(chain.particles(run/"PRF06.out"), chain.particles(folder/"PRF06.out"), atol=1e-14)
    for screen in TRAIN:
        widths, inside = image(context, run/(screen+".out"), screen)
        samples.append(chain.BeamSizeSample(screen, *widths))
        measurements.append(dict(screen=screen, k1=None, rms_m=widths.tolist(), in_frame=inside/count))
    data = chain.MultiScreenAcquisition(TRAIN, 1, tuple(samples)).aggregate()
    multi = chain.reconstruct_multi_screen_measurement(optics, data)
    fits["PRF06"]["D-multi"] = dict(x=multi.x, y=multi.y)
    (folder/"measurements.json").write_text(json.dumps(measurements, indent=2))
    return fits


def restart(state, source, pc, charge):
    """Resume at the quadrupole entrance or after the zero-length reference screen."""
    segment = deepcopy(state)
    line = [n for n in segment["usedline"] if not n.startswith("CHECK_")]
    start = line.index(source) + int(source == "PRF06")
    segment["usedline"] = ["C", *line[start:]]
    lattice, control = segment["lattice"], segment["control"]
    lattice["C"]["TOTAL"] = str(charge)
    control["sdds_beam"]["input"] = '"beam.sdds"'
    setup = control["run_setup"]
    setup["p_central"] = str(pc)
    for key in ("magnets", "bpm_centroid"):
        setup.pop(key, None)
    for key in ("twiss_output", "matrix_output"):
        control.pop(key, None)
    return segment


def track(folder, model, state, sample, source, case, seed):
    """Use V1 tracking and preserve the full 6D input covariance at the chosen boundary."""
    with tempfile.TemporaryDirectory(dir=folder) as dirname:
        run = Path(dirname)
        write_beam(run/"beam.sdds", sample)
        # The reference section is a suffix of the model, with a local charge marker.
        segment = SimpleNamespace(backend=model.backend, names=state["usedline"])
        cen, sig = tracking.run_particle_tracking(segment, state, run, lambda: False)
        charge = chain.columns(run/"tracking.cen", ("Charge",))["Charge"][1]
    np.testing.assert_allclose(charge, float(state["lattice"]["C"]["TOTAL"]), atol=0, rtol=1e-10)
    if cen["Particles"][1] != sample.shape[1]:
        raise ValueError("Reference particle count changed")
    np.testing.assert_allclose(sig[1, :4, :4], np.cov(sample[:4], bias=True), rtol=1e-8, atol=1e-20)
    rows = []
    for i in range(1, len(sig)):
        for axis, j in chain.PLANES:
            value = tracking._moments(sig[i, j:j+2, j:j+2], cen["pCentral"][i])
            if value["beta"] is None:
                raise ValueError(f"Invalid moments at {cen['ElementName'][i]} for {case}")
            rows.append(dict(source=source, case=case, seed=seed, plane=axis, index=i-1,
                             element="reference" if i == 1 else cen["ElementName"][i],
                             s_m=cen["s"][i], count=cen["Particles"][i], **value))
    return rows


def compare(predicted, baseline):
    if len(predicted) != len(baseline):
        raise ValueError("Missing comparison rows")
    for row, ref in zip(predicted, baseline):
        if any(row[k] != ref[k] for k in ("source", "plane", "element", "index", "s_m")):
            raise ValueError("Incompatible reference and prediction boundaries")
        for key in ("rms_mm", "norm_um"):
            row[key+"_error"] = row[key]/ref[key]-1
        row["bmag_minus_one"] = max(0., mismatch(TwissTarget(row["beta"], row["alpha"]),
                                                  TwissTarget(ref["beta"], ref["alpha"]))-1)


def summarize(rows):
    summary = {}
    for row in rows:
        if row["element"] not in ("reference", *CHECKS):
            continue
        key = (row["source"], row["element"], row["plane"], row["case"])
        summary.setdefault(key, []).append(row)
    result = []
    for (source, element, plane, case), data in summary.items():
        item = dict(source=source, element=element, plane=plane, case=case, trials=len(data),
                    min_particles=min(r["count"] for r in data))
        for key in ("rms_mm", "norm_um", "rms_mm_error", "norm_um_error", "bmag_minus_one"):
            values = [r[key] for r in data]
            item[key] = float(np.mean(values))
            item[key+"_std"] = float(np.std(values, ddof=1)) if len(values) > 1 else None
        result.append(item)
    return result


def save_csv(path, rows):
    with path.open("w", newline="") as out:
        writer = csv.DictWriter(out, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def plot(folder, summary):
    from matplotlib.figure import Figure

    fig = Figure(figsize=(12, 4.6), layout="constrained")
    left, right = fig.subplots(1, 2, gridspec_kw={"width_ratios": [1, 1.32]})
    p = load_beam(folder/"PRF06.out")[5]
    z = (p-p.mean())/p.std()
    x = np.linspace(-16, 5, 501)
    left.hist(z, bins=np.arange(-16, 5.2, .2), density=True, color="#244d93", label="VM particles")
    left.plot(x, np.exp(-.5*x*x)/np.sqrt(2*np.pi), color="#d65a27", lw=2, label="Gaussian")
    left.set(yscale="log", ylim=(1e-4, 2), xlim=(-16, 5), xlabel="Momentum offset (standard deviations)",
             ylabel="Probability density")
    left.set_title("PRF06   /   Input momentum", loc="left", fontweight="bold")
    left.legend(loc="upper left", frameon=False)
    cases = [("B", "B   Full Gaussian", "#244d93"), ("C", "C   Independent planes", "#6696bc"),
             ("D-multi", "D   Three screens", "#d65a27"), ("B-long", "B-long   VM (t, p)", "#008578")]
    errors = {(r["case"], r["element"]): 100*r["rms_mm_error"] for r in summary
              if r["source"] == "PRF06" and r["plane"] == "x"}
    for i, (key, label, color) in enumerate(cases):
        values = [errors[key, name] for name in CHECKS]
        bars = right.bar(np.arange(3)+(i-1.5)*.223, values, .205, color=color, label=label)
        right.bar_label(bars, labels=[f"{v:+.2f}" for v in values], padding=3, fontsize=8)
    right.set_xticks(range(3), ["PRF09", "BENY exit", "ENY"])
    right.set(ylabel="Horizontal RMS error vs. VM particles (%)", ylim=(-17, 17))
    right.axhline(0., color="#536170", lw=.8)
    right.legend(frameon=False, ncol=2, loc="upper left", fontsize=9)
    right.set_title("PRF06   /   Downstream prediction", loc="left", fontweight="bold")
    for ax in (left, right):
        ax.spines[["top", "right"]].set_visible(False)
        ax.set_axisbelow(True)
        ax.grid(axis="y", color="#dfe5e9")
    fig.savefig(folder/"half_twiss_reconstruction.png", dpi=150)


def run(output, trials=10, seed=42):
    output.mkdir(exist_ok=True, parents=True)
    folder = Path(tempfile.mkdtemp(prefix="twiss_v20_", dir=output.resolve()))
    print("Output", folder, flush=True)
    model, state = freeze(folder)
    cen = chain.columns(folder/"check.cen", ("ElementName", "pCentral", "Charge", "Particles"))
    full = chain.columns(folder/"check.sig", ("ElementName", "Sx", "Sy", "enx", "eny"))
    q = cen["ElementName"].index("CHECK_QT02")
    print("Reconstructing image RMS measurements", flush=True)
    fits = reconstruct(folder, model, state, cen["pCentral"][q], cen["Particles"][q])
    inputs = ["vm.json", "input.sdds", "workflow.json", "QT02.out", "PRF06.out"]
    inputs.extend(p.name for p in folder.glob("*.sdds") if p.name != "input.sdds")
    report = dict(seeds=list(range(seed, seed+trials)), coordinates=COORDS,
                  elegant=next(line.split(",")[0] for line in (folder/"check.log").read_text().splitlines()
                               if "This is elegant" in line),
                  sha256={n: hashlib.sha256((folder/n).read_bytes()).hexdigest() for n in inputs},
                  sources={})
    rows = []
    for source in SOURCES:
        i = cen["ElementName"].index("CHECK_"+source)
        pc, charge = cen["pCentral"][i], cen["Charge"][i]
        segment = restart(state, source, pc, charge)
        sample = load_beam(folder/(source+".out"))
        if sample.shape[1] != cen["Particles"][i]:
            raise ValueError("Incomplete reference WATCH")
        cov = np.cov(sample, bias=True)
        cases = targets(cov, fits[source])
        meta = report["sources"][source] = dict(pc=pc, charge_C=charge, count=sample.shape[1],
            mean=sample.mean(axis=1).tolist(), covariances={k:v.tolist() for k,v in cases.items()})
        baseline = track(folder, model, segment, sample, source, "A", None)
        compare(baseline, baseline)
        rows.extend(baseline)
        # Keep restart offsets distinct from reconstruction errors, especially after ISR.
        meta["restart_checks"] = []
        for row in baseline:
            if row["element"] in CHECKS:
                j = full["ElementName"].index(row["element"])
                axis = row["plane"]
                offset = row["rms_mm"]/(full["S"+axis][j]*1e3)-1
                if row["element"] == "PRF09" and abs(offset) > 1e-8:
                    raise ValueError("A restart does not reproduce the full-line PRF09 beam")
                meta["restart_checks"].append(dict(element=row["element"], plane=axis, rms_error=offset,
                    emittance_error=row["norm_um"]/(full["en"+axis][j]*1e6)-1))
        meta["covariances"]["B-long"] = cov.tolist()
        for trial in report["seeds"]:
            print(source, "seed", trial, flush=True)
            samples = dict(gaussian_samples(sample, cases, trial))
            samples["B-long"] = preserve_longitudinal(sample, trial)
            for label, synthetic in samples.items():
                predicted = track(folder, model, segment, synthetic, source, label, trial)
                compare(predicted, baseline)
                rows.extend(predicted)
    save_csv(folder/"profiles.csv", rows)
    report["summary"] = summarize(rows)
    save_csv(folder/"summary.csv", report["summary"])
    (folder/"report.json").write_text(json.dumps(report, allow_nan=False, indent=2))
    plot(folder, report["summary"])
    return folder


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=Path(tempfile.gettempdir()))
    parser.add_argument("--trials", type=int, default=10)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    if args.trials < 1 or args.seed < 0:
        parser.error("trials must be positive and seed must be non-negative")
    run(args.output, args.trials, args.seed)
