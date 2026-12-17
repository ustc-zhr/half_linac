#!/usr/bin/env python3
"""Offline PRF tail diagnostics on a HALF quad scan with raw frame archives."""
import argparse
import csv
import json
from pathlib import Path
import sys
import tempfile

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from scripts.check_emittance_matching import isolated_model
from scripts.prf_tail_models import MODELS, SOFT_SCALE, Profiles, blur_equivalence, validate, fit_profiles
from half_linac.src.shared.beam_diagnostics import ImageROI, analyze_beam_image
from half_linac.src.apps.emit_measure.measurement_service import solve_beam_matrix


WINDOWS = (3, 4, 5, 6)
CHANNELS = {"x": 8., "y": 2., "y_side": 2.}  # fixed half-fields in mm for model comparison


def sideband(image, axis, center):
    """Same-row reference from two equal-width bands, without clipping."""
    pitch = axis[1]-axis[0]
    mid = int(np.argmin(np.abs(axis-center)))
    half, gap = round(2/pitch), round(4/pitch)
    width = 2*half+1
    left, right = mid-gap-width, mid+gap+1
    if left < 0 or right+width > len(axis):
        raise ValueError("ROI does not contain both X reference bands at 4–8 mm")
    main = image[:, mid-half:mid+half+1].sum(1)
    a = image[:, left:left+width].sum(1)
    b = image[:, right:right+width].sum(1)
    return main - (a+b)/2


def metrics(axis, signal, sigma):
    """Signed integrals in both wings relative to ±3σ, and fractional-bin RMS."""
    pitch = axis[1]-axis[0]
    radius = np.abs(axis)/sigma
    core = signal[radius < 3].sum()
    if core <= 0 or min(-axis[0], axis[-1]) < 6*sigma:
        raise ValueError("Missing positive core or incomplete ±6σ window")
    row = dict(core=float(core))
    for lo, hi in ((3, 4), (4, 5), (5, 6), (3, 6)):
        mask = (radius >= lo) & (radius < hi)
        left = signal[mask & (axis < 0)].sum()
        right = signal[mask & (axis > 0)].sum()
        row[f"wing_{lo}_{hi}_pct"] = 100*(left+right)/core
        if lo == 3 and hi == 6:
            row.update(minus_pct=100*left/core, plus_pct=100*right/core,
                       asymmetry_pp=100*(right-left)/core)
    for n in WINDOWS:
        weight = signal*np.clip((n*sigma-np.abs(axis))/pitch+.5, 0., 1.)
        if weight.sum() <= 0:
            raise ValueError(f"Invalid signed integral at ±{n}σ")
        center = np.average(axis, weights=weight)
        var = np.average((axis-center)**2, weights=weight)
        if not 0 < var <= (n*sigma)**2:
            raise ValueError(f"Invalid signed variance at ±{n}σ")
        row[f"rms_{n}_mm"] = float(np.sqrt(var))
    return row


def read_frames(directory, meta):
    if (meta["machine_id"] != "half" or meta["k1_mode"] != "absolute"
            or meta["k1_unit"] != "1/m^2" or meta["background_status"] != "Off"
            or meta.get("fit_vmin") is not None):
        raise ValueError("Expected a HALF absolute K1 scan without background subtraction or vmin")
    index = directory/meta["raw_frame_index"]
    geo = meta["image_geometry"]
    roi = ImageROI(**meta["roi"]) if meta["roi_enabled"] else None
    records = [json.loads(s) for s in index.read_text().splitlines()]
    rows, curves, skipped = [], {name: [] for name in CHANNELS}, []
    for record in records:
        if record.get("sample_error"):
            skipped.append(record["file"])
            continue
        with np.load(index.parent/record["file"]) as frame:
            raw = frame["raw"].reshape(geo["shape"][::-1])
        _, fit = analyze_beam_image(np.flipud(raw) if geo["flip_y"] else raw,
                                    extent=geo["extent_mm"], roi=roi, method="Windowed RMS ±4σ")
        if not fit.valid:
            raise ValueError(f"{record['file']}: {fit.message}")
        x, y = fit.x_projection, fit.y_projection
        side = sideband(fit.cropped_image, x.axis, x.window_diagnostics["gaussian_center_mm"])
        for name, projection, signal in (("x", x, x.projection), ("y", y, y.projection), ("y_side", y, side)):
            info = projection.window_diagnostics
            center, sigma = info["gaussian_center_mm"], info["gaussian_sigma_mm"]
            offset = projection.axis-center
            values = metrics(offset, signal, sigma)
            rows.append(dict(channel=name, file=record["file"], k1=record["k1"], sample=record["sample"],
                             center_mm=center, sigma_mm=sigma, pitch_mm=offset[1]-offset[0], **values))
            pitch = offset[1]-offset[0]
            half = int(CHANNELS[name]/pitch)
            axis = np.arange(-half, half+1)*pitch
            if axis[-1] < 6*sigma or min(-offset[0], offset[-1]) < axis[-1]:
                raise ValueError(f"{record['file']} {name}: field does not cover the comparison interval")
            aligned = np.interp(axis, offset, signal)
            if aligned.sum() <= 0:
                raise ValueError("Invalid profile area")
            curves[name].append(aligned/aligned.sum())
    if not rows:
        raise ValueError("No usable archived frames")
    return rows, curves, skipped


def transport(meta, keys):
    fields = [f for f in meta["model_snapshot"]["fields"] if f["field_name"] == "K1"]
    if not fields or any(f["status"] != "ok" or not np.isfinite(f["value"]) for f in fields):
        raise ValueError("Missing or invalid archived quadrupole settings")
    snapshot = {f["element_id"]: {"K1": f["value"]} for f in fields}
    with tempfile.TemporaryDirectory(prefix="prf_optics_") as tmp:
        model = isolated_model(tmp, line_name=meta["model_line"])
        maps = [model.backend.get_map(meta["quad"], meta["flag"], k1=float(k), lattice_overrides=snapshot,
                                      seq="ent2exit", twiss_only=True) for k in keys]
    return np.asarray(maps)


def summarize(rows, curves, matrix, energy):
    keys = np.array([r["k1"] for r in rows])
    unique, indices = np.unique(keys, return_inverse=True)
    axis = np.arange(-(len(curves[0])//2), len(curves[0])//2+1)*rows[0]["pitch_mm"]
    summaries, signals = [], []
    curves = np.asarray(curves)
    for i, k in enumerate(unique):
        group = [r for r, j in zip(rows, indices) if j == i]
        summary = dict(channel=group[0]["channel"], k1=k, count=len(group))
        for field in ("sigma_mm", "center_mm", "wing_3_6_pct", "minus_pct", "plus_pct", "asymmetry_pp",
                      *(f"rms_{n}_mm" for n in WINDOWS)):
            v = np.array([r[field] for r in group])
            summary[field] = float(np.median(v))
            summary[field+"_range"] = float(np.ptp(v))
        summaries.append(summary)
        signals.append(np.mean(curves[indices == i], axis=0))
    guide = np.array([s["sigma_mm"] for s in summaries])
    data = Profiles(unique, matrix, axis, np.array(signals), guide)
    a, b = matrix[indices].T
    design = np.column_stack([a*a, 2*a*b, b*b])
    twiss = {}
    for field in ("sigma_mm", *(f"rms_{n}_mm" for n in WINDOWS)):
        sig = np.array([r[field] for r in rows])
        fit = solve_beam_matrix(design, keys, sig**2, energy)
        twiss[field] = dict(status=fit.status, beta=fit.beta, alpha=fit.alpha, median_mm=np.median(sig),
                            epsilon_mm_mrad=np.sqrt(fit.determinant) if fit.status == "valid" else None)
    statistics = {}
    for field in ("wing_3_6_pct", "minus_pct", "plus_pct", "asymmetry_pp",
                  "wing_3_4_pct", "wing_4_5_pct", "wing_5_6_pct", "center_mm", "sigma_mm"):
        v = np.array([r[field] for r in rows])
        statistics[field] = dict(percentiles_5_50_95=np.percentile(v, [5, 50, 95]).tolist(),
                                 positive_frames=int((v > 0).sum()))
    statistics["repeat_range_pp"] = float(np.median([r["wing_3_6_pct_range"] for r in summaries]))
    return summaries, data, twiss, statistics


def write_csv(path, rows):
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def run(directory, out):
    meta = json.loads((directory/"metadata.json").read_text())
    rows, curves, skipped = read_frames(directory, meta)
    if out.resolve() == directory.resolve():
        raise ValueError("Choose a separate directory for diagnostics")
    keys = np.unique([r["k1"] for r in rows])
    maps = transport(meta, keys)
    out.mkdir(parents=True, exist_ok=True)
    write_csv(out/"frames.csv", rows)
    report = dict(scan=directory.name, line=meta["model_line"], quad=meta["quad"], screen=meta["flag"],
                  soft_scale=SOFT_SCALE, skipped=skipped, channels={})
    groups, scores, arrays = [], [], {}
    for name in CHANNELS:
        frames = [r for r in rows if r["channel"] == name]
        j = 0 if name == "x" else 2
        summaries, data, twiss, stats = summarize(frames, curves[name], maps[:, j, j:j+2], meta["energy_mev"])
        groups.extend(summaries)
        arrays.update({name+"_"+key: val for key, val in vars(data).items()})
        summary = dict(twiss=twiss, frames=len(frames), settings=len(keys), statistics=stats,
                       validation={}, all_data={})
        report["channels"][name] = summary
        for scheme in ("blocked", "interleaved"):
            results, preds = validate(data, scheme)
            summary["validation"][scheme] = results
            for model, result in results.items():
                print(name, scheme, model, {k: round(v, 4) for k, v in result["means"].items()}, flush=True)
                arrays[f"{name}_{scheme}_{model}"] = preds[model]
                for fold, info in enumerate(result["folds"]):
                    for i in np.flatnonzero(np.isin(keys, info["test_k1"])):
                        scores.append(dict(channel=name, scheme=scheme, fold=fold, model=model, k1=keys[i],
                                           **{key: v[i] for key, v in result["scores"].items()}))
        for model in MODELS:
            _, info = fit_profiles(data, model, np.ones(len(keys), dtype=bool))
            summary["all_data"][model] = info
        summary["blur_equivalence"] = blur_equivalence(data.transfer, summary["all_data"]["B"])
        if name == "y":
            summary["blocked_weight_check"] = {}
            for soft_scale in (5e-5, 1e-3):
                check, _ = validate(data, "blocked", soft_scale)
                summary["blocked_weight_check"][str(soft_scale)] = {m: r["means"] for m, r in check.items()}
    write_csv(out/"repeatability.csv", groups)
    write_csv(out/"validation.csv", scores)
    np.savez_compressed(out/"profiles.npz", **arrays)
    (out/"report.json").write_text(json.dumps(report, indent=2, allow_nan=False)+"\n")


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--scan-dir", type=Path, required=True)
    cli.add_argument("--output", type=Path, required=True)
    args = cli.parse_args()
    run(args.scan_dir, args.output)
