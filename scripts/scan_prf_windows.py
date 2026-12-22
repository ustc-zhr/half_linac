#!/usr/bin/env python3
"""Offline HALF PRF09 signed-moment window sweep on repeated QT02 grid scans."""
import argparse
import csv
from itertools import combinations
import json
from pathlib import Path
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from scripts.diagnose_prf_tails import ImageROI, analyze_beam_image, sideband, transport
from half_linac.src.apps.emit_measure.run_archives import scan_folders
from half_linac.src.apps.emit_measure.matching import TwissTarget, mismatch


WINDOWS = np.arange(8, 61)/4
REF = 4.


def signed_widths(offset, signal, sigma, background_bins, windows=WINDOWS):
    """Integrate complete windows only. No pixel used for background may overlap."""
    pitch = offset[1]-offset[0]
    margin = min(-offset[0], offset[-1]) + pitch/2 - background_bins*pitch
    half = windows*sigma
    weights = signal * np.clip((half[:, None]-np.abs(offset))/pitch+.5, 0., 1.)
    total = weights.sum(1)
    with np.errstate(divide="ignore", invalid="ignore"):
        center = (weights @ offset)/total
        var = (weights @ offset**2)/total - center**2
    valid = ((half <= margin) & (total > 0) & (np.abs(center) < half)
             & (var > 0) & (var <= half**2))
    return np.sqrt(np.where(valid, var, np.nan))


def subtract_line(x, y, count):
    ends = (slice(None, count), slice(-count, None))
    a, b = [np.median(x[s]) for s in ends]
    left, right = [np.median(y[s]) for s in ends]
    return y - (left+(x-a)*(right-left)/(b-a))


def measure(fit):
    result = {}
    x, y = fit.x_projection, fit.y_projection
    cy = y.window_diagnostics["gaussian_center_mm"]
    # Use exactly the same central rows for the strip and sideband comparison.
    half = round(2./(y.axis[1]-y.axis[0]))
    mid = np.argmin(np.abs(y.axis-cy))
    strip = fit.cropped_image[mid-half:mid+half+1].sum(0)
    corrected = sideband(fit.cropped_image.T, y.axis, cy)
    for plane, proj in (("x", x), ("y", y)):
        info = proj.window_diagnostics
        offset = proj.axis-info["gaussian_center_mm"]
        sigma = info["gaussian_sigma_mm"]
        bins = info["background_bins"]
        standard = signed_widths(offset, proj.projection, sigma, bins)
        result[plane, "standard"] = standard
        for n in (3, 4, 5, 6):
            if not np.isclose(standard[WINDOWS == n].item(), info["widths_mm"][str(n)], rtol=1e-10):
                raise ValueError("Window integration differs from the measurement application")
        alternatives = [("edge05", proj.raw_projection, len(offset)//20)]
        if plane == "x":
            alternatives.extend([("edge15", proj.raw_projection, 3*len(offset)//20),
                                 ("strip", strip, bins), ("side", corrected, bins)])
        for label, signal, count in alternatives:
            residual = subtract_line(offset, signal, count)
            result[plane, label] = signed_widths(offset, residual, sigma, count)
    return result


def load_scan(folder):
    meta = json.loads((folder/"metadata.json").read_text())
    if (meta["machine_id"], meta["quad"], meta["flag"], meta["scan_strategy"],
        meta["k1_mode"], meta["k1_unit"], meta["background_status"], meta.get("fit_vmin")) != (
            "half", "QT02", "PRF09", "grid", "absolute", "1/m^2", "Off", None):
        raise ValueError(f"{folder}: expected unthresholded HALF QT02/PRF09 grid without dark subtraction")
    geo = meta["image_geometry"]
    roi = ImageROI(**meta["roi"]) if meta["roi_enabled"] else None
    index = folder/meta["raw_frame_index"]
    records = [json.loads(s) for s in index.read_text().splitlines()]
    saved = np.loadtxt(folder/"scanResults.txt")
    if len(records) != len(saved) or len(records) != meta["k1_steps"]*meta["samples"]:
        raise ValueError(f"Incomplete scan: {folder}")
    results = []
    for r, row in zip(records, saved):
        if r["sample_error"] or not np.isclose(row[0], r["k1"], atol=1e-10, rtol=0):
            raise ValueError(f"Frame index mismatch: {r['file']}")
        with np.load(index.parent/r["file"]) as z:
            raw = z["raw"].reshape(geo["shape"][::-1])
        _, fit = analyze_beam_image(np.flipud(raw) if geo["flip_y"] else raw, extent=geo["extent_mm"],
                                    roi=roi, method="Windowed RMS ±4σ")
        if not fit.valid:
            raise ValueError(f"{r['file']}: {fit.message}")
        result = measure(fit)
        for n in (3, 4, 5, 6):
            if meta["beam_width_method"] == f"Windowed RMS ±{n}σ":
                for j, plane in enumerate("xy", start=1):
                    np.testing.assert_allclose(result[plane, "standard"][WINDOWS == n], row[j], rtol=1e-9)
        results.append(result)
    return meta, saved[:, 0], {key: np.stack([r[key] for r in results]) for key in results[0]}


def solve_grid(design, k, widths, energy):
    """Use every frame at each width. Keep invalid windows as gaps even for adjacent Bmag."""
    rows, twiss = [], {}
    for half, sig in zip(WINDOWS, widths.T):
        count = np.isfinite(sig).sum()
        row = dict(half_sigma=half, frames=count, status="incomplete", bracketed=None,
                   epsilon_n=None, beta_m=None, alpha=None, bmag_previous=None, bmag_4=None,
                   det=None, residual_mm2=None)
        rows.append(row)
        if count != len(k):
            continue
        coeff, _, rank, _ = np.linalg.lstsq(design, sig**2, rcond=None)
        xx, xp, pp = coeff
        det = xx*pp-xp*xp
        pred = design @ coeff
        waist = k[np.argmin(pred)]
        row.update(det=det, residual_mm2=np.sqrt(np.mean((pred-sig**2)**2)),
                   bracketed=bool(k.min() < waist < k.max()))
        if rank < 3 or det <= 0 or xx <= 0:
            row["status"] = "non_physical"
            continue
        eps = np.sqrt(det)
        twiss[half] = TwissTarget(xx/eps, -xp/eps)
        row.update(status="valid", epsilon_n=eps*energy*1e6/510998.95,
                   beta_m=xx/eps, alpha=-xp/eps)
    for i, row in enumerate(rows):
        value = twiss.get(row["half_sigma"])
        if value is None:
            continue
        if i and WINDOWS[i-1] in twiss:
            row["bmag_previous"] = mismatch(value, twiss[WINDOWS[i-1]])
        if REF in twiss:
            row["bmag_4"] = mismatch(value, twiss[REF])
    return rows


def summarize(fits):
    summary = []
    for (plane, method), scans in fits.items():
        for group in zip(*scans):
            valid = [r for r in group if r["status"] == "valid"]
            row = dict(plane=plane, method=method, half_sigma=group[0]["half_sigma"],
                       valid_scans=len(valid), bracketed_scans=sum(r["bracketed"] for r in valid))
            complete = len(valid) == len(scans)
            for field in ("epsilon_n", "beta_m", "alpha", "bmag_previous", "bmag_4"):
                values = [r[field] for r in valid if r[field] is not None]
                have = complete and len(values) == len(scans)
                row[field+"_mean"] = np.mean(values) if have else None
                row[field+"_sd"] = np.std(values, ddof=1) if have else None
            row["epsilon_cv_pct"] = 100*row["epsilon_n_sd"]/row["epsilon_n_mean"] if complete else None
            ts = [TwissTarget(r["beta_m"], r["alpha"]) for r in valid]
            row["bmag_repeat_max"] = max(mismatch(a, b) for a, b in combinations(ts, 2)) if complete else None
            summary.append(row)
    return summary


def write_csv(path, rows):
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def regions(k, widths):
    """Pair the same frames across methods, separating waist and scan endpoints."""
    grid = np.unique(k)
    standard = np.array(widths["x_standard"])
    # The two smallest mean widths at ±4σ define one fixed set across all windows.
    ref = standard[:, :, WINDOWS == REF]
    means = [ref[:, k == key].mean() for key in grid]
    waist = grid[np.argsort(means)[:2]]
    ends = grid[[0, -1]]
    if np.intersect1d(waist, ends).size:
        raise ValueError("No separate interior X waist for the region comparison")
    rows = []
    for label, selected in (("waist", waist), ("endpoints", ends)):
        mask = np.isin(k, selected)
        v = {name: np.asarray(widths["x_"+name])[:, mask] for name in
             ("standard", "edge05", "edge15", "strip", "side")}
        for i, half in enumerate(WINDOWS):
            w = v["standard"][:, :, i]
            rows.append(dict(region=label, half_sigma=half, k1_low=min(selected), k1_high=max(selected),
                             frames=w.size, median_um=1000*np.median(w),
                             growth_vs_4_pct=100*np.median(w/ref[:, mask, 0]-1),
                             edge_change_pct=100*np.median(np.abs(v["edge05"][:, :, i]-v["edge15"][:, :, i])/w),
                             side_change_pct=100*np.median(np.abs(v["side"][:, :, i]/v["strip"][:, :, i]-1))))
    return rows


def run(root, out):
    folders = scan_folders(root, "*_QT02_PRF09")
    if len(folders) < 2:
        raise ValueError("Need at least two scans")
    fits, widths, rows = {}, {}, []
    for i, folder in enumerate(folders, 1):
        print("Reading", folder, flush=True)
        meta, k, values = load_scan(folder)
        config = [meta[s] for s in ("energy_mev", "model_line", "image_geometry", "roi", "roi_enabled")]
        config.append([(f["element_id"], f["value"]) for f in meta["model_snapshot"]["fields"]
                       if f["field_name"] == "K1" and f["status"] == "ok"])
        if i == 1:
            config0, k0 = config, k
            unique, inverse = np.unique(k, return_inverse=True)
            maps = transport(meta, unique)[inverse]
        elif config != config0 or not np.array_equal(k0, k):
            raise ValueError("Scans must share settings, optics and the repeated K1 grid")
        for key, sig in values.items():
            plane, label = key
            j = 0 if plane == "x" else 2
            a, b = maps[:, j, j:j+2].T
            grid = solve_grid(np.column_stack([a*a, 2*a*b, b*b]), k, sig, meta["energy_mev"])
            fits.setdefault(key, []).append(grid)
            widths.setdefault(plane+"_"+label, []).append(sig)
            rows.extend(dict(scan=i, folder=folder.name, plane=plane, method=label, **r) for r in grid)
    out.mkdir(exist_ok=True, parents=True)
    write_csv(out/"fits.csv", rows)
    write_csv(out/"summary.csv", summarize(fits))
    write_csv(out/"regions.csv", regions(k0, widths))
    np.savez_compressed(out/"widths.npz", k1=k0, half_sigma=WINDOWS, **widths)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("out", type=Path)
    args = parser.parse_args()
    run(args.root, args.out)
