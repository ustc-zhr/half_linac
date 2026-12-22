#!/usr/bin/env python3
"""V1.6 offline PRF09 horizontal repeatability and QT06 screen-check sensitivity."""
import argparse
from concurrent.futures import ProcessPoolExecutor
import csv
from datetime import datetime
import hashlib
import json
from pathlib import Path
import sys
import tempfile

import numpy as np
from scipy.special import ndtr

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from half_linac.src.apps.emit_measure.run_archives import scan_folders
from scripts.scan_prf_windows import ImageROI, analyze_beam_image, subtract_line, signed_widths

SCANS = {
    "20261214": ("789compare-y", ("160541",)),
    "20261217": ("20261217_windowRMS", ("191446", "191811", "192106", "192354")),
    "20261218": ("20261218", ("122014", "122458", "123150", "123538",
                              "124112", "124444", "125622", "125949")),
}
ASSETS = ROOT/"docs/analysis/assets"
METHODS = ("gaussian", "rms3", "rms4", "rms5", "rms6", "edge05", "edge15")
DARK = "PRF09_background_20261218_122559"
BAND = (.60, .80)


def inputs(root):
    tasks = []
    for day, (subdir, times) in SCANS.items():
        for time in times:
            folder, = scan_folders(root/subdir, f"{day}_{time}_*_QT02_PRF09")
            tasks.append((day, time, folder))
    return tasks


def widths(raw, geo, roi, dark):
    image = np.flipud(raw) if geo["flip_y"] else raw
    args = dict(extent=geo["extent_mm"], background=dark, roi=roi)
    _, g = analyze_beam_image(image, method="Gaussian fit", **args)
    _, w = analyze_beam_image(image, method="Windowed RMS ±4σ", **args)
    if not g.valid or not w.valid:
        raise ValueError(f"Invalid archived frame: {g.message}, {w.message}")
    x = w.x_projection
    info = x.window_diagnostics
    values = dict(gaussian=float(g.sigx_mm))
    for n in range(3, 7):
        values[f"rms{n}"] = info["widths_mm"][str(n)]
    # Change just the width of the end regions used to fit a linear background.
    offset = x.axis-info["gaussian_center_mm"]
    for method, bins in (("edge05", len(offset)//20), ("edge15", len(offset)*3//20)):
        residual = subtract_line(offset, x.raw_projection, bins)
        rms = signed_widths(offset, residual, info["gaussian_sigma_mm"], bins, np.array([4.]))
        values[method] = float(rms[0])
    return values


def read_scan(task):
    day, time, folder = task
    meta = json.loads((folder/"metadata.json").read_text())
    expected = dict(machine_id="half", backend="real", quad="QT02", flag="PRF09", model_line="ALL_DUMP",
                    k1_mode="absolute", k1_unit="1/m^2", scan_strategy="grid", samples=3, fit_vmin=None,
                    beam_size_source="local_fit", roi_enabled=True)
    if any(meta[k] != v for k, v in expected.items()):
        raise ValueError(f"Unexpected archive settings in {folder}")
    geo = meta["image_geometry"]
    roi = ImageROI(**meta["roi"])
    dark = None
    if day == "20261218":
        dark_meta = json.loads((folder.parent/(DARK+".json")).read_text())
        if dark_meta["flag_id"] != "PRF09" or dark_meta["pixel_shape"] != geo["shape"]:
            raise ValueError("Incompatible dark image")
        dark = np.load(folder.parent/(DARK+".npy"))
        if geo["flip_y"]:
            dark = np.flipud(dark)
    if meta["background_status"] not in ("Off", "Applied") or (
            meta["background_status"] == "Applied" and dark is None):
        raise ValueError("Missing archived background")
    index = folder/meta["raw_frame_index"]
    records = [json.loads(line) for line in index.read_text().splitlines()]
    saved = np.loadtxt(folder/"scanResults.txt")
    with (folder/"beam_sizes.csv").open() as stream:
        log = list(csv.DictReader(stream))
    if not len(log) == len(records) == len(saved) == 3*meta["k1_steps"]:
        raise ValueError("Incomplete archive")
    grid = np.linspace(meta["k1_from"], meta["k1_end"], meta["k1_steps"])
    np.testing.assert_allclose(saved[:, 0], np.repeat(grid, 3), rtol=0, atol=1e-10)
    method = {"Gaussian fit": "gaussian", **{f"Windowed RMS ±{i}σ": f"rms{i}" for i in range(3, 7)}}
    result = []
    for i, (record, beam, row) in enumerate(zip(records, log, saved, strict=True)):
        if (record["sample_error"] or record["fit_status"] != "valid" or
                record["sample"] != i % 3+1 or int(beam["sample"]) != record["sample"]):
            raise ValueError("Invalid sample sequence")
        np.testing.assert_allclose([record["k1"], float(beam["k1"])], row[0], atol=1e-10, rtol=0)
        with np.load(index.parent/record["file"]) as frame:
            raw = frame["raw"].reshape(geo["shape"][::-1])
        off = widths(raw, geo, roi, None)
        on = widths(raw, geo, roi, dark) if dark is not None else {}
        original = on if meta["background_status"] == "Applied" else off
        np.testing.assert_allclose([original[method[meta["beam_width_method"]]], float(beam["local_sigx_mm"])],
                                   row[1], rtol=1e-8, atol=0)
        result.append(dict(day=day, scan=time, k1=float(row[0]), sample=record["sample"],
                           timestamp=beam["sample_time"], digest=hashlib.sha256(raw.tobytes()).hexdigest(),
                           **off, **{"dark_"+k: v for k, v in on.items()}))
    print(folder.name, len(result), flush=True)
    return result


def replay(root, jobs):
    with ProcessPoolExecutor(max_workers=jobs) as pool:
        rows = [row for scan in pool.map(read_scan, inputs(root)) for row in scan]
    if len(set(r["digest"] for r in rows)) != len(rows):
        raise ValueError("Duplicate raw image detected")
    return rows


def triplets(rows, method):
    """Keep each scan and each K1 separate, including when settings repeat across scans."""
    if not rows or len(rows) % 3:
        raise ValueError("Need complete triplets")
    keys = set()
    for i in range(0, len(rows), 3):
        group = rows[i:i+3]
        key = (group[0]["day"], group[0]["scan"], group[0]["k1"])
        if (key in keys or any((r["day"], r["scan"], r["k1"]) != key for r in group)
                or [r["sample"] for r in group] != [1, 2, 3]):
            raise ValueError("Mixed or duplicate triplet")
        keys.add(key)
    x = np.asarray([r[method] for r in rows], dtype=float).reshape(-1, 3)
    if not np.isfinite(x).all() or np.any(x <= 0):
        raise ValueError("Invalid width")
    return x


def scatter(x):
    """Sample SD of log width within each triplet, pooled by degrees of freedom."""
    log = np.log(x)
    return 100*np.std(log, axis=1, ddof=1)


def describe(x, ref):
    sd = scatter(x)
    return dict(pooled_pct=float(np.sqrt(np.mean(sd**2))), median_pct=float(np.median(sd)),
                p90_pct=float(np.percentile(sd, 90)), above_one=int(sum(sd > 1)),
                shift_pct=float(np.median(100*(x/ref-1))),
                p95_abs_shift_pct=float(np.percentile(100*np.abs(x/ref-1), 95)))


def revisit(x):
    """Compare adjacent scans of the same condition, taking the first N frames at each K1."""
    pairs = np.log(x).reshape(-1, 2, 21, 3)
    report = {}
    for n in (1, 2, 3):
        means = pairs[..., :n].mean(axis=-1)
        delta = (means[:, 1]-means[:, 0]).ravel()*100
        report[str(n)] = dict(pairs=len(delta), rms_pct=float(np.sqrt(np.mean(delta**2))),
                              median_abs_pct=float(np.median(abs(delta))),
                              p90_abs_pct=float(np.percentile(abs(delta), 90)))
    return report


def summarize(rows):
    stats, points = {}, []
    for day in SCANS:
        frames = [r for r in rows if r["day"] == day]
        data = {k: triplets(frames, k) for k in METHODS}
        ref = data["rms4"]
        times = np.array([datetime.fromisoformat(r["timestamp"]).timestamp() for r in frames]).reshape(-1, 3)
        if not (np.diff(times, axis=1) > 0).all():
            raise ValueError("Non-increasing sample times")
        widths = np.exp(np.mean(np.log(ref), axis=1))
        selected = (widths >= BAND[0]) & (widths <= BAND[1])
        if day != "20261214" and selected.any():
            raise ValueError("Unexpected wide beam in the narrow scans")
        stats[day] = record = dict(frames=len(frames), groups=len(widths),
                                   width_range_mm=[float(widths.min()), float(widths.max())],
                                   intervals_s=np.percentile(np.diff(times, axis=1), [0, 50, 100]).tolist(),
                                   methods={k: describe(x, ref) for k, x in data.items()})
        if day == "20261214":
            if selected.sum() < 2:
                raise ValueError("Insufficient wide-beam data")
            sd = scatter(ref[selected])
            samples = np.random.default_rng(1616).choice(sd**2, (10000, len(sd)))
            stats["band"] = dict(groups=len(sd), range_mm=BAND,
                                 methods={k: describe(x[selected], ref[selected]) for k, x in data.items()},
                                 bootstrap_pct=np.percentile(np.sqrt(samples.mean(axis=1)), [2.5, 97.5]).tolist(),
                                 leave_one_out_pct=np.sqrt((sum(sd**2)-sd**2)/(len(sd)-1)).tolist())
        else:
            grid = np.array([r["k1"] for r in frames[::3]]).reshape(-1, 21)
            if not (grid == grid[0]).all():
                raise ValueError("Mismatched K1 grids")
            delays = np.diff(times.reshape(-1, 2, 21, 3), axis=1)
            record["revisit_delay_s"] = np.percentile(delays, [0, 50, 100]).tolist()
            record["revisit"] = {k: revisit(x) for k, x in data.items()}
        if day == "20261218":
            record["dark"] = {k: describe(triplets(frames, "dark_"+k), x) for k, x in data.items()}
        for i, f in enumerate(frames[::3]):
            point = dict(day=day, scan=f["scan"], k1=f["k1"], in_band=bool(selected[i]))
            for k, x in data.items():
                point[k+"_mm"] = float(np.exp(np.mean(np.log(x[i]))))
                point[k+"_sd_pct"] = float(scatter(x[i:i+1])[0])
            points.append(point)
    return stats, points


def forecast(log_margin, unsafe, slope, sigma, n_base, n_final):
    """Transfer a hypothetical noise scale only. No camera or beam calibration transfer."""
    if not np.isfinite([sigma, slope]).all() or min(n_base, n_final, sigma, slope) <= 0:
        raise ValueError("Invalid noise or frame budget")
    if not unsafe.any() or unsafe.all():
        raise ValueError("Need both sides of the limit")
    se = sigma*np.sqrt(1/n_base+1/n_final)
    accept = ndtr(log_margin/(slope*se))
    return dict(baseline=n_base, final=n_final, single_pct=float(100*sigma), ratio_sd_pct=float(100*se),
                miss_pct=float(100*accept[unsafe].mean()), reject_pct=float(100*(1-accept[~unsafe].mean())))


def transfer(band, points):
    source = ASSETS/"half_matching_dump_screens"
    v15 = json.loads(source.with_suffix(".json").read_text())
    with source.with_name(source.name+"_diagnostics.csv").open() as stream:
        test = [r for r in csv.DictReader(stream) if r["group"] == "test"]
    diag = v15["diagnostics"]
    baseline, = [r["current"] for r in v15["reference"] if r["bias"] == 0.]
    screen = diag["screens"]["PRF09"]
    slope, offset = screen["fit"]["slope"], screen["fit"]["offset"]
    unsafe = np.array([float(r["peak_mm"]) > 1.05*baseline["peak_mm"] for r in test])
    if len(test) != diag["test"] or int(sum(unsafe)) != diag["excess"]:
        raise ValueError("Unexpected V1.5 sample")
    change = np.log([float(r["PRF09"])/baseline["PRF09"] for r in test])
    margin = np.log(1.05)-offset-slope*change

    def assess(sigma, n=12, m=6):
        return forecast(margin, unsafe, slope, sigma, n, m)

    control = assess(v15["log_noise"])
    np.testing.assert_allclose([control["miss_pct"], control["reject_pct"]],
                               [screen["noisy_miss_rate"]*100, screen["noisy_reject_rate"]*100], atol=1e-9)
    sigma = band["methods"]["rms4"]["pooled_pct"]/100
    low, high = baseline["PRF09"], max(float(r["PRF09"]) for r in test)
    exact = [p["rms4_sd_pct"] for p in points if low <= p["rms4_mm"] <= high]
    if not exact:
        raise ValueError("No site triplets within the simulated width range")
    overlap = dict(range_mm=[low, high], groups=len(exact), pooled_pct=float(np.sqrt(np.mean(np.square(exact)))))
    return dict(control=control, overlap=overlap, limits=[assess(x/100) for x in band["bootstrap_pct"]],
                scenarios=[assess(sigma, n, m) for n, m in ((1, 1), (3, 3), (12, 6), (24, 12), (36, 36))])


def collect(rows):
    stats, points = summarize(rows)
    return dict(frame_count=len(rows), triplet_count=len(points), statistics=stats,
                sensitivity=transfer(stats["band"], points)), points


def plot(path, summary, points):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, (ax, bx) = plt.subplots(1, 2, figsize=(11, 4.4), layout="constrained")
    ax.axvspan(*BAND, color="#f9eacd", zorder=0)
    ax.axhline(1., color="#9c3827", linestyle="--", linewidth=1)
    for day, color in zip(SCANS, ("#b34719", "#007e73", "#456fa6")):
        group = [r for r in points if r["day"] == day]
        ax.scatter([r["rms4_mm"] for r in group], [r["rms4_sd_pct"] for r in group],
                   s=20, alpha=.78, label="Dec "+day[-2:], color=color)
    ax.set(xlabel="PRF09 horizontal RMS (mm)", ylabel="Within-triplet log SD (%)",
           title="Archived frames · ±4σ window", ylim=(0, None), xlim=(.04, 1.26))
    ax.text(.7, .97, "0.6–0.8", ha="center", va="top", transform=ax.get_xaxis_transform(), fontsize=9)
    ax.legend(loc="upper left", frameon=False)
    sensitivity = summary["sensitivity"]
    rows = [sensitivity["control"], *sensitivity["scenarios"]]
    x = np.arange(len(rows))
    for key, offset, name, color in (("miss_pct", -.19, "Missed limit violations", "#b34719"),
                                     ("reject_pct", .19, "False rejections", "#007e73")):
        bars = bx.bar(x+offset, [r[key] for r in rows], .36, color=color, label=name)
        bx.bar_label(bars, padding=3, fmt="%.1f", fontsize=8)
    bx.axvline(.5, color="#7e8a9b", ls="--", linewidth=1)
    bx.set_xticks(x, [f'{r["baseline"]}+{r["final"]}' for r in rows])
    bx.set(title="Projected decisions on V1.5 settings", ylabel="Conditional error rate (%)",
           xlabel="Baseline + candidate frames", ylim=(0, 62))
    bx.text(0, 52, "1%", ha="center")
    bx.text(3, 52, f'{rows[1]["single_pct"]:.2f}% per frame', ha="center")
    bx.legend(loc="upper center", ncol=2, frameon=False, fontsize=9)
    for a in (ax, bx):
        a.spines[["top", "right"]].set_visible(False)
    fig.savefig(path, dpi=160)
    plt.close(fig)


def run(root, output, jobs):
    rows = replay(root, jobs)
    summary, points = collect(rows)
    output.mkdir(parents=True, exist_ok=True)
    directory = Path(tempfile.mkdtemp(prefix="half_prf09_repeat_", dir=output.resolve()))
    (directory/"summary.json").write_text(json.dumps(summary, indent=2, allow_nan=False)+"\n")
    for file, table in (("points.csv", points), ("frames.csv", rows)):
        with (directory/file).open("w", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=list(table[-1]), lineterminator="\n")
            writer.writeheader()
            writer.writerows(table)
    plot(directory/"repeatability.png", summary, points)
    print(directory, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=ROOT/"runs/emit_mea")
    parser.add_argument("--output", type=Path, default=Path(tempfile.gettempdir()))
    parser.add_argument("--jobs", type=int, default=4)
    args = parser.parse_args()
    run(args.root, args.output, args.jobs)
