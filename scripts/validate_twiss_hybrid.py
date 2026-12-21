#!/usr/bin/env python3
"""Offline HALF experiment combining image moments, VM priors and an ENY spectrum."""
import argparse
from concurrent.futures import ProcessPoolExecutor
import hashlib
import json
from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace

import numpy as np
from scipy.ndimage import gaussian_filter1d, median_filter

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from scripts import validate_twiss_reconstruction as v2

FITS = {"QT02": "D-PRF08", "PRF06": "D-multi"}
PROBE = {"QE01": 0., "QE02": 2.4, "QE03": -2.5}
PIXEL_MM = .0439
ROI = (230, 1230)
PEAK_PX = 671  # representative placement from 2026-12-18, not an absolute calibration


def transverse_map(prior, target):
    """Preserve correlations in lower-Cholesky normalized phase space."""
    transform = np.eye(6)
    for j in (0, 2):
        block = np.s_[j:j+2, j:j+2]
        a, b = (np.linalg.cholesky(c[block]) for c in (prior, target))
        transform[block] = np.linalg.solve(a.T, b.T).T
    return transform


def noise(beam, seed, fixed, size):
    """Unit Gaussian residuals orthogonal to the supplied centered coordinates."""
    q, _ = np.linalg.qr(np.column_stack((np.ones(beam.shape[1]), fixed.T)))
    z = np.random.default_rng(seed).standard_normal(beam.shape)[-size:]
    z -= (z @ q) @ q.T
    return np.linalg.solve(np.linalg.cholesky(np.cov(z, bias=True)), z)


def from_spectrum(beam, covariance, delta, seed):
    """Use only the marginal momentum distribution, with VM standardized correlations."""
    delta = np.asarray(delta)
    if (delta.shape != beam[5].shape or not np.isfinite(delta).all()
            or delta.std() == 0 or np.min(delta) <= -1):
        raise ValueError("Invalid relative momentum distribution")
    mean = beam.mean(axis=1, keepdims=True)
    # Break any pairing of the input spectrum with the other particle coordinates.
    offsets = np.random.default_rng(seed).permutation(delta - delta.mean())
    u = offsets / offsets.std()
    z = noise(beam, seed, u[None, :], 5)
    slope = covariance[:4, 5] / np.sqrt(covariance[5, 5])
    residual = covariance[:4, :4] - np.outer(slope, slope)
    result = np.empty_like(beam)
    result[:4] = mean[:4] + np.outer(slope, u) + np.linalg.cholesky(residual) @ z[1:]
    result[4] = mean[4] + beam[4].std()*z[0]
    result[5] = mean[5]*(1+offsets)
    return result


def camera_spectrum(delta, eta, peak_px=PEAK_PX, window=ROI):
    """Ideal horizontal camera acceptance; place the smoothed mode at peak_px."""
    scale = PIXEL_MM / (1000*abs(eta))
    pixels = np.rint(delta/scale).astype(int)
    counts = np.bincount(pixels-pixels.min()).astype(float)
    mode = gaussian_filter1d(counts, 5).argmax() + pixels.min()
    x = pixels - mode + peak_px
    visible = np.sort(pixels[(x >= window[0]) & (x < window[1])])
    if visible.size < 2 or visible[0] == visible[-1]:
        raise ValueError("Empty or unresolved camera spectrum")
    # Deterministic inverse empirical CDF at bin midpoints, restoring the input count.
    indices = ((np.arange(delta.size)+.5) * visible.size/delta.size).astype(int)
    return (visible[indices]-visible[indices].mean())*scale, int(delta.size-visible.size)


def samples(beam, target, spectrum, cropped, seed):
    prior = np.cov(beam, bias=True)
    center = beam.mean(axis=1, keepdims=True)
    transform = transverse_map(prior, target)
    hybrid = transform @ prior @ transform.T
    yield from v2.gaussian_samples(beam, {"D": target, "G": hybrid}, seed)
    independent = beam.copy()
    u = (beam[4:] - center[4:])/beam[4:].std(axis=1, keepdims=True)
    independent[:4] = center[:4] + np.linalg.cholesky(target[:4, :4]) @ noise(beam, seed, u, 4)
    yield "L", independent
    h = v2.preserve_longitudinal(beam, seed)
    h[:4] = center[:4] + transform[:4, :4] @ (h[:4]-center[:4])
    yield "H", h
    flipped = h.copy()
    flipped[:2] = 2*center[:2]-h[:2]
    yield "H-flip", flipped
    delta = (beam[5]-center[5])/center[5]
    yield "P", from_spectrum(beam, hybrid, delta, seed)
    yield "E", from_spectrum(beam, hybrid, spectrum, seed)
    yield "E-scaled", from_spectrum(beam, hybrid, spectrum*(delta.std()/spectrum.std()), seed)
    yield "E-roi", from_spectrum(beam, hybrid, cropped, seed)


def record_spectrum(folder, state, meta, beam):
    """Use a separate QE setting to observe x. Predict only at the original setting."""
    model = v2.chain.isolated_model(folder, line_name="ALL_ESA")
    model.backend.energy_mev = v2.chain.MASS_MEV*(np.hypot(meta["pc"], 1)-1)
    segment = v2.restart(state, "QT02", meta["pc"], meta["charge_C"])
    lattice = segment["lattice"]

    def dispersion():
        overrides = {n: {"K1": float(e["K1"])} for n, e in lattice.items() if "K1" in e}
        return float(model.backend.get_map("BENY", "ENY", seq="ent2exit", twiss_only=True,
                                           lattice_overrides=overrides)[0, 5])

    nominal = dispersion()
    for name, k1 in PROBE.items():
        lattice[name]["K1"] = str(k1)
    eta = dispersion()
    if abs(eta) < 1e-6:
        raise ValueError("Insufficient dispersion")
    lattice["ENY"].update(DISABLE="0", FILENAME="ENY.out", MODE="coord")
    v2.write_beam(folder/"beam.sdds", beam)
    section = SimpleNamespace(backend=model.backend, names=segment["usedline"])
    v2.tracking.run_particle_tracking(section, segment, folder, lambda: False)
    x = np.asarray(v2.chain.columns(folder/"ENY.out", ("x",))["x"])
    if x.size != beam.shape[1]:
        raise ValueError("Probe has particle losses")
    estimated = (x-x.mean())/eta
    actual = beam[5]/beam[5].mean()-1

    def stats(delta):
        return dict(rms=float(delta.std()), skew=float(np.mean((delta/delta.std())**3)),
                    below_minus_1pct=int(np.count_nonzero(delta < -.01)))

    np.save(folder/"delta.npy", estimated)
    cropped, missed = camera_spectrum(estimated, eta)
    np.save(folder/"cropped.npy", cropped)
    return dict(nominal_R16_m=nominal, probe_R16_m=eta, probe_K1=PROBE,
                roi_px=ROI, peak_px=PEAK_PX, missed=missed, cropped=stats(cropped),
                rms_x_mm=float(x.std()*1000), actual=stats(actual), projected=stats(estimated))


def trial(args):
    base, folder, source, seed = args
    meta = json.loads((base/"report.json").read_text())["sources"][source]
    beam = v2.load_beam(base/(source+".out"))
    segment = v2.restart(json.loads((base/"check.json").read_text()), source, meta["pc"], meta["charge_C"])
    target = np.array(meta["covariances"][FITS[source]])
    rows = []
    with tempfile.TemporaryDirectory(dir=folder) as tmp:
        model = v2.chain.isolated_model(Path(tmp), line_name="ALL_ESA")
        if seed is None:
            return v2.track(folder, model, segment, beam, source, "A", None)
        for label, sample in samples(beam, target, np.load(folder/"delta.npy"), np.load(folder/"cropped.npy"), seed):
            cov = np.cov(sample, bias=True)
            for j in (0, 2):
                block = np.s_[j:j+2, j:j+2]
                np.testing.assert_allclose(cov[block], target[block], atol=1e-21, rtol=1e-8)
            rows.extend(v2.track(folder, model, segment, sample, source, label, seed))
    return rows


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def site_profiles(raw):
    """Signed sideband subtraction for the 2026-12-18 ENY frames only."""
    if raw.shape != (1080, 1440) or not np.isfinite(raw).all():
        raise ValueError("Expected a finite, full-resolution ENY frame")
    clean = median_filter(raw, size=3)
    y = 545

    def profile(frame, h):
        def stripe(start):
            return frame[start:start+2*h].sum(axis=0, dtype=float)
        return stripe(y-h) - .5*(stripe(y-3*h-10)+stripe(y+h+10))

    peak = int(gaussian_filter1d(profile(clean, 20), 5).argmax())
    for h, frame, shift in ((20, clean, 0), (15, clean, 0), (25, clean, 0),
                            (20, raw, 0), (20, clean, -3), (20, clean, 3)):
        offset = (np.arange(raw.shape[1])-peak-shift)*PIXEL_MM/2167*100
        if offset[ROI[0]] > -.8 or offset[ROI[1]-1] < .8:
            raise ValueError("ENY tail windows outside the configured ROI")
        low = (offset >= -.8) & (offset < -.2)
        core = abs(offset) < .2
        p = profile(frame, h)
        if np.any(raw[y-h:y+h, low] >= 4095) or p[low].sum() <= 0 or p[core].sum() <= 0:
            raise ValueError("Saturated tail or insufficient ENY signal")
        yield peak+shift, p, offset, int((raw[y-h:y+h, core] >= 4095).sum())


def site_image(raw):
    ratios = []
    for peak, p, offset, saturated in site_profiles(raw):
        low = (offset >= -.8) & (offset < -.2)
        if not ratios:
            high = (offset >= .2) & (offset < .8)
            result = dict(peak_px=peak, core_saturated=saturated,
                          high_over_core_pct=100*p[high].sum()/p[abs(offset) < .2].sum())
        ratios.append(100*p[low & (offset < -.4)].sum()/p[low].sum())
    return dict(**result, far_over_low_pct=ratios[0], min_pct=min(ratios), max_pct=max(ratios))


def site_report(site, folder):
    """Never feed real intensities into the VM particle model."""
    probe = json.loads((folder/"report.json").read_text())["spectrum"]
    delta = np.load(folder/"delta.npy")
    rows = []
    for path in sorted(site.glob("ENY_raw_20261218_*_ICT1-*nC.npy")):
        row = dict(file=path.name, sha256=digest(path), **site_image(np.load(path)))
        for key, window in (("full", (0, 1440)), ("roi", ROI)):
            projected, missed = camera_spectrum(delta, probe["probe_R16_m"], row["peak_px"], window)
            row["vm_"+key+"_missed"] = missed
            row["vm_"+key+"_rms_pct"] = 100*projected.std()
        rows.append(row)
    if not rows:
        raise ValueError("No 2026-12-18 ENY frames found")
    v2.save_csv(folder/"site.csv", rows)


def plot(folder):
    from matplotlib.figure import Figure
    report = json.loads((folder/"report.json").read_text())
    fig = Figure(figsize=(12, 5.2), layout="constrained")
    axes = fig.subplots(1, 2, sharey=True)
    labels = ["D   Gaussian", "G   Gaussian + prior", "L   VM (t, p)", "H   VM (t, p) + prior",
              "P   True spectrum + prior", "E   Full ENY + prior", "E-roi   Cropped ENY + prior"]
    groups = ["D", "G", "L", "H", "P", "E", "E-roi"]
    for ax, source, fit in zip(axes, ("PRF06", "QT02"), ("Three screens", "PRF08 scan"), strict=True):
        data = {(r["case"], r["element"]): 100*r["rms_mm_error"] for r in report["summary"]
                if r["plane"] == "x" and r["source"] == source}
        for i, (element, color) in enumerate(zip(v2.CHECKS, ("#2b629b", "#00816f", "#ce5921"), strict=True)):
            values = [data[k, element] for k in groups]
            bars = ax.barh(np.arange(len(groups))+(i-1)*.24, values, .21, color=color, label=element)
            ax.bar_label(bars, labels=[f"{v:+.2f}" for v in values], padding=3, fontsize=8)
        ax.set_yticks(np.arange(len(groups)), labels)
        ax.set(xlabel="Horizontal RMS error vs. VM particles (%)", xlim=(-37, 16))
        ax.set_title(source+"   /   "+fit, loc="left", fontweight="bold", pad=14)
        ax.axvline(0, color="#5b6875", lw=.8)
        ax.grid(axis="x", color="#dde4e8")
        ax.set_axisbelow(True)
        ax.spines[["top", "right", "left"]].set_visible(False)
        ax.tick_params(axis="y", length=0)
    axes[0].invert_yaxis()
    axes[0].legend(loc="upper left", frameon=False)
    fig.savefig(folder/"half_twiss_hybrid.png", dpi=150)


def run(base, output, trials, seed, jobs):
    output.mkdir(exist_ok=True, parents=True)
    if base is None:
        base = v2.run(output, trials=1)
    folder = Path(tempfile.mkdtemp(prefix="twiss_hybrid_", dir=output.resolve()))
    print("Output", folder, flush=True)
    baseline = json.loads((base/"report.json").read_text())
    for name, expected in baseline["sha256"].items():
        if digest(base/name) != expected:
            raise ValueError(f"Baseline file changed: {name}")
    for src in FITS:
        beam = v2.load_beam(base/(src+".out"))
        cov = baseline["sources"][src]["covariances"]["B"]
        np.testing.assert_allclose(np.cov(beam, bias=True), cov, atol=0, rtol=1e-10)
    report = dict(sha256={**baseline["sha256"], **{k: digest(base/k) for k in ("check.json", "report.json")}},
                  seeds=list(range(seed, seed+trials)), fits=FITS, elegant=baseline["elegant"])
    state = json.loads((base/"check.json").read_text())
    report["spectrum"] = record_spectrum(folder, state, baseline["sources"]["QT02"],
                                          v2.load_beam(base/"QT02.out"))
    print(report["spectrum"], flush=True)
    rows = []
    for src in FITS:
        a = trial((base, folder, src, None))
        v2.compare(a, a)
        rows.extend(a)
        tasks = [(base, folder, src, s) for s in report["seeds"]]
        with ProcessPoolExecutor(max_workers=jobs) as pool:
            for s, data in zip(report["seeds"], pool.map(trial, tasks), strict=True):
                print(src, s, flush=True)
                for start in range(0, len(data), len(a)):
                    v2.compare(data[start:start+len(a)], a)
                rows.extend(data)
    report["summary"] = v2.summarize(rows)
    v2.save_csv(folder/"profiles.csv", rows)
    v2.save_csv(folder/"summary.csv", report["summary"])
    (folder/"report.json").write_text(json.dumps(report, allow_nan=False, indent=2))
    plot(folder)
    return folder


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--baseline", type=Path, help="Completed V2.0 experiment directory")
    parser.add_argument("--output", type=Path, default=Path(tempfile.gettempdir()))
    parser.add_argument("--site-dir", type=Path, help="Optional directory of 2026-12-18 ENY frames")
    parser.add_argument("--trials", type=int, default=10)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--jobs", type=int, default=2)
    args = parser.parse_args()
    if min(args.trials, args.jobs) < 1 or args.seed < 0:
        parser.error("trials and jobs must be positive and seed must be non-negative")
    destination = run(args.baseline, args.output, args.trials, args.seed, args.jobs)
    if args.site_dir:
        site_report(args.site_dir, destination)
