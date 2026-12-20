"""Shared, deterministic window and scan evaluation for horizontal studies.

Input charge samples use the existing acquisition contract (nC). All thresholds,
reported charge statistics and margins below use pC. Frame widths are in mm.
"""
from dataclasses import dataclass
import math
from statistics import fmean, stdev

import numpy as np

from half_linac.src.shared.beam_matrix import normalized_emittance, reconstruct_beam_matrix

MONITORS = ("ict1", "ict2")
FRAMES = 3
POSITIONS = 21
TRIM = 6


def finite(value):
    return isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value)


@dataclass(frozen=True)
class ScanSpec:
    limits_pc: tuple
    grid_k1: tuple
    energy_mev: float
    projections: tuple = ()  # Historical full-scan archives may lack transfer rows.

    def __post_init__(self):
        for key in ("limits_pc", "grid_k1"):
            object.__setattr__(self, key, tuple(getattr(self, key)))
        object.__setattr__(self, "projections", tuple(tuple(row) for row in self.projections))
        if len(self.limits_pc) != 2 or not all(finite(v) and v > 0 for v in self.limits_pc):
            raise ValueError("Two positive charge thresholds in pC required")
        if not finite(self.energy_mev) or self.energy_mev <= 0:
            raise ValueError("Invalid kinetic energy")
        if (len(self.grid_k1) != POSITIONS or len(set(self.grid_k1)) != POSITIONS
                or not all(map(finite, self.grid_k1))):
            raise ValueError("Expected 21 distinct finite K1 settings")
        if self.projections:
            rows = np.asarray(self.projections)
            if rows.shape != (POSITIONS, 2) or not np.isfinite(rows).all():
                raise ValueError("Expected one finite (r11, r12) pair per setting")
            a, b = rows.T
            if np.linalg.matrix_rank(np.column_stack([a*a, 2*a*b, b*b])) != 3:
                raise ValueError("Transfer rows cannot reconstruct three moments")


def window_record(window_id, phase, current_a, k1, measurement, *, scan_id=None,
                  position=None, attempt=1, **context):
    """Normalize a single point. Preserve missing channels, raw samples and quality flags."""
    meta = measurement.get("metadata", {})
    if meta.get("ict1_window_id") not in (None, window_id):
        raise ValueError("Mismatched charge window ID")
    if "k1" in meta and not math.isclose(meta["k1"], k1, abs_tol=1e-10, rel_tol=0):
        raise ValueError("Mismatched frame K1")
    if not window_id or not finite(k1) or not current_a or not all(map(finite, current_a)):
        raise ValueError("Invalid window coordinates")
    return dict(window_id=window_id, phase=phase, scan_id=scan_id, position=position,
                attempt=attempt, current_a=list(current_a), k1=k1,
                frames=meta.get("frames", []), freshness=meta.get("freshness", "unknown"),
                charge_windows=measurement.get("charge_windows", {}), **context)


def _charge_samples(window, key):
    raw = window["charge_windows"].get(key, {})
    samples = raw.get("samples", [])
    if raw.get("completed") is not True or len(samples) != FRAMES:
        return None
    if any(s.get("status") != "valid" or not finite(s.get("value")) for s in samples):
        return None
    return [s["value"] * 1000 for s in samples]


def _time_flags(samples, label):
    stamps = [s.get("source_timestamp") for s in samples]
    known = [v for v in stamps if finite(v)]
    flags = []
    if len(known) != FRAMES:
        flags.append(label + "_time_unknown")
    if any(a >= b for a, b in zip(known, known[1:])):
        flags.append(label + "_time_repeated_or_reversed")
    return flags


def score_window(window, spec):
    """Charge exposure remains observable even if an image fails quality checks."""
    charges, flags = [], []
    for key in MONITORS:
        values = _charge_samples(window, key)
        if values is None:
            flags.append(key + "_invalid")
        charges.append(fmean(values) if values is not None else None)
        flags += _time_flags(window["charge_windows"].get(key, {}).get("samples", []), key)
    frames = window["frames"]
    ids = [f.get("frame_id") for f in frames if f.get("frame_id") is not None]
    flags += _time_flags(frames, "image")
    if len(ids) != FRAMES:
        flags.append("frame_id_unknown")
    if len(set(ids)) != len(ids):
        flags.append("frame_repeated")
    widths = [f.get("sigx") for f in frames]
    usable = (len(frames) == FRAMES and all(finite(v) and v > 0 for v in widths)
              and all(f.get("quality", {}).get("x", {}).get("usable") is True for f in frames))
    for flag in ("saturated", "clipped", "stale"):
        if any(f.get(flag) or f.get("quality", {}).get("x", {}).get(flag) for f in frames):
            flags.append(flag)
            usable = False
    if not usable:
        flags.append("invalid_width")
    usable = (usable and "frame_repeated" not in flags
              and "image_time_repeated_or_reversed" not in flags)
    valid = None not in charges
    return dict(charge_pc=charges, charge_valid=valid,
                passed=all(q >= t for q, t in zip(charges, spec.limits_pc)) if valid else None,
                image_valid=usable, width_mm=fmean(widths) if usable else None,
                scatter_mm=stdev(widths) if usable else None, flags=flags)


def _fit(rows, mm, energy):
    result = reconstruct_beam_matrix(rows, np.asarray(mm) * .001)
    value = (normalized_emittance(result.geometric_emittance_m_rad, energy) * 1e6
             if result.valid else None)
    return dict(status=result.status, emit_mm_mrad=value, residual_rms_m2=result.residual_rms_m2)


def score_scan(windows, spec, *, archived_emit=None):
    """Check membership and ordering before pooling 63 samples per monitor."""
    if len(windows) != POSITIONS or len({w["window_id"] for w in windows}) != POSITIONS:
        raise ValueError("Expected 21 distinct windows")
    first = windows[0]
    for i, w in enumerate(windows):
        if (not w["scan_id"] or w["position"] != i or not math.isclose(
                w["k1"], spec.grid_k1[i], abs_tol=1e-10, rel_tol=0)
                or any(w[k] != first[k] for k in ("scan_id", "phase", "current_a"))):
            raise ValueError("Mixed, incomplete or out-of-order scan")
    scores = [score_window(w, spec) for w in windows]
    out = dict(scan_id=first["scan_id"], phase=first["phase"],
               window_ids=[w["window_id"] for w in windows],
               hits=sum(s["passed"] is True for s in scores), monitors={})
    for key, limit in zip(MONITORS, spec.limits_pc):
        points = [_charge_samples(w, key) for w in windows]
        if None in points:
            out["monitors"][key] = dict(value_pc=None, passed=None, kept_indices=[])
            continue
        raw = [v for point in points for v in point]
        kept = sorted(range(len(raw)), key=raw.__getitem__)[TRIM:-TRIM]
        mean = fmean(raw[i] for i in kept)
        out["monitors"][key] = dict(value_pc=mean, margin_pc=mean-limit,
                                    passed=mean >= limit, kept_indices=kept)
    out["charge_pass"] = all(s["passed"] is True for s in out["monitors"].values())
    usable = all(s["image_valid"] for s in scores)
    out["fits"] = {}
    if usable and spec.projections:
        widths = [frame["sigx"] for w in windows for frame in w["frames"]]
        out["fits"]["per_frame"] = _fit(np.repeat(spec.projections, FRAMES, axis=0),
                                         widths, spec.energy_mev)
        out["fits"]["mean_width"] = _fit(spec.projections, [s["width_mm"] for s in scores],
                                          spec.energy_mev)
    out["archived_emit"] = archived_emit
    out["fit_source"] = "per_frame" if spec.projections else "archive_only"
    emit = out["fits"].get("per_frame", {}).get("emit_mm_mrad") if spec.projections else archived_emit
    out["fit_valid"] = usable and finite(emit) and emit > 0
    out["passed"] = out["charge_pass"] and out["fit_valid"]
    return out
