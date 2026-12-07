from __future__ import annotations

import json
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Mapping


SCAN_SCHEMAS = {"phase_energy_scan_v1", "phase_energy_scan_v2"}


class RFPhaseHistoryError(ValueError):
    """Raised when a saved RF phase result cannot be used for history review."""


@dataclass(frozen=True)
class PeakHistory:
    path: Path
    schema_version: str
    reviewed: bool
    created_at: str | None
    machine_id: str | None
    backend: str | None
    element_id: str | None
    status: str | None
    crest_phase_command_deg: float | None
    crest_phase_unwrapped_deg: float | None
    energy_gain_mev: float | None
    r_squared: float | None
    points_used: int | None
    source_json_path: Path | None
    phase_mode: str
    initial_phase_deg: float | None
    points: tuple[dict, ...]
    fit: dict[str, float] | None


@dataclass(frozen=True)
class BatchHistoryItem:
    element_id: str
    display_name: str
    status: str
    crest_phase_deg: float | None
    applied_phase_deg: float | None
    energy_gain_mev: float | None
    r_squared: float | None
    accepted: bool | None
    reasons: tuple[str, ...]
    json_path: Path | None
    verified: bool = False
    verification_json_path: Path | None = None


@dataclass(frozen=True)
class BatchHistory:
    path: Path
    machine_id: str | None
    backend: str | None
    status: str
    updated_at: str | None
    error: str | None
    items: tuple[BatchHistoryItem, ...]


def _read_mapping(path: Path | str) -> tuple[Path, dict[str, Any]]:
    resolved = Path(path)
    try:
        payload = json.loads(resolved.read_text(encoding="utf-8"))
    except (OSError, UnicodeError, json.JSONDecodeError) as exc:
        raise RFPhaseHistoryError(f"Could not read {resolved}: {exc}") from exc
    if not isinstance(payload, dict):
        raise RFPhaseHistoryError(f"{resolved} does not contain a JSON object.")
    return resolved, payload


def _finite(value: object) -> float | None:
    try:
        number = float(value)
    except (TypeError, ValueError, OverflowError):
        return None
    return number if math.isfinite(number) else None


def _optional_text(value: object) -> str | None:
    if value is None:
        return None
    text = str(value).strip()
    return text or None


def _saved_path(raw, base: Path, local_dir: Path) -> Path | None:
    raw = _optional_text(raw)
    if raw is None:
        return None
    source = Path(raw)
    recorded = base / source
    local = local_dir / source.name
    if local.is_file() and (source.is_absolute() or not recorded.is_file()):
        return local
    return recorded


def _curve_points(payload, source, mode, initial):
    raw = payload.get("points") or []
    if not isinstance(raw, list):
        raise RFPhaseHistoryError("The saved scan points must be a list.")
    original_points = source.get("points")
    originals = {
        p["index"]: p for p in (original_points if isinstance(original_points, list) else ())
        if isinstance(p, dict) and isinstance(p.get("index"), int)
    }
    phase_key = "offset_deg" if mode == "relative" else "requested_phase_unwrapped_deg"
    points = []
    for p in raw:
        if not isinstance(p, dict):
            continue
        if isinstance(p.get("index"), int) and p["index"] in originals:
            p = {**originals[p["index"]], **p}
        offset = _finite(p.get("offset_deg"))
        phase = _finite(p.get("requested_phase_unwrapped_deg"))
        if phase is None and initial is not None and offset is not None:
            phase = initial + offset
        if offset is None and initial is not None and phase is not None:
            offset = phase - initial
        if (offset if mode == "relative" else phase) is None:
            continue
        energies, mask = [], []
        frame_use = p.get("frame_use")
        frames = p.get("frame_energies_mev")
        for index, value in enumerate(frames if isinstance(frames, list) else ()):
            energy = _finite(value)
            if energy is not None:
                energies.append(energy)
                mask.append(frame_use[index] if isinstance(frame_use, list) and index < len(frame_use) else True)
        use = p.get("use_in_fit")
        status = _optional_text(p.get("status"))
        points.append(dict(
            offset_deg=offset, requested_phase_unwrapped_deg=phase, status=status,
            use_in_fit=status == "ok" if use is None else bool(use),
            matched_energy_mev=_finite(p.get("matched_energy_mev")),
            energy_standard_deviation_mev=max(0.0, _finite(p.get("energy_standard_deviation_mev")) or 0.0),
            frame_energies_mev=energies, frame_use=mask,
        ))
    return tuple(sorted(points, key=lambda point: point[phase_key]))


def load_crest_history(path: Path | str) -> PeakHistory | BatchHistory:
    resolved, payload = _read_mapping(path)
    if payload.get("schema_version") == "rf_crest_batch_v1":
        return _batch_history(resolved, payload)
    return _peak_history(resolved, payload)


def load_peak_history(path: Path | str) -> PeakHistory:
    return _peak_history(*_read_mapping(path))


def _peak_history(resolved, payload) -> PeakHistory:
    schema = str(payload.get("schema_version", ""))
    if schema not in SCAN_SCHEMAS and schema != "phase_energy_review_v1":
        raise RFPhaseHistoryError(
            "Select a phase_energy_scan JSON or its _review.json result."
        )

    reviewed = schema == "phase_energy_review_v1"
    source = _saved_path(payload.get("source_json_path"), resolved.parent, resolved.parent) if reviewed else resolved
    metadata: Mapping[str, Any] = payload
    if reviewed and source is not None and source.is_file():
        try:
            _source, source_payload = _read_mapping(source)
        except RFPhaseHistoryError:
            pass
        else:
            if str(source_payload.get("schema_version")) in SCAN_SCHEMAS:
                metadata = source_payload

    mode = metadata.get("phase_mode", "absolute" if reviewed else "relative")
    if mode not in ("relative", "absolute"):
        raise RFPhaseHistoryError(f"Unknown saved phase mode: {mode!r}.")
    initial = _finite(metadata.get("initial_phase_deg"))
    points = _curve_points(payload, metadata if metadata is not payload else {}, mode, initial)
    if initial is None:
        initial = next((p["requested_phase_unwrapped_deg"] - p["offset_deg"] for p in points
                        if p["requested_phase_unwrapped_deg"] is not None and p["offset_deg"] is not None), None)
    fit = payload.get("fit") if isinstance(payload.get("fit"), Mapping) else {}
    coefficients = {key: _finite(fit.get(key)) for key in (
        "baseline_energy_mev", "amplitude_mev", "crest_phase_unwrapped_deg"
    )}
    points_value = _finite(fit.get("points_used"))
    return PeakHistory(
        path=resolved,
        schema_version=schema,
        reviewed=reviewed,
        created_at=_optional_text(payload.get("created_at")),
        machine_id=_optional_text(metadata.get("machine_id")),
        backend=_optional_text(metadata.get("backend")),
        element_id=_optional_text(metadata.get("element_id")),
        status=("REVIEWED" if reviewed else _optional_text(payload.get("status"))),
        crest_phase_command_deg=_finite(fit.get("crest_phase_command_deg")),
        crest_phase_unwrapped_deg=_finite(fit.get("crest_phase_unwrapped_deg")),
        energy_gain_mev=_finite(fit.get("amplitude_mev")),
        r_squared=_finite(fit.get("r_squared")),
        points_used=(None if points_value is None else int(points_value)),
        source_json_path=source,
        phase_mode=mode, initial_phase_deg=initial, points=points,
        fit=coefficients if all(v is not None for v in coefficients.values()) else None,
    )


def load_batch_history(path: Path | str) -> BatchHistory:
    return _batch_history(*_read_mapping(path))


def _batch_history(resolved, payload) -> BatchHistory:
    if payload.get("schema_version") != "rf_crest_batch_v1":
        raise RFPhaseHistoryError("Select a Crest & Gain run summary (crest_gain.json or batch.json).")
    raw_items = payload.get("items")
    if not isinstance(raw_items, list):
        raise RFPhaseHistoryError("The RF Crest Batch result has no item list.")

    items: list[BatchHistoryItem] = []
    for index, raw_item in enumerate(raw_items):
        if not isinstance(raw_item, Mapping):
            raise RFPhaseHistoryError(f"Batch item {index + 1} is invalid.")
        quality = raw_item.get("quality")
        quality = quality if isinstance(quality, Mapping) else {}
        extrapolation = raw_item.get("extrapolation")
        extrapolation = extrapolation if isinstance(extrapolation, Mapping) else {}
        archive = raw_item.get("archive") or f"{index + 1:03d}_{raw_item.get('element_id', '')}"
        local_dir = resolved.parent / Path(str(archive)).name
        json_path = _saved_path(raw_item.get("json_path"), resolved.parent, local_dir)
        raw_reasons = quality.get("reasons")
        reasons = (
            tuple(str(reason) for reason in raw_reasons)
            if isinstance(raw_reasons, (list, tuple))
            else ()
        )
        accepted = quality.get("accepted")
        verification_path = _saved_path(extrapolation.get("json_path"), resolved.parent, local_dir / "verification")
        items.append(
            BatchHistoryItem(
                element_id=str(raw_item.get("element_id") or f"item-{index + 1}"),
                display_name=str(
                    raw_item.get("display_name")
                    or raw_item.get("element_id")
                    or f"Item {index + 1}"
                ),
                status=str(raw_item.get("status") or "unknown"),
                crest_phase_deg=_finite(quality.get("crest_phase_deg")),
                applied_phase_deg=_finite(raw_item.get("applied_phase_deg")),
                energy_gain_mev=_finite(quality.get("energy_gain_mev")),
                r_squared=_finite(quality.get("r_squared")),
                accepted=(accepted if isinstance(accepted, bool) else None),
                reasons=reasons,
                json_path=json_path,
                verified=extrapolation.get("verified") is True,
                verification_json_path=verification_path,
            )
        )
    return BatchHistory(
        path=resolved,
        machine_id=_optional_text(payload.get("machine_id")),
        backend=_optional_text(payload.get("backend")),
        status=str(payload.get("status") or "unknown"),
        updated_at=_optional_text(payload.get("updated_at")),
        error=_optional_text(payload.get("error")),
        items=tuple(items),
    )


def latest_scan_history_path(runs_dir: Path | str) -> Path | None:
    return _latest_path(Path(runs_dir), "phase_energy_scan_*.json")


def latest_batch_history_path(runs_dir: Path | str) -> Path | None:
    return _latest_path(Path(runs_dir), "crest_gain.json", "batch.json")


def _latest_path(directory: Path, *patterns: str) -> Path | None:
    if not directory.is_dir():
        return None
    try:
        paths = (path for pattern in patterns for path in directory.rglob(pattern) if path.is_file())
        return max(paths, key=lambda path: path.stat().st_mtime_ns, default=None)
    except OSError:
        return None


def format_peak_history(history: PeakHistory) -> str:
    def number(value: float | None, suffix: str = "", precision: int = 2) -> str:
        return "—" if value is None else f"{value:+.{precision}f}{suffix}"

    identity = " / ".join(
        value
        for value in (history.machine_id, history.backend, history.element_id)
        if value
    ) or "Unknown source"
    lines = [
        f"{identity}  ·  {history.created_at or '—'}  ·  {history.status or '—'}  ·  Read-only",
        f"Crest phase (command): {number(history.crest_phase_command_deg, '°')}  ·  "
        f"Unwrapped: {number(history.crest_phase_unwrapped_deg, '°')}  ·  "
        f"Energy gain: {number(history.energy_gain_mev, ' MeV')}",
        f"R²: {number(history.r_squared, precision=4)}  ·  "
        f"Points used: {history.points_used if history.points_used is not None else '—'}",
        f"File: {history.path}",
    ]
    if history.reviewed:
        lines.insert(1, "Manual review result")
    return "\n".join(lines)
