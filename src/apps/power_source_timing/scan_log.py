from __future__ import annotations

import csv
import json
import math
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Any, Mapping

from .model import DEVICES
from .scan import TimingEnergyScanPoint, select_best_point


@dataclass(frozen=True)
class TimingEnergyScanHistory:
    path: Path
    group: str
    machine_id: str
    backend: str
    created_at: str
    status: str
    message: str
    points: tuple[TimingEnergyScanPoint, ...]
    best_point: TimingEnergyScanPoint | None
    peak_point: TimingEnergyScanPoint | None
    max_energy_drop_mev: float | None
    retest_frames: int | None


def saved_scan_files(directory: Path) -> list[Path]:
    files = {path.stem: path for path in directory.glob("linked_timing_energy_scan_*.csv")}
    files.update((path.stem, path) for path in directory.glob("linked_timing_energy_scan_*.json"))
    return sorted(files.values())


def _history_number(value: Any) -> float | None:
    if value in (None, ""):
        return None
    number = float(value)
    return number if math.isfinite(number) else None


def _history_point(row: Mapping[str, Any], index: int) -> TimingEnergyScanPoint:
    if not isinstance(row, Mapping):
        raise ValueError("Invalid scan point.")
    offset = _history_number(row.get("offset_us"))
    if offset is None:
        raise ValueError("A scan point is missing its timing offset.")
    readbacks = row.get("readbacks_us")
    if readbacks is None:
        readbacks = {device: row.get(f"{device}_readback_us") for device in DEVICES}
    if not isinstance(readbacks, Mapping):
        raise ValueError("Invalid scan point readbacks.")
    error = _history_number(row.get("energy_standard_error_mev"))
    if error is not None and error < 0:
        raise ValueError("Scan point has a negative energy standard error.")
    return TimingEnergyScanPoint(
        index=index,
        acquisition_index=int(row["acquisition_index"]) if row.get("acquisition_index") not in ("", None) else index,
        offset_us=offset,
        status=str(row.get("status") or ""),
        targets_us={},
        readbacks_us={
            device: number for device in DEVICES
            if (number := _history_number(readbacks.get(device))) is not None
        },
        search_low_mev=math.nan,
        search_high_mev=math.nan,
        matched_energy_mev=_history_number(row.get("matched_energy_mev")),
        energy_setpoint_mev=_history_number(row.get("energy_setpoint_mev")),
        energy_standard_error_mev=error,
        energy_standard_deviation_mev=_history_number(row.get("energy_standard_deviation_mev")),
        valid_frames=int(row["valid_frames"]) if row.get("valid_frames") not in ("", None) else None,
        total_frames=int(row["total_frames"]) if row.get("total_frames") not in ("", None) else None,
        stage=str(row.get("stage") or "scan"),
        brightness=_history_number(row.get("brightness")),
        message=str(row.get("message") or ""),
    )


def load_scan_history(path: Path) -> TimingEnergyScanHistory:
    if path.suffix.lower() == ".json":
        payload = json.loads(path.read_text(encoding="utf-8"))
        if not isinstance(payload, dict) or payload.get("schema_version") != TimingEnergyScanLog.SCHEMA:
            raise ValueError("This file is missing the linked timing scan schema.")
        rows = payload.get("points")
        recorded_best = payload.get("best_point")
        recorded_peak = payload.get("peak_point")
    else:
        with path.open(encoding="utf-8-sig", newline="") as stream:
            reader = csv.DictReader(stream)
            if not {"event", "group", "offset_us", "matched_energy_mev"}.issubset(reader.fieldnames or ()):
                raise ValueError("This file is missing the linked timing scan columns.")
            rows = []
            payload = {}
            for row in reader:
                if not payload or row["event"] == "result":
                    payload = row
                if row["event"] == "point":
                    rows.append(row)
        def recorded_point(key):
            index = payload.get(key)
            if index in ("", None):
                return None
            if not 0 <= int(index) < len(rows):
                raise ValueError("Recorded point index is outside the scan.")
            return rows[int(index)]

        recorded_best = recorded_point("best_index")
        recorded_peak = recorded_point("peak_index")
    if not isinstance(rows, list) or not payload.get("group"):
        raise ValueError("This file is missing its scan group or points.")
    points = tuple(_history_point(row, index) for index, row in enumerate(rows))
    drop = _history_number(payload.get("max_energy_drop_mev"))
    best = _history_point(recorded_best, 0) if recorded_best else None
    if best is None and drop is None:
        best = select_best_point(points)
    return TimingEnergyScanHistory(
        path=path,
        group=str(payload["group"]),
        machine_id=str(payload.get("machine_id") or ""),
        backend=str(payload.get("backend") or ""),
        created_at=str(payload.get("created_at") or payload.get("timestamp") or ""),
        status=str(payload.get("status") or "INCOMPLETE"),
        message=str(payload.get("message") or ""),
        points=points,
        best_point=best,
        peak_point=_history_point(recorded_peak, 0) if recorded_peak else None,
        max_energy_drop_mev=drop,
        retest_frames=int(payload["retest_frames"]) if payload.get("retest_frames") else None,
    )


class TimingEnergyScanLog:
    """Immediately flushed point log and final linked-scan JSON summary."""

    SCHEMA = "linked_timing_energy_scan_v1"
    FIELDNAMES = (
        "timestamp",
        "event",
        "status",
        "machine_id",
        "backend",
        "group",
        "offset_us",
        "hv_target_us",
        "llrf_target_us",
        "ssa_target_us",
        "kly_target_us",
        "hv_readback_us",
        "llrf_readback_us",
        "ssa_readback_us",
        "kly_readback_us",
        "matched_energy_mev",
        "energy_setpoint_mev",
        "energy_standard_deviation_mev",
        "energy_standard_error_mev",
        "brightness",
        "valid_frames",
        "total_frames",
        "timing_restored",
        "energy_restored",
        "message",
        "max_energy_drop_mev",
        "retest_frames",
        "stage",
        "acquisition_index",
        "peak_index",
        "best_index",
    )

    def __init__(self, csv_path: Path, metadata: Mapping[str, Any]) -> None:
        self.csv_path = Path(csv_path)
        self.json_path = self.csv_path.with_suffix(".json")
        self.metadata = dict(metadata)
        self.csv_path.parent.mkdir(parents=True, exist_ok=True)
        self._stream = self.csv_path.open("w", encoding="utf-8", newline="")
        self._writer = csv.DictWriter(self._stream, fieldnames=self.FIELDNAMES)
        self._writer.writeheader()
        self.write("start")

    @classmethod
    def create(
        cls,
        runs_dir: Path,
        metadata: Mapping[str, Any],
        *,
        now: datetime | None = None,
    ) -> "TimingEnergyScanLog":
        stamp = (now or datetime.now().astimezone()).strftime("%Y%m%d_%H%M%S")
        path = Path(runs_dir) / f"linked_timing_energy_scan_{stamp}.csv"
        suffix = 2
        while path.exists():
            path = Path(runs_dir) / (
                f"linked_timing_energy_scan_{stamp}_{suffix}.csv"
            )
            suffix += 1
        return cls(path, metadata)

    @staticmethod
    def _timestamp() -> str:
        return datetime.now().astimezone().isoformat(timespec="milliseconds")

    @staticmethod
    def _json_default(value: Any) -> Any:
        to_list = getattr(value, "tolist", None)
        if callable(to_list):
            return to_list()
        if isinstance(value, Path):
            return str(value)
        isoformat = getattr(value, "isoformat", None)
        if callable(isoformat):
            return isoformat()
        raise TypeError(f"Object of type {type(value).__name__} is not JSON serializable")

    @classmethod
    def _row(
        cls,
        metadata: Mapping[str, Any],
        event: str,
        values: Mapping[str, Any],
    ) -> dict[str, Any]:
        combined = {**dict(metadata), **dict(values)}
        row = {name: "" for name in cls.FIELDNAMES}
        row["timestamp"] = cls._timestamp()
        row["event"] = str(event)
        targets = dict(combined.get("targets_us") or {})
        readbacks = dict(combined.get("readbacks_us") or {})
        for device in ("hv", "llrf", "ssa", "kly"):
            row[f"{device}_target_us"] = targets.get(device, "")
            row[f"{device}_readback_us"] = readbacks.get(device, "")
        for key, value in combined.items():
            if key in row and value is not None:
                row[key] = value
        return row

    def write(self, event: str, **values: Any) -> None:
        self._writer.writerow(self._row(self.metadata, event, values))
        self._stream.flush()

    def record_point(self, point: Mapping[str, Any]) -> None:
        self.write("point", **dict(point))

    def finish(self, result: Mapping[str, Any]) -> None:
        self.write(
            "result",
            status=result.get("status"),
            targets_us=result.get("initial_delays_us"),
            readbacks_us=result.get("restore_readbacks_us"),
            timing_restored=result.get("timing_restored"),
            energy_restored=result.get("energy_restored"),
            max_energy_drop_mev=result.get("max_energy_drop_mev"),
            retest_frames=result.get("retest_frames"),
            peak_index=(result.get("peak_point") or {}).get("acquisition_index"),
            best_index=(result.get("best_point") or {}).get("acquisition_index"),
            message=result.get("message"),
        )
        payload = {
            "schema_version": self.SCHEMA,
            "created_at": self._timestamp(),
            **self.metadata,
            **dict(result),
        }
        self.json_path.write_text(
            json.dumps(payload, indent=2, sort_keys=True, default=self._json_default),
            encoding="utf-8",
        )

    @classmethod
    def append_action(
        cls,
        csv_path: str | Path,
        json_path: str | Path,
        metadata: Mapping[str, Any],
        event: str,
        result: Mapping[str, Any],
    ) -> None:
        csv_path = Path(csv_path)
        with csv_path.open("a", encoding="utf-8", newline="") as stream:
            csv.DictWriter(stream, fieldnames=cls.FIELDNAMES).writerow(
                cls._row(metadata, event, result)
            )
        path = Path(json_path)
        payload = json.loads(path.read_text(encoding="utf-8"))
        payload[event] = {
            "recorded_at": cls._timestamp(),
            **dict(result),
        }
        path.write_text(
            json.dumps(payload, indent=2, sort_keys=True, default=cls._json_default),
            encoding="utf-8",
        )

    def close(self) -> None:
        if not self._stream.closed:
            self._stream.flush()
            self._stream.close()
