from __future__ import annotations

import json
import math
import statistics
import time
from contextlib import closing, nullcontext
from dataclasses import asdict, dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Any, Callable, Mapping

from epics import caget, caput

from half_linac.src.apps.rf_phase_scan.acceleration_check import BeamResponseUnavailable
from half_linac.src.apps.rf_phase_scan.amp_scan import EpicsAmpClient
from half_linac.src.apps.rf_phase_scan.joint_phase_scan import (
    JointPhaseScanConfig,
    PhaseResponseMeasurement,
    furthest_transmission_points,
    select_joint_phase,
    usable_phase_responses,
)
from half_linac.src.apps.rf_phase_scan.phase_energy_scan import (
    phase_difference_deg,
    wait_for_phase_readback,
    wrap_phase_deg,
)
from half_linac.src.shared.machine_profile import (
    EnergyControlLock,
    list_elements,
    require_workflow_write_allowed,
    resolve_channel,
    resolve_write_target,
)


class TransmissionRecoveryCancelled(RuntimeError):
    pass


@dataclass(frozen=True)
class TransmissionRecoverySettings:
    half_range_deg: float
    points: int
    settle_time_s: float
    samples_per_point: int
    sample_interval_s: float
    min_valid_samples: int
    readback_channel: str = "phase_readback"
    readback_tolerance_deg: float = 0.1
    readback_timeout_s: float = 2.0
    readback_poll_interval_s: float = 0.05
    all_downstream_bpms: bool = False
    minimum_transmission_sum: float = 10000.0
    maximum_relative_sum_change: float = 0.2

    def validate(self) -> None:
        numeric = (
            self.half_range_deg,
            self.settle_time_s,
            self.sample_interval_s,
            self.readback_tolerance_deg,
            self.readback_timeout_s,
            self.readback_poll_interval_s,
        )
        if not all(math.isfinite(float(value)) for value in numeric):
            raise ValueError("Transmission Recovery settings must be finite.")
        if not 0 < self.half_range_deg <= 180:
            raise ValueError("Phase half range must be in (0, 180].")
        if self.points < 3 or self.points % 2 == 0:
            raise ValueError("Phase points must be an odd integer of at least 3.")
        if self.settle_time_s < 0 or self.sample_interval_s < 0:
            raise ValueError("Settle and sample intervals must not be negative.")
        if self.samples_per_point < 1:
            raise ValueError("Samples per point must be at least 1.")
        if not 1 <= self.min_valid_samples <= self.samples_per_point:
            raise ValueError("Minimum valid samples must be within samples per point.")
        if self.all_downstream_bpms and not (
            math.isfinite(self.minimum_transmission_sum) and self.minimum_transmission_sum > 0
            and 0 <= self.maximum_relative_sum_change < 1
        ):
            raise ValueError("Invalid downstream BPM SUM limits.")
        if (
            self.readback_tolerance_deg < 0
            or self.readback_timeout_s < 0
            or self.readback_poll_interval_s <= 0
        ):
            raise ValueError("Phase readback verification settings are invalid.")

    def execution_offsets(self) -> tuple[float, ...]:
        self.validate()
        branch_points = (self.points - 1) // 2
        step = self.half_range_deg / branch_points
        positive = tuple(step * index for index in range(1, branch_points + 1))
        negative = tuple(-step * index for index in range(1, branch_points + 1))
        return (0.0, *positive, *negative)


@dataclass(frozen=True)
class TransmissionRecoveryStage:
    index: int
    rf_element: str
    target_bpm: str
    phase_pv: str
    phase_readback_pv: str
    signal_pv: str
    extra_bpms: tuple[str, ...] = ()
    signal_channel: str = "sum"

    @property
    def bpms(self):
        return (self.target_bpm, *self.extra_bpms)


@dataclass(frozen=True)
class TransmissionRecoveryCallbacks:
    item: Callable[[int, Mapping[str, Any]], None] = field(
        default=lambda _index, _record: None
    )
    point: Callable[[int, Mapping[str, Any]], None] = field(
        default=lambda _index, _point: None
    )
    state: Callable[[str], None] = field(default=lambda _state: None)
    decide: Callable[[Mapping[str, Any]], str] | None = None


def settings_from_config(
    recovery_config: Mapping[str, Any],
) -> TransmissionRecoverySettings:
    phase = dict(recovery_config["phase_scan"])
    measurement = dict(recovery_config["measurement"])
    verification = dict(phase.get("readback_verification", {}))
    defaults = recovery_config.get("phase_response_defaults", {})
    settings = TransmissionRecoverySettings(
        half_range_deg=float(phase["half_range_deg"]),
        points=int(phase["points"]),
        settle_time_s=float(phase["settle_time_s"]),
        samples_per_point=int(measurement["samples_per_point"]),
        sample_interval_s=float(measurement["sample_interval_s"]),
        min_valid_samples=int(measurement["min_valid_samples"]),
        readback_channel=str(verification.get("channel", "phase_readback")),
        minimum_transmission_sum=float(defaults.get("minimum_transmission_sum", 10000)),
        maximum_relative_sum_change=float(defaults.get("maximum_relative_sum_change", 0.2)),
        readback_tolerance_deg=float(verification.get("tolerance_deg", 0.1)),
        readback_timeout_s=float(verification.get("timeout_s", 2.0)),
        readback_poll_interval_s=float(
            verification.get("poll_interval_s", 0.05)
        ),
    )
    settings.validate()
    return settings


def discover_recovery_stages(
    context,
    recovery_config: Mapping[str, Any],
    *,
    mode: str | None = None,
) -> tuple[TransmissionRecoveryStage, ...]:
    if not recovery_config.get("enabled", False):
        return ()
    measurement = dict(recovery_config["measurement"])
    signal_channel = str(measurement.get("channel", "sum"))
    verification = dict(recovery_config["phase_scan"].get("readback_verification", {}))
    readback_channel = str(verification.get("channel", "phase_readback"))
    stages = []
    bpm_ranges = {}
    if recovery_config.get("downstream_bpm_ends"):
        bpms = sorted(list_elements(context.profile, kind="bpm"), key=lambda bpm: bpm.order)
        ordered = [bpm.id for bpm in bpms]
        targets = {stage["target_bpm"] for stage in recovery_config["stages"]}
        for first, last in recovery_config["downstream_bpm_ends"].items():
            if first not in targets or first not in ordered or last not in ordered:
                raise ValueError(f"Invalid downstream BPM range: {first} to {last}.")
            start, end = ordered.index(first), ordered.index(last)
            if end < start:
                raise ValueError(f"Downstream BPM {last} precedes {first}.")
            bpm_ranges[first] = tuple(ordered[start + 1:end + 1])
    for index, item in enumerate(recovery_config["stages"]):
        rf_element = str(item["rf_element"])
        target_bpm = str(item["target_bpm"])
        target = resolve_write_target(
            context,
            rf_element,
            logical_channel="phase_set",
            unit="deg",
            mode=mode,
        )
        stages.append(
            TransmissionRecoveryStage(
                index=index,
                rf_element=rf_element,
                target_bpm=target_bpm,
                extra_bpms=bpm_ranges.get(target_bpm, ()),
                signal_channel=signal_channel,
                phase_pv=target.pv_name,
                phase_readback_pv=resolve_channel(
                    context, rf_element, readback_channel, mode=mode
                ),
                signal_pv=resolve_channel(
                    context, target_bpm, signal_channel, mode=mode
                ),
            )
        )
    return tuple(stages)


class TransmissionRecoveryRunner:
    """Sequential RF phase scan with optional downstream transmission and response measurements."""

    def __init__(
        self,
        *,
        context,
        candidates: tuple[TransmissionRecoveryStage, ...],
        stages: tuple[TransmissionRecoveryStage, ...],
        settings: TransmissionRecoverySettings,
        directory: Path,
        callbacks: TransmissionRecoveryCallbacks | None = None,
        configuration_snapshot: Mapping[str, Any] | None = None,
        read: Callable[[str], Any] = caget,
        write: Callable[..., Any] = caput,
        lock_factory=EnergyControlLock.for_machine,
        sleeper: Callable[[float], None] = time.sleep,
        response_routes: Mapping[str, JointPhaseScanConfig] | None = None,
        response_client_factory=EpicsAmpClient,
        transmission_client_factory=EpicsAmpClient,
    ) -> None:
        self.context = context
        self.candidates = tuple(candidates)
        self.stages = tuple(stages)
        self.settings = settings
        self.directory = Path(directory)
        self.callbacks = callbacks or TransmissionRecoveryCallbacks()
        self.configuration_snapshot = (
            dict(configuration_snapshot)
            if configuration_snapshot is not None else None
        )
        self.read = read
        self.write = write
        self.lock_factory = lock_factory
        self.sleeper = sleeper
        self.response_routes = dict(response_routes) if response_routes is not None else None
        self.response_client_factory = response_client_factory
        self.transmission_client_factory = transmission_client_factory
        self.transmission_client = None
        self.stopping = False
        self.status = "pending"
        self.error = ""
        self.initial_snapshot: dict[str, Any] | None = None
        self.expected_phases: dict[str, float] = {}
        self.phase_commands: dict[str, tuple[float, ...]] = {}
        self.transmission_signals: dict[str, dict[str, str]] = {}
        self.records = [
            {
                "rf_element": stage.rf_element,
                "target_bpm": stage.target_bpm,
                "status": "pending",
                "points": [],
            }
            for stage in self.stages
        ]

    def stop(self) -> None:
        self.stopping = True

    def _check_cancelled(self) -> None:
        if self.stopping:
            raise TransmissionRecoveryCancelled("Transmission Recovery stopped by operator.")

    @staticmethod
    def _finite(value: Any, label: str) -> float:
        try:
            number = float(value)
        except (TypeError, ValueError) as exc:
            raise RuntimeError(f"{label} is unavailable.") from exc
        if not math.isfinite(number):
            raise RuntimeError(f"{label} is not finite.")
        return number

    @staticmethod
    def _optional_finite(value: Any) -> float | None:
        try:
            number = float(value)
        except (TypeError, ValueError):
            return None
        return number if math.isfinite(number) else None

    def _wait(self, duration_s: float, *, cancellable: bool = True) -> None:
        deadline = time.monotonic() + max(float(duration_s), 0.0)
        while True:
            if cancellable:
                self._check_cancelled()
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                return
            self.sleeper(min(remaining, 0.05))

    def _set_phase(self, stage: TransmissionRecoveryStage, value: float) -> float:
        command = wrap_phase_deg(float(value))
        if self.response_routes is not None:
            actual = self._finite(self.read(stage.phase_pv), f"{stage.rf_element} phase setpoint")
            if all(
                abs(phase_difference_deg(actual, expected)) > self.settings.readback_tolerance_deg
                for expected in self.phase_commands[stage.rf_element]
            ):
                raise RuntimeError(f"{stage.rf_element} phase setpoint changed outside this scan.")
            self.phase_commands[stage.rf_element] = (actual, command)
        if not self.write(stage.phase_pv, command, wait=True, timeout=5):
            raise RuntimeError(f"{stage.rf_element} phase setpoint write failed.")
        if self.response_routes is not None:
            self.phase_commands[stage.rf_element] = (command,)
        wait_for_phase_readback(
            lambda: self.read(stage.phase_readback_pv),
            command,
            tolerance_deg=self.settings.readback_tolerance_deg,
            timeout_s=self.settings.readback_timeout_s,
            poll_interval_s=self.settings.readback_poll_interval_s,
        )
        return command

    def _validate_stages(self) -> None:
        self.settings.validate()
        if not self.stages:
            raise RuntimeError("No Transmission Recovery stages were selected.")
        candidate_indices = {stage.rf_element: stage.index for stage in self.candidates}
        selected = [stage.rf_element for stage in self.stages]
        if len(selected) != len(set(selected)):
            raise RuntimeError("Transmission Recovery contains duplicate RF stages.")
        if any(element not in candidate_indices for element in selected):
            raise RuntimeError("Transmission Recovery contains an unknown RF stage.")
        indices = [candidate_indices[element] for element in selected]
        if indices != sorted(indices):
            raise RuntimeError(
                "Selected Transmission Recovery stages must follow configured order."
            )
        if self.settings.all_downstream_bpms:
            for stage, record in zip(self.stages, self.records):
                signals = {stage.target_bpm: stage.signal_pv}
                for bpm in stage.extra_bpms:
                    signals[bpm] = resolve_channel(self.context, bpm, stage.signal_channel)
                record["transmission_bpms"] = list(signals)
                if stage.extra_bpms:
                    self.transmission_signals[stage.rf_element] = signals
        if self.response_routes is not None:
            for stage in self.stages:
                route = self.response_routes.get(stage.rf_element)
                if route is None or route.response.rf_element != stage.rf_element:
                    raise RuntimeError(f"{stage.rf_element} has no phase-response path.")

    def _snapshot(self) -> None:
        devices: dict[str, Any] = {}
        expected: dict[str, float] = {}
        for index, stage in enumerate(self.stages):
            setpoint = self._finite(
                self.read(stage.phase_pv), f"{stage.rf_element} phase setpoint"
            )
            readback = self._finite(
                self.read(stage.phase_readback_pv),
                f"{stage.rf_element} phase readback",
            )
            if (
                abs(phase_difference_deg(readback, setpoint))
                > self.settings.readback_tolerance_deg
            ):
                raise RuntimeError(
                    f"{stage.rf_element} phase readback does not match its setpoint."
                )
            devices[stage.rf_element] = {
                "phase_setpoint_deg": setpoint,
                "phase_readback_deg": readback,
                "phase_pv": stage.phase_pv,
                "phase_readback_pv": stage.phase_readback_pv,
                "target_bpm": stage.target_bpm,
                "signal_pv": stage.signal_pv,
            }
            expected[stage.rf_element] = setpoint
            self.records[index]["initial_phase_deg"] = setpoint
            self.callbacks.item(index, dict(self.records[index]))
        self.expected_phases = expected
        self.phase_commands = {name: (phase,) for name, phase in expected.items()}
        self.initial_snapshot = {
            "schema_version": "rf_transmission_recovery_snapshot_v1",
            "created_at": datetime.now().astimezone().isoformat(
                timespec="milliseconds"
            ),
            "machine_id": self.context.machine.id,
            "backend": self.context.control_backend.name,
            "devices": devices,
        }

    def _check_expected_state(self) -> None:
        for stage in self.stages:
            expected = self.expected_phases[stage.rf_element]
            setpoint = self._finite(
                self.read(stage.phase_pv), f"{stage.rf_element} phase setpoint"
            )
            readback = self._finite(
                self.read(stage.phase_readback_pv),
                f"{stage.rf_element} phase readback",
            )
            if (
                abs(phase_difference_deg(setpoint, expected))
                > self.settings.readback_tolerance_deg
            ):
                raise RuntimeError(
                    f"{stage.rf_element} phase changed outside this recovery run."
                )
            if (
                abs(phase_difference_deg(readback, expected))
                > self.settings.readback_tolerance_deg
            ):
                raise RuntimeError(
                    f"{stage.rf_element} phase readback drifted outside this recovery run."
                )

    def _payload(self) -> dict[str, Any]:
        payload = {
            "schema_version": "rf_transmission_recovery_v1",
            "machine_id": self.context.machine.id,
            "backend": self.context.control_backend.name,
            "status": self.status,
            "error": self.error,
            "updated_at": datetime.now().astimezone().isoformat(
                timespec="milliseconds"
            ),
            "configuration": {
                "candidate_stages": [
                    {
                        "rf_element": stage.rf_element,
                        "target_bpm": stage.target_bpm,
                    }
                    for stage in self.candidates
                ],
                "selected_stages": [
                    {
                        "rf_element": stage.rf_element,
                        "target_bpm": stage.target_bpm,
                    }
                    for stage in self.stages
                ],
                "settings": asdict(self.settings),
                "workflow_snapshot": self.configuration_snapshot,
            },
            "initial_snapshot": self.initial_snapshot,
            "expected_phases_deg": dict(self.expected_phases),
            "items": self.records,
            "directory": str(self.directory),
            "json_path": str(self.directory / "run.json"),
        }
        if self.response_routes is not None:
            payload["configuration"].update(
                selection_mode="acceleration_and_sum",
                phase_response_routes={
                    name: asdict(route) for name, route in self.response_routes.items()
                },
            )
        return payload

    def _save(self) -> None:
        self.directory.mkdir(parents=True, exist_ok=True)
        path = self.directory / "run.json"
        temporary = path.with_suffix(".json.tmp")
        temporary.write_text(
            json.dumps(self._payload(), indent=2, sort_keys=True),
            encoding="utf-8",
        )
        temporary.replace(path)

    def _update(self, index: int, **values: Any) -> None:
        self.records[index].update(values)
        self.callbacks.item(index, dict(self.records[index]))
        self._save()

    def _summarize_sum(self, samples):
        valid = [sample for sample in samples if sample is not None]
        median = statistics.median(valid) if len(valid) >= self.settings.min_valid_samples else None
        return dict(samples=samples, valid_samples=len(valid), median_sum=median,
                    status="valid" if median is not None else "invalid")

    def _sample_downstream(self, signals):
        """Collect new source updates for each BPM within the same sampling round."""
        watermarks = dict.fromkeys(signals)
        values = {bpm: [] for bpm in signals}
        timestamps = {bpm: [] for bpm in signals}
        for sample_index in range(self.settings.samples_per_point):
            fresh = {}
            deadline = time.monotonic() + 2.0
            while len(fresh) < len(signals) and time.monotonic() < deadline:
                for bpm, pv in signals.items():
                    self._check_cancelled()
                    if bpm in fresh:
                        continue
                    try:
                        reading = self.transmission_client.read(pv)
                    except RuntimeError:
                        continue
                    stamp = reading.timestamp
                    if stamp is None:
                        continue
                    previous = watermarks[bpm]
                    if previous is None or stamp > previous:
                        watermarks[bpm] = stamp
                        if previous is not None:
                            fresh[bpm] = reading
                if len(fresh) < len(signals):
                    self._wait(0.05)
            for bpm in signals:
                reading = fresh.get(bpm)
                values[bpm].append(reading.value if reading else None)
                timestamps[bpm].append(reading.timestamp if reading else None)
            if sample_index + 1 < self.settings.samples_per_point:
                self._wait(self.settings.sample_interval_s)
        return {
            bpm: dict(self._summarize_sum(values[bpm]), timestamps=timestamps[bpm])
            for bpm in signals
        }

    def _measure_transmission(self, stage, reference=None):
        signals = self.transmission_signals.get(stage.rf_element)
        if not signals:
            samples = []
            for i in range(self.settings.samples_per_point):
                self._check_cancelled()
                samples.append(self._optional_finite(self.read(stage.signal_pv)))
                if i + 1 < self.settings.samples_per_point:
                    self._wait(self.settings.sample_interval_s)
            return self._summarize_sum(samples)

        readings = self._sample_downstream(signals)
        minimum, tolerance = self._sum_limits(stage)
        for reading in readings.values():
            value = reading["median_sum"]
            seen = sum(v is not None and v >= minimum for v in reading["samples"])
            reading["beam_detected"] = (value >= minimum and seen >= self.settings.min_valid_samples
                                        if value is not None else None)
        result = dict(bpm_sums=readings, transmission_reach=0, transmission_bpm=None,
                      median_sum=None, status="invalid")
        reach = 0
        for i, (bpm, reading) in enumerate(readings.items()):
            value = reading["median_sum"]
            if value is None:
                result["transmission_reason"] = f"{bpm}: insufficient valid samples."
                return result
            reached = reading["beam_detected"]
            baseline = reference["bpm_sums"][bpm] if reference else None
            if baseline and baseline["beam_detected"]:
                if not reached or value < baseline["median_sum"] * (1 - tolerance):
                    result["transmission_reason"] = f"{bpm}: transmission fell below the reference limit."
                    return result
            if reached and i == reach:
                reach += 1
        if reach == 0:
            result["transmission_reason"] = f"{stage.target_bpm}: insufficient transmission SUM."
        else:
            bpm = stage.bpms[reach - 1]
            result.update(readings[bpm], transmission_reach=reach, transmission_bpm=bpm)
        return result

    def _sum_limits(self, stage):
        route = (self.response_routes or {}).get(stage.rf_element)
        if route is not None:
            return route.minimum_transmission_sum, route.response.maximum_relative_sum_change
        return self.settings.minimum_transmission_sum, self.settings.maximum_relative_sum_change

    def _acquire_point(
        self,
        index: int,
        stage: TransmissionRecoveryStage,
        initial_phase: float,
        offset_deg: float,
        acquisition_index: int,
        response: PhaseResponseMeasurement | None,
    ) -> dict[str, Any]:
        self._check_cancelled()
        command = self._set_phase(stage, initial_phase + offset_deg)
        self._wait(self.settings.settle_time_s)
        points = self.records[index]["points"]
        point = {
            "acquisition_index": acquisition_index,
            "offset_deg": float(offset_deg),
            "requested_phase_unwrapped_deg": float(initial_phase + offset_deg),
            "command_phase_deg": command,
            **self._measure_transmission(stage, points[0] if points else None),
        }
        self.records[index]["points"].append(point)
        if response is not None:
            self._save()
            point["response"] = {}
            median_sum = point.get("bpm_sums", {}).get(stage.target_bpm, point)["median_sum"]
            if median_sum is None or median_sum < response.route.minimum_transmission_sum:
                point["response"].update(
                    status="skipped", reason=f"{stage.target_bpm}: insufficient transmission SUM.",
                )
            else:
                response.measure(command, point["response"])
        self.callbacks.point(index, dict(point))
        self._save()
        return point

    def _scan_stage(
        self,
        index: int,
        stage: TransmissionRecoveryStage,
        initial_phase: float,
        response: PhaseResponseMeasurement | None,
    ) -> list[dict[str, Any]]:
        points: list[dict[str, Any]] = []
        scan_error: Exception | None = None
        try:
            for acquisition_index, offset in enumerate(
                self.settings.execution_offsets()
            ):
                self._check_cancelled()
                if acquisition_index == (self.settings.points + 1) // 2:
                    self.callbacks.state(
                        f"{stage.rf_element}: returning to initial phase"
                    )
                    self._set_phase(stage, initial_phase)
                    self._wait(self.settings.settle_time_s)
                self.callbacks.state(
                    f"{stage.rf_element}: point {acquisition_index + 1}/"
                    f"{self.settings.points}"
                )
                points.append(
                    self._acquire_point(
                        index,
                        stage,
                        initial_phase,
                        offset,
                        acquisition_index,
                        response,
                    )
                )
            if response is not None:
                self._repeat_reference(index, stage, points, response)
        except Exception as exc:
            scan_error = exc
        try:
            self._set_phase(stage, initial_phase)
            self._wait(self.settings.settle_time_s, cancellable=False)
        except Exception as restore_exc:
            if scan_error is not None:
                raise RuntimeError(
                    f"{scan_error}; phase restore failed: {restore_exc}"
                ) from restore_exc
            raise RuntimeError(
                f"{stage.rf_element} phase restore failed: {restore_exc}"
            ) from restore_exc
        if scan_error is not None:
            raise scan_error
        self._check_cancelled()
        return points

    def _repeat_reference(self, index, stage, points, response):
        usable, _ = usable_phase_responses(points)
        if len(usable) < 3:
            return
        self._check_cancelled()
        reference = usable[0]
        self.callbacks.state(f"{stage.rf_element}: repeating reference response")
        phase = self._set_phase(stage, reference["command_phase_deg"])
        self._wait(self.settings.settle_time_s)
        repeat = {"acquisition_index": reference["acquisition_index"], "command_phase_deg": phase}
        self.records[index]["response_reference_repeat"] = repeat
        response.measure(phase, repeat)
        self._save()

    @staticmethod
    def _sum_peak(stage, points, *, require_variation):
        valid = furthest_transmission_points(points)
        if len(valid) < (2 if require_variation else 1):
            raise RuntimeError(
                f"{stage.target_bpm} did not provide enough valid scan points."
            )
        values = {float(point["median_sum"]) for point in valid}
        if require_variation and len(values) == 1:
            raise RuntimeError(
                f"{stage.target_bpm} SUM has no measurable phase response."
            )
        peak_sum = max(values)
        peaks = [
            point for point in valid if float(point["median_sum"]) == peak_sum
        ]
        return min(
            peaks,
            key=lambda point: (
                abs(float(point["offset_deg"])),
                float(point["offset_deg"]),
            ),
        )

    def _choose_phase(self, index, stage, points, response):
        record = self.records[index]
        has_sum = any(point["median_sum"] is not None for point in points)
        multi = stage.rf_element in self.transmission_signals
        if response is not None and not has_sum and not multi:
            for point in points:
                point["acceleration"] = "undetermined"
            record["initial_phase_acceleration"] = "undetermined"
            record["acceleration_analysis"] = {
                "status": "undetermined", "reason": f"{stage.target_bpm}: no usable transmission SUM.",
            }
            return None
        peak = None
        if has_sum or not multi:
            peak = self._sum_peak(stage, points, require_variation=response is None and not multi)
            record.update(
                peak_phase_deg=peak["command_phase_deg"],
                peak_offset_deg=peak["offset_deg"],
                peak_sum=peak["median_sum"],
                peak_acquisition_index=peak["acquisition_index"],
            )
            if multi:
                record["peak_bpm"] = peak["transmission_bpm"]
        elif response is None:
            reasons = sorted({point["transmission_reason"] for point in points})
            record["error"] = "No phase with usable downstream transmission. " + " ".join(reasons)
        if response is None:
            initial = points[0]
            if multi and peak and initial["transmission_bpm"] == peak["transmission_bpm"]:
                # Keep the initial phase when the two measured SUM bands overlap.
                spread = sum(
                    statistics.median(abs(v - p["median_sum"]) for v in p["samples"] if v is not None)
                    for p in (initial, peak)
                )
                if peak["median_sum"] - initial["median_sum"] <= spread:
                    return initial
            return peak
        repeat = record.get("response_reference_repeat", {})
        reference = points[repeat["acquisition_index"]] if repeat else None
        best, analysis = select_joint_phase(points, reference, repeat, response.route)
        record["acceleration_analysis"] = analysis
        record["initial_phase_acceleration"] = points[0]["acceleration"]
        return best

    def _manual_selection(self, index, stage, points, route):
        if self.callbacks.decide is None or len(self.stages) < 2:
            return None
        record = self.records[index]
        initial = points[0]
        peak_index = record.get("peak_acquisition_index")
        peak = points[peak_index] if peak_index is not None else None
        minimum = route.minimum_transmission_sum
        can_keep = initial["median_sum"] is not None and initial["median_sum"] >= minimum
        can_apply_peak = (
            peak is not None and peak["median_sum"] >= minimum
            and peak["acceleration"] != "decelerating"
        )
        reason = record["acceleration_analysis"]["reason"]
        self.status = "awaiting_decision"
        self._update(index, status="awaiting_decision", error=reason)
        choice = self.callbacks.decide({
            "rf_element": stage.rf_element,
            "target_bpm": stage.target_bpm,
            "reason": reason,
            "initial_phase_deg": record["initial_phase_deg"],
            "initial_sum": initial["median_sum"],
            "initial_bpm": initial.get("transmission_bpm") or stage.target_bpm,
            "initial_acceleration": initial["acceleration"],
            "peak_phase_deg": record.get("peak_phase_deg"),
            "peak_sum": record.get("peak_sum"),
            "peak_bpm": record.get("peak_bpm", stage.target_bpm),
            "peak_acceleration": peak["acceleration"] if peak is not None else "undetermined",
            "minimum_sum": minimum,
            "can_keep": can_keep,
            "can_apply_peak": can_apply_peak,
        })
        self._check_cancelled()
        self.status = "running"
        if choice == "keep_initial" and can_keep:
            best = initial
        elif choice == "use_sum_peak" and can_apply_peak:
            best = peak
        else:
            choice, best = "stop", None
        record["operator_decision"] = {"action": choice}
        return best

    def _verify_sum(self, stage, point, initial, record):
        bpm = point.get("transmission_bpm", stage.target_bpm)
        self.callbacks.state(f"{stage.rf_element}: rechecking transmission to {bpm}")
        repeat = self._measure_transmission(stage, initial)
        record["sum_recheck"] = repeat
        minimum, tolerance = self._sum_limits(stage)
        if "bpm_sums" in point:
            if repeat["transmission_reach"] < point["transmission_reach"]:
                reason = repeat.get("transmission_reason") or f"Beam no longer reaches {bpm}."
                raise BeamResponseUnavailable(reason)
            for upstream in stage.bpms[:point["transmission_reach"] - 1]:
                previous = point["bpm_sums"][upstream]["median_sum"]
                if repeat["bpm_sums"][upstream]["median_sum"] < previous * (1 - tolerance):
                    raise BeamResponseUnavailable(f"{upstream}: rechecked SUM did not reproduce.")
            measured = repeat["bpm_sums"][bpm]["median_sum"]
        else:
            measured = repeat["median_sum"]
        if measured is None or measured < minimum:
            raise BeamResponseUnavailable(f"{bpm}: rechecked SUM is below the required level.")
        if abs(measured - point["median_sum"]) > tolerance * point["median_sum"]:
            raise BeamResponseUnavailable(f"{bpm}: rechecked SUM did not reproduce.")

    def _run_stage(self, index, stage, initial_phase, response):
        self._check_cancelled()
        record = self.records[index]
        with response.open() if response is not None else nullcontext() as snapshot:
            if response is not None:
                record["response_snapshot"] = snapshot
            points = self._scan_stage(index, stage, initial_phase, response)
            best = self._choose_phase(index, stage, points, response)
            self._check_cancelled()
            if best is None and response is not None:
                best = self._manual_selection(index, stage, points, response.route)
            if best is None:
                reason = record.get("acceleration_analysis", {}).get("reason") or record["error"]
                self._update(index, status="undetermined", error=reason)
                return False
            multi = "transmission_bpm" in best
            if multi:
                record["selected_bpm"] = best["transmission_bpm"]
            if multi or response is not None:
                record.update(
                    selected_phase_deg=best["command_phase_deg"],
                    selected_acquisition_index=best["acquisition_index"],
                    selected_sum=best["median_sum"],
                )
            if response is not None:
                record["selected_response"] = best["response"].get("slope")
            self._update(index, status="applying", error="")
            if response is not None:
                self._check_expected_state()
                verification = record["response_application_verification"] = {"before": {}}
                response.verify_phase(initial_phase, verification["before"])
            try:
                applied = best["command_phase_deg"]
                if response is None or best["offset_deg"] != 0.0:
                    applied = self._set_phase(stage, applied)
                if multi or response is not None:
                    self._wait(self.settings.settle_time_s)
                    decision = record.get("operator_decision")
                    if multi or decision is not None:
                        self._verify_sum(stage, best, points[0], decision if decision is not None else record)
                if response is not None:
                    verification["after"] = {}
                    response.verify_phase(applied, verification["after"])
                self._check_cancelled()
            except Exception as exc:
                try:
                    self._set_phase(stage, initial_phase)
                except Exception as restore_exc:
                    raise RuntimeError(f"{exc}; phase restore failed: {restore_exc}") from restore_exc
                if isinstance(exc, BeamResponseUnavailable):
                    self._update(index, status="undetermined", error=str(exc))
                    return False
                raise
            self.expected_phases[stage.rf_element] = applied
            self._update(index, status="applied", applied_phase_deg=applied)
            return True

    def run(self) -> dict[str, Any]:
        active_index = 0
        lock = self.lock_factory(
            self.context.machine.id,
            {"app": "rf_phase_scan", "operation": "RF Transmission Recovery"},
        )
        try:
            self.status = "preflight"
            self._validate_stages()
            require_workflow_write_allowed(
                self.context, "rf_phase_scan", "RF Transmission Recovery"
            )
            lock.acquire()
            self._snapshot()
            self._save()
            self.status = "running"
            self._save()
            for active_index, stage in enumerate(self.stages):
                if self.stopping:
                    self.status = "stopped"
                    break
                self._check_expected_state()
                initial_phase = self.expected_phases[stage.rf_element]
                self._update(active_index, status="scanning", points=[])
                response = None
                if self.response_routes is not None:
                    response = PhaseResponseMeasurement(
                        context=self.context,
                        route=self.response_routes[stage.rf_element],
                        on_state=self.callbacks.state,
                        check_cancelled=self._check_cancelled,
                        client_factory=self.response_client_factory,
                        sleep=self.sleeper,
                    )
                client = (closing(self.transmission_client_factory())
                          if stage.rf_element in self.transmission_signals else nullcontext())
                with client as self.transmission_client:
                    applied = self._run_stage(active_index, stage, initial_phase, response)
                if not applied:
                    self.status = "undetermined"
                    self.error = self.records[active_index]["error"]
                    break
            else:
                self.status = "completed"
        except TransmissionRecoveryCancelled as exc:
            self.status = "stopped"
            self.error = str(exc)
            if self.records and self.records[active_index]["status"] in {
                "pending",
                "scanning",
                "awaiting_decision",
                "applying",
            }:
                self.records[active_index].update(
                    status="stopped", error=self.error
                )
                self.callbacks.item(
                    active_index, dict(self.records[active_index])
                )
        except Exception as exc:
            self.status = "failed"
            self.error = str(exc)
            if self.records and self.records[active_index]["status"] in {
                "pending",
                "scanning",
                "awaiting_decision",
                "applying",
            }:
                self.records[active_index].update(
                    status="failed", error=self.error
                )
                self.callbacks.item(
                    active_index, dict(self.records[active_index])
                )
        finally:
            for index, record in enumerate(self.records):
                if record["status"] == "pending":
                    record["status"] = "not_run"
                    self.callbacks.item(index, dict(record))
            try:
                self._save()
            finally:
                lock.release()
        return self._payload()


def restore_recovery_snapshot(
    *,
    context,
    stages: tuple[TransmissionRecoveryStage, ...],
    settings: TransmissionRecoverySettings,
    snapshot: Mapping[str, Any],
    expected_phases: Mapping[str, float],
    read: Callable[[str], Any] = caget,
    write: Callable[..., Any] = caput,
    lock_factory=EnergyControlLock.for_machine,
) -> dict[str, float]:
    """Restore one run snapshot after confirming no selected phase changed externally."""

    require_workflow_write_allowed(
        context, "rf_phase_scan", "RF Transmission Recovery Snapshot Restore"
    )
    devices = snapshot.get("devices")
    if not isinstance(devices, Mapping):
        raise RuntimeError("Transmission Recovery snapshot is invalid.")
    lock = lock_factory(
        context.machine.id,
        {"app": "rf_phase_scan", "operation": "RF Recovery Snapshot Restore"},
    )
    lock.acquire()
    try:
        for stage in stages:
            expected = float(expected_phases[stage.rf_element])
            setpoint = TransmissionRecoveryRunner._finite(
                read(stage.phase_pv), f"{stage.rf_element} phase setpoint"
            )
            readback = TransmissionRecoveryRunner._finite(
                read(stage.phase_readback_pv),
                f"{stage.rf_element} phase readback",
            )
            if (
                abs(phase_difference_deg(setpoint, expected))
                > settings.readback_tolerance_deg
                or abs(phase_difference_deg(readback, expected))
                > settings.readback_tolerance_deg
            ):
                raise RuntimeError(
                    f"{stage.rf_element} changed outside this recovery run; "
                    "snapshot restore was refused."
                )

        restored: dict[str, float] = {}
        for stage in stages:
            device = devices.get(stage.rf_element)
            if not isinstance(device, Mapping):
                raise RuntimeError(
                    f"Snapshot does not contain {stage.rf_element}."
                )
            initial = float(device["phase_setpoint_deg"])
            command = wrap_phase_deg(initial)
            if not write(stage.phase_pv, command, wait=True, timeout=5):
                raise RuntimeError(
                    f"{stage.rf_element} snapshot restore write failed."
                )
            wait_for_phase_readback(
                lambda pv=stage.phase_readback_pv: read(pv),
                command,
                tolerance_deg=settings.readback_tolerance_deg,
                timeout_s=settings.readback_timeout_s,
                poll_interval_s=settings.readback_poll_interval_s,
            )
            restored[stage.rf_element] = command
        return restored
    finally:
        lock.release()

