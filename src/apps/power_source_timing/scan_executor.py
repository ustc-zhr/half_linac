from __future__ import annotations

import math
import time
from contextlib import ExitStack
from dataclasses import dataclass, field, replace
from functools import partial
from pathlib import Path
from typing import Any, Callable, Mapping
from uuid import uuid4

import epics
from epics import PV, caget, caput

from half_linac.src.apps.energy_spectrum.spectrum_profile import SpectrumProfileError
from half_linac.src.shared.energy_tuning import normalize_pipeline
from half_linac.src.shared.energy_tuning.screen import (
    ScreenEnergyMatcher,
    ScreenImageAcquisition,
    aggregate_frame_energies,
    frame_energies_mev,
)
from half_linac.src.shared.machine_profile import (
    EnergyControlLock,
    TimingControlLock,
    require_workflow_write_allowed,
)
from half_linac.src.shared.machine_profile.app_runtime import (
    new_app_run_dir,
    resolve_app_runtime_paths,
)

from .model import DEVICES
from .profile_runtime import TimingGroup
from .scan import (
    TimingEnergyMatchResult,
    TimingEnergyScanCancelled,
    TimingEnergyScanResult,
    TimingEnergyScanner,
    TimingEnergyScanSettings,
    delay_targets,
)
from .scan_log import TimingEnergyScanLog


class DistinctFrameReader:
    """Read each timestamped ENY image at most once across a stability scan."""

    def __init__(self, pv):
        self.pv = pv
        self.seen_timestamps = set()

    def get(self):
        sample = self.pv.get_with_metadata(form="time", use_monitor=False)
        if not sample or sample.get("value") is None:
            raise SpectrumProfileError("No timestamped ENY image available.")
        stamp = sample.get("timestamp")
        if stamp is None or not math.isfinite(stamp):
            raise SpectrumProfileError("ENY image has no source timestamp.")
        if sample.get("posixseconds") is not None and sample.get("nanoseconds") is not None:
            stamp = (sample["posixseconds"], sample["nanoseconds"])
        if stamp in self.seen_timestamps:
            raise SpectrumProfileError("Repeated ENY image timestamp.")
        self.seen_timestamps.add(stamp)
        return sample["value"]


@dataclass(frozen=True)
class TimingEnergyScanRequest:
    context: Any
    group: TimingGroup
    settings: TimingEnergyScanSettings
    scan: Mapping[str, Any]
    image_pv: Any
    image_shape: tuple[int, int]
    pixel_width_mm: float
    energy_pv: str
    remove_bg: bool = False
    bg_image: Any = None
    background_metadata: Mapping[str, Any] = field(default_factory=dict)
    point_measurement: Mapping[str, Any] = field(default_factory=dict)
    roi: Any = None
    readback_tolerance_us: float = 0.001
    readback_timeout_s: float = 2.0
    readback_poll_interval_s: float = 0.05


@dataclass(frozen=True)
class TimingEnergyScanCallbacks:
    point: Callable[[dict[str, Any]], None] = field(default=lambda _payload: None)
    diagnostic: Callable[[Any, float, dict[str, Any]], None] = field(
        default=lambda _image, _energy, _quality: None
    )
    state: Callable[[str], None] = field(default=lambda _state: None)
    progress: Callable[[int, int], None] = field(
        default=lambda _completed, _total: None
    )
    match_state: Callable[[dict[str, Any]], None] = field(
        default=lambda _payload: None
    )
    batch_write: Callable[[str, dict[str, Any]], None] = field(
        default=lambda _group, _payload: None
    )


class TimingEnergyScanExecutor:
    """EPICS adapter, logging, and locks for one linked timing-energy scan."""

    def __init__(
        self,
        request: TimingEnergyScanRequest,
        *,
        cancel_requested: Callable[[], bool] | None = None,
        callbacks: TimingEnergyScanCallbacks | None = None,
        runs_dir: Path | None = None,
        manage_locks: bool = True,
        read_pv: Callable[[str], Any] | None = None,
        write_pv: Callable[..., Any] = caput,
        write_many: Callable[..., Any] = epics.caput_many,
        matcher_factory: Callable[..., Any] = ScreenEnergyMatcher,
    ) -> None:
        self.request = request
        self.cancel_requested = cancel_requested or (lambda: False)
        self.callbacks = callbacks or TimingEnergyScanCallbacks()
        self.runs_dir = None if runs_dir is None else Path(runs_dir)
        self.manage_locks = bool(manage_locks)
        self.read_pv = (
            read_pv if read_pv is not None else partial(caget, use_monitor=False)
        )
        self.write_pv = write_pv
        self.write_many = write_many
        self.matcher_factory = matcher_factory
        self.scan = dict(request.scan)
        self.point_measurement = dict(request.point_measurement)
        self._match_count = 0
        self._log_metadata = {
            "machine_id": request.context.machine.id,
            "backend": request.context.control_backend.name,
            "group": request.group.element_id,
        }

    def _prepare_imaging(self) -> None:
        request = self.request
        self.image_pv = request.image_pv
        if not hasattr(self.image_pv, "get"):
            self.image_pv = PV(str(self.image_pv))
        frame_reader = (DistinctFrameReader(self.image_pv)
                        if request.settings.max_energy_drop_mev is not None else self.image_pv)
        self.acquisition = ScreenImageAcquisition(
            frame_reader,
            request.image_shape,
            request.pixel_width_mm,
            background=request.bg_image if request.remove_bg else None,
            roi=request.roi,
            flip_y=bool(self.scan.get("image_flip_y", False)),
            beam_presence_sigma=float(self.scan.get("beam_presence_sigma", 6.0)),
            beam_presence_min_area_px=int(
                self.scan.get("beam_presence_min_area_px", 50)
            ),
        )
    def run(self) -> TimingEnergyScanResult:
        timing_lock = None
        energy_lock = None
        log = None
        try:
            epics.ca.use_initial_context()
            require_workflow_write_allowed(
                self.request.context,
                "power_source_timing",
                "Linked Timing Energy Scan",
            )
            if tuple(self.request.group.devices) != DEVICES:
                raise RuntimeError(
                    "Linked scan requires HV, LLRF, SSA, and KLY timing channels."
                )
            if self.manage_locks:
                timing_lock = TimingControlLock.for_machine(
                    self.request.context.machine.id,
                    {
                        "app": "power_source_timing",
                        "operation": "Linked Timing Energy Scan",
                    },
                )
                timing_lock.acquire()
                energy_lock = EnergyControlLock.for_machine(
                    self.request.context.machine.id,
                    {
                        "app": "power_source_timing",
                        "operation": "Linked Timing Energy Scan",
                    },
                )
                energy_lock.acquire()
            self._verify_triggers_enabled()
            self._prepare_imaging()
            runs_dir = self.runs_dir
            if runs_dir is None:
                runs_dir = resolve_app_runtime_paths(
                    Path(__file__).resolve().parent,
                    self.request.context,
                )["runs_dir"]
            metadata = {
                **self._log_metadata,
                "max_energy_drop_mev": self.request.settings.max_energy_drop_mev,
                "retest_frames": self.request.settings.retest_frames,
                "energy_pv": self.request.energy_pv,
                "image_shape": list(self.request.image_shape),
                "pixel_width_mm": self.request.pixel_width_mm,
                "background_used": self.request.remove_bg,
                "background": dict(self.request.background_metadata),
                "roi": (
                    self.request.roi.as_dict()
                    if self.request.roi is not None
                    else None
                ),
                "settings": {
                    **self.request.settings.__dict__,
                    "point_measurement": dict(self.point_measurement),
                    "energy_match": dict(self.scan),
                },
            }
            log = TimingEnergyScanLog.create(runs_dir, metadata)
            scanner = TimingEnergyScanner(
                self.request.settings,
                read_delays=self.read_delays,
                set_delays=self.set_delays,
                read_energy=self.read_energy,
                set_energy=self.set_energy,
                write_center_energy=self.write_energy,
                match_energy=self._match,
                measure_retest=self._measure_retest,
                cancel_requested=self.cancel_requested,
                progress_callback=lambda payload: self._progress(payload, log),
            )
            result = scanner.run()
            result = replace(
                result,
                csv_path=str(log.csv_path),
                json_path=str(log.json_path),
            )
            log.finish(result.to_mapping())
            return result
        except Exception as exc:
            result = TimingEnergyScanResult(
                status="FAILED",
                initial_delays_us={},
                initial_energy_mev=None,
                points=(),
                best_point=None,
                max_energy_drop_mev=self.request.settings.max_energy_drop_mev,
                retest_frames=self.request.settings.retest_frames,
                timing_restored=False,
                energy_restored=False,
                restore_errors={},
                message=str(exc),
                csv_path=str(log.csv_path) if log is not None else None,
                json_path=str(log.json_path) if log is not None else None,
            )
            if log is not None:
                log.finish(result.to_mapping())
            return result
        finally:
            if log is not None:
                log.close()
            if energy_lock is not None:
                energy_lock.release()
            if timing_lock is not None:
                timing_lock.release()
            if not hasattr(self.request.image_pv, "get") and hasattr(self, "image_pv"):
                try:
                    self.image_pv.disconnect()
                except Exception:
                    pass

    def _verify_triggers_enabled(self) -> None:
        disabled = []
        unreadable = []
        for device in DEVICES:
            raw = self.read_pv(self.request.group.pv(device, "enable"))
            try:
                enabled = bool(round(float(raw)))
            except (TypeError, ValueError, OverflowError):
                unreadable.append(device.upper())
                continue
            if not enabled:
                disabled.append(device.upper())
        if unreadable:
            raise RuntimeError(
                "Trigger state is unreadable: " + ", ".join(unreadable)
            )
        if disabled:
            raise RuntimeError(
                "All four timing triggers must already be enabled: "
                + ", ".join(disabled)
            )

    def read_delays(self) -> dict[str, float]:
        values = {}
        for device in DEVICES:
            raw = self.read_pv(self.request.group.pv(device, "delay_set"))
            try:
                value = float(raw)
            except (TypeError, ValueError) as exc:
                raise RuntimeError(
                    f"{device.upper()} delay setpoint is unreadable."
                ) from exc
            if not math.isfinite(value):
                raise RuntimeError(
                    f"{device.upper()} delay setpoint is not finite."
                )
            values[device] = value
        return values

    def read_energy(self) -> float:
        raw = self.read_pv(self.request.energy_pv)
        try:
            value = float(raw)
        except (TypeError, ValueError) as exc:
            raise RuntimeError("Coordinated energy setpoint is unreadable.") from exc
        if not math.isfinite(value):
            raise RuntimeError("Coordinated energy setpoint is not finite.")
        return value

    def set_delays(
        self,
        targets_us: Mapping[str, float],
    ) -> dict[str, float]:
        names = [
            self.request.group.pv(device, "delay_set") for device in DEVICES
        ]
        values = [float(targets_us[device]) for device in DEVICES]
        results = self.write_many(
            names,
            values,
            wait="all",
            connection_timeout=2.0,
            put_timeout=5.0,
        )
        failed = [
            device
            for index, device in enumerate(DEVICES)
            if index >= len(results) or results[index] != 1
        ]
        if failed:
            raise RuntimeError(
                "Timing write failed: " + ", ".join(item.upper() for item in failed)
            )

        timeout_s = float(self.request.readback_timeout_s)
        tolerance_us = float(self.request.readback_tolerance_us)
        deadline = time.monotonic() + timeout_s
        while True:
            matched = {}
            mismatches = {}
            for device, target in zip(DEVICES, values):
                raw = self.read_pv(
                    self.request.group.pv(device, "delay_readback")
                )
                try:
                    actual = float(raw)
                except (TypeError, ValueError):
                    actual = math.nan
                if math.isfinite(actual) and (
                    target - tolerance_us <= actual <= target + tolerance_us
                ):
                    matched[device] = actual
                else:
                    mismatches[device] = (target, actual)
            if not mismatches:
                return matched
            if time.monotonic() >= deadline:
                details = []
                for device, (target, actual) in mismatches.items():
                    observed = "readback unavailable"
                    if math.isfinite(actual):
                        observed = (
                            f"readback={actual:.12g}, delta={actual - target:+.6g}"
                        )
                    details.append(f"{device.upper()} target={target:.12g}, {observed}")
                raise RuntimeError(
                    "Timing readback verification failed · "
                    f"{' · '.join(details)} (us). "
                    f"Tolerance={tolerance_us:g} us, timeout={timeout_s:g} s."
                )
            time.sleep(
                min(
                    float(self.request.readback_poll_interval_s),
                    max(deadline - time.monotonic(), 0.0),
                )
            )

    def write_energy(self, value: float) -> None:
        target = float(value)
        if not self.write_pv(
            self.request.energy_pv,
            target,
            wait=True,
            timeout=10,
        ):
            raise RuntimeError("Coordinated energy setpoint write failed.")
        deadline = time.monotonic() + float(self.request.readback_timeout_s)
        tolerance = max(1e-6, abs(target) * 1e-9)
        while True:
            raw = self.read_pv(self.request.energy_pv)
            try:
                actual = float(raw)
            except (TypeError, ValueError):
                actual = math.nan
            if math.isfinite(actual) and abs(actual - target) <= tolerance:
                return
            if time.monotonic() >= deadline:
                rendered = f"{actual:g}" if math.isfinite(actual) else "unavailable"
                raise RuntimeError(
                    "Coordinated energy setpoint verification failed: "
                    f"target={target:g}, actual={rendered}."
                )
            time.sleep(
                min(
                    float(self.request.readback_poll_interval_s),
                    max(deadline - time.monotonic(), 0.0),
                )
            )

    def set_energy(self, value: float) -> None:
        self.write_energy(value)
        settle = max(float(self.request.settings.energy_settle_time_s), 0.0)
        if settle:
            time.sleep(settle)

    def _match(
        self,
        _offset_us: float,
        center: float,
        low: float,
        high: float,
        _attempt: int,
    ) -> TimingEnergyMatchResult:
        scan = dict(self.scan)
        scan.update(min=float(low), max=float(high), start_energy=float(center))
        scan["frame_samples"] = int(self.point_measurement["samples"])
        scan["min_valid_frames"] = int(
            self.point_measurement["min_valid_samples"]
        )
        scan["frame_interval_s"] = float(self.point_measurement["interval_s"])
        pipeline_name = "initial" if self._match_count == 0 else "tracking"
        configured_pipelines = dict(self.scan.get("pipelines", {}))
        pipeline = configured_pipelines.get(pipeline_name)
        if pipeline is None:
            pipeline = self.scan.get(f"{pipeline_name}_pipeline")
        objective = str(
            self.scan.get(f"{pipeline_name}_objective", "profile_lock")
        )
        scan["pipeline"] = normalize_pipeline(
            pipeline,
            legacy_objective=objective,
        )
        scan["objective"] = objective
        self._match_count += 1

        tuner = self.matcher_factory(
            flag_pv_obj=self.acquisition.image_pv,
            flag_pixel=self.request.image_shape,
            bend_pv=self.request.energy_pv,
            design_eta_m=float(scan["design_eta_m"]),
            progress_callback=self._match_progress,
            remove_bg=self.request.remove_bg,
            bg_image=self.request.bg_image,
            roi=self.acquisition.roi,
            flip_y=bool(scan.get("image_flip_y", False)),
            settle_time_s=float(scan.get("settle_time_s", 3.0)),
            restore_initial_on_failure=bool(
                scan.get("restore_initial_on_failure", True)
            ),
            cancel_requested=self.cancel_requested,
            restore_initial_on_cancel=True,
            frame_samples=int(scan["frame_samples"]),
            min_valid_frames=int(scan["min_valid_frames"]),
            frame_interval_s=float(scan["frame_interval_s"]),
            pixel_width_mm=float(self.request.pixel_width_mm),
            profile_fit_method=str(
                scan.get("profile_fit_method", "Gauss fit")
            ),
            min_fit_r_squared=float(scan.get("min_fit_r_squared", 0.3)),
            beam_presence_sigma=float(scan.get("beam_presence_sigma", 6.0)),
            beam_presence_min_area_px=int(
                scan.get("beam_presence_min_area_px", 50)
            ),
            x_reference_mm=float(scan.get("x_reference_mm", 0.0)),
            center_lock_trigger_mm=scan.get("center_lock_trigger_mm"),
            center_tolerance_mm=float(
                scan.get("center_tolerance_mm", 0.2)
            ),
            max_iterations=int(scan.get("max_iterations", 6)),
            max_correction_step_mev=float(
                scan.get("max_correction_step_mev", 20.0)
            ),
            objective=objective,
            pipeline=scan["pipeline"],
        )
        best = tuner.run(
            B_min=float(low),
            B_max=float(high),
            start_energy=float(center),
            center_lock_config=dict(
                scan.get("stages", {}).get(
                    "center_lock",
                    scan.get("center_lock", {}),
                )
            ),
        )
        info = dict(tuner.center_lock_result or {})
        measurement = tuner.result_measurement
        if best is not None and measurement is not None:
            return self._measured_result(
                measurement, {**info, **dict(tuner.acquisition.last_diagnostic or {})},
                str(tuner.get_last_status()), tuner.get_last_message(),
                min_frames=int(self.point_measurement["min_valid_samples"]),
            )

        diagnostic = dict(tuner.acquisition.last_diagnostic or {})
        return TimingEnergyMatchResult(
            False,
            str(tuner.get_last_status()),
            brightness=info.get("brightness"),
            valid_frames=diagnostic.get(
                "valid_frames",
                info.get("valid_frames"),
            ),
            total_frames=diagnostic.get("total_frames"),
            message=tuner.get_last_message(),
            diagnostics={**info, **diagnostic},
        )

    def _measure_retest(self, setpoint: float) -> TimingEnergyMatchResult:
        frames = self.request.settings.retest_frames
        try:
            measurement = self.acquisition.sample_profile(
                samples=frames, min_valid=2,
                interval_s=self.point_measurement["interval_s"],
                fit_method=self.scan.get("profile_fit_method", "Gauss fit"),
                cancel_requested=self.cancel_requested, allow_direct_fallback=True,
                min_fit_r_squared=self.scan.get("min_fit_r_squared", 0.3),
            )
        except InterruptedError as exc:
            raise TimingEnergyScanCancelled(str(exc)) from exc
        diagnostic = dict(self.acquisition.last_diagnostic or {})
        if measurement is None:
            return TimingEnergyMatchResult(
                False, "MEASUREMENT_FAILED", energy_setpoint_mev=setpoint,
                valid_frames=diagnostic.get("valid_frames", 0), total_frames=frames,
                message=diagnostic.get("message"), diagnostics=diagnostic,
            )
        return self._measured_result(
            {**measurement, "energy": setpoint}, diagnostic, "DONE", None, min_frames=2,
        )

    def _measured_result(self, measurement, diagnostic, status, message, *, min_frames):
        energy_setpoint = float(measurement["energy"])
        frame_energy = frame_energies_mev(
            energy_setpoint,
            measurement.get("frame_centers_mm"),
            self.scan.get("x_reference_mm", 0.0),
            self.scan["design_eta_m"],
        )
        statistics = aggregate_frame_energies(
            frame_energy,
            min_frames=min_frames,
        )
        if statistics is None:
            return TimingEnergyMatchResult(
                False,
                "MEASUREMENT_FAILED",
                message="No finite per-frame energy remained after measurement.",
            )
        beam_energy = float(statistics["mean_mev"])
        diagnostics = {
            key: value
            for key, value in {
                **diagnostic,
                "center_offset_mm": (
                    float(measurement["center_mm"])
                    - float(self.scan.get("x_reference_mm", 0.0))
                ),
                "fit_method": measurement.get("fit_method"),
                "fit_r_squared": measurement.get("fit_r_squared"),
                "frame_centers_mm": measurement.get("frame_centers_mm"),
                "frame_energies_mev": frame_energy,
                "frame_rejection_reasons": measurement.get(
                    "frame_rejection_reasons"
                ),
                "frame_fit_methods": measurement.get("frame_fit_methods"),
                "frame_fit_r_squared": measurement.get(
                    "frame_fit_r_squared"
                ),
                "frame_brightness": measurement.get("frame_brightness"),
            }.items()
            if key != "raw_image"
        }
        self.callbacks.diagnostic(
            measurement["raw_image"],
            energy_setpoint,
            {
                "valid_frames": int(measurement["valid_frames"]),
                "total_frames": int(measurement["total_frames"]),
                "fit_r_squared": measurement.get("fit_r_squared"),
                "center_mm": measurement.get("center_mm"),
                "beam_energy_mev": beam_energy,
                "energy_standard_deviation_mev": statistics[
                    "standard_deviation_mev"
                ],
            },
        )
        return TimingEnergyMatchResult(
            True,
            status,
            energy_mev=beam_energy,
            energy_setpoint_mev=energy_setpoint,
            energy_standard_deviation_mev=float(
                statistics["standard_deviation_mev"]
            ),
            energy_standard_error_mev=float(
                statistics["standard_error_mev"]
            ),
            brightness=float(measurement["brightness"]),
            valid_frames=int(statistics["frames_used"]),
            total_frames=int(measurement["total_frames"]),
            message=message,
            diagnostics=diagnostics,
        )

    def _match_progress(self, payload: Mapping[str, Any]) -> None:
        update = dict(payload)
        raw_image = update.pop("raw_image", None)
        if raw_image is not None:
            self.callbacks.diagnostic(
                raw_image,
                float(update.get("energy_mev", 0.0)),
                {
                    "valid_frames": update.get("valid_frames"),
                    "total_frames": update.get("total_frames"),
                    "fit_r_squared": update.get("fit_r_squared"),
                    "center_mm": update.get("center_mm"),
                    "match_stage": update.get("stage"),
                },
            )
        self.callbacks.match_state(update)

    def _progress(
        self,
        payload: Mapping[str, Any],
        log: TimingEnergyScanLog,
    ) -> None:
        event = str(payload.get("event", ""))
        if event in {"timing_set", "match_start"}:
            self.callbacks.state("Running")
        elif event == "retest_start":
            self.callbacks.state(f"Retesting candidate {payload['offset_us']:+g} μs")
            self.callbacks.progress(int(payload["completed"]), int(payload["total"]))
        elif event == "center_return":
            self.callbacks.state(
                "Returning to center "
                f"({float(payload.get('settle_time_s', 0.0)):g} s)"
            )
        elif event == "restore":
            self.callbacks.state("Restoring")
        if event in {
            "timing_set",
            "match_start",
            "center_return",
            "center_return_verified",
            "restore",
        }:
            log.write(
                event,
                **{
                    key: value
                    for key, value in payload.items()
                    if key != "event"
                },
            )
        if event == "point":
            point = dict(payload.get("point") or {})
            log.record_point(point)
            self.callbacks.point(point)
            self.callbacks.progress(
                int(point.get("acquisition_index", 0)) + 1,
                int(payload["total"]),
            )

    def _write_locks(self, stack: ExitStack, operation: str) -> None:
        require_workflow_write_allowed(
            self.request.context, "power_source_timing", operation
        )
        if self.manage_locks:
            machine = self.request.context.machine.id
            metadata = {"app": "power_source_timing", "operation": operation}
            stack.enter_context(TimingControlLock.for_machine(machine, metadata))
            stack.enter_context(EnergyControlLock.for_machine(machine, metadata))

    def _write_delays_and_settle(self, targets: Mapping[str, float]) -> dict[str, float]:
        readbacks = self.set_delays(targets)
        if self.request.settings.timing_settle_time_s:
            time.sleep(self.request.settings.timing_settle_time_s)
        return readbacks

    def _restore_values(
        self, targets: Mapping[str, float], energy: float | None
    ) -> tuple[dict[str, float], dict[str, str]]:
        readbacks = {}
        errors = {}
        try:
            readbacks = self._write_delays_and_settle(targets)
        except Exception as exc:
            errors["timing"] = str(exc)
        if energy is not None:
            try:
                self.set_energy(energy)
            except Exception as exc:
                errors["energy"] = str(exc)
        return readbacks, errors

    def _log_action(
        self, result: TimingEnergyScanResult, event: str, payload: dict[str, Any]
    ) -> dict[str, Any]:
        if result.csv_path and result.json_path:
            try:
                TimingEnergyScanLog.append_action(
                    result.csv_path, result.json_path, self._log_metadata, event, payload
                )
            except (OSError, ValueError, TypeError) as exc:
                payload["log_warning"] = f"Operation could not be logged: {exc}"
        return payload

    def apply_best(self, result: TimingEnergyScanResult, *, automatic: bool = False) -> dict[str, Any]:
        if automatic and self.cancel_requested():
            payload = {"status": "CANCELLED", "message": "Stopped before writing best"}
        elif automatic and not result.can_write_best:
            payload = {"status": "SKIPPED", "message": result.message or "No valid best with an energy setpoint"}
        else:
            try:
                payload = self._write_best_values(result)
            except Exception as exc:
                if not automatic:
                    raise
                payload = {"status": "BLOCKED", "message": str(exc)}
        return self._log_action(result, "batch_apply" if automatic else "apply", payload)

    def _write_best_values(self, result: TimingEnergyScanResult) -> dict[str, Any]:
        if result.status != "DONE" or not (result.timing_restored and result.energy_restored):
            raise RuntimeError("A completed scan with verified restoration is required.")
        best = result.best_point
        if not result.can_write_best:
            raise RuntimeError("No valid best point is available.")
        targets = delay_targets(
            best.targets_us, 0.0, minimum_us=self.request.settings.minimum_delay_us
        )
        energy = float(best.energy_setpoint_mev)
        settings = self.request.settings
        if not settings.energy_low_mev <= energy <= settings.energy_high_mev:
            raise ValueError("Best energy setpoint is outside the scan limits.")

        with ExitStack() as stack:
            self._write_locks(stack, "Apply Linked Timing Energy Best")
            self._verify_triggers_enabled()
            previous_delays = self.read_delays()
            previous_energy = self.read_energy()
            if self.cancel_requested():
                return {"status": "CANCELLED", "message": "Stopped before writing best"}
            energy_attempted = False
            try:
                self.callbacks.state("Applying best point")
                readbacks = self._write_delays_and_settle(targets)
                energy_attempted = True
                self.set_energy(energy)
                payload = {
                    "status": "APPLIED",
                    "offset_us": best.offset_us,
                    "targets_us": targets,
                    "readbacks_us": readbacks,
                    "matched_energy_mev": best.matched_energy_mev,
                    "energy_setpoint_mev": energy,
                }
            except Exception as exc:
                _, rollback_errors = self._restore_values(
                    previous_delays, previous_energy if energy_attempted else None
                )
                payload = {
                    "status": "APPLY_FAILED",
                    "message": str(exc),
                    "rollback_errors": rollback_errors,
                }
            return payload

    def restore_initial(self, result: TimingEnergyScanResult) -> dict[str, Any]:
        targets = delay_targets(
            result.initial_delays_us, 0.0, minimum_us=self.request.settings.minimum_delay_us
        )
        energy = result.initial_energy_mev
        if energy is None or not math.isfinite(energy):
            raise ValueError("Scan-start energy is unavailable.")

        with ExitStack() as stack:
            self._write_locks(stack, "Restore Linked Timing Energy Scan")
            readbacks, errors = self._restore_values(targets, energy)
            return self._log_action(result, "manual_restore", {
                "status": "RESTORE_FAILED" if errors else "RESTORED",
                "targets_us": targets,
                "readbacks_us": readbacks,
                "energy_setpoint_mev": energy,
                "timing_restored": "timing" not in errors,
                "energy_restored": "energy" not in errors,
                "message": " · ".join(f"{name}: {error}" for name, error in errors.items()),
            })


def run_timing_energy_batch(
    request: TimingEnergyScanRequest,
    groups: tuple[TimingGroup, ...],
    *,
    cancel_requested: Callable[[], bool],
    callbacks: TimingEnergyScanCallbacks,
    group_started: Callable[[int, str], None],
    group_finished: Callable[[str, TimingEnergyScanResult], None],
    write_best: bool = False,
) -> tuple[str, str]:
    context = request.context
    operation = "Linked Timing Energy Scan"
    if write_best:
        operation += " + Write Best"
    metadata = {"app": "power_source_timing", "operation": operation}
    active_group = ""
    applied = skipped = 0
    try:
        require_workflow_write_allowed(context, "power_source_timing", operation)
        runs_dir = None
        if len(groups) > 1:
            runs_dir = new_app_run_dir(
                Path(__file__).resolve().parent,
                context,
                kind="linked_timing_batch",
                suffix=uuid4().hex[:8],
            )
        with (
            TimingControlLock.for_machine(context.machine.id, metadata),
            EnergyControlLock.for_machine(context.machine.id, metadata),
        ):
            epics.ca.use_initial_context()
            for index, group in enumerate(groups):
                if cancel_requested():
                    return "CANCELLED", "Scan stopped"
                active_group = group.element_id
                group_started(index, active_group)
                executor = TimingEnergyScanExecutor(
                    replace(request, group=group),
                    cancel_requested=cancel_requested,
                    callbacks=callbacks,
                    runs_dir=runs_dir,
                    manage_locks=False,
                )
                result = executor.run()
                if result.status == "DONE" and not (
                    result.timing_restored and result.energy_restored
                ):
                    result = replace(
                        result,
                        status="RESTORE_FAILED",
                        message="Initial timing and energy were not verified after scan.",
                    )
                group_finished(active_group, result)
                if result.status != "DONE":
                    return (
                        result.status,
                        f"{active_group} · {result.message or result.status}",
                    )
                if write_best:
                    action = executor.apply_best(result, automatic=True)
                    callbacks.batch_write(active_group, action)
                    status = action["status"]
                    if status == "APPLIED":
                        applied += 1
                    elif status == "SKIPPED":
                        skipped += 1
                    else:
                        message = f"{active_group} · {action['message']}"
                        rollback = action.get("rollback_errors")
                        if rollback:
                            detail = ", ".join(f"{key}: {error}" for key, error in rollback.items())
                            return "RESTORE_FAILED", f"{message} · Rollback failed: {detail}"
                        return status, message
                    if cancel_requested():
                        return "CANCELLED", "Scan stopped after the current group"
                active_group = ""
    except Exception as exc:
        detail = f"{active_group} · {exc}" if active_group else str(exc)
        return "FAILED", detail
    if write_best:
        return "DONE", f"Scan complete · {applied} best written · {skipped} skipped"
    return "DONE", "Scan complete · initial timing and energy restored after each group"
