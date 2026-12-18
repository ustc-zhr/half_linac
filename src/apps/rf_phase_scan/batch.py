from __future__ import annotations

import json
import math
from dataclasses import asdict, dataclass, field, replace
from datetime import datetime
from pathlib import Path
from typing import Any, Callable, Mapping
from uuid import uuid4

from epics import caget
from PyQt5.QtCore import Qt, QSignalBlocker, QThread, pyqtSignal
from PyQt5.QtWidgets import (
    QAbstractItemView,
    QCheckBox,
    QDialog,
    QDialogButtonBox,
    QFrame,
    QHBoxLayout,
    QHeaderView,
    QLabel,
    QMessageBox,
    QPushButton,
    QSpinBox,
    QTableWidget,
    QTableWidgetItem,
    QVBoxLayout,
)

from half_linac.src.apps.rf_phase_scan.scan_widgets import station_selector
from half_linac.src.apps.rf_phase_scan.executor import (
    RFPhaseScanCallbacks,
    RFPhaseScanExecutor,
    RFPhaseScanRequest,
)
from half_linac.src.apps.rf_phase_scan.history import BatchHistory
from half_linac.src.apps.rf_phase_scan.phase_energy_scan import (
    PhaseScanExtension,
    PhaseScanPoint,
    fit_phase_energy_curve,
    phase_difference_deg,
)
from half_linac.src.shared.machine_profile import (
    EnergyControlLock,
    MachineProfileError,
    get_workflow,
    list_elements,
    resolve_channel,
    resolve_write_target,
    require_workflow_write_allowed,
)


PHASE_EPSILON_DEG = 1e-9


@dataclass(frozen=True)
class CrestQualitySettings:
    min_points_used: int = 5
    min_r_squared: float = 0.90
    crest_edge_margin_steps: int = 1

    @classmethod
    def from_mapping(cls, value: Mapping[str, Any] | None):
        raw = dict(value or {})
        return cls(
            min_points_used=int(raw.get("min_points_used", 5)),
            min_r_squared=float(raw.get("min_r_squared", 0.90)),
            crest_edge_margin_steps=int(raw.get("crest_edge_margin_steps", 1)),
        )


@dataclass(frozen=True)
class CrestQualityAssessment:
    accepted: bool
    reasons: tuple[str, ...]
    crest_phase_deg: float | None = None
    crest_energy_mev: float | None = None
    energy_gain_mev: float | None = None
    r_squared: float | None = None
    points_used: int = 0


def evaluate_crest_quality(
    result: Mapping[str, Any],
    settings: CrestQualitySettings,
    *,
    energy_low_mev: float,
    energy_high_mev: float,
    scan_step_deg: float | None = None,
    check_crest_interior: bool = True,
) -> CrestQualityAssessment:
    reasons: list[str] = []
    fit = result.get("fit")
    if not isinstance(fit, Mapping):
        return CrestQualityAssessment(False, ("Phase-energy fit is unavailable.",))

    names = (
        "baseline_energy_mev",
        "amplitude_mev",
        "crest_phase_unwrapped_deg",
        "crest_phase_command_deg",
        "rmse_mev",
        "r_squared",
        "points_used",
    )
    values: dict[str, float] = {}
    for name in names:
        try:
            value = float(fit[name])
        except (KeyError, TypeError, ValueError):
            reasons.append(f"Fit field {name} is unavailable.")
            continue
        if not math.isfinite(value):
            reasons.append(f"Fit field {name} is not finite.")
            continue
        values[name] = value

    points_used = int(values.get("points_used", 0))
    r_squared = values.get("r_squared")
    if points_used < settings.min_points_used:
        reasons.append(
            f"Only {points_used} points were used; {settings.min_points_used} required."
        )
    if r_squared is None or r_squared < settings.min_r_squared:
        score = "unavailable" if r_squared is None else f"{r_squared:.4f}"
        reasons.append(
            f"Curve R2 {score} is below {settings.min_r_squared:.4f}."
        )

    if check_crest_interior:
        phases = []
        for point in result.get("points") or ():
            try:
                phase = float(point["requested_phase_unwrapped_deg"])
            except (KeyError, TypeError, ValueError):
                continue
            if math.isfinite(phase):
                phases.append(phase)
        phases = sorted(set(phases))
        crest_unwrapped = values.get("crest_phase_unwrapped_deg")
        if len(phases) < 2:
            reasons.append("The executed phase range is unavailable.")
        elif crest_unwrapped is not None:
            scan_low, scan_high = phases[0], phases[-1]
            step = (scan_high - scan_low) / (len(phases) - 1)
            tolerance = 0.0
            if scan_step_deg is not None:
                step = scan_step_deg
                tolerance = PHASE_EPSILON_DEG
            margin = settings.crest_edge_margin_steps * step
            interior_low = scan_low + margin - tolerance
            interior_high = scan_high - margin + tolerance
            if crest_unwrapped < interior_low or crest_unwrapped > interior_high:
                reasons.append(
                    "Crest is outside the accepted interior of the executed phase range."
                )

    crest_energy = None
    if "baseline_energy_mev" in values and "amplitude_mev" in values:
        crest_energy = values["baseline_energy_mev"] + values["amplitude_mev"]
        if not math.isfinite(crest_energy):
            reasons.append("Fitted crest energy is not finite.")
        elif not float(energy_low_mev) <= crest_energy <= float(energy_high_mev):
            reasons.append("Fitted crest energy is outside coordinated energy limits.")

    return CrestQualityAssessment(
        accepted=not reasons,
        reasons=tuple(reasons),
        crest_phase_deg=values.get("crest_phase_command_deg"),
        crest_energy_mev=crest_energy,
        energy_gain_mev=values.get("amplitude_mev"),
        r_squared=r_squared,
        points_used=points_used,
    )


def _valid_scan_points(result: Mapping[str, Any]) -> list[Mapping[str, Any]]:
    points = []
    for point in result.get("points") or ():
        phase = point.get("requested_phase_unwrapped_deg")
        energy = point.get("matched_energy_mev")
        if (
            point.get("status") == "ok"
            and point.get("use_in_fit") is not False
            and isinstance(phase, (int, float))
            and math.isfinite(phase)
            and isinstance(energy, (int, float))
            and math.isfinite(energy)
        ):
            points.append(point)
    return points


@dataclass(frozen=True)
class RFPhaseBatchDevice:
    element_id: str
    display_name: str
    order: int
    target: Any
    phase_pv: str
    phase_readback_pv: str
    apply_eligible: bool = True


def discover_crest_devices(context, workflow, phase_readback_channel):
    batch = workflow.get("batch", {})
    excluded_tags = {str(tag) for tag in batch.get("exclude_tags", ())}
    devices = []
    for element in list_elements(context, kind="rf"):
        if not {"llrf", "wrapped_phase"}.issubset(element.tags):
            continue
        if excluded_tags.intersection(element.tags):
            continue
        try:
            target = resolve_write_target(
                context, element.id, logical_channel="phase_set", unit="deg"
            )
            readback = resolve_channel(context, element.id, phase_readback_channel)
        except MachineProfileError:
            continue
        devices.append(
            RFPhaseBatchDevice(
                element_id=element.id,
                display_name=element.display_name,
                order=element.order,
                target=target,
                phase_pv=target.pv_name,
                phase_readback_pv=readback,
                apply_eligible=bool(batch.get("enabled")),
            )
        )
    return tuple(sorted(devices, key=lambda item: (item.order, item.element_id)))


def discover_batch_devices(context, workflow, phase_readback_channel):
    return tuple(device for device in discover_crest_devices(context, workflow, phase_readback_channel)
                 if device.apply_eligible)


@dataclass(frozen=True)
class RFPhaseBatchTask:
    device: RFPhaseBatchDevice
    request: RFPhaseScanRequest


@dataclass(frozen=True)
class RFPhaseBatchResult:
    status: str
    directory: str
    records: tuple[Mapping[str, Any], ...]
    error: str = ""


@dataclass(frozen=True)
class RFPhaseBatchCallbacks:
    item: Callable[[int, Mapping[str, Any]], None] = field(
        default=lambda _index, _record: None
    )
    point: Callable[[dict[str, Any]], None] = field(default=lambda _point: None)
    diagnostic: Callable[[Any, float, dict[str, Any]], None] = field(
        default=lambda _image, _energy, _quality: None
    )
    scan_state: Callable[[str], None] = field(default=lambda _state: None)
    match_state: Callable[[dict[str, Any]], None] = field(
        default=lambda _payload: None
    )
    scan_finished: Callable[[dict[str, Any]], None] = field(
        default=lambda _result: None
    )


class RFPhaseBatchRunner:
    """Synchronous batch state machine; one QThread adapter owns it in the GUI."""

    def __init__(
        self,
        *,
        context,
        devices: tuple[RFPhaseBatchDevice, ...],
        tasks: tuple[RFPhaseBatchTask, ...],
        quality: CrestQualitySettings,
        directory: Path,
        callbacks: RFPhaseBatchCallbacks | None = None,
        executor_factory=RFPhaseScanExecutor,
        read: Callable[[str], Any] = caget,
        lock_factory=EnergyControlLock.for_machine,
        max_extension_deg: float | None = None,
        apply_qualified: bool = True,
    ) -> None:
        self.context = context
        self.devices = tuple(devices)
        self.tasks = tuple(tasks)
        self.quality = quality
        self.directory = Path(directory)
        self.callbacks = callbacks or RFPhaseBatchCallbacks()
        self.executor_factory = executor_factory
        self.read = read
        self.lock_factory = lock_factory
        self.apply_qualified = apply_qualified
        self.max_extension_deg = max_extension_deg
        self.stopping = False
        self.active_executor = None
        self.status = "pending"
        self.error = ""
        self.expected_phases: dict[str, float] = {}
        self.expected_energy: float | None = None
        self.initial_snapshot: dict[str, Any] | None = None
        self.records = [
            {
                "element_id": task.device.element_id,
                "display_name": task.device.display_name,
                "status": "pending",
                "archive": str(
                    self.directory
                    / f"{index + 1:03d}_{task.device.element_id}"
                ),
            }
            for index, task in enumerate(self.tasks)
        ]

    def stop(self) -> None:
        self.stopping = True

    @staticmethod
    def _finite(value, name):
        if value is None:
            raise RuntimeError(f"{name} is unavailable.")
        number = float(value)
        if not math.isfinite(number):
            raise RuntimeError(f"{name} is not finite.")
        return number

    def _write_json(self, path: Path, payload: Mapping[str, Any]) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        temporary = path.with_suffix(path.suffix + ".tmp")
        temporary.write_text(
            json.dumps(dict(payload), indent=2, sort_keys=True) + "\n",
            encoding="utf-8",
        )
        temporary.replace(path)

    def _configuration_snapshot(self) -> dict[str, Any]:
        if not self.tasks:
            return {}
        request = self.tasks[0].request
        return {
            **(
                {"max_extension_deg": self.max_extension_deg}
                if self.max_extension_deg is not None
                else {}
            ),
            "apply_qualified": self.apply_qualified,
            "selected_elements": [task.device.element_id for task in self.tasks],
            "candidate_elements": [device.element_id for device in self.devices],
            "phase_scan": asdict(request.settings),
            "point_measurement": dict(request.point_measurement),
            "energy_match": dict(request.scan),
            "phase_verification": dict(request.phase_verification),
            "energy_pv": request.energy_pv,
            "energy_machine_limits_mev": {
                "low": request.energy_machine_low_mev,
                "high": request.energy_machine_high_mev,
            },
            "background_used": bool(request.remove_bg),
            "roi": (
                request.roi.as_dict()
                if request.roi is not None and hasattr(request.roi, "as_dict")
                else None
            ),
        }

    def _save(self) -> None:
        self._write_json(
            self.directory / "crest_gain.json",
            {
                "schema_version": "rf_crest_batch_v1",
                "machine_id": self.context.machine.id,
                "backend": self.context.control_backend.name,
                "status": self.status,
                "error": self.error,
                "updated_at": datetime.now().astimezone().isoformat(
                    timespec="milliseconds"
                ),
                "quality": asdict(self.quality),
                "configuration": self._configuration_snapshot(),
                "initial_snapshot": self.initial_snapshot,
                "items": self.records,
            },
        )

    def _validate_tasks(self) -> None:
        if not self.tasks:
            raise RuntimeError("No RF phase batch tasks were selected.")
        if self.max_extension_deg is not None:
            workflow = get_workflow(self.context.profile, "rf_phase_scan")
            extrapolation = workflow.get("batch", {}).get("extrapolation")
            if extrapolation is None:
                raise RuntimeError("Crest verification is unavailable for this machine profile.")
            maximum = extrapolation["max_extension_deg"]
            if not 1 <= self.max_extension_deg <= maximum:
                raise RuntimeError(f"Crest verification extension must be between 1 and {maximum:g} deg.")
        candidate_ids = {device.element_id for device in self.devices}
        selected_ids = [task.device.element_id for task in self.tasks]
        if len(selected_ids) != len(set(selected_ids)):
            raise RuntimeError("RF phase batch contains duplicate LLRF tasks.")
        if not set(selected_ids).issubset(candidate_ids):
            raise RuntimeError("RF phase batch contains an ineligible LLRF task.")
        if selected_ids != [
            task.device.element_id
            for task in sorted(
                self.tasks, key=lambda item: (item.device.order, item.device.element_id)
            )
        ]:
            raise RuntimeError("RF phase batch tasks must follow machine order.")

        if self.apply_qualified and any(not task.device.apply_eligible for task in self.tasks):
            raise RuntimeError("Selection includes an LLRF that only supports scanning.")

        reference = self.tasks[0].request
        for task in self.tasks:
            request = task.request
            if request.target.element_id != task.device.element_id:
                raise RuntimeError("RF phase batch target and device do not match.")
            if request.energy_pv != reference.energy_pv:
                raise RuntimeError("RF phase batch tasks must share one energy channel.")
            if (
                asdict(request.settings) != asdict(reference.settings)
                or dict(request.scan) != dict(reference.scan)
                or dict(request.point_measurement)
                != dict(reference.point_measurement)
                or dict(request.phase_verification)
                != dict(reference.phase_verification)
            ):
                raise RuntimeError("RF phase batch tasks must share frozen scan settings.")

        if not self.apply_qualified:
            return
        points = int(reference.settings.points)
        if self.quality.min_points_used < 3 or self.quality.min_points_used > points:
            raise RuntimeError(
                "Batch minimum fitted points must be between 3 and the current scan points."
            )
        if not 0 <= self.quality.min_r_squared <= 1:
            raise RuntimeError("Batch minimum R2 must be in [0, 1].")
        if (
            self.quality.crest_edge_margin_steps < 0
            or self.quality.crest_edge_margin_steps * 2 >= points - 1
        ):
            raise RuntimeError("Batch crest edge margin leaves no accepted scan interior.")

    def _snapshot(self) -> tuple[dict[str, Any], float]:
        request = self.tasks[0].request
        tolerance = float(request.phase_verification["tolerance_deg"])
        devices = {}
        expected = {}
        for device in self.devices:
            setpoint = self._finite(
                self.read(device.phase_pv), f"{device.element_id} phase setpoint"
            )
            readback = self._finite(
                self.read(device.phase_readback_pv),
                f"{device.element_id} phase readback",
            )
            if abs(phase_difference_deg(readback, setpoint)) > tolerance:
                raise RuntimeError(
                    f"{device.element_id} phase readback does not match its setpoint."
                )
            devices[device.element_id] = {
                "phase_setpoint_deg": setpoint,
                "phase_readback_deg": readback,
                "phase_pv": device.phase_pv,
                "phase_readback_pv": device.phase_readback_pv,
            }
            expected[device.element_id] = setpoint
        energy = self._finite(
            self.read(request.energy_pv), "Coordinated energy setpoint"
        )
        self.expected_phases = expected
        self.expected_energy = energy
        snapshot = {
            "schema_version": "rf_crest_batch_snapshot_v1",
            "created_at": datetime.now().astimezone().isoformat(
                timespec="milliseconds"
            ),
            "machine_id": self.context.machine.id,
            "backend": self.context.control_backend.name,
            "energy_pv": request.energy_pv,
            "energy_setpoint_mev": energy,
            "devices": devices,
        }
        self.initial_snapshot = snapshot
        for index, task in enumerate(self.tasks):
            self.records[index].update(
                initial_phase_deg=expected[task.device.element_id],
                initial_energy_mev=energy,
            )
            self.callbacks.item(index, dict(self.records[index]))
        self._write_json(self.directory / "initial_snapshot.json", snapshot)
        return devices, energy

    def _check_expected_state(self) -> None:
        request = self.tasks[0].request
        tolerance = float(request.phase_verification["tolerance_deg"])
        for device in self.devices:
            setpoint = self._finite(
                self.read(device.phase_pv), f"{device.element_id} phase setpoint"
            )
            readback = self._finite(
                self.read(device.phase_readback_pv),
                f"{device.element_id} phase readback",
            )
            expected = self.expected_phases[device.element_id]
            if abs(phase_difference_deg(setpoint, expected)) > tolerance:
                raise RuntimeError(
                    f"{device.element_id} phase changed outside this batch: "
                    f"expected {expected:g} deg, setpoint {setpoint:g} deg."
                )
            if abs(phase_difference_deg(readback, expected)) > tolerance:
                raise RuntimeError(
                    f"{device.element_id} phase readback drifted outside this batch: "
                    f"expected {expected:g} deg, readback {readback:g} deg."
                )
        energy = self._finite(
            self.read(request.energy_pv), "Coordinated energy setpoint"
        )
        if self.expected_energy is None or not math.isclose(
            energy, self.expected_energy, abs_tol=0.01, rel_tol=0
        ):
            raise RuntimeError(
                "Coordinated energy changed outside this batch: "
                f"expected {self.expected_energy:g} MeV, actual {energy:g} MeV."
            )

    def _update(self, index: int, **values) -> None:
        self.records[index].update(values)
        self.callbacks.item(index, dict(self.records[index]))
        self._save()

    def _restore_apply_failure(
        self,
        executor: RFPhaseScanExecutor,
        initial_phase: float,
        initial_energy: float,
    ) -> list[str]:
        errors = []
        try:
            executor.set_phase(initial_phase)
        except Exception as exc:
            errors.append(f"phase restore failed: {exc}")
        try:
            executor.set_energy(initial_energy)
        except Exception as exc:
            errors.append(f"energy restore failed: {exc}")
        return errors

    def _assess_with_extension(
        self,
        index: int,
        task: RFPhaseBatchTask,
        result: Mapping[str, Any],
        archive: Path,
        *,
        energy_low_mev: float,
        energy_high_mev: float,
    ) -> CrestQualityAssessment:
        limit = self.max_extension_deg
        assert limit is not None
        settings = task.request.settings
        step = (settings.high_offset_deg - settings.low_offset_deg) / (settings.points - 1)
        quality_options = {
            "scan_step_deg": step,
            "energy_low_mev": energy_low_mev,
            "energy_high_mev": energy_high_mev,
        }
        points = sorted(
            _valid_scan_points(result), key=lambda point: point["requested_phase_unwrapped_deg"]
        )
        fit = result.get("fit")
        crest = fit.get("crest_phase_unwrapped_deg") if isinstance(fit, Mapping) else None
        if len(points) < 2 or not isinstance(crest, (int, float)) or not math.isfinite(crest):
            return evaluate_crest_quality({"fit": fit, "points": points}, self.quality, **quality_options)

        low = points[0]["requested_phase_unwrapped_deg"]
        high = points[-1]["requested_phase_unwrapped_deg"]
        center = (low + high) / 2.0
        crest = center + phase_difference_deg(crest, center)
        fit = {**fit, "crest_phase_unwrapped_deg": crest}
        initial = {"fit": fit, "points": points}
        assessment = evaluate_crest_quality(initial, self.quality, **quality_options)
        outside = crest < low - PHASE_EPSILON_DEG or crest > high + PHASE_EPSILON_DEG
        if not outside or self.stopping or low == high:
            return assessment
        if not evaluate_crest_quality(
            initial, self.quality, check_crest_interior=False, **quality_options
        ).accepted:
            return assessment

        direction = 1 if crest > high else -1
        anchor = points[-1] if direction > 0 else points[0]
        boundary = anchor["requested_phase_unwrapped_deg"]
        prediction = {
            "predicted_crest_unwrapped_deg": crest,
            "predicted_crest_command_deg": assessment.crest_phase_deg,
            "boundary_phase_deg": boundary,
        }
        self.records[index]["extrapolation"] = prediction

        def reject(reason: str) -> CrestQualityAssessment:
            prediction["reason"] = reason
            return replace(assessment, accepted=False, reasons=(reason,))

        if math.isclose(abs(crest - center), 180.0, rel_tol=0, abs_tol=PHASE_EPSILON_DEG):
            return reject("Extrapolated crest is equally far from both scan boundaries.")
        steps_to_crest = math.ceil((abs(crest - boundary) - PHASE_EPSILON_DEG) / step)
        steps_past_crest = max(2, self.quality.crest_edge_margin_steps + 1)
        added_steps = steps_to_crest + steps_past_crest
        if added_steps * step > limit + PHASE_EPSILON_DEG:
            return reject(
                f"Crest verification needs {added_steps * step:g} deg of extension "
                f"(limit {limit:g} deg)."
            )
        if high - low + added_steps * step >= 360.0 - PHASE_EPSILON_DEG:
            return reject("Crest verification would repeat phases over a full RF period.")

        extension = PhaseScanExtension(
            phases_deg=tuple(boundary + direction * step * i for i in range(added_steps + 1)),
            anchor_energy_mev=anchor["matched_energy_mev"],
        )
        prediction.update(
            phases_deg=extension.phases_deg,
            anchor_energy_mev=extension.anchor_energy_mev,
            anchor_tolerance_mev=extension.anchor_tolerance_mev,
        )
        self._update(index, status="verifying", quality=asdict(assessment))
        if self.stopping:
            return reject("Crest verification stopped before the first measurement.")

        executor = self.executor_factory(
            replace(task.request, extension=extension),
            cancel_requested=lambda: self.stopping,
            callbacks=RFPhaseScanCallbacks(
                diagnostic=self.callbacks.diagnostic,
                match_state=self.callbacks.match_state,
                state=lambda state: self.callbacks.scan_state(f"Verifying · {state}"),
            ),
            runs_dir=archive / "verification",
            manage_lock=False,
        )
        self.active_executor = executor
        verification = executor.run()
        self.active_executor = None
        status = verification.get("status", "FAILED")
        prediction.update(
            scan_status=status,
            csv_path=verification.get("csv_path"),
            json_path=verification.get("json_path"),
        )
        restored = verification.get("phase_restored") and verification.get("energy_restored")
        stopped = self.stopping and status == "CANCELLED"
        if not restored or (status not in {"DONE", "REJECTED"} and not stopped):
            reason = verification.get("message") or "Crest verification scan or restoration failed."
            prediction["reason"] = reason
            raise RuntimeError(reason)
        self._check_expected_state()
        if self.stopping:
            return reject(verification.get("message") or "Crest verification stopped.")
        if status == "REJECTED":
            return reject(verification.get("message") or "Crest verification rejected the scan.")

        measured = _valid_scan_points(verification)
        if len(measured) != len(extension.phases_deg) or any(
            not math.isclose(
                point["requested_phase_unwrapped_deg"], phase, rel_tol=0, abs_tol=PHASE_EPSILON_DEG
            )
            for point, phase in zip(measured, extension.phases_deg)
        ):
            return reject("Crest verification did not measure every planned phase successfully.")
        measured_anchor = measured[0]["matched_energy_mev"]
        prediction["repeated_anchor_energy_mev"] = measured_anchor
        if not extension.anchor_matches(measured_anchor):
            return reject("Repeat measurement at the scan boundary exceeds the energy tolerance.")

        merged = [point for point in points if point["requested_phase_unwrapped_deg"] != boundary]
        merged.extend(measured)
        verified_fit = fit_phase_energy_curve([PhaseScanPoint(**point) for point in merged])
        if verified_fit is None:
            return reject("The combined scan did not produce a phase-energy fit.")
        measured_low, measured_high = sorted((extension.phases_deg[0], extension.phases_deg[-1]))
        measured_center = (measured_low + measured_high) / 2.0
        verified_crest = measured_center + phase_difference_deg(
            verified_fit.crest_phase_unwrapped_deg, measured_center
        )
        final_fit = asdict(replace(verified_fit, crest_phase_unwrapped_deg=verified_crest))
        prediction["final_fit"] = final_fit
        if not measured_low + PHASE_EPSILON_DEG < verified_crest < measured_high - PHASE_EPSILON_DEG:
            return reject("Crest verification did not measure both sides of the final crest.")
        verified = evaluate_crest_quality(
            {"fit": final_fit, "points": measured}, self.quality, **quality_options
        )
        prediction["verified"] = verified.accepted
        prediction["reason"] = "; ".join(verified.reasons) or None
        return verified

    def run(self) -> RFPhaseBatchResult:
        active_index = 0
        lock = self.lock_factory(
            self.context.machine.id,
            {"app": "rf_phase_scan", "operation": "RF Crest Batch"},
        )
        try:
            self.status = "preflight"
            self._save()
            self._validate_tasks()
            require_workflow_write_allowed(
                self.context, "rf_phase_scan", "RF Crest Batch"
            )
            lock.acquire()
            self._snapshot()
            self.status = "running"
            self._save()
            skipped = False
            for active_index, task in enumerate(self.tasks):
                if self.stopping:
                    self.status = "stopped"
                    break
                self._check_expected_state()
                initial_phase = self.expected_phases[task.device.element_id]
                initial_energy = self._finite(
                    self.read(task.request.energy_pv),
                    "Coordinated energy setpoint",
                )
                archive = Path(self.records[active_index]["archive"])
                archive.mkdir(parents=True, exist_ok=True)
                self._update(
                    active_index,
                    status="scanning",
                    initial_phase_deg=initial_phase,
                    initial_energy_mev=initial_energy,
                )
                scan_callbacks = RFPhaseScanCallbacks(
                    point=self.callbacks.point,
                    diagnostic=self.callbacks.diagnostic,
                    state=self.callbacks.scan_state,
                    match_state=self.callbacks.match_state,
                )
                executor = self.executor_factory(
                    task.request,
                    cancel_requested=lambda: self.stopping,
                    callbacks=scan_callbacks,
                    runs_dir=archive,
                    manage_lock=False,
                )
                self.active_executor = executor
                result = executor.run()
                self.callbacks.scan_finished(dict(result))
                self.active_executor = None
                scan_status = str(result.get("status", "FAILED"))
                self.records[active_index].update(
                    scan_status=scan_status,
                    csv_path=result.get("csv_path"),
                    json_path=result.get("json_path"),
                )
                if scan_status == "CANCELLED" and self.stopping:
                    if not result.get("phase_restored") or not result.get("energy_restored"):
                        raise RuntimeError(
                            result.get("message")
                            or f"{task.device.element_id} did not restore after Stop."
                        )
                    self._update(active_index, status="stopped")
                    self.status = "stopped"
                    break
                if (
                    scan_status != "DONE"
                    or not result.get("phase_restored")
                    or not result.get("energy_restored")
                ):
                    raise RuntimeError(
                        result.get("message")
                        or f"{task.device.element_id} scan or restoration failed."
                    )
                self._check_expected_state()
                energy_low = task.request.energy_machine_low_mev
                energy_high = task.request.energy_machine_high_mev
                if energy_low is None:
                    energy_low = task.request.settings.energy_low_mev
                if energy_high is None:
                    energy_high = task.request.settings.energy_high_mev
                if self.max_extension_deg is None:
                    assessment = evaluate_crest_quality(
                        result, self.quality, energy_low_mev=energy_low, energy_high_mev=energy_high
                    )
                else:
                    assessment = self._assess_with_extension(
                        active_index, task, result, archive,
                        energy_low_mev=energy_low, energy_high_mev=energy_high,
                    )
                quality_payload = asdict(assessment)
                quality_payload["reasons"] = list(assessment.reasons)
                self.records[active_index]["quality"] = quality_payload
                if self.stopping and (not self.apply_qualified or assessment.accepted or self.max_extension_deg is not None):
                    self._update(active_index, status="stopped")
                    self.status = "stopped"
                    break
                if not self.apply_qualified:
                    self._update(active_index, status="restored", message="; ".join(assessment.reasons))
                    continue
                if not assessment.accepted:
                    skipped = True
                    self._update(
                        active_index,
                        status="skipped",
                        message="; ".join(assessment.reasons),
                    )
                    continue
                assert assessment.crest_phase_deg is not None
                assert assessment.crest_energy_mev is not None
                self._update(active_index, status="applying")
                if self.stopping:
                    self._update(active_index, status="stopped")
                    self.status = "stopped"
                    break
                try:
                    executor.set_phase(assessment.crest_phase_deg)
                    executor.set_energy(assessment.crest_energy_mev)
                except Exception as exc:
                    restore_errors = self._restore_apply_failure(
                        executor, initial_phase, initial_energy
                    )
                    detail = str(exc)
                    if restore_errors:
                        detail += "; " + "; ".join(restore_errors)
                    self._update(
                        active_index,
                        status=("restore_failed" if restore_errors else "failed"),
                        error=detail,
                    )
                    raise RuntimeError(detail) from exc
                self.expected_phases[task.device.element_id] = (
                    assessment.crest_phase_deg
                )
                self.expected_energy = assessment.crest_energy_mev
                self._update(
                    active_index,
                    status="applied",
                    applied_phase_deg=assessment.crest_phase_deg,
                    applied_energy_mev=assessment.crest_energy_mev,
                )
            else:
                self.status = "completed_with_skips" if skipped else "completed"
        except Exception as exc:
            self.status = "failed"
            self.error = str(exc)
            if self.records and self.records[active_index]["status"] in {
                "pending",
                "scanning",
                "verifying",
                "applying",
            }:
                self.records[active_index].update(status="failed", error=self.error)
                self.callbacks.item(active_index, dict(self.records[active_index]))
        finally:
            self.active_executor = None
            for index, record in enumerate(self.records):
                if record["status"] == "pending":
                    record["status"] = "not_run"
                    self.callbacks.item(index, dict(record))
            try:
                self._save()
            except OSError as exc:
                self.status = "failed"
                self.error = f"{self.error} {exc}".strip()
            finally:
                lock.release()
        return RFPhaseBatchResult(
            self.status, str(self.directory), tuple(self.records), self.error
        )


class RFPhaseBatchThread(QThread):
    item = pyqtSignal(int, dict)
    point = pyqtSignal(dict)
    diagnostic = pyqtSignal(object, float, dict)
    scan_state = pyqtSignal(str)
    match_state = pyqtSignal(dict)
    scan_finished = pyqtSignal(dict)
    done = pyqtSignal(dict)

    def __init__(self, runner_factory):
        super().__init__()
        callbacks = RFPhaseBatchCallbacks(
            item=self.item.emit,
            point=self.point.emit,
            diagnostic=self.diagnostic.emit,
            scan_state=self.scan_state.emit,
            match_state=self.match_state.emit,
            scan_finished=self.scan_finished.emit,
        )
        self.runner = runner_factory(callbacks)

    def stop(self):
        self.runner.stop()

    def run(self):
        self.done.emit(asdict(self.runner.run()))


def _batch_status_text(status: str, verified: bool) -> str:
    if status == "applied" and verified:
        return "Applied (Verified)"
    return status.replace("_", " ").title()


class RFPhaseBatchHistoryDialog(QDialog):
    COLUMNS = ("LLRF", "Fitted Crest", "Applied", "Gain", "R²", "Status")
    curve_requested = pyqtSignal(object, str)

    def __init__(self, history: BatchHistory, parent=None):
        super().__init__(parent)
        self.setModal(True)
        self.setObjectName("batchHistoryDialog")
        self.setWindowTitle("Crest & Gain Run Summary")
        self.resize(900, 520)
        layout = QVBoxLayout(self)
        layout.setContentsMargins(14, 14, 14, 14)
        layout.setSpacing(9)

        identity = " / ".join(
            value for value in (history.machine_id, history.backend) if value
        ) or "Unknown source"
        detail = (
            f"Historical result · read-only\n{identity} · "
            f"{history.status.replace('_', ' ').title()} · "
            f"updated {history.updated_at or '—'}\n{history.path}"
        )
        if history.error:
            detail += f"\nError: {history.error}"
        summary = QLabel(detail, self)
        summary.setWordWrap(True)
        layout.addWidget(summary)

        table = QTableWidget(len(history.items), len(self.COLUMNS), self)
        table.setHorizontalHeaderLabels(self.COLUMNS)
        table.setEditTriggers(QAbstractItemView.NoEditTriggers)
        table.setSelectionBehavior(QAbstractItemView.SelectRows)
        table.setSelectionMode(QAbstractItemView.SingleSelection)
        table.setAlternatingRowColors(True)
        table.verticalHeader().hide()
        table.horizontalHeader().setSectionResizeMode(QHeaderView.ResizeToContents)
        table.horizontalHeader().setStretchLastSection(True)
        for row, item in enumerate(history.items):
            values = (
                item.display_name,
                self._number(item.crest_phase_deg, "°"),
                self._number(item.applied_phase_deg, "°"),
                self._number(item.energy_gain_mev, " MeV"),
                self._number(item.r_squared, precision=4),
                _batch_status_text(item.status, item.verified),
            )
            for column, value in enumerate(values):
                table.setItem(row, column, QTableWidgetItem(value))
            notes = list(item.reasons)
            if item.json_path is not None:
                notes.append(f"Scan JSON: {item.json_path}")
            if item.verification_json_path is not None:
                notes.append(f"Verification JSON: {item.verification_json_path}")
            if item.accepted is False and not item.reasons:
                notes.append("Fit was not accepted by batch quality checks.")
            tooltip = "\n".join(notes)
            for column in range(len(self.COLUMNS)):
                table.item(row, column).setToolTip(tooltip)
        layout.addWidget(table, 1)
        buttons = QDialogButtonBox(QDialogButtonBox.Close, self)
        view = buttons.addButton("View scan curve…", QDialogButtonBox.ActionRole)
        verify = buttons.addButton("View verification curve…", QDialogButtonBox.ActionRole)
        verify.setVisible(any(item.verification_json_path for item in history.items))

        def update_actions():
            row = table.currentRow()
            item = history.items[row] if row >= 0 else None
            view.setEnabled(item is not None and item.json_path is not None)
            verify.setEnabled(item is not None and item.verification_json_path is not None)

        def open_curve(verification=False):
            row = table.currentRow()
            if row >= 0:
                item = history.items[row]
                path = item.verification_json_path if verification else item.json_path
                if path is not None:
                    title = "Verification scan" if verification else "Phase scan"
                    self.curve_requested.emit(path, f"{item.display_name} · {title}")

        view.clicked.connect(lambda: open_curve())
        verify.clicked.connect(lambda: open_curve(verification=True))
        table.cellDoubleClicked.connect(lambda _row, _column: open_curve())
        table.currentCellChanged.connect(update_actions)
        if history.items:
            table.selectRow(next((i for i, item in enumerate(history.items) if item.json_path), 0))
        update_actions()
        buttons.rejected.connect(self.reject)
        layout.addWidget(buttons)

    @staticmethod
    def _number(value, suffix="", precision=2):
        if value is None:
            return "—"
        return f"{float(value):.{precision}f}{suffix}"


class CrestStationPanel(QFrame):
    COLUMNS = ("Use", "LLRF", "Crest (°)", "Gain (MeV)", "R²", "Applied (°)", "Status")

    def __init__(self, window, devices):
        super().__init__(window)
        self.window = window
        self.devices = devices
        self.rows = {device.element_id: row for row, device in enumerate(devices)}
        self.setObjectName("plotCard")
        layout = QVBoxLayout(self)
        heading = QHBoxLayout()
        self.summary = QLabel(self)
        self.summary.setWordWrap(True)
        heading.addWidget(self.summary, 1)
        self.all_button = QPushButton("All", self)
        self.clear_button = QPushButton("Clear", self)
        heading.addWidget(self.all_button)
        heading.addWidget(self.clear_button)
        layout.addLayout(heading)
        self.table = QTableWidget(len(devices), len(self.COLUMNS), self)
        self.table.setObjectName("crestStations")
        self.table.setShowGrid(False)
        header = self.table.horizontalHeader()
        header.setObjectName("crestHeader")
        header.setSectionResizeMode(QHeaderView.Interactive)
        self.table.setHorizontalHeaderLabels(self.COLUMNS)
        self.table.setEditTriggers(QAbstractItemView.NoEditTriggers)
        self.table.setSelectionBehavior(QAbstractItemView.SelectRows)
        self.table.setSelectionMode(QAbstractItemView.SingleSelection)
        self.table.setAlternatingRowColors(True)
        self.table.verticalHeader().hide()
        self.table.verticalHeader().setDefaultSectionSize(27)
        self.setMinimumWidth(525)
        self.selectors = []
        for row, device in enumerate(devices):
            selector = station_selector(self.table, row)
            selector.toggled.connect(self.refresh_controls)
            self.selectors.append(selector)
            station = QTableWidgetItem(device.display_name)
            if not device.apply_eligible:
                station.setToolTip("Scan and restore only")
            self.table.setItem(row, 1, station)
            for column in range(2, len(self.COLUMNS)):
                self.table.setItem(row, column, QTableWidgetItem("—"))
        layout.addWidget(self.table, 1)
        self.apply_qualified = QCheckBox("Apply qualified crests", self)
        can_apply = any(device.apply_eligible for device in devices)
        self.apply_qualified.setChecked(can_apply)
        self.apply_qualified.setVisible(can_apply)
        self.apply_qualified.toggled.connect(self.refresh_controls)
        self.extrapolate = None
        self.extension_limit = None
        extrapolation = window.batch_config.get("extrapolation")
        if extrapolation:
            options = QHBoxLayout()
            self.extrapolate = QCheckBox("Extrapolate and verify", self)
            self.extension_limit = QSpinBox(self)
            self.extension_limit.setRange(1, extrapolation["max_extension_deg"])
            self.extension_limit.setValue(self.extension_limit.maximum())
            self.extension_limit.setPrefix("Max. extension ")
            self.extension_limit.setSuffix("°")
            self.extrapolate.toggled.connect(self.refresh_controls)
            options.addWidget(self.extrapolate)
            options.addWidget(self.extension_limit)
            options.addStretch()
            layout.addLayout(options)
        self.all_button.clicked.connect(lambda: self.select_stations(self.rows))
        self.clear_button.clicked.connect(lambda: self.select_stations(()))
        for editor in (window.points, window.settle, window.low, window.high,
                       window.measurement_samples, window.measurement_interval, window.auto_tune_settle):
            editor.valueChanged.connect(self.refresh_controls)
        window.phase_mode.currentIndexChanged.connect(self.refresh_controls)

    def set_initial_column_widths(self):
        header = self.table.horizontalHeader()
        header.ensurePolished()
        for col, width in enumerate((34, 76, 65, 76, 52, 73, 74)):
            self.table.setColumnWidth(col, max(width, header.sectionSizeHint(col) + 4))
        header.setStretchLastSection(True)

    def selected_devices(self):
        return [device for device, box in zip(self.devices, self.selectors) if box.isChecked()]

    def select_stations(self, stations):
        if self.window.thread is not None:
            return
        for device, box in zip(self.devices, self.selectors):
            with QSignalBlocker(box):
                box.setChecked(device.element_id in stations)
        self.refresh_controls()

    def refresh_controls(self):
        selected = self.selected_devices()
        idle = self.window.thread is None
        allowed = bool(selected) and all(device.apply_eligible for device in selected)
        if selected and not allowed:
            self.apply_qualified.setChecked(False)
        self.apply_qualified.setEnabled(idle and allowed)
        excluded = [d.display_name for d in selected if not d.apply_eligible]
        self.apply_qualified.setToolTip(
            "Scan only: " + ", ".join(excluded) if excluded
            else "Apply each qualified crest phase and its coordinated energy before scanning the next station."
        )
        apply = allowed and self.apply_qualified.isChecked()
        if self.extrapolate is not None:
            self.extrapolate.setVisible(apply)
            self.extension_limit.setVisible(apply)
            self.extrapolate.setEnabled(idle and apply)
            self.extension_limit.setEnabled(idle and apply and self.extrapolate.isChecked())
        self.table.setEnabled(idle)
        self.all_button.setEnabled(idle and len(selected) < len(self.devices))
        self.clear_button.setEnabled(idle and bool(selected))
        self.window.start.setEnabled(idle and bool(selected) and not self.window._recovery_busy() and not self.window._amp_busy())
        if idle:
            w = self.window
            per_point = w.settle.value() + w.measurement_samples.value() * w.measurement_interval.value() + w.auto_tune_settle.value()
            per_station = w.points.value() * per_point
            if w.phase_mode.currentData() == "relative" and w.low.value() < 0 < w.high.value():
                per_station += w.settle.value() + 2 * w.auto_tune_settle.value()
            self.summary.setToolTip(f"Estimated scan time: {len(selected) * per_station / 60:.1f} min")
            action = "Apply qualified phase and energy" if apply else "Restore phase and energy after each scan"
            self.summary.setText(f"{len(selected)} selected · {action}")

    def start(self):
        selected = self.selected_devices()
        if not selected or self.window._amp_busy() or self.window._phase_busy():
            return
        apply = self.apply_qualified.isChecked()
        quality = CrestQualitySettings.from_mapping(self.window.batch_config.get("quality"))
        if apply and quality.min_points_used > self.window.points.value():
            QMessageBox.warning(self, "Crest & Gain", "Too few scan points for automatic crest application.")
            return
        if not self.window.preview_current_diagnostic(show_warning=True):
            return
        max_extension_deg = None
        if apply and self.extrapolate is not None and self.extrapolate.isChecked():
            max_extension_deg = self.extension_limit.value()
        if apply:
            names = ", ".join(device.element_id for device in selected)
            message = f"Scan {names} in machine order? Qualified phases and LINAC_ENERGY will be applied after each scan."
            if max_extension_deg is not None:
                message += f" Verification may extend each scan by up to {max_extension_deg}°."
            if QMessageBox.question(self, "Apply qualified crests", message, QMessageBox.Yes | QMessageBox.Cancel, QMessageBox.Cancel) != QMessageBox.Yes:
                return
        try:
            tasks = tuple(
                RFPhaseBatchTask(
                    device, self.window._build_batch_scan_request(device.target),
                )
                for device in selected
            )
        except Exception as exc:
            QMessageBox.warning(self, "Crest & Gain", str(exc))
            return
        directory = self.window.runtime_paths["runs_dir"] / (
            "crest_gain_"
            + datetime.now().strftime("%Y%m%d_%H%M%S")
            + "_"
            + uuid4().hex[:8]
        )

        def runner_factory(callbacks):
            return RFPhaseBatchRunner(
                context=self.window.context,
                devices=tuple(d for d in self.devices if d.apply_eligible) if apply else tuple(selected),
                apply_qualified=apply,
                tasks=tasks,
                quality=quality,
                directory=directory,
                callbacks=callbacks,
                max_extension_deg=max_extension_deg,
            )

        self.window.clear_station_results(selected)
        for device in selected:
            row = self.rows[device.element_id]
            for col in range(2, len(self.COLUMNS)):
                item = self.table.item(row, col)
                item.setText("Queued" if col == len(self.COLUMNS) - 1 else "—")
                item.setToolTip("")
        worker = RFPhaseBatchThread(runner_factory)
        self.window.thread = worker
        worker.item.connect(self._item)
        worker.point.connect(self.window._batch_point)
        worker.diagnostic.connect(self.window._update_diagnostics)
        worker.scan_state.connect(self.window._set_scan_status)
        worker.match_state.connect(self.window._match_state)
        worker.scan_finished.connect(self.window._batch_scan_finished)
        worker.finished.connect(worker.deleteLater)
        worker.done.connect(self._done)
        self.summary.setText(f"Preparing · {len(tasks)} selected")
        self.window._set_batch_running(True)
        worker.start()

    @staticmethod
    def _number(value, suffix="", precision=2):
        if value is None:
            return "—"
        try:
            number = float(value)
        except (TypeError, ValueError):
            return "—"
        return "—" if not math.isfinite(number) else f"{number:.{precision}f}{suffix}"

    def _item(self, task_index, record):
        name = record["element_id"]
        row = self.rows[name]
        quality = record.get("quality") or {}
        extrapolation = record.get("extrapolation") or {}
        status = str(record.get("status", "—"))
        values = (
            self._number(quality.get("crest_phase_deg")),
            self._number(quality.get("energy_gain_mev")),
            self._number(quality.get("r_squared"), precision=3),
            self._number(record.get("applied_phase_deg")),
            _batch_status_text(status, extrapolation.get("verified") is True),
        )
        notes = [
            f"Initial phase: {self._number(record.get('initial_phase_deg'), '°')}",
            f"Crest energy: {self._number(quality.get('crest_energy_mev'), ' MeV')}",
            record.get("message") or record.get("error") or "",
        ]
        for column, value in enumerate(values, 2):
            item = self.table.item(row, column)
            item.setText(value)
            item.setToolTip("\n".join(filter(None, notes)))
        if name == self.window.displayed_station and self.window.last_result:
            self.window.last_result["queue_record"] = record
            self.window._update_result_summary()
            self.window._show_restore_status(self.window.last_result)
        if status == "scanning":
            total = len(self.window.thread.runner.tasks)
            self.summary.setText(f"{name} · {task_index + 1}/{total}")
            self.table.selectRow(row)
            self.window._begin_batch_item(name)

    def show_reviewed_fit(self, name, fit):
        row = self.rows[name]
        fields = ("crest_phase_command_deg", "amplitude_mev", "r_squared")
        for column, field in enumerate(fields, 2):
            item = self.table.item(row, column)
            item.setText(self._number((fit or {}).get(field), precision=3 if field == "r_squared" else 2))
            item.setToolTip("Recalculated from the frames selected in Review data.")

    def _done(self, result):
        self.window.thread = None
        self.window._set_batch_running(False)
        status = str(result.get("status", "failed")).replace("_", " ").title()
        detail = result.get("error") or result.get("directory", "")
        self.summary.setText(f"{status} · {result['error']}" if result.get("error") else status)
        self.summary.setToolTip(detail)
        self.window._set_scan_status(status, detail)
