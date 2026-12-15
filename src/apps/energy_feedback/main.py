from __future__ import annotations

import math
import queue
import sys
import threading
import time
from bisect import bisect_left
from collections import defaultdict, deque
from dataclasses import replace
from datetime import datetime
from decimal import Decimal
from pathlib import Path
from typing import Any, Mapping

_REPO_BOOTSTRAP_ROOT = next(
    parent
    for parent in Path(__file__).resolve().parents
    if (parent / "repo_bootstrap.py").is_file()
)
if str(_REPO_BOOTSTRAP_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_BOOTSTRAP_ROOT))

from repo_bootstrap import ensure_repo_import_path

ensure_repo_import_path(__file__)

from matplotlib import dates as mdates
from matplotlib.backends.backend_qt5agg import FigureCanvasQTAgg as FigureCanvas
from matplotlib.figure import Figure
from matplotlib.ticker import AutoLocator, ScalarFormatter
from PyQt5.QtCore import Qt, QThread, QTimer, pyqtSignal
from PyQt5.QtWidgets import (
    QApplication,
    QComboBox,
    QDialog,
    QDialogButtonBox,
    QDoubleSpinBox,
    QFrame,
    QGridLayout,
    QGroupBox,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QMainWindow,
    QMessageBox,
    QPushButton,
    QSizePolicy,
    QSplitter,
    QToolButton,
    QVBoxLayout,
    QWidget,
)

from half_linac.src.apps.energy_feedback.bpm_dispersion import (
    FirFeedbackCoordinator,
    build_rf_hv_safety_checker,
    check_session_guards,
    closed_loop_values_from_recording,
    read_closed_loop_inputs,
    read_window_recording,
    rf_hv_aggregate,
    safety_audit_fields,
    shared_rf_phase_limit,
    shadow_calibration_issue,
    window_guard_details,
)
from half_linac.src.apps.energy_feedback.client import EpicsPVClient
from half_linac.src.apps.energy_feedback.cyclic import cyclic_delta
from half_linac.src.apps.energy_feedback.csv_logger import EnergyFeedbackCsvLogger
from half_linac.src.apps.energy_feedback.engine import (
    configure_control_group,
    derive_control_timing,
    evaluate_shadow,
    unavailable_decision,
)
from half_linac.src.apps.energy_feedback.models import (
    FeedbackDecision,
    PVReading,
    ShadowActuator,
    effective_actuator_limit,
)
from half_linac.src.apps.energy_feedback.profile_runtime import (
    WORKFLOW_NAME,
    activate_measurement_source,
    build_measurement_provider,
    configure_session_calibration,
    feedback_modes,
    load_runtime_config,
    select_feedback_mode,
)
from half_linac.src.apps.energy_feedback.safety import FeedbackSafetyStateMachine
from half_linac.src.apps.energy_feedback.writer import (
    apply_feedback_decision,
    apply_manual_targets,
)
from half_linac.src.shared.machine_profile import (
    AppContext,
    EnergyControlLock,
    MachineProfileError,
    RuntimeContextWidget,
    load_app_context,
    require_workflow_write_allowed,
)
from half_linac.src.shared.window_activation import install_qt_window_raise_handler


PLOT_RANGE_SECONDS = {
    "10 min": 10 * 60,
    "30 min": 30 * 60,
    "1 h": 60 * 60,
    "All": None,
}
MAX_RENDERED_PLOT_POINTS = 1600
ACTION_WINDOW_AUTO_EXPAND_FRACTION = 0.75


DARK_THEME = {
    "window": "#0f1519",
    "text": "#e6edf2",
    "summary": "#1b262d",
    "panel": "#172027",
    "section": "#11191f",
    "border": "#2a3943",
    "muted": "#8ea0ad",
    "metric": "#86e8f2",
    "success": "#45d0bc",
    "warning": "#e4b86f",
    "danger": "#ef8a7e",
    "info": "#8bc5ff",
    "button_hover": "#18242c",
    "mpl": {
        "figure": "#11181e",
        "axes": "#172027",
        "text": "#a8b8c3",
        "grid": "#2a3943",
        "spine": "#445764",
        "energy": "#6cb6ff",
        "target": "#e4b86f",
        "error": "#ef8a7e",
        "phase1": "#f5b971",
        "phase2": "#ff938a",
        "deadband": "#45d0bc",
        "action_window": "#e4b86f",
        "event_applied": "#8bc5ff",
        "event_hold": "#ef8a7e",
        "event_recovered": "#45d0bc",
        "legend": "#1a252c",
    },
}


LIGHT_THEME = {
    "window": "#f2ede5",
    "text": "#2c3942",
    "summary": "#fcf9f3",
    "panel": "#fffdf9",
    "section": "#f8f3eb",
    "border": "#ddd4c8",
    "muted": "#7c7368",
    "metric": "#1f73c9",
    "success": "#166534",
    "warning": "#a65b00",
    "danger": "#b91c1c",
    "info": "#1d4ed8",
    "button_hover": "#efe6d9",
    "mpl": {
        "figure": "#f6f1e8",
        "axes": "#fffdf8",
        "text": "#52636d",
        "grid": "#ddd4c7",
        "spine": "#b5aa9a",
        "energy": "#2f7dc5",
        "target": "#a97118",
        "error": "#b84c5f",
        "phase1": "#ca6c2a",
        "phase2": "#b84c5f",
        "deadband": "#166534",
        "action_window": "#a65b00",
        "event_applied": "#1d4ed8",
        "event_hold": "#b91c1c",
        "event_recovered": "#166534",
        "legend": "#f5efe5",
    },
}


class GuardedDoubleSpinBox(QDoubleSpinBox):
    """Editable numeric field without accidental step-button or wheel changes."""

    def __init__(self, *args: Any, **kwargs: Any) -> None:
        super().__init__(*args, **kwargs)
        self.setButtonSymbols(QDoubleSpinBox.NoButtons)

    def wheelEvent(self, event: Any) -> None:  # noqa: N802 - Qt override
        event.ignore()


class AcquisitionThread(QThread):
    sample_ready = pyqtSignal(object, object, object, object)
    provider_ready = pyqtSignal(object)
    startup_failed = pyqtSignal(str)
    feedback_state = pyqtSignal(bool, str)
    protection_updated = pyqtSignal(float, str, str)
    manual_result = pyqtSignal(object)
    reference_captured = pyqtSignal(object, str)

    def __init__(self, context: AppContext, config: Mapping[str, Any]) -> None:
        super().__init__()
        self.context = context
        self.config = config
        self._stop_event = threading.Event()
        self._feedback_event = threading.Event()
        self._feedback_stop_requested = threading.Event()
        self._capture_reference_event = threading.Event()
        self._settings_lock = threading.Lock()
        self._manual_requests: queue.Queue[dict[str, float]] = queue.Queue()

        groups = tuple(config["control_groups"])
        group = groups[0] if groups else None
        ratio_config = config.get("operator_controls", {}).get(
            "actuator_ratio", {}
        )
        ratio_actuator_id = (
            str(ratio_config.get("actuator", group.actuators[-1].id))
            if group is not None
            else ""
        )
        ratio_actuator = (
            next(
                actuator
                for actuator in group.actuators
                if actuator.id == ratio_actuator_id
            )
            if group is not None
            else None
        )
        self._settings: dict[str, float | None] = {
            "target_mev": None,
            "kp": float(config.get("controller", {}).get("kp", 0.0)),
            "loop_gain": group.loop_gain if group is not None else 0.1,
            "ratio": abs(ratio_actuator.coefficient) if ratio_actuator else 1.0,
            "max_knob_step": group.max_knob_step if group is not None else 0.3,
            "action_window_mev": (
                group.action_window_mev if group is not None else 5.0
            ),
            "max_session_delta": (
                min(actuator.max_session_delta for actuator in group.actuators)
                if group is not None
                else 3.0
            ),
        }
        source = config["measurement_sources"][config["measurement_source_id"]]
        phase_limit = shared_rf_phase_limit(source)
        if phase_limit is not None:
            self._settings["rf_phase_limit_deg"] = phase_limit

    def stop(self) -> None:
        self._feedback_event.clear()
        self._stop_event.set()

    def set_feedback_enabled(self, enabled: bool) -> None:
        with self._settings_lock:
            if enabled:
                self._feedback_event.set()
            else:
                self._feedback_event.clear()
                self._feedback_stop_requested.set()

    def set_control_parameters(self, parameters: Mapping[str, float]) -> None:
        with self._settings_lock:
            if self._feedback_event.is_set():
                return
            updates = {
                key: float(value) for key, value in parameters.items()
                if key in self._settings
            }
            for key, value in updates.items():
                if not math.isfinite(value):
                    raise ValueError(f"{key} must be finite")
                if key == "rf_phase_limit_deg" and not 0 < value < 180:
                    raise ValueError("RF phase drift limit must be between 0° and 180°")
            self._settings.update(updates)

    def request_capture_reference(self) -> None:
        self._capture_reference_event.set()

    def request_manual_targets(self, targets: Mapping[str, float]) -> None:
        self._manual_requests.put({key: float(value) for key, value in targets.items()})

    def _settings_snapshot(self) -> tuple[bool, dict[str, float]]:
        with self._settings_lock:
            return self._feedback_event.is_set(), {
                key: float(value)
                for key, value in self._settings.items()
                if value is not None
            }

    def _configured_group(self, settings: Mapping[str, float]):
        groups = tuple(self.config["control_groups"])
        if not groups:
            return None
        group = groups[0]
        ratio = self.config.get("operator_controls", {}).get(
            "actuator_ratio",
            {"actuator": group.actuators[-1].id, "sign": -1},
        )
        return configure_control_group(
            group,
            loop_gain=settings["loop_gain"],
            ratio_actuator_id=str(ratio["actuator"]),
            ratio=settings["ratio"],
            ratio_sign=float(ratio["sign"]),
            max_knob_step=settings["max_knob_step"],
            action_window_mev=settings["action_window_mev"],
            max_session_delta=settings["max_session_delta"],
        )

    def run(self) -> None:
        try:
            writable_keys = tuple(
                actuator.setpoint_key
                for group in self.config["control_groups"]
                for actuator in group.actuators
            )
            source = self.config["measurement_sources"][
                self.config["measurement_source_id"]
            ]
            active_keys = set(source["signal_keys"])
            active_keys.update(source.get("closed_loop_keys", ()))
            active_keys.update(source.get("recording_keys", ()))
            for group in self.config["control_groups"]:
                for actuator in group.actuators:
                    active_keys.add(actuator.readback_key)
                    active_keys.add(actuator.setpoint_key)
            client = EpicsPVClient(
                {
                    key: pv_name
                    for key, pv_name in self.config["pvs"].items()
                    if key in active_keys
                },
                connection_timeout_s=float(
                    self.config["runtime"]["connection_timeout_s"]
                ),
                writable_keys=writable_keys if self.config["write_enabled"] else (),
            )
            provider = build_measurement_provider(
                self.config, client, context=self.context
            )
            self.provider_ready.emit(
                dict(getattr(provider, "runtime_metadata", {}))
            )
        except Exception as exc:  # noqa: BLE001
            self.startup_failed.emit(str(exc))
            return

        sample_period = float(self.config["runtime"]["sample_period_s"])
        stale_timeout = float(self.config["runtime"]["stale_timeout_s"])
        check_source_timestamps = self.config["measurement_kind"] != "bpm_dispersion"
        verification = self.config["write_verification"]
        accumulate_full_steps = self.config.get("controller", {}).get("accumulate_full_steps", False)
        groups = tuple(self.config["control_groups"])
        group_template = groups[0] if groups else None
        readback_key_map = (
            self.config["group_readback_keys"][group_template.id]
            if group_template is not None
            else {}
        )
        command_key_map = {
            actuator.id: (
                actuator.setpoint_key
                if actuator.command_basis == "setpoint"
                else actuator.readback_key
            )
            for actuator in (group_template.actuators if group_template else ())
        }
        setpoint_ids = {
            actuator.id for actuator in (group_template.actuators if group_template else ())
            if actuator.command_basis == "setpoint"
        }
        fir = None
        rf_hv_checker = None
        control_timing = None
        timing_parameters: dict[str, float] = {}
        safety_reference_parameters: dict[str, float] = {}
        try:
            if self.config["measurement_kind"] == "bpm_dispersion":
                controller = self.config["controller"]
                control_timing = derive_control_timing(
                    sample_period,
                    float(controller["control_period_s"]),
                )
                fir = FirFeedbackCoordinator(
                    source,
                    window_samples=control_timing.window_samples,
                    kp=float(controller.get("kp", 0.0)),
                    ki=float(controller.get("ki", 0.1)),
                    period_s=control_timing.effective_control_period_s,
                    aggregation=str(controller["window_aggregation"]),
                )
                timing_parameters = {
                    "sample_period_s": control_timing.sample_period_s,
                    "control_period_s": control_timing.effective_control_period_s,
                    "control_window_samples": float(control_timing.window_samples),
                }
        except Exception as exc:  # noqa: BLE001
            self.startup_failed.emit(str(exc))
            return

        origins: dict[str, float] = {}
        last_action_token: object | None = None
        feedback_active = False
        control_lock: EnergyControlLock | None = None

        def disarm(message: str) -> None:
            nonlocal feedback_active, control_lock
            with self._settings_lock:
                self._feedback_event.clear()
                self._feedback_stop_requested.clear()
            feedback_active = False
            origins.clear()
            if fir is not None:
                fir.reset_controller()
            if control_lock is not None:
                control_lock.release()
                control_lock = None
            self.feedback_state.emit(False, message)

        next_sample_at = time.monotonic()

        def wait_for_next_sample() -> None:
            nonlocal next_sample_at
            next_sample_at += sample_period
            now = time.monotonic()
            if next_sample_at <= now:
                missed = math.floor((now - next_sample_at) / sample_period) + 1
                next_sample_at += missed * sample_period
            self._stop_event.wait(max(0.0, next_sample_at - now))

        try:
            while not self._stop_event.is_set():
                if self._feedback_stop_requested.is_set():
                    disarm("Feedback stopped")
                requested_at_start, settings = self._settings_snapshot()
                group = self._configured_group(settings)
                measurement = provider.sample()
                fir_result = None
                window_safety_aggregate: dict[str, float] = {}
                window_safety_issue = ""
                if fir is not None:
                    phase_limit = settings.get("rf_phase_limit_deg")
                    if rf_hv_checker is not None and phase_limit is not None and any(
                        limit != phase_limit for limit in rf_hv_checker.cfg.phase_limit_deg.values()
                    ):
                        rf_hv_checker.cfg = replace(
                            rf_hv_checker.cfg,
                            phase_limit_deg=dict.fromkeys(rf_hv_checker.channel_ids, phase_limit),
                        )
                    assert control_timing is not None
                    fir.configure_controller(
                        kp=float(settings.get("kp", self.config["controller"].get("kp", 0.0))),
                        ki=float(settings.get("loop_gain", self.config["controller"].get("ki", 0.1))),
                        period_s=control_timing.effective_control_period_s,
                    )
                    fir_result = fir.accept(measurement)
                    if fir_result is not None:
                        measurement = fir_result.measurement
                    if self._capture_reference_event.is_set():
                        self._capture_reference_event.clear()
                        fir.reference = None
                        rf_hv_checker = None
                        safety_reference_parameters.clear()
                        try:
                            if fir.latest_window is None:
                                raise ValueError("wait for a complete BPM control window")
                            guard_values, guard_read_issue = read_closed_loop_inputs(
                                client,
                                source,
                                measurement.sampled_at,
                            )
                            if guard_read_issue:
                                raise ValueError(guard_read_issue)
                            guard_issue = check_session_guards(
                                guard_values,
                                source["calibration"],
                            )
                            if guard_issue:
                                raise ValueError(guard_issue)
                            aggregate = rf_hv_aggregate(guard_values, source)
                            captured_checker = build_rf_hv_safety_checker(
                                source,
                                aggregate,
                                phase_limit_deg=phase_limit,
                            )
                            captured_safety = captured_checker.check_aggregate(
                                aggregate
                            )
                            if not captured_safety.ok:
                                raise ValueError(captured_safety.reason)
                            reference = fir.capture_latest()
                        except Exception as exc:  # noqa: BLE001
                            self.reference_captured.emit(None, str(exc))
                        else:
                            rf_hv_checker = captured_checker
                            safety_reference_parameters = {
                                "safety_reference.hv_kv": rf_hv_checker.ref.hv_kv,
                                **{
                                    f"safety_reference.rf.{channel_id}.phase_deg": value
                                    for channel_id, value in (
                                        rf_hv_checker.ref.channel_phases.items()
                                    )
                                },
                            }
                            with self._settings_lock:
                                self._settings["target_mev"] = reference.target_q_mm
                            self.reference_captured.emit(
                                reference,
                                "Current energy and RF/HV safety reference captured",
                            )
                    if fir.reference is not None and measurement.observable is not None:
                        target_q = fir.reference.target_q_mm
                        q_value = measurement.control_value
                        measurement = replace(
                            measurement,
                            diagnostics={
                                **dict(measurement.diagnostics),
                                "q_target_mm": target_q,
                            },
                            observable=replace(
                                measurement.observable,
                                target=target_q,
                                error=q_value - target_q if q_value is not None else None,
                            ),
                        )
                    if fir_result is not None:
                        (
                            recording_values,
                            recording_timestamps,
                            recording_errors,
                        ) = read_window_recording(client, source)
                        guard_values, guard_read_issue = (
                            closed_loop_values_from_recording(
                                source,
                                recording_values,
                                recording_errors,
                            )
                        )
                        (
                            safety_diagnostics,
                            safety_errors,
                            window_safety_aggregate,
                            window_safety_issue,
                        ) = safety_audit_fields(
                            source,
                            guard_values,
                            guard_read_issue,
                            rf_hv_checker,
                            phase_limit_deg=phase_limit,
                        )
                        if window_safety_issue and not guard_read_issue:
                            window_safety_issue = (
                                window_guard_details(safety_diagnostics | recording_values, source)
                                or window_safety_issue
                            )
                        measurement = replace(
                            measurement,
                            diagnostics={
                                **dict(measurement.diagnostics),
                                **recording_values,
                                **safety_diagnostics,
                            },
                            diagnostic_source_timestamps={
                                **dict(measurement.diagnostic_source_timestamps),
                                **recording_timestamps,
                            },
                            diagnostic_errors={
                                **dict(measurement.diagnostic_errors),
                                **recording_errors,
                                **safety_errors,
                            },
                        )
                else:
                    target_override = settings.get("target_mev")
                    if (
                        target_override is None
                        and measurement.quality.valid
                        and measurement.energy_mev is not None
                        and math.isfinite(measurement.energy_mev)
                    ):
                        initial_target = (
                            measurement.target_mev
                            if measurement.target_mev is not None
                            and math.isfinite(measurement.target_mev)
                            else measurement.energy_mev
                        )
                        with self._settings_lock:
                            if self._settings["target_mev"] is None:
                                self._settings["target_mev"] = float(initial_target)
                            target_override = self._settings["target_mev"]
                        settings = dict(settings)
                        settings["target_mev"] = target_override
                    if (
                        target_override is not None
                        and measurement.energy_mev is not None
                        and measurement.quality.valid
                    ):
                        measurement = replace(
                            measurement,
                            target_source_timestamp=None,
                            target_mev=target_override,
                            error_mev=measurement.energy_mev - target_override,
                        )

                if group is None:
                    decision = replace(
                        unavailable_decision(),
                        error_mev=measurement.control_error,
                        control_parameters={
                            **settings,
                            **timing_parameters,
                            **safety_reference_parameters,
                        },
                    )
                    self.sample_ready.emit(measurement, decision, {}, {})
                    wait_for_next_sample()
                    continue

                readbacks: dict[str, PVReading] = {}
                command_readings: dict[str, PVReading] = {}
                proposal = None
                try:
                    read_keys = set(readback_key_map.values()) | set(command_key_map.values())
                    raw = client.read_many(read_keys)
                    readbacks = {
                        actuator_id: raw[key]
                        for actuator_id, key in readback_key_map.items()
                    }
                    command_readings = {
                        actuator_id: raw[key]
                        for actuator_id, key in command_key_map.items()
                    }
                except Exception as exc:  # noqa: BLE001
                    decision = FeedbackDecision(
                        "HOLD",
                        f"actuator read failure: {exc}",
                        measurement.control_error,
                        control_parameters={
                            **settings,
                            **timing_parameters,
                            **safety_reference_parameters,
                        },
                    )
                else:
                    requested = requested_at_start and self._feedback_event.is_set()
                    if self._feedback_stop_requested.is_set():
                        disarm("Feedback stopped")
                    elif requested and not feedback_active:
                        try:
                            if not self.config.get("feedback_ready", True):
                                raise MachineProfileError(self.config["feedback_block_reason"])
                            if fir is not None and fir.reference is None:
                                raise MachineProfileError("Set Current as Target before starting feedback")
                            if fir is not None and rf_hv_checker is None:
                                raise MachineProfileError(
                                    "Set Current as Target to capture the RF/HV safety reference"
                                )
                            require_workflow_write_allowed(
                                self.context, WORKFLOW_NAME, "Energy feedback"
                            )
                            control_lock = EnergyControlLock.for_machine(
                                self.config["machine_id"],
                                {"app": WORKFLOW_NAME, "operation": "closed_loop_feedback"},
                            )
                            control_lock.acquire()
                        except Exception as exc:  # noqa: BLE001
                            disarm(str(exc))
                        else:
                            feedback_active = True
                            origins.clear()
                            last_action_token = None
                            if fir is not None:
                                fir.reset_controller()
                            self.feedback_state.emit(True, "Feedback enabled")
                    elif not requested and feedback_active:
                        disarm("Feedback stopped")

                    check_protection = fir is not None and feedback_active and (
                        fir_result is not None or not measurement.quality.valid
                    )

                    if feedback_active:
                        for actuator_id, reading in command_readings.items():
                            if (
                                actuator_id not in origins
                                and reading.connected
                                and reading.value is not None
                                and math.isfinite(reading.value)
                            ):
                                origins[actuator_id] = float(reading.value)

                    if fir is not None:
                        if not measurement.quality.valid:
                            decision = FeedbackDecision(
                                "HOLD", measurement.quality.reason, measurement.control_error
                            )
                        elif fir_result is None:
                            decision = FeedbackDecision(
                                "HOLD",
                                f"collecting BPM window ({fir.window.pending}/{fir.window.size})",
                                measurement.control_error,
                            )
                        elif fir.reference is None:
                            decision = FeedbackDecision(
                                "HOLD", "Set Current as Target to capture the BPM reference", None
                            )
                        else:
                            calibration_problem = shadow_calibration_issue(
                                source["calibration"]
                            )
                            if calibration_problem:
                                decision = FeedbackDecision(
                                    "HOLD",
                                    calibration_problem,
                                    measurement.control_error,
                                )
                            else:
                                aggregate = (
                                    window_safety_aggregate
                                    if feedback_active
                                    else {}
                                )
                                safety_issue = (
                                    window_safety_issue
                                    if feedback_active
                                    else ""
                                )
                                if safety_issue:
                                    decision = FeedbackDecision(
                                        "HOLD",
                                        safety_issue,
                                        measurement.control_error,
                                    )
                                else:
                                    proposal = fir.proposal(measurement)
                                    parameters = {
                                        **settings,
                                        **timing_parameters,
                                        **safety_reference_parameters,
                                        "kp": fir.controller.kp,
                                        "ki": fir.controller.ki,
                                        "p_component": proposal.p_component,
                                        "i_component": proposal.i_component,
                                        "quantization_residual": proposal.residual_component,
                                    }
                                    decision = evaluate_shadow(
                                        measurement,
                                        group,
                                        command_readings,
                                        session_origins=origins if feedback_active else None,
                                        stale_timeout_s=stale_timeout,
                                        requested_knob_delta=proposal.knob_delta,
                                        control_parameters=parameters,
                                        check_source_timestamps=check_source_timestamps,
                                        accumulate_full_steps=accumulate_full_steps,
                                    )
                                    if (
                                        feedback_active
                                        and decision.has_valid_suggestion
                                    ):
                                        assert rf_hv_checker is not None
                                        hv_result = rf_hv_checker.check_aggregate(
                                            aggregate,
                                            decision.commands[0].proposed * source.get("hv_scale_to_kv", 1.0),
                                        )
                                        if not hv_result.ok:
                                            decision = replace(
                                                decision,
                                                state="HOLD",
                                                reason=hv_result.reason,
                                                commands=(),
                                            )
                    else:
                        try:
                            decision = evaluate_shadow(
                                measurement,
                                group,
                                command_readings,
                                session_origins=origins if feedback_active else None,
                                stale_timeout_s=stale_timeout,
                                check_source_timestamps=check_source_timestamps,
                            )
                        except Exception as exc:  # noqa: BLE001
                            decision = FeedbackDecision(
                                "HOLD",
                                f"feedback evaluation failure: {exc}",
                                measurement.control_error,
                            )
                    if not decision.control_parameters:
                        decision = replace(
                            decision,
                            control_parameters={
                                **settings,
                                **timing_parameters,
                                **safety_reference_parameters,
                            },
                        )

                    if feedback_active and not self._feedback_event.is_set():
                        disarm("Feedback stopped")
                        check_protection = False
                    elif feedback_active and decision.state == "HOLD" and any(
                        token in decision.reason.lower()
                        for token in (
                            "operating or machine limit",
                            "session limit",
                        )
                    ):
                        disarm(f"Feedback stopped after hard limit: {decision.reason}")
                    elif feedback_active and decision.has_valid_suggestion:
                        token = self._action_token(measurement)
                        if token is None:
                            decision = replace(
                                decision,
                                state="HOLD",
                                reason="measurement event token unavailable",
                                commands=(),
                            )
                        elif token == last_action_token:
                            decision = replace(
                                decision,
                                state="HOLD",
                                reason="waiting for a new measurement window",
                                commands=(),
                            )
                        else:
                            last_action_token = token
                            decision = apply_feedback_decision(
                                client,
                                group,
                                decision,
                                timeout_s=float(verification["timeout_s"]),
                                poll_interval_s=float(verification["poll_interval_s"]),
                                verify_readback=bool(
                                    verification.get("verify_readback", True)
                                ),
                            )
                            if (
                                decision.command_accepted
                                and fir is not None
                                and proposal is not None
                            ):
                                command = decision.commands[0]
                                actuator = group.actuators[0]
                                if accumulate_full_steps:
                                    # Carry quantization residual, not the part clipped by the step limit.
                                    proposal = replace(
                                        proposal, knob_delta=decision.control_parameters["limited_knob_delta"]
                                    )
                                    if command.delta == 0:
                                        decision = replace(decision, reason="Accumulating to one command increment")
                                fir.commit(
                                    proposal,
                                    applied_knob_delta=(
                                        command.delta / actuator.coefficient
                                    ),
                                )
                                decision = replace(
                                    decision,
                                    control_parameters={
                                        **dict(decision.control_parameters),
                                        "quantization_residual": fir.controller.residual,
                                    },
                                )
                            if (
                                decision.state == "HOLD"
                                and decision.write_detail
                                and not decision.write_verified
                            ):
                                disarm(
                                    "Feedback stopped after write/active-readback failure: "
                                    + decision.write_detail
                                )
                    elif (
                        not feedback_active
                        and decision.has_valid_suggestion
                        and fir is not None
                        and proposal is not None
                    ):
                        fir.commit(proposal)

                    if check_protection:
                        if accumulate_full_steps and fir is not None and decision.state in {"IDLE", "HOLD"}:
                            fir.reset_controller()
                        self._publish_protection(measurement.sampled_at, decision, feedback_active)

                    if not feedback_active:
                        manual_decision = self._process_manual_request(
                            client, group, command_readings, verification
                        )
                        if manual_decision is not None:
                            decision = replace(
                                manual_decision,
                                error_mev=measurement.control_error,
                                control_parameters={
                                    **settings,
                                    **timing_parameters,
                                    **safety_reference_parameters,
                                },
                            )

                setpoints = {key: item for key, item in command_readings.items() if key in setpoint_ids}
                self.sample_ready.emit(measurement, decision, readbacks, setpoints)
                wait_for_next_sample()
        finally:
            if control_lock is not None:
                control_lock.release()


    def _publish_protection(
        self, sampled_at: float, decision: FeedbackDecision, feedback_active: bool
    ) -> None:
        if decision.state == "HOLD":
            detail = decision.write_detail or decision.reason
            self.protection_updated.emit(sampled_at, "HOLD" if feedback_active else "STOPPED", detail)
            return
        raw = decision.control_parameters.get("raw_knob_delta")
        limited = decision.control_parameters.get("limited_knob_delta")
        if decision.command_accepted and raw is not None and limited is not None and raw != limited:
            unit = self.config["control_groups"][0].actuators[0].unit
            detail = f"HV step {raw:+.4g} {unit} → {limited:+.4g} {unit} (limit ±{abs(limited):g} {unit})"
            self.protection_updated.emit(sampled_at, "LIMITED", detail)
        else:
            self.protection_updated.emit(sampled_at, "OK", "")

    def _action_token(self, measurement) -> object | None:
        if self.config["require_marker_for_write"]:
            if (
                measurement.marker_value is None
                or measurement.marker_source_timestamp is None
            ):
                return None
            return (measurement.marker_value, measurement.marker_source_timestamp)
        return measurement.sample_token or measurement.source_timestamp

    def _process_manual_request(
        self,
        client,
        group,
        readbacks: Mapping[str, PVReading],
        verification: Mapping[str, Any],
    ) -> FeedbackDecision | None:
        try:
            targets = self._manual_requests.get_nowait()
        except queue.Empty:
            return None
        control_lock = EnergyControlLock.for_machine(
            self.config["machine_id"],
            {"app": WORKFLOW_NAME, "operation": "manual_phase_write"},
        )
        try:
            require_workflow_write_allowed(
                self.context,
                WORKFLOW_NAME,
                "Manual phase write",
            )
            control_lock.acquire()
            result = apply_manual_targets(
                client,
                group,
                readbacks,
                targets,
                timeout_s=float(verification["timeout_s"]),
                poll_interval_s=float(verification["poll_interval_s"]),
                verify_readback=bool(
                    verification.get("verify_readback", True)
                ),
            )
        except Exception as exc:  # noqa: BLE001
            result = FeedbackDecision("HOLD", f"manual phase write failed: {exc}", None)
        finally:
            control_lock.release()
        self.manual_result.emit(result)
        return result


class EnergyFeedbackWindow(QMainWindow):
    def __init__(self, context: AppContext, *, auto_start: bool = True) -> None:
        super().__init__()
        self._base_context = context
        workflow = context.profile.workflows[WORKFLOW_NAME]
        self._mode_id = workflow.get("default_feedback_mode", "default")
        selected = select_feedback_mode(context, self._mode_id)
        self._initialize(selected, load_runtime_config(selected), auto_start=auto_start)

    def _initialize(
        self, context: AppContext, config: dict[str, Any], *, auto_start: bool = False
    ) -> None:
        self.context = context
        self.config = config
        self.observable_label = str(self.config["observable"]["label"])
        self.observable_unit = str(self.config["observable"]["unit"])
        self._reference_capture_required = bool(
            self.config.get("controller", {}).get("require_reference_capture", False)
        )
        self.safety = FeedbackSafetyStateMachine(
            has_control_group=bool(self.config["control_groups"]),
            write_enabled=bool(self.config["write_enabled"]),
        )
        self.worker: AcquisitionThread | None = None
        self.logger: EnergyFeedbackCsvLogger | None = None
        self._last_plot_at = 0.0
        self._history_limit = int(self.config["runtime"]["max_history_points"])
        self._history: dict[str, deque[float]] = defaultdict(
            lambda: deque(maxlen=self._history_limit)
        )
        self._latest_measurement = None
        self._latest_readbacks: dict[str, PVReading] = {}
        self._latest_setpoints: dict[str, PVReading] = {}
        self._initial_phases: dict[str, float] = {}
        self._initial_targets: dict[str, float] = {}
        self._target_initialized = False
        self._feedback_active = False
        self._manual_write_pending = False
        self._protection_status = "OK"
        self._protection_since = 0.0
        self._plot_enabled = True
        self._last_plot_state: str | None = None
        self._status_items: dict[str, tuple[QFrame, QLabel]] = {}
        self._phase_controls: dict[str, tuple[QLabel, QLabel | QDoubleSpinBox, QPushButton]] = {}
        self.current_theme = "dark"

        self.setWindowTitle("Energy Stabilizer")
        self.resize(1500, 880)
        self._build_ui()
        self._apply_initial_state()
        calibration_pending = (
            config["workflow"].get("allow_session_calibration") is True
            and not config["feedback_ready"]
        )
        if auto_start and not calibration_pending:
            QTimer.singleShot(0, self.start_acquisition)

    def _on_feedback_mode_changed(self, index: int) -> None:
        mode_id = str(self.feedback_mode_combo.itemData(index))
        if mode_id == self._mode_id:
            return
        if self.worker is not None or self._manual_write_pending or self._feedback_active:
            self.feedback_mode_combo.blockSignals(True)
            self.feedback_mode_combo.setCurrentIndex(self.feedback_mode_combo.findData(self._mode_id))
            self.feedback_mode_combo.blockSignals(False)
            return
        try:
            context = select_feedback_mode(self._base_context, mode_id)
            config = load_runtime_config(context)
        except Exception as exc:  # noqa: BLE001
            self.feedback_mode_combo.blockSignals(True)
            self.feedback_mode_combo.setCurrentIndex(self.feedback_mode_combo.findData(self._mode_id))
            self.feedback_mode_combo.blockSignals(False)
            self.event_value.setText(f"Feedback mode unavailable: {exc}")
            return
        geometry, theme = self.saveGeometry(), self.current_theme
        self.feedback_settings_dialog.close()
        self.feedback_settings_dialog.deleteLater()
        self.canvas._draw_pending = False
        old = self.takeCentralWidget()
        if old is not None:
            old.deleteLater()
        self._mode_id = mode_id
        self._initialize(context, config)
        self.restoreGeometry(geometry)
        self.current_theme = theme
        self._apply_theme()

    def _build_ui(self) -> None:
        root = QWidget()
        root.setObjectName("centralRoot")
        outer = QVBoxLayout(root)
        outer.setContentsMargins(10, 10, 10, 10)
        outer.setSpacing(10)

        summary = QFrame(root)
        summary.setObjectName("summaryPanel")
        summary_layout = QVBoxLayout(summary)
        summary_layout.setContentsMargins(14, 10, 14, 10)
        summary_layout.setSpacing(7)
        header = QHBoxLayout()
        header.setContentsMargins(0, 0, 0, 0)
        header.setSpacing(12)
        title = QLabel("Energy Stabilizer")
        title.setObjectName("summaryTitle")
        header.addWidget(title)
        header.addStretch(1)
        self.feedback_mode_combo = QComboBox()
        modes = feedback_modes(self._base_context)
        for mode_id, label in modes.items():
            self.feedback_mode_combo.addItem(label, mode_id)
        self.feedback_mode_combo.setCurrentIndex(self.feedback_mode_combo.findData(self._mode_id))
        self.feedback_mode_combo.setVisible(len(modes) > 1)
        self.feedback_mode_combo.setToolTip("Stop acquisition before switching the complete feedback measurement and actuator")
        self.feedback_mode_combo.currentIndexChanged.connect(self._on_feedback_mode_changed)
        header.addWidget(self.feedback_mode_combo)
        header.addWidget(
            RuntimeContextWidget(
                machine_id=self.context.profile.machine.id,
                machine_display_name=self.config["machine_display_name"],
                control_backend=self.config["backend"],
                parent=summary,
            )
        )
        self.theme_toggle_button = QToolButton()
        self.theme_toggle_button.setObjectName("themeToggleButton")
        self.theme_toggle_button.setFixedSize(32, 32)
        self.theme_toggle_button.clicked.connect(self._toggle_theme)
        header.addWidget(self.theme_toggle_button)
        summary_layout.addLayout(header)

        status_strip = QFrame()
        status_strip.setObjectName("statusStrip")
        status_layout = QHBoxLayout(status_strip)
        status_layout.setContentsMargins(0, 4, 0, 4)
        status_layout.setSpacing(0)
        self.data_status_value = self._add_status_item(
            status_layout, "data", "DATA", "Not checked"
        )
        self.loop_status_value = self._add_status_item(
            status_layout, "loop", "LOOP", "OFF"
        )
        self.phase_summary_value = self._add_status_item(
            status_layout, "phase", "CONTROL", "Not checked"
        )
        self.last_action_value = self._add_status_item(
            status_layout, "action", "LAST ACTION", "Ready"
        )
        self.write_value = self._add_status_item(
            status_layout,
            "access",
            "ACCESS",
            "WRITE ENABLED" if self.config["write_enabled"] else "READ ONLY",
        )
        status_layout.addStretch(1)
        summary_layout.addWidget(status_strip)
        outer.addWidget(summary)

        body = QFrame()
        body_layout = QHBoxLayout(body)
        body_layout.setContentsMargins(0, 0, 0, 0)
        body_layout.setSpacing(0)

        left_column = QWidget()
        left_layout = QVBoxLayout(left_column)
        left_layout.setContentsMargins(0, 0, 0, 0)
        left_layout.setSpacing(10)
        plot_group = QGroupBox("Figure")
        plot_group.setProperty("themeCard", True)
        plot_group.setMinimumHeight(480)
        plot_layout = QVBoxLayout(plot_group)
        plot_layout.setContentsMargins(10, 32, 10, 10)
        self.figure = Figure(figsize=(9, 5), tight_layout=True)
        self.canvas = FigureCanvas(self.figure)
        self.energy_axis = None
        self.error_axis = None
        self.bpm_axis = None
        self.actuator_axis = None
        self._rebuild_plot_axes("Feedback")
        plot_layout.addWidget(self.canvas, 1)
        left_layout.addWidget(plot_group, 1)

        metrics_row = QHBoxLayout()
        metrics_row.setSpacing(10)
        energy_group = QGroupBox(f"{self.observable_label} Tracking")
        energy_group.setProperty("themeCard", True)
        energy_layout = QHBoxLayout(energy_group)
        energy_layout.setContentsMargins(10, 30, 10, 8)
        self.energy_metric = self._metric_field(
            energy_layout, "Measured", f"— {self.observable_unit}"
        )
        self.target_metric = self._metric_field(energy_layout, "Target", f"— {self.observable_unit}")
        self.error_metric = self._metric_field(
            energy_layout, "Feedback Error", f"— {self.observable_unit}"
        )
        metrics_row.addWidget(energy_group, 1)
        left_layout.addLayout(metrics_row)

        right_column = QWidget()
        right_column.setMinimumWidth(400)
        right_column.setMaximumWidth(470)
        right_layout = QVBoxLayout(right_column)
        right_layout.setContentsMargins(0, 0, 0, 0)
        right_layout.setSpacing(10)

        acquisition_card, acquisition_grid = self._create_section_card(
            "Acquisition",
            (
                "Timing applies on the next Start; plotting remains at 1 Hz"
                if self.config["measurement_kind"] == "bpm_dispersion"
                else "Live PV polling and automatic CSV logging"
            ),
        )
        self.start_button = QPushButton("Start")
        self.stop_button = QPushButton("Stop")
        acquisition_grid.addWidget(self.start_button, 0, 0)
        acquisition_grid.addWidget(self.stop_button, 0, 1)
        self.sample_period_spin = None
        self.control_period_spin = None
        self.control_window_value = None
        source_row = 2
        detail_row = 3
        if self.config["measurement_kind"] == "bpm_dispersion":
            timing_controls = self.config["operator_controls"]
            self.sample_period_spin = self._parameter_spin(
                timing_controls["sample_period_s"],
                value=float(self.config["runtime"]["sample_period_s"]),
                suffix=" s",
            )
            self.control_period_spin = self._parameter_spin(
                timing_controls["control_period_s"],
                value=float(self.config["controller"]["control_period_s"]),
                suffix=" s",
            )
            self.control_window_value = self._read_only_value("")
            acquisition_grid.addWidget(self._field_label("Sample period"), 1, 0)
            acquisition_grid.addWidget(self.sample_period_spin, 1, 1)
            acquisition_grid.addWidget(self._field_label("Control period"), 2, 0)
            acquisition_grid.addWidget(self.control_period_spin, 2, 1)
            acquisition_grid.addWidget(self._field_label("Control window"), 3, 0)
            acquisition_grid.addWidget(self.control_window_value, 3, 1)
            self._update_timing_summary()
            source_row = 4
            detail_row = 5
        else:
            acquisition_grid.addWidget(self._field_label("Interval"), 1, 0)
            acquisition_grid.addWidget(
                self._read_only_value(
                    f"{float(self.config['runtime']['sample_period_s']):g} s"
                ),
                1,
                1,
            )
        acquisition_grid.addWidget(self._field_label("Energy Source"), source_row, 0)
        self.energy_source_combo = QComboBox()
        self.energy_source_combo.setToolTip(
            "Stop acquisition before changing the energy measurement source"
        )
        for source_id, source in self.config["measurement_sources"].items():
            self.energy_source_combo.addItem(str(source["label"]), source_id)
        selected_index = self.energy_source_combo.findData(
            self.config["measurement_source_id"]
        )
        self.energy_source_combo.setCurrentIndex(max(0, selected_index))
        acquisition_grid.addWidget(self.energy_source_combo, source_row, 1)
        self.source_detail_value = QLabel(self.config["measurement_label"])
        self.source_detail_value.setProperty("role", "hint")
        self.source_detail_value.setWordWrap(True)
        self.source_detail_value.setVisible(
            self.config["measurement_kind"] in {"bpm_transport", "bpm_dispersion"}
        )
        acquisition_grid.addWidget(self.source_detail_value, detail_row, 0, 1, 2)
        right_layout.addWidget(acquisition_card)

        plot_card, plot_grid = self._create_section_card(
            "Plot View", "Display controls do not affect feedback"
        )
        self.plot_toggle_button = QPushButton("Pause Plot")
        self.clear_button = QPushButton("Clear")
        plot_grid.addWidget(self.plot_toggle_button, 0, 0, 1, 4)
        plot_grid.addWidget(self.clear_button, 0, 4, 1, 2)
        self.plot_view_combo = QComboBox()
        self.plot_view_combo.addItems(("Feedback", "Error Focus", "Full Detail"))
        if not self.config.get("feedback_ready", True):
            self.plot_view_combo.setCurrentText("Full Detail")
            self._rebuild_plot_axes("Full Detail")
        self.plot_range_combo = QComboBox()
        self.plot_range_combo.addItems(tuple(PLOT_RANGE_SECONDS))
        self.plot_range_combo.setCurrentText("30 min")
        self.plot_axis_combo = QComboBox()
        self.plot_axis_combo.addItems(("Index", "Elapsed", "Clock"))
        self.plot_axis_combo.setCurrentText("Elapsed")
        self.plot_scale_combo = QComboBox()
        self.plot_scale_combo.addItems(("Detail", "Full Window"))
        plot_grid.addWidget(self._field_label("View"), 1, 0)
        plot_grid.addWidget(self.plot_view_combo, 1, 1)
        plot_grid.addWidget(self._field_label("Range"), 1, 2)
        plot_grid.addWidget(self.plot_range_combo, 1, 3)
        plot_grid.addWidget(self._field_label("X"), 1, 4)
        plot_grid.addWidget(self.plot_axis_combo, 1, 5)
        plot_grid.addWidget(self._field_label("Y Scale"), 2, 0)
        plot_grid.addWidget(self.plot_scale_combo, 2, 1, 1, 2)
        right_layout.addWidget(plot_card)

        feedback_card, feedback_grid = self._create_section_card(
            "Feedback Loop",
            "Configured actuator corrections are written only after confirmation"
            if self.config.get("feedback_ready", True)
            else "Open Feedback Settings to enter the session calibration",
        )
        self.feedback_loop_caption = feedback_card.findChild(QLabel, "sectionCaption")
        self.feedback_start_button = QPushButton("Start")
        self.feedback_stop_button = QPushButton("Stop")
        feedback_grid.addWidget(self._field_label("Feedback"), 0, 0)
        feedback_grid.addWidget(self.feedback_start_button, 0, 1)
        feedback_grid.addWidget(self.feedback_stop_button, 0, 2)
        self.capture_target_button = QPushButton("Set Current as Target")
        self.capture_target_button.setVisible(self._reference_capture_required)
        feedback_grid.addWidget(self.capture_target_button, 1, 0, 1, 3)
        self.controller_mode_combo = QComboBox()
        self.controller_mode_combo.addItems(("I", "PI"))
        self.controller_mode_combo.setCurrentText(
            str(self.config.get("controller", {}).get("mode", "I"))
        )

        groups = tuple(self.config["control_groups"])
        group = groups[0] if groups else None
        valid_low, valid_high = self.config["valid_range_mev"]
        controls = self.config.get("operator_controls") or {
            "target": {"minimum": valid_low, "maximum": valid_high, "decimals": 3},
            "gain": {"minimum": 0.001, "maximum": 1.0, "decimals": 4},
            "actuator_ratio": {
                "label": "alpha",
                "actuator": "",
                "sign": -1,
                "minimum": 0.001,
                "maximum": 10.0,
                "decimals": 6,
            },
            "max_knob_step": {"minimum": 0.01, "maximum": 5.0, "decimals": 3},
            "action_window": {"minimum": 0.1, "maximum": 100.0, "decimals": 3},
            "max_session_delta": {"minimum": 0.1, "maximum": 30.0, "decimals": 3},
        }
        ratio_actuator_id = controls["actuator_ratio"]["actuator"]
        if group is not None:
            ratio_actuator = next(
                (
                    actuator
                    for actuator in group.actuators
                    if actuator.id == ratio_actuator_id
                ),
                group.actuators[-1],
            )
            ratio_default = abs(ratio_actuator.coefficient)
        else:
            ratio_default = 1.0
        knob_unit = group.actuators[0].unit if group is not None else ""
        action_default = (
            group.action_window_mev
            if group is not None and math.isfinite(group.action_window_mev)
            else float(controls["action_window"]["minimum"])
        )
        self.target_energy_spin = self._parameter_spin(
            controls["target"], value=0.0, suffix=f" {self.observable_unit}"
        )
        self.gain_spin = self._parameter_spin(
            controls["gain"],
            value=float(self.config.get("controller", {}).get(
                "ki", group.loop_gain if group is not None else 0.1
            )),
        )
        self.kp_spin = self._parameter_spin(
            controls.get("kp", controls["gain"]),
            value=float(self.config.get("controller", {}).get("kp", 0.0)),
        )
        self.ratio_spin = self._parameter_spin(
            controls["actuator_ratio"], value=ratio_default
        )
        self.step_limit_spin = self._parameter_spin(
            controls["max_knob_step"],
            value=group.max_knob_step if group is not None else 0.3,
            suffix=f" {knob_unit}",
        )
        self.action_window_spin = self._parameter_spin(
            controls["action_window"],
            value=action_default,
            suffix=f" {self.observable_unit}",
        )
        self.session_limit_spin = self._parameter_spin(
            controls["max_session_delta"],
            value=(
                min(actuator.max_session_delta for actuator in group.actuators)
                if group is not None
                else 3.0
            ),
            suffix=f" {knob_unit}",
        )
        feedback_grid.addWidget(
            self._field_label(f"Target {self.observable_label}"), 2, 0
        )
        feedback_grid.addWidget(self.target_energy_spin, 2, 1, 1, 2)
        self.feedback_parameter_summary = QLabel()
        self.feedback_parameter_summary.setObjectName("feedbackParameterSummary")
        self.feedback_parameter_summary.setProperty("role", "hint")
        self.feedback_parameter_summary.setWordWrap(True)
        feedback_grid.addWidget(self.feedback_parameter_summary, 3, 0, 1, 3)
        self.feedback_settings_button = QPushButton("Feedback Settings…")
        feedback_grid.addWidget(self.feedback_settings_button, 4, 0, 1, 3)
        self._build_feedback_settings_dialog(controls)
        self._committed_feedback_settings = self._feedback_settings_values()
        self._update_feedback_parameter_summary()
        self.protection_value = QLabel()
        self.protection_value.setProperty("role", "protection")
        self.protection_value.setWordWrap(True)
        self.protection_value.hide()
        feedback_grid.addWidget(self.protection_value, 5, 0, 1, 3)
        right_layout.addWidget(feedback_card)

        actuator_title = (
            "Phase Shifter"
            if group is not None and all(item.unit == "deg" for item in group.actuators)
            else "Control Knob"
        )
        phase_group = QGroupBox(actuator_title)
        phase_group.setProperty("themeCard", True)
        phase_grid = QGridLayout(phase_group)
        phase_grid.setContentsMargins(12, 32, 12, 10)
        phase_grid.setHorizontalSpacing(8)
        phase_grid.setVerticalSpacing(6)
        phase_grid.addWidget(self._field_label(""), 0, 0)
        phase_grid.addWidget(self._field_label("Readback"), 0, 1)
        phase_grid.addWidget(self._field_label("Setpoint"), 0, 2)
        for row, actuator in enumerate(
            group.actuators if group is not None else (), start=1
        ):
            label = QLabel(actuator.label)
            readback = QLabel("—")
            readback.setProperty("role", "runtimeValue")
            if actuator.command_basis == "setpoint":
                setpoint = QLabel("—")
                setpoint.setProperty("role", "runtimeValue")
                apply_button = QPushButton("Set HV…" if actuator.unit == "kV" else "Set…")
            else:
                setpoint = self._actuator_target_spin(actuator)
                apply_button = QPushButton("Apply")
            apply_button.clicked.connect(
                lambda _checked=False, actuator_id=actuator.id: self.apply_manual_phase(
                    actuator_id
                )
            )
            phase_grid.addWidget(label, row, 0)
            phase_grid.addWidget(readback, row, 1)
            phase_grid.addWidget(setpoint, row, 2)
            phase_grid.addWidget(apply_button, row, 3)
            self._phase_controls[actuator.id] = (readback, setpoint, apply_button)
        footer_row = len(group.actuators if group is not None else ()) + 1
        self._initial_target_label = (
            "Initial Setpoint" if group is not None and all(
                actuator.command_basis == "setpoint" for actuator in group.actuators
            ) else "Initial"
        )
        self.initial_phase_value = QLabel(f"{self._initial_target_label}: —")
        self.initial_phase_value.setProperty("role", "hint")
        self.initial_phase_value.setWordWrap(True)
        self.restore_initial_button = QPushButton("Restore Initial")
        phase_grid.addWidget(self.initial_phase_value, footer_row, 0, 1, 2)
        phase_grid.addWidget(self.restore_initial_button, footer_row, 2, 1, 2)
        self.event_value = QLabel("Ready")
        self.event_value.setProperty("role", "hint")
        self.event_value.setWordWrap(True)
        phase_grid.addWidget(self.event_value, footer_row + 1, 0, 1, 4)
        right_layout.addWidget(phase_group)
        right_layout.addStretch(1)

        self.main_splitter = QSplitter(Qt.Horizontal, body)
        self.main_splitter.setObjectName("mainSplitter")
        self.main_splitter.setChildrenCollapsible(True)
        self.main_splitter.setHandleWidth(10)
        self.main_splitter.addWidget(left_column)
        self.main_splitter.addWidget(right_column)
        self.main_splitter.setCollapsible(0, False)
        self.main_splitter.setCollapsible(1, True)
        self.main_splitter.setStretchFactor(0, 7)
        self.main_splitter.setStretchFactor(1, 4)
        self.main_splitter.setSizes([1000, 430])
        body_layout.addWidget(self.main_splitter)
        outer.addWidget(body, 1)
        self.setCentralWidget(root)

        # Familiar names from the original application are kept for operator
        # scripts and focused GUI tests.
        self.stabilizerstart = self.feedback_start_button
        self.stabilizerstop = self.feedback_stop_button
        self.targetElineEdit = self.target_energy_spin
        self.lineEdit_ki_value = self.gain_spin
        self.lineEdit_alpha_value = self.ratio_spin
        self.connection_value = self.data_status_value
        self.quality_value = self.data_status_value
        self.feedback_state_value = self.loop_status_value
        self.state_summary_value = self.last_action_value
        self.log_value = self.event_value
        self.actuator_value = self.phase_summary_value

        self.start_button.clicked.connect(self.start_acquisition)
        self.stop_button.clicked.connect(self.stop_acquisition)
        self.energy_source_combo.currentIndexChanged.connect(
            self._on_energy_source_changed
        )
        self.plot_toggle_button.clicked.connect(self.toggle_plot)
        self.clear_button.clicked.connect(self.clear_plot)
        self.feedback_start_button.clicked.connect(self.start_feedback)
        self.feedback_stop_button.clicked.connect(self.stop_feedback)
        self.capture_target_button.clicked.connect(self.capture_current_energy)
        self.controller_mode_combo.currentTextChanged.connect(self._controller_mode_changed)
        self.restore_initial_button.clicked.connect(self.restore_initial_phases)
        self.plot_view_combo.currentTextChanged.connect(
            self._on_plot_view_changed
        )
        self.plot_range_combo.currentTextChanged.connect(self._draw_plot)
        self.plot_axis_combo.currentTextChanged.connect(self._draw_plot)
        self.plot_scale_combo.currentTextChanged.connect(self._draw_plot)
        self.target_energy_spin.editingFinished.connect(
            self._push_operator_parameters
        )
        self.feedback_settings_button.clicked.connect(
            self._show_feedback_settings
        )
        for spin in (self.sample_period_spin, self.control_period_spin):
            if spin is not None:
                spin.valueChanged.connect(self._update_timing_summary)
        self._apply_theme()

    def _rebuild_plot_axes(self, view: str) -> None:
        self.figure.clear()
        self.energy_axis = None
        self.error_axis = None
        self.bpm_axis = None
        self.actuator_axis = None
        if view == "Error Focus":
            self.error_axis = self.figure.add_subplot(1, 1, 1)
            return
        if view == "Full Detail":
            bpm_source = self.config["measurement_kind"] in {"bpm_transport", "bpm_dispersion"}
            grid = self.figure.add_gridspec(
                4 if bpm_source else 3,
                1,
                height_ratios=(22, 36, 22, 20) if bpm_source else (25, 50, 25),
            )
            self.energy_axis = self.figure.add_subplot(grid[0, 0])
            self.error_axis = self.figure.add_subplot(
                grid[1, 0], sharex=self.energy_axis
            )
            if bpm_source:
                self.bpm_axis = self.figure.add_subplot(
                    grid[2, 0], sharex=self.energy_axis
                )
            self.actuator_axis = self.figure.add_subplot(
                grid[3 if bpm_source else 2, 0], sharex=self.energy_axis
            )
            return
        grid = self.figure.add_gridspec(2, 1, height_ratios=(65, 35))
        self.error_axis = self.figure.add_subplot(grid[0, 0])
        self.actuator_axis = self.figure.add_subplot(
            grid[1, 0], sharex=self.error_axis
        )

    def _on_plot_view_changed(self, view: str) -> None:
        self._rebuild_plot_axes(view)
        self._draw_plot()

    def _bpm_diagnostic_keys(self) -> dict[str, str]:
        source = self.config["measurement_sources"][self.config["measurement_source_id"]]
        if source["kind"] == "bpm_dispersion":
            return {bpm: channels["x"] for bpm, channels in source["bpm_keys"].items()}
        return {bpm: f"bpm_transport.{bpm}.x_mm" for bpm in source.get("bpm_ids", ())}

    @staticmethod
    def _field_label(text: str) -> QLabel:
        label = QLabel(text)
        label.setProperty("role", "field")
        return label

    @staticmethod
    def _read_only_value(text: str) -> QLabel:
        label = QLabel(text)
        label.setProperty("role", "readOnlyValue")
        label.setAlignment(Qt.AlignCenter)
        return label

    @staticmethod
    def _create_section_card(
        title: str, caption: str
    ) -> tuple[QFrame, QGridLayout]:
        frame = QFrame()
        frame.setProperty("sectionCard", True)
        layout = QVBoxLayout(frame)
        layout.setContentsMargins(10, 8, 10, 8)
        layout.setSpacing(3)
        heading = QLabel(title)
        heading.setProperty("role", "sectionTitle")
        layout.addWidget(heading)
        caption_label = QLabel(caption)
        caption_label.setObjectName("sectionCaption")
        caption_label.setProperty("role", "sectionCaption")
        caption_label.setWordWrap(True)
        layout.addWidget(caption_label)
        grid = QGridLayout()
        grid.setContentsMargins(0, 3, 0, 0)
        grid.setHorizontalSpacing(7)
        grid.setVerticalSpacing(5)
        layout.addLayout(grid)
        return frame, grid

    @staticmethod
    def _parameter_spin(
        spec: Mapping[str, Any], *, value: float, suffix: str = ""
    ) -> QDoubleSpinBox:
        spin = GuardedDoubleSpinBox()
        spin.setRange(float(spec["minimum"]), float(spec["maximum"]))
        spin.setDecimals(int(spec.get("decimals", 3)))
        span = float(spec["maximum"]) - float(spec["minimum"])
        spin.setSingleStep(max(10 ** (-spin.decimals()), span / 1000.0))
        spin.setValue(float(value))
        spin.setSuffix(suffix)
        return spin

    def _build_feedback_settings_dialog(self, controls: Mapping[str, Any]) -> None:
        dialog = QDialog(self)
        dialog.setObjectName("feedbackSettingsDialog")
        dialog.setWindowTitle("Feedback Settings")
        dialog.setModal(True)
        dialog.setMinimumWidth(430)
        layout = QVBoxLayout(dialog)
        layout.setContentsMargins(14, 14, 14, 14)
        layout.setSpacing(10)

        note = QLabel(
            "Changes apply to the current session and can only be made while "
            "feedback is off."
        )
        note.setProperty("role", "hint")
        note.setWordWrap(True)
        layout.addWidget(note)

        controller_group = QGroupBox("Controller")
        controller_group.setProperty("themeCard", True)
        controller_grid = QGridLayout(controller_group)
        controller_grid.setContentsMargins(12, 32, 12, 10)
        controller_grid.setHorizontalSpacing(10)
        controller_grid.setVerticalSpacing(7)
        row = 0
        self.feedback_mode_label = self._field_label("Mode")
        self.feedback_mode_label.setVisible(self._reference_capture_required)
        self.controller_mode_combo.setVisible(self._reference_capture_required)
        controller_grid.addWidget(self.feedback_mode_label, row, 0)
        controller_grid.addWidget(self.controller_mode_combo, row, 1)
        if self._reference_capture_required:
            row += 1

        controller_grid.addWidget(
            self._field_label(str(controls["gain"].get("label", "ki"))),
            row,
            0,
        )
        controller_grid.addWidget(self.gain_spin, row, 1)
        row += 1

        self.feedback_kp_label = self._field_label(
            str(controls.get("kp", {}).get("label", "kp"))
        )
        controller_grid.addWidget(self.feedback_kp_label, row, 0)
        controller_grid.addWidget(self.kp_spin, row, 1)
        row += 1

        self.feedback_ratio_label = self._field_label(
            str(controls["actuator_ratio"].get("label", "alpha"))
        )
        ratio_visible = not bool(controls["actuator_ratio"].get("hidden"))
        self.feedback_ratio_label.setVisible(ratio_visible)
        self.ratio_spin.setVisible(ratio_visible)
        controller_grid.addWidget(self.feedback_ratio_label, row, 0)
        controller_grid.addWidget(self.ratio_spin, row, 1)
        controller_grid.setColumnStretch(1, 1)
        layout.addWidget(controller_group)

        limits_group = QGroupBox("Operating Limits")
        limits_group.setProperty("themeCard", True)
        limits_grid = QGridLayout(limits_group)
        limits_grid.setContentsMargins(12, 32, 12, 10)
        limits_grid.setHorizontalSpacing(10)
        limits_grid.setVerticalSpacing(7)
        for row, (label, spin) in enumerate(
            (
                ("Step limit", self.step_limit_spin),
                ("Action window", self.action_window_spin),
                ("Session limit", self.session_limit_spin),
            )
        ):
            limits_grid.addWidget(self._field_label(label), row, 0)
            limits_grid.addWidget(spin, row, 1)
        source = self.config["measurement_sources"][self.config["measurement_source_id"]]
        session_calibration = self.config["workflow"].get("allow_session_calibration") is True
        self.rf_phase_limit_spin = None
        phase_limit = shared_rf_phase_limit(source)
        if phase_limit is not None and not session_calibration:
            self.rf_phase_limit_spin = self._parameter_spin(
                {"minimum": 0.001, "maximum": 179.999, "decimals": 3},
                value=phase_limit, suffix=" °",
            )
            self.rf_phase_limit_spin.setToolTip("Maximum absolute drift from the captured phase, for each RF channel")
            limits_grid.addWidget(self._field_label("RF Phase Drift Limit"), 3, 0)
            limits_grid.addWidget(self.rf_phase_limit_spin, 3, 1)
        if "rf_safety" in source and not session_calibration:
            hv_limit = source["rf_safety"]["safety"]["hv_readback_tolerance_kv"]
            fct_min = source["calibration"]["fct_min"]
            hv_unit = self.config["control_groups"][0].actuators[0].unit
            hv_limit /= source.get("hv_scale_to_kv", 1.0)
            beam_label = source.get("beam_label", "FCT")
            beam_unit = source.get("beam_unit", "a.u.")
            guard_limits = QLabel(
                f"HV deviation ≤ {hv_limit:g} {hv_unit} · |{beam_label}| ≥ {fct_min:g} {beam_unit}"
                if fct_min is not None and self.config.get("feedback_ready", False)
                else self.config.get("feedback_block_reason", "Calibration pending")
            )
            guard_limits.setProperty("role", "hint")
            guard_limits.setWordWrap(True)
            limits_grid.addWidget(guard_limits, 4, 0, 1, 2)
        limits_grid.setColumnStretch(1, 1)
        layout.addWidget(limits_group)

        self.session_calibration_fields: dict[str, QLineEdit] = {}
        if session_calibration:
            calibration_group = QGroupBox("Session Calibration")
            calibration_group.setProperty("themeCard", True)
            calibration_grid = QGridLayout(calibration_group)
            calibration_grid.setContentsMargins(12, 32, 12, 10)
            unit = self.config["control_groups"][0].actuators[0].unit
            position_unit = self.observable_unit
            beam_label, beam_unit = source["beam_label"], source["beam_unit"]
            fields = (
                ("response_q_mm_per_unit", f"Signed response [{position_unit}/{unit}]"),
                ("deadband", f"Deadband [{position_unit}]"),
                ("fct_min", f"{beam_label} minimum [{beam_unit}]"),
                ("phase_limit_deg", "RF phase drift limit [°]"),
                ("hv_readback_tolerance", f"HV tracking tolerance [{unit}]"),
            )
            for row, (key, label) in enumerate(fields):
                field = QLineEdit()
                field.setAccessibleName(label)
                self.session_calibration_fields[key] = field
                calibration_grid.addWidget(self._field_label(label), row, 0)
                calibration_grid.addWidget(field, row, 1)
            self.session_calibration_note = QLabel()
            self.session_calibration_note.setProperty("role", "hint")
            self.session_calibration_note.setWordWrap(True)
            calibration_grid.addWidget(self.session_calibration_note, len(fields), 0, 1, 2)
            self.session_calibration_apply = QPushButton("Apply Calibration")
            self.session_calibration_apply.clicked.connect(self._apply_session_calibration)
            calibration_grid.addWidget(self.session_calibration_apply, len(fields) + 1, 0, 1, 2)
            calibration_grid.setColumnStretch(1, 1)
            layout.addWidget(calibration_group)

        buttons = QDialogButtonBox(
            QDialogButtonBox.Ok | QDialogButtonBox.Cancel, parent=dialog
        )
        apply_button = buttons.button(QDialogButtonBox.Ok)
        apply_button.setText("Apply")
        buttons.accepted.connect(self._apply_feedback_settings)
        buttons.rejected.connect(dialog.reject)
        dialog.rejected.connect(self._discard_feedback_settings)
        layout.addWidget(buttons)

        self.feedback_settings_dialog = dialog
        self.feedback_settings_buttons = buttons
        self.feedback_settings_apply_button = apply_button
        self._controller_mode_changed(self.controller_mode_combo.currentText())

    def _load_session_calibration(self) -> None:
        if not self.session_calibration_fields:
            return
        workflow = self.config["workflow"]
        values = dict(workflow["measurement"]["calibration"])
        limits = workflow["safety"]["limits"]
        values.update(
            deadband=workflow["control_groups"][0]["deadband"],
            phase_limit_deg=min(limits["phase_limit_deg"].values()),
            hv_readback_tolerance=limits.get("hv_readback_tolerance"),
        )
        stopped = self.worker is None
        for key, field in self.session_calibration_fields.items():
            value = values.get(key)
            field.setText("" if value is None else f"{float(value):.12g}")
            field.setEnabled(stopped)
        self.session_calibration_apply.setEnabled(stopped)
        self.session_calibration_note.setText(
            "Apply Calibration uses the Operating Limits above."
            if stopped else "Close settings, click Stop in Acquisition, then reopen Feedback Settings."
        )

    def _apply_session_calibration(self) -> None:
        if self.worker is not None:
            self.session_calibration_note.setText("Stop acquisition to change calibration.")
            return
        values = {}
        for key, field in self.session_calibration_fields.items():
            try:
                values[key] = float(field.text())
            except ValueError:
                self.session_calibration_note.setText(f"Enter a numeric value for {field.accessibleName()}.")
                field.setFocus()
                return
        settings = self._feedback_settings_values()
        values.update(
            max_knob_step=float(settings["max_knob_step"]),
            q_action_range_mm=float(settings["action_window_mev"]),
            max_session_delta=float(settings["max_session_delta"]),
        )
        try:
            self.context, self.config = configure_session_calibration(
                self.context, self.config["workflow"], values
            )
        except MachineProfileError as exc:
            self.session_calibration_note.setText(str(exc))
            return
        self._target_initialized = False
        self.capture_target_button.setEnabled(False)
        self._refresh_write_control_state()
        self.feedback_loop_caption.setText("Start acquisition and capture the current target")
        self.source_detail_value.setText(self.config["measurement_label"])
        self._set_status_item("action", "Calibration applied", "success")
        self.event_value.setText("Session calibration applied. Start acquisition to capture the target.")
        self._apply_feedback_settings()

    def _feedback_settings_values(self) -> dict[str, float | str]:
        values = {
            "controller_mode": self.controller_mode_combo.currentText(),
            "loop_gain": self.gain_spin.value(),
            "kp": self.kp_spin.value(),
            "ratio": self.ratio_spin.value(),
            "max_knob_step": self.step_limit_spin.value(),
            "action_window_mev": self.action_window_spin.value(),
            "max_session_delta": self.session_limit_spin.value(),
        }
        if self.rf_phase_limit_spin is not None:
            values["rf_phase_limit_deg"] = self.rf_phase_limit_spin.value()
        return values

    def _load_feedback_settings(
        self, settings: Mapping[str, float | str]
    ) -> None:
        self.controller_mode_combo.blockSignals(True)
        self.controller_mode_combo.setCurrentText(
            str(settings["controller_mode"])
        )
        self.controller_mode_combo.blockSignals(False)
        for key, spin in (
            ("loop_gain", self.gain_spin),
            ("kp", self.kp_spin),
            ("ratio", self.ratio_spin),
            ("max_knob_step", self.step_limit_spin),
            ("action_window_mev", self.action_window_spin),
            ("max_session_delta", self.session_limit_spin),
        ):
            spin.setValue(float(settings[key]))
        if self.rf_phase_limit_spin is not None:
            self.rf_phase_limit_spin.setValue(float(settings["rf_phase_limit_deg"]))
        self._controller_mode_changed(self.controller_mode_combo.currentText())

    def _show_feedback_settings(self) -> None:
        if self._feedback_active:
            self.event_value.setText(
                "Stop feedback before changing feedback settings"
            )
            return
        self._load_feedback_settings(self._committed_feedback_settings)
        self._load_session_calibration()
        self.feedback_settings_dialog.open()

    def _apply_feedback_settings(self) -> None:
        if self._feedback_active:
            self.feedback_settings_dialog.reject()
            return
        self._committed_feedback_settings = self._feedback_settings_values()
        self._update_feedback_parameter_summary()
        self._push_operator_parameters()
        self._draw_plot()
        self.feedback_settings_dialog.accept()

    def _discard_feedback_settings(self) -> None:
        self._load_feedback_settings(self._committed_feedback_settings)

    @staticmethod
    def _format_feedback_setting(spin: QDoubleSpinBox, value: float) -> str:
        return f"{value:.{spin.decimals()}f}{spin.suffix()}"

    def _update_feedback_parameter_summary(self) -> None:
        settings = self._committed_feedback_settings
        mode = str(settings["controller_mode"])
        controller_parts = [
            mode,
            f"ki={float(settings['loop_gain']):.{self.gain_spin.decimals()}f}",
        ]
        if mode == "PI":
            controller_parts.append(
                f"kp={float(settings['kp']):.{self.kp_spin.decimals()}f}"
            )
        if not self.ratio_spin.isHidden():
            controller_parts.append(
                f"alpha={float(settings['ratio']):.{self.ratio_spin.decimals()}f}"
            )
        limit_parts = [
            "Step ≤ "
            + self._format_feedback_setting(
                self.step_limit_spin, float(settings["max_knob_step"])
            ),
            "|error| < "
            + self._format_feedback_setting(
                self.action_window_spin, float(settings["action_window_mev"])
            ),
            "Session ≤ "
            + self._format_feedback_setting(
                self.session_limit_spin, float(settings["max_session_delta"])
            ),
        ]
        if "rf_phase_limit_deg" in settings:
            limit_parts.append(f"RF drift ≤ {float(settings['rf_phase_limit_deg']):g}°")
        summary = " · ".join(controller_parts) + "\n" + " · ".join(limit_parts)
        self.feedback_parameter_summary.setText(summary)
        self.feedback_parameter_summary.setToolTip(
            "Applied feedback settings\n" + summary
        )

    def _selected_control_timing(self):
        if self.sample_period_spin is None or self.control_period_spin is None:
            return None
        return derive_control_timing(
            self.sample_period_spin.value(),
            self.control_period_spin.value(),
        )

    def _update_timing_summary(self, _value: float | None = None) -> None:
        timing = self._selected_control_timing()
        if timing is None or self.control_window_value is None:
            return
        exact = math.isclose(
            timing.requested_control_period_s,
            timing.effective_control_period_s,
            rel_tol=1e-9,
            abs_tol=1e-9,
        )
        actual = f"{timing.effective_control_period_s:g} s"
        if not exact:
            actual += " actual"
        self.control_window_value.setText(
            f"{timing.window_samples} samples · {actual}"
        )
        self.control_window_value.setToolTip(
            f"Acquisition {1.0 / timing.sample_period_s:g} Hz · "
            f"requested control period {timing.requested_control_period_s:g} s"
        )

    def _apply_timing_settings(self):
        timing = self._selected_control_timing()
        if timing is None:
            return None
        for runtime in (
            self.config["runtime"],
            self.config["workflow"]["runtime"],
        ):
            runtime["sample_period_s"] = timing.sample_period_s
        for controller in (
            self.config["controller"],
            self.config["workflow"]["controller"],
        ):
            controller["control_period_s"] = timing.requested_control_period_s
            controller["derived_window_samples"] = timing.window_samples
            controller["effective_control_period_s"] = (
                timing.effective_control_period_s
            )
        self._update_timing_summary()
        return timing

    def _set_timing_editing(self, enabled: bool) -> None:
        for spin in (self.sample_period_spin, self.control_period_spin):
            if spin is not None:
                spin.setEnabled(enabled)

    def _parameter_spins(self) -> tuple[QDoubleSpinBox, ...]:
        spins = (
            self.target_energy_spin,
            self.gain_spin,
            self.kp_spin,
            self.ratio_spin,
            self.step_limit_spin,
            self.action_window_spin,
            self.session_limit_spin,
        )
        if self.rf_phase_limit_spin is not None:
            return (*spins, self.rf_phase_limit_spin)
        return spins

    def _operator_parameters(self) -> dict[str, float]:
        settings = self._committed_feedback_settings
        parameters = {
            "target_mev": self.target_energy_spin.value(),
            "loop_gain": float(settings["loop_gain"]),
            "kp": float(settings["kp"])
            if settings["controller_mode"] == "PI"
            else 0.0,
            "ratio": float(settings["ratio"]),
            "max_knob_step": float(settings["max_knob_step"]),
            "action_window_mev": float(settings["action_window_mev"]),
            "max_session_delta": float(settings["max_session_delta"]),
        }
        if "rf_phase_limit_deg" in settings:
            parameters["rf_phase_limit_deg"] = float(settings["rf_phase_limit_deg"])
        return parameters

    def _push_operator_parameters(self) -> None:
        if self._feedback_active:
            return
        if self.worker is not None:
            self.worker.set_control_parameters(self._operator_parameters())

    def _add_status_item(
        self, layout: QHBoxLayout, key: str, title: str, value: str
    ) -> QLabel:
        container = QFrame()
        container.setProperty("statusItem", True)
        container.setProperty("tone", "subtle")
        box = QVBoxLayout(container)
        box.setContentsMargins(8, 2, 8, 2)
        box.setSpacing(1)
        heading = QLabel(title)
        heading.setProperty("role", "statusTitle")
        result = QLabel(value)
        result.setProperty("role", "statusValue")
        result.setProperty("tone", "subtle")
        result.setMinimumWidth(0)
        box.addWidget(heading)
        box.addWidget(result)
        container.setSizePolicy(QSizePolicy.Maximum, QSizePolicy.Fixed)
        layout.addWidget(container)
        self._status_items[key] = (container, result)
        return result

    def _set_status_item(self, key: str, value: str, tone: str = "subtle") -> None:
        item = self._status_items.get(key)
        if item is None:
            return
        container, label = item
        label.setText(value)
        label.setToolTip(value)
        container.setProperty("tone", tone)
        label.setProperty("tone", tone)
        for widget in (container, label):
            widget.style().unpolish(widget)
            widget.style().polish(widget)

    def _set_data_status(self, measurement) -> None:
        quality = measurement.quality
        if quality.valid:
            if self.config["measurement_kind"] == "bpm_dispersion":
                value, tone = "Events", "success"
            else:
                value, tone = "OK", "success"
        elif not quality.connected:
            value, tone = "Disconnected", "danger"
        elif quality.stale:
            value, tone = "Stale", "warning"
        else:
            value, tone = "Invalid", "warning"
        self._set_status_item("data", value, tone)
        self.data_status_value.setToolTip(quality.reason)

    @staticmethod
    def _metric_field(layout: QHBoxLayout, title: str, value: str) -> QLabel:
        box = QVBoxLayout()
        heading = QLabel(title)
        heading.setProperty("role", "field")
        heading.setAlignment(Qt.AlignCenter)
        metric = QLabel(value)
        metric.setProperty("role", "metricValue")
        metric.setAlignment(Qt.AlignCenter)
        box.addWidget(heading)
        box.addWidget(metric)
        layout.addLayout(box, 1)
        return metric

    def _theme(self) -> Mapping[str, Any]:
        return DARK_THEME if self.current_theme == "dark" else LIGHT_THEME

    def _toggle_theme(self) -> None:
        self.current_theme = "light" if self.current_theme == "dark" else "dark"
        self._apply_theme()

    def _apply_theme(self) -> None:
        theme = self._theme()
        app = QApplication.instance()
        if app is not None:
            app.setStyle("Fusion")
        self.setStyleSheet(self._build_theme_stylesheet(theme))
        self._apply_combo_popup_theme(theme)
        self.theme_toggle_button.setText("☀" if self.current_theme == "dark" else "☽")
        self.figure.patch.set_facecolor(theme["mpl"]["figure"])
        self.canvas.setStyleSheet(f"background: {theme['mpl']['figure']};")
        self._draw_plot()

    def _apply_combo_popup_theme(self, theme: Mapping[str, Any]) -> None:
        popup_stylesheet = f"""
        QAbstractItemView {{
            background-color: {theme['section']}; color: {theme['text']};
            border: 1px solid {theme['border']}; outline: 0;
        }}
        QAbstractItemView::item {{
            min-height: 24px; padding: 4px 8px;
            background-color: {theme['section']}; color: {theme['text']};
        }}
        QAbstractItemView::item:selected {{
            background-color: {theme['metric']}; color: {theme['window']};
        }}
        QAbstractItemView::item:disabled {{
            background-color: {theme['section']}; color: {theme['muted']};
        }}
        """
        for combo in self.findChildren(QComboBox):
            combo.view().setStyleSheet(popup_stylesheet)

    @staticmethod
    def _build_theme_stylesheet(theme: Mapping[str, Any]) -> str:
        return f"""
        QMainWindow, QWidget#centralRoot, QDialog#feedbackSettingsDialog, QDialog#manualSetpointDialog {{
            background-color: {theme['window']}; color: {theme['text']};
        }}
        QWidget {{
            color: {theme['text']};
            font-family: "IBM Plex Sans", "Source Han Sans SC", "Segoe UI", sans-serif;
            font-size: 12px;
        }}
        QLabel {{ background: transparent; border: none; }}
        QFrame#summaryPanel {{
            background-color: {theme['summary']};
            border: 1px solid {theme['border']}; border-radius: 14px;
        }}
        QSplitter#mainSplitter::handle:horizontal {{
            background: {theme['border']};
            margin: 10px 3px; border-radius: 2px;
        }}
        QSplitter#mainSplitter::handle:horizontal:hover {{
            background: {theme['metric']};
        }}
        QLabel#summaryTitle {{ font-size: 22px; font-weight: 700; }}
        QToolButton#themeToggleButton {{
            background: {theme['section']}; border: 1px solid {theme['border']};
            border-radius: 11px; font-size: 14px; font-weight: 700;
        }}
        QToolButton#themeToggleButton:hover {{ background: {theme['button_hover']}; }}
        QFrame#statusStrip {{
            background: transparent; border: none;
        }}
        QFrame[statusItem="true"] {{
            background: transparent; border: none;
            border-left: 3px solid {theme['muted']};
        }}
        QFrame[statusItem="true"][tone="success"] {{ border-left-color: {theme['success']}; }}
        QFrame[statusItem="true"][tone="warning"] {{ border-left-color: {theme['warning']}; }}
        QFrame[statusItem="true"][tone="danger"] {{ border-left-color: {theme['danger']}; }}
        QFrame[statusItem="true"][tone="info"] {{ border-left-color: {theme['info']}; }}
        QLabel[role="statusTitle"] {{
            color: {theme['muted']}; font-size: 9px; font-weight: 700;
        }}
        QLabel[role="statusValue"] {{ font-size: 10px; font-weight: 700; }}
        QLabel[role="statusValue"][tone="success"] {{ color: {theme['success']}; }}
        QLabel[role="statusValue"][tone="warning"] {{ color: {theme['warning']}; }}
        QLabel[role="statusValue"][tone="danger"] {{ color: {theme['danger']}; }}
        QLabel[role="statusValue"][tone="info"] {{ color: {theme['info']}; }}
        QGroupBox[themeCard="true"] {{
            background: {theme['panel']}; border: 1px solid {theme['border']};
            border-radius: 14px; margin-top: 0; font-size: 14px; font-weight: 700;
        }}
        QGroupBox[themeCard="true"]::title {{
            subcontrol-origin: padding; left: 14px; top: 8px;
        }}
        QFrame[sectionCard="true"] {{
            background: {theme['section']}; border: 1px solid {theme['border']};
            border-radius: 12px;
        }}
        QLabel[role="sectionTitle"] {{ font-size: 12px; font-weight: 700; }}
        QLabel[role="sectionCaption"], QLabel[role="hint"] {{
            color: {theme['muted']}; font-size: 10px;
        }}
        QLabel[role="field"] {{
            color: {theme['muted']}; font-size: 11px; font-weight: 700;
        }}
        QLabel[role="runtimeValue"] {{ font-weight: 700; color: {theme['metric']}; }}
        QLabel[role="protection"] {{ font-size: 11px; font-weight: 700; color: {theme['warning']}; }}
        QLabel[role="protection"][tone="danger"] {{ color: {theme['danger']}; }}
        QLabel[role="protection"][tone="success"] {{ color: {theme['success']}; }}
        QLabel[role="readOnlyValue"] {{
            background: {theme['panel']}; border: 1px solid {theme['border']};
            border-radius: 8px; padding: 5px 8px; font-weight: 600;
        }}
        QLabel[role="metricValue"] {{
            color: {theme['metric']}; font-size: 17px; font-weight: 700;
        }}
        QPushButton, QComboBox, QDoubleSpinBox, QLineEdit {{
            background: {theme['section']}; border: 1px solid {theme['border']};
            border-radius: 9px; color: {theme['text']};
            min-height: 18px; padding: 5px 8px; font-weight: 700;
        }}
        QComboBox QAbstractItemView {{
            background: {theme['section']}; color: {theme['text']};
            selection-background-color: {theme['metric']};
            selection-color: {theme['window']};
            border: 1px solid {theme['border']}; outline: 0;
        }}
        QComboBox QAbstractItemView::item {{
            min-height: 24px; padding: 4px 8px; color: {theme['text']};
        }}
        QComboBox QAbstractItemView::item:disabled {{ color: {theme['muted']}; }}
        QPushButton:hover, QComboBox:hover, QDoubleSpinBox:hover, QLineEdit:hover {{
            background: {theme['button_hover']};
        }}
        QPushButton:disabled, QComboBox:disabled, QDoubleSpinBox:disabled, QLineEdit:disabled {{
            color: {theme['muted']}; background: {theme['window']};
        }}
        QMessageBox {{
            background-color: {theme['panel']}; color: {theme['text']};
        }}
        QMessageBox QLabel {{
            background: transparent; border: none; color: {theme['text']};
            padding: 3px;
        }}
        QMessageBox QPushButton {{
            min-width: 78px; min-height: 28px; padding: 3px 12px;
        }}
        QMessageBox QPushButton:default {{
            background: {theme['warning']}; border-color: {theme['warning']};
            color: {theme['window']};
        }}
        """

    def _apply_initial_state(self) -> None:
        self.stop_button.setEnabled(False)
        self.plot_toggle_button.setText("Pause Plot")
        self.feedback_start_button.setEnabled(False)
        self.feedback_stop_button.setEnabled(False)
        self.target_energy_spin.setEnabled(False)
        self._set_manual_controls(False)
        self._set_status_item("data", "Not checked", "subtle")
        self._set_status_item("loop", "OFF", "subtle")
        self._set_status_item("action", "Ready", "subtle")
        self._set_status_item(
            "access",
            "WRITE ENABLED" if self.config["write_enabled"] else "READ ONLY",
            "warning" if self.config["write_enabled"] else "subtle",
        )
        self._draw_plot()
        if not self.config.get("feedback_ready", True):
            self.capture_target_button.setEnabled(False)
            self._set_status_item("action", "Calibration pending", "warning")
            self.source_detail_value.setText(self.config["measurement_label"] + " · " + self.config["feedback_block_reason"])
            self.event_value.setText(self.config["feedback_block_reason"])

    def start_acquisition(self) -> None:
        if self.worker is not None and self.worker.isRunning():
            return
        try:
            self._apply_timing_settings()
        except ValueError as exc:
            self.event_value.setText(f"Invalid timing: {exc}")
            self._set_status_item("action", "Invalid timing", "danger")
            return
        self._history.clear()
        self._last_plot_state = None
        self._draw_plot()
        self._latest_measurement = None
        self._latest_readbacks.clear()
        self._latest_setpoints.clear()
        for readback, setpoint, _button in self._phase_controls.values():
            readback.setText("—")
            if isinstance(setpoint, QLabel):
                setpoint.setText("—")
        self._initial_phases.clear()
        self._initial_targets.clear()
        self._manual_write_pending = False
        self._protection_status = "OK"
        self.protection_value.hide()
        self._target_initialized = False
        self.target_energy_spin.setEnabled(False)
        self.capture_target_button.setEnabled(self._reference_capture_required and self.config.get("feedback_ready", True))
        self.initial_phase_value.setText(f"{self._initial_target_label}: —")
        self._set_manual_controls(False)
        self.energy_source_combo.setEnabled(False)
        self.feedback_mode_combo.setEnabled(False)
        self._set_timing_editing(False)
        if self.config["measurement_kind"] == "bpm_transport":
            self.source_detail_value.setVisible(True)
            self.source_detail_value.setText(
                "BPM21/22/23 · reading E0/K1 and building transport model…"
            )
        try:
            self.safety.start_acquisition()
            self.logger = EnergyFeedbackCsvLogger(self.context, self.config)
            self.worker = AcquisitionThread(self.context, self.config)
            if self.rf_phase_limit_spin is not None:
                self.worker.set_control_parameters(self._operator_parameters())
            self.worker.sample_ready.connect(self._on_sample)
            self.worker.provider_ready.connect(self._on_provider_ready)
            self.worker.startup_failed.connect(self._on_startup_failed)
            self.worker.feedback_state.connect(self._on_feedback_state)
            self.worker.protection_updated.connect(self._on_protection_update)
            self.worker.manual_result.connect(self._on_manual_result)
            self.worker.reference_captured.connect(self._on_reference_captured)
            self.worker.finished.connect(self._on_worker_finished)
            self.worker.start()
        except Exception as exc:  # noqa: BLE001
            if self.logger is not None:
                self.logger.close("failed")
                self.logger = None
            self.safety.fail(str(exc))
            self.event_value.setText(f"Start failed: {exc}")
            self._set_status_item("data", "Disconnected", "danger")
            self._set_status_item("action", "Start failed", "danger")
            self.energy_source_combo.setEnabled(True)
            self.feedback_mode_combo.setEnabled(True)
            self._set_timing_editing(True)
            return
        self.start_button.setEnabled(False)
        self.stop_button.setEnabled(True)
        self._set_status_item("data", "Connecting", "info")
        self._set_status_item("phase", "Checking", "info")
        self._set_status_item("action", "Connecting", "info")
        self.event_value.setToolTip(str(self.logger.csv_path))
        self.event_value.setText(
            f"Acquisition starting · log {self.logger.csv_path}"
        )

    def stop_acquisition(self) -> None:
        worker = self.worker
        if worker is not None:
            worker.set_feedback_enabled(False)
            worker.stop()
            timeout_ms = int(
                (
                    float(self.config["runtime"]["connection_timeout_s"])
                    * max(1, len(self.config["pvs"]))
                    + 3
                )
                * 1000
            )
            worker.wait(timeout_ms)
            if worker.isRunning():
                self.event_value.setText("Acquisition is still stopping; wait before switching feedback mode")
                return
        if worker is not None:
            for signal, slot in (
                (worker.sample_ready, self._on_sample),
                (worker.provider_ready, self._on_provider_ready),
                (worker.startup_failed, self._on_startup_failed),
                (worker.feedback_state, self._on_feedback_state),
                (worker.protection_updated, self._on_protection_update),
                (worker.manual_result, self._on_manual_result),
                (worker.reference_captured, self._on_reference_captured),
                (worker.finished, self._on_worker_finished),
            ):
                try:
                    signal.disconnect(slot)
                except (TypeError, RuntimeError):
                    pass
        self.worker = None
        self._feedback_active = False
        self._manual_write_pending = False
        self.safety.stop()
        if self.logger is not None:
            self.logger.close()
            self.logger = None
        self.start_button.setEnabled(True)
        self.stop_button.setEnabled(False)
        self.feedback_start_button.setEnabled(False)
        self.feedback_stop_button.setEnabled(False)
        self.energy_source_combo.setEnabled(True)
        self.feedback_mode_combo.setEnabled(True)
        self._set_parameter_editing(True)
        self._set_manual_controls(False)
        self._set_timing_editing(True)
        self._set_status_item("data", "Stopped", "subtle")
        self._set_status_item("loop", "OFF", "subtle")
        self._set_status_item("phase", "Not checked", "subtle")
        self._set_status_item("action", "Stopped", "subtle")
        self.event_value.setText("Acquisition stopped")

    def _on_energy_source_changed(self, index: int) -> None:
        if index < 0:
            return
        source_id = str(self.energy_source_combo.itemData(index))
        if source_id == self.config["measurement_source_id"]:
            return
        if self.worker is not None and self.worker.isRunning():
            previous = self.energy_source_combo.findData(
                self.config["measurement_source_id"]
            )
            self.energy_source_combo.blockSignals(True)
            self.energy_source_combo.setCurrentIndex(previous)
            self.energy_source_combo.blockSignals(False)
            return
        try:
            activate_measurement_source(self.config, source_id)
        except MachineProfileError as exc:
            self.event_value.setText(f"Energy source change failed: {exc}")
            return
        self._target_initialized = False
        self.target_energy_spin.setEnabled(False)
        self._latest_measurement = None
        self._history.clear()
        self._rebuild_plot_axes(self.plot_view_combo.currentText())
        self._draw_plot()
        self.event_value.setText(
            f"Energy source selected: {self.config['measurement_label']} · press Start"
        )
        is_bpm_source = self.config["measurement_kind"] in {"bpm_transport", "bpm_dispersion"}
        self.source_detail_value.setVisible(is_bpm_source)
        self.source_detail_value.setText(
            f"{self.config['measurement_label']} · press Start to apply"
            if is_bpm_source
            else ""
        )

    def capture_current_energy(self) -> None:
        if self.worker is None or not self.worker.isRunning():
            self.event_value.setText("Start acquisition before capturing current energy")
            return
        self._target_initialized = False
        self._refresh_write_control_state()
        self.worker.request_capture_reference()
        timing = self._selected_control_timing()
        period = timing.effective_control_period_s if timing is not None else 0.0
        self.event_value.setText(
            f"Capturing the latest complete {period:g}-s BPM window…"
        )

    def _on_reference_captured(self, reference, message: str) -> None:
        if self._obsolete_worker_signal():
            return
        if reference is None:
            self.event_value.setText(message)
            return
        self.target_energy_spin.blockSignals(True)
        self.target_energy_spin.setValue(float(reference.target_q_mm))
        self.target_energy_spin.blockSignals(False)
        self._target_initialized = True
        self.event_value.setText(
            f"{message}: q={reference.target_q_mm:.4f} {self.observable_unit}"
        )
        self._refresh_write_control_state()

    def _controller_mode_changed(self, mode: str) -> None:
        show_kp = self._reference_capture_required and mode == "PI"
        self.feedback_kp_label.setVisible(show_kp)
        self.kp_spin.setVisible(show_kp)
        self.kp_spin.setEnabled(
            show_kp
            and not self._feedback_active
            and self.feedback_settings_button.isEnabled()
        )

    def start_feedback(self) -> None:
        if not self.config.get("feedback_ready", True):
            self.event_value.setText(self.config.get("feedback_block_reason", "Calibration not ready"))
            return
        if not self.config["control_groups"]:
            self.event_value.setText("Feedback unavailable: no actuator group")
            return
        if not self._feedback_prerequisites_ok():
            self.event_value.setText("Feedback cannot start until all inputs are valid")
            return
        parameters = self._operator_parameters()
        group = self.config["control_groups"][0]
        ratio_text = (
            f", alpha={parameters['ratio']:.{self.ratio_spin.decimals()}f}"
            if not self.ratio_spin.isHidden()
            else ""
        )
        actuator_text = ", ".join(
            f"{actuator.label}: {self.config['signals'][actuator.setpoint_key]['pv']}"
            for actuator in group.actuators
        )
        message = (
            "Enable automatic real-machine control-knob writes?\n\n"
            f"{actuator_text}\n"
            f"target={parameters['target_mev']:.4f} {self.observable_unit}, "
            f"mode={self._committed_feedback_settings['controller_mode']}, "
            f"kp={parameters['kp']:.4f}, ki={parameters['loop_gain']:.4f}{ratio_text}\n"
            f"step≤{parameters['max_knob_step']:.3f} {group.actuators[0].unit}, "
            f"|error|<{parameters['action_window_mev']:.4f} {self.observable_unit}, "
            f"session≤{parameters['max_session_delta']:.3f} {group.actuators[0].unit}"
        )
        if "rf_phase_limit_deg" in parameters:
            message += f"\nRF phase drift limit ±{parameters['rf_phase_limit_deg']:g}° per channel"
        if (
            QMessageBox.warning(
                self,
                "Enable Energy Feedback",
                message,
                QMessageBox.Yes | QMessageBox.No,
                QMessageBox.No,
            )
            != QMessageBox.Yes
        ):
            return
        try:
            require_workflow_write_allowed(
                self.context, WORKFLOW_NAME, "Energy feedback"
            )
            assert self.worker is not None
            self.worker.set_control_parameters(parameters)
            self.worker.set_feedback_enabled(True)
        except Exception as exc:  # noqa: BLE001
            self.event_value.setText(f"Feedback start failed: {exc}")
            self._set_status_item("loop", "BLOCKED", "danger")
            self._set_status_item("action", "Start failed", "danger")
            return
        self.safety.request_feedback(True)
        self._set_parameter_editing(False)
        self._set_manual_controls(False)
        self.feedback_start_button.setEnabled(False)
        self.feedback_stop_button.setEnabled(True)
        self._set_status_item("loop", "ARMING", "warning")
        self._set_status_item("action", "Arming feedback", "warning")
        self.event_value.setText("Feedback arming · acquiring energy-control lock")

    def stop_feedback(self) -> None:
        if self.worker is None or not self.worker.isRunning():
            self._on_feedback_state(False, "Feedback stopped")
            return
        self.worker.set_feedback_enabled(False)
        self.feedback_stop_button.setEnabled(False)
        self.event_value.setText("Feedback stop requested")

    @staticmethod
    def _actuator_target_spin(actuator: ShadowActuator) -> QDoubleSpinBox:
        spin = GuardedDoubleSpinBox()
        limit = effective_actuator_limit(actuator)
        decimals = actuator.command_precision
        resolution = actuator.command_resolution
        if resolution is not None:
            digits = -Decimal(str(resolution)).normalize().as_tuple().exponent
            decimals = min(decimals, max(0, digits))
        spin.setDecimals(decimals)
        spin.setRange(*(limit or (-sys.float_info.max, sys.float_info.max)))
        spin.setSingleStep(resolution or 0.1)
        spin.setSuffix(f" {actuator.unit}")
        return spin

    def _manual_setpoint(self, actuator: ShadowActuator, current: float) -> float | None:
        dialog = QDialog(self)
        dialog.setObjectName("manualSetpointDialog")
        dialog.setWindowTitle(f"Set {actuator.label}")
        dialog.setMinimumWidth(270)
        layout = QVBoxLayout(dialog)
        layout.addWidget(self._field_label("New setpoint"))
        spin = self._actuator_target_spin(actuator)
        spin.setValue(current)
        layout.addWidget(spin)
        buttons = QDialogButtonBox(QDialogButtonBox.Ok | QDialogButtonBox.Cancel)
        write_button = buttons.button(QDialogButtonBox.Ok)
        write_button.setText("Write Setpoint")
        write_button.setAutoDefault(False)
        buttons.button(QDialogButtonBox.Cancel).setDefault(True)
        buttons.accepted.connect(dialog.accept)
        buttons.rejected.connect(dialog.reject)
        layout.addWidget(buttons)
        spin.setFocus()
        spin.selectAll()
        try:
            return spin.value() if dialog.exec_() == QDialog.Accepted else None
        finally:
            dialog.deleteLater()

    def apply_manual_phase(self, actuator_id: str) -> None:
        if not self._manual_available():
            return
        _readback, setpoint, _button = self._phase_controls[actuator_id]
        actuator = next(
            item
            for item in self.config["control_groups"][0].actuators
            if item.id == actuator_id
        )
        if isinstance(setpoint, QLabel):
            current = _reading_value(self._latest_setpoints.get(actuator_id))
            if current is None:
                return
            target = self._manual_setpoint(actuator, current)
        else:
            target = setpoint.value()
            if QMessageBox.warning(
                self,
                "Apply Control-Knob Setpoint",
                f"Write {actuator.label} to {target:.{actuator.command_precision}f} {actuator.unit}?",
                QMessageBox.Yes | QMessageBox.No,
                QMessageBox.No,
            ) != QMessageBox.Yes:
                return
        if target is not None and self._manual_available():
            self._queue_manual_targets({actuator_id: target}, f"Manual write queued for {actuator.label}")

    def restore_initial_phases(self) -> None:
        if not self._manual_available() or len(self._initial_targets) != len(self._phase_controls):
            return
        targets = dict(self._initial_targets)
        group = self.config["control_groups"][0]
        details = "\n".join(
            f"{actuator.label} · {targets[actuator.id]:.{actuator.command_precision}f} {actuator.unit}"
            for actuator in group.actuators
        )
        if (
            QMessageBox.warning(
                self,
                "Restore Initial Control Knobs",
                f"Restore the initial control-knob values?\n\n{details}",
                QMessageBox.Yes | QMessageBox.No,
                QMessageBox.No,
            )
            != QMessageBox.Yes
        ):
            return
        if self._manual_available():
            self._queue_manual_targets(targets, "Initial control-knob restore queued")

    def _queue_manual_targets(self, targets: Mapping[str, float], message: str) -> None:
        assert self.worker is not None
        self._manual_write_pending = True
        self._refresh_write_control_state()
        self.worker.request_manual_targets(targets)
        self.event_value.setText(message)

    def _on_feedback_state(self, enabled: bool, message: str) -> None:
        if self._obsolete_worker_signal():
            return
        self._feedback_active = bool(enabled)
        self.safety.request_feedback(enabled)
        self.feedback_stop_button.setEnabled(enabled)
        self._set_parameter_editing(not enabled)
        if enabled:
            self.feedback_start_button.setEnabled(False)
            self._set_manual_controls(False)
            self._set_status_item("loop", "ON", "success")
            self._set_status_item("action", "Feedback running", "success")
        else:
            failed = "fail" in message.lower()
            self._set_status_item("loop", "OFF", "danger" if failed else "subtle")
            self._refresh_write_control_state()
            self._set_status_item(
                "action",
                "Feedback failed" if failed else "Monitoring",
                "danger" if failed else "success",
            )
        self.last_action_value.setToolTip(message)
        self.event_value.setText(message)

    def _on_protection_update(self, sampled_at: float, status: str, detail: str) -> None:
        if self._obsolete_worker_signal():
            return
        previous = self._protection_status
        if status == "OK" and previous == "OK":
            return
        if status != previous:
            self._protection_since = sampled_at
        self._protection_status = status
        clock = datetime.fromtimestamp(self._protection_since).strftime("%H:%M:%S")
        title, tone = {
            "HOLD": ("Write paused", "warning"),
            "STOPPED": ("Feedback stopped", "danger"),
            "LIMITED": ("Step limited", "warning"),
            "OK": (
                "Step within limit" if previous == "LIMITED" else "Protection recovered",
                "success",
            ),
        }[status]
        message = f"{clock} · {title}"
        if detail:
            message += f" · {detail}"
        self.protection_value.setText(message)
        if status != previous:
            self.protection_value.setProperty("tone", tone)
            self.protection_value.style().unpolish(self.protection_value)
            self.protection_value.style().polish(self.protection_value)
        self.protection_value.show()

    def _on_manual_result(self, decision: FeedbackDecision) -> None:
        if self._obsolete_worker_signal():
            return
        self._manual_write_pending = False
        if decision.state == "APPLIED":
            self.event_value.setText(f"{decision.reason} · {decision.write_detail}")
            status = (
                "Manual write confirmed"
                if decision.write_verified
                else "Manual write sent"
            )
            self._set_status_item("action", status, "success")
        elif decision.state == "SHADOW":
            self.event_value.setText(f"{decision.reason} · {decision.write_detail}")
            self._set_status_item("action", "Manual target unchanged", "subtle")
        else:
            self.event_value.setText(f"{decision.reason} · {decision.write_detail}")
            self._set_status_item("action", "Manual write HOLD", "danger")
        self._refresh_write_control_state()

    def _set_parameter_editing(self, enabled: bool) -> None:
        if not enabled and self.feedback_settings_dialog.isVisible():
            self.feedback_settings_dialog.reject()
        for spin in self._parameter_spins():
            editable = enabled and (
                spin is not self.target_energy_spin
                or (self._target_initialized and not self._reference_capture_required)
            )
            if spin is self.kp_spin:
                editable = (
                    editable
                    and self._reference_capture_required
                    and self.controller_mode_combo.currentText() == "PI"
                )
            spin.setEnabled(editable)
        self.feedback_settings_button.setEnabled(enabled)
        self.controller_mode_combo.setEnabled(
            enabled and self._reference_capture_required
        )
        self._controller_mode_changed(self.controller_mode_combo.currentText())
        self.capture_target_button.setEnabled(enabled and self._reference_capture_required and self.config.get("feedback_ready", True))

    def _set_manual_controls(self, enabled: bool) -> None:
        for actuator_id, (_label, setpoint, button) in self._phase_controls.items():
            available = enabled and _reading_value(self._latest_readbacks.get(actuator_id)) is not None
            if isinstance(setpoint, QLabel):
                available = available and _reading_value(self._latest_setpoints.get(actuator_id)) is not None
            else:
                setpoint.setEnabled(available)
            button.setEnabled(available)
        self.restore_initial_button.setEnabled(
            enabled and bool(self._phase_controls)
            and len(self._initial_targets) == len(self._phase_controls)
            and all(button.isEnabled() for _, _, button in self._phase_controls.values())
        )

    def _feedback_prerequisites_ok(self) -> bool:
        measurement = self._latest_measurement
        return bool(
            self.config["write_enabled"]
            and self.config.get("feedback_ready", True)
            and not self.safety.snapshot.feedback_requested
            and not self._manual_write_pending
            and self.config["control_groups"]
            and self.worker is not None
            and self.worker.isRunning()
            and measurement is not None
            and measurement.quality.valid
            and self._all_readbacks_valid()
            and self._all_setpoints_valid()
            and self._target_initialized
        )

    def _all_readbacks_valid(self) -> bool:
        return len(self._latest_readbacks) == len(self._phase_controls) and all(
            _reading_value(reading) is not None for reading in self._latest_readbacks.values()
        )

    def _all_setpoints_valid(self) -> bool:
        return all(
            _reading_value(self._latest_setpoints.get(actuator_id)) is not None
            for actuator_id, (_, setpoint, _) in self._phase_controls.items()
            if isinstance(setpoint, QLabel)
        )

    def _manual_available(self) -> bool:
        return bool(
            self.config["write_enabled"]
            and self.worker is not None
            and self.worker.isRunning()
            and self._all_readbacks_valid()
            and self._all_setpoints_valid()
            and not self.safety.snapshot.feedback_requested
            and not self._feedback_active
            and not self._manual_write_pending
        )

    def _refresh_write_control_state(self) -> None:
        feedback_available = (
            self._feedback_prerequisites_ok() and not self._feedback_active
        )
        self.feedback_start_button.setEnabled(feedback_available)
        self._set_manual_controls(self._manual_available())

    def toggle_plot(self) -> None:
        self._plot_enabled = not self._plot_enabled
        self.plot_toggle_button.setText(
            "Pause Plot" if self._plot_enabled else "Resume Plot"
        )
        if self._plot_enabled:
            self._draw_plot()

    def clear_plot(self) -> None:
        self._history.clear()
        self._last_plot_state = None
        self._draw_plot()
        self.event_value.setText("Plot history cleared")

    def _obsolete_worker_signal(self) -> bool:
        sender = self.sender()
        return isinstance(sender, AcquisitionThread) and sender is not self.worker

    def _on_sample(
        self,
        measurement,
        decision: FeedbackDecision,
        actuator_readbacks: Mapping[str, PVReading],
        actuator_setpoints: Mapping[str, PVReading] | None = None,
    ) -> None:
        if self._obsolete_worker_signal():
            return
        self._latest_measurement = measurement
        self._latest_readbacks = dict(actuator_readbacks)
        self._latest_setpoints = dict(actuator_setpoints or {})
        log_failure: str | None = None
        if self.logger is not None:
            try:
                self.logger.append(measurement, decision, actuator_readbacks)
            except Exception as exc:  # noqa: BLE001
                log_failure = str(exc)

        self._set_data_status(measurement)
        collecting = (
            self._feedback_active
            and measurement.quality.valid
            and decision.reason.startswith(("collecting BPM window", "collecting FIR window"))
        )
        safety = self.safety.snapshot if collecting else self.safety.observe(measurement, decision)
        if not collecting:
            if self._feedback_active:
                if safety.state == "HOLD":
                    self._set_status_item("loop", "HOLD", "warning")
                else:
                    self._set_status_item("loop", "ON", "success")
            action_tone = (
                "danger" if not measurement.quality.connected
                else "warning" if safety.state == "HOLD"
                else "success"
            )
            self._set_status_item("action", safety.state, action_tone)
            self.last_action_value.setToolTip(safety.reason)
            if not self._feedback_active:
                self.event_value.setText(f"{safety.state} · {safety.reason}")

        if (
            not self._reference_capture_required
            and not self._target_initialized
            and (
                (
                    measurement.target_mev is not None
                    and math.isfinite(measurement.target_mev)
                )
                or (
                    measurement.energy_mev is not None
                    and math.isfinite(measurement.energy_mev)
                )
            )
        ):
            initial_target = (
                measurement.target_mev
                if measurement.target_mev is not None
                and math.isfinite(measurement.target_mev)
                else measurement.energy_mev
            )
            assert initial_target is not None
            self.target_energy_spin.blockSignals(True)
            self.target_energy_spin.setValue(float(initial_target))
            self.target_energy_spin.blockSignals(False)
            self._target_initialized = True
            self.target_energy_spin.setEnabled(not self._feedback_active)
            self._push_operator_parameters()

        self.energy_metric.setText(_format_value(measurement.control_value, self.observable_unit))
        self.target_metric.setText(_format_value(measurement.control_target, self.observable_unit))
        self.error_metric.setText(_format_value(measurement.control_error, self.observable_unit))
        self._update_source_detail(measurement)

        phase_parts = []
        initial_parts = []
        groups = self.config["control_groups"]
        for actuator in groups[0].actuators if groups else ():
            actuator_id = actuator.id
            label, setpoint, _button = self._phase_controls[actuator_id]
            readback = _reading_value(actuator_readbacks.get(actuator_id))
            if readback is not None:
                self._initial_phases.setdefault(actuator_id, readback)
            label.setText(_format_actuator_value(actuator, readback))
            phase_parts.append(f"{actuator.label} {label.text()}")
            if isinstance(setpoint, QLabel):
                value = _reading_value(self._latest_setpoints.get(actuator_id))
                setpoint.setText(_format_actuator_value(actuator, value))
                if value is not None:
                    self._initial_targets.setdefault(actuator_id, value)
            elif readback is not None and actuator_id not in self._initial_targets:
                self._initial_targets[actuator_id] = readback
                setpoint.setValue(readback)
            if actuator_id in self._initial_targets:
                value_text = _format_actuator_value(actuator, self._initial_targets[actuator_id])
                initial_parts.append(value_text if len(self._phase_controls) == 1 else f"{actuator.label} {value_text}")
        if initial_parts:
            self.initial_phase_value.setText(f"{self._initial_target_label}: " + " · ".join(initial_parts))
        phase_ok = self._all_readbacks_valid() and self._all_setpoints_valid()
        self._set_status_item(
            "phase",
            "Ready" if phase_ok else "Unavailable",
            "success" if phase_ok else "danger",
        )
        self.phase_summary_value.setToolTip(" · ".join(phase_parts))
        self._refresh_write_control_state()

        self._history["time"].append(float(measurement.sampled_at))
        self._history["energy"].append(_plot_value(measurement.control_value))
        self._history["target"].append(_plot_value(measurement.control_target))
        self._history["error"].append(_plot_value(measurement.control_error))
        diagnostic_value = (
            lambda key: measurement.diagnostics.get(key)
            if measurement.quality.valid
            else None
        )
        self._history["bpm_energy.raw"].append(
            _plot_value(diagnostic_value("bpm_transport.energy_raw_mev"))
        )
        self._history["bpm_energy.reference"].append(
            _plot_value(diagnostic_value("bpm_transport.reference_energy_mev"))
        )
        for bpm_id, diagnostic_key in self._bpm_diagnostic_keys().items():
            self._history[f"bpm.{bpm_id}.x"].append(
                _plot_value(diagnostic_value(diagnostic_key))
            )
        was_hold = self._last_plot_state == "HOLD"
        is_hold = safety.state == "HOLD"
        self._history["event.applied"].append(
            _plot_value(
                measurement.control_error if decision.state == "APPLIED" else None
            )
        )
        self._history["event.hold"].append(
            _plot_value(
                measurement.control_error if is_hold and not was_hold else None
            )
        )
        self._history["event.recovered"].append(
            _plot_value(
                measurement.control_error if was_hold and not is_hold else None
            )
        )
        self._last_plot_state = safety.state
        commands = {command.actuator_id: command for command in decision.commands}
        for actuator in groups[0].actuators if groups else ():
            current = actuator_readbacks.get(actuator.id)
            origin = self._initial_phases.get(actuator.id)
            readback_delta = (
                cyclic_delta(
                    float(current.value),
                    origin,
                    period=actuator.cyclic_period,
                )
                if actuator.cyclic_period is not None
                and current is not None
                and current.connected
                and current.value is not None
                and math.isfinite(current.value)
                and origin is not None
                else float(current.value) - origin
                if current is not None
                and current.connected
                and current.value is not None
                and math.isfinite(current.value)
                and origin is not None
                else None
            )
            command = (
                commands.get(actuator.id) if decision.state == "APPLIED" else None
            )
            command_origin = self._initial_targets.get(actuator.id)
            command_delta = None
            if command is not None and command_origin is not None:
                if actuator.cyclic_period is None:
                    command_delta = command.proposed - command_origin
                else:
                    command_delta = cyclic_delta(
                        command.proposed, command_origin, period=actuator.cyclic_period
                    )
            self._history[f"actuator.{actuator.id}.readback_delta"].append(
                _plot_value(readback_delta)
            )
            self._history[f"actuator.{actuator.id}.command_delta"].append(
                _plot_value(command_delta)
            )

        if decision.state == "APPLIED":
            self.event_value.setText(f"APPLIED · {decision.write_detail}")
            self._set_status_item("action", "Applied", "success")
            self.last_action_value.setToolTip(decision.write_detail or decision.reason)
        if log_failure is not None:
            self.event_value.setText(f"Log failure: {log_failure}")
            self._set_status_item("action", "Log failed", "danger")
            self.last_action_value.setToolTip(log_failure)
        now = time.monotonic()
        if self._plot_enabled and now - self._last_plot_at >= float(
            self.config["runtime"]["plot_period_s"]
        ):
            self._last_plot_at = now
            self._draw_plot()

    def _on_startup_failed(self, message: str) -> None:
        if self._obsolete_worker_signal():
            return
        self._set_status_item("data", "Disconnected", "danger")
        self.data_status_value.setToolTip(message)
        self._set_status_item("loop", "OFF", "subtle")
        self._set_status_item("phase", "Unavailable", "danger")
        self._set_status_item("action", "Start failed", "danger")
        self.last_action_value.setToolTip(message)
        self.event_value.setText(f"Start failed: {message}")
        self.safety.fail(message)
        if self.logger is not None:
            self.logger.close("failed")
            self.logger = None

    def _on_provider_ready(self, metadata: object) -> None:
        if self._obsolete_worker_signal():
            return
        details = dict(metadata)
        if self.logger is not None:
            self.logger.set_measurement_runtime_metadata(details)
        if details and self.config["measurement_kind"] == "bpm_transport":
            self.source_detail_value.setVisible(True)
            quadrupoles = ", ".join(details.get("quadrupoles", ()))
            self.source_detail_value.setText(
                f"Model ready · {details.get('model_line', '—')} · {quadrupoles}"
            )
        elif details.get("sample_identity") == "bpm_monitor_event":
            self.source_detail_value.setVisible(True)
            self.source_detail_value.setText(
                self.config["feedback_block_reason"] if not self.config.get("feedback_ready", True)
                else "BPM monitor events define samples · EPICS timestamps diagnostic only"
            )
            self.source_detail_value.setToolTip(
                "Connection, read errors and finite values remain enforced. Repeated "
                "cached monitor samples do not advance the BPM window."
            )

    def _update_source_detail(self, measurement: object) -> None:
        if self.config["measurement_kind"] == "bpm_dispersion":
            self.source_detail_value.setVisible(True)
            self.source_detail_value.setText(
                self.config["feedback_block_reason"] if not self.config.get("feedback_ready", True)
                else "BPM monitor events define samples · EPICS timestamps diagnostic only"
            )
            self.source_detail_value.setToolTip(measurement.quality.reason)
            return
        if self.config["measurement_kind"] != "bpm_transport":
            self.source_detail_value.setVisible(False)
            self.source_detail_value.setText("")
            self.source_detail_value.setToolTip("")
            return
        self.source_detail_value.setVisible(True)
        diagnostics = measurement.diagnostics
        fields = [
            "BPM model ready",
            f"E0 {_format_value(diagnostics.get('bpm_transport.reference_energy_mev'), 'MeV')}",
            f"raw ΔE {_format_value(diagnostics.get('bpm_transport.delta_energy_mev'), 'MeV')}",
            f"skew {_format_value(diagnostics.get('bpm_transport.timestamp_skew_s'), 's')}",
        ]
        fields.extend(
            f"{bpm_id} {_format_value(diagnostics.get(f'bpm_transport.{bpm_id}.x_mm'), 'mm')}"
            for bpm_id in ("BPM21", "BPM22", "BPM23")
        )
        self.source_detail_value.setText(" · ".join(fields))
        self.source_detail_value.setToolTip(measurement.quality.reason)

    def _on_worker_finished(self) -> None:
        if self._obsolete_worker_signal():
            return
        self.worker = None
        if self.logger is not None:
            self.logger.close()
            self.logger = None
        self._feedback_active = False
        self._manual_write_pending = False
        self.safety.request_feedback(False)
        self.start_button.setEnabled(True)
        self.stop_button.setEnabled(False)
        self.feedback_start_button.setEnabled(False)
        self.feedback_stop_button.setEnabled(False)
        self.energy_source_combo.setEnabled(True)
        self.feedback_mode_combo.setEnabled(True)
        self._set_timing_editing(True)
        self._set_parameter_editing(True)
        self._set_manual_controls(False)

    def _draw_plot(self) -> None:
        theme = self._theme()["mpl"]
        self.figure.patch.set_facecolor(theme["figure"])
        axes = self._plot_axes()
        action_window_ready = False
        action_window = 0.0
        deadband = 0.0
        visible_error_values: list[float] = []
        for axis in axes:
            axis.clear()
            axis.set_facecolor(theme["axes"])
            axis.grid(True, color=theme["grid"], alpha=0.65, linewidth=0.7)
            axis.tick_params(colors=theme["text"], labelsize=9)
            for spine in axis.spines.values():
                spine.set_color(theme["spine"])
        view = (
            self.plot_view_combo.currentText()
            if hasattr(self, "plot_view_combo")
            else "Feedback"
        )
        if self.error_axis is not None:
            groups = tuple(self.config["control_groups"])
            action_window_ready = not (
                self.config["measurement_kind"] == "bpm_dispersion"
                and not self.config.get("feedback_ready", False)
            )
            deadband = groups[0].deadband_mev if groups else 0.0
            action_window = (
                float(self._committed_feedback_settings["action_window_mev"])
                if hasattr(self, "_committed_feedback_settings")
                else groups[0].action_window_mev
                if groups
                else 0.0
            )
        timestamps = list(self._history.get("time", ()))
        if timestamps:
            duration_s = PLOT_RANGE_SECONDS.get(
                self.plot_range_combo.currentText()
                if hasattr(self, "plot_range_combo")
                else "30 min"
            )
            start = (
                0
                if duration_s is None
                else bisect_left(timestamps, timestamps[-1] - duration_s)
            )
            indices = _decimated_indices(
                list(range(start, len(timestamps))),
                list(self._history.get("error", ())),
                MAX_RENDERED_PLOT_POINTS,
            )
            mode = self.plot_axis_combo.currentText()
            if mode == "Index":
                x_values = indices
            elif mode == "Clock":
                x_values = [
                    datetime.fromtimestamp(timestamps[index]) for index in indices
                ]
            else:
                origin = timestamps[0]
                x_values = [timestamps[index] - origin for index in indices]

            def values(key: str) -> list[float]:
                series = list(self._history.get(key, ()))
                return [
                    series[index] if index < len(series) else math.nan
                    for index in indices
                ]

            if self.energy_axis is not None:
                fir_source = self.config["measurement_kind"] == "bpm_dispersion"
                self.energy_axis.plot(
                    x_values,
                    values("energy"),
                    label="Measured q" if fir_source else "Filtered Energy",
                    color=theme["energy"],
                )
                if self.config["measurement_kind"] == "bpm_transport":
                    self.energy_axis.plot(
                        x_values,
                        values("bpm_energy.raw"),
                        label="Raw BPM Energy",
                        color=theme["info"] if "info" in theme else theme["target"],
                        alpha=0.65,
                    )
                    self.energy_axis.plot(
                        x_values,
                        values("bpm_energy.reference"),
                        label="E0 (LINAC_ENERGY)",
                        color=theme["target"],
                        linestyle="--",
                    )
                if view == "Full Detail":
                    self.energy_axis.plot(
                        x_values,
                        values("target"),
                        label="Target q" if fir_source else "Target Energy",
                        color=theme["target"],
                    )
            if self.bpm_axis is not None:
                bpm_colors = (
                    theme["energy"],
                    theme["phase1"],
                    theme["phase2"],
                )
                for bpm_id, color in zip(
                    self._bpm_diagnostic_keys(), bpm_colors
                ):
                    self.bpm_axis.plot(
                        x_values,
                        values(f"bpm.{bpm_id}.x"),
                        label=bpm_id,
                        color=color,
                    )
            if self.error_axis is not None:
                error_label = (
                    "q − target"
                    if self.config["measurement_kind"] == "bpm_dispersion"
                    else "Measured − Target"
                )
                visible_error_values = values("error")
                self.error_axis.plot(
                    x_values,
                    visible_error_values,
                    label=error_label,
                    color=theme["error"],
                )
                event_specs = (
                    ("event.applied", "APPLIED", "o", "event_applied"),
                    ("event.hold", "HOLD", "x", "event_hold"),
                    ("event.recovered", "Recovered", "^", "event_recovered"),
                )
                for key, label, marker, color_key in event_specs:
                    event_values = values(key)
                    event_x = [
                        x_value
                        for x_value, value in zip(x_values, event_values)
                        if math.isfinite(value)
                    ]
                    event_y = [
                        value for value in event_values if math.isfinite(value)
                    ]
                    if event_x:
                        self.error_axis.scatter(
                            event_x,
                            event_y,
                            label=label,
                            marker=marker,
                            color=theme[color_key],
                            s=28,
                            zorder=5,
                        )
            if self.actuator_axis is not None:
                colors = (theme["phase1"], theme["phase2"])
                groups = tuple(self.config["control_groups"])
                for color, actuator in zip(
                    colors, groups[0].actuators if groups else ()
                ):
                    self.actuator_axis.plot(
                        x_values,
                        values(f"actuator.{actuator.id}.readback_delta"),
                        label=f"{actuator.label} Δ readback",
                        color=color,
                    )
                    self.actuator_axis.plot(
                        x_values,
                        values(f"actuator.{actuator.id}.command_delta"),
                        label=f"{actuator.label} Δ setpoint",
                        color=color,
                        linestyle="None",
                        marker="o",
                        markerfacecolor="none",
                        markeredgecolor=color,
                        markeredgewidth=1.2,
                        markersize=5,
                    )
        if self.error_axis is not None:
            # Plot data first so reference artists cannot seed numeric X limits
            # before Matplotlib establishes the Clock axis's date coordinates.
            if deadband > 0:
                self.error_axis.axhspan(
                    -deadband,
                    deadband,
                    color=theme["deadband"],
                    alpha=0.18,
                    label="Deadband",
                )
            self.error_axis.axhline(
                0.0,
                color=theme["text"],
                linewidth=0.8,
                alpha=0.8,
                label="Zero",
            )
            usable_action_window = (
                action_window
                if action_window_ready
                and math.isfinite(action_window)
                and action_window > 0
                else 0.0
            )
            error_limits, show_action_window = _error_axis_limits(
                visible_error_values,
                action_window=usable_action_window,
                deadband=deadband,
                full_window=(
                    hasattr(self, "plot_scale_combo")
                    and self.plot_scale_combo.currentText() == "Full Window"
                ),
            )
            if usable_action_window > 0:
                action_window_label = (
                    f"Action window ±{usable_action_window:g} {self.observable_unit}"
                )
                if show_action_window:
                    self.error_axis.axhspan(
                        -usable_action_window,
                        usable_action_window,
                        color=theme["action_window"],
                        alpha=0.045,
                        label=action_window_label,
                    )
                    self.error_axis.axhline(
                        usable_action_window,
                        color=theme["action_window"],
                        linewidth=0.8,
                        linestyle="--",
                    )
                    self.error_axis.axhline(
                        -usable_action_window,
                        color=theme["action_window"],
                        linewidth=0.8,
                        linestyle="--",
                    )
                else:
                    self.error_axis.text(
                        0.01,
                        0.98,
                        action_window_label,
                        transform=self.error_axis.transAxes,
                        color=theme["action_window"],
                        fontsize=8,
                        horizontalalignment="left",
                        verticalalignment="top",
                        bbox={
                            "facecolor": theme["legend"],
                            "edgecolor": theme["spine"],
                            "alpha": 0.85,
                            "pad": 2,
                        },
                        zorder=6,
                    )
            self.error_axis.set_ylim(*error_limits)
        if self.energy_axis is not None:
            if self.config["measurement_kind"] == "bpm_dispersion":
                energy_axis_label = (
                    f"{self.observable_label} Tracking [{self.observable_unit}]"
                )
            else:
                energy_axis_label = (
                    "Energy Tracking [MeV]"
                    if view == "Full Detail"
                    else "Measured Energy [MeV]"
                )
            self.energy_axis.set_ylabel(energy_axis_label, color=theme["text"])
        if self.error_axis is not None:
            error_axis_label = (
                f"{self.observable_label} Error [{self.observable_unit}]"
                if self.config["measurement_kind"] == "bpm_dispersion"
                else "Feedback Error [MeV]"
            )
            self.error_axis.set_ylabel(error_axis_label, color=theme["text"])
        if self.bpm_axis is not None:
            self.bpm_axis.set_ylabel("BPM X [mm]", color=theme["text"])
        if self.actuator_axis is not None:
            groups = tuple(self.config["control_groups"])
            actuators = groups[0].actuators if groups else ()
            if actuators and all(actuator.unit == "deg" for actuator in actuators):
                actuator_axis_label = "Phase Correction [deg]"
            elif len(actuators) == 1:
                actuator_axis_label = (
                    f"{actuators[0].label} Change [{actuators[0].unit}]"
                )
            else:
                units = "/".join(dict.fromkeys(item.unit for item in actuators))
                actuator_axis_label = f"Control Knob Change [{units}]"
            self.actuator_axis.set_ylabel(actuator_axis_label, color=theme["text"])
        mode = self.plot_axis_combo.currentText()
        bottom_axis = axes[-1]
        if mode == "Clock":
            bottom_axis.xaxis.set_major_locator(mdates.AutoDateLocator())
            bottom_axis.xaxis.set_major_formatter(
                mdates.DateFormatter("%H:%M:%S")
            )
            x_label = "Clock time"
        elif mode == "Index":
            bottom_axis.xaxis.set_major_locator(AutoLocator())
            bottom_axis.xaxis.set_major_formatter(ScalarFormatter())
            x_label = "Sample index"
        else:
            bottom_axis.xaxis.set_major_locator(AutoLocator())
            bottom_axis.xaxis.set_major_formatter(ScalarFormatter())
            x_label = "Elapsed time [s]"
        bottom_axis.set_xlabel(x_label, color=theme["text"])
        for axis in axes[:-1]:
            axis.tick_params(labelbottom=False)
        for axis in axes:
            handles, _labels = axis.get_legend_handles_labels()
            if handles:
                legend = axis.legend(loc="upper right", fontsize=8)
                legend.get_frame().set_facecolor(theme["legend"])
                legend.get_frame().set_edgecolor(theme["spine"])
                for text in legend.get_texts():
                    text.set_color(theme["text"])
        self.canvas.draw_idle()

    def _plot_axes(self):
        return tuple(
            axis
            for axis in (
                self.energy_axis,
                self.error_axis,
                self.bpm_axis,
                self.actuator_axis,
            )
            if axis is not None
        )

    def closeEvent(self, event) -> None:  # noqa: N802 - Qt API
        self.stop_acquisition()
        event.accept()


def _plot_value(value: float | None) -> float:
    return math.nan if value is None else float(value)


def _error_axis_limits(
    error_values: list[float],
    *,
    action_window: float,
    deadband: float,
    full_window: bool,
) -> tuple[tuple[float, float], bool]:
    finite_errors = [abs(value) for value in error_values if math.isfinite(value)]
    maximum_error = max(finite_errors, default=0.0)
    valid_action_window = math.isfinite(action_window) and action_window > 0
    show_action_window = valid_action_window and (
        full_window
        or maximum_error >= ACTION_WINDOW_AUTO_EXPAND_FRACTION * action_window
    )
    deadband_extent = abs(deadband) if math.isfinite(deadband) else 0.0
    if show_action_window:
        half_range = max(action_window * 1.05, maximum_error * 1.15)
    else:
        minimum_range = 0.05
        half_range = max(
            minimum_range,
            maximum_error * 1.15,
            deadband_extent * 1.10,
        )
    return (-half_range, half_range), show_action_window


def _decimated_indices(
    indices: list[int],
    primary_values: list[float],
    max_points: int,
) -> list[int]:
    """Bound rendering while preserving local extrema of the primary trace."""

    if len(indices) <= max_points:
        return indices
    bucket_count = max(1, (max_points - 2) // 2)
    bucket_size = max(1, math.ceil(len(indices) / bucket_count))
    selected = {indices[0], indices[-1]}
    for offset in range(0, len(indices), bucket_size):
        bucket = indices[offset : offset + bucket_size]
        finite = [
            index
            for index in bucket
            if index < len(primary_values)
            and math.isfinite(primary_values[index])
        ]
        if not finite:
            selected.add(bucket[0])
            continue
        selected.add(min(finite, key=primary_values.__getitem__))
        selected.add(max(finite, key=primary_values.__getitem__))
    return sorted(selected)


def _format_value(value: float | None, unit: str) -> str:
    if value is None:
        return "—" if not unit else f"— {unit}"
    suffix = f" {unit}" if unit else ""
    return f"{float(value):.4f}{suffix}"


def _reading_value(reading: PVReading | None) -> float | None:
    if reading is not None and reading.connected and reading.value is not None and math.isfinite(reading.value):
        return float(reading.value)
    return None


def _format_actuator_value(actuator: ShadowActuator, value: float | None) -> str:
    return "—" if value is None else f"{value:.{actuator.command_precision}f} {actuator.unit}"


def main() -> int:
    app = QApplication(sys.argv)
    try:
        context = load_app_context(WORKFLOW_NAME)
        window = EnergyFeedbackWindow(context)
    except Exception as exc:  # noqa: BLE001
        QMessageBox.critical(None, "Energy Feedback unavailable", str(exc))
        return 2
    install_qt_window_raise_handler(window)
    window.show()
    return app.exec_()


if __name__ == "__main__":
    raise SystemExit(main())
