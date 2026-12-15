"""Validation helpers for the generic energy-feedback workflow."""

from __future__ import annotations

import copy
import math
from collections.abc import Mapping, Sequence
from typing import Any

from .models import MachineProfile, MachineProfileError


WORKFLOW_NAME = "energy_feedback"

_BPM_DISPERSION_RUNTIME_DEFAULTS = {
    "plot_period_s": 1.0,
    "connection_timeout_s": 2.0,
    "stale_timeout_s": 3.0,
}
_BPM_DISPERSION_VERIFICATION_DEFAULTS = {
    "poll_interval_s": 0.05,
    "command_precision": 3,
    "verify_readback": True,
}
_BPM_DISPERSION_CONTROL_DEFAULTS = {
    "sample_period_s": {"label": "Sample period", "decimals": 1},
    "control_period_s": {"label": "Control period", "decimals": 1},
    "target": {"decimals": 4},
    "gain": {"label": "ki", "decimals": 4},
    "kp": {"label": "kp", "decimals": 4},
    "max_knob_step": {"label": "Step limit", "decimals": 3},
    "action_window": {"label": "q action range", "decimals": 3},
    "max_session_delta": {"label": "Session limit", "decimals": 3},
}
_BPM_DISPERSION_OBSERVABLE_DEFAULTS = {
    "label": "FIR Energy Proxy q",
    "unit": "mm",
    "valid_range": [-1000.0, 1000.0],
}
_BPM_DISPERSION_OPERATOR_CONTROL_DEFAULTS = {
    "sample_period_s": [0.1, 1.0],
    "control_period_s": [1.0, 60.0],
    "target": [-1000.0, 1000.0],
    "gain": [0.0, 1.0],
    "kp": [0.0, 1.0],
    "max_knob_step": [0.001, 0.5],
    "action_window": [0.001, 1000.0],
    "max_session_delta": [0.01, 3.0],
}


def resolve_energy_feedback_workflow(profile: MachineProfile) -> dict[str, Any]:
    workflow = profile.workflows.get(WORKFLOW_NAME)
    if not isinstance(workflow, Mapping):
        raise MachineProfileError(
            f"Machine profile {profile.machine.id!r} does not configure {WORKFLOW_NAME!r}."
        )
    resolved = _normalize_energy_feedback_workflow(profile, workflow)
    validate_energy_feedback_workflow(profile, resolved)
    return resolved


def _normalize_energy_feedback_workflow(
    profile: MachineProfile,
    raw_workflow: Mapping[str, Any],
) -> dict[str, Any]:
    """Expand the compact FIR profile into the existing runtime schema."""

    workflow = copy.deepcopy(dict(raw_workflow))
    workflow = _expand_compact_bpm_dispersion_workflow(profile, workflow)
    measurement = workflow.get("measurement")
    if (
        not isinstance(measurement, Mapping)
        or measurement.get("kind") != "bpm_dispersion"
    ):
        return workflow

    measurement = dict(measurement)
    workflow["measurement"] = measurement
    measurement.setdefault("capabilities", ["energy_proxy"])
    geometry = measurement.get("geometry")
    if isinstance(geometry, Mapping) and "bpm_elements" not in measurement:
        upstream = geometry.get("upstream_bpms")
        dispersive = geometry.get("dispersive_bpm")
        if (
            isinstance(upstream, Sequence)
            and not isinstance(upstream, (str, bytes))
            and dispersive is not None
        ):
            measurement["bpm_elements"] = [*upstream, dispersive]

    measurement_id = measurement.get("id", "fir_bpm_dispersion")
    measurement.setdefault("id", measurement_id)
    workflow.setdefault("default_measurement_source", measurement_id)
    workflow.setdefault("measurement_alternatives", [])
    workflow.setdefault(
        "pulse", {"marker": None, "require_marker_for_write": False}
    )
    recording = workflow.get("recording")
    if recording is None:
        workflow["recording"] = {"additional_signals": []}
    elif isinstance(recording, Mapping):
        recording = dict(recording)
        recording.setdefault("additional_signals", [])
        workflow["recording"] = recording

    controller = workflow.get("controller")
    if isinstance(controller, Mapping):
        controller = dict(controller)
        workflow["controller"] = controller
        controller.setdefault("mode", "I")
        controller.setdefault("kp", 0.0)
        controller.setdefault("window_aggregation", "median")
        controller.setdefault("require_reference_capture", True)

    groups = workflow.get("control_groups")
    actuator = None
    if (
        isinstance(groups, Sequence)
        and not isinstance(groups, (str, bytes))
        and len(groups) == 1
        and isinstance(groups[0], Mapping)
    ):
        group = dict(groups[0])
        workflow["control_groups"] = [group]
        group.setdefault("label", group.get("id", "Control actuator"))
        if isinstance(controller, Mapping) and "ki" in controller:
            group.setdefault("loop_gain", controller["ki"])
        group.setdefault("deadband", 0.0)
        actuators = group.get("actuators")
        if (
            isinstance(actuators, Sequence)
            and not isinstance(actuators, (str, bytes))
            and len(actuators) == 1
            and isinstance(actuators[0], Mapping)
        ):
            actuator = dict(actuators[0])
            group["actuators"] = [actuator]
            actuator.setdefault(
                "label", actuator.get("id", "Control actuator")
            )
            actuator.setdefault("coefficient", 1.0)
            if "max_step" in actuator:
                group.setdefault("max_knob_step", actuator["max_step"])

    safety = workflow.get("safety")
    if isinstance(safety, Mapping):
        workflow["safety"] = _normalize_bpm_dispersion_safety(
            profile, safety, actuator
        )

    verification = workflow.get("write_verification")
    if isinstance(verification, Mapping):
        verification = dict(verification)
        workflow["write_verification"] = verification
        for key, value in _BPM_DISPERSION_VERIFICATION_DEFAULTS.items():
            verification.setdefault(key, value)

    runtime = workflow.get("runtime")
    if isinstance(runtime, Mapping):
        runtime = dict(runtime)
        workflow["runtime"] = runtime
        for key, value in _BPM_DISPERSION_RUNTIME_DEFAULTS.items():
            runtime.setdefault(key, value)

    controls = workflow.get("operator_controls")
    if isinstance(controls, Mapping):
        controls = dict(controls)
        workflow["operator_controls"] = controls
        for key, defaults in _BPM_DISPERSION_CONTROL_DEFAULTS.items():
            raw_spec = controls.get(key)
            if (
                isinstance(raw_spec, Sequence)
                and not isinstance(raw_spec, (str, bytes))
                and len(raw_spec) == 2
            ):
                spec = {"minimum": raw_spec[0], "maximum": raw_spec[1]}
            elif isinstance(raw_spec, Mapping):
                spec = dict(raw_spec)
            else:
                continue
            for default_key, default_value in defaults.items():
                spec.setdefault(default_key, default_value)
            controls[key] = spec

        if actuator is not None and "actuator_ratio" not in controls:
            coefficient = float(actuator.get("coefficient", 1.0))
            magnitude = abs(coefficient)
            controls["actuator_ratio"] = {
                "label": "coefficient",
                "actuator": str(actuator.get("id", "actuator")),
                "sign": -1 if coefficient < 0 else 1,
                "minimum": magnitude,
                "maximum": magnitude + 1e-6,
                "decimals": 6,
                "hidden": True,
            }
    return workflow


def _expand_compact_bpm_dispersion_workflow(
    profile: MachineProfile,
    workflow: dict[str, Any],
) -> dict[str, Any]:
    """Translate the single-HV FIR syntax to the generic runtime schema."""

    if "actuator" not in workflow and "feedback" not in workflow:
        return workflow

    measurement = _mapping(profile, workflow.get("measurement"), "measurement")
    if measurement.get("kind") != "bpm_dispersion":
        _fail(profile, "compact actuator/feedback syntax requires bpm_dispersion")

    conflicting = [
        key
        for key in (
            "control_groups",
            "controller",
            "operator_controls",
            "runtime",
            "logging",
        )
        if key in workflow
    ]
    if conflicting:
        _fail(
            profile,
            "compact actuator/feedback syntax cannot be mixed with "
            + ", ".join(conflicting),
        )

    actuator_config = _mapping(profile, workflow.get("actuator"), "actuator")
    feedback = _mapping(profile, workflow.get("feedback"), "feedback")
    safety_config = _mapping(profile, workflow.get("safety"), "safety")
    verification_config = _mapping(
        profile,
        workflow.get("write_verification"),
        "write_verification",
    )

    upstream = list(
        _sequence(
            profile,
            measurement.get("upstream_bpms"),
            "measurement.upstream_bpms",
        )
    )
    dispersive = _text(
        profile,
        measurement.get("dispersive_bpm"),
        "measurement.dispersive_bpm",
    )
    bpm_elements = [*upstream, dispersive]
    measurement_id = "fir_bpm_dispersion"
    calibration_config = _mapping(
        profile,
        measurement.get("calibration"),
        "measurement.calibration",
    )
    status = _text(
        profile,
        calibration_config.get("status"),
        "measurement.calibration.status",
    )
    if status not in {"ready", "pending"}:
        _fail(profile, "measurement.calibration.status must be 'ready' or 'pending'")
    orbit_subtraction = _mapping(
        profile,
        calibration_config.get("orbit_subtraction"),
        "measurement.calibration.orbit_subtraction",
    )

    beam_present = _mapping(
        profile,
        safety_config.get("beam_present"),
        "safety.beam_present",
    )
    rf_phase_elements = _mapping(
        profile,
        safety_config.get("rf_phase_elements"),
        "safety.rf_phase_elements",
    )

    element_id = _text(profile, actuator_config.get("element"), "actuator.element")
    try:
        element = profile.get_element(element_id)
    except MachineProfileError as exc:
        _fail(profile, f"actuator references unknown element {element_id!r}: {exc}")
    setpoint = "voltage_set"
    readback = "voltage_readback"
    setpoint_limit = element.limits.get(setpoint, {})
    unit = setpoint_limit.get("unit") if isinstance(setpoint_limit, Mapping) else None
    if not isinstance(unit, str) or not unit.strip():
        _fail(profile, f"actuator {element_id!r} does not define the {setpoint} unit")

    actuator_id = element_id.lower()
    actuator_label = element_id.replace("_", " ").title().replace("Hv", "HV")
    expanded = {
        key: copy.deepcopy(value)
        for key, value in workflow.items()
        if key not in {"actuator", "feedback"}
    }
    expanded["measurement"] = {
        "id": measurement_id,
        "kind": "bpm_dispersion",
        "label": "FIR " + "/".join(bpm_elements),
        "capabilities": ["energy_proxy"],
        "observable": copy.deepcopy(_BPM_DISPERSION_OBSERVABLE_DEFAULTS),
        "geometry": {
            "upstream_bpms": upstream,
            "dispersive_bpm": dispersive,
        },
        "bpm_elements": bpm_elements,
        "fct": {
            "element": _text(
                profile,
                beam_present.get("element"),
                "safety.beam_present.element",
            ),
            "channel": "sum",
            "unit": "a.u.",
        },
        "calibration": {
            "ready": status == "ready",
            "version": calibration_config.get("version"),
            "a": orbit_subtraction.get("a"),
            "b": orbit_subtraction.get("b"),
            "response_q_mm_per_kv": calibration_config.get(
                "hv_response_mm_per_kv"
            ),
            "fct_min": beam_present.get("minimum"),
            "q_action_range_mm": feedback.get("action_range_mm"),
        },
    }
    expanded["control_groups"] = [
        {
            "id": actuator_id,
            "label": actuator_label,
            "actuators": [
                {
                    "id": actuator_id,
                    "label": actuator_label,
                    "element": element_id,
                    "setpoint": setpoint,
                    "readback": readback,
                    "coefficient": 1.0,
                    "unit": unit,
                    "max_step": feedback.get("max_step_kv"),
                    "max_session_delta": feedback.get("max_session_delta_kv"),
                    "verify_tolerance": verification_config.get(
                        "readback_tolerance_kv"
                    ),
                    "command_resolution": actuator_config.get(
                        "command_resolution"
                    ),
                    "command_basis": "setpoint",
                }
            ],
        }
    ]
    expanded["controller"] = {
        "ki": feedback.get("ki"),
        "control_period_s": feedback.get("control_period_s"),
    }
    expanded["safety"] = {
        "rf_phase_elements": copy.deepcopy(dict(rf_phase_elements)),
        "phase_limit_deg": safety_config.get("phase_limit_deg"),
        "hv_readback_tolerance_kv": safety_config.get(
            "setpoint_readback_tolerance_kv"
        ),
    }
    expanded["write_verification"] = {
        "timeout_s": verification_config.get("timeout_s"),
        "verify_readback": verification_config.get("verify_readback", True),
    }
    expanded["operator_controls"] = copy.deepcopy(
        _BPM_DISPERSION_OPERATOR_CONTROL_DEFAULTS
    )
    expanded["runtime"] = {
        "sample_period_s": feedback.get("sample_period_s"),
        "max_history_points": 36000,
    }
    expanded["logging"] = {
        "file_prefix": f"{profile.machine.id}_fir_energy_feedback",
        "flush_every_n_rows": 10,
    }
    return expanded


def _normalize_bpm_dispersion_safety(
    profile: MachineProfile,
    raw_safety: Mapping[str, Any],
    actuator: Mapping[str, Any] | None,
) -> dict[str, Any]:
    safety = copy.deepcopy(dict(raw_safety))
    if actuator is not None:
        element = actuator.get("element")
        setpoint = actuator.get("setpoint")
        readback = actuator.get("readback")
        unit = actuator.get("unit")
        safety["hv"] = {
            "setpoint": {"element": element, "channel": setpoint, "unit": unit},
            "readback": {"element": element, "channel": readback, "unit": unit},
        }

    phase_elements = safety.pop("rf_phase_elements", None)
    if isinstance(phase_elements, Mapping):
        safety["rf_channels"] = [
            {
                "id": str(channel_id),
                "label": str(channel_id).upper(),
                "phase": {
                    "element": str(element_id),
                    "channel": "phase_readback",
                    "unit": "deg",
                },
            }
            for channel_id, element_id in phase_elements.items()
        ]

    limits = dict(safety.get("limits") or {})
    for key in ("hv_readback_tolerance_kv", "phase_limit_deg"):
        if key in safety:
            limits[key] = safety.pop(key)
    safety["limits"] = limits

    safety.setdefault("id", f"{profile.machine.id}_energy_feedback")
    safety.setdefault("reference_capture", {"mode": "set_current_as_target"})
    channels = safety.get("rf_channels")
    if isinstance(channels, Sequence) and not isinstance(channels, (str, bytes)):
        safety["rf_channels"] = [
            {
                key: copy.deepcopy(channel[key])
                for key in ("id", "label", "phase")
                if key in channel
            }
            for channel in channels
            if isinstance(channel, Mapping)
        ]
    safety.pop("default_feedback_channel", None)
    limits.pop("amplitude_ratio_limit_rel", None)
    limits.pop("feedback_amplitude_range_rel", None)
    limits.pop("hv_range_kv", None)
    limits.setdefault("require_valid_pv", True)
    limits.setdefault("hold_on_fault", True)
    phase_limit = limits.get("phase_limit_deg")
    channels = safety.get("rf_channels")
    if isinstance(phase_limit, (int, float)) and isinstance(channels, Sequence):
        limits["phase_limit_deg"] = {
            str(channel.get("id")): phase_limit
            for channel in channels
            if isinstance(channel, Mapping) and channel.get("id") is not None
        }
    return safety


def _fail(profile: MachineProfile, message: str) -> None:
    raise MachineProfileError(
        f"Invalid {WORKFLOW_NAME!r} workflow for machine {profile.machine.id!r}: {message}"
    )


def _mapping(profile: MachineProfile, value: Any, name: str) -> Mapping[str, Any]:
    if not isinstance(value, Mapping):
        _fail(profile, f"{name} must be an object")
    return value


def _sequence(profile: MachineProfile, value: Any, name: str) -> Sequence[Any]:
    if not isinstance(value, Sequence) or isinstance(value, (str, bytes)):
        _fail(profile, f"{name} must be an array")
    return value


def _number(
    profile: MachineProfile,
    value: Any,
    name: str,
    *,
    positive: bool = False,
    nonnegative: bool = False,
) -> float:
    if isinstance(value, bool):
        _fail(profile, f"{name} must be a finite number")
    try:
        result = float(value)
    except (TypeError, ValueError):
        _fail(profile, f"{name} must be a finite number")
    if not math.isfinite(result):
        _fail(profile, f"{name} must be a finite number")
    if positive and result <= 0:
        _fail(profile, f"{name} must be greater than zero")
    if nonnegative and result < 0:
        _fail(profile, f"{name} must not be negative")
    return result


def _integer(profile: MachineProfile, value: Any, name: str, *, positive: bool = False) -> int:
    if isinstance(value, bool):
        _fail(profile, f"{name} must be an integer")
    try:
        result = int(value)
    except (TypeError, ValueError):
        _fail(profile, f"{name} must be an integer")
    if result != value:
        _fail(profile, f"{name} must be an integer")
    if positive and result <= 0:
        _fail(profile, f"{name} must be greater than zero")
    return result


def _text(profile: MachineProfile, value: Any, name: str) -> str:
    if not isinstance(value, str) or not value.strip():
        _fail(profile, f"{name} must be a non-empty string")
    return value.strip()


def _range(profile: MachineProfile, value: Any, name: str) -> tuple[float, float]:
    values = _sequence(profile, value, name)
    if len(values) != 2:
        _fail(profile, f"{name} must contain [minimum, maximum]")
    low = _number(profile, values[0], f"{name}[0]")
    high = _number(profile, values[1], f"{name}[1]")
    if low >= high:
        _fail(profile, f"{name} minimum must be less than maximum")
    return low, high


def _operator_range(
    profile: MachineProfile,
    raw: Any,
    name: str,
    *,
    positive: bool = False,
) -> tuple[float, float]:
    spec = _mapping(profile, raw, name)
    low = _number(
        profile,
        spec.get("minimum"),
        f"{name}.minimum",
        positive=positive,
    )
    high = _number(
        profile,
        spec.get("maximum"),
        f"{name}.maximum",
        positive=positive,
    )
    if low >= high:
        _fail(profile, f"{name} minimum must be less than maximum")
    decimals = _integer(
        profile,
        spec.get("decimals", 3),
        f"{name}.decimals",
    )
    if not 0 <= decimals <= 6:
        _fail(profile, f"{name}.decimals must be between 0 and 6")
    if "label" in spec:
        _text(profile, spec["label"], f"{name}.label")
    return low, high


def _signal(
    profile: MachineProfile,
    raw: Any,
    name: str,
    backends: Sequence[str],
    *,
    expected_unit: str | None = None,
) -> tuple[str, str]:
    signal = _mapping(profile, raw, name)
    element_id = _text(profile, signal.get("element"), f"{name}.element")
    channel = _text(profile, signal.get("channel"), f"{name}.channel")
    unit = signal.get("unit")
    if expected_unit is not None and unit != expected_unit:
        _fail(profile, f"{name}.unit must be {expected_unit!r}")
    try:
        element = profile.get_element(element_id)
    except MachineProfileError as exc:
        _fail(profile, f"{name} references unknown element {element_id!r}: {exc}")
    for backend in backends:
        try:
            pv_name = element.channels[channel][backend]
        except KeyError:
            _fail(profile, f"{name} channel is unavailable on backend {backend!r}")
        if not str(pv_name).strip():
            _fail(profile, f"{name} channel is empty on backend {backend!r}")
        resolved_unit = element.limits_for(channel).get("unit")
        if resolved_unit and expected_unit and resolved_unit != expected_unit:
            _fail(
                profile,
                f"{name} resolves unit {resolved_unit!r}, expected {expected_unit!r}",
            )
    return element_id, channel


def _element_limit(
    profile: MachineProfile, element_id: str, channel: str
) -> tuple[float, float] | None:
    element = profile.get_element(element_id)
    limit = element.limits_for(channel)
    if not limit or limit.get("low") is None or limit.get("high") is None:
        return None
    return float(limit["low"]), float(limit["high"])


def _validate_bpm_transport_source(
    profile: MachineProfile,
    raw: Any,
    name: str,
    backends: Sequence[str],
) -> str:
    source = _mapping(profile, raw, name)
    source_id = _text(profile, source.get("id"), f"{name}.id")
    if _text(profile, source.get("kind"), f"{name}.kind") != "bpm_transport":
        _fail(profile, f"{name}.kind must be 'bpm_transport'")
    _text(profile, source.get("label"), f"{name}.label")
    capabilities = [
        _text(profile, item, f"{name}.capabilities[]")
        for item in _sequence(profile, source.get("capabilities"), f"{name}.capabilities")
    ]
    if capabilities != ["energy"]:
        _fail(profile, f"{name}.capabilities must be exactly ['energy']")

    bpm_ids = [
        _text(profile, item, f"{name}.bpm_elements[]")
        for item in _sequence(profile, source.get("bpm_elements"), f"{name}.bpm_elements")
    ]
    if len(bpm_ids) != 3 or len(set(bpm_ids)) != 3:
        _fail(profile, f"{name}.bpm_elements must contain three distinct BPMs")
    plane = _text(profile, source.get("plane"), f"{name}.plane")
    if plane != "x":
        _fail(profile, f"{name}.plane must be 'x'")
    for bpm_id in bpm_ids:
        element = profile.get_element(bpm_id)
        if element.kind != "bpm":
            _fail(profile, f"{name} element {bpm_id!r} is not a BPM")
        for backend in backends:
            if backend not in element.channels.get(plane, {}):
                _fail(profile, f"{name} BPM {bpm_id}.{plane} is unavailable on {backend}")

    offsets = _mapping(profile, source.get("offset_mm"), f"{name}.offset_mm")
    if set(offsets) != set(bpm_ids):
        _fail(profile, f"{name}.offset_mm keys must match bpm_elements")
    for bpm_id in bpm_ids:
        _number(profile, offsets[bpm_id], f"{name}.offset_mm.{bpm_id}")

    reference_id, reference_channel = _signal(
        profile,
        source.get("reference_energy"),
        f"{name}.reference_energy",
        backends,
        expected_unit="MeV",
    )
    if profile.get_element(reference_id).kind != "energy":
        _fail(profile, f"{name}.reference_energy must reference an energy element")
    valid_range = _range(
        profile, source.get("valid_range_mev"), f"{name}.valid_range_mev"
    )
    reference_limit = _element_limit(profile, reference_id, reference_channel)
    if reference_limit is None:
        _fail(profile, f"{name}.reference_energy must define an absolute limit")
    if valid_range[0] < reference_limit[0] or valid_range[1] > reference_limit[1]:
        _fail(profile, f"{name}.valid_range_mev exceeds the reference machine limit")

    median_window = _integer(
        profile,
        source.get("median_window", 1),
        f"{name}.median_window",
        positive=True,
    )
    if median_window % 2 == 0:
        _fail(profile, f"{name}.median_window must be odd")

    runtime = _mapping(profile, source.get("runtime"), f"{name}.runtime")
    for key in ("stale_timeout_s", "max_bpm_timestamp_skew_s"):
        _number(profile, runtime.get(key), f"{name}.runtime.{key}", positive=True)

    model = _mapping(profile, source.get("model"), f"{name}.model")
    strength_channel = _text(
        profile,
        model.get("quadrupole_strength_channel"),
        f"{name}.model.quadrupole_strength_channel",
    )
    if strength_channel != "K1_total":
        _fail(profile, f"{name}.model.quadrupole_strength_channel must be 'K1_total'")
    for key in ("min_abs_r12_m", "min_abs_r16_m"):
        _number(profile, model.get(key), f"{name}.model.{key}", positive=True)
    for key in (
        "k1_abs_tolerance_per_m2",
        "k1_rel_tolerance",
        "zero_threshold_mm",
    ):
        _number(profile, model.get(key), f"{name}.model.{key}", nonnegative=True)
    _text(profile, model.get("bend_assumption"), f"{name}.model.bend_assumption")
    return source_id


def _validate_bpm_dispersion_safety(
    profile: MachineProfile,
    raw: Any,
    backends: Sequence[str],
    *,
    pending: bool = False,
) -> tuple[tuple[str, str], tuple[str, str]]:
    safety = _mapping(profile, raw, "safety")
    _text(profile, safety.get("id"), "safety.id")

    hv = _mapping(profile, safety.get("hv"), "safety.hv")
    hv_unit = hv.get("setpoint", {}).get("unit")
    if hv_unit not in {"V", "kV"}:
        _fail(profile, "safety HV unit must be V or kV")
    hv_setpoint = _signal(
        profile,
        hv.get("setpoint"),
        "safety.hv.setpoint",
        backends,
        expected_unit=hv_unit,
    )
    hv_readback = _signal(
        profile,
        hv.get("readback"),
        "safety.hv.readback",
        backends,
        expected_unit=hv_unit,
    )

    channels = _sequence(profile, safety.get("rf_channels"), "safety.rf_channels")
    if not channels:
        _fail(profile, "safety.rf_channels must not be empty")
    channel_ids: list[str] = []
    for index, raw_channel in enumerate(channels):
        name = f"safety.rf_channels[{index}]"
        channel = _mapping(profile, raw_channel, name)
        channel_id = _text(profile, channel.get("id"), f"{name}.id")
        channel_ids.append(channel_id)
        _text(profile, channel.get("label"), f"{name}.label")
        _signal(
            profile,
            channel.get("phase"),
            f"{name}.phase",
            backends,
            expected_unit="deg",
        )
    if len(channel_ids) != len(set(channel_ids)):
        _fail(profile, "safety.rf_channels ids must be unique")

    reference_capture = _mapping(
        profile,
        safety.get("reference_capture"),
        "safety.reference_capture",
    )
    if reference_capture.get("mode") != "set_current_as_target":
        _fail(
            profile,
            "safety.reference_capture.mode must be 'set_current_as_target'",
        )

    limits = _mapping(profile, safety.get("limits"), "safety.limits")
    _number(
        profile,
        limits.get("hv_readback_tolerance", limits.get("hv_readback_tolerance_kv")),
        "safety.limits.hv_readback_tolerance",
        positive=not pending,
        nonnegative=True,
    )

    phase_limits = _mapping(
        profile,
        limits.get("phase_limit_deg"),
        "safety.limits.phase_limit_deg",
    )
    if set(phase_limits) != set(channel_ids):
        _fail(profile, "safety.limits.phase_limit_deg must match rf_channels")
    for channel_id in channel_ids:
        _number(
            profile,
            phase_limits[channel_id],
            f"safety.limits.phase_limit_deg.{channel_id}",
            positive=not pending,
            nonnegative=True,
        )
    for key in ("require_valid_pv", "hold_on_fault"):
        if limits.get(key, True) is not True:
            _fail(
                profile,
                f"safety.limits.{key} is a fixed fail-closed policy and must be true",
            )

    return hv_setpoint, hv_readback


def _validate_bpm_dispersion_workflow(
    profile: MachineProfile,
    workflow: Mapping[str, Any],
    backends: Sequence[str],
    write_backends: set[str],
) -> None:
    measurement = _mapping(profile, workflow.get("measurement"), "measurement")
    _text(profile, measurement.get("id"), "measurement.id")
    _text(profile, measurement.get("label"), "measurement.label")
    capabilities = list(_sequence(profile, measurement.get("capabilities"), "measurement.capabilities"))
    if capabilities != ["energy_proxy"]:
        _fail(profile, "bpm_dispersion capabilities must be exactly ['energy_proxy']")

    observable = _mapping(profile, measurement.get("observable"), "measurement.observable")
    _text(profile, observable.get("label"), "measurement.observable.label")
    if observable.get("unit") != "mm":
        _fail(profile, "measurement.observable.unit must be 'mm'")
    _range(profile, observable.get("valid_range"), "measurement.observable.valid_range")

    bpm_ids = [
        _text(profile, item, "measurement.bpm_elements[]")
        for item in _sequence(profile, measurement.get("bpm_elements"), "measurement.bpm_elements")
    ]
    if len(bpm_ids) != 3 or len(set(bpm_ids)) != 3:
        _fail(profile, "measurement.bpm_elements must contain three distinct BPMs")
    for bpm_id in bpm_ids:
        element = profile.get_element(bpm_id)
        if element.kind != "bpm":
            _fail(profile, f"measurement element {bpm_id!r} is not a BPM")
        for backend in backends:
            if backend not in element.channels.get("x", {}):
                _fail(profile, f"{bpm_id}.x is unavailable on {backend}")

    geometry = _mapping(profile, measurement.get("geometry"), "measurement.geometry")
    upstream = list(_sequence(profile, geometry.get("upstream_bpms"), "measurement.geometry.upstream_bpms"))
    dispersive = _text(profile, geometry.get("dispersive_bpm"), "measurement.geometry.dispersive_bpm")
    if len(upstream) != 2 or len(set((*upstream, dispersive))) != 3:
        _fail(profile, "FIR geometry requires two upstream and one dispersive BPM")
    if any(item not in bpm_ids for item in (*upstream, dispersive)):
        _fail(profile, "FIR geometry BPMs must be present in bpm_elements")
    if "note" in geometry:
        _text(profile, geometry.get("note"), "measurement.geometry.note")

    fct_id, _ = _signal(
        profile, measurement.get("fct"), "measurement.fct", backends
    )
    if profile.get_element(fct_id).kind != "ct":
        _fail(profile, "measurement.fct must reference a current-transformer element")

    calibration = _mapping(profile, measurement.get("calibration"), "measurement.calibration")
    ready = calibration.get("ready")
    if not isinstance(ready, bool):
        _fail(profile, "measurement.calibration.ready must be boolean")
    response_key = (
        "response_q_mm_per_unit" if "response_q_mm_per_unit" in calibration
        else "response_q_mm_per_kv"
    )
    numeric_fields = (
        "a",
        "b",
        response_key,
        "fct_min",
        "q_action_range_mm",
    )
    for key in numeric_fields:
        value = calibration.get(key)
        if ready or value is not None:
            number = _number(profile, value, f"measurement.calibration.{key}")
            if key == response_key and number == 0:
                _fail(profile, f"measurement.calibration.{response_key} must be non-zero")
            if key in {
                "fct_min",
                "q_action_range_mm",
            } and number <= 0:
                _fail(profile, f"measurement.calibration.{key} must be positive")
    if ready:
        _text(profile, calibration.get("version"), "measurement.calibration.version")

    safety_hv_setpoint, safety_hv_readback = _validate_bpm_dispersion_safety(
        profile,
        workflow.get("safety"),
        backends,
        pending=not ready,
    )

    recording = _mapping(profile, workflow.get("recording"), "recording")
    additional_signals = _sequence(
        profile,
        recording.get("additional_signals"),
        "recording.additional_signals",
    )
    recording_ids: list[str] = []
    for index, raw_signal in enumerate(additional_signals):
        name = f"recording.additional_signals[{index}]"
        signal = _mapping(profile, raw_signal, name)
        recording_ids.append(_text(profile, signal.get("id"), f"{name}.id"))
        _signal(profile, signal, name, backends)
        if "unit" in signal:
            _text(profile, signal.get("unit"), f"{name}.unit")
    if len(recording_ids) != len(set(recording_ids)):
        _fail(profile, "recording.additional_signals ids must be unique")

    groups = _sequence(profile, workflow.get("control_groups"), "control_groups")
    if len(groups) != 1:
        _fail(profile, "bpm_dispersion requires exactly one control group")
    group = _mapping(profile, groups[0], "control_groups[0]")
    _text(profile, group.get("id"), "control_groups[0].id")
    _text(profile, group.get("label"), "control_groups[0].label")
    _number(profile, group.get("loop_gain"), "control_groups[0].loop_gain", positive=True)
    # Manual commissioning writes do not require an automatic-loop calibration.
    # The runtime still blocks feedback until calibration.ready is true.
    pending = not ready
    _number(profile, group.get("max_knob_step"), "control_groups[0].max_knob_step", positive=not pending, nonnegative=True)
    _number(profile, group.get("deadband", 0), "control_groups[0].deadband", nonnegative=True)
    if ready:
        if float(calibration["q_action_range_mm"]) <= float(group.get("deadband", 0)):
            _fail(profile, "calibrated q action range must exceed the deadband")
    actuators = _sequence(profile, group.get("actuators"), "control_groups[0].actuators")
    if len(actuators) != 1:
        _fail(profile, "bpm_dispersion requires exactly one control actuator")
    actuator = _mapping(profile, actuators[0], "control_groups[0].actuators[0]")
    element_id = _text(profile, actuator.get("element"), "control actuator element")
    unit = _text(profile, actuator.get("unit"), "control actuator unit")
    if unit != "kV" and response_key == "response_q_mm_per_kv":
        _fail(profile, "non-kV actuators require response_q_mm_per_unit in native actuator units")
    setpoint = _text(profile, actuator.get("setpoint"), "control actuator setpoint")
    readback = _text(profile, actuator.get("readback"), "control actuator readback")
    _signal(profile, {"element": element_id, "channel": setpoint, "unit": unit}, "control actuator setpoint", backends, expected_unit=unit)
    _signal(profile, {"element": element_id, "channel": readback}, "control actuator readback", backends)
    if safety_hv_setpoint != (element_id, setpoint):
        _fail(profile, "safety HV setpoint must match the control actuator setpoint")
    if safety_hv_readback != (element_id, readback):
        _fail(profile, "safety HV readback must match the control actuator readback")
    _number(profile, actuator.get("coefficient"), "control actuator coefficient")
    max_step = _number(profile, actuator.get("max_step"), "control actuator max_step", positive=not pending, nonnegative=True)
    session_limit = _number(profile, actuator.get("max_session_delta"), "control actuator max_session_delta", positive=not pending, nonnegative=True)
    if session_limit < max_step:
        _fail(profile, "control actuator session limit must be at least one step")
    _number(profile, actuator.get("verify_tolerance"), "control actuator verify_tolerance", positive=bool(write_backends) or not pending, nonnegative=True)
    _integer(profile, actuator.get("readback_confirmations", 1), "control actuator readback_confirmations", positive=True)
    if actuator.get("command_resolution") is not None:
        _number(
            profile,
            actuator.get("command_resolution"),
            "control actuator command_resolution",
            positive=True,
        )
    if actuator.get("command_basis", "readback") not in {"readback", "setpoint"}:
        _fail(profile, "control actuator command_basis must be 'readback' or 'setpoint'")

    controller = _mapping(profile, workflow.get("controller"), "controller")
    accumulate_full_steps = controller.get("accumulate_full_steps", False)
    if not isinstance(accumulate_full_steps, bool):
        _fail(profile, "controller.accumulate_full_steps must be boolean")
    if accumulate_full_steps:
        resolution = actuator.get("command_resolution")
        if resolution is None or actuator.get("command_basis") != "setpoint" or actuator.get("cyclic_period") is not None:
            _fail(profile, "full-step accumulation requires command resolution and a noncyclic setpoint actuator")
        if max_step < float(resolution):
            _fail(profile, "control actuator step limit must allow at least one command increment")
    if controller.get("mode") not in {"I", "PI"}:
        _fail(profile, "controller.mode must be 'I' or 'PI'")
    _number(profile, controller.get("kp"), "controller.kp", nonnegative=True)
    _number(profile, controller.get("ki"), "controller.ki", nonnegative=True)
    if controller.get("window_aggregation") not in {"median", "mean"}:
        _fail(profile, "controller.window_aggregation must be 'median' or 'mean'")
    control_period = _number(
        profile, controller.get("control_period_s"), "controller.control_period_s", positive=True
    )
    if controller.get("require_reference_capture") is not True:
        _fail(profile, "bpm_dispersion requires explicit reference capture")

    verification = _mapping(profile, workflow.get("write_verification"), "write_verification")
    timeout = _number(profile, verification.get("timeout_s"), "write_verification.timeout_s", positive=True)
    poll = _number(profile, verification.get("poll_interval_s"), "write_verification.poll_interval_s", positive=True)
    if poll > timeout:
        _fail(profile, "write verification poll interval exceeds timeout")
    _integer(profile, verification.get("command_precision"), "write_verification.command_precision")
    if not isinstance(verification.get("verify_readback", True), bool):
        _fail(profile, "write_verification.verify_readback must be boolean")

    runtime = _mapping(profile, workflow.get("runtime"), "runtime")
    for key in ("sample_period_s", "plot_period_s", "connection_timeout_s", "stale_timeout_s"):
        _number(profile, runtime.get(key), f"runtime.{key}", positive=True)
    sample_period = float(runtime["sample_period_s"])
    if control_period < sample_period:
        _fail(profile, "controller.control_period_s must not be shorter than runtime.sample_period_s")
    _integer(profile, runtime.get("max_history_points"), "runtime.max_history_points", positive=True)

    operator_controls = _mapping(
        profile, workflow.get("operator_controls"), "operator_controls"
    )
    sample_limits = _operator_range(
        profile, operator_controls.get("sample_period_s"),
        "operator_controls.sample_period_s", positive=True,
    )
    control_limits = _operator_range(
        profile, operator_controls.get("control_period_s"),
        "operator_controls.control_period_s", positive=True,
    )
    if not sample_limits[0] <= sample_period <= sample_limits[1]:
        _fail(profile, "runtime.sample_period_s is outside its operator range")
    if not control_limits[0] <= control_period <= control_limits[1]:
        _fail(profile, "controller.control_period_s is outside its operator range")
    if sample_limits[1] > control_limits[0]:
        _fail(profile, "operator timing ranges permit a control period shorter than the sample period")

    logging = _mapping(profile, workflow.get("logging"), "logging")
    _text(profile, logging.get("file_prefix"), "logging.file_prefix")
    _integer(profile, logging.get("flush_every_n_rows"), "logging.flush_every_n_rows", positive=True)

def validate_energy_feedback_workflow(
    profile: MachineProfile,
    workflow: Mapping[str, Any],
    *,
    control_backend: str | None = None,
) -> None:
    """Validate monitoring, shadow calculation, and explicitly enabled writes."""

    modes = _mapping(profile, workflow.get("feedback_modes", {}), "feedback_modes")
    default_mode = _text(profile, workflow.get("default_feedback_mode", "default"), "default_feedback_mode")
    if default_mode != "default" and default_mode not in modes:
        _fail(profile, f"default_feedback_mode {default_mode!r} is not configured")
    for mode_id, mode in modes.items():
        _text(profile, mode_id, "feedback mode id")
        if mode_id == "default":
            _fail(profile, "feedback mode id 'default' is reserved")
        mode = _mapping(profile, mode, f"feedback_modes.{mode_id}")
        _text(profile, mode.get("label"), f"feedback_modes.{mode_id}.label")
        if "feedback_modes" in mode:
            _fail(profile, "feedback modes cannot be nested")
        validate_energy_feedback_workflow(profile, mode, control_backend=control_backend)

    workflow = _normalize_energy_feedback_workflow(profile, workflow)

    backends = [
        _text(profile, item, "control_backends[]")
        for item in _sequence(
            profile, workflow.get("control_backends"), "control_backends"
        )
    ]
    if not backends:
        _fail(profile, "control_backends must not be empty")
    if len(set(backends)) != len(backends):
        _fail(profile, "control_backends must not contain duplicates")
    if set(backends) != {"real"}:
        _fail(profile, "the first release supports only the real backend")
    unknown = sorted(set(backends) - set(profile.control_backends))
    if unknown:
        _fail(profile, f"control_backends contains unsupported values: {unknown}")
    if control_backend is not None and control_backend not in backends:
        _fail(profile, f"backend {control_backend!r} is not configured")
    real_status = workflow.get("real_status")
    if real_status not in {"read_only", "commissioning", "write_smoke_passed", "commissioned"}:
        _fail(
            profile,
            "real_status must be 'read_only', 'commissioning', 'write_smoke_passed', or 'commissioned'",
        )

    write_control = _mapping(profile, workflow.get("write_control"), "write_control")
    if write_control.get("default") != "blocked":
        _fail(profile, "write_control.default must be 'blocked'")
    for key, value in write_control.items():
        if value not in {"allowed", "blocked"}:
            _fail(profile, f"write_control.{key} must be 'allowed' or 'blocked'")
    write_backends = {
        backend
        for backend in backends
        if write_control.get(backend, write_control.get("default")) == "allowed"
    }
    for backend in backends:
        if write_control.get(backend, write_control.get("default")) not in {
            "allowed",
            "blocked",
        }:
            _fail(profile, f"write_control for backend {backend!r} is invalid")
    if write_backends and real_status not in {"commissioning", "write_smoke_passed", "commissioned"}:
        _fail(profile, "write-enabled real backend requires a write-capable real_status")
    if not write_backends and real_status != "read_only":
        _fail(profile, "a non-writing profile must use real_status='read_only'")

    measurement = _mapping(profile, workflow.get("measurement"), "measurement")
    measurement_kind = _text(
        profile, measurement.get("kind"), "measurement.kind"
    )
    if measurement_kind == "bpm_dispersion":
        _validate_bpm_dispersion_workflow(profile, workflow, backends, write_backends)
        return
    if measurement_kind not in {"direct_energy", "energy_spectrum_target"}:
        _fail(
            profile,
            "measurement.kind must be 'direct_energy' or "
            "'energy_spectrum_target'",
        )
    _text(profile, measurement.get("label"), "measurement.label")
    capabilities = _sequence(
        profile, measurement.get("capabilities"), "measurement.capabilities"
    )
    capability_names = [
        _text(profile, capability, f"measurement.capabilities[{index}]")
        for index, capability in enumerate(capabilities)
    ]
    if len(capability_names) != len(set(capability_names)):
        _fail(profile, "measurement.capabilities must not contain duplicates")
    if "energy" not in capability_names:
        _fail(profile, "measurement.capabilities must include 'energy'")
    energy_id, energy_channel = _signal(
        profile,
        measurement.get("energy"),
        "measurement.energy",
        backends,
        expected_unit="MeV",
    )
    diagnostics = _mapping(
        profile, measurement.get("diagnostics", {}), "measurement.diagnostics"
    )
    for diagnostic_name, signal in diagnostics.items():
        diagnostic = _mapping(
            profile,
            signal,
            f"measurement.diagnostics.{diagnostic_name}",
        )
        unit = _text(
            profile,
            diagnostic.get("unit"),
            f"measurement.diagnostics.{diagnostic_name}.unit",
        )
        _signal(
            profile,
            diagnostic,
            f"measurement.diagnostics.{diagnostic_name}",
            backends,
            expected_unit=unit,
        )
    diagnostic_capabilities = set(capability_names) - {"energy"}
    if set(diagnostics) != diagnostic_capabilities:
        _fail(
            profile,
            "measurement.diagnostics keys must exactly match non-energy "
            "measurement.capabilities",
        )
    valid_range = _range(
        profile, measurement.get("valid_range_mev"), "measurement.valid_range_mev"
    )
    median_window = _integer(
        profile, measurement.get("median_window", 1), "measurement.median_window", positive=True
    )
    if median_window % 2 == 0:
        _fail(profile, "measurement.median_window must be odd")

    default_source_id = _text(
        profile,
        measurement.get("id", measurement_kind),
        "measurement.id",
    )
    source_ids = {default_source_id}
    for index, alternative in enumerate(
        _sequence(
            profile,
            workflow.get("measurement_alternatives", ()),
            "measurement_alternatives",
        )
    ):
        source_id = _validate_bpm_transport_source(
            profile,
            alternative,
            f"measurement_alternatives[{index}]",
            backends,
        )
        if source_id in source_ids:
            _fail(profile, f"duplicate measurement source id {source_id!r}")
        source_ids.add(source_id)
    selected_source = _text(
        profile,
        workflow.get("default_measurement_source", default_source_id),
        "default_measurement_source",
    )
    if selected_source not in source_ids:
        _fail(profile, "default_measurement_source is not configured")

    target = workflow.get("target")
    if target is not None:
        target_id, target_channel = _signal(
            profile,
            target,
            "target",
            backends,
            expected_unit="MeV",
        )
        target_limit = _element_limit(profile, target_id, target_channel)
        if target_limit is None:
            _fail(profile, "target channel must define a machine-profile absolute limit")
        if valid_range[0] < target_limit[0] or valid_range[1] > target_limit[1]:
            _fail(
                profile,
                "measurement.valid_range_mev must stay inside the target machine limit",
            )
    energy_limit = _element_limit(profile, energy_id, energy_channel)
    if energy_limit and (
        valid_range[0] < energy_limit[0] or valid_range[1] > energy_limit[1]
    ):
        _fail(profile, "measurement.valid_range_mev exceeds the measurement machine limit")

    pulse = _mapping(profile, workflow.get("pulse"), "pulse")
    require_marker = pulse.get("require_marker_for_write")
    if not isinstance(require_marker, bool):
        _fail(profile, "pulse.require_marker_for_write must be boolean")
    marker = pulse.get("marker")
    if marker is not None:
        _signal(profile, marker, "pulse.marker", backends)
    if write_backends and require_marker and marker is None:
        _fail(profile, "write-enabled feedback requires a configured pulse marker")

    groups = _sequence(profile, workflow.get("control_groups"), "control_groups")
    group_ids: set[str] = set()
    setpoint_pvs: set[str] = set()
    for group_index, raw_group in enumerate(groups):
        base = f"control_groups[{group_index}]"
        group = _mapping(profile, raw_group, base)
        group_id = _text(profile, group.get("id"), f"{base}.id")
        if group_id in group_ids:
            _fail(profile, f"duplicate control-group id {group_id!r}")
        group_ids.add(group_id)
        _text(profile, group.get("label", group_id), f"{base}.label")
        response = _number(
            profile,
            group.get("response_mev_per_knob_unit"),
            f"{base}.response_mev_per_knob_unit",
        )
        if response == 0:
            _fail(profile, f"{base}.response_mev_per_knob_unit must be signed and non-zero")
        gain = _number(profile, group.get("loop_gain"), f"{base}.loop_gain", positive=True)
        if gain > 1:
            _fail(profile, f"{base}.loop_gain must not exceed 1")
        _number(
            profile, group.get("max_knob_step"), f"{base}.max_knob_step", positive=True
        )
        deadband = _number(
            profile, group.get("deadband_mev", 0), f"{base}.deadband_mev", nonnegative=True
        )
        action_window = _number(
            profile,
            group.get("action_window_mev"),
            f"{base}.action_window_mev",
            positive=True,
        )
        if action_window <= deadband:
            _fail(profile, f"{base}.action_window_mev must exceed deadband_mev")

        actuators = _sequence(profile, group.get("actuators"), f"{base}.actuators")
        if not actuators:
            _fail(profile, f"{base}.actuators must not be empty")
        actuator_ids: set[str] = set()
        for actuator_index, raw_actuator in enumerate(actuators):
            item = f"{base}.actuators[{actuator_index}]"
            actuator = _mapping(profile, raw_actuator, item)
            actuator_id = _text(profile, actuator.get("id"), f"{item}.id")
            if actuator_id in actuator_ids:
                _fail(profile, f"duplicate actuator id {actuator_id!r} in group {group_id!r}")
            actuator_ids.add(actuator_id)
            element_id = _text(profile, actuator.get("element"), f"{item}.element")
            setpoint = _text(profile, actuator.get("setpoint"), f"{item}.setpoint")
            readback = _text(profile, actuator.get("readback"), f"{item}.readback")
            if setpoint == readback:
                _fail(profile, f"{item} requires independent setpoint and readback channels")
            unit = _text(profile, actuator.get("unit"), f"{item}.unit")
            _signal(
                profile,
                {"element": element_id, "channel": setpoint, "unit": unit},
                f"{item}.setpoint",
                backends,
                expected_unit=unit,
            )
            _signal(
                profile,
                {"element": element_id, "channel": readback},
                f"{item}.readback",
                backends,
            )
            element = profile.get_element(element_id)
            for backend in backends:
                setpoint_pv = element.channels[setpoint][backend]
                readback_pv = element.channels[readback][backend]
                if setpoint_pv == readback_pv:
                    _fail(
                        profile,
                        f"{item} setpoint and readback resolve to the same PV on {backend}",
                    )
                if setpoint_pv in setpoint_pvs:
                    _fail(
                        profile,
                        f"{item}.setpoint duplicates another actuator PV on {backend}",
                    )
                setpoint_pvs.add(setpoint_pv)
            coefficient = _number(
                profile, actuator.get("coefficient"), f"{item}.coefficient"
            )
            if coefficient == 0:
                _fail(profile, f"{item}.coefficient must be non-zero")
            max_step = _number(
                profile, actuator.get("max_step"), f"{item}.max_step", positive=True
            )
            max_session_delta = _number(
                profile,
                actuator.get("max_session_delta"),
                f"{item}.max_session_delta",
                positive=True,
            )
            if max_session_delta < max_step:
                _fail(profile, f"{item}.max_session_delta must be at least max_step")
            _number(
                profile,
                actuator.get("verify_tolerance"),
                f"{item}.verify_tolerance",
                positive=True,
            )
            _integer(profile, actuator.get("readback_confirmations", 1), f"{item}.readback_confirmations", positive=True)
            if actuator.get("command_resolution") is not None:
                _number(
                    profile,
                    actuator.get("command_resolution"),
                    f"{item}.command_resolution",
                    positive=True,
                )
            operating_range = _range(
                profile, actuator.get("operating_range"), f"{item}.operating_range"
            )
            cyclic_period = actuator.get("cyclic_period")
            if cyclic_period is not None:
                cyclic_period = _number(
                    profile,
                    cyclic_period,
                    f"{item}.cyclic_period",
                    positive=True,
                )
                if not math.isclose(
                    operating_range[1] - operating_range[0],
                    cyclic_period,
                    rel_tol=1e-9,
                    abs_tol=1e-9,
                ):
                    _fail(
                        profile,
                        f"{item}.operating_range must span one cyclic_period",
                    )
            machine_limit = _element_limit(profile, element_id, setpoint)
            if machine_limit is None:
                _fail(profile, f"{item}.setpoint must define a machine-profile absolute limit")
            if (
                operating_range[0] < machine_limit[0]
                or operating_range[1] > machine_limit[1]
            ):
                _fail(profile, f"{item}.operating_range exceeds the machine-profile limit")

    if write_backends and len(groups) != 1:
        _fail(profile, "write-enabled feedback requires exactly one control group")

    write_verification = _mapping(
        profile,
        workflow.get("write_verification", {}),
        "write_verification",
    )
    if write_backends:
        timeout = _number(
            profile,
            write_verification.get("timeout_s"),
            "write_verification.timeout_s",
            positive=True,
        )
        poll_interval = _number(
            profile,
            write_verification.get("poll_interval_s"),
            "write_verification.poll_interval_s",
            positive=True,
        )
        if poll_interval > timeout:
            _fail(profile, "write_verification.poll_interval_s must not exceed timeout_s")
        precision = _integer(
            profile,
            write_verification.get("command_precision"),
            "write_verification.command_precision",
        )
        if not 0 <= precision <= 6:
            _fail(profile, "write_verification.command_precision must be between 0 and 6")
        if not isinstance(write_verification.get("verify_readback", True), bool):
            _fail(profile, "write_verification.verify_readback must be boolean")

        operator_controls = _mapping(
            profile,
            workflow.get("operator_controls", {}),
            "operator_controls",
        )
        target_range = _operator_range(
            profile,
            operator_controls.get("target"),
            "operator_controls.target",
        )
        if target_range[0] < valid_range[0] or target_range[1] > valid_range[1]:
            _fail(profile, "operator_controls.target exceeds measurement valid range")
        gain_range = _operator_range(
            profile,
            operator_controls.get("gain"),
            "operator_controls.gain",
            positive=True,
        )
        if gain_range[1] > 1:
            _fail(profile, "operator_controls.gain maximum must not exceed 1")
        _operator_range(
            profile,
            operator_controls.get("max_knob_step"),
            "operator_controls.max_knob_step",
            positive=True,
        )
        _operator_range(
            profile,
            operator_controls.get("action_window"),
            "operator_controls.action_window",
            positive=True,
        )
        _operator_range(
            profile,
            operator_controls.get("max_session_delta"),
            "operator_controls.max_session_delta",
            positive=True,
        )
        ratio = _mapping(
            profile,
            operator_controls.get("actuator_ratio"),
            "operator_controls.actuator_ratio",
        )
        ratio_actuator = _text(
            profile,
            ratio.get("actuator"),
            "operator_controls.actuator_ratio.actuator",
        )
        actuator_ids = {
            str(item["id"])
            for item in groups[0]["actuators"]
        }
        if ratio_actuator not in actuator_ids:
            _fail(profile, "operator_controls.actuator_ratio.actuator is not configured")
        ratio_sign = _number(
            profile,
            ratio.get("sign"),
            "operator_controls.actuator_ratio.sign",
        )
        if ratio_sign not in {-1.0, 1.0}:
            _fail(profile, "operator_controls.actuator_ratio.sign must be -1 or 1")
        ratio_min = _number(
            profile,
            ratio.get("minimum"),
            "operator_controls.actuator_ratio.minimum",
            positive=True,
        )
        ratio_max = _number(
            profile,
            ratio.get("maximum"),
            "operator_controls.actuator_ratio.maximum",
            positive=True,
        )
        if ratio_min >= ratio_max:
            _fail(profile, "operator_controls.actuator_ratio range is invalid")
        ratio_decimals = _integer(
            profile,
            ratio.get("decimals", 3),
            "operator_controls.actuator_ratio.decimals",
        )
        if not 0 <= ratio_decimals <= 6:
            _fail(
                profile,
                "operator_controls.actuator_ratio.decimals must be between 0 and 6",
            )

    runtime = _mapping(profile, workflow.get("runtime"), "runtime")
    for key in (
        "sample_period_s",
        "plot_period_s",
        "connection_timeout_s",
        "stale_timeout_s",
    ):
        _number(profile, runtime.get(key), f"runtime.{key}", positive=True)
    _integer(
        profile,
        runtime.get("max_history_points"),
        "runtime.max_history_points",
        positive=True,
    )

    logging = _mapping(profile, workflow.get("logging"), "logging")
    _text(profile, logging.get("file_prefix"), "logging.file_prefix")
    _integer(
        profile,
        logging.get("flush_every_n_rows"),
        "logging.flush_every_n_rows",
        positive=True,
    )
