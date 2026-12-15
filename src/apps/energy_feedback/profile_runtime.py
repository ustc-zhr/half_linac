"""Resolve the machine profile into an I/O-free application configuration."""

from __future__ import annotations

import copy
import hashlib
import math
from dataclasses import replace
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Mapping

from half_linac.src.shared.energy_measurement import (
    BpmEnergySampler,
    build_bpm_transport_model,
    discover_bpm_transport_segment,
)
from half_linac.src.shared.machine_profile import (
    AppContext,
    MachineProfileError,
    resolve_channel,
    resolve_energy_feedback_workflow,
    workflow_writes_allowed,
)

from .bpm_dispersion import BpmDispersionProvider, calibration_issue
from .measurement import BpmTransportEnergyProvider, PROVIDER_FACTORIES
from .models import ShadowActuator, ShadowControlGroup


APP_DIR = Path(__file__).resolve().parent
WORKFLOW_NAME = "energy_feedback"


def feedback_modes(context: AppContext) -> dict[str, str]:
    workflow = context.profile.workflows[WORKFLOW_NAME]
    return {
        "default": str(workflow.get("label", "Default")),
        **{key: str(value["label"]) for key, value in workflow.get("feedback_modes", {}).items()},
    }


def select_feedback_mode(context: AppContext, mode_id: str) -> AppContext:
    """Bind measurement, actuator, write policy and logging as one workflow."""
    raw = context.profile.workflows[WORKFLOW_NAME]
    if mode_id == "default":
        workflow = {
            key: value for key, value in raw.items()
            if key not in {"feedback_modes", "default_feedback_mode"}
        }
    else:
        try:
            workflow = raw["feedback_modes"][mode_id]
        except KeyError as exc:
            raise MachineProfileError(f"Unknown energy feedback mode {mode_id!r}") from exc
    profile = replace(context.profile, workflows={
        **context.profile.workflows, WORKFLOW_NAME: copy.deepcopy(workflow),
    })
    resolve_energy_feedback_workflow(profile)
    return replace(context, profile=profile)


def configure_session_calibration(
    context: AppContext,
    workflow: Mapping[str, Any],
    values: Mapping[str, float],
) -> tuple[AppContext, dict[str, Any]]:
    """Validate an operator-entered calibration without changing profile files."""
    if workflow.get("allow_session_calibration") is not True:
        raise MachineProfileError("This mode does not support session calibration")
    if not all(math.isfinite(value) for value in values.values()):
        raise MachineProfileError("Calibration values must be finite")
    if not 0 < values["phase_limit_deg"] < 180:
        raise MachineProfileError("RF phase drift limit must be between 0° and 180°")
    trial = copy.deepcopy(dict(workflow))
    trial["measurement"]["calibration"].update(
        ready=True,
        version=f"operator-session-{datetime.now(timezone.utc):%Y%m%dT%H%M%S%fZ}",
        response_q_mm_per_unit=values["response_q_mm_per_unit"],
        fct_min=values["fct_min"],
        q_action_range_mm=values["q_action_range_mm"],
    )
    group = trial["control_groups"][0]
    group.update(deadband=values["deadband"], max_knob_step=values["max_knob_step"])
    group["actuators"][0].update(
        max_step=values["max_knob_step"],
        max_session_delta=values["max_session_delta"],
    )
    limits = trial["safety"]["limits"]
    limits["hv_readback_tolerance"] = values["hv_readback_tolerance"]
    limits["phase_limit_deg"] = dict.fromkeys(limits["phase_limit_deg"], values["phase_limit_deg"])
    profile = replace(context.profile, workflows={**context.profile.workflows, WORKFLOW_NAME: trial})
    trial_context = replace(context, profile=profile)
    return trial_context, load_runtime_config(trial_context)


def load_runtime_config(
    context: AppContext,
    *,
    discovery_backend: object | None = None,
) -> dict[str, Any]:
    workflow = resolve_energy_feedback_workflow(context.profile)
    backend = context.control_backend.name
    if backend not in workflow["control_backends"]:
        raise MachineProfileError(
            f"Energy feedback does not support backend {backend!r}."
        )

    pvs: dict[str, str] = {}
    signals: dict[str, dict[str, str]] = {}

    def add_signal(key: str, signal: Mapping[str, Any]) -> str:
        element_id = str(signal["element"])
        channel = str(signal["channel"])
        pv_name = resolve_channel(context, element_id, channel)
        pvs[key] = pv_name
        signals[key] = {
            "pv": pv_name,
            "element": element_id,
            "channel": channel,
            "unit": str(signal.get("unit", "")),
        }
        return key

    measurement = workflow["measurement"]
    measurement_kind = str(measurement["kind"])
    target_key = None
    diagnostic_keys: list[str] = []
    marker_key = None
    marker = workflow["pulse"].get("marker")
    if marker is not None:
        marker_key = "pulse.marker"
        add_signal(marker_key, marker)

    default_source_id = str(
        workflow.get(
            "default_measurement_source",
            measurement.get("id", measurement_kind),
        )
    )
    default_measurement_id = str(measurement.get("id", measurement_kind))
    measurement_sources: dict[str, dict[str, Any]] = {}

    if measurement_kind == "bpm_dispersion":
        source_signal_keys: list[str] = []
        bpm_signal_keys: list[str] = []
        bpm_keys: dict[str, dict[str, str]] = {}
        for bpm_id in measurement["bpm_elements"]:
            bpm_id = str(bpm_id)
            bpm_keys[bpm_id] = {}
            key = f"bpm.{bpm_id}.x"
            add_signal(key, {"element": bpm_id, "channel": "x", "unit": "mm"})
            bpm_keys[bpm_id]["x"] = key
            bpm_signal_keys.append(key)
            source_signal_keys.append(key)
        fct_key = "fct"
        add_signal(fct_key, measurement["fct"])
        safety_profile = workflow["safety"]
        safety_id = str(safety_profile["id"])
        guard_keys: dict[str, str] = {}
        for guard_name, signal in (
            ("hv_setpoint", safety_profile["hv"]["setpoint"]),
            ("hv_readback", safety_profile["hv"]["readback"]),
        ):
            key = f"guard.{guard_name}"
            add_signal(key, signal)
            guard_keys[guard_name] = key
        for channel in safety_profile["rf_channels"]:
            channel_id = str(channel["id"])
            guard_name = f"rf.{channel_id}.phase"
            key = f"guard.{guard_name}"
            add_signal(key, channel["phase"])
            guard_keys[guard_name] = key

        closed_loop_keys = (fct_key, *guard_keys.values())
        recording_keys = list(closed_loop_keys)
        for raw_signal in workflow["recording"]["additional_signals"]:
            recording_id = str(raw_signal["id"])
            key = f"record.{recording_id}"
            add_signal(key, raw_signal)
            recording_keys.append(key)
        geometry = measurement["geometry"]
        q_keys = tuple(bpm_keys[bpm]["x"] for bpm in (
            *geometry["upstream_bpms"], geometry["dispersive_bpm"],
        ))
        hv_unit = safety_profile["hv"]["setpoint"]["unit"]
        hv_scale_to_kv = 0.001 if hv_unit == "V" else 1.0
        limits = safety_profile["limits"]
        hv_tolerance_kv = (
            float(limits["hv_readback_tolerance"]) * hv_scale_to_kv
            if "hv_readback_tolerance" in limits
            else float(limits["hv_readback_tolerance_kv"])
        )
        observable = copy.deepcopy(dict(measurement["observable"]))
        measurement_sources[default_measurement_id] = {
            "id": default_measurement_id,
            "kind": measurement_kind,
            "label": str(measurement["label"]),
            "capabilities": tuple(str(item) for item in measurement["capabilities"]),
            "valid_range_mev": tuple(float(value) for value in observable["valid_range"]),
            "median_window": 1,
            "observable": observable,
            "geometry": copy.deepcopy(dict(measurement["geometry"])),
            "calibration": copy.deepcopy(dict(measurement["calibration"])),
            "stale_timeout_s": float(workflow["runtime"]["stale_timeout_s"]),
            "bpm_keys": bpm_keys,
            "bpm_scale_to_mm": float(context.profile.machine.bpm_scale_to_mm(backend)),
            "hv_scale_to_kv": hv_scale_to_kv,
            "beam_label": str(measurement["fct"]["element"]),
            "beam_unit": str(measurement["fct"].get("unit", "a.u.")),
            "bpm_signal_keys": tuple(bpm_signal_keys),
            "measurement_keys": q_keys,
            "q_keys": q_keys,
            "fct_key": fct_key,
            "guard_keys": guard_keys,
            "closed_loop_keys": closed_loop_keys,
            "rf_safety": {
                "profile_id": safety_id,
                "rf_channels": copy.deepcopy(list(safety_profile["rf_channels"])),
                "reference_capture": copy.deepcopy(
                    dict(safety_profile["reference_capture"])
                ),
                "safety": {
                    "hv_readback_tolerance_kv": hv_tolerance_kv,
                    "phase_limit_deg": copy.deepcopy(
                        dict(safety_profile["limits"]["phase_limit_deg"])
                    ),
                    "require_valid_pv": bool(
                        safety_profile["limits"].get("require_valid_pv", True)
                    ),
                    "hold_on_fault": bool(
                        safety_profile["limits"].get("hold_on_fault", True)
                    ),
                },
            },
            "resolved_signals": {
                key: signals[key]
                for key in (*source_signal_keys, *recording_keys)
            },
            "diagnostic_keys": tuple(source_signal_keys),
            "recording_keys": tuple(recording_keys),
            "marker_key": marker_key,
            "target_key": None,
            "signal_keys": tuple(source_signal_keys + ([marker_key] if marker_key else [])),
        }
    else:
        add_signal("energy", measurement["energy"])
        if workflow.get("target") is not None:
            target_key = "target"
            add_signal(target_key, workflow["target"])
        for name, signal in measurement.get("diagnostics", {}).items():
            key = f"diagnostic.{name}"
            diagnostic_keys.append(key)
            add_signal(key, signal)
        direct_signal_keys = ["energy", *diagnostic_keys]
        if target_key is not None:
            direct_signal_keys.append(target_key)
        if marker_key is not None:
            direct_signal_keys.append(marker_key)
        measurement_sources[default_measurement_id] = {
            "id": default_measurement_id,
            "kind": measurement_kind,
            "label": str(measurement["label"]),
            "capabilities": tuple(
                str(capability) for capability in measurement["capabilities"]
            ),
            "valid_range_mev": tuple(
                float(value) for value in measurement["valid_range_mev"]
            ),
            "median_window": int(measurement.get("median_window", 1)),
            "observable": {"label": "Energy", "unit": "MeV"},
            "diagnostic_keys": tuple(diagnostic_keys),
            "marker_key": marker_key,
            "target_key": target_key,
            "signal_keys": tuple(direct_signal_keys),
        }


    for raw_source in workflow.get("measurement_alternatives", ()):
        source_id = str(raw_source["id"])
        bpm_ids = tuple(str(value) for value in raw_source["bpm_elements"])
        model_line, model_path, quadrupoles = discover_bpm_transport_segment(
            context,
            bpm_ids,
            backend=discovery_backend,
        )
        plane = str(raw_source["plane"])
        bpm_keys: dict[str, str] = {}
        source_signal_keys: list[str] = []
        for bpm_id in bpm_ids:
            key = f"source.{source_id}.bpm.{bpm_id}.{plane}"
            add_signal(
                key,
                {
                    "element": bpm_id,
                    "channel": plane,
                    "unit": "mm",
                },
            )
            bpm_keys[bpm_id] = key
            source_signal_keys.append(key)

        reference = raw_source["reference_energy"]
        reference_key = f"source.{source_id}.reference_energy"
        add_signal(reference_key, reference)
        source_signal_keys.append(reference_key)

        strength_channel = str(
            raw_source["model"]["quadrupole_strength_channel"]
        )
        k1_keys: dict[str, str] = {}
        for quadrupole in quadrupoles:
            key = f"source.{source_id}.k1.{quadrupole}"
            add_signal(
                key,
                {
                    "element": quadrupole,
                    "channel": strength_channel,
                    "unit": "1/m^2",
                },
            )
            k1_keys[quadrupole] = key
            source_signal_keys.append(key)

        measurement_sources[source_id] = {
            "id": source_id,
            "kind": "bpm_transport",
            "label": str(raw_source["label"]),
            "capabilities": tuple(
                str(capability) for capability in raw_source["capabilities"]
            ),
            "valid_range_mev": tuple(
                float(value) for value in raw_source["valid_range_mev"]
            ),
            "median_window": int(raw_source["median_window"]),
            "bpm_ids": bpm_ids,
            "bpm_keys": bpm_keys,
            "bpm_scale_to_mm": float(
                context.profile.machine.bpm_scale_to_mm(backend)
            ),
            "reference_key": reference_key,
            "k1_keys": k1_keys,
            "model_line": model_line,
            "model_path": model_path,
            "quadrupoles": quadrupoles,
            "offsets_mm": tuple(
                float(raw_source["offset_mm"][bpm_id]) for bpm_id in bpm_ids
            ),
            "runtime": copy.deepcopy(dict(raw_source["runtime"])),
            "model": copy.deepcopy(dict(raw_source["model"])),
            "signal_keys": tuple(source_signal_keys),
            "diagnostic_keys": (),
            "marker_key": None,
            "target_key": target_key,
        }

    groups: list[ShadowControlGroup] = []
    group_readback_keys: dict[str, dict[str, str]] = {}
    write_verification = dict(workflow.get("write_verification", {}))
    command_precision = int(write_verification.get("command_precision", 2))
    for raw_group in workflow["control_groups"]:
        actuators: list[ShadowActuator] = []
        readback_keys: dict[str, str] = {}
        for raw_actuator in raw_group["actuators"]:
            actuator_id = str(raw_actuator["id"])
            element_id = str(raw_actuator["element"])
            setpoint_channel = str(raw_actuator["setpoint"])
            readback_channel = str(raw_actuator["readback"])
            setpoint_pv = resolve_channel(context, element_id, setpoint_channel)
            readback_key = f"actuator.{raw_group['id']}.{actuator_id}.readback"
            setpoint_key = f"actuator.{raw_group['id']}.{actuator_id}.setpoint"
            add_signal(
                readback_key,
                {"element": element_id, "channel": readback_channel, "unit": raw_actuator["unit"]},
            )
            pvs[setpoint_key] = setpoint_pv
            signals[setpoint_key] = {
                "pv": setpoint_pv,
                "element": element_id,
                "channel": setpoint_channel,
                "unit": str(raw_actuator["unit"]),
            }
            readback_keys[actuator_id] = readback_key
            machine_limits = context.profile.get_element(element_id).limits_for(
                setpoint_channel
            )
            raw_operating_range = raw_actuator.get("operating_range")
            machine_limit = (
                (float(machine_limits["low"]), float(machine_limits["high"]))
                if machine_limits.get("low") is not None
                and machine_limits.get("high") is not None
                else None
            )
            actuators.append(
                ShadowActuator(
                    id=actuator_id,
                    label=str(raw_actuator.get("label", actuator_id)),
                    coefficient=float(raw_actuator["coefficient"]),
                    unit=str(raw_actuator["unit"]),
                    max_step=float(raw_actuator["max_step"]),
                    max_session_delta=float(raw_actuator["max_session_delta"]),
                    operating_range=(
                        tuple(float(value) for value in raw_operating_range)
                        if raw_operating_range is not None
                        else None
                    ),
                    machine_limit=machine_limit,
                    setpoint_key=setpoint_key,
                    readback_key=readback_key,
                    verify_tolerance=float(raw_actuator["verify_tolerance"]),
                    command_precision=command_precision,
                    command_resolution=(
                        float(raw_actuator["command_resolution"])
                        if raw_actuator.get("command_resolution") is not None
                        else None
                    ),
                    cyclic_period=(
                        float(raw_actuator["cyclic_period"])
                        if raw_actuator.get("cyclic_period") is not None
                        else None
                    ),
                    command_basis=str(raw_actuator.get("command_basis", "readback")),
                    readback_confirmations=int(raw_actuator.get("readback_confirmations", 1)),
                )
            )
        group_id = str(raw_group["id"])
        calibration = measurement.get("calibration", {})
        response_value = raw_group.get(
            "response_mev_per_knob_unit",
            raw_group.get("response_per_knob_unit"),
        )
        action_window = raw_group.get(
            "action_window_mev",
            raw_group.get("action_window"),
        )
        if measurement_kind == "bpm_dispersion":
            response_value = calibration.get("response_q_mm_per_unit", calibration.get("response_q_mm_per_kv"))
            action_window = calibration.get("q_action_range_mm")
        groups.append(
            ShadowControlGroup(
                id=group_id,
                label=str(raw_group.get("label", group_id)),
                response_mev_per_knob_unit=(
                    float(response_value) if response_value is not None else math.nan
                ),
                loop_gain=float(raw_group["loop_gain"]),
                max_knob_step=float(raw_group["max_knob_step"]),
                deadband_mev=float(
                    raw_group.get("deadband_mev", raw_group.get("deadband", 0))
                ),
                action_window_mev=(
                    float(action_window) if action_window is not None else math.nan
                ),
                actuators=tuple(actuators),
            )
        )
        group_readback_keys[group_id] = readback_keys

    config = {
        "machine_id": context.profile.machine.id,
        "machine_display_name": context.profile.machine.display_name,
        "backend": backend,
        "workflow": copy.deepcopy(workflow),
        "pvs": pvs,
        "signals": signals,
        "measurement_kind": str(measurement["kind"]),
        "measurement_label": str(measurement["label"]),
        "measurement_capabilities": tuple(
            str(capability) for capability in measurement["capabilities"]
        ),
        "valid_range_mev": tuple(
            measurement_sources[default_measurement_id]["valid_range_mev"]
        ),
        "median_window": int(
            measurement_sources[default_measurement_id]["median_window"]
        ),
        "diagnostic_keys": tuple(
            measurement_sources[default_measurement_id].get("diagnostic_keys", ())
        ),
        "marker_key": marker_key,
        "target_key": target_key,
        "require_marker_for_write": bool(
            workflow["pulse"]["require_marker_for_write"]
        ),
        "write_enabled": workflow_writes_allowed(
            context, WORKFLOW_NAME, mode=backend
        ),
        "control_groups": tuple(groups),
        "group_readback_keys": group_readback_keys,
        "write_verification": write_verification,
        "operator_controls": copy.deepcopy(
            dict(workflow.get("operator_controls", {}))
        ),
        "runtime": copy.deepcopy(dict(workflow["runtime"])),
        "recording": copy.deepcopy(dict(workflow.get("recording", {}))),
        "logging": copy.deepcopy(dict(workflow["logging"])),
        "measurement_sources": measurement_sources,
        "observable": copy.deepcopy(dict(measurement_sources[default_measurement_id]["observable"])),
        "controller": copy.deepcopy(dict(workflow.get("controller", {}))),
        "calibration": copy.deepcopy(dict(measurement.get("calibration", {}))),
        "feedback_ready": not bool(calibration_issue(measurement.get("calibration", {}))) if measurement_kind == "bpm_dispersion" else True,
        "feedback_block_reason": calibration_issue(measurement.get("calibration", {})) if measurement_kind == "bpm_dispersion" else "",
    }
    activate_measurement_source(config, default_source_id)
    return config


def activate_measurement_source(config: dict[str, Any], source_id: str) -> None:
    try:
        source = config["measurement_sources"][str(source_id)]
    except KeyError as exc:
        raise MachineProfileError(
            f"Unknown Energy Feedback measurement source {source_id!r}."
        ) from exc
    config["measurement_source_id"] = str(source["id"])
    config["measurement_kind"] = str(source["kind"])
    config["measurement_label"] = str(source["label"])
    config["measurement_capabilities"] = tuple(source["capabilities"])
    config["valid_range_mev"] = tuple(source["valid_range_mev"])
    config["median_window"] = int(source["median_window"])
    config["diagnostic_keys"] = tuple(source.get("diagnostic_keys", ()))
    config["marker_key"] = source.get("marker_key")
    config["target_key"] = source.get("target_key")


def build_measurement_provider(
    config: Mapping[str, Any], client, *, context: AppContext | None = None
):
    kind = str(config["measurement_kind"])
    if kind == "bpm_dispersion":
        source = config["measurement_sources"][config["measurement_source_id"]]
        return BpmDispersionProvider(client, source)
    if kind == "bpm_transport":
        if context is None:
            raise MachineProfileError(
                "BPM transport measurement requires an application context."
            )
        source = config["measurement_sources"][config["measurement_source_id"]]
        startup_keys = (source["reference_key"], *source["k1_keys"].values())
        startup_readings = client.read_many(startup_keys)
        reference_energy = _required_finite_reading(
            startup_readings, source["reference_key"], "LINAC_ENERGY"
        )
        low, high = source["valid_range_mev"]
        if not float(low) <= reference_energy <= float(high):
            raise MachineProfileError(
                f"LINAC_ENERGY {reference_energy:.6g} MeV is outside "
                f"[{float(low):.6g}, {float(high):.6g}] MeV."
            )
        startup_k1 = {
            quadrupole: _required_finite_reading(
                startup_readings, key, f"{quadrupole} K1_total"
            )
            for quadrupole, key in source["k1_keys"].items()
        }
        transport_model = build_bpm_transport_model(
            context, source, reference_energy, startup_k1
        )
        sampler = BpmEnergySampler(client, source, transport_model, startup_k1)
        runtime_metadata = {
            "source_id": source["id"],
            "model_line": source["model_line"],
            "model_path": list(source["model_path"]),
            "quadrupoles": list(source["quadrupoles"]),
            "quadrupole_strength_channel": source["model"][
                "quadrupole_strength_channel"
            ],
            "startup_reference_energy_mev": reference_energy,
            "startup_k1_values_per_m2": startup_k1,
            "transport_model": transport_model.as_metadata(),
            "model_backend": (
                {
                    "name": context.model_backend.name,
                    "engine": context.model_backend.engine,
                    "config": copy.deepcopy(dict(context.model_backend.config)),
                    "input_files": _model_input_files(context.model_backend.config),
                }
                if context.model_backend is not None
                else None
            ),
            "bend_assumption": source["model"]["bend_assumption"],
            "resolved_signals": {
                key: config["signals"][key] for key in source["signal_keys"]
            },
            "thresholds": {
                **dict(source["runtime"]),
                **dict(source["model"]),
                "valid_range_mev": list(source["valid_range_mev"]),
                "median_window": source["median_window"],
            },
        }
        return BpmTransportEnergyProvider(
            sampler, runtime_metadata=runtime_metadata
        )
    factory = PROVIDER_FACTORIES.get(kind)
    if factory is None:
        raise MachineProfileError(f"Unknown measurement provider {kind!r}.")
    return factory(
        client,
        valid_range_mev=tuple(config["valid_range_mev"]),
        stale_timeout_s=float(config["runtime"]["stale_timeout_s"]),
        diagnostic_keys=tuple(config["diagnostic_keys"]),
        marker_key=config["marker_key"],
        median_window=int(config["median_window"]),
        target_key=config.get("target_key"),
    )


def _required_finite_reading(
    readings: Mapping[str, object], key: str, label: str
) -> float:
    reading = readings.get(key)
    if reading is None or not bool(getattr(reading, "connected", False)):
        raise MachineProfileError(f"{label} PV is disconnected.")
    try:
        value = float(getattr(reading, "value", None))
    except (TypeError, ValueError):
        raise MachineProfileError(f"{label} did not return a numeric value.") from None
    if not math.isfinite(value):
        raise MachineProfileError(f"{label} returned a non-finite value.")
    return value


def _model_input_files(config: Mapping[str, object]) -> dict[str, object]:
    result: dict[str, object] = {}
    repo_root = APP_DIR.parents[2]
    for key in ("source_lattice", "optics_ini_ele"):
        configured = config.get(key)
        if not isinstance(configured, str) or not configured.strip():
            continue
        path = Path(configured)
        resolved = path if path.is_absolute() else repo_root / path
        entry: dict[str, object] = {
            "configured_path": configured,
            "resolved_path": str(resolved.resolve()),
        }
        if resolved.is_file():
            digest = hashlib.sha256()
            with resolved.open("rb") as stream:
                for chunk in iter(lambda: stream.read(1024 * 1024), b""):
                    digest.update(chunk)
            entry["sha256"] = digest.hexdigest()
        result[key] = entry
    return result
