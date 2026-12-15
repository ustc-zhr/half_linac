"""Actuator transactions verified by active physical readbacks."""

from __future__ import annotations

import math
import time
from collections.abc import Callable, Mapping
from dataclasses import replace
from decimal import Decimal

from .client import WritablePVClient
from .cyclic import cyclic_delta, normalize_cyclic
from .models import (
    ActuatorCommand,
    FeedbackDecision,
    PVReading,
    ShadowActuator,
    ShadowControlGroup,
    effective_actuator_limit,
)


_QUANTIZED_NOOP_REASON = "feedback command unchanged after rounding"


def _quantize_command(value: float, resolution: float | None) -> float:
    if resolution is None:
        return float(value)
    decimal_resolution = Decimal(str(resolution))
    steps = round(Decimal(str(value)) / decimal_resolution)
    return float(decimal_resolution * steps)


def apply_feedback_decision(
    client: WritablePVClient,
    group: ShadowControlGroup,
    decision: FeedbackDecision,
    *,
    timeout_s: float,
    poll_interval_s: float,
    verify_readback: bool = True,
    sleep: Callable[[float], None] = time.sleep,
    monotonic: Callable[[], float] = time.monotonic,
) -> FeedbackDecision:
    """Apply one complete suggestion with the configured verification policy."""

    if not decision.has_valid_suggestion:
        return decision
    actuators = {actuator.id: actuator for actuator in group.actuators}
    if set(actuators) != {command.actuator_id for command in decision.commands}:
        return replace(
            decision,
            state="HOLD",
            reason="feedback command set does not match the control group",
            write_detail="no write attempted",
        )

    rounded_commands: list[ActuatorCommand] = []
    for command in decision.commands:
        actuator = actuators[command.actuator_id]
        proposed = _quantize_command(
            float(command.proposed), actuator.command_resolution
        )
        if actuator.cyclic_period is not None:
            if actuator.operating_range is None:
                return replace(
                    decision,
                    state="HOLD",
                    reason=f"actuator {actuator.id} cyclic range is not configured",
                    commands=(),
                    write_detail="no write attempted",
                )
            proposed = normalize_cyclic(
                proposed,
                lower=actuator.operating_range[0],
                period=actuator.cyclic_period,
            )
            delta = cyclic_delta(
                proposed,
                command.current,
                period=actuator.cyclic_period,
            )
        else:
            delta = proposed - float(command.current)
        absolute_limit = effective_actuator_limit(actuator)
        if absolute_limit is not None and not absolute_limit[0] <= proposed <= absolute_limit[1]:
            return replace(
                decision,
                state="HOLD",
                reason=f"{actuator.label} rounded target exceeds operating or machine limit",
                commands=(),
                write_detail="no write attempted",
            )
        rounded_commands.append(replace(command, proposed=proposed, delta=delta))
    rounded = tuple(rounded_commands)
    if all(command.delta == 0.0 for command in rounded):
        return replace(
            decision,
            state="SHADOW",
            reason=_QUANTIZED_NOOP_REASON,
            commands=rounded,
            write_verified=False,
            rollback_applied=False,
            write_detail="no write attempted",
            command_accepted=True,
        )
    ok, detail, rollback_applied = _write_commands(
        client,
        actuators,
        rounded,
        timeout_s=timeout_s,
        poll_interval_s=poll_interval_s,
        verify_readback=verify_readback,
        sleep=sleep,
        monotonic=monotonic,
    )
    if ok:
        return replace(
            decision,
            state="APPLIED",
            reason="feedback applied",
            commands=rounded,
            write_verified=verify_readback,
            rollback_applied=False,
            write_detail=detail,
            command_accepted=True,
        )
    return replace(
        decision,
        state="HOLD",
        reason="control-knob write failed",
        commands=rounded,
        write_verified=False,
        rollback_applied=rollback_applied,
        write_detail=detail,
    )


def apply_manual_targets(
    client: WritablePVClient,
    group: ShadowControlGroup,
    actuator_readbacks: Mapping[str, PVReading],
    targets: Mapping[str, float],
    *,
    timeout_s: float,
    poll_interval_s: float,
    verify_readback: bool = True,
    sleep: Callable[[float], None] = time.sleep,
    monotonic: Callable[[], float] = time.monotonic,
) -> FeedbackDecision:
    """Validate and apply one or more operator-entered actuator targets."""

    if not targets:
        return FeedbackDecision("HOLD", "manual target set is empty", None)
    actuators = {actuator.id: actuator for actuator in group.actuators}
    unknown = sorted(set(targets) - set(actuators))
    if unknown:
        return FeedbackDecision(
            "HOLD", f"manual target references unknown actuators: {unknown}", None
        )

    commands: list[ActuatorCommand] = []
    for actuator_id, target_value in targets.items():
        actuator = actuators[actuator_id]
        reading = actuator_readbacks.get(actuator_id)
        if (
            reading is None
            or not reading.connected
            or reading.value is None
            or not math.isfinite(reading.value)
        ):
            return FeedbackDecision(
                "HOLD", f"manual write requires valid {actuator_id} readback", None
            )
        target = float(target_value)
        if not math.isfinite(target):
            return FeedbackDecision(
                "HOLD", f"manual target for {actuator_id} is not finite", None
            )
        try:
            absolute_limit = effective_actuator_limit(actuator)
        except ValueError as exc:
            return FeedbackDecision("HOLD", str(exc), None)
        if actuator.cyclic_period is not None:
            if actuator.operating_range is None:
                return FeedbackDecision(
                    "HOLD",
                    f"actuator {actuator_id} cyclic range is not configured",
                    None,
                )
            target = normalize_cyclic(
                target,
                lower=actuator.operating_range[0],
                period=actuator.cyclic_period,
            )
        if absolute_limit is not None and not (
            absolute_limit[0] <= target <= absolute_limit[1]
        ):
            return FeedbackDecision(
                "HOLD",
                f"manual target for {actuator_id} is outside "
                f"[{absolute_limit[0]:g}, {absolute_limit[1]:g}]",
                None,
            )
        current = float(reading.value)
        delta = (
            cyclic_delta(target, current, period=actuator.cyclic_period)
            if actuator.cyclic_period is not None
            else target - current
        )
        commands.append(
            ActuatorCommand(
                actuator_id,
                current,
                delta,
                target,
                actuator.unit,
            )
        )

    proposal = FeedbackDecision(
        "SHADOW",
        "manual control-knob request",
        None,
        commands=tuple(commands),
    )
    selected_group = replace(
        group,
        actuators=tuple(actuators[command.actuator_id] for command in commands),
    )
    result = apply_feedback_decision(
        client,
        selected_group,
        proposal,
        timeout_s=timeout_s,
        poll_interval_s=poll_interval_s,
        verify_readback=verify_readback,
        sleep=sleep,
        monotonic=monotonic,
    )
    if result.state == "APPLIED":
        return replace(result, reason="manual control-knob write applied")
    if result.reason == _QUANTIZED_NOOP_REASON:
        return replace(
            result,
            reason="manual control-knob target unchanged after rounding",
        )
    return replace(result, reason="manual control-knob write failed")


def _write_commands(
    client: WritablePVClient,
    actuators: Mapping[str, ShadowActuator],
    commands: tuple[ActuatorCommand, ...],
    *,
    timeout_s: float,
    poll_interval_s: float,
    verify_readback: bool,
    sleep: Callable[[float], None],
    monotonic: Callable[[], float],
) -> tuple[bool, str, bool]:
    """Write a transaction and optionally confirm physical readbacks."""

    details: list[str] = []
    attempted: list[ActuatorCommand] = []
    for command in commands:
        actuator = actuators[command.actuator_id]
        if command.delta == 0.0:
            details.append(f"{actuator.id} unchanged after rounding")
            continue
        if not actuator.setpoint_key or not actuator.readback_key:
            details.append(f"{actuator.id} write keys are not configured")
            return _failed_with_rollback(
                client,
                actuators,
                tuple(attempted),
                details,
                verify_readback=verify_readback,
                timeout_s=timeout_s,
                poll_interval_s=poll_interval_s,
                sleep=sleep,
                monotonic=monotonic,
            )
        attempted.append(command)
        try:
            put_ok = client.write(
                actuator.setpoint_key,
                command.proposed,
                wait=True,
                timeout_s=timeout_s,
            )
        except Exception as exc:  # noqa: BLE001 - converted to HOLD
            put_ok = False
            details.append(f"{actuator.id} write raised: {exc}")
        if not put_ok:
            if not details or not details[-1].startswith(
                f"{actuator.id} write raised"
            ):
                details.append(f"{actuator.id} write failed")
            return _failed_with_rollback(
                client,
                actuators,
                tuple(attempted),
                details,
                verify_readback=verify_readback,
                timeout_s=timeout_s,
                poll_interval_s=poll_interval_s,
                sleep=sleep,
                monotonic=monotonic,
            )
        if not verify_readback:
            details.append(
                f"{actuator.id} setpoint write completed; "
                "active readback verification disabled"
            )
            continue
        verified, readback = _wait_for_readback(
            client,
            actuator,
            command.proposed,
            timeout_s=timeout_s,
            poll_interval_s=poll_interval_s,
            sleep=sleep,
            monotonic=monotonic,
        )
        if not verified:
            details.append(
                f"{actuator.id} active-readback verify timeout "
                f"cmd={command.proposed:.3f}, rb={_format_readback(readback)}"
            )
            return _failed_with_rollback(
                client,
                actuators,
                tuple(attempted),
                details,
                verify_readback=verify_readback,
                timeout_s=timeout_s,
                poll_interval_s=poll_interval_s,
                sleep=sleep,
                monotonic=monotonic,
            )
        details.append(f"{actuator.id} active readback verified at {readback:.3f}")
    return True, "; ".join(details), False


def _failed_with_rollback(
    client: WritablePVClient,
    actuators: Mapping[str, ShadowActuator],
    commands: tuple[ActuatorCommand, ...],
    details: list[str],
    **verification,
) -> tuple[bool, str, bool]:
    if not commands:
        details.append("no rollback needed")
        return False, "; ".join(details), False
    rollback_ok = _rollback(client, actuators, commands, **verification)
    if rollback_ok:
        details.append(
            "rollback verified by active readback"
            if verification["verify_readback"]
            else "rollback write completed; active readback verification disabled"
        )
    else:
        details.append("rollback failed")
    return False, "; ".join(details), rollback_ok


def _rollback(
    client: WritablePVClient,
    actuators: Mapping[str, ShadowActuator],
    commands: tuple[ActuatorCommand, ...],
    *,
    timeout_s: float,
    poll_interval_s: float,
    verify_readback: bool,
    sleep: Callable[[float], None],
    monotonic: Callable[[], float],
) -> bool:
    ok = True
    for command in reversed(commands):
        actuator = actuators[command.actuator_id]
        try:
            put_ok = client.write(
                actuator.setpoint_key,
                command.current,
                wait=True,
                timeout_s=timeout_s,
            )
        except Exception:  # noqa: BLE001 - rollback result carries failure
            put_ok = False
        verified = put_ok and not verify_readback
        if put_ok and verify_readback:
            verified, _ = _wait_for_readback(
                client,
                actuator,
                command.current,
                timeout_s=timeout_s,
                poll_interval_s=poll_interval_s,
                sleep=sleep,
                monotonic=monotonic,
            )
        ok = ok and put_ok and verified
    return ok


def _wait_for_readback(
    client: WritablePVClient,
    actuator: ShadowActuator,
    target: float,
    *,
    timeout_s: float,
    poll_interval_s: float,
    sleep: Callable[[float], None],
    monotonic: Callable[[], float],
) -> tuple[bool, float | None]:
    """Poll direct CA gets until the physical readback reaches the target."""

    deadline = monotonic() + timeout_s
    last_value = None
    consecutive_matches = 0
    while True:
        reading = client.read_many((actuator.readback_key,), fresh=True)[
            actuator.readback_key
        ]
        matches = False
        if (
            reading.connected
            and reading.value is not None
            and math.isfinite(reading.value)
            and not reading.error
        ):
            last_value = float(reading.value)
            error = (
                cyclic_delta(last_value, target, period=actuator.cyclic_period)
                if actuator.cyclic_period is not None
                else last_value - target
            )
            matches = abs(error) <= actuator.verify_tolerance
        consecutive_matches = consecutive_matches + 1 if matches else 0
        if consecutive_matches >= actuator.readback_confirmations:
            return True, last_value
        if monotonic() >= deadline:
            return False, last_value
        sleep(min(poll_interval_s, max(0.0, deadline - monotonic())))


def _format_readback(value: float | None) -> str:
    return "unavailable" if value is None else f"{value:.3f}"
