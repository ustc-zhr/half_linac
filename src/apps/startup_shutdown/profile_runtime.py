from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, replace

from half_linac.src.apps.hv_control.profile_runtime import load_hv_runtime
from half_linac.src.apps.magnet_cycle.model import STEP_RAMP, Parameters, ZeroParameters, finite
from half_linac.src.apps.magnet_cycle.profile_runtime import KINDS, Magnet, group_magnets, load_magnets
from half_linac.src.shared.machine_profile import (
    AppContext,
    MachineProfileError,
    load_app_context,
    require_workflow_write_allowed,
    resolve_channel,
)


APP_NAME = "startup_shutdown"
STARTUP = "startup"
SHUTDOWN = "shutdown"


@dataclass(frozen=True)
class HvSwitch:
    name: str
    command: str
    readback: str
    on_command: int | str = 1
    on_readback: int | str = 1


@dataclass(frozen=True)
class CycleGroup:
    magnets: tuple[Magnet, ...]
    parameters: Parameters


@dataclass(frozen=True)
class RunPlan:
    action: str
    switches: tuple[HvSwitch, ...]
    timing_on: int | str
    hv_timeout: float
    cycle_groups: tuple[CycleGroup, ...] = ()
    zero: ZeroParameters | None = None


@dataclass(frozen=True)
class Runtime:
    context: AppContext
    modulators: tuple[HvSwitch, ...]
    modulator_enables: tuple[HvSwitch, ...]
    modulator_voltages: dict[str, str]
    gun_hv: HvSwitch
    voltage_set: str
    voltage_readback: str
    timing: str
    fct: str
    magnets: tuple[Magnet, ...]

    @property
    def simulated(self) -> bool:
        return self.context.control_backend.name == "vm"

    def plan(self, action: str) -> RunPlan:
        if action not in (STARTUP, SHUTDOWN):
            raise ValueError(f"Unknown startup/shutdown action {action!r}.")
        switches = (*self.modulators, self.gun_hv)
        if self.simulated:
            if action == STARTUP:
                magnet = self.magnets[0]
                # Leave the software limits intact for the full-machine zero step.
                demo = replace(magnet, low=max(magnet.low, -0.5), high=min(magnet.high, 0.5))
                cycle = CycleGroup((demo,), Parameters(1, 4, 0.2, 0.05, 0.2, 5, 0.05, mode=STEP_RAMP))
                return RunPlan(action, switches, 1, 2, cycle_groups=(cycle,))
            zero = ZeroParameters(tolerance=0.05, stable=0.2, timeout=5, period=0.05)
            return RunPlan(action, switches, 1, 2, zero=zero)

        workflow = self.context.profile.workflows[APP_NAME]
        real = _mapping(workflow.get("real", {}), "real")
        if real.get(f"{action}_enabled") is not True:
            raise MachineProfileError(f"Real {action} is disabled pending commissioning.")
        if "real" not in _mapping(workflow.get("write_control", {}), "write_control"):
            raise MachineProfileError("Machine Start/Stop requires explicit real write control.")
        for policy_workflow in (APP_NAME, "hv_control", "magnet_cycle"):
            require_workflow_write_allowed(self.context, policy_workflow, f"Machine {action}")
        checked = switches + self.modulator_enables if action == SHUTDOWN else switches
        for switch in checked:
            if not switch.command or not switch.readback or switch.command == switch.readback:
                raise MachineProfileError(f"{switch.name} requires separate switch command and status channels.")
        command_on = _binary(real, "gun_hv_on_command")
        readback_on = _binary(real, "gun_hv_on_readback")
        gun = replace(self.gun_hv, on_command=command_on, on_readback=readback_on)
        switches = (*self.modulators, gun)
        if len({pv for switch in checked for pv in (switch.command, switch.readback)}) != 2 * len(checked):
            raise MachineProfileError("HV and modulator switches must have unique command and status channels.")
        timing_on = _binary(real, "timing_on_command")
        hv_timeout = _number(real, "hv_timeout_s")
        if hv_timeout <= 0:
            raise MachineProfileError("hv_timeout_s must be positive.")

        if action == STARTUP:
            return RunPlan(action, switches, timing_on, hv_timeout,
                           cycle_groups=_cycle_groups(real.get("cycle_groups"), self.magnets))
        if not self.magnets:
            raise MachineProfileError("The machine profile has no magnets to zero.")
        group_magnets(self.magnets)
        for magnet in self.magnets:
            if not magnet.low <= 0 <= magnet.high:
                raise MachineProfileError(f"{magnet.name}: 0 A is outside the current limits.")
        return RunPlan(action, switches, timing_on, hv_timeout,
                       zero=_parameters(real.get("zero"), ZeroParameters, "zero"))


def load_runtime(machine_id: str, backend: str) -> Runtime:
    if machine_id != "half" or backend not in ("vm", "real"):
        raise MachineProfileError("Machine Start/Stop requires HALF with the VM or real backend.")
    context = load_app_context(APP_NAME, machine_id=machine_id, control_backend=backend)
    simulated = backend == "vm"
    hv = load_hv_runtime(context)
    modulators = tuple(
        HvSwitch(mod.name, f"sim:{mod.name}:hv_set", f"sim:{mod.name}:hv_state")
        if simulated else HvSwitch(mod.name, mod.enable_2, mod.enable_2_state)
        for mod in hv.modulators
    )

    modulator_enables = tuple(
        HvSwitch(mod.name, f"sim:{mod.name}:mod_set", f"sim:{mod.name}:mod_state")
        if simulated else HvSwitch(mod.name, mod.enable_1, mod.enable_1_state)
        for mod in hv.modulators
    )

    def channel(element, key):
        if simulated:
            return f"sim:{element}:{key}"
        return resolve_channel(context, element, key)

    return Runtime(
        context, modulators, modulator_enables,
        {mod.name: f"sim:{mod.name}:voltage" if simulated else mod.voltage_readback
         for mod in hv.modulators},
        HvSwitch("Electron gun", channel("EGUN_HV", "hv_enable_set"),
                 channel("EGUN_HV", "hv_enable_readback")),
        channel("EGUN_HV", "voltage_set"), channel("EGUN_HV", "voltage_readback"),
        channel("TM_EGUN", "trigger_enable_set"), channel("FCT1", "peak_current"),
        tuple(load_magnets(context, simulate=simulated)),
    )


def _mapping(value, label):
    if not isinstance(value, Mapping):
        raise MachineProfileError(f"{label} must be an object.")
    return value


def _binary(config, key):
    value = config.get(key)
    label = "Enabled" if key == "timing_on_command" else "on"
    if isinstance(value, str) and value.strip().casefold() == label.casefold():
        return label
    if type(value) is not int or value not in (0, 1):
        raise MachineProfileError(f"{key} must be 0, 1 or {label!r}.")
    return value


def _number(config, key):
    value = config.get(key)
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise MachineProfileError(f"{key} must be a finite number.")
    return finite(value)


def _parameters(raw, parameter_type, label):
    config = _mapping(raw, label)
    values = {key: _number(config, key) for key in ("tolerance", "stable", "timeout")}
    if parameter_type is Parameters:
        values.update(cycles=config.get("cycles"), rate=_number(config, "rate"),
                      hold=_number(config, "hold"), mode=STEP_RAMP)
    return parameter_type(**values)


def _cycle_groups(raw, magnets):
    if not isinstance(raw, list) or not raw:
        raise MachineProfileError("cycle_groups requires a commissioned daily Magnet Cycle preset.")
    result = []
    used = set()
    for index, raw_group in enumerate(raw, 1):
        label = f"cycle_groups[{index}]"
        group = _mapping(raw_group, label)
        kinds, names = group.get("kinds", []), group.get("elements", [])
        for values, choices in ((kinds, KINDS), (names, {m.name for m in magnets})):
            if (not isinstance(values, list) or
                    any(not isinstance(value, str) or value not in choices for value in values)):
                raise MachineProfileError(f"{label} contains an unknown magnet kind or element.")
        selected = [magnet for magnet in magnets if magnet.name in names or magnet.kind in kinds]
        if not selected:
            raise MachineProfileError(f"{label} selects no magnets.")
        group_magnets(selected)

        endpoints = group.get("endpoints_a")
        if group.get("use_machine_limits") is True and endpoints is None:
            targets = tuple(selected)
        elif "use_machine_limits" not in group and isinstance(endpoints, dict):
            low = _number(endpoints, "low")
            high = _number(endpoints, "high")
            if low >= high or any(not m.low <= low < high <= m.high for m in selected):
                raise MachineProfileError(f"{label} endpoints are outside the selected magnets' current limits.")
            targets = tuple(replace(m, low=low, high=high) for m in selected)
        else:
            raise MachineProfileError(f"{label} requires endpoints_a or explicit use_machine_limits.")
        supplies = {m.set_pv for m in targets}
        if used.intersection(supplies):
            raise MachineProfileError(f"{label} repeats a power supply from a prior cycle group.")
        used.update(supplies)
        result.append(CycleGroup(targets, _parameters(group.get("parameters"), Parameters, label)))
    return tuple(result)
