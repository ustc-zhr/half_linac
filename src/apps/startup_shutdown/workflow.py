from __future__ import annotations

from contextlib import nullcontext
from dataclasses import asdict, dataclass, replace
import math
from threading import Condition, Event
import time

from half_linac.src.apps.magnet_cycle.model import COMPLETE, finite
from half_linac.src.apps.magnet_cycle.runner import EpicsIO, Simulator, Stopped, run_cycles, run_to_zero
from half_linac.src.shared.machine_profile.control_lock import MachineControlLock

from .profile_runtime import APP_NAME, SHUTDOWN, STARTUP, RunPlan, Runtime


@dataclass(frozen=True)
class Sample:
    value: float
    timestamp: float | None


def sample_fct(io, name):
    """Return an observation, never a beam-permit decision."""
    try:
        sample = io.sample(name)
        finite(sample.value)
        timestamp = sample.timestamp
        if timestamp is None or not math.isfinite(timestamp) or not 0 <= time.time() - timestamp <= 5:
            raise RuntimeError("FCT data timestamp is missing or stale.")
        return asdict(sample)
    except (RuntimeError, ValueError, TypeError, OSError, *getattr(io, "channel_errors", ())) as exc:
        return {"error": str(exc)}


def enum_on_index(pv, on_label):
    metadata = pv.get_ctrlvars(timeout=1) or {}
    labels = tuple(str(item).strip().casefold() for item in metadata.get("enum_strs") or ())
    on = on_label.casefold()
    off = {"on": "off", "enabled": "disabled"}[on]
    if len(labels) != 2 or set(labels) != {on, off}:
        raise RuntimeError(f"{pv.pvname}: expected {on}/{off} enum labels, got {labels!r}.")
    return labels.index(on)


class EpicsMachineIO(EpicsIO):
    def sample(self, name):
        pv = self.pv(name)
        metadata = pv.get_with_metadata(form="time", use_monitor=False, timeout=1)
        if not metadata or not pv.connected or metadata.get("severity") not in (0, 1, 2):
            raise RuntimeError(f"PV data invalid or unavailable: {name}.")
        try:
            value = finite(metadata.get("value"))
        except (ValueError, TypeError) as exc:
            raise RuntimeError(f"PV does not have a valid numeric value: {name}.") from exc
        return Sample(value, metadata.get("timestamp"))

    def read(self, magnet):
        return self.sample(magnet.set_pv).value, self.sample(magnet.read_pv).value


class SimulatedMachineIO(Simulator):
    def __init__(self, runtime):
        super().__init__(runtime.magnets)
        self.runtime = runtime
        self.switches = {s.command: s for s in (*runtime.modulators, runtime.gun_hv, *runtime.modulator_enables)}
        self.signals = {
            name: 0 for switch in self.switches.values() for name in (switch.command, switch.readback)
        }
        self.signals.update({runtime.timing: 0, runtime.voltage_set: 50, runtime.voltage_readback: 0, runtime.fct: 0})

    def check_write(self, name):
        if name not in self.switches and name != self.runtime.timing:
            super().check_write(name)

    def sample(self, name):
        return Sample(self.signals[name], time.time())

    def put(self, name, value):
        self.check_write(name)
        self.signals[name] = value
        switch = self.switches.get(name)
        if switch is not None:
            self.signals[switch.readback] = value
            if switch == self.runtime.gun_hv:
                self.signals[self.runtime.voltage_readback] = self.signals[self.runtime.voltage_set] if value else 0
        elif name == self.runtime.timing:
            self.signals[self.runtime.fct] = float(value)


class RunControl:
    def __init__(self):
        self.stop = Event()
        self._changed = Condition()
        self._pending = None

    def cancel(self):
        with self._changed:
            self.stop.set()
            self._changed.notify_all()

    def confirm(self, gate):
        with self._changed:
            if self.stop.is_set() or self._pending is None or self._pending != gate:
                return False
            self._pending = None
            self._changed.notify_all()
            return True

    def check(self):
        if self.stop.is_set():
            raise Stopped("Cancelled. Check equipment states before starting another run.")

    def wait_for_confirmation(self, gate, announce, refresh=None):
        with self._changed:
            self.check()
            self._pending = gate
        try:
            announce()
            while True:
                self.check()
                if refresh is not None:
                    refresh()
                with self._changed:
                    self.check()
                    if self._pending is None:
                        return
                    self._changed.wait(0.5 if refresh is not None else None)
                    if self._pending is None:
                        self.check()
                        return
        finally:
            with self._changed:
                self._pending = None


class Workflow:
    def __init__(self, runtime: Runtime, plan: RunPlan, io, control: RunControl,
                 update, record):
        self.runtime = runtime
        self.plan = plan
        self.io = io
        self.control = control
        self.update = update
        self.record = record
        self.step = None

    def run(self):
        with self._lock(f"{self.runtime.context.control_backend.name}_{APP_NAME}"):
            self._resolve_switches()
            if self.plan.action == STARTUP:
                self._startup()
            elif self.plan.action == SHUTDOWN:
                self._shutdown()
            else:
                raise ValueError(f"Unknown action {self.plan.action!r}.")

    def _resolve_switches(self):
        # Resolve all polarities before the first write, including timing OFF.
        def resolve(name, value):
            if isinstance(value, int):
                return value
            self.control.check()
            index = enum_on_index(self.io.pv(name), value)
            self.record({"event": "enum_resolved", "pv": name, "label": value, "index": index})
            return index

        switches = tuple(replace(s, on_command=resolve(s.command, s.on_command),
                                 on_readback=resolve(s.readback, s.on_readback))
                         for s in self.plan.switches)
        self.plan = replace(self.plan, switches=switches,
                            timing_on=resolve(self.runtime.timing, self.plan.timing_on))

    def _startup(self):
        self._begin("hv_on")
        self.io.check_write(self.runtime.timing)
        if self._binary_value(self.runtime.timing) == self.plan.timing_on:
            raise RuntimeError("The electron gun timing command is ON. Check the timing system before starting up.")
        self._turn_hv_on()
        self._complete("All HV switch readbacks are ON.")

        self._begin("valve_open")
        self._confirm("valve_open", "Open valve 1 in the vacuum controls, then confirm it is fully open.")
        self._complete("Valve open confirmed by operator.")

        self._begin("cycle")
        self._cycle_magnets()
        self._complete("Cycle finished. Initial current setpoints restored.")

        self._begin("timing_on")
        self._confirm("timing_on", "Confirm sending the electron gun timing ON command.")
        self._check_hv_on()
        if self._binary_value(self.runtime.timing) == self.plan.timing_on:
            raise RuntimeError("The timing command changed during startup. Check the timing system.")
        self._set_timing(True)
        self._complete("ON command sent. Timing has no independent readback.")

    def _shutdown(self):
        self._begin("timing_off")
        self._set_timing(False)
        self._complete("OFF command sent. Timing has no independent readback.")

        self._begin("hv_off")
        deadline = time.monotonic() + self.plan.hv_timeout
        self._sample_voltage()
        self._switch_off_group(self.plan.switches, "HV", deadline)
        self._switch_off_group(self.runtime.modulator_enables, "Modulators", deadline)
        self._sample_voltage()
        self._complete("All HV and modulator readbacks are OFF.")

        self._begin("zero")
        self._zero_magnets()
        self._complete("All magnet current readbacks are stable at zero.")

        self._begin("valve_close")
        self._confirm("valve_close", "Close valve 1 in the vacuum controls, then confirm it is fully closed.")
        self._complete("Valve closed confirmed by operator.")

    def _lock(self, resource):
        if self.runtime.simulated:
            return nullcontext()
        return MachineControlLock.for_machine_resource(
            self.runtime.context.machine.id, resource, {"app": APP_NAME, "action": self.plan.action}
        )

    def _begin(self, step):
        self.control.check()
        self.step = step
        self.record({"event": "step_started", "step": step})
        self.update("step", step, ("Running", ""))

    def _complete(self, message):
        self.control.check()
        self.record({"event": "step_completed", "step": self.step, "detail": message})
        self.update("step", self.step, ("Complete", message))

    def _confirm(self, gate, message, refresh=None):
        self.record({"event": "confirmation_requested", "step": self.step, "gate": gate})
        self.control.wait_for_confirmation(
            gate, lambda: self.update("confirm", gate, (self.step, message)), refresh,
        )
        self.control.check()
        event = {"event": "operator_confirmed", "step": self.step, "gate": gate}
        self.record(event)

    def _binary_value(self, name):
        value = self.io.sample(name).value
        if value not in (0, 1):
            raise RuntimeError(f"Expected a binary value on PV {name}, received {value!r}.")
        return int(value)

    def _set_timing(self, enabled):
        self.io.check_write(self.runtime.timing)
        value = self.plan.timing_on if enabled else 1 - self.plan.timing_on
        self._put(self.runtime.timing, value)

    def _check_hv_on(self):
        for switch in self.plan.switches:
            self.control.check()
            if self._binary_value(switch.readback) != switch.on_readback:
                raise RuntimeError(f"{switch.name}: HV readback is not ON. Check the HV system.")

    def _switch_off_group(self, switches, label, deadline):
        pending = []

        def check_deadline():
            self.control.check()
            if time.monotonic() >= deadline:
                raise TimeoutError(f"{label} OFF timed out after {self.plan.hv_timeout:g} s. {detail}")

        detail = f"Checking {label} readbacks"
        self.update("detail", self.step, detail)
        for switch in switches:
            detail = f"{label} · Checking {switch.name}"
            self.update("detail", self.step, detail)
            check_deadline()
            observed = self._binary_value(switch.readback)
            self.record({"event": "switch_readback", "group": label, "step": self.step, "device": switch.name,
                         "pv": switch.readback, "value": observed})
            if observed == switch.on_readback:
                self.io.check_write(switch.command)
                pending.append(switch)

        for switch in pending:
            detail = f"{label} · Sending OFF to {switch.name}"
            self.update("detail", self.step, detail)
            check_deadline()
            self._put(switch.command, 1 - switch.on_command, switch.name)

        # Recheck every supply, including those already OFF at preflight.
        previous = None
        detail = f"Checking all {label} OFF readbacks"
        self.update("detail", self.step, detail)
        while True:
            waiting = []
            for switch in switches:
                check_deadline()
                observed = self._binary_value(switch.readback)
                if observed == switch.on_readback:
                    waiting.append(switch.name)
                elif previous is None or switch.name in previous:
                    self.record({"event": "switch_readback", "group": label, "step": self.step, "device": switch.name,
                                 "pv": switch.readback, "value": observed})
            detail = f"{label} · {len(switches) - len(waiting)}/{len(switches)} OFF"
            if waiting:
                detail += " · Waiting for " + ", ".join(waiting)
            if waiting != previous:
                self.record({"event": "switch_off_progress", "group": label, "step": self.step, "pending": waiting})
                previous = waiting
            remaining = deadline - time.monotonic()
            self.update("detail", self.step, f"{detail} · {max(0, math.ceil(remaining))} s left")
            check_deadline()
            if not waiting:
                break
            self.control.stop.wait(min(0.2, remaining))

    def _turn_hv_on(self):
        self._sample_voltage()
        changed = []
        complete = 0
        for switch in self.plan.switches:
            self.control.check()
            expected = switch.on_readback
            observed = self._binary_value(switch.readback)
            self.record({"event": "hv_readback", "step": self.step, "device": switch.name,
                         "pv": switch.readback, "value": observed})
            if observed == expected:
                complete += 1
            else:
                self.io.check_write(switch.command)
                changed.append((switch, expected))
        self._hv_progress(complete)

        for switch, expected in changed:
            self.control.check()
            desired = switch.on_command
            self._put(switch.command, desired, switch.name)
            deadline = time.monotonic() + self.plan.hv_timeout
            while True:
                self.control.check()
                observed = self._binary_value(switch.readback)
                if observed == expected:
                    complete += 1
                    self.record({"event": "hv_readback", "step": self.step, "device": switch.name,
                                 "pv": switch.readback, "value": observed})
                    self._hv_progress(complete)
                    break
                remaining = deadline - time.monotonic()
                if remaining <= 0:
                    raise TimeoutError(f"{switch.name}: HV readback {switch.readback} stayed at {observed}.")
                self.control.stop.wait(min(0.2, remaining))

        for switch in self.plan.switches:
            self.control.check()
            expected = switch.on_readback
            if self._binary_value(switch.readback) != expected:
                raise RuntimeError(f"{switch.name}: HV changed before the step completed.")
        self._sample_voltage()

    def _hv_progress(self, complete):
        self.update("detail", self.step, f"{complete}/{len(self.plan.switches)} HV switches at target")

    def _put(self, name, value, device=None):
        self.control.check()
        event = {"step": self.step, "device": device, "pv": name, "value": value}
        self.record({"event": "command_requested", **event})
        self.control.check()
        self.io.put(name, value)
        self.record({"event": "command_acknowledged", **event})

    def _sample_voltage(self):
        for name in (self.runtime.voltage_set, self.runtime.voltage_readback):
            self.control.check()
            try:
                value = self.io.sample(name).value
                self.record({"event": "voltage", "step": self.step, "pv": name, "value": value})
            except (RuntimeError, ValueError) as exc:
                self.record({"event": "voltage_unavailable", "step": self.step, "pv": name, "detail": str(exc)})

    def _cycle_magnets(self):
        with self._lock(f"{self.runtime.context.control_backend.name}_magnet_cycle"):
            groups = self.plan.cycle_groups
            total = sum(len(group.magnets) for group in groups)
            report, record = self._magnet_callbacks(total)
            for group in groups:
                for magnet in group.magnets:
                    self.control.check()
                    self.io.check_write(magnet.set_pv)
            for group in groups:
                self.control.check()
                record({"event": "cycle_group", "parameters": asdict(group.parameters),
                        "magnets": [magnet.name for magnet in group.magnets]})
                run_cycles(group.magnets, group.parameters, self.io, self.control.stop, report, record)

    def _zero_magnets(self):
        with self._lock(f"{self.runtime.context.control_backend.name}_magnet_cycle"):
            report, record = self._magnet_callbacks(len(self.runtime.magnets))
            record({"event": "zero_parameters", "parameters": asdict(self.plan.zero)})
            run_to_zero(self.runtime.magnets, self.plan.zero, self.io, self.control.stop, report, record)

    def _magnet_callbacks(self, count):
        completed = set()
        last_update = 0.0

        def report(name, initial, setting, readback, status):
            nonlocal last_update
            if status == COMPLETE:
                if name not in completed:
                    self.record({"event": "current_verified", "step": self.step, "device": name,
                                 "value": setting, "readback": readback})
                completed.add(name)
            else:
                completed.discard(name)
            now = time.monotonic()
            if now - last_update >= 0.25 or len(completed) == count:
                last_update = now
                self.update("detail", self.step,
                            f"{len(completed)}/{count} magnets complete · {name}: {status}")

        def record(event):
            self.record({"step": self.step, **event})

        return report, record
