"""Blocking runner intended for a worker thread; stop never restores automatically."""
from dataclasses import dataclass
import math
import time
from .model import COMPLETE, DIRECT_SETPOINT, CurrentRamp, Cycle, Parameters, finite
from .profile_runtime import group_magnets


class Stopped(Exception):
    pass


@dataclass(frozen=True)
class RestoreRequest:
    initial: float
    reviewed_setpoint: float
    parameters: Parameters


class Simulator:
    def __init__(self, magnets):
        self.values = {}
        self.readbacks = {}
        for m in magnets:
            self.values[m.set_pv] = min(m.high, max(m.low, 0.0))
            self.readbacks[m.set_pv] = self.values[m.set_pv]

    def read(self, m):
        current = self.readbacks[m.set_pv]
        current += (self.values[m.set_pv] - current) * 0.8
        self.readbacks[m.set_pv] = current
        return self.values[m.set_pv], current

    def write(self, m, value):
        self.values[m.set_pv] = value

    def check_write(self, name):
        if name not in self.values:
            raise ValueError(f'Unknown simulated current setpoint {name}.')

    def close(self):
        pass


class EpicsIO:
    def __init__(self):
        import epics
        epics.ca.use_initial_context()
        self.channel_errors = (epics.ca.ChannelAccessException, epics.ca.CASeverityException,
                               epics.ca.ChannelAccessGetFailure)
        self.epics = epics
        self.pvs = {}

    def pv(self, name):
        if name not in self.pvs:
            self.pvs[name] = self.epics.PV(name, auto_monitor=False)
        pv = self.pvs[name]
        if not pv.wait_for_connection(timeout=1):
            raise RuntimeError(f'Could not connect to PV {name}.')
        return pv

    def read(self, m):
        return tuple(finite(self.pv(name).get(use_monitor=False, timeout=1)) for name in (m.set_pv, m.read_pv))

    def write(self, m, value):
        if not m.low <= finite(value) <= m.high:
            raise ValueError(f'{m.name} write is outside the cycle limits.')
        self.put(m.set_pv, value)

    def put(self, name, value):
        pv = self.pv(name)
        if not pv.write_access or pv.put(value, wait=True, timeout=1) != 1:
            raise RuntimeError(f'Write failed for PV {name}.')

    def check_write(self, name):
        if not self.pv(name).write_access:
            raise RuntimeError(f'No write access to PV {name}.')

    def close(self):
        for pv in self.pvs.values():
            pv.disconnect()


def run_cycles(magnets, parameters, io, stop, report, record=lambda event: None, *,
               isolate_failures=False, restore=None):
    def make_cycle(magnet, setpoint, readback):
        now = time.monotonic()
        if restore is None:
            return Cycle(magnet.low, magnet.high, setpoint, readback, parameters, now)
        request = restore[magnet.set_pv]
        if not math.isclose(setpoint, request.reviewed_setpoint, rel_tol=1e-7, abs_tol=1e-6):
            raise RuntimeError("Setpoint changed since restore confirmation.")
        return CurrentRamp(
            magnet.low, magnet.high, setpoint, readback, request.parameters, now,
            [(request.initial, 'Restore initial', 0)], direct=request.parameters.mode == DIRECT_SETPOINT,
            manual_restore=True,
        )

    return _run_ramps(magnets, parameters, io, stop, report, record, make_cycle,
                      isolate_failures=isolate_failures, restoring=restore is not None)


def run_to_zero(magnets, parameters, io, stop, report, record=lambda event: None):
    """Write zero once per supply; the hardware controls the current slew rate."""
    groups = group_magnets(magnets)
    errors = (RuntimeError, ValueError, OSError, *getattr(io, 'channel_errors', ()))
    initial, deadlines, stable_since = {}, {}, {}
    # Check the entire set before issuing the first zero command.
    for group in groups:
        _check_stop(stop)
        magnet = group[0]
        try:
            if not magnet.low <= 0 <= magnet.high:
                raise ValueError('0 A is outside the current limits.')
            io.check_write(magnet.set_pv)
            setpoint, readback = io.read(magnet)
            initial[magnet.set_pv] = finite(setpoint)
            finite(readback)
        except errors as exc:
            raise RuntimeError(f'{magnet.name}: {exc}') from exc

    for group in groups:
        _check_stop(stop)
        magnet = group[0]
        record(dict(event='zero_requested', magnet=magnet.name, pv=magnet.set_pv, value=0))
        _check_stop(stop)
        try:
            io.write(magnet, 0)
        except errors as exc:
            raise RuntimeError(f'{magnet.name}: {exc}') from exc
        record(dict(event='write', magnet=magnet.name, pv=magnet.set_pv, value=0))
        deadlines[magnet.set_pv] = time.monotonic() + parameters.timeout
        stable_since[magnet.set_pv] = None

    while groups:
        all_complete = True
        for group in groups:
            _check_stop(stop)
            magnet = group[0]
            pv = magnet.set_pv
            try:
                setpoint, readback = map(finite, io.read(magnet))
                now = time.monotonic()
                if abs(setpoint) > 1e-6:
                    raise RuntimeError(f'Setpoint changed after writing zero: {setpoint:g} A.')
                if abs(readback) > parameters.tolerance:
                    stable_since[pv] = None
                elif stable_since[pv] is None:
                    stable_since[pv] = now
                complete = stable_since[pv] is not None and now - stable_since[pv] >= parameters.stable
                if not complete and now >= deadlines[pv]:
                    raise RuntimeError(f'Zero readback timed out: {readback:g} A '
                                       f'(tolerance ±{parameters.tolerance:g} A).')
            except errors as exc:
                raise RuntimeError(f'{magnet.name}: {exc}') from exc
            all_complete = all_complete and complete
            status = COMPLETE if complete else 'Zero sent · Waiting for readback'
            for member in group:
                report(member.name, initial[pv], setpoint, readback, status)
        if all_complete:
            break
        stop.wait(parameters.period)
    _check_stop(stop)


def _check_stop(stop):
    if stop.is_set():
        raise Stopped('Writes stopped. Supplies may still reach their last commanded setpoints.')


def _run_ramps(magnets, parameters, io, stop, report, record, make_ramp, check_write=False,
               isolate_failures=False, restoring=False):
    groups = group_magnets(magnets)
    active = {}
    attempted = set()
    supply_errors = (RuntimeError, ValueError, OSError, *getattr(io, 'channel_errors', ()))

    def supply_failure(group, exc, is_restore, *, preflight=False):
        magnet = group[0]
        if not isolate_failures:
            error = type(exc) if preflight and isinstance(exc, (RuntimeError, ValueError)) else RuntimeError
            raise error(f'{magnet.name}: {exc}') from exc
        status = 'Restore failed' if is_restore else 'Cycle failed'
        record(dict(event='supply_failed', set_pv=magnet.set_pv,
                    magnets=[m.name for m in group], status=status, reason=str(exc)))

    # Snapshot all eligible supplies before issuing the first write.
    for group in groups:
        _check_stop(stop)
        m = group[0]
        try:
            if check_write or isolate_failures:
                io.check_write(m.set_pv)
            setpoint, readback = io.read(m)
            cycle = make_ramp(m, setpoint, readback)
        except supply_errors as exc:
            supply_failure(group, exc, restoring, preflight=True)
            continue
        active[m.set_pv] = group, cycle
        record(dict(event='initial', magnets=[x.name for x in group], set_pv=m.set_pv,
                    read_pv=m.read_pv, initial=cycle.initial, low=m.low, high=m.high))
        for member in group:
            report(member.name, cycle.initial, setpoint, readback, cycle.status)

    while active:
        for pv, (group, cycle) in list(active.items()):
            _check_stop(stop)
            m = group[0]
            is_restore = restoring or cycle.stages[cycle.index][1] == 'Restore initial'
            try:
                setpoint, readback = io.read(m)
                _check_stop(stop)
                command = cycle.tick(time.monotonic(), setpoint, readback)
            except supply_errors as exc:
                supply_failure(group, exc, is_restore)
                del active[pv]
                continue
            if command is not None:
                if isolate_failures and pv not in attempted:
                    record(dict(event='first_write_attempt', set_pv=pv))
                    attempted.add(pv)
                _check_stop(stop)
                try:
                    io.write(m, command)
                except supply_errors as exc:
                    supply_failure(group, exc, is_restore)
                    del active[pv]
                    continue
                record(dict(event='write', magnet=m.name, value=command))
                setpoint = command
            for member in group:
                report(member.name, cycle.initial, setpoint, readback, cycle.status)
            if cycle.done:
                del active[pv]
                if isolate_failures:
                    record(dict(event='supply_complete', set_pv=pv, magnets=[x.name for x in group]))
        if active:
            stop.wait(parameters.period)
    _check_stop(stop)
