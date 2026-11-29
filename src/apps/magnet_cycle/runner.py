"""Blocking runner intended for a worker thread; stop never restores automatically."""
import time
from .model import CurrentRamp, Cycle, finite
from .profile_runtime import group_magnets


class Stopped(Exception):
    pass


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


def run_cycles(magnets, parameters, io, stop, report, record=lambda event: None):
    _run_ramps(magnets, parameters, io, stop, report, record, Cycle)


def run_to_zero(magnets, parameters, io, stop, report, record=lambda event: None):
    def zero_ramp(low, high, initial, readback, settings, now):
        return CurrentRamp(low, high, initial, readback, settings, now, [(0, 'Go to zero', 0)])

    _run_ramps(magnets, parameters, io, stop, report, record, zero_ramp, check_write=True)
    for group in group_magnets(magnets):
        _check_stop(stop)
        magnet = group[0]
        try:
            setpoint, readback = io.read(magnet)
            if abs(setpoint) > 1e-6 or abs(readback) > parameters.tolerance:
                raise RuntimeError("Current changed after reaching zero.")
        except (RuntimeError, ValueError) as exc:
            raise type(exc)(f'{magnet.name}: {exc}') from exc


def _check_stop(stop):
    if stop.is_set():
        raise Stopped('Writes stopped. Supplies may still reach their last commanded setpoints.')


def _run_ramps(magnets, parameters, io, stop, report, record, make_ramp, check_write=False):
    groups = group_magnets(magnets)
    states = []

    # Validate every initial value before making any writes.
    for group in groups:
        _check_stop(stop)
        m = group[0]
        try:
            if check_write:
                io.check_write(m.set_pv)
            setpoint, readback = io.read(m)
            cycle = make_ramp(m.low, m.high, setpoint, readback, parameters, time.monotonic())
        except (RuntimeError, ValueError) as exc:
            raise type(exc)(f'{m.name}: {exc}') from exc
        states.append((group, cycle))
        record(dict(event='initial', magnets=[x.name for x in group], set_pv=m.set_pv,
                    read_pv=m.read_pv, initial=cycle.initial, low=m.low, high=m.high))
        for member in group:
            report(member.name, cycle.initial, setpoint, readback, cycle.status)
    while any(not cycle.done for _, cycle in states):
        _check_stop(stop)
        for group, cycle in states:
            _check_stop(stop)
            if cycle.done:
                continue
            m = group[0]
            try:
                setpoint, readback = io.read(m)
                _check_stop(stop)
                command = cycle.tick(time.monotonic(), setpoint, readback)
                if command is not None:
                    _check_stop(stop)
                    io.write(m, command)
                    record(dict(event='write', magnet=m.name, value=command))
                    setpoint = command
                for member in group:
                    report(member.name, cycle.initial, setpoint, readback, cycle.status)
            except Stopped:
                raise
            except Exception as exc:
                raise RuntimeError(f'{m.name}: {exc}') from exc
        stop.wait(parameters.period)
    _check_stop(stop)
