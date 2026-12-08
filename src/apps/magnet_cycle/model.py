"""Deterministic cycle state machine; no EPICS or Qt dependencies."""
from dataclasses import dataclass
import math


READY = 'Ready'
COMPLETE = 'Complete'
STEP_RAMP = 'step_ramp'
DIRECT_SETPOINT = 'direct_setpoint'


@dataclass(frozen=True)
class Parameters:
    cycles: int = 3
    rate: float | None = 1.0
    hold: float = 2.0
    tolerance: float = 0.05
    stable: float = 1.0
    timeout: float = 30.0
    period: float = 0.2
    mode: str = DIRECT_SETPOINT

    def __post_init__(self):
        if isinstance(self.cycles, bool) or not isinstance(self.cycles, int) or self.cycles < 1:
            raise ValueError("Cycles must be a positive integer.")
        if self.mode not in (STEP_RAMP, DIRECT_SETPOINT):
            raise ValueError(f"Unknown current mode {self.mode!r}.")
        if self.mode == STEP_RAMP or self.rate is not None:
            _validate_positive(self, ('rate',))
        _validate_positive(self, ('hold', 'tolerance', 'stable', 'timeout', 'period'))
        if self.timeout <= self.stable + self.hold:
            raise ValueError("Timeout must exceed the sum of stable time and endpoint hold.")


@dataclass(frozen=True)
class RampParameters:
    rate: float
    tolerance: float
    stable: float
    timeout: float
    period: float = 0.2

    def __post_init__(self):
        _validate_positive(self, ('rate', 'tolerance', 'stable', 'timeout', 'period'))
        if self.timeout <= self.stable:
            raise ValueError("Timeout must exceed stable time.")


def _validate_positive(parameters, names):
    for name in names:
        value = getattr(parameters, name)
        if value is None or isinstance(value, bool) or not math.isfinite(value) or value <= 0:
            raise ValueError(f"{name.capitalize()} must be finite and greater than zero.")


def finite(value):
    if value is None:
        raise ValueError("Could not read current.")
    value = float(value)
    if not math.isfinite(value):
        raise ValueError("Current must be finite.")
    return value


class CurrentRamp:
    def __init__(self, low, high, initial, readback, parameters, now, stages, *, direct=False, manual_restore=False):
        self.low, self.high, self.initial = map(finite, (low, high, initial))
        self.p = parameters
        self.direct = direct
        if not self.low < self.high:
            raise ValueError("The cycle upper endpoint must exceed the lower endpoint.")
        if not self.low <= self.initial <= self.high:
            raise ValueError(f"Initial setpoint {self.initial} A is outside the cycle range [{self.low}, {self.high}] A.")
        mismatch = abs(finite(readback) - self.initial) > self.p.tolerance
        if mismatch and not manual_restore:
            raise ValueError("The initial setpoint and readback differ by more than the tolerance.")
        self.targets = [finite(target) for target, _, _ in stages]
        if any(not self.low <= target <= self.high for target in self.targets):
            raise ValueError("A ramp target is outside the current range.")
        self.stages = stages
        self.index = 0
        self.command = self.initial
        self.last_tick = now
        self.wait_since = None
        self.stable_since = None
        self.status = READY

    @property
    def done(self):
        return self.index == len(self.targets)

    def tick(self, now, setpoint, readback):
        """Return at most one bounded command. Caller must abort on write failure."""
        setpoint, readback = finite(setpoint), finite(readback)
        if not math.isclose(setpoint, self.command, rel_tol=1e-7, abs_tol=1e-6):
            raise RuntimeError("The setpoint changed outside Magnet Cycle.")
        if self.done:
            return None
        dt = min(max(now - self.last_tick, 0), self.p.period)
        self.last_tick = now
        target = self.targets[self.index]
        _, label, hold = self.stages[self.index]
        if abs(readback - self.command) > self.p.tolerance:
            self.stable_since = None
            self.status = label + ' · Waiting for readback'
            self._check_wait(now, readback)
            return None
        if self.command != target:
            self.stable_since = None
            if self.direct:
                self.command = target
                self.wait_since = now
                self.status = label + ' · Waiting for readback'
                return self.command
            self.wait_since = None
            step = self.p.rate * dt
            if not step:
                return None
            if abs(target - self.command) <= step:
                self.command = target
            else:
                self.command += math.copysign(step, target - self.command)
            self.command = min(self.high, max(self.low, self.command))
            self.status = label + ' · Ramping'
            return self.command
        self._check_wait(now, readback)
        if self.stable_since is None:
            self.stable_since = now
        elapsed = now - self.stable_since
        self.status = label + (' · Settling' if elapsed < self.p.stable else ' · Holding')
        if elapsed >= self.p.stable + hold:
            self.index += 1
            self.wait_since = self.stable_since = None
            if self.done:
                self.status = COMPLETE
        return None

    def _check_wait(self, now, readback):
        if self.wait_since is None:
            self.wait_since = now
        elapsed = now - self.wait_since
        if elapsed > self.p.timeout:
            target, label, hold = self.stages[self.index]
            error = readback - self.command
            if abs(error) > self.p.tolerance:
                detail = "Readback tracking outside tolerance"
            else:
                duration = 0 if self.stable_since is None else now - self.stable_since
                detail = (f"Readback within tolerance for {duration:.2f} s at last check "
                          f"(required {self.p.stable:g} s stable + {hold:g} s hold)")
            raise TimeoutError(
                f"{label} timed out after {elapsed:.2f} s (limit {self.p.timeout:g} s). "
                f"{detail}. Target {target:g} A, setpoint {self.command:.9g} A, "
                f"readback {readback:.9g} A, deviation {error:+.6g} A "
                f"(tolerance ±{self.p.tolerance:g} A)."
            )


class Cycle(CurrentRamp):
    def __init__(self, low, high, initial, readback, parameters, now):
        stages = [(low, 'Go to lower', parameters.hold)]
        for index in range(1, parameters.cycles + 1):
            stages.extend((
                (high, f'Cycle {index}/{parameters.cycles} · Upper', parameters.hold),
                (low, f'Cycle {index}/{parameters.cycles} · Lower', parameters.hold),
            ))
        stages.append((initial, 'Restore initial', 0))
        super().__init__(
            low, high, initial, readback, parameters, now, stages,
            direct=parameters.mode == DIRECT_SETPOINT,
        )
