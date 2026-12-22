"""Opt-in ordering of exchangeable rows in physical setpoint coordinates."""

from __future__ import annotations

import json
import time
from collections.abc import Callable, Mapping, Sequence
from contextlib import contextmanager
from copy import deepcopy
from pathlib import Path
from uuid import uuid4

import numpy as np

from .optimizer_capabilities import supports_batch_reordering


class MovementError(RuntimeError):
    """A requested move could not be validated."""


class InitialPlanRejected(MovementError):
    """The first batch failed movement validation before any visit was attempted."""


def check_batch_support(optimizer, config):
    if not isinstance(config, Mapping):
        raise ValueError("movement_policy must be a mapping")
    if config.get("order", "original") in ("original", "monitor"):
        return
    if not supports_batch_reordering(optimizer, online=False):
        raise ValueError(f"{optimizer} does not submit exchangeable batches. "
                         "Use original order for logging and step limits.")


def _number(value, label, *, positive=False):
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"{label} must be numeric")
    if not np.isfinite(value) or value < 0 or (positive and value == 0):
        raise ValueError(f"Invalid {label}: {value}")
    return float(value)


class MovementPolicy:
    """Names include followers. All distances and limits refer to the mapped axes."""

    def __init__(self, names: Sequence[str], config: Mapping):
        self.names = tuple(names)
        if not self.names or len(set(names)) != len(names) or not all(
            isinstance(name, str) and name.strip() for name in names
        ):
            raise ValueError("Movement needs unique, nonempty axis names")
        if not isinstance(config, Mapping) or set(config) - {"order", "axes"}:
            raise ValueError("movement_policy accepts only order and axes")
        self.order = config.get("order", "original")
        self.mode = self.order
        if self.order not in ("monitor", "original", "distance", "direction"):
            raise ValueError(f"Unknown movement order: {self.order!r}")
        axes = config.get("axes")
        if not isinstance(axes, Mapping) or set(axes) != set(names):
            raise ValueError(f"Movement axes must match every setpoint, including links: {names}")
        scales, limits, directions, deadbands = [], [], [], []
        for name in names:
            row = axes[name]
            if not isinstance(row, Mapping) or set(row) - {
                "scale", "max_step", "direction", "deadband"
            }:
                raise ValueError(f"Invalid movement fields for {name}")
            scales.append(_number(row.get("scale", 1), f"{name}.scale", positive=True))
            limits.append(_number(row["max_step"], f"{name}.max_step", positive=True)
                          if "max_step" in row else np.inf)
            deadbands.append(_number(row.get("deadband", 0), f"{name}.deadband"))
            direction = row.get("direction", "either")
            if direction not in ("up", "down", "either"):
                raise ValueError(f"Invalid direction for {name}")
            directions.append({"up": 1, "down": -1, "either": 0}[direction])
        self.scale = np.asarray(scales)
        self.limit = np.asarray(limits)
        self.deadband = np.asarray(deadbands)
        self.direction = np.asarray(directions)
        if self.order == "direction" and not np.any(self.direction):
            raise ValueError("Direction ordering needs a preferred direction on at least one axis")

    def point(self, x):
        vector = np.asarray(x, dtype=float)
        if vector.shape != self.limit.shape or not np.isfinite(vector).all():
            raise MovementError(f"Expected {len(self.names)} finite physical values")
        return vector.copy()

    def check_step(self, current, target):
        delta = np.abs(self.point(target) - self.point(current))
        bad = np.flatnonzero(~np.isfinite(delta) | ((delta > self.limit) & (self.order != "monitor")))
        if bad.size:
            i = bad[0]
            raise MovementError(f"{self.names[i]} step {delta[i]:g} exceeds max_step "
                                f"{self.limit[i]:g}. No clipping or intermediate writes.")

    def _deltas(self, start, points):
        points = np.asarray(points, dtype=float)
        if points.ndim != 2 or not len(points) or points.shape[1] != len(self.names):
            raise MovementError("Expected a nonempty matrix of physical setpoints")
        with np.errstate(over="raise", invalid="raise", divide="raise"):
            diff = np.diff(points, axis=0, prepend=self.point(start)[None, :])
            if not np.isfinite(diff).all() or not np.isfinite(np.abs(diff / self.scale).sum()):
                raise MovementError("Non-finite physical trajectory")
        return diff

    def statistics(self, start, points):
        delta = self._deltas(start, points)
        result = {}
        for i, name in enumerate(self.names):
            d = delta[:, i]
            signs = np.sign(d[np.abs(d) > self.deadband[i]])
            result[name] = {
                "travel": float(np.abs(d).sum()),
                "max_step": float(np.abs(d).max()),
                "mean_step": float(np.abs(d).mean()),
                "reversals": int(np.count_nonzero(np.diff(signs))),
                "opposite": int(np.sum(signs * self.direction[i] < 0)),
                "over_limit": int(np.sum(np.abs(d) > self.limit[i])),
            }
        return {"normalized_travel": float(np.abs(delta / self.scale).sum()), "axes": result}

    def plan(self, start, points) -> np.ndarray:
        """Return original row indices in visit order, never modified targets.

        Try the original route and bounded nearest-neighbor searches. A feasible
        original sequence provides a per-axis peak limit and a travel ceiling.
        """
        points = np.asarray(points, dtype=float)
        delta = self._deltas(start, points)
        original = np.arange(len(points))
        peak = np.abs(delta).max(axis=0)
        valid = bool(np.all(peak <= self.limit))
        if self.order == "monitor":
            return original
        if self.order == "original" or len(points) == 1:
            if not valid:
                self.check_step(np.zeros_like(peak), peak)
            return original
        cap = peak if valid else self.limit
        distances = np.abs(delta / self.scale).sum()
        best = original if valid else None
        directional = self.order == "direction"

        def score(d):
            contrary = int((d * self.direction < -self.deadband).sum()) if directional else 0
            return contrary, float(np.abs(d / self.scale).sum())

        best_score = score(delta) if valid else (np.inf, np.inf)
        # Vary the first edge to avoid stranding an otherwise reachable last point.
        for first_choice in range(min(12, len(points))):
            remaining = np.ones(len(points), dtype=bool)
            cur = np.asarray(start)
            route = []
            for j in range(len(points)):
                step = points - cur
                possible = np.flatnonzero(remaining & (np.abs(step) <= cap).all(axis=1))
                rank = first_choice if j == 0 else 0
                if len(possible) <= rank:
                    break
                d = step[possible]
                lengths = np.abs(d / self.scale).sum(axis=1)
                against = (d * self.direction < -self.deadband).sum(axis=1)
                priority = (lengths, against) if directional else (lengths,)
                i = possible[np.lexsort(priority)[rank]]
                route.append(i)
                remaining[i] = False
                cur = points[i]
            if not route:
                break
            if len(route) == len(points):
                trial = score(self._deltas(start, points[route]))
                if trial < best_score and (not valid or trial[1] <= distances):
                    best, best_score = np.asarray(route), trial
        if best is None:
            raise MovementError("No complete route found within max_step. Batch was not started.")
        return best

    def reset_history(self):
        """Discard planning state after an interrupted batch or unbatched move."""


class MovementSession:
    """Per-run state for a serial backend. Planning and actual visits are logged separately."""

    def __init__(self, policy: MovementPolicy, read: Callable, project: Callable,
                 log_path: str | Path, *, tolerance=None, source=None):
        self.policy = policy
        self.read = read
        self.project = project
        self.log_path = Path(log_path)
        self.source = source or ("readback" if tolerance is not None else "simulation")
        self.tolerance = None if tolerance is None else policy.point(tolerance)
        if self.tolerance is not None and (self.tolerance < 0).any():
            raise ValueError("Movement readback tolerance cannot be negative")
        self.session_id = uuid4().hex
        self.batch_id = 0
        self.attempts = 0
        self.completed = 0
        self.elapsed_s = 0.0
        self._travel = np.zeros(len(policy.names))
        self._peak = np.zeros(len(policy.names))
        self._over_limit = np.zeros(len(policy.names), dtype=int)
        self._opposite = np.zeros(len(policy.names), dtype=int)
        self._reversals = np.zeros(len(policy.names), dtype=int)
        self.visit = {}
        self._last_direction = np.zeros(len(policy.names), dtype=int)
        self._last_position = None

    def summary(self):
        """Settled endpoint differences only. Gaps never count as an operator move."""
        return {
            "attempts": self.attempts, "completed": self.completed,
            "elapsed_s": self.elapsed_s,
            "normalized_travel": float((self._travel / self.policy.scale).sum()),
            "axes": {
                name: {"travel": float(self._travel[i]), "max_step": float(self._peak[i]),
                       "mean_step": float(self._travel[i]) / max(1, self.completed),
                       "reversals": int(self._reversals[i]), "opposite": int(self._opposite[i]),
                       "over_limit": int(self._over_limit[i])}
                for i, name in enumerate(self.policy.names)
            },
        }

    def _log(self, event, *, move_id=None, **details):
        record = dict(session=self.session_id, time_ns=time.time_ns(), event=event,
                      move_id=self.attempts if move_id is None else move_id,
                      source=self.source,
                      axes=self.policy.names, **self.visit, **details)
        self.log_path.parent.mkdir(parents=True, exist_ok=True)
        with self.log_path.open("a", encoding="utf-8") as stream:
            stream.write(json.dumps(record, allow_nan=False, ensure_ascii=False) + "\n")

    def bind(self, evaluate_one: Callable) -> Callable:
        """Adapt a single-point evaluator to the optimizer's vector or matrix calls.

        The evaluator owns each move and any per-visit controls. Never retry a
        failed call as a different input shape, since a move may have started.
        """
        def evaluate(x):
            candidates = np.asarray(x, dtype=float)
            if candidates.ndim == 1:
                return evaluate_one(candidates)
            return self.evaluate_batch(candidates, evaluate_one)

        return evaluate

    def evaluate_batch(self, candidates, evaluate_one):
        """Route a vectorized call, then rebuild each result column in candidate order."""
        rows = self.run_batch(candidates, evaluate_one)

        def stack(values):
            return np.vstack([np.asarray(val, dtype=float).reshape(1, -1) for val in values])

        first = rows[0]
        if isinstance(first, tuple):
            return tuple(stack(column) for column in zip(*rows, strict=True))
        if isinstance(first, Mapping):
            if any(set(r) != set(first) for r in rows):
                raise ValueError("Inconsistent movement result keys")
            return {key: (stack([r[key] for r in rows])
                          if key in ("objectives", "constraints", "objective")
                          else [r[key] for r in rows]) for key in first}
        return stack(rows)

    def run_batch(self, candidates, evaluate_one):
        """Only for a declared exchangeable batch. Row IDs distinguish duplicate settings."""
        x = np.asarray(candidates, dtype=float)
        self.batch_id += 1
        self.visit = {"batch": self.batch_id}
        try:
            if x.ndim != 2 or not len(x) or not np.isfinite(x).all():
                raise MovementError("Expected a finite, nonempty candidate matrix")
            start = self.policy.point(self.read())
            targets = np.vstack([self.policy.point(self.project(row)) for row in x])
            order = np.asarray(self.policy.plan(start, targets))
            if (order.shape != (len(x),) or order.dtype.kind not in "iu"
                    or not np.array_equal(np.sort(order), np.arange(len(x)))):
                raise MovementError("Movement plan must visit every candidate exactly once")
            self._log("plan", start=start.tolist(), order=order.tolist(), mode=self.policy.mode,
                      targets=targets.tolist(), original=self.policy.statistics(start, targets),
                      planned=self.policy.statistics(start, targets[order]))
            outputs = [None] * len(x)
            for number, row in enumerate(order):
                self.visit.update(row=int(row), visit=number)
                # A measurement function may reuse the same array on every call.
                outputs[row] = deepcopy(evaluate_one(x[row].copy()))
            return outputs
        except BaseException as exc:
            self.policy.reset_history()
            self._log("batch_failed", error=str(exc))
            if isinstance(exc, MovementError) and not self.attempts and "visit" not in self.visit:
                raise InitialPlanRejected(str(exc)) from exc
            raise
        finally:
            self.visit = {}

    @contextmanager
    def move(self, x, purpose):
        """Read positions around an operation explicitly wrapped by the backend."""
        started = time.monotonic()
        phase = "rejected"
        info = {"purpose": purpose}
        if not self.visit:
            self.policy.reset_history()
        try:
            target = self.policy.point(self.project(x))
            info["target"] = target.tolist()
            before = self.policy.point(self.read())
            info["before"] = before.tolist()
            self.policy.check_step(before, target)
            self._log("request", move_id=self.attempts + 1, **info)
            self.attempts += 1
            phase = "failed"
            yield
            after = self.policy.point(self.read())
            info["after"] = after.tolist()
            if self.tolerance is not None and np.any(np.abs(after - target) > self.tolerance):
                raise MovementError("Movement readback outside tolerance after write")
            self.policy.check_step(before, after)
            # An external adjustment on one supply does not invalidate the
            # observed direction of the other supplies.
            gaps = (np.ones_like(before, dtype=bool) if self._last_position is None
                    else np.abs(before - self._last_position) > self.policy.deadband)
            self._last_direction[gaps] = 0
            delta = after - before
            changed = np.abs(delta) > self.policy.deadband
            signs = np.sign(delta).astype(int)
            reversals = changed & (signs * self._last_direction < 0)
            self._last_direction[changed] = signs[changed]
            self._last_position = after
            elapsed = time.monotonic() - started
            self.completed += 1
            self.elapsed_s += elapsed
            self._travel += np.abs(delta)
            self._peak = np.maximum(self._peak, np.abs(delta))
            self._over_limit += np.abs(delta) > self.policy.limit
            self._reversals += reversals
            self._opposite += changed & (signs * self.policy.direction < 0)
            self._log("arrived", **info, elapsed_s=elapsed,
                      history_gap=bool(gaps.any()), gap_axes=gaps.tolist(),
                      reversals=reversals.tolist(), totals=self.summary())
        except BaseException as exc:
            if phase == "failed":
                self._last_position = None
            self._log(phase, **info, error=str(exc), elapsed_s=time.monotonic() - started)
            raise
