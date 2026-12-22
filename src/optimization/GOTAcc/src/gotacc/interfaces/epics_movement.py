"""Opt-in ordering at the evaluation boundary of the EPICS backend."""

from __future__ import annotations

from pathlib import Path
from typing import Mapping

import numpy as np

from .epics import EpicsObjective
from .movement import MovementError, MovementSession
from .movement_planning import build_movement_policy
from .optimizer_capabilities import ONLINE_REORDER_REQUIREMENT, supports_batch_reordering


def _valid_pv(name):
    return isinstance(name, str) and bool(name) and name == name.strip()


def online_policy(optimizer, config, *, write_policy, setpoints, readbacks,
                  knob_count, readback_check, readback_tol):
    """Validate GUI and script settings before constructing any EPICS channels."""
    if not isinstance(config, Mapping) or config.get("order") not in (
        "monitor", "fixed_distance", "fixed_direction"
    ):
        raise ValueError("Online movement supports Monitor, fixed_distance and fixed_direction only.")
    if config["order"] != "monitor" and not supports_batch_reordering(optimizer, online=True):
        raise ValueError(f"{ONLINE_REORDER_REQUIREMENT} Use Monitor or Off.")
    if str(write_policy).lower() not in ("none", "delta_link"):
        raise ValueError("Online movement supports independent knobs and delta_link only.")
    if not all(map(_valid_pv, setpoints)):
        raise ValueError("Movement requires nonempty setpoint PV names without surrounding whitespace.")
    policy = build_movement_policy(setpoints, config)
    if readback_check:
        if (len(readbacks) != len(setpoints) or not all(map(_valid_pv, readbacks))
                or len(set(readbacks)) != len(readbacks) or set(readbacks).intersection(setpoints)):
            raise ValueError("Movement needs an independent readback for every physical setpoint.")
        tol = np.asarray(readback_tol, dtype=float)
        if tol.shape not in ((), (knob_count,)) or not np.isfinite(tol).all() or (tol < 0).any():
            raise ValueError("Specify a finite non-negative readback tolerance per knob or a scalar.")
    return policy


class MovementEpicsObjective(EpicsObjective):
    """Keep the original snapshot, write, readback, sampling and recovery methods."""

    def __init__(self, *, movement_policy, movement_log, **kwargs):
        super().__init__(**kwargs)
        self.movement = MovementSession(
            movement_policy, self._setpoints, self._project, Path(movement_log), source="setpoint"
        )

    def _setpoints(self):
        return self._read_many_checked(self.movement.policy.names, what="movement setpoint")

    def _project(self, x):
        x = np.asarray(x, dtype=float)
        if x.shape != (len(self.knobs_pvnames),):
            raise MovementError("Expected one value per independent knob")
        if self.initial_knob_values is None or not np.isfinite(self.initial_knob_values).all():
            raise MovementError("Online movement requires a finite initial snapshot")
        linked = self.preview_linked_setpoints(x)
        return np.array([*x, *(item["value"] for item in linked)])

    def evaluate(self, x):
        with self.movement.move(x, "evaluate"):
            return super().evaluate(x)

    def evaluate_with_constraints(self, x):
        with self.movement.move(x, "evaluate"):
            return super().evaluate_with_constraints(x)
