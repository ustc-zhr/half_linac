"""Immutable, PV-independent observation data for the VM workbench."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

from half_linac.src.shared.runtime_state import write_runtime_state
from half_linac.src.shared.tracking.results import occurrences, columns, collect_results, tracked_twiss


def input_version(state):
    # A manual submission does not change the beam currently driving the machine.
    if "tracking_request" in state:
        state = {k: v for k, v in state.items() if k != "tracking_request"}
    return hashlib.sha256(json.dumps(state, sort_keys=True).encode()).hexdigest()


def observation_dir(runtime_json):
    return Path(runtime_json).parent / '.vm-workbench'


def save_observation(path, data):
    write_runtime_state(path, data)
