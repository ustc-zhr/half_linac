#!/usr/bin/env python3
"""Check the HALF VM measurement mapping without creating a PV or writing anything."""
import json
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from repo_bootstrap import ensure_repo_import_path
ensure_repo_import_path(__file__)

from half_linac.src.shared.machine_profile import MachineProfileError, load_app_context, resolve_channel
from half_linac.src.apps.emit_measure.paired_study.r0 import VARIABLES


def check_mapping(context):
    if context.profile.machine.id != "half" or context.control_backend.name != "vm":
        raise ValueError("Expected HALF VM context")
    found, missing = [], []
    required = [(name, channel) for name in (*VARIABLES, "QT02")
                for channel in ("current_set", "current_readback")]
    required.extend([("QT02", "K1"), ("PRF09", "image"), ("ICT01", "charge"), ("ICT02", "charge")])
    for element, channel in required:
        key = f"{element}.{channel}"
        try:
            resolve_channel(context, element, channel, mode="vm")
        except MachineProfileError:
            missing.append(key)
        else:
            found.append(key)
    return dict(mapped=found, missing=missing, mapping_complete=not missing,
                adapter="EpicsVariableGroup is restricted to real channels; no VM motion enabled")


if __name__ == "__main__":
    result = check_mapping(load_app_context("emit_measure", machine_id="half", control_backend="vm"))
    print(json.dumps(result, indent=2))
    sys.exit(0 if result["mapping_complete"] else 1)
