"""Bind engine observations to the existing VM readback channels."""
from dataclasses import dataclass

import numpy as np

from half_linac.src.virtual_machine.workbench_data import occurrences


@dataclass(frozen=True)
class Channel:
    device: str
    name: str
    unit: str
    s: float
    group: str
    pv: str
    size: int = 1

    @property
    def key(self):
        return self.device, self.name, self.unit


def channels(plan, state):
    positions = {item["name"]: item["s"] for item in occurrences(state)}
    result = []
    for item in plan.bpm_specs:
        if item.element_id in positions:
            for name, pv in (("x", item.x_pv), ("y", item.y_pv)):
                result.append(Channel(item.element_id, name, "m", positions[item.element_id], "bpm", pv))
    for item in plan.watch_image_specs:
        if item.source_watch_id in positions:
            result.append(Channel(item.target_element_id, item.logical_channel, "counts", positions[item.source_watch_id],
                                  "screens", item.pv_name, item.pixel_shape[0] * item.pixel_shape[1]))
    for item in plan.watch_rms_specs:
        if item.source_watch_id in positions:
            for name, pv in (("sigx", item.x_pv), ("sigy", item.y_pv)):
                if pv:
                    result.append(Channel(item.source_watch_id, name, "mm", positions[item.source_watch_id], "rms", pv))
    for item in plan.watch_scalar_specs:
        if item.source_watch_id in positions:
            result.append(Channel(item.target_element_id, item.logical_channel, "C", positions[item.source_watch_id],
                                  "charge", item.pv_name))
    return result


def validate_readings(targets, readings):
    for target in targets:
        if target.key not in readings:
            raise ValueError(f"Missing {target.device}/{target.name} [{target.unit}]")
        value = np.asarray(readings[target.key])
        if value.size != target.size or not np.isfinite(value).all():
            raise ValueError(f"Invalid {target.device}/{target.name} [{target.unit}]")


def publish_readings(publisher, targets, readings):
    validate_readings(targets, readings)
    groups = {}
    for target in targets:
        ok = publisher.publish_value(target.pv, readings[target.key], label=f"{target.device}/{target.name}")
        groups[target.group] = ok
        if not ok:
            break
    return groups
