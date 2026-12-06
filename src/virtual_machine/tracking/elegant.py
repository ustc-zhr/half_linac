"""Track the frozen VM lattice with an explicitly bound particle beam."""

from half_linac.src.shared.tracking.elegant import BeamInput, prepare_tracking, execute_tracking
from half_linac.src.shared.elegant_backend.parser import (
    _load_bpm_centroids_from_sdds, _load_watch_image_from_sdds, _load_watch_rms_from_sdds, _load_watch_scalar_from_sdds,
)
from half_linac.src.shared.elegant_backend.publisher import _resolve_watch_output_path

from .chain import Capabilities, Output, configured_port


def describe(spec, config, runtime):
    port = configured_port(spec, config, runtime, "start", "particles")
    if port.boundary.edge != "entrance" or port.boundary.occurrence != 1 or spec["end"] != "LINE_END":
        raise ValueError("ELEGANT VM requires a full line starting at a charge element")
    return Capabilities(entrance=port, diagnostics=frozenset({"bpm", "screens", "rms", "charge", "workbench"}))


def read_diagnostics(plan, state, directory):
    readings = {}
    used = set(state["usedline"])
    bpm = _load_bpm_centroids_from_sdds(directory / "one.bpmcen") if plan.bpm_specs else {}
    for item in plan.bpm_specs:
        if item.element_id in used:
            for name, column in (("x", "Cx"), ("y", "Cy")):
                readings[item.element_id, name, "m"] = bpm[item.element_id][column]

    def watch(item):
        element = state["lattice"][item.source_watch_id]
        if element["TYPE"] != "WATCH" or float(element.get("DISABLE", 0)):
            raise ValueError(f"Required diagnostic {item.source_watch_id} is disabled")
        return _resolve_watch_output_path(directory, item.source_watch_id, element)

    for item in plan.watch_image_specs:
        if item.source_watch_id in used:
            readings[item.target_element_id, item.logical_channel, "counts"] = _load_watch_image_from_sdds(
                watch(item), pixel_shape=item.pixel_shape, pixel_width_mm=item.pixel_width_mm)
    for item in plan.watch_rms_specs:
        if item.source_watch_id in used:
            x, y = _load_watch_rms_from_sdds(watch(item))
            readings[item.source_watch_id, "sigx", "mm"] = x
            readings[item.source_watch_id, "sigy", "mm"] = y
    for item in plan.watch_scalar_specs:
        if item.source_watch_id in used:
            readings[item.target_element_id, item.logical_channel, "C"] = _load_watch_scalar_from_sdds(
                watch(item), item.sdds_column)
    return readings


def validate_line(stage, state):
    entrance = stage.ports.entrance.boundary.element
    if state["usedline"][:1] != [entrance] or state["lattice"][entrance]["TYPE"] != "CHARGE":
        raise ValueError("Frozen VM line does not start at the configured CHARGE entrance")


def run(stage, context, directory, settings, beam):
    vm = context.runtime.vm
    state = context.state
    boundary = stage.ports.entrance.boundary
    validate_line(stage, state)
    _, environment, _ = prepare_tracking(
        state, vm.bootstrap_lattice, vm.bootstrap_ele, boundary, BeamInput("archived", str(beam)),
        directory, rootname="one")
    result = execute_tracking(state, directory, rootname="one", environment=environment,
                              timeout_s=stage.spec.get("timeout_s", 300), stop_requested=context.stopped)
    return Output(readings=read_diagnostics(context.plan, state, directory / "elegant"), workbench=result)
