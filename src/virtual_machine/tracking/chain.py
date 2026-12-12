from __future__ import annotations

from copy import deepcopy
from dataclasses import dataclass, field, replace
from importlib import import_module
from math import sqrt
from pathlib import Path
import os
from typing import Callable
import re

from half_linac.src.shared.digital_shadow.beam_state import UNITS, BeamBoundary, BeamParticles, load_beam_state_archive
from half_linac.src.shared.digital_shadow.session import digest, file_digest
from half_linac.src.shared.machine_profile.loader import repo_root


@dataclass(frozen=True)
class Port:
    boundary: BeamBoundary
    clock: str
    representation: str
    # BeamState6D v1 defines the forward electron frame and these coordinate units.
    units: tuple = UNITS

    def check(self, path):
        if self.units != UNITS or path is None:
            raise ValueError(f"Missing beam or incompatible units at {self.boundary.boundary_id}")
        beam, _ = load_beam_state_archive(path)
        if beam.bunch_charge_c is None:
            raise ValueError(f"Missing bunch charge at {self.boundary.boundary_id}")
        representation = "particles" if isinstance(beam.payload, BeamParticles) else "moments"
        if (beam.boundary, beam.reference.clock_id, representation) != (
            self.boundary, self.clock, self.representation
        ):
            raise ValueError(f"Beam does not match {self.boundary.boundary_id} (plane, clock or representation)")
        return beam


@dataclass(frozen=True)
class Capabilities:
    entrance: Port | None = None
    exit: Port | None = None
    diagnostics: frozenset = frozenset()


def handoff_summary(beam):
    """Physical values at the validated exit plane, in operator display units."""
    covariance = beam.as_moments().payload.covariance
    summary = {
        "boundary": beam.boundary.boundary_id,
        "p_ref_mev_c": beam.reference.p_ref_mev_c,
        "charge_magnitude_pc": abs(beam.bunch_charge_c) * 1e12,
        "sigma_x_mm": sqrt(covariance[0, 0]) * 1e3,
        "sigma_y_mm": sqrt(covariance[2, 2]) * 1e3,
    }
    if isinstance(beam.payload, BeamParticles):
        summary["macroparticles"] = len(beam.payload.coordinates)
    return summary


@dataclass
class Output:
    beam: Path | None = None
    readings: dict = field(default_factory=dict)  # (element, channel, unit) -> scalar or image
    workbench: dict | None = None
    handoff: dict | None = None


@dataclass
class Context:
    runtime: object
    state: dict
    plan: object = None
    progress: Callable[[str], None] = print
    stopped: Callable[[], bool] = lambda: False

    @property
    def targets(self):
        from .diagnostics import channels
        return channels(self.plan, self.state)


@dataclass(frozen=True)
class Stage:
    spec: dict
    adapter: object
    ports: Capabilities


def resolve_settings(spec, overrides=None):
    """Freeze configured and operator-supplied resource paths relative to the repository."""
    result = dict(overrides or {})
    for name, default in spec.get("resources", {}).items():
        if isinstance(default, dict):
            default = os.getenv(default["env"]) or default["default"]
        location = result.pop(name, default)
        if location and re.fullmatch(r"\$[A-Za-z_][A-Za-z0-9_]*", os.fspath(location)):
            location = os.getenv(os.fspath(location)[1:], "")
        if location:
            path = Path(location).expanduser()
            result[name] = str((path if path.is_absolute() else repo_root() / path).resolve())
    return result


def chain_signature(config):
    # Resource locations are frozen in the job; moving a benchmark does not revoke its saved beam.
    stages = [{k: v for k, v in stage.items() if k != "resources"} for stage in config["stages"]]
    return digest(dict(config, stages=stages))


def load_adapter(kind):
    if not re.fullmatch(r"[a-z][a-z0-9_]*", kind):
        raise ValueError(f"Invalid VM tracking kind: {kind}")
    return import_module(f"{__package__}.{kind}")


class Chain:
    def __init__(self, config, runtime, required=(), *, loader=load_adapter):
        self.stages = []
        for spec in config["stages"]:
            adapter = loader(spec["kind"])
            ports = adapter.describe(spec, config, runtime)
            for key, port in (("start", ports.entrance), ("end", ports.exit)):
                if port is None:
                    continue
                if (port.boundary.boundary_id != spec[key] or port.units != UNITS
                        or port.representation not in {"particles", "moments"} or not port.clock):
                    raise ValueError(f"Incompatible beam contract for {spec['kind']} at {spec[key]}")
            if self.stages:
                previous = self.stages[-1]
                if (previous.spec["end"] != spec["start"] or ports.entrance is None
                        or previous.ports.exit != ports.entrance):
                    raise ValueError(f"Incompatible stage boundary at {spec['start']} (plane, units, clock or beam type)")
            elif ports.entrance is not None:
                raise ValueError("First tracking stage must supply its own entrance beam")
            self.stages.append(Stage(spec, adapter, ports))
        if not self.stages or not set(required) <= self.stages[-1].ports.diagnostics:
            raise ValueError("Terminal tracking stage cannot supply the requested diagnostics")

    def run(self, context, directory, settings, *, start=0, stop=None, beam=None):
        output = Output(beam=beam)
        for index, stage in enumerate(self.stages[start:stop], start):
            if context.stopped():
                raise InterruptedError("VM tracking cancelled")
            if stage.ports.entrance:
                stage.ports.entrance.check(output.beam)
            workdir = directory / f"{index + 1}-{stage.spec['kind']}"
            workdir.mkdir(parents=True, exist_ok=False)
            run_context = replace(context, state=deepcopy(context.state))
            try:
                output = stage.adapter.run(stage, run_context, workdir, settings.get(str(index), {}), output.beam)
            except InterruptedError:
                raise
            except Exception as error:
                raise RuntimeError(f"Stage {index + 1} ({stage.spec['kind']}): {error}") from error
            if stage.ports.exit:
                output.handoff = handoff_summary(stage.ports.exit.check(output.beam))
        return output


def configured_port(spec, config, runtime, edge, representation):
    key = spec[edge]
    binding = config["boundaries"][key]
    boundary = BeamBoundary(key, runtime.profile.machine.id, file_digest(runtime.vm.bootstrap_lattice),
                            config["line"], binding["element"], binding["occurrence"], binding["edge"])
    return Port(boundary, binding["clock"], representation)
