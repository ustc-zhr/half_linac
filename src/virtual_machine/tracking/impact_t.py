"""HALF P0 injector adapter. The native RF-to-plane drift is already tracked."""
import os
from pathlib import Path
import subprocess

import numpy as np

from half_linac.src.shared import solenoid_calibration
from half_linac.src.shared.digital_shadow import beam_state, impact_model, solenoid_map
from half_linac.src.shared.digital_shadow.particle_model import ParticleModelRequest, _read_impact_handoff
from half_linac.src.shared.digital_shadow.session import file_digest
from half_linac.src.shared.runtime_state import read_runtime_state
from half_linac.src.shared.tracking import impact as impact_view

from .chain import Capabilities, Output, configured_port


HANDOFF_NOTE = ("Native plane 264 at 9.2994809 m → C#1 entrance, 0 mm extra drift. "
                "The mechanical reference is provisional.")


def fields():
    return [("benchmark", "P0 benchmark directory", "", "directory"),
            ("library", "IMPACT-T library directory", "", "directory"),
            ('charge_pc', 'Emitted charge [pC]', '', 'source'),
            ("gun_kv", "Gun voltage magnitude [kV]", "", "value")] + [
        (name, f"{name} current [A]", "", "value") for name in solenoid_map.COILS
    ] + [("macroparticles", "Macroparticles", str(impact_model.P0_MACROPARTICLES), "numerical")]


def describe(spec, config, runtime):
    port = configured_port(spec, config, runtime, "end", "particles")
    if (spec["start"], port.boundary.machine_id, port.boundary.boundary_id) != ("CATHODE", "half", "ELEGANT_ENTRANCE"):
        raise ValueError("HALF P0 supports cathode to native plane 264 only")
    return Capabilities(exit=port)


def request(settings):
    for key in ("benchmark", "library"):
        if not settings.get(key) or not Path(settings[key]).expanduser().is_dir():
            raise ValueError(f"Choose an existing IMPACT-T {key} directory")
    currents = {name: float(settings[name]) for name in solenoid_map.COILS if settings.get(name) not in ("", None)}
    if currents:
        solenoid_map.coil_settings(currents)
    gun = settings.get("gun_kv")
    charge = settings.get('charge_pc')
    if charge not in ('', None) and not isinstance(charge, bool):
        try:
            charge = float(charge)
        except (ValueError, TypeError):
            raise ValueError('IMPACT-T emitted charge must be a positive number (pC)') from None
    count = settings.get("macroparticles")
    if count in (None, ""):
        count = impact_model.P0_MACROPARTICLES
    if isinstance(count, str):
        try:
            count = int(count)
        except ValueError:
            raise ValueError("IMPACT-T macroparticles must be an integer from 2 to 40,000") from None
    return ParticleModelRequest(scope="preinjector", impact_benchmark_dir=str(Path(settings["benchmark"]).expanduser().resolve()),
                                impact_library_dir=str(Path(settings["library"]).expanduser().resolve()),
                                gun_voltage_kv=float(gun) if gun not in ("", None) else None,
                                solenoid_currents_a=currents or None,
                                impact_macroparticles=count,
                                impact_charge_pc=charge if charge not in ('', None) else None,
                                impact_variant=impact_model.IMPACT_SOLENOIDS if currents else impact_model.IMPACT_NOMINAL)


def validate(settings):
    request(settings)


def summary(settings):
    values = []
    if settings.get("gun_kv"):
        values.append(f"Gun {settings['gun_kv']} kV")
    for name in solenoid_map.COILS:
        if settings.get(name):
            values.append(f"{name} {settings[name]} A")
    if settings.get('charge_pc') not in ('', None):
        values.append(f"Emitted {settings['charge_pc']} pC")
    physical = ", ".join(values) or "P0 nominal"
    count = settings.get("macroparticles") or impact_model.P0_MACROPARTICLES
    return f"{physical} · {count} input macroparticles"


def fingerprint(stage, settings, context):
    req = request(settings)
    root = Path(req.impact_benchmark_dir)
    point = read_runtime_state(impact_model.WORKING_POINT)
    _, beam = impact_model.load_impact_reference(root, point)
    if beam.boundary != stage.ports.exit.boundary or beam.reference.clock_id != stage.ports.exit.clock:
        raise ValueError("Native plane 264 does not match the configured downstream lattice or clock")
    source = root / "impact-t"
    engine = source / "engine/ImpactTexe"
    if file_digest(engine) != point["engine_sha256"]:
        raise ValueError("IMPACT-T executable differs from P0")
    for name, checksum in impact_model._input_checksums(source / "inputs.sha256", point).items():
        if file_digest(source / "input" / name) != checksum:
            raise ValueError(f"IMPACT-T input differs from P0: {name}")
    env = os.environ.copy()
    env["LD_LIBRARY_PATH"] = os.pathsep.join(filter(None, (req.impact_library_dir, env.get("LD_LIBRARY_PATH"))))
    libraries = subprocess.check_output(["ldd", engine], env=env, text=True)
    if "not found" in libraries:
        raise ValueError(f"Missing IMPACT-T runtime library: {libraries.strip()}")
    dependencies = [Path(token) for line in libraries.splitlines() for token in line.split() if token.startswith("/")]
    dependencies.extend([impact_model.WORKING_POINT, Path(__file__), Path(impact_model.__file__), Path(beam_state.__file__)])
    if req.solenoid_currents_a:
        dependencies.extend([Path(solenoid_map.__file__), Path(solenoid_calibration.__file__),
                             solenoid_calibration.default_calibration_path()])
        dependencies.extend(solenoid_map.FIELD_DIR / name for name, _ in set(solenoid_map.COILS.values()))
    return {"point": point["id"], "numpy": np.__version__, "gun_kv": req.gun_voltage_kv, "currents": req.solenoid_currents_a,
            "macroparticles": req.impact_macroparticles,
            'charge_pc': req.impact_charge_pc,
            "dependencies": {p.name: file_digest(p) for p in dependencies}}


def run(stage, context, directory, settings, beam):
    result = impact_model.run_preinjector(request(settings), directory, directory=directory / "injector",
                                          progress=context.progress, stop_requested=context.stopped)
    if result["status"] != "complete":
        raise InterruptedError("IMPACT-T interrupted")
    root = Path(result["run_dir"])
    path = root / result["beam_path"]
    _read_impact_handoff(root / result["handoff_path"], stage.ports.exit.check(path))
    return Output(beam=path, workbench=impact_view.collect_archive(directory))
