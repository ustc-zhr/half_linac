"""Shared ELEGANT preparation and execution for VM and offline tracking."""
from dataclasses import dataclass
from math import isclose
import os
from pathlib import Path
import shutil

from half_linac.src.shared.elegant_backend import ElegantParser
from half_linac.src.shared.elegant_backend.beam_sdds import write_elegant_beam
from half_linac.src.shared.elegant_runtime import run_elegant_input
from half_linac.src.shared.runtime_state import read_runtime_state, write_runtime_state
from half_linac.src.shared.digital_shadow.beam_state import C_M_S, BeamParticles, load_beam_state_archive, save_beam_state
from half_linac.src.shared.digital_shadow.models import positive, text
from half_linac.src.shared.digital_shadow.session import file_digest
from half_linac.src.virtual_machine.beam_source import (
    BUNCHED_BEAM, SDDS_BEAM, apply_preferred_beam_source, normalize_beam_source_config,
    reference_momentum_key, unquote_elegant_string,
)


@dataclass(frozen=True)
class BeamInput:
    beam_source: str
    beam_path: str | None = None
    handoff_path: str | None = None


def capture_legacy_workdir(state, source, directory, *, newer_than):
    """Snapshot the legacy flat workdir, plus referenced inputs outside it."""
    target = directory / "elegant"
    target.mkdir()
    mapping, refreshed = {}, []

    def copy(path):
        path = Path(path).resolve()
        if str(path) in mapping:
            return
        relative = (Path("elegant") / path.relative_to(source.resolve()) if path.is_relative_to(source.resolve())
                    else Path("external-inputs") / f"{len(mapping)}-{path.name}")
        destination = directory / relative
        destination.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(path, destination)
        mapping[str(path)] = relative.as_posix()
        if path.stat().st_mtime >= newer_than:
            refreshed.append(relative.as_posix())

    for path in sorted(source.iterdir()):
        if path.is_file() and not path.name.startswith('.'):
            copy(path)
    for name in dict.fromkeys(state['usedline']):
        for key, value in state['lattice'][name].items():
            if key in ('ZWAKEFILE', 'TRWAKEFILE', 'WAKEFILE', 'FILENAME'):
                path = source / unquote_elegant_string(value).replace('%s', 'one')
                if key != 'FILENAME' or path.is_file():
                    copy(path)
    control = state['control']
    if SDDS_BEAM in control:
        copy(source / unquote_elegant_string(control[SDDS_BEAM]['input']))
    if os.environ.get('RPN_DEFNS'):
        copy(Path(os.environ['RPN_DEFNS']).expanduser())
    write_runtime_state(directory / 'file-locations.json', dict(sources=mapping, refreshed=refreshed))
    executable = shutil.which('elegant')
    write_runtime_state(directory / 'engine.json', dict(kind='elegant', executable=executable,
        sha256=file_digest(executable) if executable else None))


def prepare_tracking(state, lattice, template, boundary, beam, directory, *, rootname="tracking",
                     environment=None, parser=None):
    """Prepare a private run using already resolved machine settings."""
    directory = Path(directory)
    inputs, workdir = directory / "inputs", directory / "elegant"
    inputs.mkdir(parents=True, exist_ok=True)
    workdir.mkdir(exist_ok=True)
    for source, name in ((lattice, "source.lte"), (template, "tracking-template.ele")):
        target = inputs / name
        if Path(source).resolve() != target.resolve():
            shutil.copyfile(source, target)
    provenance = {}
    beam_path = stage_beam(beam, state, boundary, inputs, workdir, provenance)
    environment = stage_resources(state, Path(lattice).parent, workdir, environment=environment)
    state["control"]["run_setup"]["sigma"] = "%s.sig"
    state_path = inputs / "evaluated_state.json"
    write_runtime_state(state_path, state)
    parser = parser or ElegantParser(lattice, template, boundary.line)
    parser.json_to_lte_ele(workdir / f"{rootname}.lte", workdir / f"{rootname}.ele", state_path)
    write_runtime_state(directory / "beam-input.json", provenance)
    implementation = {name: file_digest(Path(__file__).with_name(name))
                      for name in ("elegant.py", "results.py")}
    implementation["beam_diagnostics/image_fit.py"] = file_digest(
        Path(__file__).resolve().parents[1] / "beam_diagnostics/image_fit.py")
    write_runtime_state(directory / "implementation.json", implementation)
    return beam_path, environment, provenance


def execute_tracking(state, directory, *, rootname="tracking", timeout_s=300, environment=None,
                     stop_requested=None, runner=run_elegant_input):
    from .results import collect_results
    directory = Path(directory)
    executable = shutil.which("elegant", path=(environment or os.environ).get("PATH"))
    write_runtime_state(directory / "engine.json", {
        "kind": "elegant", "executable": executable,
        "sha256": file_digest(executable) if executable else None,
        "rootname": rootname, "timeout_s": timeout_s,
    })
    cancellation = {} if stop_requested is None else {"stop_requested": stop_requested}
    runner(f"{rootname}.ele", "tracking.log", workdir=directory / "elegant",
           timeout_s=timeout_s, env=environment, **cancellation)
    result = collect_results(state, directory / "elegant", rootname=rootname)
    result["stages"] = [dict(name="ELEGANT", status="complete")]
    write_runtime_state(directory / "tracking-view.json", result)
    return result


def read_impact_handoff(path, beam):
    handoff = read_runtime_state(path)
    if not isinstance(handoff, dict):
        raise ValueError("Expected an IMPACT-T handoff metadata object")
    text(handoff["source"], "IMPACT-T source trajectory")
    low, high = handoff["gate_phase_deg"]
    drift = positive(handoff["drift_in_impact_m"], "Drift tracked in IMPACT-T")
    if handoff["extra_drift_m"] != 0 or not isclose(
        handoff["native_z_m"] - handoff["rf_end_z_m"], drift, rel_tol=0, abs_tol=1e-12,
    ):
        raise ValueError("The IMPACT-T native plane must include the RF exit drift and use zero extra drift")
    frequency = positive(handoff["frequency_Hz"], "IMPACT-T gate frequency")
    phase = beam.payload.coordinates[:, 4] * (360 * frequency / C_M_S)
    if (
        handoff["selected_particles"] != len(phase)
        or handoff["p_ref_MeV_c"] != beam.reference.p_ref_mev_c
        or not isclose(handoff["selected_charge_pC"], abs(beam.bunch_charge_c) * 1e12, rel_tol=1e-12)
        or handoff["gate_clock_s"] != beam.reference.t_ref_s
        or frequency not in (rf.frequency_hz for rf in beam.reference.rf)
        or not ((low < phase) & (phase < high)).all()
    ):
        raise ValueError("IMPACT-T handoff metadata disagrees with the frozen particle archive")
    return handoff


def stage_beam(request, state, boundary, inputs, workdir, manifest):
    control = state["control"]
    setup = control["run_setup"]
    reference_key = reference_momentum_key(control)
    archived_path = None
    if request.beam_source == "generated":
        config = {"selected": BUNCHED_BEAM, BUNCHED_BEAM: control.get(BUNCHED_BEAM),
                  "twiss_output": control.get("twiss_output"), "run_setup": setup}
    else:
        particle_file = inputs / "input.sdds"
        if request.beam_source == "archived":
            beam, record = load_beam_state_archive(request.beam_path)
            if beam.boundary != boundary:
                raise ValueError("Saved beam does not match the ELEGANT model entrance (line, lattice and edge)")
            if not isinstance(beam.payload, BeamParticles):
                raise ValueError("Select saved particles; six-dimensional moments alone cannot be tracked")
            if beam.bunch_charge_c is None:
                raise ValueError("Saved beam requires an explicit bunch charge")
            if request.handoff_path:
                handoff = read_impact_handoff(request.handoff_path, beam)
                write_runtime_state(inputs / "impact-handoff.json", handoff)
                manifest["impact_handoff"] = handoff
            archived_path = save_beam_state(beam, inputs / "entrance.json")
            write_elegant_beam(beam, particle_file)
            manifest["particle_input"] = {
                "source_npz_sha256": record["data"]["sha256"],
                "sdds_sha256": file_digest(particle_file),
                "count": len(beam.payload.coordinates),
                "charge_c": beam.bunch_charge_c,
                "reference_momentum_mev_c": beam.reference.p_ref_mev_c,
            }
            reference_key = "p_central_mev"
            setup = {reference_key: str(beam.reference.p_ref_mev_c)}
            control["run_setup"]["always_change_p0"] = "0"
            state["lattice"][boundary.element]["TOTAL"] = str(abs(beam.bunch_charge_c))
        else:
            shutil.copyfile(request.beam_path, particle_file)
            archived_path = particle_file
        config = {"selected": SDDS_BEAM, "run_setup": setup, SDDS_BEAM: {
            "input": str(particle_file), "sample_interval": "1", "center_arrival_time": "0",
            "reuse_bunch": "0", "center_transversely": "0", "reverse_t_sign": "0", "sample_fraction": "1",
        }}
    normalized = normalize_beam_source_config(config, elegant_dir=workdir, reference_key=reference_key)
    apply_preferred_beam_source(control, normalized)
    if normalized["selected"] == SDDS_BEAM:
        # Known relative path keeps input deck portable and avoids quoting an arbitrary user filename.
        control[SDDS_BEAM]["input"] = '"../inputs/input.sdds"'
    return archived_path


def stage_resources(state, source_directory, workdir, *, environment=None):
    staged = {}
    for element_id in dict.fromkeys(state["usedline"]):
        for key, value in state["lattice"][element_id].items():
            if key not in ("ZWAKEFILE", "TRWAKEFILE", "WAKEFILE"):
                continue
            source = (source_directory / unquote_elegant_string(value)).resolve()
            if source not in staged:
                staged[source] = f"wake-{len(staged)}.sdds"
                shutil.copyfile(source, workdir / staged[source])
            state["lattice"][element_id][key] = staged[source]
    environment = os.environ.copy() if environment is None else environment.copy()
    if environment.get("RPN_DEFNS"):
        rpn_file = workdir / "defns.rpn"
        shutil.copyfile(Path(environment["RPN_DEFNS"]).expanduser(), rpn_file)
        environment["RPN_DEFNS"] = str(rpn_file)
    return environment
