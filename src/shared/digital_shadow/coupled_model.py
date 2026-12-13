"""Run the HALF P0 injector and ELEGANT tracking in one offline archive."""

from dataclasses import replace
from datetime import datetime, timezone
import os
from pathlib import Path
import shutil
import uuid

from half_linac.src.shared.machine_state import load_snapshot, save_snapshot
from half_linac.src.shared.runtime_state import read_runtime_state, write_runtime_state

from .impact_model import IMPACT_SNAPSHOT, WORKING_POINT, load_impact_reference, run_preinjector
from .coupled_capture import coupled_inputs
from .particle_capture import EVIDENCE_FILE
from .particle_model import (
    PARTICLE_RUN_KIND, ParticleModelRequest, _apply_saved_quadrupoles, downstream_sources, downstream_state,
    _screen_outputs, _stage_resources, end_particles as _end_particles, quadrupole_fields, run_downstream,
)
from .session import digest, file_digest
from .solenoid_map import MAP_NAME


def _prepare(context, request, directory, prepare_only, *, captured, manifest):
    snapshot = captured[0] if captured is not None else load_snapshot(request.snapshot_path)
    save_snapshot(directory / "machine_snapshot.json", snapshot)
    manifest["snapshot_id"] = snapshot.snapshot_id
    full_line = request.impact_variant == IMPACT_SNAPSHOT
    if not full_line and (snapshot.machine_id != "half" or snapshot.backend != "vm"):
        raise ValueError("Coupled tracking requires a saved HALF VM snapshot")
    if full_line:
        evidence = captured[1] if captured is not None else read_runtime_state(request.capture_evidence_path)
        write_runtime_state(directory / EVIDENCE_FILE, evidence)
        if not isinstance(evidence, dict):
            raise ValueError("Expected coupled capture evidence")
        manifest.update(capture_source=evidence.get("source"), captured_at=snapshot.capture_finished_at,
                        capture_status="captured")
    lattice, template = downstream_sources(context)
    parser, state, boundary = downstream_state(lattice, template)
    binding = None
    if full_line:
        binding = coupled_inputs(context, state, snapshot, evidence)
        write_runtime_state(directory / "applied_inputs.json", binding)
        manifest.update(snapshot_hash=binding["snapshot_hash"], capture_status="validated")
    if not prepare_only:
        if shutil.which("elegant") is None:
            raise ValueError("elegant executable is not available in PATH")
        rpn = os.environ.get("RPN_DEFNS")
        if rpn and not Path(rpn).expanduser().is_file():
            raise ValueError(f"ELEGANT RPN definitions are unavailable: {rpn}")
    _, frozen_beam = load_impact_reference(Path(request.impact_benchmark_dir), read_runtime_state(WORKING_POINT))
    if frozen_beam.boundary != boundary:
        raise ValueError("The P0 handoff does not match the current ELEGANT lattice entrance")
    design = {name: float(state["lattice"][name]["K1"]) for name, _ in quadrupole_fields(state)} if prepare_only else {}
    _apply_saved_quadrupoles(context, state, snapshot, directory)
    if prepare_only:
        preview = directory / "downstream"
        preview.mkdir()
        _stage_resources(state, lattice.parent, preview)
        _screen_outputs(context.profile, state)
        state_path = preview / "evaluated_state.json"
        write_runtime_state(state_path, state)
        parser.json_to_lte_ele(preview / "tracking.lte", preview / "preview.ele", state_path, include_track=False)
    changes = {name: {"design": value, "applied": float(state["lattice"][name]["K1"])}
               for name, value in design.items() if value != float(state["lattice"][name]["K1"])}
    return snapshot, binding, changes


def run_coupled(context, request, output_root, *, progress=None, prepare_only=False, capture=None):
    directory = Path(output_root).resolve() / f"shadow_{uuid.uuid4().hex}"
    directory.mkdir(parents=True, exist_ok=False)
    upstream, downstream = directory / "upstream", directory / "downstream"
    stages = {path.name: {"directory": path.name, "status": "pending"} for path in (upstream, downstream)}
    manifest = {"schema": "digital_shadow_run_v1", "kind": PARTICLE_RUN_KIND, "run_id": directory.name,
                "scope": "coupled", "impact_variant": request.impact_variant, "status": "running", "stages": stages,
                "started_at": datetime.now(timezone.utc).isoformat()}
    manifest_path = directory / "manifest.json"
    request_path = directory / "request.json"
    result_path = directory / "result.json"
    write_runtime_state(manifest_path, manifest)
    active = None
    if progress is None:
        progress = lambda _message: None

    try:
        write_runtime_state(request_path, request.as_metadata())
        captured = None
        if capture is not None:
            if request.impact_variant != IMPACT_SNAPSHOT:
                raise ValueError("A live capture requires the full-line snapshot working point")
            manifest["capture_source"] = "real"
            manifest["capture_status"] = "capturing"
            write_runtime_state(manifest_path, manifest)
            progress("Capturing HALF gun HV, solenoid B setpoints and quadrupoles")
            captured = capture()
        progress("Validating saved snapshot and P0 handoff")
        snapshot, binding, quad_changes = _prepare(context, request, directory, prepare_only,
                                                  captured=captured, manifest=manifest)
        if binding:
            progress(f"Frozen {binding['source']} snapshot · {binding['captured_at']}")
        snapshot_path = directory / "machine_snapshot.json"
        snapshot_sha256 = file_digest(snapshot_path)
        archived_request = replace(request, snapshot_path=snapshot_path.name,
                                   capture_evidence_path=EVIDENCE_FILE if binding else None)
        write_runtime_state(request_path, archived_request.as_metadata())
        upstream_request = ParticleModelRequest(scope="preinjector", impact_benchmark_dir=request.impact_benchmark_dir,
            impact_library_dir=request.impact_library_dir, model_timeout_s=request.model_timeout_s,
            impact_variant=request.impact_variant, solenoid_currents_a=request.solenoid_currents_a,
            gun_voltage_kv=request.gun_voltage_kv, gun_voltage_snapshot=request.gun_voltage_snapshot,
            impact_macroparticles=request.impact_macroparticles,
            impact_charge_pc=request.impact_charge_pc,
            parameter_source="snapshot" if binding else "design", snapshot_path=str(snapshot_path) if binding else None,
            capture_evidence_path=str(directory / EVIDENCE_FILE) if binding else None)
        active = stages["upstream"]
        active["status"] = "running"
        write_runtime_state(manifest_path, manifest)
        beam_result = run_preinjector(upstream_request, directory, directory=upstream, context=context,
                                      progress=lambda message: progress(f"IMPACT-T · {message}"), prepare_only=prepare_only)
        if beam_result["status"] == "interrupted":
            raise KeyboardInterrupt
        if prepare_only:
            staged = read_runtime_state(upstream / "manifest.json")
            artifacts = staged["artifacts"]
            comparison = {name: {"p0_sha256": sha, "prepared_sha256": artifacts[f"impact/{name}"],
                                 "changed": artifacts[f"impact/{name}"] != sha}
                          for name, sha in staged["reference_inputs"].items()}
            write_runtime_state(directory / "input_diff.json", {
                "snapshot_id": snapshot.snapshot_id, "reference": "P0 injector and ALL_MAIN design quadrupoles",
                "impact_inputs": comparison, "dc_gun": staged.get("dc_gun"), "solenoid_map": MAP_NAME,
                "quadrupole_changes_m2": quad_changes, "lattice_sha256": file_digest(downstream / "tracking.lte"),
                "handoff": "Bunch charge and reference momentum are supplied by tracking at the native plane."})
            for stage in stages.values():
                stage["status"] = "prepared"
            manifest.update(status="prepared", deck_sha256=beam_result["deck_sha256"],
                            lattice_sha256=file_digest(downstream / "tracking.lte"))
            return {"run_dir": str(directory), "status": "prepared", "snapshot_id": snapshot.snapshot_id}
        active["status"] = "complete"
        active = None
        handoff_path = upstream / beam_result["handoff_path"]
        manifest["impact_handoff"] = read_runtime_state(handoff_path)
        manifest["beam_statistics"] = beam_result["beam_statistics"]
        manifest["deck_sha256"] = beam_result["deck_sha256"]
        if file_digest(snapshot_path) != snapshot_sha256:
            raise ValueError("Saved machine snapshot changed inside the coupled archive")
        if binding and digest(read_runtime_state(directory / EVIDENCE_FILE)) != binding["evidence_hash"]:
            raise ValueError("Capture evidence changed inside the coupled archive")

        active = stages["downstream"]
        active["status"] = "running"
        write_runtime_state(manifest_path, manifest)
        progress(f"ELEGANT · Tracking ALL_MAIN with snapshot {snapshot.snapshot_id}")
        downstream_request = ParticleModelRequest(beam_source="archived",
            beam_path=str(upstream / beam_result["beam_path"]), parameter_source="snapshot",
            snapshot_path=str(snapshot_path), handoff_path=str(handoff_path), model_timeout_s=request.elegant_timeout_s,
            capture_evidence_path=str(directory / EVIDENCE_FILE) if binding else None)
        tracked = run_downstream(context, downstream_request, downstream)
        active["status"] = tracked["status"]
        if (downstream / "tracking-view.json").is_file():
            view = read_runtime_state(downstream / "tracking-view.json")
            view["stages"] = [dict(name=name, status=stage["status"]) for name, stage in stages.items()]
            write_runtime_state(directory / "tracking-view.json", view)
        end_particles = _end_particles(downstream / "elegant/tracking.cen")
        active = None
        manifest["input_hash"] = digest({"request": archived_request.as_metadata(), "snapshot_sha256": snapshot_sha256,
            "upstream": beam_result["input_hash"], "downstream": tracked["input_hash"]})
        result = {"kind": PARTICLE_RUN_KIND, "scope": "coupled", "run_id": directory.name,
                  "status": tracked["status"], "input_hash": manifest["input_hash"],
                  "impact_variant": request.impact_variant, "deck_sha256": manifest["deck_sha256"],
                  "predictions": tracked["predictions"], "comparisons": [],
                  "beam_statistics": beam_result["beam_statistics"], "end_particles": end_particles}
        write_runtime_state(result_path, result)
        manifest["status"] = result["status"]
    except KeyboardInterrupt:
        if active is not None:
            active["status"] = "interrupted"
        result_path.unlink(missing_ok=True)
        manifest.update(status="interrupted", error={"message": "Coupled tracking interrupted"})
        return {"run_dir": str(directory), "status": "interrupted"}
    except (RuntimeError, ValueError, TypeError, KeyError, IndexError, OSError) as error:
        if active is not None:
            active["status"] = "failed"
        result_path.unlink(missing_ok=True)
        manifest.update(status="failed", error={"type": type(error).__name__, "message": str(error)})
        raise RuntimeError(f"Coupled model failed: {error}; see {manifest_path}") from error
    finally:
        if manifest.get("capture_status") in ("capturing", "captured"):
            manifest["capture_status"] = manifest["status"]
        manifest["finished_at"] = datetime.now(timezone.utc).isoformat()
        names = ("request.json", "machine_snapshot.json", "model_snapshot.json", "result.json", EVIDENCE_FILE,
                 "applied_inputs.json", "input_diff.json", "downstream/tracking.lte",
                 "upstream/manifest.json", "downstream/manifest.json", "tracking-view.json")
        manifest["artifacts"] = {name: file_digest(directory / name) for name in names if (directory / name).is_file()}
        write_runtime_state(manifest_path, manifest)
    return {**result, "run_dir": str(directory)}
