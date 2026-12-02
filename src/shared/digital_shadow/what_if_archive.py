"""Portable QT02 what-if inputs and replay of archived ELEGANT decks."""
from contextlib import contextmanager
from datetime import datetime, timezone
import math
from pathlib import Path, PurePosixPath
import re
import shutil
import stat
from tempfile import TemporaryDirectory
import uuid
from zipfile import BadZipFile, ZipFile

import numpy as np

from half_linac.src.shared.beam_matrix import transport_beam_moments
from half_linac.src.shared.elegant_runtime import run_elegant_input
from half_linac.src.shared.machine_profile.model_backend import _load_matrix
from half_linac.src.shared.runtime_state import read_runtime_state, write_runtime_state

from .session import digest, file_digest
from .what_if import REPLAY_DECKS, WHAT_IF_CASES, WHAT_IF_COMMAND, WHAT_IF_KIND, WhatIfRequest


COMPARE_COMMAND = "compare-emittance"
COMPARE_KIND = "qt02_prf08_comparison"
REPLAY_COMMAND = "replay-what-if"
REPLAY_KIND = "qt02_prf08_replay"
ARCHIVE_COMMANDS = {COMPARE_COMMAND, REPLAY_COMMAND}
ARCHIVE_KINDS = {COMPARE_KIND, REPLAY_KIND}


def read_object(path):
    data = read_runtime_state(path)
    if not isinstance(data, dict):
        raise ValueError(f"Expected a JSON object: {Path(path).name}")
    return data


def archive_file(root, name):
    """Resolve a stored file reference within an archive."""
    root = Path(root).resolve()
    if not isinstance(name, str) or not name:
        raise ValueError("Invalid empty archive path")
    relative = PurePosixPath(name)
    if relative.is_absolute() or ".." in relative.parts or "\\" in name:
        raise ValueError(f"Invalid archive path: {name}")
    path = (root / relative).resolve()
    if not path.is_relative_to(root):
        raise ValueError(f"Archive path leaves its directory: {name}")
    return path


def resolve_job_run(directory, job):
    directory = Path(directory).resolve()
    if not job or not job.get("run_dir"):
        return directory
    saved = Path(job["run_dir"])
    if not saved.is_absolute():
        return archive_file(directory, job["run_dir"])
    run = saved.resolve()
    if run.is_relative_to(directory):
        return run
    if job.get("mode") == WHAT_IF_COMMAND and re.fullmatch(r"shadow_[0-9a-f]+", saved.name):
        moved = archive_file(directory, saved.name)
        manifest_path = archive_file(moved, "manifest.json")
        if manifest_path.is_file():
            manifest = read_object(manifest_path)
            if manifest.get("kind") == WHAT_IF_KIND and manifest.get("run_id") == saved.name:
                return moved
    raise ValueError("Job result is outside its run directory")


@contextmanager
def archive_directory(source):
    """Yield a directory or a safely extracted, single-root ZIP archive."""
    source = Path(source).expanduser().resolve()
    if source.is_dir():
        yield source
        return
    if source.suffix.lower() != ".zip":
        raise ValueError("Choose an archive directory or ZIP")
    with TemporaryDirectory(prefix="half-shadow-archive-") as temporary:
        directory = Path(temporary)
        files = set()
        try:
            with ZipFile(source) as archive:
                for entry in archive.infolist():
                    name = entry.filename.rstrip("/")
                    if (not name or stat.S_ISLNK(entry.external_attr >> 16)
                            or ":" in name.split("/")[0]):
                        raise ValueError(f"Invalid ZIP member: {entry.filename}")
                    path = archive_file(directory, name)
                    if entry.is_dir():
                        path.mkdir(parents=True, exist_ok=True)
                        continue
                    if path in files:
                        raise ValueError(f"Duplicate ZIP member: {name}")
                    files.add(path)
                    path.parent.mkdir(parents=True, exist_ok=True)
                    with archive.open(entry) as incoming, path.open("xb") as outgoing:
                        shutil.copyfileobj(incoming, outgoing)
        except (BadZipFile, RuntimeError) as error:
            raise ValueError(f"Invalid ZIP archive: {source.name}") from error
        if not files:
            raise ValueError("ZIP archive is empty")
        children = list(directory.iterdir())
        yield children[0] if len(children) == 1 and children[0].is_dir() else directory


def verify_artifacts(directory, artifacts):
    if not isinstance(artifacts, dict):
        raise ValueError("Malformed archive artifact index")
    for name, expected in artifacts.items():
        path = archive_file(directory, name)
        if not path.is_file() or file_digest(path) != expected:
            raise ValueError(f"Archive integrity check failed: {name}")


def read_prediction(directory):
    job_path = archive_file(directory, "job.json")
    job = read_object(job_path) if job_path.is_file() else {}
    if job and (job.get("schema"), job.get("mode"), job.get("status")) != (
        "digital_shadow_gui_job_v1", WHAT_IF_COMMAND, "complete"
    ):
        raise ValueError("Choose a completed QT02 what-if prediction")
    run = resolve_job_run(directory, job) if job else directory
    manifest = read_object(archive_file(run, "manifest.json"))
    if (manifest.get("schema"), manifest.get("kind"), manifest.get("status")) != (
        "digital_shadow_run_v1", WHAT_IF_KIND, "complete"
    ):
        raise ValueError("Choose a completed QT02 what-if prediction")
    artifacts = manifest.get("artifacts", {})
    if not isinstance(artifacts, dict) or not {"request.json", "result.json"} <= artifacts.keys():
        raise ValueError("Prediction manifest must bind its request and result")
    verify_artifacts(run, artifacts)
    request = WhatIfRequest.from_dict(read_object(run / "request.json"))
    result = read_object(run / "result.json")
    if (result.get("kind"), result.get("status"), result.get("input_hash")) != (
        WHAT_IF_KIND, "complete", manifest.get("input_hash")
    ) or not manifest.get("input_hash"):
        raise ValueError("Prediction result does not match its manifest")
    for case in WHAT_IF_CASES:
        outcome = result["cases"][case]
        if (outcome["k1_m2"] != getattr(request, f"{case}_k1")
                or not math.isfinite(outcome["sigma_x_mm"]) or outcome["sigma_x_mm"] <= 0):
            raise ValueError(f"Prediction result does not match the {case} request")
    delta_um = 1000 * (result["cases"]["candidate"]["sigma_x_mm"] - result["cases"]["current"]["sigma_x_mm"])
    if not math.isclose(delta_um, result["delta_sigma_x_um"], abs_tol=1e-9):
        raise ValueError("Prediction result has an inconsistent difference")
    return run, manifest, request, result, job


def verify_derived_archive(directory, manifest, result):
    if (result.get("kind") != manifest.get("kind") or result.get("status") != "complete"
            or manifest.get("status") != "complete"):
        raise ValueError("QT02 report does not match its manifest")
    artifacts = manifest["artifacts"]
    required = {"result.json", "prediction/manifest.json", "prediction/request.json", "prediction/result.json"}
    if not isinstance(artifacts, dict) or not required <= artifacts.keys():
        raise ValueError("QT02 report is missing its archived input references")
    inputs = {name: sha for name, sha in artifacts.items() if name != "result.json"}
    if manifest.get("input_hash") != result.get("input_hash") or digest(inputs) != result["input_hash"]:
        raise ValueError("QT02 report inputs do not match its manifest")
    verify_artifacts(directory, artifacts)


def copy_prediction(run, destination, manifest, request, job):
    present = {name for name in REPLAY_DECKS if archive_file(run, name).is_file()}
    copied = {"manifest.json", *manifest["artifacts"]} | present
    for name in sorted(copied):
        target = destination / name
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(archive_file(run, name), target)
    verify_artifacts(destination, manifest["artifacts"])
    return {"run_id": manifest["run_id"], "input_hash": manifest["input_hash"],
            "finished_at": job.get("finished_at") or manifest.get("finished_at"),
            "beam": request.as_metadata()["beam"],
            "engine_sha256": manifest.get("elegant_sha256"), "model_hashes": manifest.get("model_hashes", {}),
            "replay_inputs": {name: {"sha256": file_digest(destination / name),
                                     "verified_from": "prediction" if name in manifest["artifacts"] else "import"}
                              for name in sorted(present)}}


def finish_archive(directory, kind, result):
    artifacts = {path.relative_to(directory).as_posix(): file_digest(path)
                 for path in sorted(directory.rglob("*")) if path.is_file() and not path.name.endswith(".lock")}
    result = {**result, "kind": kind, "status": "complete", "input_hash": digest(artifacts), "comparisons": []}
    write_runtime_state(directory / "result.json", result)
    artifacts["result.json"] = file_digest(directory / "result.json")
    write_runtime_state(directory / "manifest.json", {
        "schema": "digital_shadow_run_v1", "run_id": directory.name, "kind": kind,
        "input_hash": result["input_hash"], "status": "complete",
        "finished_at": datetime.now(timezone.utc).isoformat(), "artifacts": artifacts,
    })
    return {**result, "run_dir": str(directory)}


# Only the first-order command set emitted by the local QT02 optics pipeline is replayable.
_NUMBER = r"[+-]?(?:\d+(?:\.\d*)?|\.\d+)(?:[eE][+-]?\d+)?"
_NAME = r"[A-Za-z][A-Za-z0-9_]*"
_OPTICS_COMMANDS = {
    "run_setup": ("combine_bunch_statistics default_order random_number_seed p_central "
                  "always_change_p0 tracking_updates", {"lattice": "optics.lte", "use_beamline": "EMIT_QT02_PRF08"}),
    "run_control": ("n_steps reset_rf_for_each_step restrict_fiducialization", {}),
    "twiss_output": ("matched beta_x beta_y alpha_x alpha_y concat_order statistics", {"filename": "%s.twi"}),
    "matrix_output": ("individual_matrices full_matrix_only", {"sdds_output": "%s.mat"}),
    "error_control": ("clear_error_settings", {}),
    "error_element": ("amplitude cutoff bind", {"name": "*", "element_type": "QUAD", "item": "FSE", "type": "gaussian"}),
}


def _validate_deck(directory, strength):
    commands = (directory / "optics.ele").read_text(encoding="utf-8")
    sections = re.findall(r"\s*&([a-z_]+)\s+(.*?)&end\s*", commands, re.DOTALL)
    if (re.sub(r"\s*&([a-z_]+)\s+(.*?)&end\s*", "", commands, flags=re.DOTALL).strip()
            or [name for name, _ in sections] not in (list(_OPTICS_COMMANDS), list(_OPTICS_COMMANDS)[:4])):
        raise ValueError("Unsupported archived QT02 optics commands")
    for name, body in sections:
        numeric, literals = _OPTICS_COMMANDS[name]
        items = [re.fullmatch(r"\s*([a-zA-Z_0-9]+)\s*=\s*(.+?)\s*", item)
                 for item in body.split(",") if item.strip()]
        if not all(items):
            raise ValueError(f"Invalid archived optics section: {name}")
        values = {item[1].lower(): item[2].strip('"') for item in items}
        if (len(values) != len(items) or any(values.pop(key, None) != value for key, value in literals.items())
                or set(values) - set(numeric.split())
                or not all(re.fullmatch(_NUMBER, value) for value in values.values())):
            raise ValueError(f"Unsupported archived optics options: {name}")

    lattice = (directory / "optics.lte").read_text(encoding="utf-8")
    elements = []
    for line in lattice.splitlines():
        if not line.strip():
            continue
        quad = re.fullmatch(rf'QT02: QUAD,L="{_NUMBER}",K1="({_NUMBER})"', line)
        drift = re.fullmatch(rf'({_NAME}): DRIF,L="{_NUMBER}"', line)
        watch = re.fullmatch(rf'({_NAME}): WATCH,FILENAME="({_NAME})\.out",MODE="(?:coord|COORD)",DISABLE="1"', line)
        if quad and not elements and float(quad[1]) == strength:
            elements.append("QT02")
        elif drift or (watch and watch[1] == watch[2]):
            elements.append((drift or watch)[1])
        elif (elements[:1] == ["QT02"] and elements[-1:] == ["PRF08"]
              and line == f"EMIT_QT02_PRF08: LINE = ({','.join(elements)})"
              and lattice.rstrip().endswith(line)):
            return
        else:
            raise ValueError("Unsupported archived QT02 lattice or strength")
    raise ValueError("Archived lattice has no supported QT02 to PRF08 line")


def replay_prediction(source, output_root):
    with archive_directory(source) as directory:
        job_path = archive_file(directory, "job.json")
        if job_path.is_file():
            archive_job = read_object(job_path)
            if archive_job.get("mode") in ARCHIVE_COMMANDS:
                if (archive_job.get("schema"), archive_job.get("status")) != ("digital_shadow_gui_job_v1", "complete"):
                    raise ValueError("Choose a completed QT02 archive")
                directory = resolve_job_run(directory, archive_job)
        archived_time = None
        if (directory / "prediction").is_dir():
            parent = read_object(archive_file(directory, "manifest.json"))
            if parent.get("schema") != "digital_shadow_run_v1" or parent.get("kind") not in ARCHIVE_KINDS:
                raise ValueError("Unsupported QT02 archive")
            result = read_object(archive_file(directory, "result.json"))
            verify_derived_archive(directory, parent, result)
            archived_time = result["prediction"]["finished_at"]
            directory = archive_file(directory, "prediction")
        run, manifest, request, original, job = read_prediction(directory)
        if not all(archive_file(run, name).is_file() for name in REPLAY_DECKS):
            raise ValueError("This prediction archive is missing its ELEGANT input files")
        executable = shutil.which("elegant")
        if executable is None:
            raise RuntimeError("ELEGANT executable is required for archived prediction replay")
        executable = Path(executable).absolute()
        engine_hash = file_digest(executable)
        destination = Path(output_root).resolve() / f"shadow_{uuid.uuid4().hex}"
        destination.mkdir(parents=True, exist_ok=False)
        saved = copy_prediction(run, destination / "prediction", manifest, request, job)
        if archived_time:
            saved["finished_at"] = archived_time
        cases = {}
        for case in WHAT_IF_CASES:
            workdir = destination / case
            workdir.mkdir()
            for suffix in ("ele", "lte"):
                name = f"{case}/model/0/optics.{suffix}"
                shutil.copyfile(destination / "prediction" / name, workdir / f"optics.{suffix}")
            strength = getattr(request, f"{case}_k1")
            _validate_deck(workdir, strength)
            run_elegant_input("optics.ele", "optics.log", workdir=workdir, executable=executable,
                              timeout_s=request.model_timeout_s)
            matrix = _load_matrix(workdir / "optics.mat")
            variance, _, _ = transport_beam_moments(matrix[:2, :2], request.beam.x_moments)
            if not np.isfinite(matrix).all() or not math.isfinite(variance) or variance <= 0:
                raise ValueError(f"Invalid replay matrix or variance: {case}")
            width = 1000 * math.sqrt(variance)
            original_mm = original["cases"][case]["sigma_x_mm"]
            cases[case] = {"k1_m2": strength, "sigma_x_mm": width, "original_sigma_x_mm": original_mm,
                           "difference_mm": width - original_mm}
        return finish_archive(destination, REPLAY_KIND, {
            "prediction": saved, "engine_sha256": engine_hash, "cases": cases,
        })
