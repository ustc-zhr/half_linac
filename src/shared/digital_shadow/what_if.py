"""Predict the horizontal PRF08 response to two hypothetical QT02 strengths."""
from dataclasses import asdict, dataclass, replace
from datetime import datetime, timezone
import hashlib
import json
import math
from pathlib import Path
import shutil
import uuid

from half_linac.src.shared.beam_matrix import transport_beam_moments
from half_linac.src.shared.machine_profile.model_snapshot import build_model_snapshot
from half_linac.src.shared.runtime_state import write_runtime_state

from .models import Diagnostic, positive, text
from .pipeline import calculate_transfer_matrices, prepare_model
from .session import digest, file_digest


WHAT_IF_COMMAND = "what-if"
WHAT_IF_SCHEMA = "digital_shadow_qt02_what_if_v1"
WHAT_IF_KIND = "qt02_prf08_what_if"
WHAT_IF_CASES = ("current", "candidate")
REPLAY_DECKS = tuple(f"{case}/model/0/optics.{suffix}"
                     for case in WHAT_IF_CASES for suffix in ("ele", "lte"))


def _finite(value, label):
    try:
        number = float(value)
    except (ValueError, TypeError, OverflowError):
        raise ValueError(f"{label} must be a finite number") from None
    if isinstance(value, bool) or not math.isfinite(number):
        raise ValueError(f"{label} must be a finite number")
    return number


@dataclass(frozen=True)
class FrozenHorizontalBeam:
    scan: str
    energy_mev: float
    x_moments: tuple[float, float, float]
    fit_sha256: str
    scan_k1_range: tuple[float, float]

    def __post_init__(self):
        object.__setattr__(self, "scan", text(self.scan, "Scan ID"))
        if not self.scan.endswith("_QT02_PRF08"):
            raise ValueError("Select a QT02 → PRF08 frozen fit")
        object.__setattr__(self, "energy_mev", positive(self.energy_mev, "Entrance kinetic energy"))
        a, b, c = (_finite(value, "Horizontal entrance moment") for value in self.x_moments)
        determinant = a * c - b * b
        if a <= 0 or c <= 0 or not math.isfinite(determinant) or determinant <= 0:
            raise ValueError("Horizontal entrance covariance must be positive definite")
        object.__setattr__(self, "x_moments", (a, b, c))
        lower, upper = (_finite(value, "Archived K1") for value in self.scan_k1_range)
        if lower >= upper:
            raise ValueError("Archived K1 range must have distinct ordered bounds")
        object.__setattr__(self, "scan_k1_range", (lower, upper))
        if (not isinstance(self.fit_sha256, str) or len(self.fit_sha256) != 64
                or any(char not in "0123456789abcdef" for char in self.fit_sha256)):
            raise ValueError("Invalid frozen fit SHA-256")

    @classmethod
    def load(cls, path):
        path = Path(path).expanduser().resolve()
        with (path.parent / "plan.json").open(encoding="utf-8") as stream:
            plan = json.load(stream)
        content = path.read_bytes()
        fit = json.loads(content)["rms4"]["x"]
        if fit["fit_status"] != "valid" or fit["physical_covariance"] is not True:
            raise ValueError("The selected archive has no valid horizontal RMS fit")
        if plan["model"] != "ELEGANT first-order uncoupled QT02 entrance to PRF08":
            raise ValueError("Frozen fit plan has a different model boundary")
        strengths = plan["calibration_k1_m2"] + plan["validation_k1_m2"]
        return cls(scan=plan["scan"], energy_mev=plan["energy_mev_archive_setting"],
                   x_moments=fit["entrance_moments_si"], fit_sha256=hashlib.sha256(content).hexdigest(),
                   scan_k1_range=(min(strengths), max(strengths)))


@dataclass(frozen=True)
class WhatIfRequest:
    beam: FrozenHorizontalBeam
    current_k1: float
    candidate_k1: float

    model_line = "EMIT_QT02_PRF08"
    reference_element = "QT02"
    reference_edge = "entrance"
    diagnostics = (Diagnostic("PRF08", "sigx", "mm", "rms"),)
    model_timeout_s = 30.0

    def __post_init__(self):
        object.__setattr__(self, "current_k1", _finite(self.current_k1, "Current K1"))
        object.__setattr__(self, "candidate_k1", _finite(self.candidate_k1, "Candidate K1"))

    @property
    def energy_mev(self):
        return self.beam.energy_mev

    @classmethod
    def from_dict(cls, payload):
        if payload.get("schema") != WHAT_IF_SCHEMA:
            raise ValueError("Unsupported QT02 what-if request schema")
        return cls(FrozenHorizontalBeam(**payload["beam"]), payload["current_k1"], payload["candidate_k1"])

    def as_metadata(self):
        return {"schema": WHAT_IF_SCHEMA, **asdict(self)}


def run_what_if(context, request, output_root):
    directory = Path(output_root).resolve() / f"shadow_{uuid.uuid4().hex}"
    directory.mkdir(parents=True, exist_ok=False)
    manifest_path = directory / "manifest.json"
    request_path = directory / "request.json"
    request_data = request.as_metadata()
    manifest = {"schema": "digital_shadow_run_v1", "kind": WHAT_IF_KIND, "run_id": directory.name,
                "status": "running", "artifacts": {}, "model_line": request.model_line,
                "started_at": datetime.now(timezone.utc).isoformat()}
    write_runtime_state(manifest_path, manifest)
    try:
        write_runtime_state(request_path, request_data)
        manifest["artifacts"]["request.json"] = file_digest(request_path)
        config = context.model_backend.config
        manifest["model_hashes"] = {key: file_digest(config[key]) for key in ("source_lattice", "optics_ini_ele")}
        executable = shutil.which("elegant")
        if executable is None:
            raise RuntimeError("ELEGANT executable is required for QT02 what-if")
        manifest["elegant_sha256"] = file_digest(executable)
        manifest["input_hash"] = digest({"request": request_data, "model": manifest["model_hashes"],
                                         "elegant": manifest["elegant_sha256"]})
        state, fields = prepare_model(context, request)
        if fields != (("QT02", "K1"),):
            raise ValueError("Expected QT02 to be the only quadrupole in the model segment")
        design = build_model_snapshot(context, fields, source="design")
        cases = {}
        for label, strength in (("current", request.current_k1), ("candidate", request.candidate_k1)):
            case_dir = directory / label
            case_dir.mkdir()
            overrides = replace(design, fields=(replace(design.fields[0], value=strength),))
            matrix = calculate_transfer_matrices(context, request, state, overrides, case_dir)["PRF08"]
            variance, _, _ = transport_beam_moments(matrix[:2, :2], request.beam.x_moments)
            width = 1000 * math.sqrt(positive(variance, "PRF08 predicted variance"))
            cases[label] = {"k1_m2": strength, "sigma_x_mm": width, "transfer_matrix": matrix.tolist()}
        result = {"kind": WHAT_IF_KIND, "status": "complete", "input_hash": manifest["input_hash"], "comparisons": [],
                  "cases": cases, "delta_sigma_x_um": 1000 * (cases["candidate"]["sigma_x_mm"]
                                                             - cases["current"]["sigma_x_mm"])}
        write_runtime_state(directory / "result.json", result)
        manifest["artifacts"]["result.json"] = file_digest(directory / "result.json")
        manifest["artifacts"].update({name: file_digest(directory / name) for name in REPLAY_DECKS})
        manifest.update(status="complete", finished_at=datetime.now(timezone.utc).isoformat())
        write_runtime_state(manifest_path, manifest)
        return {**result, "run_dir": str(directory)}
    except (RuntimeError, ValueError, TypeError, KeyError, OSError) as error:
        manifest.update(status="failed", finished_at=datetime.now(timezone.utc).isoformat(),
                        error={"message": str(error)})
        write_runtime_state(manifest_path, manifest)
        raise
