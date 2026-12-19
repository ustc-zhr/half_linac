"""Isolated HALF particle tracking and forward transport of the same beam moments."""
from copy import deepcopy
import hashlib
import json
import math
from pathlib import Path
import re
import shutil
import subprocess
import tempfile
import time

import numpy as np

from half_linac.src.shared.machine_profile import resolve_machine_runtime
from half_linac.src.shared.machine_profile.model_backend import _load_sdds_columns, _WAKE_FIELDS
from .matching import Point
from .matching_model import MASS_MEV, RF_TYPES
from .twiss_snapshot import design_k1, select_snapshot
from .twiss_tracking import read_observation
from .twiss_transport import boundary, residuals

MODE = "Particle Tracking"
PLANES = ("xplane", "yplane")
LINEAR = ("linear2", "linear6")
RELATIVE = dict(beta="beta_relative", rms="rms_relative", norm="emit_relative")
LABELS = dict(linear2="Linear 2D", linear6="Linear 6D", tracking="Tracking")
_DIMS = range(1, 7)
_R = [f"R{i}{j}" for i in _DIMS for j in _DIMS]


def _digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def prepare_tracking_case(context, model, request, folder):
    """Only the selected K1 values come from the Twiss request, never its input beam."""
    if context.control_backend.name != "vm" or context.machine.id != "half":
        raise ValueError("Particle Tracking requires the HALF VM backend")
    selected = select_snapshot(context, model, request["snapshot"])
    if selected["missing"]:
        raise ValueError("Complete the K₁ snapshot first: " + ", ".join(selected["missing"]))
    run = read_observation(context)
    state = deepcopy(run["input_state"])
    if state["usedline"] != model.names or request["line"] != model.backend.line_name:
        raise ValueError("Select the full line of the completed VM calculation")
    ref = boundary(model.names, Point(request["source"], request["edge"]), request.get("occurrence"))
    lattice = state["lattice"]
    if set(design_k1(model)) != {n for n in model.names if lattice[n]["TYPE"].upper() == "QUAD"}:
        raise ValueError("VM and model quadrupoles differ")
    for field in selected["fields"]:
        lattice[field["element_id"]]["K1"] = str(field["value"])

    provenance = freeze_vm_inputs(context, run, state, folder)
    old = request.get("archived_inputs")
    if old and (old["files"] != provenance["files"] or old["vm_run"]["input_version"] != run["input_version"]):
        raise ValueError("VM inputs differ from archive. Select a new K₁ snapshot to run a new case.")
    return state, ref, provenance


def freeze_vm_inputs(context, run, state, folder):
    """Localize particle and wake files in a private copy of the VM state."""
    lattice, control = state["lattice"], state["control"]
    names = state["usedline"]
    if "sdds_beam" not in control or "bunched_beam" in control:
        raise ValueError("VM original SDDS particles required")
    if int(control["run_control"].get("n_steps", 1)) != 1 or float(
            control.get("error_element", {}).get("amplitude", 0)) != 0:
        raise ValueError("Use a single VM step with frozen magnet settings (no random errors)")
    root = resolve_machine_runtime(context.profile).vm.bootstrap_lattice.parent
    files = {}

    def freeze(name):
        source = (root / name.strip('"')).resolve()
        key = str(source)
        if key not in files:
            if not source.is_file():
                raise ValueError(f"Missing VM input: {source}")
            target = folder / f"input_{len(files)}.sdds"
            shutil.copyfile(source, target)
            digest = _digest(target)
            if digest != _digest(source):
                raise ValueError(f"VM file changed while reading {source.name}")
            files[key] = dict(file=target.name, sha256=digest)
        return files[key]["file"]

    beam = control["sdds_beam"]
    beam["input"] = '"' + freeze(beam["input"]) + '"'
    for n in dict.fromkeys(names):
        element = lattice[n]
        if element["TYPE"].upper() == "WATCH":
            element.update(DISABLE="1", FILENAME="unused.out")
        for key in _WAKE_FIELDS.intersection(element):
            element[key] = freeze(element[key])
        if any("FILE" in k and k not in _WAKE_FIELDS and
               not (k == "FILENAME" and element["TYPE"].upper() == "WATCH") for k in element):
            raise ValueError(f"Unsupported VM file dependency on {n}")

    setup = control["run_setup"]
    for key in ("magnets", "bpm_centroid", "output", "losses", "acceptance",
                "final", "parameters", "sigma", "centroid", "rootname"):
        setup.pop(key, None)
    setup.update(sigma="%s.sig", centroid="%s.cen")
    control.pop("twiss_output", None)
    control.pop("matrix_output", None)
    provenance = dict(vm_run={k: run[k] for k in ("session", "calculation", "input_version")},
                      files=files, seed=setup.get("random_number_seed"),
                      rf={n: lattice[n] for n in names if lattice[n]["TYPE"].upper() in RF_TYPES},
                      charge={n: lattice[n].get("TOTAL") for n in names if lattice[n]["TYPE"] == "CHARGE"})
    return provenance


def _run(model, state, folder, name, cancelled, *, track):
    if cancelled():
        raise InterruptedError
    path = folder / (name + ".json")
    path.write_text(json.dumps(state, allow_nan=False))
    model.backend._new_parser().json_to_lte_ele(path.with_suffix(".lte"), path.with_suffix(".ele"),
                                               path, include_track=track)
    log = path.with_suffix(".log")
    with log.open("w") as output:
        with subprocess.Popen(["elegant", name + ".ele"], cwd=folder, stdout=output,
                              stderr=subprocess.STDOUT) as proc:
            while proc.poll() is None:
                if cancelled():
                    proc.terminate()
                    try:
                        proc.wait(timeout=2)
                    except subprocess.TimeoutExpired:
                        proc.kill()
                        proc.wait()
                    raise InterruptedError
                time.sleep(.05)
            if proc.returncode:
                raise RuntimeError(f"Elegant {name} failed (exit {proc.returncode})")
    if cancelled():
        raise InterruptedError
    return path


def run_particle_tracking(model, state, folder, cancelled):
    base = _run(model, state, folder, "tracking", cancelled, track=True)
    names = ["ElementName", "s"]
    sig = _load_sdds_columns(base.with_suffix(".sig"), names + [
        f"s{i}" for i in _DIMS] + [f"s{i}{j}" for i in _DIMS for j in _DIMS if i < j])
    cen = _load_sdds_columns(base.with_suffix(".cen"), names + ["pCentral", "Cdelta", "Particles"])
    if (sig["ElementName"][1:] != model.names or cen["ElementName"] != sig["ElementName"]
            or not np.allclose(sig["s"], cen["s"], rtol=0, atol=1e-8)):
        raise ValueError("Tracking statistics and VM element boundaries differ")
    # SDDS s1..s6 are standard deviations. The off-diagonal sij are covariances.
    sigma = np.empty((len(sig["s"]), 6, 6))
    for i in _DIMS:
        sigma[:, i-1, i-1] = np.square(sig[f"s{i}"])
        for j in range(i+1, 7):
            sigma[:, i-1, j-1] = sigma[:, j-1, i-1] = sig[f"s{i}{j}"]
    return cen, sigma


def _segment_maps(model, state, folder, ref, cen, cancelled):
    """Generate cumulative maps starting exactly at the selected physical boundary."""
    if ref == len(model.names):
        return np.eye(6)[None]
    segment = deepcopy(state)
    segment["usedline"] = model.names[ref:]
    for element in segment["lattice"].values():
        for key in _WAKE_FIELDS:
            element.pop(key, None)
    control = segment["control"]
    control.pop("sdds_beam")
    setup = control["run_setup"]
    for key in ("centroid", "sigma", "p_central_mev"):
        setup.pop(key, None)
    setup["p_central"] = str(cen["pCentral"][ref])
    control["matrix_output"] = dict(SDDS_output="%s.mat", individual_matrices="0",
                                    full_matrix_only="0", SDDS_output_order="1")
    base = _run(model, segment, folder, "linear", cancelled, track=False)
    table = _load_sdds_columns(base.with_suffix(".mat"), ["ElementName", "s", *_R])
    if (table["ElementName"][1:] != segment["usedline"] or
            not np.allclose(table["s"], np.asarray(cen["s"][ref:])-cen["s"][ref], rtol=0, atol=1e-7)):
        raise ValueError("Matrix and tracking boundaries differ")
    maps = np.stack([table[key] for key in _R], axis=1).reshape(-1, 6, 6)
    if not np.isfinite(maps).all() or not np.allclose(maps[0], np.eye(6), atol=1e-12):
        raise ValueError("Invalid first-order transfer matrices")
    return maps


def build_linear_profiles(sigma, maps, offset):
    """Return projected 2×2 covariances from the same reference beam, in SI units."""
    plane = slice(offset, offset+2)
    rows = maps[:, plane, :]
    block = rows[:, :, plane]
    return dict(linear2=block @ sigma[plane, plane] @ block.transpose(0, 2, 1),
                linear6=rows @ sigma @ rows.transpose(0, 2, 1))


def _moments(cov, pc):
    empty = dict(beta=None, alpha=None, gamma=None, norm_um=None, rms_mm=None)
    if not np.isfinite(cov).all() or cov[0, 0] <= 0 or not math.isfinite(pc) or pc <= 0:
        return empty
    det = np.linalg.det(cov)
    if not math.isfinite(det) or det <= 0:
        return empty
    emit = math.sqrt(det)
    return dict(beta=float(cov[0, 0]/emit), alpha=float(-cov[0, 1]/emit),
                gamma=float(cov[1, 1]/emit), norm_um=emit*pc*1e6,
                rms_mm=math.sqrt(cov[0, 0])*1e3)


def compare_tracking_profiles(state, cen, sigma, maps, ref):
    counts, pc = cen["Particles"], cen["pCentral"]
    if counts[0] <= 0 or counts[ref] <= 0 or not np.isfinite(sigma[ref]).all():
        raise ValueError("No valid reference particles")
    profiles = {}
    for plane, offset in zip(PLANES, (0, 2)):
        tracking = []
        for i, s in enumerate(cen["s"]):
            name = state["usedline"][max(0, i-1)]
            elem = state["lattice"][name]
            mean_p = pc[i]*(1+cen["Cdelta"][i])
            row = dict(index=i, element_name=name, distance_m=s,
                       element_type=elem["TYPE"] if i else "", element_length_m=float(elem.get("L", 0)) if i else 0.,
                       element_tilt_rad=float(elem.get("TILT", 0)), element_k1_m2=elem.get("K1"),
                       transmission=100*counts[i]/counts[0],
                       energy_mev=MASS_MEV*(math.hypot(1, mean_p)-1))
            row.update(_moments(sigma[i, offset:offset+2, offset:offset+2], pc[i] if counts[i] else 0))
            tracking.append(row)
        if tracking[ref]["beta"] is None:
            raise ValueError(f"Invalid {plane[0]} reference emittance")
        curves = dict(tracking=tracking)
        differences = {}
        for key, covs in build_linear_profiles(sigma[ref], maps, offset).items():
            rows = [dict(index=i, distance_m=cen["s"][i], **_moments(cov, pc[i]))
                    for i, cov in enumerate(covs, ref)]
            curves[key] = rows
            delta = residuals([r for r in tracking if r["beta"]], [r for r in rows if r["beta"]])
            for d in delta:
                i = d["index"]
                d["rms_relative"] = rows[i-ref]["rms_mm"]/tracking[i]["rms_mm"]-1
                d["emit_relative"] = rows[i-ref]["norm_um"]/tracking[i]["norm_um"]-1
            differences[key] = delta
        profiles[plane] = dict(curves=curves, differences=differences)
    return profiles


def run_tracking_comparison(context, model, request, cancelled=lambda: False, progress=lambda _: None):
    """A single request computes both planes. No backend or VM files are written."""
    start = time.monotonic()
    with tempfile.TemporaryDirectory(prefix="twiss_particles_") as dirname:
        folder = Path(dirname)
        stage = "Preparing VM inputs"
        try:
            progress(stage)
            state, ref, inputs = prepare_tracking_case(context, model, request, folder)
            stage = "Running Elegant"
            progress(stage)
            cen, sigma = run_particle_tracking(model, state, folder, cancelled)
            if cen["Particles"][ref] <= 0:
                raise ValueError("No particles at reference")
            stage = "Calculating linear optics"
            progress(stage)
            maps = _segment_maps(model, state, folder, ref, cen, cancelled)
            stage = "Comparing profiles"
            progress(stage)
            profiles = compare_tracking_profiles(state, cen, sigma, maps, ref)
            model.assert_unchanged(model.fingerprint)
            if cancelled():
                raise InterruptedError
            log = (folder / "tracking.log").read_text(errors="replace")
            version = re.search(r"This is elegant ([^,\s]+)", log)
            inputs.update(elegant_version=version[1] if version else "unknown",
                          particles=int(cen["Particles"][0]), reference_particles=int(cen["Particles"][ref]),
                          reference_covariance=sigma[ref].tolist(), reference_pc=cen["pCentral"][ref])
            warnings = list(request["snapshot"]["warnings"])
            if request["snapshot_source"] in ("Measurement", "Load", "Mixed"):
                warnings.append("Simulated K₁ case · historical beam and RF not verified")
            counts = cen["Particles"]
            if min(counts) < counts[0]:
                first = next(i for i, n in enumerate(counts) if n < counts[0])
                warnings.append(f"Loss from {model.names[first-1]} · transmission {100*counts[-1]/counts[0]:.3g}%")
                if counts[-1] < counts[ref]:
                    warnings.append("Downstream loss · comparison includes particle selection")
            return dict(profiles=profiles, inputs=inputs, reference_index=ref, warnings=warnings,
                        elapsed_s=time.monotonic()-start, model_fingerprint=model.fingerprint,
                        entrance_element=model.names[0], end_element=model.names[-1])
        except InterruptedError:
            raise
        except Exception as exc:
            logs = list(folder.glob("*.log"))
            detail = ""
            if logs:
                with tempfile.NamedTemporaryFile(prefix="twiss_error_", suffix=".log", delete=False) as dest:
                    for path in logs:
                        with path.open("rb") as src:
                            shutil.copyfileobj(src, dest)
                    detail = f" · See {dest.name}"
            raise RuntimeError(f"{stage}: {exc}{detail}") from exc
