"""Run the saved HALF P0 IMPACT-T working point and export its native plane."""

from dataclasses import replace
from datetime import datetime, timezone
from decimal import Decimal
import os
from pathlib import Path
import re
import shutil
import subprocess
from time import monotonic
import uuid

import numpy as np

from half_linac.src.shared.beam_matrix import ELECTRON_REST_ENERGY_MEV as MASS_MEV
from half_linac.src.shared.runtime_state import read_runtime_state, write_runtime_state
from half_linac.src.shared.machine_state import load_snapshot, save_snapshot

from .beam_state import C_M_S, BeamParticles, load_beam_state, save_beam_state
from .session import digest, file_digest
from .solenoid_map import MAP_NAME, write_peak_field_map, write_solenoid_map


WORKING_POINT = Path(__file__).resolve().parents[3] / "configs/machines/half/benchmarks/digital_shadow_p1.json"
DECK = Path("ImpactT.in")
P0_MACROPARTICLES = 40000
IMPACT_NOMINAL = "nominal"
IMPACT_L01B_PROBE = "l01b-amplitude-plus1pct"
IMPACT_SOLENOIDS = "solenoid-currents"
IMPACT_SNAPSHOT = "coupled-snapshot"
IMPACT_VARIANT_LABELS = {
    IMPACT_NOMINAL: "P0 nominal working point",
    IMPACT_L01B_PROBE: "P1 · L01B field amplitude +1%",
    IMPACT_SOLENOIDS: "Five solenoid currents · offline",
    IMPACT_SNAPSHOT: "Full-line snapshot · gun HV and solenoid B",
}
_STEP = re.compile(r"^\s*i,t,<z>:\s*(\d+)\s+([\d.eEdD+-]+)", re.MULTILINE)


def _require(condition, message):
    if not condition:
        raise ValueError(message)


def _input_checksums(manifest, working_point):
    _require(file_digest(manifest) == working_point["inputs_manifest_sha256"],
             "IMPACT-T input manifest differs from the working point")
    return {Path(path).relative_to("input"): sha for sha, path in
            (line.split(maxsplit=1) for line in manifest.read_text().splitlines())}


def verify_impact_inputs(directory, working_point, *, expected_deck=None):
    impact = directory / "impact"
    _require(file_digest(directory / "ImpactTexe") == working_point["engine_sha256"],
             f"{directory.name} IMPACT-T executable differs from the working point")
    for name, expected in _input_checksums(directory / "inputs.sha256", working_point).items():
        if name == DECK and expected_deck is not None:
            _require((impact / name).read_text() == expected_deck,
                     "Probe deck must differ only in the L01B RF amplitude column")
        else:
            _require(file_digest(impact / name) == expected, f"{directory.name} input checksum differs for {name}")


def l01b_probe_deck(text, probe):
    lines = text.splitlines(keepends=True)
    start, end = Decimal(probe["start_m"]), Decimal(probe["end_m"])
    factor = Decimal(probe["amplitude_scale"])
    count = 0
    for index in range(9, len(lines)):
        tokens = list(re.finditer(r"\S+", lines[index]))
        values = [token.group() for token in tokens]
        if len(values) < 5 or values[3] != "112" or not start <= Decimal(values[4]) < end:
            continue
        _require(len(values) >= 9 and int(values[6]) == probe["frequency_hz"] and int(values[8]) in probe["field_map_ids"],
                 f"Unexpected L01B RF card at line {index + 1}")
        lo, hi = tokens[5].span()
        amplitude = format((Decimal(values[5]) * factor).normalize(), "f")
        lines[index] = lines[index][:lo] + amplitude + lines[index][hi:]
        count += 1
    _require(count == probe["cards"], f"Expected {probe['cards']} L01B RF cards, found {count}")
    return "".join(lines)


def stage_impact(benchmark, directory, working_point, *, variant=IMPACT_NOMINAL):
    _require(variant in (IMPACT_NOMINAL, IMPACT_L01B_PROBE), "Choose a reference IMPACT-T deck")
    source = benchmark / "impact-t"
    impact = directory / "impact"
    impact.mkdir(parents=True, exist_ok=False)
    shutil.copyfile(source / "inputs.sha256", directory / "inputs.sha256")
    for name in _input_checksums(directory / "inputs.sha256", working_point):
        shutil.copyfile(source / "input" / name, impact / name)
    shutil.copy2(source / "engine/ImpactTexe", directory / "ImpactTexe")
    verify_impact_inputs(directory, working_point)
    if variant == IMPACT_L01B_PROBE:
        deck = impact / DECK
        deck.write_text(l01b_probe_deck(deck.read_text(), working_point["l01b_probe"]))
    return impact


def apply_dc_gun_voltage(impact, voltage_kv):
    """Scale the static gun card against the signed on-axis integral of its verified P0 field map."""
    deck = impact / DECK
    lines = deck.read_text().splitlines(keepends=True)
    matches = []
    for index, line in enumerate(lines[9:], 9):
        tokens = line.split()
        if len(tokens) >= 9 and tokens[3:5] == ["112", "0"] and tokens[6:9] == ["0", "0", "1"]:
            matches.append(index)
    _require(len(matches) == 1, "Expected one static IMPACT-T gun card at z=0 using field map 1")
    index = matches[0]
    tokens = list(re.finditer(r"\S+", lines[index]))
    field = impact / "1T1.T7"
    with field.open() as stream:
        z_start_cm, z_end_cm, intervals = stream.readline().split()
        frequency = float(stream.readline())
        r_start_cm = float(stream.readline().split()[0])
        nz = int(intervals)
        _require(frequency == 0 and r_start_cm == 0 and float(z_start_cm) == 0 and nz > 0
                 and np.isclose(float(z_end_cm) * 0.01, float(tokens[0].group()), rtol=0, atol=1e-12),
                 "Unexpected DC gun map geometry or frequency")
        ez = np.loadtxt(stream, usecols=0, max_rows=nz + 1)
    # The P0 SUPERFISH file starts with the longitudinal trace at r=0.
    # Ez [MV/m] times dz [cm] times 10 gives kV.
    reference_kv = float(np.sum((ez[:-1] + ez[1:]) * 0.5) * float(z_end_cm) * 10 / nz)
    _require(len(ez) == nz + 1 and np.isfinite(reference_kv) and reference_kv < 0,
             "Expected a finite, negative on-axis DC gun field integral")
    scale = voltage_kv / abs(reference_kv)
    lo, hi = tokens[5].span()
    lines[index] = lines[index][:lo] + str(scale) + lines[index][hi:]
    deck.write_text("".join(lines))
    return {"voltage_magnitude_kv": voltage_kv, "map": field.name, "map_sha256": file_digest(field),
            "unscaled_axis_integral_kv": reference_kv, "field_scale": scale}


def validate_macroparticles(count):
    if isinstance(count, bool) or not isinstance(count, int) or not 2 <= count <= P0_MACROPARTICLES:
        raise ValueError(f"IMPACT-T macroparticles must be an integer from 2 to {P0_MACROPARTICLES:,}")


def prepare_macroparticles(impact, requested):
    """Subsample a private P0 input copy, keeping its total current and reference particle."""
    deck = impact / DECK
    lines = deck.read_text().splitlines(keepends=True)
    tokens = list(re.finditer(r"\S+", lines[2]))
    source_count = int(tokens[1].group())
    count = source_count if requested is None else requested
    validate_macroparticles(count)
    _require(count <= source_count, f"P0 input contains only {source_count:,} macroparticles")
    settings = {"macroparticles": count, "source_macroparticles": source_count, "sampling": "original"}
    if count == source_count:
        return settings
    _require(lines[4].split()[0] == "16", "Particle sampling requires the P0 external distribution (type 16)")
    particle_file = impact / "partcl.data"
    particles = particle_file.read_text().splitlines(keepends=True)
    _require(int(particles[0]) == source_count and len(particles) == source_count + 1,
             "P0 particle file count differs from ImpactT.in")
    sc_window = impact / "sc-window.in"
    if sc_window.is_file():
        _require(int(sc_window.read_text()) == source_count, "SC diagnostic count differs from ImpactT.in")
    # Particle 1 is the on-axis reference. Sample the rest without replacement,
    # then retain source ordering and exact numeric text for reproducible inputs.
    seed = 0
    rng = np.random.Generator(np.random.PCG64(seed))
    selected = np.sort(rng.choice(source_count - 1, count - 1, replace=False) + 2)
    source_ids = [1, *selected.tolist()]
    particle_file.write_text(f"{count}\n" + "".join(particles[index] for index in source_ids))
    lo, hi = tokens[1].span()
    lines[2] = lines[2][:lo] + str(count) + lines[2][hi:]
    deck.write_text("".join(lines))
    if sc_window.is_file():
        sc_window.write_text(f"{count}\n")
    selection = impact.parent / "particle-selection.json"
    write_runtime_state(selection, {"source_particle_ids": source_ids, "seed": seed,
                                   "source_macroparticles": source_count})
    settings.update(sampling="reference-plus-random-without-replacement", seed=seed,
                    particle_file_sha256=file_digest(particle_file), selection_sha256=file_digest(selection))
    return settings


def prepare_emitted_charge(impact, requested):
    """Set the source macrocharge through the existing I = Q f deck convention."""
    deck = impact / DECK
    lines = deck.read_text().splitlines(keepends=True)
    tokens = list(re.finditer(r'\S+', lines[8]))
    current, frequency = float(tokens[0].group()), float(tokens[4].group())
    _require(np.isfinite(current) and current > 0 and np.isfinite(frequency) and frequency > 0,
             'Expected positive P0 current and reference frequency')
    reference = current / frequency * 1e12
    charge = reference if requested is None else requested
    if requested is not None:
        current = charge * 1e-12 * frequency
        _require(np.isfinite(current) and current > 0, 'Emitted charge produces an invalid IMPACT-T current')
        lo, hi = tokens[0].span()
        lines[8] = lines[8][:lo] + format(current, '.17g') + lines[8][hi:]
        deck.write_text(''.join(lines))
    return dict(charge_pc=charge, reference_charge_pc=reference, current_a=current,
                frequency_hz=frequency, source='P0' if requested is None else 'manual')


def _wait_for_impact(process, log_path, deadline, progress, stop_requested=None):
    pending = ""
    with log_path.open(encoding="utf-8", errors="replace") as log:
        while True:
            if stop_requested is not None and stop_requested():
                raise KeyboardInterrupt
            remaining = deadline - monotonic() if deadline is not None else None
            if remaining is not None and remaining <= 0:
                raise TimeoutError(f"IMPACT-T exceeded its tracking timeout. See {log_path}")
            try:
                return process.wait(timeout=min(1.0, remaining) if remaining is not None else 1.0)
            except subprocess.TimeoutExpired:
                if progress is not None:
                    lines, _, pending = (pending + log.read()).rpartition("\n")
                    steps = _STEP.findall(lines)
                    if steps:
                        step, time_s = steps[-1]
                        time_ns = float(time_s.lower().replace("d", "e")) * 1e9
                        progress(f"Tracking · step {step} · t = {time_ns:.3f} ns")


def run_impact(directory, library_dir, *, timeout_s=None, progress=None, stop_requested=None):
    impact = directory / "impact"
    _require(library_dir.is_dir(), f"IMPACT-T library directory does not exist: {library_dir}")
    engine = directory / "ImpactTexe"
    env = os.environ.copy()
    env["LD_LIBRARY_PATH"] = os.pathsep.join(filter(None, (str(library_dir), env.get("LD_LIBRARY_PATH"))))
    log_path = impact / "run.log"
    started = monotonic()
    deadline = started + timeout_s if timeout_s is not None else None
    with log_path.open("wb") as log:
        process = subprocess.Popen([engine], cwd=impact, env=env, stdin=subprocess.DEVNULL, stdout=log,
                                   stderr=subprocess.STDOUT)
        try:
            code = _wait_for_impact(process, log_path, deadline, progress, stop_requested)
        finally:
            if process.poll() is None:
                process.terminate()
                try:
                    process.wait(timeout=0.25)
                except subprocess.TimeoutExpired:
                    process.kill()
                    process.wait()
            (impact / "exit-status.txt").write_text(f"{process.returncode}\n")
    write_runtime_state(directory / "timing.json", {"wall_s": monotonic() - started})
    _require(code == 0, f"IMPACT-T exited with {code}. See {log_path}")


def ensure_impact_finished(impact):
    log = impact / "run.log"
    with log.open(encoding="utf-8", errors="replace") as stream:
        complete = any("before  destruct4:" in line for line in stream)
    screens = impact / "screens.tsv"
    _require((impact / "exit-status.txt").read_text().strip() == "0" and complete,
             f"IMPACT-T did not finish successfully. See {log}")
    _require(screens.is_file() and screens.stat().st_size > 0, f"Missing IMPACT-T native-plane records: {screens}")


def beam_at_boundary(impact, handoff, frozen, detail, *, stage="P1 offline recomputation"):
    screen = handoff["physical_screen_id"]
    screen_map = read_runtime_state(impact / "screen-map.json")
    aperture = np.loadtxt(impact / "aperture-control.in", skiprows=1, ndmin=2)
    _require(screen_map[str(screen - 1)] == screen and aperture[screen - 1, 0] == handoff["native_z_m"],
             "IMPACT-T screen mapping differs from the native handoff plane")
    path = impact / "screens.tsv"
    raw = np.loadtxt(path, skiprows=1, ndmin=2)
    _require(raw.size and raw.shape[1] == 9, f"Invalid IMPACT-T native-plane records: {path}")
    raw = raw[(raw[:, 0] == screen) & (raw[:, 8] == 1) & (raw[:, 7] > 0)]
    chronological = raw[np.argsort(raw[:, 2], kind="stable")]
    ids, first = np.unique(chronological[:, 1].astype(np.uint64), return_index=True)
    rows = chronological[first]
    frequency, clock = handoff["frequency_Hz"], handoff["gate_clock_s"]
    low, high = handoff["gate_phase_deg"]
    phase = 360 * frequency * (rows[:, 2] - clock)
    selected = (phase > low) & (phase < high)
    _require(np.any(selected), "No forward particles in the native-plane phase gate")
    _, _, t, x, ux, y, uy, uz, _ = rows[selected].T
    u = np.sqrt(ux * ux + uy * uy + uz * uz)
    p_ref = float(u.mean() * MASS_MEV)
    u_ref = p_ref / MASS_MEV
    coordinates = np.column_stack((x, ux / u_ref, y, uy / u_ref, C_M_S * (t - clock), u / u_ref - 1))
    # Follow the P0 deck's I = Q f convention and retain its equal macrocharge.
    deck = (impact / DECK).read_text().splitlines()
    current, n_input = float(deck[8].split()[0]), int(deck[2].split()[1])
    macrocharge = current / frequency / n_input
    state = replace(frozen, payload=BeamParticles(coordinates, np.ones(len(t)), ids[selected]),
                    reference=replace(frozen.reference, p_ref_mev_c=p_ref),
                    bunch_charge_c=-len(t) * macrocharge,
                    provenance=replace(frozen.provenance, detail=detail, stage=stage))
    metadata = {**handoff, "source": str(path), "source_sha256": file_digest(path),
                "forward_particles": len(ids), "selected_particles": len(t),
                "per_macro_pC": macrocharge * 1e12, "selected_charge_pC": -state.bunch_charge_c * 1e12,
                "p_ref_MeV_c": p_ref, "t_min_ns": float(t.min() * 1e9), "t_max_ns": float(t.max() * 1e9)}
    return state, metadata


def beam_stats(state):
    x, ux, y, uy, tau, delta = state.payload.coordinates.T
    p_ref = state.reference.p_ref_mev_c
    energy = np.hypot(p_ref * (1 + delta), MASS_MEV) - MASS_MEV
    emittances = []
    for position, momentum in ((x, ux), (y, uy)):
        covariance = np.cov(position, momentum * p_ref / MASS_MEV, ddof=0)
        # The determinant of a singular covariance can round slightly below zero.
        emittances.append(float(np.sqrt(max(0.0, np.linalg.det(covariance))) * 1e6))
    return {
        "particles": len(x), "charge_pc": -state.bunch_charge_c * 1e12, "p_ref_mev_c": p_ref,
        "mean_kinetic_mev": float(energy.mean()), "rms_energy_kev": float(energy.std() * 1e3),
        "sigma_x_mm": float(x.std() * 1e3), "sigma_y_mm": float(y.std() * 1e3),
        "sigma_t_ps": float(tau.std() / C_M_S * 1e12),
        "emit_nx_mm_mrad": emittances[0], "emit_ny_mm_mrad": emittances[1],
    }


def load_impact_reference(benchmark, working_point):
    case = benchmark / "comparison/impact-elegant-offline"
    handoff_path = case / "handoff.json"
    beam_path = case / "impact-native-entrance.json"
    _require(file_digest(handoff_path) == working_point["handoff_sha256"],
             "IMPACT-T handoff differs from the P0 working point")
    _require(file_digest(beam_path) == working_point["beam_metadata_sha256"],
             "IMPACT-T beam metadata differs from the P0 working point")
    return read_runtime_state(handoff_path), load_beam_state(beam_path)


def run_preinjector(request, output_root, *, progress=None, directory=None, prepare_only=False, context=None, stop_requested=None):
    from .particle_model import PARTICLE_RUN_KIND, _artifacts, downstream_sources, downstream_state

    if directory is None:
        directory = Path(output_root).resolve() / f"shadow_{uuid.uuid4().hex}"
    directory.mkdir(parents=True, exist_ok=False)
    manifest = {"schema": "digital_shadow_run_v1", "kind": PARTICLE_RUN_KIND, "run_id": directory.name,
                "scope": "preinjector", "impact_variant": request.impact_variant, "status": "running",
                "started_at": datetime.now(timezone.utc).isoformat()}
    manifest_path = directory / "manifest.json"
    result_path = directory / "result.json"
    write_runtime_state(manifest_path, manifest)
    if progress is None:
        progress = lambda _message: None

    try:
        write_runtime_state(directory / "request.json", request.as_metadata())
        benchmark = Path(request.impact_benchmark_dir).resolve()
        library_dir = Path(request.impact_library_dir).resolve()
        progress("Preparing P0 inputs")
        if not prepare_only:
            _require(library_dir.is_dir(), f"IMPACT-T library directory does not exist: {library_dir}")
        working_point = read_runtime_state(WORKING_POINT)
        handoff, frozen = load_impact_reference(benchmark, working_point)
        variant = request.impact_variant
        binding = None
        voltage = request.gun_voltage_kv
        if variant == IMPACT_SNAPSHOT:
            from half_linac.src.shared.machine_profile.loader import load_model_context
            from .coupled_capture import coupled_inputs
            from .particle_capture import EVIDENCE_FILE
            snapshot = load_snapshot(request.snapshot_path)
            evidence = read_runtime_state(request.capture_evidence_path)
            context = context or load_model_context("half")
            _, state, _ = downstream_state(*downstream_sources(context))
            binding = coupled_inputs(context, state, snapshot, evidence)
            voltage = binding["gun_voltage_kv"]
            save_snapshot(directory / "machine_snapshot.json", snapshot)
            write_runtime_state(directory / EVIDENCE_FILE, evidence)
            request = replace(request, snapshot_path="machine_snapshot.json", capture_evidence_path=EVIDENCE_FILE)
            write_runtime_state(directory / "request.json", request.as_metadata())
            manifest.update(snapshot_id=snapshot.snapshot_id, snapshot_hash=binding["snapshot_hash"],
                            capture_source=binding["source"], captured_at=binding["captured_at"])
        reference_deck = IMPACT_L01B_PROBE if variant == IMPACT_L01B_PROBE else IMPACT_NOMINAL
        impact = stage_impact(benchmark, directory, working_point, variant=reference_deck)
        numerical = prepare_macroparticles(impact, request.impact_macroparticles)
        manifest["numerical_settings"] = numerical
        emission = prepare_emitted_charge(impact, request.impact_charge_pc)
        manifest['emission'] = emission
        if prepare_only:
            manifest["reference_inputs"] = {path.name: sha for path, sha in
                _input_checksums(directory / "inputs.sha256", working_point).items()
                if path in (DECK, Path(MAP_NAME))}
        if variant == IMPACT_SOLENOIDS:
            progress("Preparing field from five offline solenoid currents")
            manifest["solenoid_field"] = write_solenoid_map(impact / MAP_NAME, request.solenoid_currents_a)
        if binding:
            manifest["solenoid_field"] = write_peak_field_map(impact / MAP_NAME, binding["solenoids"])
        if voltage is not None:
            gun = apply_dc_gun_voltage(impact, voltage)
            gun["source"] = "snapshot" if binding or request.gun_voltage_snapshot else "manual"
            if gun["source"] == "snapshot":
                gun["snapshot_id"] = binding["snapshot_id"] if binding else request.gun_voltage_snapshot["snapshot_id"]
            manifest["dc_gun"] = gun
        deck_sha256 = file_digest(impact / DECK)
        manifest.update(working_point=working_point["id"], engine={
            "name": "IMPACT-T", "version": working_point["impact_version"],
            "executable": "ImpactTexe", "sha256": working_point["engine_sha256"],
        }, inputs_manifest_sha256=working_point["inputs_manifest_sha256"], deck_sha256=deck_sha256)
        inputs = {
            "working_point_sha256": file_digest(WORKING_POINT),
            "request": request.as_metadata(), "implementation": file_digest(__file__), "deck_sha256": deck_sha256,
            "numerical_settings": numerical,
        }
        if "solenoid_field" in manifest:
            inputs["solenoid_field"] = manifest["solenoid_field"]
        if binding:
            inputs["capture"] = binding["evidence_hash"]
        manifest["input_hash"] = digest(inputs)
        write_runtime_state(manifest_path, manifest)
        if prepare_only:
            manifest.update(status="prepared", artifacts=_artifacts(directory))
            return {"status": "prepared", "deck_sha256": deck_sha256, "input_hash": manifest["input_hash"],
                    "run_dir": str(directory)}
        label = "Tracking P0 working point" if variant == IMPACT_NOMINAL else f"Tracking {IMPACT_VARIANT_LABELS[variant]}"
        progress(label if voltage is None else f"{label} · DC gun {voltage:g} kV")
        options = {"stop_requested": stop_requested} if stop_requested is not None else {}
        run_impact(directory, library_dir, timeout_s=request.model_timeout_s, progress=progress, **options)
        ensure_impact_finished(impact)
        progress("Exporting native-plane beam")
        detail = frozen.provenance.detail
        if variant != IMPACT_NOMINAL:
            detail += f" {IMPACT_VARIANT_LABELS[variant]}."
        if voltage is not None:
            detail += f" DC gun {voltage:g} kV ({manifest['dc_gun']['source']})."
        sampled = numerical["sampling"] != "original"
        if sampled:
            detail += f" {numerical['macroparticles']:,} input macroparticles sampled from P0 (seed {numerical['seed']})."
        if request.impact_charge_pc is not None:
            detail += f" Emitted charge {emission['charge_pc']:g} pC (manual)."
        beam, handoff = beam_at_boundary(impact, handoff, frozen, detail,
                                        stage="Digital Shadow pre-injector tracking")
        handoff["input_macroparticles"] = numerical["macroparticles"]
        handoff['emitted_charge_pC'] = emission['charge_pc']
        if sampled:
            beam = replace(beam, provenance=replace(beam.provenance,
                model_version=f"{working_point['impact_version']} · {numerical['macroparticles']} input macroparticles"),
                reference=replace(beam.reference,
                    bunch_id=f"Subsample of {frozen.reference.bunch_id}: {numerical['macroparticles']} input macroparticles"))
        if variant != IMPACT_NOMINAL or voltage is not None or sampled or request.impact_charge_pc is not None:
            handoff["upstream"] = {"working_point": working_point["id"], "variant": variant, "deck_sha256": deck_sha256}
            handoff["upstream"]["numerical_settings"] = numerical
            handoff['upstream']['emission'] = emission
            if binding:
                handoff["upstream"].update(snapshot_id=binding["snapshot_id"], snapshot_hash=binding["snapshot_hash"],
                                           evidence_hash=binding["evidence_hash"])
            if voltage is not None:
                handoff["upstream"]["dc_gun"] = manifest["dc_gun"]
            if "solenoid_field" in manifest:
                handoff["upstream"]["solenoid_map_sha256"] = manifest["solenoid_field"]["map_sha256"]
        beam_path = save_beam_state(beam, directory / "entrance.json")
        handoff_path = directory / "handoff.json"
        write_runtime_state(handoff_path, handoff)
        result = {
            "kind": PARTICLE_RUN_KIND, "run_id": directory.name, "scope": "preinjector", "status": "complete",
            "input_hash": manifest["input_hash"], "impact_variant": variant, "deck_sha256": deck_sha256,
            "predictions": [], "comparisons": [],
            "beam_path": beam_path.name, "handoff_path": handoff_path.name,
            "beam_statistics": {"forward_particles": handoff["forward_particles"], **beam_stats(beam)},
            "numerical_settings": numerical,
            "emission": emission,
        }
        artifacts = _artifacts(directory)
        write_runtime_state(result_path, result)
        artifacts[result_path.name] = file_digest(result_path)
        manifest.update(status="complete", impact_handoff=handoff, artifacts=artifacts,
                        boundary=read_runtime_state(beam_path)["boundary"])
    except KeyboardInterrupt:
        result_path.unlink(missing_ok=True)
        manifest.update(status="interrupted", error={"message": "IMPACT-T tracking interrupted"})
        return {"run_dir": str(directory), "status": "interrupted"}
    except (RuntimeError, ValueError, TypeError, KeyError, IndexError, OSError) as error:
        result_path.unlink(missing_ok=True)
        manifest.update(status="failed", error={"type": type(error).__name__, "message": str(error)})
        raise RuntimeError(f"Pre-injector model failed: {error}; see {manifest_path}") from error
    finally:
        manifest["finished_at"] = datetime.now(timezone.utc).isoformat()
        write_runtime_state(manifest_path, manifest)
    return {**result, "run_dir": str(directory)}
