"""Exercise the offline IMPACT-T runner with a small diagnostic-engine fixture."""

from dataclasses import replace
import sys
from pathlib import Path

import numpy as np
import pytest

from half_linac.src.apps.digital_shadow.jobs import read_archive
from half_linac.src.shared.digital_shadow import coupled_model, impact_model
from half_linac.src.shared.digital_shadow import gun_voltage
from half_linac.src.shared.digital_shadow import solenoid_map
from half_linac.src.shared.digital_shadow.beam_state import (
    BeamParticles, BeamProvenance, BeamReference, BeamState6D, RFReference,
    load_beam_state, save_beam_state,
)
from half_linac.src.shared.digital_shadow.coupled_capture import capture_coupled
from half_linac.src.shared.digital_shadow.particle_capture import EVIDENCE_FILE, archive_particle_capture
from half_linac.src.shared.digital_shadow.particle_model import ParticleModelRequest, downstream_sources, downstream_state, run_particle_model
from half_linac.src.shared.digital_shadow.session import file_digest
from half_linac.src.shared.machine_profile import load_profile
from half_linac.src.shared.machine_profile.loader import load_model_context
from half_linac.src.shared.machine_state import (
    MachineStateSnapshot, SampleQuality, SnapshotEntry, StateClass, build_profile_signature, matches_replay_profile,
    save_snapshot, snapshot_to_dict,
)
from half_linac.src.shared.runtime_state import read_runtime_state, write_runtime_state


@pytest.fixture
def benchmark(tmp_path, monkeypatch):
    root = tmp_path / "final-benchmark"
    impact = root / "impact-t"
    inputs = impact / "input"
    inputs.mkdir(parents=True)
    deck = inputs / "ImpactT.in"
    deck.write_text("1 1\n1e-12 42000 1\n6 40000\n\n\n\n\n\n1.4919 60 511000 -1 2856000000 0\n"
                    "0.065 1 1 112 0 1 0 0 1 0.03 /\n"
                    "0.1 0 0 112 5.9 2.25 2856000000 0 28\n"
                    "0.1 0 0 112 6.2 2.25 2856000000 90 28\n"
                    "0.1 0 0 112 9.1994809 2.25 2856000000 0 28\n")
    (inputs / "1T1.T7").write_text("0 6.5 2\n0\n0 1 1\n-1 0\n-2 0\n-3 0\n9 0\n9 0\n9 0\n")
    (inputs / "1T2.T7").write_text("fixture baseline solenoid map\n")
    (inputs / "aperture-control.in").write_text("3 1\n9.2994809 0.03\n")
    write_runtime_state(inputs / "screen-map.json", {"0": 1})
    manifest = impact / "inputs.sha256"
    manifest.write_text("".join(f"{file_digest(path)}  input/{path.name}\n" for path in sorted(inputs.iterdir())
                                if not path.name.startswith(".")))
    engine = impact / "engine/ImpactTexe"
    engine.parent.mkdir()
    engine.write_text(f"#!{sys.executable}\n" + '''
import os
from pathlib import Path
import time

behavior = os.environ.get("SHADOW_IMPACT_FIXTURE")
if behavior == "timeout":
    time.sleep(30)
if behavior == "failure":
    raise SystemExit(4)
if behavior != "missing":
    Path("screens.tsv").write_text("""element id t x px y py pz passes
1 21 1.000e-9 0.003 0.02 0 0.01 220 1
1 21 0.999e-9 0.001 0.02 0 0.01 220 1
1 42 1.001e-9 0.002 0.01 0 0.02 220 1
1 9 1.1e-9 0.001 0 0 0 220 1
1 12 1e-9 0 0 0 0 -220 1
1 13 1e-9 0 0 0 0 220 0
""")
print(" before  destruct4:", flush=True)
''')
    engine.chmod(0o755)
    case = root / "comparison/impact-elegant-offline"
    _, _, boundary = downstream_state(*downstream_sources(load_model_context("half")))
    reference = BeamState6D(
        boundary,
        BeamReference(114.0, 1e-9, "fixture clock", "fixture bunch", "test",
                      (RFReference("S band", 2856e6, None),)),
        BeamProvenance("engine", "Fixture IMPACT-T", model_version="fixture"),
        BeamParticles([[0, 0, 0, 0, 0, 0]], [1], [1]),
        bunch_charge_c=-1e-12,
    )
    beam = save_beam_state(reference, case / "impact-native-entrance.json")
    handoff = case / "handoff.json"
    write_runtime_state(handoff, {
        "physical_screen_id": 1, "native_z_m": 9.2994809, "rf_end_z_m": 9.1994809,
        "drift_in_impact_m": 0.1, "extra_drift_m": 0,
        "frequency_Hz": 2856e6, "gate_clock_s": 1e-9, "gate_phase_deg": [-50, 10],
    })
    working_point = tmp_path / "working-point.json"
    write_runtime_state(working_point, {
        "id": "fixture", "impact_version": "fixture", "engine_sha256": file_digest(engine),
        "inputs_manifest_sha256": file_digest(manifest), "handoff_sha256": file_digest(handoff),
        "beam_metadata_sha256": file_digest(beam),
        "l01b_probe": {"start_m": "6.1565863", "end_m": "9.1994809", "frequency_hz": 2856000000,
                       "field_map_ids": [28], "cards": 1, "amplitude_scale": "1.01"},
    })
    monkeypatch.setattr(impact_model, "WORKING_POINT", working_point)
    monkeypatch.setattr(coupled_model, "WORKING_POINT", working_point)
    library = tmp_path / "lib"
    library.mkdir()
    return ParticleModelRequest(scope="preinjector", impact_benchmark_dir=str(root), impact_library_dir=str(library),
                                model_timeout_s=0.5)


def test_full_line_prepare_writes_reusable_inputs_without_tracking(benchmark, tmp_path, monkeypatch):
    from scripts.run_digital_shadow import main

    context = load_model_context("half")
    snapshot, evidence = capture_coupled(context, synthetic=True)
    snapshot_path, evidence_path = archive_particle_capture(tmp_path / "capture", snapshot, evidence)
    request = replace(benchmark, scope="coupled", impact_variant=impact_model.IMPACT_SNAPSHOT, parameter_source="snapshot",
                      snapshot_path=str(snapshot_path), capture_evidence_path=str(evidence_path))
    monkeypatch.setattr(impact_model, "run_impact", lambda *a, **kw: pytest.fail("Prepare started IMPACT-T"))
    monkeypatch.setattr(coupled_model, "run_downstream", lambda *a, **kw: pytest.fail("Prepare started ELEGANT"))
    monkeypatch.setattr(solenoid_map, "load_calibrations", lambda: pytest.fail("B setpoints reached a current calibration"))
    monkeypatch.setattr(solenoid_map, "_load_shapes", lambda: ({}, {}))
    monkeypatch.setattr(solenoid_map, "field_blocks",
                        lambda fields, _: [np.array([[[fields["SS01"]["peak_t"], 0.0]]])])
    directory = tmp_path / "runs"
    source = tmp_path / "capture/request.json"
    write_runtime_state(source, request.as_metadata())
    assert main(["run-model", "--prepare-only", "--request", str(source), "--output-root", str(directory)]) == 0
    run, = directory.iterdir()
    archive = read_archive(run, verify_particle_inputs=True)
    assert archive["status"] == "prepared" and archive["result"] is None
    assert archive["manifest"]["snapshot_hash"] == evidence["snapshot_hash"]
    applied = read_runtime_state(run / "applied_inputs.json")
    assert len(applied["solenoids"]) == 5 and len(applied["quadrupoles_m2"]) == 63
    diff = read_runtime_state(run / "input_diff.json")
    assert diff["snapshot_id"] == snapshot.snapshot_id
    assert diff["impact_inputs"]["1T2.T7"]["changed"] and diff["impact_inputs"]["ImpactT.in"]["changed"]
    assert diff["lattice_sha256"] == file_digest(run / "downstream/tracking.lte")
    assert not (run / "upstream/entrance.json").exists()
    saved = ParticleModelRequest.from_file(run / "request.json")
    assert saved.snapshot_path == str(run / "machine_snapshot.json")
    assert saved.capture_evidence_path == str(run / EVIDENCE_FILE)
    write_runtime_state(run / EVIDENCE_FILE, {**evidence, "field_mapping": {}})
    with pytest.raises(ValueError, match=EVIDENCE_FILE):
        ParticleModelRequest.from_file(run / "request.json")


def test_single_impact_exports_native_beam_and_reopens_archive(benchmark, tmp_path):
    messages = []
    result = run_particle_model(None, benchmark, tmp_path / "runs", progress=messages.append)
    run = Path(result["run_dir"])
    archive = read_archive(run, verify_particle_inputs=True)
    assert (archive["backend"], archive["status"]) == ("offline", "complete")
    assert messages == ["Preparing P0 inputs", "Tracking P0 working point", "Exporting native-plane beam"]
    assert result["beam_statistics"]["forward_particles"] == 3
    assert result["beam_statistics"]["particles"] == 2
    assert all(np.isfinite(value) for value in result["beam_statistics"].values())
    beam = load_beam_state(run / result["beam_path"])
    np.testing.assert_array_equal(beam.payload.particle_ids, [21, 42])
    np.testing.assert_array_equal(beam.payload.coordinates[:, 0], [0.001, 0.002])
    assert archive["manifest"]["impact_handoff"]["source_sha256"] == file_digest(run / "impact/screens.tsv")
    assert not (run / "elegant").exists() and not (run / "machine_snapshot.json").exists()
    assert not (Path(benchmark.impact_benchmark_dir) / "impact-t/input/screens.tsv").exists()


def test_probe_patches_only_staged_deck_amplitude_and_archives_it(benchmark, tmp_path):
    source = Path(benchmark.impact_benchmark_dir) / "impact-t/input/ImpactT.in"
    original = source.read_text()
    request = replace(benchmark, impact_variant=impact_model.IMPACT_L01B_PROBE)
    result = run_particle_model(None, request, tmp_path / "runs")
    run = Path(result["run_dir"])
    deck = run / "impact/ImpactT.in"
    assert source.read_text() == original
    assert deck.read_text() == original.replace("6.2 2.25", "6.2 2.2725")
    archive = read_archive(run, verify_particle_inputs=True)
    assert archive["request"]["impact_variant"] == request.impact_variant
    assert archive["manifest"]["deck_sha256"] == file_digest(deck)
    assert archive["manifest"]["impact_handoff"]["upstream"]["deck_sha256"] == file_digest(deck)
    deck.write_text(original)
    with pytest.raises(ValueError, match="Archive integrity check failed: ImpactT.in"):
        read_archive(run, verify_particle_inputs=True)


@pytest.mark.parametrize('count', [True, False, 0, 1, -5, 40001, 3.5, '5000'])
def test_reject_invalid_macroparticle_counts(benchmark, count):
    with pytest.raises(ValueError, match='macroparticles must be an integer'):
        replace(benchmark, impact_macroparticles=count)


def test_macroparticle_request_scope_and_legacy_defaults(benchmark, tmp_path):
    assert 'impact_macroparticles' not in benchmark.as_metadata()
    assert ParticleModelRequest.from_dict(benchmark.as_metadata(), base=tmp_path).impact_macroparticles is None
    request = replace(benchmark, impact_macroparticles=5000)
    assert ParticleModelRequest.from_dict(request.as_metadata(), base=tmp_path) == request
    with pytest.raises(ValueError, match='IMPACT-T scope'):
        ParticleModelRequest(impact_macroparticles=5000)


def sampleable_benchmark(benchmark):
    source = Path(benchmark.impact_benchmark_dir) / 'impact-t'
    inputs = source / 'input'
    lines = (inputs / 'ImpactT.in').read_text().splitlines(keepends=True)
    lines[4] = '16 0 0 1200 1.2e-9\n'
    (inputs / 'ImpactT.in').write_text(''.join(lines))
    (inputs / 'partcl.data').write_text('40000\n' + ''.join(f'{i * 1e-8} 0 0 0 0 0.01\n' for i in range(40000)))
    (inputs / 'sc-window.in').write_text('40000\n')
    hashes = {p.name: file_digest(p) for p in inputs.iterdir() if p.is_file()}
    (source / 'inputs.sha256').write_text(''.join(f'{sha}  input/{name}\n' for name, sha in hashes.items()))
    point = read_runtime_state(impact_model.WORKING_POINT)
    point['inputs_manifest_sha256'] = file_digest(source / 'inputs.sha256')
    write_runtime_state(impact_model.WORKING_POINT, point)
    return inputs, hashes


def test_particle_sampling_and_handoff_charge_are_reproducible(benchmark, tmp_path):
    inputs, hashes = sampleable_benchmark(benchmark)
    full = run_particle_model(None, replace(benchmark, impact_macroparticles=40000), tmp_path / 'runs')
    full_run = Path(full['run_dir'])
    assert all(file_digest(full_run / 'impact' / name) == sha for name, sha in hashes.items())
    request = replace(benchmark, impact_macroparticles=800)
    results = [run_particle_model(None, request, tmp_path / 'runs') for _ in range(2)]
    first, second = (Path(result['run_dir']) for result in results)
    selected = read_runtime_state(first / 'particle-selection.json')['source_particle_ids']
    assert len(selected) == len(set(selected)) == 800 and selected[0] == 1
    assert selected[-1] > 39000  # Sampling spans the source, instead of taking its first N rows.
    assert file_digest(first / 'impact/partcl.data') == file_digest(second / 'impact/partcl.data')
    assert results[0]['input_hash'] == results[1]['input_hash'] != full['input_hash']
    data = (first / 'impact/partcl.data').read_text().splitlines()
    original = (inputs / 'partcl.data').read_text().splitlines()
    assert int(data[0]) == len(data) - 1 == 800
    assert data[1:] == [original[i] for i in selected]
    assert (first / 'impact/sc-window.in').read_text() == '800\n'
    deck = (first / 'impact/ImpactT.in').read_text()
    assert deck == (inputs / 'ImpactT.in').read_text().replace('6 40000', '6 800', 1)
    handoff = read_runtime_state(first / 'handoff.json')
    assert handoff['per_macro_pC'] * 800 == pytest.approx(1.4919 / 2856e6 * 1e12)
    beam = load_beam_state(first / 'entrance.json')
    assert -beam.bunch_charge_c == pytest.approx(2 * 1.4919 / 2856e6 / 800)
    assert '800 input macroparticles' in beam.provenance.model_version
    assert 'Subsample of' in beam.reference.bunch_id
    archive = read_archive(first, verify_particle_inputs=True)
    assert archive['request']['impact_macroparticles'] == 800
    assert archive['manifest']['numerical_settings'] == results[0]['numerical_settings']
    assert handoff['upstream']['numerical_settings']['macroparticles'] == 800
    assert all(file_digest(inputs / name) == sha for name, sha in hashes.items())


def test_vm_particle_count_changes_cache_fingerprint(benchmark, monkeypatch):
    from types import SimpleNamespace
    from half_linac.src.virtual_machine.tracking import impact_t

    _, beam = impact_model.load_impact_reference(Path(benchmark.impact_benchmark_dir),
                                               read_runtime_state(impact_model.WORKING_POINT))
    stage = SimpleNamespace(ports=SimpleNamespace(exit=SimpleNamespace(
        boundary=beam.boundary, clock=beam.reference.clock_id)))
    monkeypatch.setattr(impact_t.subprocess, 'check_output', lambda *args, **kwargs: '')
    settings = dict(benchmark=benchmark.impact_benchmark_dir, library=benchmark.impact_library_dir)
    default = impact_t.fingerprint(stage, settings, None)
    reduced = impact_t.fingerprint(stage, dict(settings, macroparticles='5000'), None)
    assert default['macroparticles'] == 40000 and reduced['macroparticles'] == 5000
    assert default != reduced
    assert '5000 input macroparticles' in impact_t.summary(dict(settings, macroparticles='5000'))
    charged = impact_t.fingerprint(stage, dict(settings, charge_pc='250'), None)
    assert default['charge_pc'] is None and charged['charge_pc'] == 250
    assert charged != default
    assert 'Emitted 250 pC' in impact_t.summary(dict(settings, charge_pc='250'))


@pytest.mark.parametrize('charge', [True, False, 0, -1, float('nan'), float('inf'), '250'])
def test_reject_invalid_emitted_charge(benchmark, charge):
    with pytest.raises(ValueError, match='emitted charge must be finite and positive'):
        replace(benchmark, impact_charge_pc=charge)


def test_emitted_charge_scope_and_legacy_request(benchmark, tmp_path):
    assert 'impact_charge_pc' not in benchmark.as_metadata()
    assert ParticleModelRequest.from_dict(benchmark.as_metadata(), base=tmp_path).impact_charge_pc is None
    request = replace(benchmark, impact_charge_pc=250)
    assert ParticleModelRequest.from_dict(request.as_metadata(), base=tmp_path) == request
    with pytest.raises(ValueError, match='IMPACT-T scope'):
        ParticleModelRequest(impact_charge_pc=250)


@pytest.mark.parametrize('count', [40000, 800])
def test_emitted_charge_sets_solver_current_and_gated_charge_without_changing_distribution(benchmark, tmp_path, count):
    inputs, hashes = sampleable_benchmark(benchmark)
    reference = run_particle_model(None, replace(benchmark, impact_macroparticles=count), tmp_path / 'runs')
    result = run_particle_model(None, replace(benchmark, impact_macroparticles=count, impact_charge_pc=250), tmp_path / 'runs')
    run, baseline = Path(result['run_dir']), Path(reference['run_dir'])
    deck = (run / 'impact/ImpactT.in').read_text().splitlines()
    original = (baseline / 'impact/ImpactT.in').read_text().splitlines()
    assert deck[:8] == original[:8] and deck[9:] == original[9:]
    assert deck[8].split()[1:] == original[8].split()[1:]
    assert float(deck[8].split()[0]) == pytest.approx(250e-12 * 2856e6)
    assert file_digest(run / 'impact/partcl.data') == file_digest(baseline / 'impact/partcl.data')
    beam = load_beam_state(run / result['beam_path'])
    assert -beam.bunch_charge_c == pytest.approx(250e-12 * 2 / count)
    handoff = read_runtime_state(run / 'handoff.json')
    assert handoff['per_macro_pC'] * count == pytest.approx(250)
    assert handoff['emitted_charge_pC'] == 250
    assert handoff['upstream']['emission']['source'] == 'manual'
    assert result['input_hash'] != reference['input_hash']
    archive = read_archive(run, verify_particle_inputs=True)
    assert archive['request']['impact_charge_pc'] == 250
    assert archive['manifest']['emission'] == result['emission']
    assert all(file_digest(inputs / name) == sha for name, sha in hashes.items())


def test_real_gun_readback_and_offline_replay(benchmark, tmp_path, monkeypatch):
    from scripts.run_digital_shadow import main
    from half_linac.src.shared.machine_state import load_snapshot

    reads = []
    class GunPV:
        connected = True
        count = 1

        def __init__(self, name):
            assert name == "HALF:EG:HV:voltage:ai"

        def get_with_metadata(self, **kwargs):
            reads.append(kwargs)
            return {"value": -80.25, "severity": 0, "status": 0, "timestamp": 1700000000.0, "units": "kV"}

    with pytest.raises(ValueError, match="connect-real"):
        gun_voltage.capture_gun_voltage()
    snapshot = gun_voltage.capture_gun_voltage(pv_factory=GunPV, poll_function=lambda _: None)
    assert len(reads) == 1 and reads[0]["use_monitor"] is False
    monkeypatch.setattr(gun_voltage, "capture_gun_voltage", lambda **kwargs: snapshot)
    assert main(["capture-gun-voltage", "--connect-real", "--output-root", str(tmp_path / "captures")]) == 0
    path, = (tmp_path / "captures").glob("*/machine_snapshot.json")
    assert load_snapshot(path) == snapshot
    saved = replace(benchmark, impact_variant=impact_model.IMPACT_L01B_PROBE)
    request_path = tmp_path / "request.json"
    write_runtime_state(request_path, saved.as_metadata())
    monkeypatch.setattr(gun_voltage, "capture_gun_voltage", lambda **kw: pytest.fail("Unexpected live read"))
    assert main(["run-model", "--request", str(request_path), "--gun-snapshot", str(path),
                 "--output-root", str(tmp_path / "runs")]) == 0
    run, = (tmp_path / "runs").glob("shadow_*")
    archive = read_archive(run, verify_particle_inputs=True)
    original = Path(benchmark.impact_benchmark_dir) / "impact-t/input/ImpactT.in"
    expected = original.read_text().replace("112 0 1 0", f"112 0 {80.25 / 130} 0").replace("6.2 2.25", "6.2 2.2725")
    assert (run / "impact/ImpactT.in").read_text() == expected
    assert archive["request"]["gun_voltage_snapshot"] == snapshot_to_dict(snapshot)
    assert archive["request"]["gun_voltage_kv"] == 80.25
    gun = archive["manifest"]["dc_gun"]
    assert gun == archive["manifest"]["impact_handoff"]["upstream"]["dc_gun"]
    assert gun["snapshot_id"] == snapshot.snapshot_id and gun["unscaled_axis_integral_kv"] == -130
    entry, = snapshot.entries
    for unit in ("kV", None):
        assert gun_voltage.gun_readback_kv(replace(snapshot, entries=(replace(entry, unit=unit, value=0),))) == 0
    for change in ({"unit": "V"}, {"quality": SampleQuality.DISCONNECTED}, {"alarm_severity": 1},
                   {"source_timestamp": None}, {"native_count": 2}, {"pv_name": "HALF:EG:HV:voltage:ao"}):
        with pytest.raises(ValueError):
            gun_voltage.gun_readback_kv(replace(snapshot, entries=(replace(entry, **change),)))
    with pytest.raises(ValueError, match="differs"):
        replace(benchmark, gun_voltage_snapshot=snapshot_to_dict(snapshot), gun_voltage_kv=40)
    with pytest.raises(ValueError, match="IMPACT-T scope"):
        ParticleModelRequest(gun_voltage_kv=80)
    profile = load_profile("half")
    previous = replace(profile, elements=tuple(element for element in profile.elements if element.id != "EGUN_HV"))
    legacy = replace(snapshot, profile_signature=build_profile_signature(previous, "real"), entries=())
    assert matches_replay_profile(profile, legacy)
    assert not matches_replay_profile(profile, replace(legacy, profile_signature="wrong"))
    assert not matches_replay_profile(profile, replace(legacy, entries=(entry,)))


def test_solenoid_currents_reach_staged_map_and_handoff(benchmark, tmp_path, monkeypatch):
    currents = {"SS01": 4.8, "SS02": 5.3, "SM01": 42.8, "SL01-1": 49.7, "SL01-2": 50.8}
    request = replace(benchmark, impact_variant=impact_model.IMPACT_SOLENOIDS, solenoid_currents_a=currents)
    # Use two distinguishable off-axis field components without serializing a 231 MiB map in unit tests.
    def small_blocks(settings, shapes):
        yield np.array([[[settings["SL01-1"]["peak_t"], settings["SL01-2"]["peak_t"]]]])

    monkeypatch.setattr(solenoid_map, "_load_shapes", lambda: ({}, {}))
    monkeypatch.setattr(solenoid_map, "field_blocks", small_blocks)
    result = run_particle_model(None, request, tmp_path / "runs")
    run = Path(result["run_dir"])
    archive = read_archive(run, verify_particle_inputs=True)
    assert archive["request"]["solenoid_currents_a"] == currents
    field = archive["manifest"]["solenoid_field"]
    assert field["coils"]["SL01-2"]["current_a"] == 50.8
    assert field["coils"]["SL01-1"]["current_a"] == 49.7
    saved = run / "impact/1T2.T7"
    assert field["map_sha256"] == file_digest(saved) == archive["manifest"]["impact_handoff"]["upstream"]["solenoid_map_sha256"]
    np.testing.assert_allclose(np.loadtxt(saved, skiprows=2),
                               [field["coils"][name]["peak_t"] for name in ("SL01-1", "SL01-2")])
    saved.write_text("wrong field")
    with pytest.raises(ValueError, match="1T2.T7"):
        read_archive(run, verify_particle_inputs=True)


@pytest.mark.parametrize("invalid", [True, float("nan"), -1, 120])
def test_invalid_individual_coil_does_not_replace_field(tmp_path, invalid):
    path = tmp_path / solenoid_map.MAP_NAME
    path.write_text("baseline")
    currents = dict.fromkeys(solenoid_map.COILS, 5.0)
    currents["SL01-2"] = invalid
    with pytest.raises(ValueError, match="SL01-2"):
        solenoid_map.write_solenoid_map(path, currents)
    assert path.read_text() == "baseline"
    del currents["SL01-2"]
    with pytest.raises(ValueError, match="SL01-2"):
        solenoid_map.write_solenoid_map(path, currents)


def test_middle_coil_overlap_and_radial_extension():
    currents = dict.fromkeys(solenoid_map.COILS, 5.0)
    currents.update({"SL01-1": 40, "SL01-2": 55})
    settings = solenoid_map.coil_settings(currents)
    # A z ramp for Bz distinguishes coils even when they use the same shape.
    shape = np.empty((10001, 151, 2))
    shape[:, :, 0] = np.arange(151)
    shape[:, :, 1] = np.arange(10001)[:, None] / 10000
    fields = {"MIDDLE3.T7": shape, "SHORT3.T7": shape[:2001]}
    plane = (345 + 10) * 50
    for index, block in enumerate(solenoid_map.field_blocks(settings, fields)):
        if index == plane // 256:
            left = settings["SL01-1"]["peak_t"]
            right = settings["SL01-2"]["peak_t"]
            values = block[plane % 256]
            np.testing.assert_allclose(values[:, 0], np.minimum(np.arange(311), 150) * (left + right))
            np.testing.assert_allclose(values[:, 1], left * (345 - 324 + 100) / 200
                                       + right * (345 - 365 + 100) / 200)
            break
    else:
        pytest.fail("Type-3 grid did not include the overlap")


def test_prepare_offline_snapshot_checks_readback_and_archives_source(tmp_path, monkeypatch):
    from scripts.run_digital_shadow import main

    profile = load_profile("half")
    instant = "2026-12-03T00:00:00+00:00"
    entries = []
    for name in solenoid_map.COILS:
        element = profile.get_element(name)
        entries.append(SnapshotEntry(
            key=f"{name}/current_readback", element_id=name, element_kind="solenoid", element_order=element.order,
            display_name=name, logical_channel="current_readback", pv_name=element.channels["current_readback"]["real"],
            state_class=StateClass.READBACK, value=5.0, value_type="number", unit="A", source_timestamp=1796256000.0,
            received_at=instant, alarm_status=0, alarm_severity=0, native_count=1, quality=SampleQuality.OK))
    snapshot = MachineStateSnapshot(snapshot_id="synthetic_readbacks", name="Offline test", operator_note="synthetic",
        machine_id="half", machine_display_name="HALF", backend="real", profile_schema_version=profile.schema_version,
        profile_signature=build_profile_signature(profile, "real"), capture_started_at=instant,
        capture_finished_at=instant, capture_status="complete", hostname="test", consistency="synthetic",
        requested_count=5, entries=tuple(entries))
    source = tmp_path / "snapshot.json"
    output = tmp_path / "field"
    args = ["prepare-solenoids", "--snapshot", str(source), "--output-dir", str(output)]
    for invalid in ({"unit": "mA"}, {"pv_name": profile.get_element("SS01").channels["current_set"]["real"]},
                    {"quality": SampleQuality.DISCONNECTED}):
        bad = replace(entries[0], **invalid)
        save_snapshot(source, replace(snapshot, entries=(bad, *entries[1:])))
        assert main(args) == 1
        assert not output.exists()
    save_snapshot(source, snapshot)
    monkeypatch.setattr(solenoid_map, "_load_shapes", lambda: ({}, {}))
    monkeypatch.setattr(solenoid_map, "field_blocks", lambda *_: [np.zeros((1, 1, 2))])
    assert main(args) == 0
    field = read_runtime_state(output / "solenoid_field.json")
    assert field["snapshot_id"] == snapshot.snapshot_id
    assert field["snapshot_sha256"] == file_digest(source) == file_digest(output / "machine_snapshot.json")
    assert field["coils"]["SL01-2"]["current_a"] == 5
    assert main(args) == 1


@pytest.mark.parametrize(("behavior", "error"), [
    ("failure", "exited with 4"), ("missing", "Missing IMPACT-T native-plane records"),
    ("timeout", "exceeded its tracking timeout"), ("checksum", "input checksum differs"),
])
def test_single_impact_preserves_failed_run(benchmark, tmp_path, monkeypatch, behavior, error):
    monkeypatch.setenv("SHADOW_IMPACT_FIXTURE", behavior)
    if behavior == "checksum":
        (Path(benchmark.impact_benchmark_dir) / "impact-t/input/ImpactT.in").write_text("modified")
    with pytest.raises(RuntimeError, match=error):
        run_particle_model(None, benchmark, tmp_path / "runs")
    manifest, = (tmp_path / "runs").glob("shadow_*/manifest.json")
    assert read_runtime_state(manifest)["status"] == "failed"
    assert not (manifest.parent / "result.json").exists()
    assert (manifest.parent / "impact/run.log").is_file() == (behavior != "checksum")


def test_single_impact_interruption_reaps_engine_and_keeps_log(benchmark, tmp_path, monkeypatch):
    def interrupt(process, *_args):
        assert process.poll() is None
        raise KeyboardInterrupt

    monkeypatch.setenv("SHADOW_IMPACT_FIXTURE", "timeout")
    monkeypatch.setattr(impact_model, "_wait_for_impact", interrupt)
    result = run_particle_model(None, benchmark, tmp_path / "runs")
    run = Path(result["run_dir"])
    assert result["status"] == read_archive(run)["status"] == "interrupted"
    assert not (run / "result.json").exists()
    assert (run / "impact/run.log").is_file()
    assert int((run / "impact/exit-status.txt").read_text()) < 0
