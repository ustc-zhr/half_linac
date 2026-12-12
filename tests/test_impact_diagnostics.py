"""IMPACT-T diagnostics from sealed particle archives, without an engine or IOC."""
from dataclasses import replace
import zipfile

import numpy as np
import pytest

from half_linac.src.shared.digital_shadow.beam_state import (
    BeamBoundary, BeamParticles, BeamProvenance, BeamReference, BeamState6D, RFReference,
    C_M_S, save_beam_state,
)
from half_linac.src.shared.digital_shadow.session import file_digest
from half_linac.src.shared.runtime_state import read_runtime_state, write_runtime_state
from half_linac.src.shared.tracking.archive import export_run, seal_run, verify_package
from half_linac.src.shared.tracking import impact, stages


@pytest.fixture
def archived(tmp_path):
    source = tmp_path / 'original'
    upstream, run = source / 'upstream', source / 'run'
    run.mkdir(parents=True)
    coordinates = [[-.001, -.1, -.002, -.02, -C_M_S * 2e-12, -.01],
                   [.001, .1, .002, .02, C_M_S * 2e-12, .01]]
    beam = BeamState6D(
        BeamBoundary('P', 'test', 'a' * 64, 'MAIN', 'C', 1, 'entrance'),
        BeamReference(114, 1e-9, 'test clock', 'bunch', 'test', (RFReference('S band', 2856e6, None),)),
        BeamProvenance('synthetic', 'Diagnostic fixture'), BeamParticles(coordinates, [1, 1]), -2e-12)
    path = save_beam_state(beam, upstream / 'injector/entrance.json')
    handoff = dict(source='impact/screens.tsv', physical_screen_id=264, native_z_m=9.2994809,
        rf_end_z_m=9.1994809, drift_in_impact_m=.1, extra_drift_m=0, frequency_Hz=2856e6,
        gate_clock_s=1e-9, gate_phase_deg=[-50, 10], selected_particles=2, selected_charge_pC=2,
        p_ref_MeV_c=114)
    write_runtime_state(path.with_name('handoff.json'), handoff)
    seal_run(upstream, status='complete', finished_at='2026-12-01T00:00:00Z')
    entry = dict(kind='impact_t', directory=str(upstream), sha256=file_digest(path),
                 manifest_sha256=file_digest(upstream / 'manifest.json'), preparation='cached')
    active = dict(id='active123', stages=[entry])
    frame = dict(schema='beam_tracking_result_v1', curves={}, screens={}, elements=[],
                 input_state=dict(tracking_beam=active))
    write_runtime_state(run / 'tracking-view.json', frame)
    seal_run(run, status='complete', upstream_runs=[entry])
    return upstream, run, frame, beam


def test_exit_uses_handoff_particles_and_true_slopes(archived):
    upstream, _, _, beam = archived
    view = impact.collect_archive(upstream)
    screen = view['screens']['plane-264']
    assert view['summary']['particles'] == 2
    assert view['summary']['charge_pc'] == pytest.approx(2)
    assert view['summary']['sigma_t_ps'] == pytest.approx(2)
    assert screen['extent'] == [-1, 1, -2, 2]
    assert np.asarray(screen['image']).shape == (100, 100)
    assert sum(screen['beam_profiles']['x']['counts']) == 2
    x, ux, y, uy, tau, delta = beam.payload.coordinates.T
    slopes = 1e3 * ux / np.sqrt((1 + delta)**2 - ux**2 - uy**2)
    np.testing.assert_allclose(screen['projections']['X phase space']['extent'][2:], slopes)
    assert not np.allclose(slopes, ux * 1e3)
    for projection in screen['projections'].values():
        assert np.asarray(projection['image']).shape == (64, 64)
        assert np.sum(projection['image']) == 2
    np.testing.assert_allclose(screen['projections']['Time–energy']['extent'][:2], [-2, 2])


def test_exit_rejects_inconsistent_gate_and_unequal_weights(archived):
    upstream, _, _, beam = archived
    handoff = upstream / 'injector/handoff.json'
    path = upstream / 'injector/entrance.json'
    save_beam_state(replace(beam, payload=BeamParticles(beam.payload.coordinates, [1, 2])), path)
    with pytest.raises(ValueError, match='equal macrocharge'):
        impact.collect_archive(upstream)
    save_beam_state(beam, path)
    data = read_runtime_state(handoff)
    data['gate_phase_deg'] = [0, 10]
    write_runtime_state(handoff, data)
    with pytest.raises(ValueError, match='disagrees'):
        impact.collect_archive(upstream)


def test_legacy_conversion_is_read_only_cached_and_relocatable(archived, tmp_path, monkeypatch):
    upstream, run, frame, _ = archived
    native_outputs(upstream)
    reseal(upstream, run, frame)
    before = {p: (p.stat().st_mtime_ns, file_digest(p)) for p in upstream.rglob('*') if p.is_file()}
    first = stages.attach_stage_results(frame, run)
    assert first['stage_results'][0]['upstream_id'] == 'active123'
    assert first['stage_results'][0]['preparation'] == 'cached'
    assert first['stage_results'][0]['summary']['particles'] == 2
    assert len(first['stage_results'][0]['curves']) == 4
    with monkeypatch.context() as patch:
        patch.setattr(impact, 'collect_exit', lambda *args: pytest.fail('cache was not reused'))
        patch.setattr(impact, '_native_table', lambda *args: pytest.fail('native files were parsed again'))
        assert stages.attach_stage_results(frame, run) == first
    assert before == {p: (p.stat().st_mtime_ns, file_digest(p)) for p in before}
    package = export_run(run, tmp_path / 'export.zip')
    run.parent.rename(tmp_path / 'unmounted')
    with zipfile.ZipFile(package) as zipped:
        zipped.extractall(tmp_path / 'moved')
    restored = verify_package(tmp_path / 'moved')
    assert stages.attach_stage_results(frame, restored) == first
    assert export_run(restored, tmp_path / 'again.zip').is_file()


@pytest.mark.parametrize('damage', ['particles', 'handoff', 'manifest', 'beam_identity', 'dependency', 'missing'])
def test_corrupt_upstream_never_replaces_elegant(archived, damage):
    upstream, run, frame, _ = archived
    # Prime the cache: changed sources must invalidate a previous successful read.
    assert stages.attach_stage_results(frame, run)['stage_results'][0]['screens']
    if damage == 'beam_identity':
        frame['input_state']['tracking_beam']['stages'][0]['sha256'] = 'wrong'
    elif damage == 'dependency':
        frame['input_state']['tracking_beam']['stages'][0]['manifest_sha256'] = 'wrong'
    else:
        path = {'particles': next(upstream.rglob('*.npz')), 'handoff': upstream / 'injector/handoff.json',
                'manifest': upstream / 'manifest.json', 'missing': upstream / 'injector/entrance.json'}[damage]
        if damage == 'missing':
            path.unlink()
        else:
            path.write_text('{}')
    result = stages.attach_stage_results(frame, run)
    assert result['curves'] == frame['curves']
    assert result['screens'] == frame['screens']
    assert result['stage_results'][0]['screens'] == {}
    assert 'unavailable' in result['stage_results'][0]['error']


def test_saved_stage_view_is_sealed_and_loaded_without_particle_conversion(archived, monkeypatch):
    upstream, run, frame, _ = archived
    write_runtime_state(upstream / 'tracking-view.json', impact.collect_archive(upstream))
    seal_run(upstream, status='complete')
    entry = frame['input_state']['tracking_beam']['stages'][0]
    entry['manifest_sha256'] = file_digest(upstream / 'manifest.json')
    seal_run(run, status='complete', upstream_runs=[entry])
    monkeypatch.setattr(impact, 'collect_exit', lambda *args: pytest.fail('unnecessary conversion'))
    assert stages.attach_stage_results(frame, run)['stage_results'][0]['summary']['particles'] == 2


def test_prepared_stage_diagnostics_are_sealed_and_cacheable(tmp_path, monkeypatch):
    import test_vm_tracking_chain as chain_tests
    # Reuse the fake adapter/runtime fixture; neither adapter invokes a solver.
    fixture = chain_tests.setup_jobs.__wrapped__(tmp_path)
    manager, registry, _ = next(fixture)
    try:
        adapter = registry['source']
        original = adapter.run
        def run(*args, **kwargs):
            output = original(*args, **kwargs)
            return replace(output, workbench={'screens': {}, 'curves': {}, 'summary': {'particles': 1}})
        monkeypatch.setattr(adapter, 'run', run)
        first = chain_tests.prepare(manager, {'gun': 1})
        stage = manager.root / first['stages'][0]['directory']
        manifest = read_runtime_state(stage / 'manifest.json')
        assert manifest['artifacts']['tracking-view.json'] == file_digest(stage / 'tracking-view.json')
        assert manifest['finished_at']
        assert read_runtime_state(stage / 'tracking-view.json')['summary']['particles'] == 1
        manager.finish('Active', '')
        second = chain_tests.prepare(manager, {'gun': 1})
        assert second['stages'][0]['directory'] == first['stages'][0]['directory']
        assert adapter.calls == 1
    finally:
        fixture.close()


def native_outputs(upstream):
    root = upstream / 'injector/impact'
    root.mkdir(exist_ok=True)
    for name in ('fort.18', 'fort.24', 'fort.25'):
        rows = []
        for time, z in enumerate((-.001, 1., 9.29, 9.4)):
            rows.append(([time * 1e-9, z, 20, 9.709, .99, .01, .001] if name == 'fort.18' else
                         [time * 1e-9, z, -.002 if name == 'fort.24' else .003, .004, 0., .1, 0., 5e-6]))
        np.savetxt(root / name, rows)
        # Both common Fortran spellings must be accepted.
        (root / name).write_text((root / name).read_text().replace('e', 'D' if name == 'fort.18' else 'd'))
    return root


def reseal(upstream, run, frame):
    seal_run(upstream, status='complete')
    entry = frame['input_state']['tracking_beam']['stages'][0]
    entry['manifest_sha256'] = file_digest(upstream / 'manifest.json')
    seal_run(run, status='complete', upstream_runs=[entry])


def test_native_columns_units_and_handoff_clipping(archived):
    upstream, _, _, _ = archived
    native_outputs(upstream)
    view = impact.collect_archive(upstream)
    assert view['curve_errors'] == {}
    assert list(view['curves']) == ['Orbit', 'Beam Size', 'Normalized Emittance', 'Kinetic Energy']
    for curve in view['curves'].values():
        assert curve['s'] == [-.001, 1., 9.29]
        assert curve['population'] == 'Native statistical ensemble'
    assert view['curves']['Orbit']['x'] == [-2.] * 3
    assert view['curves']['Orbit']['y'] == [3.] * 3
    assert view['curves']['Beam Size']['x'] == [4.] * 3
    assert view['curves']['Normalized Emittance']['y'] == [5.] * 3
    assert view['curves']['Kinetic Energy']['x'] == [9.709] * 3
    assert view['population'] == 'Phase-gated handoff bunch'
    assert view['summary']['mean_kinetic_mev'] != 9.709


@pytest.mark.parametrize('damage', ['missing', 'columns', 'nonfinite', 'alignment', 'time_order', 'negative'])
def test_invalid_native_transverse_data_preserves_energy_and_exit(archived, damage):
    upstream, run, frame, _ = archived
    root = native_outputs(upstream)
    path = root / 'fort.25'
    if damage == 'missing':
        path.unlink()
    else:
        data = np.loadtxt(path.read_text().replace('d', 'e').splitlines())
        if damage == 'columns':
            data = data[:, :-1]
        elif damage == 'nonfinite':
            data[1, 3] = np.nan
        elif damage == 'alignment':
            data[1, 1] += .01
        elif damage == 'time_order':
            data[1, 0] = -1
        else:
            data[1, 7] = -1
        np.savetxt(path, data)
    reseal(upstream, run, frame)
    view = stages.attach_stage_results(frame, run)['stage_results'][0]
    assert 'Kinetic Energy' in view['curves']
    assert 'Normalized Emittance' in view['curve_errors']
    assert view['summary']['particles'] == 2 and view['screens']
    assert 'error' not in view


def test_native_checksum_damage_drops_only_affected_curves_even_with_saved_view(archived):
    upstream, run, frame, _ = archived
    root = native_outputs(upstream)
    write_runtime_state(upstream / 'tracking-view.json', impact.collect_archive(upstream))
    reseal(upstream, run, frame)
    assert len(stages.attach_stage_results(frame, run)['stage_results'][0]['curves']) == 4
    (root / 'fort.18').write_text('changed')
    view = stages.attach_stage_results(frame, run)['stage_results'][0]
    assert len(view['curves']) == 3
    assert 'checksum' in view['curve_errors']['Kinetic Energy']
    assert view['screens'] and view['summary']


def test_v1_exit_record_upgrades_read_only_using_native_files(archived, monkeypatch):
    upstream, run, frame, _ = archived
    native_outputs(upstream)
    exit_view = impact.collect_exit(upstream / 'injector/entrance.json', upstream / 'injector/handoff.json')
    exit_view['view_version'] = 1
    saved = upstream / 'tracking-view.json'
    write_runtime_state(saved, exit_view)
    reseal(upstream, run, frame)
    original = saved.read_bytes()
    monkeypatch.setattr(impact, 'collect_exit', lambda *args: pytest.fail('exit was needlessly recomputed'))
    result = stages.attach_stage_results(frame, run)['stage_results'][0]
    assert len(result['curves']) == 4
    assert result['view_version'] == 2
    assert saved.read_bytes() == original


@pytest.mark.parametrize('count', [1, 8])
def test_degenerate_exit_has_finite_statistics_and_honest_fit_status(archived, count):
    upstream, _, _, beam = archived
    save_beam_state(replace(beam, payload=BeamParticles(np.zeros((count, 6)), np.ones(count))),
                    upstream / 'injector/entrance.json')
    handoff = upstream / 'injector/handoff.json'
    write_runtime_state(handoff, dict(read_runtime_state(handoff), selected_particles=count))
    view = impact.collect_archive(upstream)
    assert all(np.isfinite(value) for value in view['summary'].values())
    assert view['summary']['sigma_x_mm'] == 0
    assert np.sum(view['screens']['plane-264']['image']) == count
    assert view['screens']['plane-264']['beam_profiles']['x']['status'] != 'fitted'
