"""Portable artifacts and engine-neutral plots; no IOC or solver required."""
import json
from pathlib import Path
import shutil
from types import SimpleNamespace
from unittest.mock import Mock
import zipfile

import numpy as np
import pytest

from half_linac.src.shared.runtime_state import read_runtime_state, write_runtime_state
from half_linac.src.shared.digital_shadow.image_store import ImageStore
from half_linac.src.shared.digital_shadow.session import file_digest
from half_linac.src.shared.tracking.archive import export_run, relocated_images, seal_run, verify_package
from half_linac.src.shared.tracking.results import collect_results, screen_profiles


def test_package_survives_moving_upstream_and_image_store(tmp_path):
    source = tmp_path / 'original'
    run, upstream = source / 'run', source / 'upstream'
    upstream.mkdir(parents=True)
    (upstream / 'particles.bin').write_bytes(b'upstream particles')
    seal_run(upstream, status='complete')
    run.mkdir()
    (run / 'raw.sdds').write_bytes(b'raw outputs')
    store = ImageStore(source / 'image-store', 1024**2)
    array = np.arange(16, dtype=np.uint16).reshape(4, 4)
    ref = store.put(array)
    bundle = dict(store_root=str(store.root), frames=[{'object': ref, 'background': {'object': ref}}])
    write_runtime_state(run / 'image_index.json', bundle)
    seal_run(run, status='complete', upstream_runs=[dict(directory=str(upstream),
        manifest_sha256=file_digest(upstream / 'manifest.json'))])
    original_manifest = (run / 'manifest.json').read_bytes()
    package = export_run(run, tmp_path / 'full.zip')
    # Original resources are no longer accessible at their recorded paths.
    source.rename(tmp_path / 'unmounted')
    extracted = tmp_path / 'moved'
    with zipfile.ZipFile(package) as zipped:
        assert len([n for n in zipped.namelist() if n.startswith('images/')]) == 1
        zipped.extractall(extracted)
    restored = verify_package(extracted)
    assert (restored / 'manifest.json').read_bytes() == original_manifest
    relocated = relocated_images(restored, read_runtime_state(restored / 'image_index.json'))
    np.testing.assert_array_equal(ImageStore(relocated['store_root'], 1024**2).get(ref), array)
    # Exporting again must resolve upstream dependencies within this package.
    again = export_run(restored, tmp_path / 'again.zip')
    with zipfile.ZipFile(again) as zipped:
        zipped.extractall(tmp_path / 'second-move')
    extracted.rename(tmp_path / 'previous-move')
    assert export_run(tmp_path / 'second-move/run', tmp_path / 'third.zip').is_file()
    extracted = tmp_path / 'previous-move'
    restored = extracted / 'run'
    (restored / 'raw.sdds').write_bytes(b'tampered')
    with pytest.raises(ValueError, match='integrity'):
        verify_package(extracted)


@pytest.mark.parametrize('damage', ['corrupt', 'missing', 'running', 'escape'])
def test_export_rejects_invalid_run_and_preserves_destination(tmp_path, damage):
    run = tmp_path / 'run'
    run.mkdir()
    raw = run / 'result.bin'
    raw.write_bytes(b'valid result')
    seal_run(run, status='complete')
    if damage == 'corrupt':
        raw.write_bytes(b'changed result')
    elif damage == 'missing':
        raw.unlink()
    else:
        manifest = read_runtime_state(run / 'manifest.json')
        if damage == 'running':
            manifest['status'] = 'running'
        else:
            manifest['artifacts']['../outside'] = 'unknown'
        write_runtime_state(run / 'manifest.json', manifest)
    destination = tmp_path / 'export.zip'
    destination.write_bytes(b'previous export')
    with pytest.raises((ValueError, FileNotFoundError)):
        export_run(run, destination)
    assert destination.read_bytes() == b'previous export'
    assert list(tmp_path.glob('*.zip')) == [destination]


def test_projections_preserve_counts_coordinates_and_energy_units(tmp_path, monkeypatch):
    values = dict(x=[-.001, .001], y=[-.002, .002], xp=[-.003, .003], yp=[-.004, .004],
                  t=[1e-9 - 2e-12, 1e-9 + 2e-12], p=[10, 20])
    dataset = SimpleNamespace(columnName=list(values), columnData=[[v] for v in values.values()], load=Mock())
    monkeypatch.setattr('half_linac.src.shared.elegant_backend.parser._new_legacy_sdds_dataset', lambda: dataset)
    (tmp_path / 'tracking-screen.out').touch()
    state = dict(usedline=['W'], lattice={'W': dict(TYPE='WATCH', FILENAME='%s-screen.out')})
    result = collect_results(state, tmp_path, rootname='tracking')
    assert result['schema'] == 'beam_tracking_result_v1'
    screen = result['screens']['0']
    assert screen['sx'] == 1
    assert screen['beam_profiles']['x']['status'] == 'fit_failed'
    assert 'sigma_mm' not in screen['beam_profiles']['x']
    for projection in screen['projections'].values():
        assert np.sum(projection['image']) == 2
    assert screen['projections']['X phase space']['extent'] == [-1, 1, -3, 3]
    extent = screen['projections']['Time–energy']['extent']
    np.testing.assert_allclose(extent[:2], [-2, 2])
    np.testing.assert_allclose(extent[2:], .51099895 * (np.sqrt(1 + np.array([10, 20])**2) - 1))
    del values['p']
    dataset.columnName = list(values)
    dataset.columnData = [[v] for v in values.values()]
    screen = collect_results(state, tmp_path, rootname='tracking')['screens']['0']
    assert 'image' in screen and 'image' in screen['projections']['X phase space']
    assert 'error' in screen['projections']['Time–energy']


def test_gaussian_width_tracks_the_core_separately_from_particle_rms():
    rng = np.random.default_rng(723)
    x = np.r_[rng.normal(0.4, 0.8, 50_000), rng.normal(0.4, 5, 600)]
    y = rng.normal(-0.3, 1.5, len(x))
    profiles = screen_profiles(x, y)
    np.testing.assert_allclose([profiles[p]['sigma_mm'] for p in ('x', 'y')], [0.8, 1.5], rtol=.025)
    assert x.std() - profiles['x']['sigma_mm'] > .1
    assert all(fit['quality']['usable'] and sum(fit['counts']) == len(x) for fit in profiles.values())
