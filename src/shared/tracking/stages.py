"""Read-only stage diagnostics, tied to the upstream dependency of a result."""
from functools import lru_cache
from pathlib import Path

from half_linac.src.shared.runtime_state import read_runtime_state
from half_linac.src.shared.digital_shadow.session import file_digest
from .archive import _inside, resolve_upstream
from . import impact


def _stamp(path):
    stat = path.stat()
    return stat.st_ino, stat.st_size, stat.st_mtime_ns


def _native_stamps(directory):
    stamps = []
    for path in impact.native_files(directory).values():
        try:
            stamps.append(_stamp(_inside(directory, path.relative_to(directory))))
        except (OSError, ValueError) as exc:
            stamps.append(type(exc).__name__)
    return tuple(stamps)


@lru_cache(maxsize=8)
def _read_impact(directory, manifest_sha, beam_sha, stamps, version):
    manifest = read_runtime_state(directory / 'manifest.json')
    if manifest.get('status') != 'complete':
        raise ValueError('Upstream archive is incomplete')
    files = impact.source_files(directory)
    saved = directory / 'tracking-view.json'
    if saved.is_file():
        files.append(saved)
    for path in files:
        relative = path.relative_to(directory).as_posix()
        checked = _inside(directory, relative)
        if path.is_symlink() or manifest.get('artifacts', {}).get(relative) != file_digest(checked):
            raise ValueError(f'Upstream diagnostic checksum mismatch: {relative}')
    if file_digest(files[0]) != beam_sha:
        raise ValueError('Upstream diagnostics do not match the active beam')
    native_errors = {}
    for name, path in impact.native_files(directory).items():
        try:
            relative = path.relative_to(directory).as_posix()
            checked = _inside(directory, relative)
            if path.is_symlink() or manifest.get('artifacts', {}).get(relative) != file_digest(checked):
                raise ValueError('Native output checksum mismatch')
        except (OSError, ValueError) as exc:
            native_errors[name] = 'Missing native output' if isinstance(exc, FileNotFoundError) else str(exc)
    if saved.is_file():
        view = read_runtime_state(saved)
        if view.get('view_version') in (1, version):
            if not all(isinstance(view.get(k), dict) for k in ('curves', 'screens', 'summary')):
                raise ValueError('Incomplete upstream diagnostic record')
            if view['view_version'] == version and not native_errors:
                return view
            return impact.add_native(view, directory, native_errors)
    view = impact.collect_exit(*files[:2])
    return impact.add_native(view, directory, native_errors)


def upstream_results(directory, record, dependencies):
    """Called in a worker, never from a Qt paint or timer callback."""
    results = []
    entries = record.get('stages', [record])
    for index, entry in enumerate(entries):
        kind = entry.get('kind', 'impact_t')
        if kind != 'impact_t':
            continue
        result = dict(index=index, kind=kind, upstream_id=record['id'],
                      preparation=entry.get('preparation', 'cached'),
                      source_manifest_sha256=entry.get('manifest_sha256'),
                      elements=[], curves={}, screens={}, summary={})
        try:
            dependency = dependencies[index]
            if entry.get('manifest_sha256') and entry['manifest_sha256'] != dependency['manifest_sha256']:
                raise ValueError('Upstream dependency identity mismatch')
            source = resolve_upstream(directory, dependency)
            files = impact.source_files(source)
            if (source / 'tracking-view.json').is_file():
                files.append(source / 'tracking-view.json')
            stamps = tuple(_stamp(_inside(source, p.relative_to(source))) for p in files) + _native_stamps(source)
            view = _read_impact(source, dependency['manifest_sha256'], entry['sha256'], stamps, impact.VIEW_VERSION)
            manifest = read_runtime_state(source / 'manifest.json')
            result.update(view, completed_at=manifest.get('finished_at'),
                          source_manifest_sha256=dependency['manifest_sha256'])
            # Old injector archives recorded completion in their own manifest.
            if result['completed_at'] is None and (source / 'injector/manifest.json').is_file():
                nested = source / 'injector/manifest.json'
                if manifest.get('artifacts', {}).get('injector/manifest.json') == file_digest(nested):
                    result['completed_at'] = read_runtime_state(nested).get('finished_at')
        except (OSError, ValueError, KeyError, TypeError, IndexError, AttributeError) as exc:
            result['error'] = f'IMPACT-T diagnostics unavailable: {exc}'
        results.append(result)
    return results


def attach_stage_results(frame, directory):
    """Enrich legacy frames without modifying their sealed files or checksums."""
    record = frame.get('input_state', {}).get('tracking_beam')
    if not record:
        return frame
    manifest = read_runtime_state(Path(directory) / 'manifest.json')
    return dict(frame, stage_results=upstream_results(directory, record, manifest.get('upstream_runs', [])))
