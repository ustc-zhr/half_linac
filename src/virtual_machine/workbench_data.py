"""Immutable, PV-independent observation data for the VM workbench."""
from __future__ import annotations

from functools import lru_cache
from datetime import datetime, timezone
from zoneinfo import ZoneInfo
import hashlib
import json
import math
from numbers import Real
from pathlib import Path

from half_linac.src.shared.runtime_state import read_runtime_state, write_runtime_state
from half_linac.src.shared.tracking.results import occurrences, columns, collect_results, tracked_twiss
from half_linac.src.shared.tracking.stages import attach_stage_results


def format_number(value, *, signed=False):
    """Six significant digits for readouts only; preserve small nonzero values."""
    if not isinstance(value, Real) or not math.isfinite(value):
        return '—'
    if value == 0:
        return '0'
    return format(value, '+.6g' if signed else '.6g')


def gaussian_width_summary(screen):
    profiles = screen.get('beam_profiles', {})
    if not profiles:
        return ''
    widths = []
    for plane in ('x', 'y'):
        fit = profiles.get(plane, {})
        if fit.get('status') == 'fitted':
            warning = '' if fit['quality']['usable'] else f" ({fit['quality']['status'].replace('_', ' ')})"
            widths.append(f"{plane.upper()} {format_number(fit['sigma_mm'])}{warning}")
        else:
            widths.append(f'{plane.upper()} unavailable')
    return 'Gaussian σ (mm): ' + ' · '.join(widths)


def format_timestamp(value):
    """Display observation and baseline timestamps in Beijing time."""
    if not value:
        return ''
    try:
        completed = datetime.fromisoformat(value.replace('Z', '+00:00'))
        if completed.tzinfo is None:
            completed = completed.replace(tzinfo=timezone.utc)
        return completed.astimezone(ZoneInfo('Asia/Shanghai')).strftime('%Y-%m-%d %H:%M:%S BJT')
    except (TypeError, ValueError):
        return ''


def input_version(state):
    # A manual submission does not change the beam currently driving the machine.
    if "tracking_request" in state:
        state = {k: v for k, v in state.items() if k != "tracking_request"}
    return hashlib.sha256(json.dumps(state, sort_keys=True).encode()).hexdigest()


def observation_dir(runtime_json):
    return Path(runtime_json).parent / '.vm-workbench'


def save_observation(path, data):
    write_runtime_state(path, data)


def _stamp(path):
    stat = path.stat()
    return stat.st_ino, stat.st_size, stat.st_mtime_ns


@lru_cache(maxsize=3)
def _read_frame(path, stamp):
    # The worker atomically replaces the file. Cache large plot arrays between polls.
    raw = path.read_bytes()
    frame = json.loads(raw)
    if not isinstance(frame, dict) or not all(isinstance(frame.get(k), dict) for k in ('curves', 'screens')):
        raise ValueError('Incomplete VM plotting frame')
    return frame, hashlib.sha256(raw).hexdigest()


def _archive_frame(directory):
    manifest = read_runtime_state(directory / 'manifest.json')
    if manifest.get('status') != 'complete':
        return None
    path = directory / 'result.json'
    frame, checksum = _read_frame(path, _stamp(path))
    if (manifest.get('artifacts', {}).get('result.json') != checksum
            or frame.get('input_version') != manifest.get('input_version')):
        return None
    return attach_stage_results(dict(frame, archive=str(directory), completed_at=manifest.get('finished_at'),
                                    publication=manifest.get('publication', {})), directory)


@lru_cache(maxsize=2)
def _completed_runs(runs, stamp):
    # Used when the latest pointer is missing or damaged. Run directories are private to this VM.
    candidates = []
    for path in runs.glob('*/manifest.json'):
        try:
            manifest = read_runtime_state(path)
            if manifest.get('status') == 'complete':
                candidates.append((manifest.get('finished_at') or '', path.parent))
        except (OSError, ValueError, AttributeError):
            continue
    return [directory for _, directory in sorted(candidates, reverse=True)]


def _recover_history(runs):
    for directory in _completed_runs(runs, _stamp(runs)):
        try:
            frame = _archive_frame(directory)
            if frame is not None:
                return frame
        except (OSError, ValueError, TypeError, AttributeError):
            continue


def display_result(directory, status):
    runs = directory / 'runs'
    path = directory / 'result.json'
    try:
        frame, checksum = _read_frame(path, _stamp(path))
        if frame.get('archive'):
            archived = runs / Path(frame['archive']).name
            manifest = read_runtime_state(archived / 'manifest.json')
            if (manifest.get('status') == 'complete' and manifest.get('input_version') == frame.get('input_version')
                    and manifest.get('artifacts', {}).get('result.json') == checksum):
                return attach_stage_results(dict(frame, archive=str(archived), completed_at=manifest.get('finished_at'),
                                                publication=manifest.get('publication', {})), archived)
        elif (status.get('result') and frame.get('session') and frame['session'] == status.get('session')
                and frame.get('input_version') and frame['input_version'] == status.get('result_version')
                and frame['calculation'] <= status.get('calculation', 0)):
            # Legacy frames without a manifest can still be authenticated by their own worker status.
            return dict(frame, completed_at=status.get('completed_at'),
                        publication=status.get('publication', {}) if frame['calculation'] == status['calculation'] else {})
    except (OSError, ValueError, KeyError, TypeError, AttributeError):
        pass
    if runs.is_dir():
        return _recover_history(runs)
