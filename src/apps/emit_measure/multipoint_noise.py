"""Offline repeat-window beam width and charge statistics."""
from copy import deepcopy
import math

import numpy as np

from .algorithms.multipoint_bax import Domain
from .algorithms.multipoint_bax.types import fingerprint
from .infobax_ict1 import scan_charge_summary
from .measurement_service import PointAcquisitionResult
from .multipoint_workflow import MeasurementRejected, point_widths

EXPORT_SCHEMA = 'half_multipoint_noise_export_v1'
CALIBRATION_SCHEMA = 'half_multipoint_noise_calibration_v1'
MIN_WINDOWS = 10


def noise_context(contract):
    """Bind acquisition/physical settings, independently of optimizer settings."""
    result = {key: contract[key] for key in (
        'machine_id', 'backend', 'variables', 'domain', 'measurement_contract',
        'exposure_pv', 'solenoid_settle', 'model_checks')}
    if 'operating_conditions' in contract:
        result['operating_conditions'] = contract['operating_conditions']
    return deepcopy(result)


def export_template(contract, exposure):
    return dict(schema=EXPORT_SCHEMA, source='', context=noise_context(contract),
                exposure=exposure, groups=[])


def _checked_charge_window(name, settings, window, start, end):
    samples = window.get('samples', [])
    opened = window.get('opened_at', math.nan)
    if (window.get('completed') is not True or len(samples) != settings['sample_count']
            or not start <= opened < end):
        raise ValueError(f'{name.upper()} calibration needs a complete stable charge window')
    previous = -math.inf
    for sample in samples:
        if sample['status'] != 'valid':
            continue
        timestamp, value = sample['source_timestamp'], sample['value']
        if not (opened <= timestamp <= sample['read_finished_at'] <= end
                and timestamp > previous and math.isfinite(value) and value >= 0):
            raise ValueError(f'{name.upper()} calibration has invalid values or reused timestamps')
        previous = timestamp
    summary = scan_charge_summary(settings, [window])
    if summary['status'] != 'valid':
        raise ValueError(f'{name.upper()} calibration window has insufficient valid charge samples')
    return summary['value'], summary['standard_error_nc']


def calibrate_noise(export):
    """Estimate the SD of point means, never the SEM of the calibration mean.

    Each group repeats a fixed current/K1 setting. Use the largest observed
    group/plane SD for the existing scalar likelihood. This is an estimate,
    not a confidence bound or a guarantee elsewhere in the search domain.
    """
    export = deepcopy(export)
    if 'capture_status' in export and export['capture_status'] != 'completed':
        raise ValueError('Noise capture did not complete; partial windows cannot establish this calibration')
    if (export.get('schema') != EXPORT_SCHEMA or not isinstance(export.get('source'), str)
            or not export['source'].strip()):
        raise ValueError('Noise export requires its schema and measurement source')
    context = export['context']
    # Require the complete binding rather than silently ignoring absent fields.
    if context != noise_context(context):
        raise ValueError('Invalid noise calibration context')
    domain = Domain(**context['domain'])
    metadata = context['measurement_contract']['measurement']
    samples = metadata['samples']
    if type(samples) is not int or samples < 3:
        raise ValueError('Noise calibration needs at least three frames per window')
    exposure = export.get('exposure')
    if context['exposure_pv']:
        if isinstance(exposure, bool) or exposure is None or not math.isfinite(exposure) or exposure < 0:
            raise ValueError('Noise calibration requires the measured camera exposure')
    elif exposure is not None:
        raise ValueError('Exposure must be null when no exposure channel is configured')
    if not export.get('groups'):
        raise ValueError('Provide repeated measurements at one or more fixed settings')
    charge_settings = export.get('charge_settings', {})
    if charge_settings and (set(charge_settings) not in ({'ict1'}, {'ict1', 'ict2'})
            or any((settings['element_id'], settings['channel'], settings['unit']) != (
                {'ict1': 'ICT01', 'ict2': 'ICT02'}[name], 'charge', 'nC')
                or settings['sample_count'] != samples
                or not 3 <= settings['minimum_samples'] <= samples
                for name, settings in charge_settings.items())):
        raise ValueError('Use ICT1 with optional ICT2 in nC and the configured sample count per window')
    identifiers, raw_paths, coordinates, intervals, reports = set(), set(), set(), [], []
    for group in export['groups']:
        current, k1 = tuple(group['current_a']), float(group['k1'])
        normalized = domain.normalize(current, k1)
        if not np.all(np.isfinite(normalized)) or np.any(normalized < 0) or np.any(normalized > 1):
            raise ValueError('Calibration setting is outside the experiment domain')
        coordinate = (*current, k1)
        if coordinate in coordinates:
            raise ValueError('Merge repeated groups at the same current/K1 setting')
        coordinates.add(coordinate)
        windows = group['windows']
        if len(windows) < MIN_WINDOWS:
            raise ValueError(f'At least {MIN_WINDOWS} separate windows per setting are required')
        values = {p: [] for p in domain.planes}
        charges = {name: [] for name in charge_settings}
        for window in sorted(windows, key=lambda w: float(w['started_at'])):
            identifier = window['id']
            if not isinstance(identifier, str) or not identifier.strip() or identifier in identifiers:
                raise ValueError('Measurement window IDs must be unique and nonempty')
            identifiers.add(identifier)
            start, end = float(window['started_at']), float(window['finished_at'])
            if not math.isfinite(start) or not math.isfinite(end) or not 0 <= start < end:
                raise ValueError('Measurement windows require ordered finite acquisition times')
            intervals.append((start, end))
            result = PointAcquisitionResult.from_dict(window['point'])
            if (result.k1 != k1 or result.method != metadata['method'] or len(result.frames) != samples):
                raise ValueError('Window K1, fitting method or frame count differs from calibration settings')
            for frame in result.frames:
                path = frame.get('raw_path')
                if path:
                    if path in raw_paths:
                        raise ValueError('Raw frame paths are reused across calibration windows')
                    raw_paths.add(path)
            try:
                point = point_widths(result, domain.planes, 0.)
            except MeasurementRejected as error:
                raise ValueError(str(error)) from error
            for plane in domain.planes:
                values[plane].append(point['widths_mm'][plane])
            charge_windows = window.get('charge_windows', {})
            if set(charge_windows) != set(charge_settings) or (charge_settings and result.ict1_window_id != identifier):
                raise ValueError('Charge samples must match the enabled monitors and image window ID')
            for name, settings in charge_settings.items():
                charges[name].append(_checked_charge_window(name, settings, charge_windows[name], start, end))
        stats = {}
        for plane, means in values.items():
            means = np.asarray(means)
            sd = float(np.std(means, ddof=1))
            if np.ptp(means) == 0 or not math.isfinite(sd) or sd <= 0:
                raise ValueError('Zero/invalid repeat-window variation cannot establish a positive noise level')
            half = len(means)//2
            stats[plane] = dict(window_means_mm=means.tolist(), std_mm=sd,
                half_difference_over_std=float(abs(means[:half].mean()-means[half:].mean())/sd))
        group_report = dict(current_a=list(current), k1=k1, window_count=len(windows), planes=stats)
        if charges:
            group_report['charges'] = {}
            for name, pairs in charges.items():
                means, errors = np.asarray(pairs).T
                half = len(means)//2
                group_report['charges'][name] = dict(
                    window_means_nc=means.tolist(), sample_std_nc=float(np.std(means, ddof=1)),
                    median_within_window_sem_nc=float(np.median(errors)),
                    half_difference_nc=float(means[half:].mean()-means[:half].mean()))
        reports.append(group_report)
    ordered = sorted(intervals)
    if any(left[1] > right[0] for left, right in zip(ordered, ordered[1:])):
        raise ValueError('Calibration windows overlap; do not split/reuse a measurement window')
    sigma = max(s['std_mm'] for g in reports for s in g['planes'].values())
    report = dict(noise_std_mm=sigma, estimator='maximum_group_plane_sample_std_of_window_means',
                  window_count=len(identifiers), groups=reports,
                  freshness='timed_unverified', context_fingerprint=fingerprint(context))
    if charge_settings:
        report['charge_window_std_nc'] = {name: max(g['charges'][name]['sample_std_nc'] for g in reports)
                                         for name in charge_settings}
    return dict(schema=CALIBRATION_SCHEMA, export=export, export_fingerprint=fingerprint(export), report=report)


def validate_noise_calibration(calibration, contract=None):
    if calibration.get('schema') != CALIBRATION_SCHEMA:
        raise ValueError('Unsupported noise calibration file')
    expected = calibrate_noise(calibration['export'])
    if fingerprint(calibration) != fingerprint(expected):
        raise ValueError('Noise calibration report or source data changed; rebuild the calibration')
    if contract is not None and fingerprint(noise_context(contract)) != expected['report']['context_fingerprint']:
        raise ValueError('Noise calibration does not match this experiment acquisition/physical settings')
    return expected['report']['noise_std_mm']


def bind_charge_noise(calibration, charge_settings):
    """Attach validated repeat-window SDs for monitors with matching acquisition settings."""
    bound = deepcopy(charge_settings)
    reported = calibration['report'].get('charge_window_std_nc', {})
    excluded = {'minimum_nc', 'retention', 'repeat_window_sd_nc'}
    for name, settings in bound.items():
        settings.pop('repeat_window_sd_nc', None)
        if name not in reported:
            continue
        captured = calibration['export']['charge_settings'][name]
        if ({key: value for key, value in captured.items() if key not in excluded}
                != {key: value for key, value in settings.items() if key not in excluded}):
            raise ValueError(f'{name.upper()} noise calibration does not match charge acquisition settings')
        settings['repeat_window_sd_nc'] = reported[name]
    return bound
