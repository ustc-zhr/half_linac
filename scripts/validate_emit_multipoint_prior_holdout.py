#!/usr/bin/env python3
"""Compare frozen transport predictions with independent screen-width observations offline."""
import argparse
from bisect import bisect_left, bisect_right
import hashlib
from itertools import accumulate
import json
import math
from pathlib import Path
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from repo_bootstrap import ensure_repo_import_path
ensure_repo_import_path(__file__)
from half_linac.src.apps.emit_measure.algorithms.multipoint_bax import FrozenTransportPrior
from half_linac.src.apps.emit_measure.algorithms.multipoint_bax.types import fingerprint
from half_linac.src.apps.emit_measure.multipoint_conditions import check_conditions, validate_conditions
from half_linac.src.apps.emit_measure.multipoint_noise import repeat_width_observations


SCHEMA = 'half_multipoint_prior_holdout_v1'
IDENTITY = ('machine_id', 'variables', 'quad', 'screen')


def number(value, name):
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value):
        raise ValueError(f'{name} must be a finite number')
    return float(value)


def label(value, name):
    if not isinstance(value, str) or not value.strip() or value != value.strip():
        raise ValueError(f'{name} must be a nonempty string without surrounding whitespace')
    return value


def window_interval(values):
    if not isinstance(values, list) or len(values) != 2:
        raise ValueError('Observation window interval must contain both acquisition times')
    start, end = (number(value, 'Observation time') for value in values)
    if not 0. <= start < end:
        raise ValueError('Observation window requires ordered acquisition times')
    return start, end


def holdout_from_repeat_windows(prior, exports):
    """Use completed, explicitly selected captures as screen-width observations."""
    observations = repeat_width_observations(
        prior.domain, prior.to_dict()['provenance'].get('operating_conditions'), exports)
    return dict(schema=SCHEMA, prior_fingerprint=prior.fingerprint, **observations)


def check_sample_readbacks(sample_id, records, channels, bound):
    readbacks = {}
    for record in records:
        key = (record['element_id'], record['channel'])
        if key in readbacks:
            raise ValueError(f'{sample_id} has duplicate operating readback {key}')
        readbacks[key] = number(record['value'], 'Operating readback')
    if readbacks.keys() != set(channels):
        raise ValueError(f'{sample_id} must have one readback for each declared operating condition')
    try:
        check_conditions(bound, readbacks.__getitem__)
    except RuntimeError as error:
        raise ValueError(f'{sample_id}: {error}') from error


def summarize_settings(groups, planes):
    """Separate mean prediction error by setting from observed repeatability."""
    settings = []
    for coordinate, windows in sorted(groups.items()):
        summary = {}
        for plane in planes:
            results = [window[plane] for window in windows]
            widths = [result['observed_mm'] for result in results]
            mean = float(np.mean(widths))
            predicted = results[0]['predicted_mm']
            bias = predicted-mean
            summary[plane] = dict(observed_mean_mm=mean, predicted_mm=predicted,
                                  observed_repeat_sd_mm=float(np.std(widths, ddof=1)) if len(widths) > 1 else None,
                                  mean_residual_mm=bias, relative_mean_error=bias/mean)
        settings.append(dict(current_a=list(coordinate[:-1]), k1=coordinate[-1], sample_count=len(windows),
                             planes=summary))
    return settings


def validate_holdout(prior, holdout, *, max_relative_error=None):
    if holdout.get('schema') != SCHEMA or holdout.get('prior_fingerprint') != prior.fingerprint:
        raise ValueError('Holdout schema and fingerprint of the frozen prior must match')
    provenance = prior.to_dict()['provenance']
    for key in ('machine_id', 'quad', 'screen'):
        label(provenance.get(key), f'Prior {key}')
    variables = provenance.get('variables')
    if not isinstance(variables, list) or len(variables) != prior.domain.dimension:
        raise ValueError('Prior must identify the ordered tuning variables')
    if len({label(v, 'Prior tuning variable') for v in variables}) != len(variables):
        raise ValueError('Prior tuning variables must be distinct')
    for key in IDENTITY:
        if holdout.get(key) != provenance[key]:
            raise ValueError(f'Holdout {key} differs from the prior')
    if number(holdout.get('energy_mev'), 'Energy') != prior.domain.energy_mev:
        raise ValueError('Holdout energy differs from the prior')
    source = label(holdout.get('source'), 'Holdout source')
    width_method = label(holdout.get('width_method'), 'Observed width method')
    if max_relative_error is not None and number(max_relative_error, 'Maximum relative error') < 0:
        raise ValueError('Maximum relative error must be nonnegative')

    spec = validate_conditions(provenance.get('operating_conditions'))
    channels = [(c['element_id'], c['channel']) for c in spec['checks']]
    moving = {*variables, provenance['quad']}
    if not channels or any(element in moving for element, _ in channels):
        raise ValueError('Prior must declare nonempty operating conditions on fixed devices')
    bound = dict(spec=spec, bindings=[dict(pv=key) for key in channels])
    reference_fit = provenance.get('reference_fit') or {}
    reference_ids = set(reference_fit.get('measurement_ids', ()))
    reference_observations = set(reference_fit.get('observation_ids', ()))
    reference_acquisition = reference_fit.get('repeat_window_acquisition') or {}
    reference_windows = sorted(window_interval(value) for value in reference_acquisition.get('window_intervals_s', ()))
    if any(left[1] > right[0] for left, right in zip(reference_windows, reference_windows[1:])):
        raise ValueError('Reference fit has overlapping acquisition windows')
    reference_ends = [end for _, end in reference_windows]
    if not isinstance(holdout.get('samples'), list) or not holdout['samples']:
        raise ValueError('Supply at least one independent screen-width sample')
    predictors = {p: prior.plane(p) for p in prior.domain.planes}
    samples, coordinates, ids, groups = [], [], set(), {}
    checked_intervals = 0
    for sample in holdout['samples']:
        sample_id = label(sample.get('measurement_id'), 'Measurement ID')
        if sample_id in reference_ids or sample_id in reference_observations:
            raise ValueError(f'{sample_id} was already used in the reference fit')
        if sample_id in ids:
            raise ValueError(f'Duplicate measurement ID {sample_id}')
        ids.add(sample_id)
        timing = {}
        if 'window_interval_s' in sample:
            start, end = window_interval(sample['window_interval_s'])
            index = bisect_right(reference_ends, start)
            if index < len(reference_windows) and reference_windows[index][0] < end:
                raise ValueError(f'{sample_id} overlaps an acquisition window used in the reference fit')
            checked_intervals += bool(reference_windows)
            timing['window_interval_s'] = [start, end]
        currents = [number(value, 'Current') for value in sample['current_a']]
        k1 = number(sample['k1'], 'K1')
        coordinate = prior.domain.normalize(currents, k1)
        readbacks = {'operating_readbacks': sample['operating_readbacks']}
        if 'operating_readbacks_end' in sample:
            readbacks['operating_readbacks_end'] = sample['operating_readbacks_end']
        for phase, records in readbacks.items():
            check_sample_readbacks(f'{sample_id} ({phase})', records, channels, bound)
        widths = sample['widths_mm']
        if not isinstance(widths, dict) or widths.keys() != predictors.keys():
            raise ValueError(f'{sample_id} must contain widths for exactly the prior target planes')
        errors = {}
        for plane, predict in predictors.items():
            observed = number(widths[plane], 'Observed width')
            predicted = number(float(predict(coordinate)[0]), 'Predicted width')
            if min(observed, predicted) <= 0:
                raise ValueError(f'{sample_id} must have positive widths in {plane}')
            residual = predicted-observed
            errors[plane] = dict(observed_mm=observed, predicted_mm=predicted, residual_mm=residual,
                                 relative_error=number(residual/observed, 'Relative error'))
        samples.append(dict(measurement_id=sample_id, current_a=currents, k1=k1, planes=errors, **readbacks, **timing))
        coordinates.append(coordinate)
        groups.setdefault((*currents, k1), []).append(errors)

    coverage = [dict(axis=name, min_normalized=float(min(values)), max_normalized=float(max(values)),
                     distinct_values=len(set(values)))
                for name, values in zip([*variables, 'k1'], zip(*coordinates))]
    settings = summarize_settings(groups, predictors)
    planes = {}
    for plane in predictors:
        residuals = [s['planes'][plane]['residual_mm'] for s in samples]
        setting_stats = [s['planes'][plane] for s in settings]
        worst = max(settings, key=lambda s: abs(s['planes'][plane]['relative_mean_error']))
        planes[plane] = dict(
            bias_mm=float(np.mean(residuals)), rmse_mm=float(np.linalg.norm(residuals)/math.sqrt(len(samples))),
            max_absolute_error_mm=max(map(abs, residuals)),
            max_relative_error=max(abs(s['planes'][plane]['relative_error']) for s in samples),
            setting_mean_rmse_mm=math.hypot(*(s['mean_residual_mm'] for s in setting_stats))/math.sqrt(len(settings)),
            max_absolute_setting_relative_mean_error=abs(worst['planes'][plane]['relative_mean_error']),
            worst_mean_error_setting=dict(current_a=worst['current_a'], k1=worst['k1']),
        )
    within_limit = None if max_relative_error is None else all(
        p['max_relative_error'] <= max_relative_error for p in planes.values())
    return dict(schema='half_multipoint_prior_holdout_report_v1', prior_fingerprint=prior.fingerprint,
                identity={key: provenance[key] for key in IDENTITY}, energy_mev=prior.domain.energy_mev,
                prior_usage=provenance.get('usage'), source=source, observed_width_method=width_method,
                predicted_width_method='transported RMS', reference_fit_id_count=len(reference_ids),
                reference_fit_observation_id_count=len(reference_observations),
                reference_window_interval_count=len(reference_windows), holdout_intervals_checked=checked_intervals,
                sample_count=len(samples), distinct_settings=len(settings),
                distinct_current_vectors=len({c[:-1] for c in groups}),
                operating_conditions=spec, normalized_coverage=coverage, planes=planes, samples=samples,
                settings=settings,
                max_relative_error_limit=max_relative_error, within_sample_error_limit=within_limit)


def audit_optimization_overlap(samples, ids, intervals):
    if {sample['measurement_id'] for sample in samples}.intersection(ids):
        raise ValueError('Screen-width observations overlap archived optimization measurement IDs')
    windows = sorted(window_interval(interval) for interval in intervals)
    starts = [start for start, _ in windows]
    latest_ends = list(accumulate((end for _, end in windows), max))
    checked = 0
    for sample in samples:
        interval = sample.get('window_interval_s')
        if interval is None or not windows:
            continue
        start, end = interval
        index = bisect_left(starts, end)
        if index and latest_ends[index-1] > start:
            raise ValueError(f"{sample['measurement_id']} overlaps an archived optimization acquisition window")
        checked += 1
    return dict(optimization_intervals=len(windows), holdout_intervals_checked=checked)


def audit_holdout_files(prior, paths, *, repeat_windows=False, max_relative_error=None,
                        error_calibration_paths=(), optimization_ids=(), optimization_intervals=()):
    """Recompute width evidence from the supplied files for this frozen prior."""
    if error_calibration_paths and not repeat_windows:
        raise ValueError('Error calibration requires repeat-window holdout archives')
    inputs = [(Path(path), Path(path).read_bytes()) for path in paths]
    if not inputs or (not repeat_windows and len(inputs) != 1):
        raise ValueError('Supply one holdout JSON or one or more completed repeat-window exports')
    if repeat_windows:
        holdout = holdout_from_repeat_windows(prior, (json.loads(raw) for _, raw in inputs))
        hashes = {'repeat_windows': {str(path): hashlib.sha256(raw).hexdigest() for path, raw in inputs}}
    else:
        holdout = json.loads(inputs[0][1])
        hashes = {'holdout': hashlib.sha256(inputs[0][1]).hexdigest()}
    report = validate_holdout(prior, holdout, max_relative_error=max_relative_error)
    optimization_ids, optimization_intervals = tuple(optimization_ids), tuple(optimization_intervals)
    report['optimization_overlap_check'] = audit_optimization_overlap(
        report['samples'], optimization_ids, optimization_intervals)
    if repeat_windows:
        report['repeat_window_acquisition'] = holdout['repeat_window_acquisition']
    report['input_sha256'] = hashes
    if error_calibration_paths:
        calibration = audit_holdout_files(prior, error_calibration_paths, repeat_windows=True,
                                          optimization_ids=optimization_ids, optimization_intervals=optimization_intervals)
        report['error_calibration'] = compare_repeat_error_ranges(calibration, report)
        report['error_calibration']['optimization_overlap_check'] = calibration['optimization_overlap_check']
        report['input_sha256']['error_calibration_repeat_windows'] = calibration['input_sha256']['repeat_windows']
    return report


def compare_repeat_error_ranges(calibration, holdout):
    """Compare observed setting-mean errors across independently acquired currents."""
    if (calibration['prior_fingerprint'] != holdout['prior_fingerprint']
            or calibration['repeat_window_acquisition'] != holdout['repeat_window_acquisition']):
        raise ValueError('Error calibration and holdout require the same prior and image acquisition settings')
    sample_groups = (calibration['samples'], holdout['samples'])
    ids = [{sample['measurement_id'] for sample in samples} for samples in sample_groups]
    if ids[0] & ids[1]:
        raise ValueError('Error calibration and holdout reuse an observation ID')
    intervals = sorted(window_interval(sample['window_interval_s'])
                       for samples in sample_groups for sample in samples)
    if any(left[1] > right[0] for left, right in zip(intervals, intervals[1:])):
        raise ValueError('Error calibration and holdout acquisition windows overlap')
    settings = (calibration['settings'], holdout['settings'])
    currents = [{tuple(setting['current_a']) for setting in group} for group in settings]
    if currents[0] & currents[1]:
        raise ValueError('Error calibration and holdout require disjoint current vectors')

    by_k1 = {}
    for setting in calibration['settings']:
        by_k1.setdefault(setting['k1'], []).append(setting['planes'])
    rows = []
    for setting in holdout['settings']:
        group = by_k1.get(setting['k1'])
        planes = {}
        for plane, observation in setting['planes'].items():
            residual = observation['mean_residual_mm']
            error_limit = None if group is None else max(abs(item[plane]['mean_residual_mm']) for item in group)
            calibration_sd = [] if group is None else [
                item[plane]['observed_repeat_sd_mm'] for item in group if item[plane]['observed_repeat_sd_mm'] is not None]
            planes[plane] = dict(mean_residual_mm=residual, calibration_max_abs_mean_residual_mm=error_limit,
                within_observed_error_range=None if error_limit is None else abs(residual) <= error_limit,
                calibration_max_repeat_sd_mm=max(calibration_sd, default=None),
                holdout_repeat_sd_mm=observation['observed_repeat_sd_mm'])
        rows.append(dict(current_a=setting['current_a'], k1=setting['k1'], planes=planes,
                         calibration_settings_at_k1=0 if group is None else len(group)))
    return dict(source=calibration['source'], calibration_distinct_current_vectors=len(currents[0]),
                holdout_distinct_current_vectors=len(currents[1]),
                calibration_window_count=calibration['sample_count'],
                unmatched_holdout_settings=sum(row['calibration_settings_at_k1'] == 0 for row in rows),
                settings=rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('prior', type=Path, help='Frozen transport prior JSON')
    parser.add_argument('holdout', type=Path, nargs='+', help='One observations JSON or completed repeat-window exports')
    parser.add_argument('--repeat-windows', action='store_true', help='Read completed repeat_windows.json archives directly')
    parser.add_argument('--error-calibration-repeat-windows', type=Path, nargs='+',
                        help='Additional completed archives at disjoint currents for empirical K1-matched error ranges')
    parser.add_argument('--output', type=Path, required=True, help='New report JSON file')
    parser.add_argument('--max-relative-error', type=float, help='Optional per-sample absolute relative error limit, e.g. 0.05')
    args = parser.parse_args()
    if args.error_calibration_repeat_windows and not args.repeat_windows:
        parser.error('--error-calibration-repeat-windows requires --repeat-windows for the holdout')
    try:
        prior_data = args.prior.read_bytes()
        prior = FrozenTransportPrior.from_dict(json.loads(prior_data))
        report = audit_holdout_files(prior, args.holdout, repeat_windows=args.repeat_windows,
                                     max_relative_error=args.max_relative_error,
                                     error_calibration_paths=args.error_calibration_repeat_windows or ())
        report['input_sha256']['prior'] = hashlib.sha256(prior_data).hexdigest()
        encoded_report = json.dumps(report, indent=2, allow_nan=False)+'\n'
        with args.output.open('x') as stream:
            stream.write(encoded_report)
    except (OSError, ValueError, KeyError, TypeError, AttributeError, ArithmeticError) as error:
        parser.error(str(error))
    print(f'Holdout report: {args.output}')
    return int(report['within_sample_error_limit'] is False)


if __name__ == '__main__':
    sys.exit(main())
