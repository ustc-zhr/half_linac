#!/usr/bin/env python3
"""Estimate noise of consecutive window averages from an offline calibration archive."""
import argparse
import hashlib
import json
from pathlib import Path
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from repo_bootstrap import ensure_repo_import_path

ensure_repo_import_path(__file__)
from half_linac.src.apps.emit_measure.multipoint_noise import (
    CALIBRATION_SCHEMA, calibrate_noise, validate_noise_calibration,
)


def distribution(values):
    return dict(minimum=float(np.min(values)), median=float(np.median(values)), maximum=float(np.max(values)))


def averaging_series(window_means, group_sizes):
    values = np.asarray(window_means, dtype=float)
    sd = float(np.std(values, ddof=1))
    estimates = {}
    for size in group_sizes:
        alignments = []
        for offset in range(min(size, max(0, len(values) - 2*size + 1))):
            blocks = (len(values) - offset)//size
            samples = values[offset:offset+blocks*size]
            individual_sd = float(np.std(samples, ddof=1))
            averaged_sd = float(np.std(samples.reshape(blocks, size).mean(axis=1), ddof=1))
            effective_count = (individual_sd/averaged_sd)**2 if individual_sd > 0 and averaged_sd > 0 else None
            alignments.append(dict(start_offset=offset, disjoint_averages=blocks, window_sd=individual_sd,
                                   averaged_sd=averaged_sd, equivalent_independent_windows=effective_count))
        effective = [row['equivalent_independent_windows'] for row in alignments
                     if row['equivalent_independent_windows'] is not None]
        averaged = [row['averaged_sd'] for row in alignments]
        estimates[str(size)] = dict(
            averaged_sd_across_alignments=distribution(averaged) if averaged else None,
            equivalent_independent_windows_across_alignments=distribution(effective) if effective else None,
            alignments=alignments,
        )
    separated = len(values)//2
    half_difference = float(values[separated:].mean()-values[:separated].mean())
    return dict(single_window_sd=sd, signed_half_difference=half_difference,
                averaging=estimates)


def diagnose(data, group_sizes):
    if (not group_sizes or any(type(size) is not int or size < 2 for size in group_sizes)
            or len(set(group_sizes))!=len(group_sizes)):
        raise ValueError('Provide distinct averaging sizes of at least two windows')
    if data.get('schema') == CALIBRATION_SCHEMA:
        validate_noise_calibration(data)
        calibration = data
    else:
        calibration = calibrate_noise(data)
    groups = []
    for source, group in zip(calibration['export']['groups'], calibration['report']['groups'], strict=True):
        windows = sorted(source['windows'], key=lambda w: float(w['started_at']))
        starts = np.array([w['started_at'] for w in windows], dtype=float)
        ends = np.array([w['finished_at'] for w in windows], dtype=float)
        spans = {str(n): distribution(ends[n-1:] - starts[:len(windows)-n+1])
                 for n in group_sizes if 2*n <= len(windows)}
        signals = {
            plane: dict(unit='mm', **averaging_series(stats['window_means_mm'], group_sizes))
            for plane, stats in group['planes'].items()
        }
        signals.update({
            name: dict(unit='nC', **averaging_series(stats['window_means_nc'], group_sizes))
            for name, stats in group.get('charges', {}).items()
        })
        groups.append(dict(current_a=group['current_a'], k1=group['k1'], windows=len(windows),
            interval_between_starts_s=distribution(np.diff(starts)),
            gap_between_windows_s=distribution(starts[1:]-ends[:-1]),
            elapsed_span_of_contiguous_averages_s=spans, signals=signals))
    return dict(schema='half_multipoint_window_noise_diagnostic_v1',
        export_fingerprint=calibration['export_fingerprint'],
        context_fingerprint=calibration['report']['context_fingerprint'],
        source=calibration['export']['source'], windows_per_average=list(group_sizes), groups=groups,
        interpretation=[
            'Each alignment compares disjoint group means to the same underlying individual windows.',
            'Alignments share windows. Their spread is a sensitivity check on the partition, not a confidence interval.',
            'An equivalent independent count estimates the observed variance ratio at this setting and cadence.',
            'Constant series, degenerate partitions and fewer than two disjoint averages have no count estimate.',
            'Drift and irregular acquisition spacing are retained. The diagnostic does not change optimizer calibration.',
        ])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('input', type=Path, help='Repeat-window export or its frozen calibration JSON')
    parser.add_argument('--output', type=Path, required=True, help='New offline report, never overwritten')
    parser.add_argument('--windows-per-average', type=int, nargs='+', default=[2, 4, 8, 18])
    args = parser.parse_args()
    raw = args.input.read_bytes()
    report = diagnose(json.loads(raw), args.windows_per_average)
    report['input_sha256'] = hashlib.sha256(raw).hexdigest()
    with args.output.open('x') as stream:
        json.dump(report, stream, indent=2, sort_keys=True, allow_nan=False)
        stream.write('\n')
    print(f'Wrote repeat-window diagnostic for {len(report["groups"])} fixed settings to {args.output}')


if __name__ == '__main__':
    main()
