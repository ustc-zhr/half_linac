#!/usr/bin/env python3
"""Audit offline ICT-proxy interpolation at independent current scans.

This reports sampled errors and, only for explicitly supplied thresholds,
changes in feasibility decisions. It neither accepts a simulator prior nor
starts tracking or connects to a machine.
"""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from scripts.compare_emit_multipoint_model import compare_current_interpolation, digest, validate_pair
from scripts.export_emit_multipoint_model import load_record


CHANNELS = ('ict1', 'ict2')


def compare_charge_interpolation(grid, validation, *, variable, thresholds_nc=None):
    """Compare model observations, without training on held-out measurements.

    Callers load archives with load_record and separately check actual model
    input pairing. K1-dependent charge is retained rather than averaged away.
    Thresholds describe an offline diagnostic, never a real-machine setting.
    """
    thresholds = {} if thresholds_nc is None else dict(thresholds_nc)
    if (set(thresholds) - set(CHANNELS) or ('ict2' in thresholds and 'ict1' not in thresholds)
            or any(isinstance(v, bool) or not math.isfinite(v) or v < 0 for v in thresholds.values())):
        raise ValueError('Use finite nonnegative ICT1 and optional ICT2 thresholds in nC')
    # Reuse domain, source identity, independent-current and full-cell coverage
    # checks. Its width tolerance is irrelevant to this charge diagnostic.
    width_report = compare_current_interpolation(grid, validation, variable=variable)
    scans = {}
    spans = []
    for record in [*grid, *validation]:
        current = record['currents'][variable]
        samples = sorted(record['data']['samples'], key=lambda row: row['k1'])
        for sample in samples:
            values = sample['charge_proxies_nc']
            if (set(values) != set(CHANNELS) or any(isinstance(v, bool) or not math.isfinite(v) or v < 0
                                                   for v in values.values())):
                raise ValueError('Model charges must contain finite nonnegative ICT1 and ICT2 values')
        scans[current] = samples
        spans.append(dict(current_a=current, span_nc={
            channel: float(np.ptp([s['charge_proxies_nc'][channel] for s in samples]))
            for channel in CHANNELS}))
    cells = []
    for width_cell in width_report['cells']:
        low, held, high = width_cell['currents_a']
        fraction = width_cell['interpolation_fraction']
        rows = []
        for a, b, c in zip(scans[low], scans[held], scans[high]):
            channels = {}
            for channel in CHANNELS:
                actual = b['charge_proxies_nc'][channel]
                predicted = ((1-fraction)*a['charge_proxies_nc'][channel]
                             + fraction*c['charge_proxies_nc'][channel])
                error = predicted-actual
                channels[channel] = dict(actual_nc=actual, predicted_nc=predicted,
                    signed_error_nc=error, absolute_error_nc=abs(error),
                    relative_error=abs(error)/actual if actual else None,
                    decision_change_interval_nc=None if error == 0 else dict(
                        lower_exclusive=min(actual, predicted), upper_inclusive=max(actual, predicted)),
                    decision=None if channel not in thresholds else dict(
                        minimum_nc=thresholds[channel], actual_feasible=actual >= thresholds[channel],
                        predicted_feasible=predicted >= thresholds[channel]))
            joint = None if not thresholds else dict(
                actual_feasible=all(channels[ch]['decision']['actual_feasible'] for ch in thresholds),
                predicted_feasible=all(channels[ch]['decision']['predicted_feasible'] for ch in thresholds))
            rows.append(dict(k1=b['k1'], channels=channels, joint_decision=joint))
        cells.append(dict(currents_a=[low, held, high], interpolation_fraction=fraction, samples=rows,
            channels={channel: dict(
                max_absolute_error_nc=max(row['channels'][channel]['absolute_error_nc'] for row in rows),
                max_relative_error=max((row['channels'][channel]['relative_error'] for row in rows
                                        if row['channels'][channel]['relative_error'] is not None), default=None),
                zero_actual_points=sum(row['channels'][channel]['actual_nc'] == 0 for row in rows))
                for channel in CHANNELS}))
    decisions = [row['joint_decision'] for cell in cells for row in cell['samples']]
    comparison = None if not thresholds else dict(
        points=len(decisions), disagreements=sum(d['actual_feasible'] != d['predicted_feasible'] for d in decisions),
        false_feasible=sum(d['predicted_feasible'] and not d['actual_feasible'] for d in decisions),
        false_infeasible=sum(d['actual_feasible'] and not d['predicted_feasible'] for d in decisions))
    return dict(schema='half_multipoint_model_charge_comparison_v1', usage='algorithm_test_only', status='complete',
        variable=variable, grid_currents_a=width_report['grid_currents_a'],
        covered_current_cells=width_report['covered_current_cells'], cells=cells,
        charge_k1_spans=sorted(spans, key=lambda row: row['current_a']),
        thresholds_nc=thresholds, joint_constraint_comparison=comparison,
        scope='Current interpolation at sampled K1 values; no full-domain error bound or prior acceptance',
        limitations=[
            'Charges are model survivor-count proxies, not calibrated real ICT measurements.',
            'No interpolation tolerance or ICT threshold is inferred from the observed errors.',
            'Relative error is undefined at zero actual charge; absolute error and decisions remain reported.',
            'Zero sampled K1 span does not establish global K1 independence.',
            'Agreement at explicit thresholds is not a probability calibration or a machine safety guarantee.'])


def audit_archives(grid_paths, validation_paths, *, variable, thresholds_nc=None):
    paths = [Path(p).resolve() for p in [*grid_paths, *validation_paths]]
    sources = {str(path): digest(path) for path in paths}
    records = [load_record(path) for path in paths]
    grid, validation = records[:len(grid_paths)], records[len(grid_paths):]
    report = compare_charge_interpolation(grid, validation, variable=variable, thresholds_nc=thresholds_nc)
    reference = grid[0]['case']
    pairings = [dict(reference_case=str(reference), case=str(record['case']),
                     comparison=validate_pair([reference, record['case']], variable)) for record in records[1:]]
    for path, expected in sources.items():
        if digest(path) != expected:
            raise ValueError(f'Source scan changed during audit: {path}')
    report.update(source_scans_sha256=sources, source_pairings=pairings,
                  archive_evidence=[r['evidence'] for r in records],
                  implementation_sha256={str(Path(p).resolve()): digest(p) for p in (
                      __file__, Path(__file__).with_name('compare_emit_multipoint_model.py'),
                      Path(__file__).with_name('export_emit_multipoint_model.py'))})
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--grid-scans', type=Path, nargs='+', required=True)
    parser.add_argument('--validation-scans', type=Path, nargs='+', required=True)
    parser.add_argument('--variable', required=True)
    parser.add_argument('--ict1-min-nc', type=float)
    parser.add_argument('--ict2-min-nc', type=float)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists():
        parser.error('Output already exists; choose a new report path')
    thresholds = {channel: value for channel, value in zip(CHANNELS, (args.ict1_min_nc, args.ict2_min_nc))
                  if value is not None}
    report = audit_archives(args.grid_scans, args.validation_scans, variable=args.variable, thresholds_nc=thresholds)
    payload = json.dumps(report, indent=2, sort_keys=True, allow_nan=False)+'\n'
    with args.output.open('x') as stream:
        stream.write(payload)
    print(json.dumps(dict(status='complete', output=str(args.output),
                         covered_current_cells=report['covered_current_cells'])))


if __name__ == '__main__':
    main()
