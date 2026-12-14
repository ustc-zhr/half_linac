#!/usr/bin/env python3
"""Assemble a one-current simulator prior export from completed offline scans.

Grid and held-out current scans stay separate. This checks archive pairing;
build_emit_multipoint_prior.py must still validate the interpolation before use.
No simulator, GUI, or machine connection is started here.
"""
import argparse
import copy
from dataclasses import asdict
import json
import math
from pathlib import Path
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from repo_bootstrap import ensure_repo_import_path
ensure_repo_import_path(__file__)
from half_linac.src.apps.emit_measure.algorithms.multipoint_bax import Domain
from half_linac.src.apps.emit_measure.multipoint_simulation_prior_builder import EXPORT_SCHEMA, UNITS
from scripts.compare_emit_multipoint_model import beam_summary, digest, read, terminal_inputs, validate_pair


def load_record(path):
    path = Path(path).resolve()
    data = read(path)
    manifest = read(path.parent/'algorithm_test.json')
    if (manifest.get('usage') != 'algorithm_test_only' or manifest.get('command') != 'downstream'
            or manifest.get('status') != 'complete'):
        raise ValueError('Only completed offline downstream runs may be exported')
    beam = Path(data['upstream_beam']['path'])
    case = beam.parent.parent
    records = terminal_inputs([case])
    if records is None:
        raise ValueError('Upstream tracking is not complete')
    upstream = records[0]
    # A frozen source snapshot can live at a different path. Content identity,
    # together with the beam/lattice/snapshot checks below, determines pairing.
    if upstream['model_code_sha256'] != manifest['model_code_sha256']:
        raise ValueError('Model implementation changed between upstream and downstream')
    summary, _ = beam_summary(case)
    if (beam.resolve() != (case/'upstream/entrance.json').resolve()
            or digest(beam) != data['upstream_beam']['sha256']
            or summary['payload_sha256'] != data['upstream_beam']['payload_sha256']
            or digest(case/'upstream/handoff.json') != data['handoff_sha256']
            or digest(data['source_snapshot']['path']) != data['source_snapshot']['sha256']):
        raise ValueError('Recorded beam, handoff or snapshot identity changed')
    return dict(data=data, currents=read(case/'currents.json'), case=case,
                evidence=dict(samples_path=str(path), samples_sha256=digest(path),
                              model_code_sha256=manifest['model_code_sha256'], upstream=summary))


def merge_records(records, *, k1_axis=None):
    """Merge actual scan batches at identical currents; never interpolate missing rows.

    Repeated measurements must agree exactly on the exported observables. All
    contributing source hashes remain in the merged evidence, including rows
    excluded by an explicitly selected grid axis.
    """
    if k1_axis is not None:
        k1_axis = np.asarray(k1_axis, dtype=float)
        if (k1_axis.ndim != 1 or len(k1_axis) < 3 or not np.isfinite(k1_axis).all()
                or np.any(np.diff(k1_axis) <= 0)):
            raise ValueError('Selected K1 axis must contain at least three increasing finite points')
    groups = {}
    for record in records:
        key = tuple(sorted(record['currents'].items()))
        groups.setdefault(key, []).append(record)
    merged = []
    for group in groups.values():
        result = copy.deepcopy(group[0])
        reference = result['data']
        by_k1, point_sources = {}, {}
        for record in group:
            data = record['data']
            for key in ('schema', 'usage', 'status', 'quad', 'screen', 'width_method',
                        'lattice_sha256', 'charge_definition', 'handoff_sha256'):
                if data[key] != reference[key]:
                    raise ValueError(f'Cannot merge incompatible scan batches: {key}')
            if (data['source_snapshot']['sha256'] != reference['source_snapshot']['sha256']
                    or any(data['upstream_beam'][key] != reference['upstream_beam'][key]
                           for key in ('sha256', 'payload_sha256'))
                    or record['evidence']['model_code_sha256'] != result['evidence']['model_code_sha256']):
                raise ValueError('Cannot merge different beams, snapshots or model implementations')
            for sample in data['samples']:
                k1 = sample['k1']
                if not math.isfinite(k1) or sample['status'] != 'complete':
                    raise ValueError('Cannot merge incomplete or invalid scan points')
                if k1 in by_k1:
                    for key in ('widths_mm', 'charge_proxies_nc', 'scan_entrance', 'scan_optics'):
                        if sample.get(key) != by_k1[k1].get(key):
                            raise ValueError(f'Conflicting repeated K1={k1}: {key}')
                else:
                    by_k1[k1] = copy.deepcopy(sample)
                point_sources.setdefault(k1, []).append(dict(samples_path=record['evidence']['samples_path'],
                    samples_sha256=record['evidence']['samples_sha256'], directory=sample.get('directory')))
        selected = sorted(by_k1) if k1_axis is None else k1_axis.tolist()
        missing = [k for k in selected if k not in by_k1]
        if missing:
            raise ValueError(f'Selected grid points have not been measured: {missing}')
        result['data']['samples'] = [dict(by_k1[k], source_records=point_sources[k]) for k in selected]
        result['evidence'] = dict(model_code_sha256=result['evidence']['model_code_sha256'],
            upstream=result['evidence']['upstream'],
            source_scans=[{k: v for k, v in r['evidence'].items() if k != 'upstream'} for r in group],
            selected_k1=selected)
        merged.append(result)
    return merged


def assemble_export(grid, validation, *, variable, model_id, energy_mev, max_energy_relative_change=1e-4):
    if not model_id.strip() or not math.isfinite(max_energy_relative_change) or max_energy_relative_change <= 0:
        raise ValueError('Declare a model identity and positive energy tolerance')
    if not math.isfinite(energy_mev) or energy_mev <= 0:
        raise ValueError('Energy must be finite and positive')
    if len(grid) < 2 or not validation:
        raise ValueError('Need at least two grid currents and held-out current scans')
    records = list(grid)+list(validation)
    reference = grid[0]
    fixed = {k: v for k, v in reference['currents'].items() if k != variable}
    identity = reference['data']
    for record in records:
        data, currents = record['data'], record['currents']
        if (variable not in currents or not all(math.isfinite(v) for v in currents.values())
                or {k: v for k, v in currents.items() if k != variable} != fixed):
            raise ValueError('Only the declared tuning current may change')
        if (data.get('schema') != 'half_multipoint_model_samples_v1'
                or data.get('usage') != 'algorithm_test_only' or data.get('status') != 'complete'
                or data.get('width_method') != 'RMS moments'):
            raise ValueError('Expected completed offline RMS model scans')
        for key in ('quad', 'screen', 'lattice_sha256', 'charge_definition', 'width_method'):
            if data[key] != identity[key]:
                raise ValueError(f'Scan definitions differ: {key}')
        if (data['source_snapshot']['sha256'] != identity['source_snapshot']['sha256']
                or record['evidence']['model_code_sha256'] != reference['evidence']['model_code_sha256']):
            raise ValueError('Frozen snapshot or model implementation differs')
        samples = data['samples']
        points = [s['k1'] for s in samples]
        if not points or not np.isfinite(points).all() or len(set(points)) != len(points):
            raise ValueError('Each scan must contain distinct finite K1 settings')
        for sample in samples:
            if sample['status'] != 'complete':
                raise ValueError('Incomplete scan point')
            if set(sample['widths_mm']) != {'x', 'y'} or any(
                    not math.isfinite(v) or v <= 0 for v in sample['widths_mm'].values()):
                raise ValueError('Positive finite X/Y widths are required')
            native = sample['scan_entrance']
            if not math.isfinite(native['energy_mev']) or abs(native['energy_mev']/energy_mev-1) > max_energy_relative_change:
                raise ValueError('Native energy differs from the declared common energy')
            for key in ('native_normalized_mm_mrad', 'native_geometric_mm_mrad'):
                if set(native[key]) != {'x', 'y'} or any(not math.isfinite(v) or v <= 0 for v in native[key].values()):
                    raise ValueError('Invalid native emittance')
                if not np.allclose([native[key][p] for p in ('x', 'y')],
                                   [samples[0]['scan_entrance'][key][p] for p in ('x', 'y')], rtol=1e-9, atol=0):
                    raise ValueError('Native entrance moments changed during a frozen-current scan')
            if any(not math.isclose(native[key], samples[0]['scan_entrance'][key], rel_tol=1e-9, abs_tol=0)
                   for key in ('s_m', 'energy_mev')):
                raise ValueError('Native entrance position/energy changed during a frozen-current scan')
            if set(sample['charge_proxies_nc']) != {'ict1', 'ict2'} or any(
                    not math.isfinite(v) or v < 0 for v in sample['charge_proxies_nc'].values()):
                raise ValueError('Invalid model charge proxy')
    grid = sorted(grid, key=lambda r: r['currents'][variable])
    currents = np.asarray([r['currents'][variable] for r in grid])
    held_currents = [r['currents'][variable] for r in validation]
    if np.any(np.diff(currents) <= 0) or len(set(held_currents)) != len(held_currents) or any(
            np.any(np.isclose(currents, c, rtol=0, atol=1e-12)) for c in held_currents):
        raise ValueError('Grid currents must be distinct; validation currents must be held out')
    k1 = np.asarray(sorted(s['k1'] for s in grid[0]['data']['samples']))
    if len(k1) < 3 or any(sorted(s['k1'] for s in r['data']['samples']) != k1.tolist() for r in grid[1:]):
        raise ValueError('Grid scans require a common K1 axis with at least three points')
    domain = Domain((currents[0],), (currents[-1],), (k1[0], k1[-1]), energy_mev, 'xy')
    widths = {p: [[s['widths_mm'][p] for s in sorted(r['data']['samples'], key=lambda s: s['k1'])]
                  for r in grid] for p in domain.planes}
    held = []
    for record in validation:
        for sample in record['data']['samples']:
            current = [record['currents'][variable]]
            domain.normalize(current, sample['k1'])  # Reject extrapolation before writing an export.
            held.append(dict(current_a=current, k1=sample['k1'], widths_mm=sample['widths_mm']))
    export = dict(schema=EXPORT_SCHEMA, units=UNITS, domain=asdict(domain),
        identity=dict(machine_id='half', variables=[variable], quad=identity['quad'], screen=identity['screen'],
                      model_id=model_id, source='Archived IMPACT-T/ELEGANT offline current scans'),
        simulation=dict(purpose='pre_optimization_simulation', source='Frozen grid and separate held-out currents',
                        usage='algorithm_test_only', fixed_currents_a=fixed,
                        snapshot_sha256=identity['source_snapshot']['sha256'],
                        source_records=[{k: v for k, v in r['evidence'].items() if k != 'upstream'} for r in records]),
        axes_normalized=[((currents-currents[0])/(currents[-1]-currents[0])).tolist(),
                         ((k1-k1[0])/(k1[-1]-k1[0])).tolist()], widths_mm=widths,
        width_definition=dict(method='RMS moments', processing='Population standard deviation of all archived screen particle coordinates, in mm'),
        validation=held)
    diagnostics = dict(usage='algorithm_test_only', scope='Independent evaluator data; never used as GP training observations',
        energy_mev=energy_mev, max_energy_relative_change=max_energy_relative_change,
        cases=[dict(role='prior_grid' if i < len(grid) else 'validation', currents_a=r['currents'],
                    evidence=r['evidence'], samples=[dict(k1=s['k1'], native=s['scan_entrance'],
                                                        charge_proxies_nc=s['charge_proxies_nc']) for s in r['data']['samples']])
               for i, r in enumerate(records)])
    return export, diagnostics


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--grid-scans', type=Path, nargs='+', required=True)
    parser.add_argument('--validation-scans', type=Path, nargs='+', required=True)
    parser.add_argument('--variable', required=True)
    parser.add_argument('--model-id', required=True)
    parser.add_argument('--energy-mev', type=float, required=True)
    parser.add_argument('--k1-axis', type=Path, help='JSON array selecting the measured grid axis across scan batches')
    parser.add_argument('--output', type=Path, required=True, help='New directory; does not create a validated prior')
    args = parser.parse_args()
    if not math.isfinite(args.energy_mev) or args.energy_mev <= 0:
        parser.error('Energy must be finite and positive')
    grid, validation = [load_record(p) for p in args.grid_scans], [load_record(p) for p in args.validation_scans]
    records = grid+validation
    if terminal_inputs([r['case'] for r in records]) is None:
        raise ValueError('Incomplete upstream runs')
    cases = list(dict.fromkeys(r['case'] for r in records))
    pairing = [validate_pair([cases[0], case], args.variable) for case in cases[1:]]
    grid = merge_records(grid, k1_axis=None if args.k1_axis is None else read(args.k1_axis))
    validation = merge_records(validation)
    export, diagnostics = assemble_export(grid, validation, variable=args.variable, model_id=args.model_id, energy_mev=args.energy_mev)
    diagnostics['input_pairing'] = pairing
    args.output.mkdir(parents=True, exist_ok=False)
    for name, value in (('simulation_export.json', export), ('diagnostics.json', diagnostics)):
        (args.output/name).write_text(json.dumps(value, indent=2, sort_keys=True, allow_nan=False)+'\n')
    print(json.dumps(dict(export=str(args.output/'simulation_export.json'), status='exported_not_interpolation_validated')))


if __name__ == '__main__':
    main()
