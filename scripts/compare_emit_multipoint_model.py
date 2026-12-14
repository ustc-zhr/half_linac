#!/usr/bin/env python3
"""Finish two existing offline current-pilot runs, scan K1 and report response.

Never starts or restarts IMPACT-T. --wait-seconds waits for the existing adapter
manifests to become terminal; a waiting timeout does not imply the solver exited.
"""
import argparse
import hashlib
import json
import math
from pathlib import Path
import shutil
import subprocess
import sys
import time

import numpy as np


USAGE = 'algorithm_test_only'


def read(path):
    return json.loads(Path(path).read_text())


def save(path, data):
    path = Path(path)
    temporary = path.with_suffix('.tmp')
    temporary.write_text(json.dumps(data, indent=2, sort_keys=True, allow_nan=False)+'\n')
    temporary.replace(path)


def digest(path):
    with Path(path).open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def terminal_inputs(cases):
    """Read only explicit terminal states; a missing/partial manifest remains pending."""
    records = []
    for case in cases:
        try:
            record = read(case/'algorithm_test.json')
        except (FileNotFoundError, json.JSONDecodeError):
            return None
        if record.get('usage') != USAGE or record.get('command') != 'upstream':
            raise ValueError('Expected existing offline upstream algorithm-test runs')
        if record['status'] in ('failed', 'interrupted'):
            raise RuntimeError(f'Upstream {record["status"]}: {case}; no restart or downstream tracking')
        if record['status'] == 'prepared':
            raise ValueError('Prepared inputs have not been tracked; no particle result to compare')
        if record['status'] != 'complete':
            return None
        records.append(record)
    # An identical frozen checkout may be relocated; source content is the identity.
    if any(r['model_code_sha256'] != records[0]['model_code_sha256'] for r in records[1:]):
        raise ValueError('Paired runs require the same model implementation')
    return records


def validate_pair(cases, variable):
    currents = [read(case/'currents.json') for case in cases]
    if set(currents[0]) != set(currents[1]) or variable not in currents[0]:
        raise ValueError('Paired current sets differ')
    changed = [key for key in currents[0] if currents[0][key] != currents[1][key]]
    if changed != [variable]:
        raise ValueError('Only the declared current may change in this pilot')
    manifests = [case/'upstream/inputs.sha256' for case in cases]
    if digest(manifests[0]) != digest(manifests[1]):
        raise ValueError('P0 source manifests differ')
    differing, hashes = [], {}
    for line in manifests[0].read_text().splitlines():
        _, relative = line.split(maxsplit=1)
        name = Path(relative).relative_to('input')
        if len(name.parts) != 1:
            raise ValueError('Unexpected model input path')
        values = [digest(case/'upstream/impact'/name) for case in cases]
        hashes[str(name)] = values
        if values[0] != values[1]:
            differing.append(str(name))
    if differing != ['1T2.T7']:
        raise ValueError(f'Expected only the solenoid field to change, got {differing}')
    metadata = [read(case/'upstream/manifest.json') for case in cases]
    if metadata[0]['numerical_settings'] != metadata[1]['numerical_settings']:
        raise ValueError('Paired numerical settings differ')
    if digest(cases[0]/'upstream/ImpactTexe') != digest(cases[1]/'upstream/ImpactTexe'):
        raise ValueError('Paired IMPACT-T engines differ')
    selection = [digest(case/'upstream/particle-selection.json')
                 if (case/'upstream/particle-selection.json').exists() else None for case in cases]
    if selection[0] != selection[1]:
        raise ValueError('Pilot runs used different input particle subsets')
    if selection[0] is None and metadata[0]['numerical_settings']['sampling'] != 'original':
        raise ValueError('Missing sampled particle identity')
    return dict(variable=variable, currents_a=currents, input_hashes=hashes,
                different_input_files=differing, particle_selection_sha256=selection[0])


def beam_summary(case):
    root = case/'upstream'
    metadata = read(root/'entrance.json')
    data = metadata['data']
    payload = root/data['path']
    if payload.parent != root or digest(payload) != data['sha256']:
        raise ValueError('Particle artifact identity differs')
    with np.load(payload, allow_pickle=False) as arrays:
        q, weights, ids = arrays['coordinates'], arrays['weights'], arrays['particle_ids']
    if (list(q.shape) != data['shape'] or not np.isfinite(q).all()
            or not np.all(weights == weights[0]) or len(ids) != len(set(ids.tolist()))):
        raise ValueError('Invalid equal-weight particle archive')
    handoff = read(root/'handoff.json')
    if len(q) != handoff['selected_particles']:
        raise ValueError('Handoff particle count differs')
    return dict(particles=len(q), charge_nc=abs(metadata['bunch_charge_c'])*1e9,
                input_macroparticles=read(root/'manifest.json')['numerical_settings']['macroparticles'],
                sigma_x_mm=float(q[:, 0].std()*1000), sigma_y_mm=float(q[:, 2].std()*1000),
                reference_momentum_mev_c=metadata['reference']['p_ref_mev_c'],
                payload_sha256=data['sha256'], timing_s=read(root/'timing.json')['wall_s']), ids


def compare_samples(first, second):
    for record in (first, second):
        if record.get('usage') != USAGE or record['status'] != 'complete':
            raise ValueError('Need completed offline sample scans')
    for key in ('quad', 'screen', 'width_method', 'lattice_sha256', 'charge_definition'):
        if first[key] != second[key]:
            raise ValueError(f'Scan conditions differ: {key}')
    if first['source_snapshot']['sha256'] != second['source_snapshot']['sha256']:
        raise ValueError('Scan conditions differ: source_snapshot')
    a, b = first['samples'], second['samples']
    if [r['k1'] for r in a] != [r['k1'] for r in b] or not a:
        raise ValueError('Paired K1 settings differ')
    rows = []
    for x, y in zip(a, b):
        if x['status'] != 'complete' or y['status'] != 'complete':
            raise ValueError('Cannot compare incomplete samples')
        rows.append(dict(k1=x['k1'], nominal_widths_mm=x['widths_mm'], probe_widths_mm=y['widths_mm'],
            delta_widths_mm={p: y['widths_mm'][p]-x['widths_mm'][p] for p in ('x', 'y')},
            nominal_charge_proxies_nc=x['charge_proxies_nc'], probe_charge_proxies_nc=y['charge_proxies_nc']))
    variation = [{key: float(np.ptp([r['charge_proxies_nc'][key] for r in scan]))
                  for key in ('ict1', 'ict2')} for scan in (a, b)]
    return dict(samples=rows, charge_k1_span_nc=variation,
                charge_note='Zero span at these K1 points does not prove global K1 independence.')


def compare_current_interpolation(grid, validation, *, variable, max_relative_error=.005):
    """Check current interpolation using direct samples at identical K1 values.

    Records are loaded with export_emit_multipoint_model.load_record. Actual
    source-input pairing must also be checked by the caller before accepting
    this diagnostic. This never certifies the full two-dimensional prior.
    """
    if (len(grid) < 2 or not validation or not math.isfinite(max_relative_error)
            or not 0 < max_relative_error < 1):
        raise ValueError('Need grid and independent validation currents with a valid tolerance')
    all_records = list(grid)+list(validation)
    reference = grid[0]
    fixed = {k: v for k, v in reference['currents'].items() if k != variable}
    scans = {}
    for record in all_records:
        currents, data = record['currents'], record['data']
        if (variable not in currents or not all(math.isfinite(v) for v in currents.values())
                or {k: v for k, v in currents.items() if k != variable} != fixed):
            raise ValueError('Only the declared current may change')
        if record['evidence']['model_code_sha256'] != reference['evidence']['model_code_sha256']:
            raise ValueError('Current interpolation requires the same model implementation')
        current = currents[variable]
        if current in scans:
            raise ValueError('Grid and validation currents must be distinct and independent')
        rows = sorted(data['samples'], key=lambda r: r['k1'])
        points = [s['k1'] for s in rows]
        if not points or not np.isfinite(points).all() or len(set(points)) != len(points):
            raise ValueError('Distinct finite K1 settings are required')
        if any(set(s['widths_mm']) != {'x', 'y'} or any(not math.isfinite(v) or v <= 0
                for v in s['widths_mm'].values()) for s in rows):
            raise ValueError('Widths must be finite positive X/Y values')
        scans[current] = dict(data, samples=rows)
    reference_scan = scans[reference['currents'][variable]]
    for scan in scans.values():
        compare_samples(reference_scan, scan)
    grid_currents = sorted(r['currents'][variable] for r in grid)
    points = [s['k1'] for s in reference_scan['samples']]
    cells, covered = [], set()
    for record in validation:
        current = record['currents'][variable]
        if (not grid_currents[0] < current < grid_currents[-1]
                or np.any(np.isclose(grid_currents, current, rtol=0, atol=1e-12))):
            raise ValueError('Validation current must be strictly inside a grid cell')
        index = int(np.searchsorted(grid_currents, current)-1)
        covered.add(index)
        low, high = grid_currents[index:index+2]
        fraction = (current-low)/(high-low)
        cell = dict(currents_a=[low, current, high], interpolation_fraction=fraction, planes={})
        for plane in ('x', 'y'):
            values = [np.asarray([s['widths_mm'][plane] for s in scans[c]['samples']]) for c in (low, current, high)]
            predicted = (1-fraction)*values[0]+fraction*values[2]
            errors = np.abs(predicted/values[1]-1)
            worst = int(np.argmax(errors))
            cell['planes'][plane] = dict(max_relative_error=float(errors[worst]),
                rms_relative_error=float(np.sqrt(np.mean(errors**2))), worst_k1=points[worst],
                actual_mm=float(values[1][worst]), predicted_mm=float(predicted[worst]),
                k1=points, actual_widths_mm=values[1].tolist(), predicted_widths_mm=predicted.tolist())
        cells.append(cell)
    if len(covered) != len(grid_currents)-1:
        raise ValueError('Independent validation must cover every current cell')
    return dict(usage=USAGE, status='complete', variable=variable, relative_tolerance=max_relative_error,
                scope='Current interpolation at sampled identical K1 settings; not full prior validation',
                grid_currents_a=grid_currents, covered_current_cells=len(covered), cells=cells,
                passed_at_sampled_points=all(p['max_relative_error'] <= max_relative_error
                                            for cell in cells for p in cell['planes'].values()))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--nominal', type=Path, required=True)
    parser.add_argument('--probe', type=Path, required=True)
    parser.add_argument('--variable', required=True)
    parser.add_argument('--snapshot', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--quad', default='QT02')
    parser.add_argument('--screen', default='PRF07')
    parser.add_argument('--k1', type=float, nargs='+', required=True)
    parser.add_argument('--wait-seconds', type=float, default=0.)
    parser.add_argument('--width-method', choices=('RMS moments', 'Gaussian fit'), default='RMS moments')
    args = parser.parse_args()
    if not math.isfinite(args.wait_seconds) or args.wait_seconds < 0:
        parser.error('Wait must be finite and nonnegative')
    if not all(math.isfinite(k) for k in args.k1) or len(set(args.k1)) != len(args.k1):
        parser.error('K1 settings must be distinct and finite')
    cases = [args.nominal.resolve(), args.probe.resolve()]
    output = args.output.resolve()
    output.mkdir(parents=True, exist_ok=False)
    frozen_snapshot = output/'vm-snapshot.json'
    shutil.copyfile(args.snapshot.resolve(), frozen_snapshot)
    status = dict(usage=USAGE, status='waiting_for_upstream', cases=list(map(str, cases)),
                  started_unix_s=time.time(), adapter_sha256=digest(__file__),
                  snapshot_sha256=digest(frozen_snapshot))
    save(output/'status.json', status)
    try:
        deadline = time.monotonic()+args.wait_seconds
        while (records := terminal_inputs(cases)) is None:
            if time.monotonic() >= deadline:
                status['status'] = 'waiting_timeout'
                status['note'] = 'No solver was stopped or restarted. Recheck its own terminal status.'
                return
            time.sleep(min(10., max(0., deadline-time.monotonic())))
        pairing = validate_pair(cases, args.variable)
        beams = [beam_summary(case) for case in cases]
        save(output/'upstream_comparison.json', dict(usage=USAGE, pairing=pairing,
            beam_summaries=[row[0] for row in beams], common_surviving_particle_ids=len(np.intersect1d(beams[0][1], beams[1][1]))))
        status['status'] = 'tracking_downstream'
        save(output/'status.json', status)
        adapter = Path(__file__).with_name('run_emit_multipoint_model.py')
        scans = []
        for name, case, record in zip(('nominal', 'probe'), cases, records):
            for source, expected in record['model_code_sha256'].items():
                if digest(Path(record['model_repository'])/source) != expected:
                    raise ValueError(f'Model implementation changed since upstream tracking: {source}')
            target = output/name
            command = [sys.executable, '-B', str(adapter), '--model-repo', record['model_repository'],
                '--output', str(target), 'downstream', '--beam', str(case/'upstream/entrance.json'),
                '--handoff', str(case/'upstream/handoff.json'), '--snapshot', str(frozen_snapshot),
                '--quad', args.quad, '--screen', args.screen, '--k1', *map(str, args.k1), '--width-method', args.width_method]
            with (output/(name+'.log')).open('w') as log:
                subprocess.run(command, stdout=log, stderr=subprocess.STDOUT, check=True)
            scans.append(read(target/'samples.json'))
        comparison = compare_samples(*scans)
        comparison.update(usage=USAGE, status='complete', scope='Current-response/cost pilot, not optimizer performance',
                          upstream=[row[0] for row in beams], pairing=pairing,
                          limitations=['This pilot is not a numerical convergence study.',
                                       'This report compares widths; it does not reconstruct emittance.',
                                       'Charge proxies are model survivor counts, not real ICT measurements.'])
        save(output/'comparison.json', comparison)
        status['status'] = 'complete'
        print(json.dumps(dict(status='complete', output=str(output))), flush=True)
    except BaseException as error:
        status.update(status='interrupted' if isinstance(error, KeyboardInterrupt) else 'failed', error=str(error))
        raise
    finally:
        status['updated_unix_s'] = time.time()
        save(output/'status.json', status)


if __name__ == '__main__':
    main()
