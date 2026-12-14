#!/usr/bin/env python3
"""Offline scan reliability at frozen recommendations, with raw-read accounting.

Compare one scan averaging repeated windows at every point with independent
single-window scans retried until the first valid fit, under the same cap.
No optimizer updates, model-prior export, hardware, or automatic deployment.
"""
from __future__ import annotations

import argparse
from collections import Counter
import hashlib
import json
import os
from pathlib import Path
import platform
import sys

os.environ.setdefault('OPENBLAS_NUM_THREADS', '1')
os.environ.setdefault('OMP_NUM_THREADS', '1')
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from repo_bootstrap import ensure_repo_import_path
ROOT = ensure_repo_import_path(__file__)
import numpy as np
import scipy

from scripts.benchmark_emit_multipoint_bax import prepare_output, write_json
from half_linac.src.apps.emit_measure.algorithms.multipoint_bax import Config, make_scan_objective
from half_linac.src.apps.emit_measure.algorithms.multipoint_bax.lcls_noise import draw_width_noise
from half_linac.src.apps.emit_measure.algorithms.multipoint_bax.lcls_surrogate import LCLSSurrogate
from half_linac.src.apps.emit_measure.algorithms.multipoint_bax.types import seed_for


def run_policy(source, objective, current, *, policy, repeats, budget, seed,
               relative_noise, absolute_noise_mm=0., event=None):
    if source.usage != 'algorithm_test_only' or source.domain != objective.domain:
        raise ValueError('Matching offline source and objective required')
    if policy not in ('average', 'retry') or type(repeats) is not int or repeats < 1:
        raise ValueError('Unknown policy or invalid repeat count')
    if (type(budget) is not int or type(seed) is not int or seed < 0
            or any(not np.isfinite(v) or v < 0 for v in (relative_noise, absolute_noise_mm))):
        raise ValueError('Invalid budget, seed or noise')
    window_count = repeats if policy == 'average' else 1
    maximum = objective.measurement_scan(current).maximum_attempts*window_count
    if budget < maximum:
        raise ValueError('Budget must cover one complete scan')
    rng = np.random.default_rng(seed)
    records, scans = [], []
    while budget-len(records) >= maximum:
        plan = objective.measurement_scan(current)
        groups = []
        while (request := plan.next_request()) is not None:
            samples, identifiers = [], []
            error = None
            for repeat in range(window_count):
                truth = source.widths(np.asarray(request.coordinate)[None, :])[0].astype(float)
                if truth.shape != (len(source.domain.planes),):
                    raise ValueError('Source width shape differs from target')
                measured = truth+draw_width_noise(rng, truth, relative_noise, absolute_noise_mm)
                valid = bool(np.all(np.isfinite(truth) & (truth > 0) & np.isfinite(measured) & (measured > 0)))
                clean = lambda values: {p: float(v) if np.isfinite(v) else None for p,v in zip(source.domain.planes, values)}
                row = dict(measurement_id=str(len(records)), scan_index=len(scans), point_index=request.index,
                    stage=request.stage, plane=request.plane, repeat=repeat,
                    coordinate=list(request.coordinate), widths_mm=clean(measured), valid=valid,
                    evaluator_noiseless_widths_mm=clean(truth))
                records.append(row)
                identifiers.append(row['measurement_id'])
                if event is not None:
                    event(dict(kind='measurement', **row))
                if not valid:
                    error = 'invalid measured width'
                    break  # Do not discard, replace or average away invalid windows.
                samples.append(measured)
            widths = None if error else dict(zip(source.domain.planes, map(float, np.mean(samples, axis=0))))
            plan.observe(request, widths, error=error)
            groups.append(dict(measurement_ids=identifiers, widths_mm=widths, error=error))
        scan = dict(index=len(scans), groups=groups, **plan.summary(), checkpoint=plan.to_checkpoint())
        scans.append(scan)
        if event is not None:
            event(dict(kind='scan_finished', index=scan['index'], status=scan['status'],
                       measurements=len(records)))
        if scan['status'] == 'complete' or policy == 'average':
            break
    assert len(records) <= budget
    # Retry selects the first valid scan, never the lowest fitted emittance.
    success = scans[-1]['status'] == 'complete'
    return dict(usage='algorithm_test_only', policy=policy, repeats=repeats, budget=budget, seed=seed,
        relative_noise=relative_noise, absolute_noise_mm=absolute_noise_mm, current=list(current),
        status='complete' if success else 'verification_failed', measurements=len(records),
        unused_budget=budget-len(records), scans=scans, records=records,
        emittance_mm_mrad=scans[-1]['emittance_mm_mrad'] if success else None)


def load_case(path):
    path = path.resolve()
    result = json.loads(path.read_text())
    metadata = json.loads((path.parent/'metadata.json').read_text())
    if (result.get('usage') != 'algorithm_test_only' or metadata.get('usage') != 'algorithm_test_only'
            or result.get('method') != 'bax' or result.get('recommendation') is None
            or not isinstance(result.get('checkpoint'), dict)):
        raise ValueError('A completed offline BAX result with a frozen recommendation is required')
    tasks = [task for task in metadata['tasks'] if Path(task['output']).resolve() == path]
    if len(tasks) != 1:
        raise ValueError('Result is not uniquely bound to its archived task')
    task = tasks[0]
    if (result['relative_noise'] != task['relative_noise']
            or result.get('absolute_noise_mm', 0.) != task.get('absolute_noise_mm', 0.)):
        raise ValueError('Noise differs from frozen task')
    source = LCLSSurrogate(task['archive'], task['reference']['reference_simulation'])
    if json.loads(json.dumps(source.provenance)) != result['source']:
        raise ValueError('Source differs from frozen result')
    objective = make_scan_objective(source.domain, source.transport,
        transport_id='lcls-e2987abc-historical-thin-lens-v1', config=Config(**result['config']))
    if objective.fingerprint != result['checkpoint']['objective_fingerprint']:
        raise ValueError('Objective differs from frozen result')
    source.domain.physical([*result['recommendation'], .5])
    return source, objective, result


def summarize(results):
    rows = []
    keys = sorted({(r['case'], r['repeats'], r['policy']) for r in results})
    for case, repeats, policy in keys:
        group = [r for r in results if (r['case'],r['repeats'],r['policy']) == (case,repeats,policy)]
        values = [r['emittance_mm_mrad'] for r in group if r['status'] == 'complete']
        rows.append(dict(case=case, repeats=repeats, policy=policy, budget=group[0]['budget'],
            trials=len(group), complete=len(values),
            mean_measurements=float(np.mean([r['measurements'] for r in group])),
            total_measurements=sum(r['measurements'] for r in group),
            valid_fit_median=None if not values else float(np.median(values)),
            scan_statuses=dict(Counter(s['status'] for r in group for s in r['scans'])),
            invalid_measurements=sum(not row['valid'] for r in group for row in r['records'])))
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--results', type=Path, nargs='+', required=True)
    parser.add_argument('--repeats', type=int, nargs='+', default=[1, 3, 5])
    parser.add_argument('--trials', type=int, default=32)
    parser.add_argument('--seed', type=int, default=9821)
    parser.add_argument('--output-dir', type=Path, required=True)
    args = parser.parse_args()
    if (args.trials < 1 or args.seed < 0 or any(r < 1 for r in args.repeats)
            or len(set(args.repeats)) != len(args.repeats)
            or len({p.resolve() for p in args.results}) != len(args.results)):
        parser.error('Positive trials/repeats, nonnegative seed and unique inputs required')
    cases = [load_case(path) for path in args.results]
    sources = [Path(__file__), ROOT/'scripts/benchmark_emit_multipoint_bax.py', ROOT/'src/shared/beam_matrix.py',
               *sorted((ROOT/'src/apps/emit_measure/algorithms/multipoint_bax').glob('*.py'))]
    sha = lambda p: hashlib.sha256(p.read_bytes()).hexdigest()
    metadata = dict(usage='algorithm_test_only', repeats=args.repeats, trials=args.trials, seed=args.seed,
        source_sha256={str(p.relative_to(ROOT)):sha(p) for p in sources},
        inputs=[dict(path=str(p.resolve()), sha256=sha(p),
            metadata_sha256=sha(p.parent/'metadata.json'), recommendation=case[2]['recommendation'],
            source=case[0].provenance) for p,case in zip(args.results,cases)],
        versions=dict(python=platform.python_version(), numpy=np.__version__, scipy=scipy.__version__),
        budget='30*repeats raw width-window reads per trial/arm; invalid and repeated reads count.',
        pairing='Common standard-normal stream per case/trial across policies and repeat counts; adaptive coordinates may differ.',
        aggregation='Arithmetic mean of positive valid widths; any invalid window terminates that scan. Fit weights remain the existing 1.5% convention.',
        limitations=['Frozen recommendations from selected pilot runs; no optimization performance ranking.',
            'Independent Gaussian windows assumed; these are not raw camera frames or real noise calibration.',
            'Retry chooses the first valid scan, which may introduce selection bias; validity is not accuracy.',
            'No GP updates, ICT observations or machine operations.'])
    prepare_output(args.output_dir, metadata, sources)
    results = []
    for case, (source, objective, original) in enumerate(cases):
        for repeats in args.repeats:
            for policy in ('average', 'retry'):
                for trial in range(args.trials):
                    name = f'case{case}_repeat{repeats}_{policy}_{trial}'
                    with (args.output_dir/f'{name}.events.jsonl').open('x') as stream:
                        def event(row):
                            stream.write(json.dumps(row, allow_nan=False)+'\n')
                            stream.flush()
                        try:
                            row = run_policy(source, objective, original['recommendation'], policy=policy,
                                repeats=repeats, budget=30*repeats, seed=seed_for(args.seed, case, trial),
                                relative_noise=original['relative_noise'], absolute_noise_mm=original.get('absolute_noise_mm', 0.), event=event)
                        except Exception as error:
                            event(dict(kind='exception', error=f'{type(error).__name__}: {error}'))
                            raise
                    row.update(case=case, trial=trial)
                    write_json(args.output_dir/f'{name}.json', row)
                    results.append(row)
                print(json.dumps(summarize(results)[-1]), flush=True)
    write_json(args.output_dir/'summary.json', summarize(results))


if __name__ == '__main__':
    main()
