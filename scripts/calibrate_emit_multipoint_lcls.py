#!/usr/bin/env python3
"""Capture independent noisy public-model repeats and freeze a scalar noise estimate."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import sys

os.environ.setdefault('OPENBLAS_NUM_THREADS', '1')
os.environ.setdefault('OMP_NUM_THREADS', '1')
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from repo_bootstrap import ensure_repo_import_path
ROOT = ensure_repo_import_path(__file__)
from scripts.benchmark_emit_multipoint_bax import prepare_output, write_json
from half_linac.src.apps.emit_measure.algorithms.multipoint_bax.lcls_surrogate import LCLSSurrogate
from half_linac.src.apps.emit_measure.algorithms.multipoint_bax.lcls_noise import capture_noise


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--model-archive', type=Path, required=True)
    parser.add_argument('--conditions-json', type=Path, required=True)
    parser.add_argument('--cases', nargs='+', default=['historical', 'nearest_raw_input'])
    parser.add_argument('--relative-noise', type=float, default=.1)
    parser.add_argument('--absolute-noise-mm', type=float, default=0., help='Absolute Gaussian component; use --relative-noise 0 for constant noise')
    parser.add_argument('--seed', type=int, default=9101)
    parser.add_argument('--groups', type=int, default=8)
    parser.add_argument('--repeats', type=int, default=20)
    parser.add_argument('--output-dir', type=Path, required=True)
    args = parser.parse_args()
    import math
    if (args.seed < 0 or args.groups < 1 or args.repeats < 10
            or any(not math.isfinite(v) or v < 0 for v in (args.relative_noise, args.absolute_noise_mm))
            or args.relative_noise+args.absolute_noise_mm <= 0):
        parser.error('Invalid calibration design or noise law')
    conditions = json.loads(args.conditions_json.read_text())
    if conditions.get('usage') != 'algorithm_test_only':
        parser.error('Only offline model conditions are accepted')
    references = {c['name']: c for c in conditions['reference_cases']}
    if len(set(args.cases)) != len(args.cases) or not set(args.cases) <= references.keys():
        parser.error('Unknown or duplicate reference cases')
    models = {case: LCLSSurrogate(args.model_archive, references[case]['reference_simulation']) for case in args.cases}
    sources = [Path(__file__), ROOT/'scripts/benchmark_emit_multipoint_bax.py',
        *sorted((ROOT/'src/apps/emit_measure/algorithms/multipoint_bax').glob('*.py'))]
    metadata = dict(usage='algorithm_test_only', seed=args.seed, groups=args.groups, repeats=args.repeats,
        relative_noise=args.relative_noise, absolute_noise_mm=args.absolute_noise_mm,
        models={case: m.provenance for case, m in models.items()},
        conditions_sha256=hashlib.sha256(args.conditions_json.read_bytes()).hexdigest(),
        source_sha256={str(p.relative_to(ROOT)): hashlib.sha256(p.read_bytes()).hexdigest() for p in sources},
        estimator='Maximum group/plane sample SD of measured repeats; same scalar convention as the machine repeat-window tool, without fabricating camera frames.',
        cost='All repetitions count; common calibration is shared across later runs and must be reported separately from optimization cost.')
    prepare_output(args.output_dir, metadata, sources)
    cases = {}
    for case, model in models.items():
        cases[case] = capture_noise(model, relative_noise=args.relative_noise, seed=args.seed,
            groups=args.groups, repeats=args.repeats, absolute_noise_mm=args.absolute_noise_mm)
        write_json(args.output_dir/f'{case}.json', cases[case])
        print(case, cases[case]['status'], cases[case].get('report', {}).get('noise_std_mm'), flush=True)
    write_json(args.output_dir/'calibrations.json', dict(usage='algorithm_test_only', cases=cases,
        total_measurements=sum(c['measurements'] for c in cases.values())))
    return int(any(c['status'] != 'complete' for c in cases.values()))


if __name__ == '__main__':
    raise SystemExit(main())
