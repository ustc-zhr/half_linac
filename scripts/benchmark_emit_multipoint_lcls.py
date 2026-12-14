#!/usr/bin/env python3
"""Offline public-LCLS BAX/full-scan BO comparison; no hardware or ICT outputs.

Uses a declared local matched-scan protocol, not an exact paper reproduction.
Every measurement attempt is billed, including failed/repeated scan points.
"""
from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import asdict, replace
import hashlib
import json
import os
from pathlib import Path
import platform
import sys
import time
import warnings

os.environ.setdefault('OPENBLAS_NUM_THREADS', '1')
os.environ.setdefault('OMP_NUM_THREADS', '1')
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from repo_bootstrap import ensure_repo_import_path
ROOT = ensure_repo_import_path(__file__)
import numpy as np
import scipy
from scipy.optimize import minimize
from scipy.stats import qmc
import sklearn
from sklearn.exceptions import ConvergenceWarning
from sklearn.gaussian_process import GaussianProcessRegressor
from sklearn.gaussian_process.kernels import ConstantKernel, RBF, WhiteKernel

from scripts.benchmark_emit_multipoint_bax import prepare_output, write_json
from half_linac.src.apps.emit_measure.algorithms.multipoint_bax import (
    Config, MultipointBAX, Observation, make_scan_objective,
)
from half_linac.src.apps.emit_measure.algorithms.multipoint_bax.lcls_surrogate import LCLSSurrogate
from half_linac.src.apps.emit_measure.algorithms.multipoint_bax.lcls_noise import draw_width_noise, validate_calibration
from half_linac.src.apps.emit_measure.algorithms.multipoint_bax.profiles import experiment_config
from half_linac.src.apps.emit_measure.algorithms.multipoint_bax.types import fingerprint, seed_for
from half_linac.src.apps.emit_measure.algorithms.multipoint_bax.recovery import propose_width_recovery


def bo_proposal(scans, seed):
    """RBF/LCB(2): three uniform initial scans; omit invalid fits from GP.

    Sobol points seed continuous acquisition optimization; they are not a fixed
    candidate pool. Failed scans remain in the visited set and in the budget.
    """
    step_seed = seed_for(seed, 'bo-proposal', len(scans))
    valid = [s for s in scans if s['emittance_mm_mrad'] is not None]
    if len(scans) < 3 or len(valid) < 2:
        return np.random.default_rng(step_seed).random(3), {
            'stage': 'initial' if len(scans) < 3 else 'insufficient_valid_scans',
            'gp_training_scans': len(valid)}
    kernel = (ConstantKernel(1., (1e-3, 1e3))*RBF(np.full(3, .25), (.03, 3.))
              + WhiteKernel(1e-4, (1e-8, .2)))
    gp = GaussianProcessRegressor(kernel=kernel, normalize_y=True, alpha=1e-10,
                                  n_restarts_optimizer=1, random_state=step_seed)
    with warnings.catch_warnings():
        warnings.simplefilter('ignore', ConvergenceWarning)
        gp.fit([s['normalized_current'] for s in valid], [s['emittance_mm_mrad'] for s in valid])
    visited = np.array([s['normalized_current'] for s in scans])
    def score(points):
        points = np.atleast_2d(points)
        mean, std = gp.predict(points, return_std=True)
        scores = mean-2*std
        scores[np.min(np.linalg.norm(points[:, None, :]-visited[None, :, :], axis=2), axis=1) < 1e-6] = np.inf
        return scores
    candidates = qmc.Sobol(3, scramble=True, seed=step_seed).random_base2(9)
    order = np.argsort(score(candidates))
    refined = []
    for start in candidates[order[:4]]:
        fit = minimize(lambda x: float(score(x)[0]), start, method='L-BFGS-B',
                       bounds=[(0., 1.)]*3, options={'maxiter': 50})
        if np.all(np.isfinite(fit.x)):
            refined.append(np.clip(fit.x, 0., 1.))
    candidates = np.vstack([candidates, refined]) if refined else candidates
    scores = score(candidates)
    return candidates[int(np.argmin(scores))], dict(stage='acquisition', gp_training_scans=len(valid),
        kernel=str(gp.kernel_), lcb=float(np.min(scores)))


def run_case(source, *, method, seed, budget, config, relative_noise=.1, event=None, calibration=None,
             absolute_noise_mm=0., posterior_recovery='stop', recovery_budget=0):
    if method not in ('bax', 'bo') or any(not np.isfinite(v) or v < 0 for v in (relative_noise, absolute_noise_mm)):
        raise ValueError('Invalid algorithm or relative width noise')
    if source.usage != 'algorithm_test_only' or source.domain.target != 'xy':
        raise ValueError('An offline xy source is required')
    if config.ict1 is not None or config.ict2 is not None or config.model_mode != 'ordinary':
        raise ValueError('This comparison has no charge observations or physics prior')
    if config.scan_backend != 'adaptive_pyemittance' or config.width_noise_mode != 'fixed':
        raise ValueError('Require matched adaptive scans and declared fixed GP likelihood')
    if (posterior_recovery not in ('stop', 'width_variance') or type(recovery_budget) is not int
            or recovery_budget < 0 or (posterior_recovery == 'stop') != (recovery_budget == 0)):
        raise ValueError('Recovery requires an explicit policy and positive attempt budget')
    if posterior_recovery != 'stop' and (method != 'bax' or config.acquisition_validity != 'informative_output'):
        raise ValueError('Recovery is an explicit informative-output BAX experiment')
    noise_origin = dict(kind='explicit_scalar', noise_std_mm=config.noise_std_mm, calibration_measurements=0)
    if calibration is not None:
        sigma = validate_calibration(calibration, source, relative_noise, absolute_noise_mm)
        config = replace(config, noise_std_mm=sigma)
        noise_origin = dict(kind='independent_repeats', noise_std_mm=sigma,
            calibration_fingerprint=fingerprint(calibration), calibration_measurements=calibration['measurements'],
            estimator=calibration['report']['estimator'])
    reserve = 30
    if budget < (120 if method == 'bo' else config.initial_queries+reserve):
        raise ValueError('Budget must cover initialization and independent verification')
    config = replace(config, seed=seed, query_budget=budget-reserve)
    domain = source.domain
    objective = make_scan_objective(domain, source.transport,
        transport_id='lcls-e2987abc-historical-thin-lens-v1', config=config)
    core = MultipointBAX(domain, objective, config) if method == 'bax' else None
    rngs = {phase: np.random.default_rng(seed_for(seed, phase, 'width-noise')) for phase in ('search', 'verification')}
    records, scans, history, selection_history = [], [], [], []
    recovery_used = 0
    started = time.perf_counter()

    def measure(coordinate, phase):
        if len(records) >= budget or (phase == 'search' and len(records) >= budget-reserve):
            raise RuntimeError('Measurement budget exhausted')
        coordinate = np.asarray(coordinate)
        current, k1 = domain.physical(coordinate)
        truth = source.widths(coordinate[None, :])[0].astype(float)
        noise = draw_width_noise(rngs[phase], truth, relative_noise, absolute_noise_mm)
        values = truth+noise
        valid = bool(np.all(np.isfinite(truth) & (truth > 0) & np.isfinite(values) & (values > 0)))
        clean = lambda array: {p: float(v) if np.isfinite(v) else None for p, v in zip(domain.planes, array)}
        row = dict(measurement_id=str(len(records)), phase=phase, normalized_coordinate=coordinate.tolist(),
            control_values=list(current), k1=k1, widths_mm=clean(values), valid=valid,
            evaluator_noiseless_widths_mm=clean(truth), noise_mm=clean(noise))
        records.append(row)
        if event is not None:
            event(dict(kind='measurement', **row))
        return row

    def scan_at(current, phase):
        plan = objective.measurement_scan(current)
        identifiers = []
        while (request := plan.next_request()) is not None:
            row = measure(request.coordinate, phase)
            identifiers.append(row['measurement_id'])
            plan.observe(request, row['widths_mm'], error=None if row['valid'] else 'invalid measured width')
        return dict(normalized_current=list(current), measurement_ids=identifiers,
                    **plan.summary(), scan_checkpoint=plan.to_checkpoint())

    # Evaluator-only noiseless scans. Their outputs never enter GP or selection.
    def evaluate(current):
        if current is None:
            return None
        cache = {}
        def path(points, plane):
            key = points.shape, points.tobytes()
            if key not in cache:
                cache[key] = source.widths(points)
            return cache[key][:, 0 if plane == 'x' else 1]
        paths = {p: (lambda x, p=p: path(x, p)) for p in domain.planes}
        value = objective.evaluate(paths, [current])[0]
        return float(value) if np.isfinite(value) else None

    def history_row(current):
        history.append(dict(measurements=len(records), normalized_current=None if current is None else list(current),
                            evaluator_noiseless_emittance=evaluate(current)))

    recommendation = None
    status = 'search_budget_exhausted'
    if method == 'bax':
        while len(records) < budget-reserve:
            suggestion = core.propose()
            if suggestion.status != 'ready' and posterior_recovery != 'stop':
                stopped = suggestion
                suggestion = propose_width_recovery(core, stopped, used=recovery_used, limit=recovery_budget)
                if event is not None:
                    event(dict(kind='recovery_attempt', stopped_suggestion=asdict(stopped), suggestion=asdict(suggestion)))
                if suggestion.status == 'ready':
                    recovery_used += 1
            if suggestion.status != 'ready':
                status = suggestion.status
                if event is not None:
                    event(dict(kind='selection_stopped', suggestion=asdict(suggestion)))
                break
            selection = dict(measurement_id=str(len(records)), suggestion=asdict(suggestion))
            selection_history.append(selection)
            if event is not None:
                event(dict(kind='selection', **selection))
            coordinate = domain.normalize(suggestion.current_a, suggestion.k1)
            row = measure(coordinate, 'search')
            if row['valid']:
                core.observe(Observation(row['measurement_id'], suggestion.current_a, suggestion.k1, row['widths_mm']))
            else:
                core.record_failure(row['measurement_id'], suggestion.current_a, suggestion.k1, 'invalid measured width')
            if len(records) % 10 == 0:
                predicted = core.recommend()
                current = None if predicted.current_a is None else domain.normalize(predicted.current_a, domain.k1_bounds[0])[:-1]
                history_row(current)
        predicted = core.recommend()
        recommendation = None if predicted.current_a is None else domain.normalize(predicted.current_a, domain.k1_bounds[0])[:-1]
        checkpoint = core.to_checkpoint()
        recommendation_detail = asdict(predicted)
    else:
        # Only begin a scan when its worst-case cost fits; early failures count
        # actual attempts and can leave room for another complete search scan.
        while budget-reserve-len(records) >= reserve:
            current, selection = bo_proposal(scans, seed)
            scanned = scan_at(current, 'search')
            scanned['selection'] = selection
            scans.append(scanned)
            valid = [s for s in scans if s['emittance_mm_mrad'] is not None]
            recommendation = min(valid, key=lambda s: s['emittance_mm_mrad'])['normalized_current'] if valid else None
            history_row(recommendation)
        checkpoint = None
        recommendation_detail = dict(status='no_valid_scan' if recommendation is None else 'best_measured_scan')
    if not history or history[-1]['measurements'] != len(records):
        history_row(recommendation)
    verification = None if recommendation is None else scan_at(recommendation, 'verification')
    search_ids = {r['measurement_id'] for r in records if r['phase'] == 'search'}
    if core is not None:
        assert search_ids == core._ids and core.to_checkpoint() == checkpoint
    else:
        assert search_ids == {i for s in scans for i in s['measurement_ids']}
    return dict(status=status, usage=source.usage, method=method, seed=seed, budget=budget,
        budget_scope='search_and_independent_verification_no_baseline', relative_noise=relative_noise,
        absolute_noise_mm=absolute_noise_mm,
        noise_origin=noise_origin,
        standalone_measurements=len(records)+(noise_origin['calibration_measurements'] if method == 'bax' else 0),
        calibration_cost_note='Calibration is shared when reused; standalone BAX counts it once. BO does not use width-likelihood calibration.',
        config=asdict(config), source=source.provenance, measurements=len(records), unused_budget=budget-len(records),
        verification=verification, recommendation= None if recommendation is None else list(recommendation),
        recommendation_detail=recommendation_detail, evaluator_noiseless_emittance=evaluate(recommendation),
        verified_emittance=None if verification is None else verification['emittance_mm_mrad'],
        history=history, selection_history=selection_history, search_scans=scans, records=records, checkpoint=checkpoint,
        recovery=dict(policy=posterior_recovery, budget=recovery_budget, used=recovery_used,
            cost_scope='Included in search measurements, including invalid attempts; not BAX information gain.'),
        elapsed_seconds=time.perf_counter()-started)


def execute(task):
    path = Path(task['output'])
    with path.with_suffix('.events.jsonl').open('x') as log:
        def event(value):
            log.write(json.dumps(value, allow_nan=False)+'\n')
            log.flush()
        try:
            source = LCLSSurrogate(task['archive'], task['reference']['reference_simulation'])
            result = run_case(source, method=task['method'], seed=task['seed'], budget=task['budget'],
                config=Config(**task['config']), relative_noise=task['relative_noise'], event=event,
                calibration=task.get('calibration'), absolute_noise_mm=task.get('absolute_noise_mm', 0.),
                posterior_recovery=task.get('posterior_recovery', 'stop'), recovery_budget=task.get('recovery_budget', 0))
            result['reference_case'] = task['reference']['name']
        except Exception as error:
            event(dict(kind='exception', error=f'{type(error).__name__}: {error}'))
            raise
    write_json(path, result)
    return dict(file=path.name, status=result['status'], measurements=result['measurements'],
                verified_emittance=result['verified_emittance'], elapsed_seconds=result['elapsed_seconds'])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--model-archive', type=Path, required=True)
    parser.add_argument('--conditions-json', type=Path, required=True)
    parser.add_argument('--cases', nargs='+', default=['historical', 'nearest_raw_input'])
    parser.add_argument('--methods', nargs='+', choices=['bax', 'bo'], default=['bax', 'bo'])
    parser.add_argument('--profile', choices=['smoke', 'full'], default='full')
    parser.add_argument('--acquisition-validity', choices=['legacy_fraction', 'informative_output'], default='legacy_fraction',
                        help='Explicit acquisition-policy experiment; recommendation validity is unchanged')
    parser.add_argument('--posterior-recovery', choices=['stop', 'width_variance'], default='stop',
                        help='Optional non-BAX width-uncertainty queries after two all-failed output samples')
    parser.add_argument('--recovery-budget', type=int, default=0, help='Maximum recovery attempts, included in search budget')
    parser.add_argument('--recommendation-review-samples', type=int, default=0,
                        help='BAX only: independent posterior draws at the selected candidate; 0 disables review')
    parser.add_argument('--recommendation-review-features', type=int, default=0,
                        help='RFF features for recommendation review; 0 reuses the search setting')
    parser.add_argument('--budget', type=int, default=150)
    parser.add_argument('--seeds', type=int, default=1)
    parser.add_argument('--seed-start', type=int, default=8101)
    parser.add_argument('--relative-noise', type=float, default=.1)
    parser.add_argument('--absolute-noise-mm', type=float, default=0., help='Absolute component; set --relative-noise 0 for constant noise')
    noise_options = parser.add_mutually_exclusive_group(required=True)
    noise_options.add_argument('--likelihood-noise-mm', type=float, help='Explicit fixed scalar; not an implicit calibrated default')
    noise_options.add_argument('--noise-calibrations', type=Path, help='Frozen offline repeat calibrations.json')
    parser.add_argument('--jobs', type=int, default=1)
    parser.add_argument('--output-dir', type=Path, required=True)
    args = parser.parse_args()
    if args.seeds < 1 or args.jobs < 1 or args.seed_start < 0 or args.budget < (120 if 'bo' in args.methods else 40):
        parser.error('Invalid seed, jobs or budget')
    if len(set(args.cases)) != len(args.cases) or len(set(args.methods)) != len(args.methods):
        parser.error('Duplicate cases or methods')
    if (args.recommendation_review_samples or args.recommendation_review_features) and args.methods != ['bax']:
        parser.error('Recommendation review requires BAX only')
    try:
        Config(recommendation_review_samples=args.recommendation_review_samples,
               recommendation_review_features=args.recommendation_review_features)
    except ValueError as error:
        parser.error(str(error))
    if (args.recovery_budget < 0 or (args.posterior_recovery == 'stop') != (args.recovery_budget == 0)
            or (args.posterior_recovery != 'stop' and (args.methods != ['bax'] or args.acquisition_validity != 'informative_output'))):
        parser.error('Recovery requires BAX only, informative_output and a positive recovery budget')
    if any(not np.isfinite(v) or v < 0 for v in (args.relative_noise, args.absolute_noise_mm)):
        parser.error('Noise components must be finite and nonnegative')
    conditions = json.loads(args.conditions_json.read_text())
    if conditions.get('usage') != 'algorithm_test_only':
        parser.error('Conditions must be marked algorithm_test_only')
    references = {r['name']: r for r in conditions['reference_cases']}
    if not set(args.cases) <= references.keys():
        parser.error('Unknown reference case')
    calibrations = None
    if args.noise_calibrations is not None:
        calibrations = json.loads(args.noise_calibrations.read_text())
        if calibrations.get('usage') != 'algorithm_test_only' or not set(args.cases) <= calibrations.get('cases', {}).keys():
            parser.error('Offline calibrations must include every requested case')
    base = Config() if args.likelihood_noise_mm is None else Config(noise_std_mm=args.likelihood_noise_mm)
    base = replace(base, acquisition_validity=args.acquisition_validity,
                   recommendation_review_samples=args.recommendation_review_samples,
                   recommendation_review_features=args.recommendation_review_features)
    if args.profile == 'smoke':
        base = replace(base, posterior_samples=8, features=128, search_points=32, local_starts=2,
            local_iterations=15, path_support=16, output_neighbors=2, gp_restarts=1, gp_iterations=40,
            entropy_quadrature_order=8, information_qmc_samples=128)
    config = experiment_config('paper_v5_adapted', base=base)
    tasks = [dict(archive=str(args.model_archive.resolve()), reference=references[case], method=method,
        seed=seed, budget=args.budget, relative_noise=args.relative_noise,
        absolute_noise_mm=args.absolute_noise_mm, config=asdict(config),
        posterior_recovery=args.posterior_recovery, recovery_budget=args.recovery_budget,
        calibration=None if calibrations is None else calibrations['cases'][case],
        output=str((args.output_dir/f'{case}_{seed}_{method}.json').resolve()))
        for case in args.cases for seed in range(args.seed_start, args.seed_start+args.seeds) for method in args.methods]
    # Validate data before creating the output directory; no query or optimizer.
    models = {}
    for case in args.cases:
        model = LCLSSurrogate(args.model_archive, references[case]['reference_simulation'])
        models[case] = model.provenance
        if calibrations is not None:
            validate_calibration(calibrations['cases'][case], model, args.relative_noise, args.absolute_noise_mm)
    sources = [Path(__file__), ROOT/'scripts/benchmark_emit_multipoint_bax.py', ROOT/'src/shared/beam_matrix.py',
               ROOT/'src/apps/emit_measure/configs/multipoint_bax_paper_v5_adapted.json',
               *sorted((ROOT/'src/apps/emit_measure/algorithms/multipoint_bax').glob('*.py'))]
    metadata = dict(usage='algorithm_test_only', profile=args.profile, tasks=tasks, models=models, jobs=args.jobs,
        versions=dict(python=platform.python_version(), numpy=np.__version__, scipy=scipy.__version__, sklearn=sklearn.__version__),
        conditions_sha256=hashlib.sha256(args.conditions_json.read_bytes()).hexdigest(),
        calibration_sha256=None if calibrations is None else hashlib.sha256(args.noise_calibrations.read_bytes()).hexdigest(),
        shared_calibration_measurements=0 if calibrations is None else sum(calibrations['cases'][case]['measurements'] for case in args.cases),
        source_sha256={str(p.relative_to(ROOT)): hashlib.sha256(p.read_bytes()).hexdigest() for p in sources},
        measurement_scan='10 coarse + 10 fine per plane, repeated points billed; common held-out verification',
        noise='Independent Gaussian std = hypot(relative_noise * noiseless width, absolute_noise_mm); fixed BAX likelihood from declaration or independent repeats, not machine calibration.',
        bo='RBF + learned white noise; normalized target, LCB kappa=2; 3 uniform random scans, then continuous acquisition refinement. Invalid scans excluded from training.',
        initialization='Methods use their own random initialization; shared seed does not imply matched locations. Noise streams separate search and verification.',
        evaluator='Noiseless widths and scan values are analysis only, never optimizer inputs; no global optimum or paper speedup claim.',
        limitations=['Historical reference extrapolates QE01; other references have no physical accuracy guarantee.',
            'Exact paper model, full operating condition, Q5 interval and hyperparameters unconfirmed.',
            'Local 30-point matched measurements differ from paper physical scans averaging 18 points.',
            'No ICT outputs, physics prior or machine operations.'])
    prepare_output(args.output_dir, metadata, sources)
    summaries = []
    with ProcessPoolExecutor(args.jobs) as pool:
        futures = {pool.submit(execute, task): task['output'] for task in tasks}
        for future in as_completed(futures):
            row = future.result()
            summaries.append(row)
            print(json.dumps(row), flush=True)
    write_json(args.output_dir/'summary.json', summaries)


if __name__ == '__main__':
    main()
