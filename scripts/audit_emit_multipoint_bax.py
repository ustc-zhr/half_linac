#!/usr/bin/env python3
"""Offline initialization, archived-failure and fixed-history numerical audits."""
from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import asdict, replace
import hashlib
import itertools
import json
import os
from pathlib import Path
import subprocess
import sys

os.environ.setdefault('OPENBLAS_NUM_THREADS', '1')
os.environ.setdefault('OMP_NUM_THREADS', '1')
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from repo_bootstrap import ensure_repo_import_path
ROOT = ensure_repo_import_path(__file__)
import numpy as np
from scipy.stats import qmc, spearmanr
from half_linac.src.apps.emit_measure.algorithms.multipoint_bax import Config, Domain, FrozenTransportPrior, MultipointBAX, Observation, ScanObjective, make_scan_objective
from half_linac.src.apps.emit_measure.algorithms.multipoint_bax.benchmark import AnalyticBeam, transport
from half_linac.src.apps.emit_measure.algorithms.multipoint_bax.types import seed_for


def initial_task(task):
    case, noise, seed, design = task
    config = Config(seed=seed, noise_std_mm=noise, initial_design=design)
    domain = Domain((0.,)*3, (1.,)*3, (-1.5, 1.5), 50.)
    objective = ScanObjective(domain, transport, transport_id='analytic-thin-lens-v1')
    core = MultipointBAX(domain, objective, config)
    source = AnalyticBeam(case, 3, noise, seed_for(seed, 'measurement'))
    for i in range(config.initial_queries):
        suggestion = core.propose()
        current, k1 = suggestion.current_a, suggestion.k1
        core.observe(Observation(str(i), current, k1, source.measure(current, k1, domain.planes)))
    suggestion, recommendation = core.propose(), core.recommend()
    return dict(case=case, noise_std_mm=noise, seed=seed, design=design,
                suggestion=asdict(suggestion), recommendation=asdict(recommendation),
                observations=[asdict(o) for o in core.observations])


def restore_history(path, count=None, config=None):
    row = json.loads(Path(path).read_text())
    checkpoint = row['checkpoint']
    domain = Domain(**checkpoint['domain'])
    objective = make_scan_objective(domain, transport, transport_id='analytic-thin-lens-v1',
                                    config=config or Config(**checkpoint['config']))
    if count is None and config is None:
        return row, MultipointBAX.from_checkpoint(objective, checkpoint)
    cfg = dict(checkpoint['config'])
    cfg.setdefault('initial_design', 'random')
    if checkpoint['implementation'] in ('rbf-width-output-neighborhood-v2', 'rbf-width-output-neighborhood-v3'):
        cfg.setdefault('information_estimator', 'analytic_marginal')
    selected = config or Config(**cfg)
    prior = None
    if selected.model_mode == 'physics_mean':
        prior = FrozenTransportPrior.from_dict(checkpoint['physics_prior'])
        if prior.fingerprint != checkpoint.get('physics_prior_fingerprint'):
            raise ValueError('Physics prior artifact fingerprint mismatch')
    core = MultipointBAX(domain, objective, selected, physics_prior=prior)
    for item in checkpoint['observations'][:count]:
        core.observe(Observation(**item))
    return row, core


def sampled_widths(paths, coordinates):
    """Batch the common RFF basis for diagnostics, matching individual path calls."""
    from half_linac.src.apps.emit_measure.algorithms.multipoint_bax.model import FunctionPath
    if not all(isinstance(p,FunctionPath) for p in paths):
        return np.asarray([p(coordinates) for p in paths])
    first = paths[0]
    weights = np.column_stack([p.weights for p in paths])
    correction = np.column_stack([p.correction for p in paths])
    values = (first.coefficient*np.cos(coordinates@first.frequencies+first.phases)@weights
              +first.gp.kernel(coordinates, first.gp.x)@correction)
    return (first.gp.offset+first.gp.scale*values).T


def physical_fractions(objective, sizes):
    moments = sizes**2@objective.inverses['x'].T
    positive = np.all(np.isfinite(sizes) & (sizes > 0), axis=-1)
    diagonal = (moments[..., 0] > 0) & (moments[..., 2] > 0)
    determinant = moments[..., 0]*moments[..., 2]-moments[..., 1]**2
    valid = positive & diagonal & (determinant > 0)
    return dict(any_valid_fraction=float(valid.any(axis=-1).mean()), curve_valid_fraction=float(valid.mean()),
                nonpositive_width_fraction=float((~positive).mean()),
                nonpositive_diagonal_fraction=float((positive & ~diagonal).mean()),
                nonpositive_determinant_fraction=float((positive & diagonal & (determinant <= 0)).mean()))


def failure_task(path):
    row, core = restore_history(path)
    gp = core._fit()['x']
    objective = core.objective
    currents = np.vstack((np.full((1, 3), .5), qmc.Sobol(3, scramble=True, seed=17).random_base2(7)))
    coordinates = objective.coordinates(currents).reshape(-1, 4)
    mean_physical = float(np.isfinite(objective.from_widths({'x': gp.predict(coordinates)[0].reshape(-1, 21)})).mean())
    variants = []
    for features in (256, 2048):
        sizes = sampled_widths(gp.sample_paths(64, features, 42), coordinates).reshape(64, -1, 21)
        variants.append(dict(features=features, **physical_fractions(objective, sizes)))
    mean, covariance = gp.predict(objective.coordinates(currents[:1])[0], full_cov=True)
    exact = np.random.default_rng(42).multivariate_normal(mean, covariance, size=4096)
    return dict(archive=Path(path).name, observations=len(core.observations),
                k1_normalized_range=[float(gp.x[:, -1].min()), float(gp.x[:, -1].max())],
                lengthscales=gp.lengths.tolist(), mean_curve_valid_fraction=mean_physical,
                exact_center_valid_fraction=float(np.isfinite(objective.from_widths({'x': exact})).mean()), variants=variants)


def precision_configs(base):
    # Keep the output-neighborhood fraction fixed when increasing sample count.
    return dict(baseline=base, features=replace(base, features=1024),
                samples=replace(base, posterior_samples=64, output_neighbors=16),
                support=replace(base, path_support=96),
                search=replace(base, search_points=128, local_starts=4, local_iterations=40),
                combined=replace(base, features=1024, posterior_samples=64, output_neighbors=16,
                                 path_support=96, search_points=128, local_starts=4, local_iterations=40),
                reference=replace(base, features=2048, posterior_samples=128, output_neighbors=32,
                                  path_support=128, search_points=256, local_starts=6, local_iterations=40))


def stability_task(task):
    path, count, variant, replicate = task
    row, original = restore_history(path, count)
    parameters = {plane: gp.parameters for plane, gp in original._fit().items()}
    config = replace(precision_configs(original.config)[variant],
                     seed=seed_for(original.config.seed, 'precision_repeat', replicate))
    _, core = restore_history(path, count, config)
    core._fit(parameters)
    queries = qmc.Sobol(core.domain.dimension+1, scramble=True, seed=17).random_base2(6)
    information, _ = core._information(seed_for(replicate, 'precision'), 1)
    scores = information(queries)
    recommendation = core.recommend()
    # Reference truth is evaluated only after the optimizer returns.
    source = AnalyticBeam(row['case'], core.domain.dimension, row['noise_std_mm'], 0)
    current = recommendation.current_a
    truth = None if current is None else core.objective.reconstruct(source.widths(current, core.objective.k1, core.domain.planes))
    optimum = core.objective.reconstruct(source.widths(source.optimum, core.objective.k1, core.domain.planes))
    return dict(archive=Path(path).name, count=count, variant=variant, replicate=replicate, config=asdict(config),
                scores=scores.tolist(), query_candidates=queries.tolist(),
                best_query=queries[int(np.argmax(scores))].tolist(), valid_output_fraction=information.valid_output_fraction,
                recommendation=asdict(recommendation), reference_regret=None if truth is None else truth/optimum-1)


def summarize_stability(rows):
    summary = []
    for archive, count in sorted({(r['archive'], r['count']) for r in rows}):
        history = [r for r in rows if (r['archive'], r['count']) == (archive, count)]
        reference = np.mean([r['scores'] for r in history if r['variant'] == 'reference'], axis=0)
        for variant in sorted({r['variant'] for r in history}):
            repeats = sorted((r for r in history if r['variant'] == variant), key=lambda r: r['replicate'])
            scores = np.array([r['scores'] for r in repeats])
            mean = scores.mean(axis=0)
            correlations = [float(spearmanr(a, b).statistic) for a, b in itertools.combinations(scores, 2)]
            finite = [v for v in correlations if np.isfinite(v)]
            to_reference = float(spearmanr(mean, reference).statistic)
            regret = [r['reference_regret'] for r in repeats if r['reference_regret'] is not None]
            summary.append(dict(archive=archive, count=count, variant=variant, replicates=len(repeats),
                median_repeat_rank_correlation=None if not finite else float(np.median(finite)),
                rank_correlation_to_reference=None if not np.isfinite(to_reference) else to_reference,
                reference_score_loss=float(reference.max()-reference[np.argmax(mean)]),
                mean_negative_score_fraction=float((scores < 0).mean()),
                recommendation_regret_range=None if not regret else [min(regret), max(regret)],
                valid_output_fraction_range=[min(r['valid_output_fraction'] for r in repeats),
                                             max(r['valid_output_fraction'] for r in repeats)]))
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('mode', choices=['initialization', 'failures', 'stability'])
    parser.add_argument('--archive-dir', type=Path, required=True)
    parser.add_argument('--output-dir', type=Path, required=True)
    parser.add_argument('--jobs', type=int, default=8)
    parser.add_argument('--seeds', type=int, default=40)
    parser.add_argument('--replicates', type=int, default=3)
    args = parser.parse_args()
    if min(args.jobs, args.seeds, args.replicates) < 1:parser.error('Counts must be positive')
    args.output_dir.mkdir(parents=True, exist_ok=False)
    archives = sorted(args.archive_dir.glob('*_bax.json'))
    if args.mode == 'initialization':
        function = initial_task
        tasks = [(case, noise, seed, design) for case in ('interior', 'boundary', 'multimodal')
                 for noise in (.002, .01) for seed in range(args.seeds)
                 for design in ('random', 'stratified', 'paired_scans')]
    elif args.mode == 'failures':
        function = failure_task
        tasks = [str(p) for p in archives if json.loads(p.read_text())['status'] != 'budget_exhausted']
    else:
        function = stability_task
        # Failed initialization, successful early/mid/late history, and a difficult late multimodal case.
        snapshots = [('interior_0.002_12_bax.json', 10), ('boundary_0.01_14_bax.json', 10),
                     ('interior_0.002_0_bax.json', 10), ('interior_0.002_0_bax.json', 60),
                     ('interior_0.002_0_bax.json', 179), ('multimodal_0.01_0_bax.json', 179)]
        tasks = [(str(args.archive_dir/name), count, variant, repeat) for name, count in snapshots
                 for variant in precision_configs(Config()) for repeat in range(args.replicates)]
    sources = [Path(__file__), *sorted((ROOT/'src/apps/emit_measure/algorithms/multipoint_bax').glob('*.py'))]
    metadata = dict(mode=args.mode, jobs=args.jobs, seeds=args.seeds, replicates=args.replicates,
                    git_commit=subprocess.check_output(['git', 'rev-parse', 'HEAD'], text=True).strip(),
                    source_sha256={str(p.relative_to(ROOT)):hashlib.sha256(p.read_bytes()).hexdigest() for p in sources},
                    archive_sha256={p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in archives})
    (args.output_dir/'metadata.json').write_text(json.dumps(metadata, indent=2)+'\n')
    results = []
    with ProcessPoolExecutor(max_workers=args.jobs) as executor:
        futures = {executor.submit(function, task): i for i, task in enumerate(tasks)}
        for future in as_completed(futures):
            result = future.result()
            (args.output_dir/f'{futures[future]:04d}.json').write_text(json.dumps(result, indent=2, allow_nan=False)+'\n')
            results.append(result)
            if len(results) % 12 == 0 or len(results) == len(tasks):print(f'{len(results)}/{len(tasks)}', flush=True)
    (args.output_dir/'results.json').write_text(json.dumps(results, indent=2, allow_nan=False)+'\n')
    if args.mode == 'stability':
        (args.output_dir/'summary.json').write_text(json.dumps(summarize_stability(results), indent=2, allow_nan=False)+'\n')


if __name__ == '__main__':main()
