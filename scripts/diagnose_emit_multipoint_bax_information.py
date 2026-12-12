#!/usr/bin/env python3
"""Paired output-information audits: exact toy channels and frozen beam histories."""
from __future__ import annotations
import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import asdict, replace
import hashlib
import itertools
import json
import os
from pathlib import Path
import sys
import time

os.environ.setdefault('OPENBLAS_NUM_THREADS', '1')
os.environ.setdefault('OMP_NUM_THREADS', '1')
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from repo_bootstrap import ensure_repo_import_path
ROOT = ensure_repo_import_path(__file__)
import numpy as np
from scipy.integrate import quad
from scipy.linalg import cho_solve
from scipy.special import ndtr, xlogy
from scipy.stats import qmc, spearmanr
from scripts.audit_emit_multipoint_bax import restore_history
from half_linac.src.apps.emit_measure.algorithms.multipoint_bax.acquisition import OutputInformation
from half_linac.src.apps.emit_measure.algorithms.multipoint_bax.information_mixture import mixture_information
from half_linac.src.apps.emit_measure.algorithms.multipoint_bax.model import GaussianProcess
from half_linac.src.apps.emit_measure.algorithms.multipoint_bax.types import seed_for


def sign_information(correlation):
    """Exact quadrature for I(sign(Z);Y), jointly standard-normal Z and Y."""
    correlation = abs(correlation)
    def integrand(y):
        p = ndtr(correlation*y/np.sqrt(1-correlation**2))
        entropy = -xlogy(p, p)-xlogy(1-p, 1-p)
        return entropy*np.exp(-y*y/2)/np.sqrt(2*np.pi)
    return float(np.log(2)-quad(integrand, -12, 12, epsabs=1e-12)[0])


class TabulatedPath:
    def __init__(self, coordinates, values):
        self.coordinates, self.values = coordinates, values
    def __call__(self, points):
        distances = np.linalg.norm(np.asarray(points)[:, None, :]-self.coordinates[None, :, :], axis=-1)
        indices = np.argmin(distances, axis=1)
        if np.max(np.min(distances, axis=1)) > 1e-12:
            raise ValueError('Toy path queried outside its exact joint draw')
        return self.values[indices]


def analytic_task(task):
    samples, seed, support_kind = task
    gp = GaussianProcess([[0.], [1.]], [0., 0.], [.1, .1], parameters=np.log([10., .02]))
    coordinates = np.array([[.2], [.5], [.8]])
    mean, covariance = gp.predict(coordinates, full_cov=True)
    noise = .3
    values = np.random.default_rng(seed).multivariate_normal(mean, covariance, samples)
    outputs = [np.array([float(v[0] > v[1])]) for v in values]
    paths = [{'x': TabulatedPath(coordinates, v)} for v in values]
    support = {'full':coordinates[:2], 'compressed':coordinates[:1], 'with_nuisance':coordinates}[support_kind]
    information = OutputInformation({'x':gp}, paths, outputs, [support]*samples,
                                    neighbors=1, noise_std_mm=noise)
    scores = information.scores(coordinates, include_mixture=True)
    _, means, variances = information.predictive_components(coordinates)
    for order in (32, 64):
        scores[f'mixture_order_{order}'] = mixture_information(means, variances, information.neighborhoods, order=order)
    difference = np.array([-1., 1., 0.])
    variance = difference@covariance@difference
    correlations = difference@covariance/np.sqrt(variance*(np.diag(covariance)+noise**2))
    exact = [sign_information(rho) for rho in correlations]
    return dict(samples=samples, seed=seed, support=support_kind, scores={k:v.tolist() for k,v in scores.items()}, exact=exact)


def feature_covariance_error(gp, queries, features, seed):
    """Exact covariance of the finite-feature sampling law: no MC weights needed."""
    path = gp.sample_paths(1, features, seed)[0]
    projection = cho_solve(gp.factor, gp.kernel(gp.x, queries)).T
    train = path.coefficient*np.cos(gp.x@path.frequencies+path.phases)
    test = path.coefficient*np.cos(queries@path.frequencies+path.phases)
    basis = test-projection@train
    approximate = gp.scale**2*(basis@basis.T+(projection*gp.noise**2)@projection.T)
    exact = gp.predict(queries, full_cov=True)[1]
    return float(np.linalg.norm(approximate-exact)/max(np.linalg.norm(exact), 1e-30))


def history_task(task):
    path, count, variant, replicate = task
    _, core = restore_history(path, count)
    config = core.config
    choices = dict(baseline=config, features=replace(config, features=2048),
                   samples=replace(config, posterior_samples=64, output_neighbors=16),
                   neighbors_small=replace(config, output_neighbors=2),
                   neighbors_large=replace(config, output_neighbors=8),
                   support=replace(config, path_support=128),
                   combined=replace(config, features=1024, posterior_samples=64, output_neighbors=16, path_support=96))
    core.config = choices[variant]
    seed = seed_for(replicate, 'information-audit')
    queries = qmc.Sobol(core.domain.dimension+1, scramble=True, seed=17).random_base2(6)
    information, outputs = core._information(seed, 1)
    start = time.perf_counter()
    scores = information.scores(queries, include_mixture=True)
    evaluation_seconds = time.perf_counter()-start
    _, means, variances = information.predictive_components(queries)
    scores['mixture_order_32'] = mixture_information(means, variances, information.neighborhoods, order=32)
    return dict(archive=Path(path).name, count=count, variant=variant, replicate=replicate,
                config=asdict(core.config), scores={k:v.tolist() for k,v in scores.items()},
                evaluation_seconds=evaluation_seconds,
                predictive_means=means.tolist(), predictive_variances=variances.tolist(),
                outputs=[None if p is None else p.tolist() for p in outputs],
                valid_output_fraction=information.valid_output_fraction,
                feature_covariance_relative_error={p:feature_covariance_error(gp,queries,core.config.features,seed_for(seed,p))
                                                   for p,gp in core._fit().items()},
                neighborhoods=[g.tolist() for g in information.neighborhoods])


def summarize_histories(rows):
    summary = []
    for key in sorted({(r['archive'],r['count'],r['variant']) for r in rows}):
        group = sorted([r for r in rows if (r['archive'],r['count'],r['variant'])==key],key=lambda r:r['replicate'])
        for estimator in ('analytic_marginal','matched_marginal','mixture_marginal'):
            scores = np.array([r['scores'][estimator] for r in group])
            correlations = [float(spearmanr(a,b).statistic) for a,b in itertools.combinations(scores,2)
                            if np.ptp(a)>1e-12 and np.ptp(b)>1e-12]
            residual = np.array([r['scores']['marginal_entropy_gap'] for r in group])
            centered = scores-scores.mean(axis=1,keepdims=True)
            centered_residual = residual-residual.mean(axis=1,keepdims=True)
            summary.append(dict(archive=key[0],count=key[1],variant=key[2],estimator=estimator,
                repeats=len(group),median_repeat_rank_correlation=None if not correlations else float(np.median(correlations)),
                flat_repeats=int(np.sum(np.ptp(scores,axis=1)<=1e-12)),negative_fraction=float(np.mean(scores < -1e-12)),
                mean_score_range=float(np.mean(np.ptp(scores,axis=1))),
                centered_score_rms=float(np.sqrt(np.mean(centered**2))),
                centered_marginal_gap_rms=float(np.sqrt(np.mean(centered_residual**2))),
                max_quadrature_difference=float(np.max(np.abs(np.array([r['scores']['mixture_order_32'] for r in group])
                                                              -np.array([r['scores']['mixture_marginal'] for r in group])))),
                median_feature_covariance_error=float(np.median([r['feature_covariance_relative_error']['x'] for r in group]))))
    return summary


def quadrature_task(path):
    row = json.loads(Path(path).read_text())
    means, variances = np.array(row['predictive_means']), np.array(row['predictive_variances'])
    groups = [np.array(g) for g in row['neighborhoods']]
    scores = {str(order):mixture_information(means, variances, groups, order=order).tolist()
              for order in (16, 32, 64)}
    return dict(source=Path(path).name, archive=row['archive'], count=row['count'], variant=row['variant'],
                replicate=row['replicate'], scores=scores)


def summarize_quadrature(rows):
    summary = []
    for first, last in (('16', '32'), ('32', '64'), ('16', '64')):
        a = np.array([r['scores'][first] for r in rows])
        b = np.array([r['scores'][last] for r in rows])
        correlations = [float(spearmanr(x, y).statistic) for x, y in zip(a, b)
                        if np.ptp(x)>1e-12 and np.ptp(y)>1e-12]
        summary.append(dict(first_order=int(first), last_order=int(last), runs=len(rows),
            max_absolute_difference=float(np.max(np.abs(a-b))), median_absolute_difference=float(np.median(np.abs(a-b))),
            median_rank_correlation=None if not correlations else float(np.median(correlations)),
            minimum_rank_correlation=None if not correlations else min(correlations),
            changed_grid_maxima=int(np.sum(a.argmax(axis=1)!=b.argmax(axis=1)))))
    return summary


def summarize_analytic(rows):
    summary = []
    for support, samples in sorted({(r['support'], r['samples']) for r in rows}):
        group = [r for r in rows if (r['support'], r['samples'])==(support, samples)]
        for estimator in ('analytic_marginal', 'matched_marginal', 'mixture_marginal'):
            scores = np.array([r['scores'][estimator] for r in group])
            summary.append(dict(support=support, samples=samples, estimator=estimator, runs=len(group),
                exact=group[0]['exact'], mean_scores=scores.mean(axis=0).tolist(),
                root_mean_square_error=np.sqrt(np.mean((scores-np.array([r['exact'] for r in group]))**2, axis=0)).tolist(),
                nuisance_maxima=int(np.sum(scores.argmax(axis=1)==2))))
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('mode',choices=['analytic','history','quadrature'])
    parser.add_argument('--archive-dir',type=Path)
    parser.add_argument('--input-dir',type=Path,help='Saved history diagnostics for quadrature-only replay')
    parser.add_argument('--output-dir',type=Path,required=True)
    parser.add_argument('--jobs',type=int,default=8)
    parser.add_argument('--repeats',type=int,default=8)
    args=parser.parse_args()
    if args.jobs<1 or args.repeats<2:parser.error('jobs >= 1 and repeats >= 2 required')
    if args.mode=='history' and args.archive_dir is None:parser.error('history requires --archive-dir')
    if args.mode=='quadrature' and args.input_dir is None:parser.error('quadrature requires --input-dir')
    args.output_dir.mkdir(parents=True,exist_ok=False)
    if args.mode=='analytic':
        function=analytic_task
        tasks=[(n,seed,support) for n in (16,64,256) for seed in range(args.repeats)
               for support in ('full','compressed','with_nuisance')]
    elif args.mode=='history':
        function=history_task
        snapshots=[('interior_0.002_0_bax.json',10),('interior_0.002_0_bax.json',60),
                   ('interior_0.002_0_bax.json',179),('multimodal_0.01_0_bax.json',179)]
        variants=['baseline','features','samples','neighbors_small','neighbors_large','support','combined']
        tasks=[(str(args.archive_dir/name),count,variant,repeat) for name,count in snapshots
               for variant in variants for repeat in range(args.repeats)]
    else:
        function=quadrature_task
        tasks=[str(p) for p in sorted(args.input_dir.glob('[0-9][0-9][0-9][0-9].json'))]
        if not tasks:parser.error('No saved history diagnostics found')
    sources=[Path(__file__),ROOT/'scripts/audit_emit_multipoint_bax.py',
             *sorted((ROOT/'src/apps/emit_measure/algorithms/multipoint_bax').glob('*.py'))]
    (args.output_dir/'metadata.json').write_text(json.dumps(dict(mode=args.mode,repeats=args.repeats,jobs=args.jobs,
        source_sha256={str(p.relative_to(ROOT)):hashlib.sha256(p.read_bytes()).hexdigest() for p in sources},
        archive_sha256={} if args.archive_dir is None else {p.name:hashlib.sha256(p.read_bytes()).hexdigest()
                                                           for p in args.archive_dir.glob('*_bax.json')},
        input_sha256={} if args.mode!='quadrature' else {Path(p).name:hashlib.sha256(Path(p).read_bytes()).hexdigest()
                                                       for p in tasks}),indent=2)+'\n')
    rows=[]
    with ProcessPoolExecutor(args.jobs) as executor:
        futures={executor.submit(function,task):i for i,task in enumerate(tasks)}
        for future in as_completed(futures):
            row=future.result();rows.append(row)
            (args.output_dir/f'{futures[future]:04d}.json').write_text(json.dumps(row,indent=2,allow_nan=False)+'\n')
            if len(rows)%16==0 or len(rows)==len(tasks):print(f'{len(rows)}/{len(tasks)}',flush=True)
    (args.output_dir/'results.json').write_text(json.dumps(rows,indent=2,allow_nan=False)+'\n')
    summarize={'history':summarize_histories, 'analytic':summarize_analytic, 'quadrature':summarize_quadrature}[args.mode]
    (args.output_dir/'summary.json').write_text(json.dumps(summarize(rows),indent=2,allow_nan=False)+'\n')


if __name__=='__main__':main()
