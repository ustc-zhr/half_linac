#!/usr/bin/env python3
"""Frozen-history bias interventions on the offline analytic BAX benchmark.

Truth is evaluator-only: it never enters a continuing optimizer or a checkpoint.
The noiseless-data intervention keeps coordinates, GP scale, mean and kernel fixed.
"""
from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
import copy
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
import numpy as np
from scipy.linalg import cho_solve
from scripts.audit_emit_multipoint_bax import restore_history
from half_linac.src.apps.emit_measure.algorithms.multipoint_bax.benchmark import AnalyticBeam
from half_linac.src.apps.emit_measure.algorithms.multipoint_bax.model import GaussianProcess
from half_linac.src.apps.emit_measure.algorithms.multipoint_bax.search import search_minimum
from half_linac.src.apps.emit_measure.algorithms.multipoint_bax.types import seed_for


def likelihood(gp):
    return float(.5*gp.y@gp.alpha+np.log(np.diag(gp.factor[0])).sum()+len(gp.y)*.5*np.log(2*np.pi))


def assess(gp, objective, source):
    z = np.linspace(0, 1, 101)
    section = np.tile(source.optimum, (len(z), 1)); section[:, 2] = z
    function = lambda u: objective.evaluate({'x':lambda x:gp.predict(x)[0]},u)
    values = function(section)
    point, value, _ = search_minimum(function, 3, seed=71, points=256, starts=6, iterations=60)
    truth = None if point is None else float(source.emittance_factor(point)-1)
    points = np.array([source.optimum, [*source.optimum[:2], 1.]])
    widths = gp.predict(objective.coordinates(points).reshape(-1,4))[0].reshape(2,-1)
    emittances = objective.from_widths({'x':widths})
    return dict(section_best_z=None if not np.any(np.isfinite(values)) else float(z[np.argmin(values)]),
                section_emittances=[None if not np.isfinite(v) else float(v) for v in values],
                mean_optimum=None if point is None else point.tolist(), reference_regret=truth,
                truth_and_boundary_emittances=[None if not np.isfinite(v) else float(v) for v in emittances],
                kernel_lengthscales=gp.lengths.tolist(), nll=likelihood(gp))


def task(item):
    path, count, refit = item
    row, core = restore_history(path, count)
    gp = core._fit()['x']
    source = AnalyticBeam(row['case'],3,row['noise_std_mm'],0)
    noise_free = np.array([source.widths(o.current_a,o.k1,('x',))['x'][0] for o in core.observations])
    counterfactual = copy.copy(gp)
    counterfactual.y = (noise_free-gp.offset)/gp.scale
    counterfactual.alpha = cho_solve(gp.factor,counterfactual.y)
    result = dict(archive=os.path.relpath(Path(path).resolve(),ROOT), count=count, seed=row['seed'],
                  factual=assess(gp,core.objective,source), noiseless_fixed_kernel=assess(counterfactual,core.objective,source),
                  noise_realization=(gp.offset+gp.scale*gp.y-noise_free).tolist(),
                  coordinates=gp.x.tolist(), parameters=gp.parameters.tolist())
    if refit:
        stronger = GaussianProcess(gp.x,gp.offset+gp.scale*gp.y,gp.noise*gp.scale,
                                   seed=seed_for(core.config.seed,'gp',len(gp.x),'x'),restarts=8,iterations=300)
        result['refit'] = assess(stronger,core.objective,source)
        result['refit_parameters'] = stronger.parameters.tolist()
    return result


def plot_trace(rows, output):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    seeds = sorted({r['seed'] for r in rows})
    fig,axes = plt.subplots(len(seeds),1,figsize=(8,2.8*len(seeds)),squeeze=False,layout='constrained')
    archives = sorted({r['archive'].rsplit('/',1)[0] for r in rows})
    for seed, ax in zip(seeds,axes[:,0]):
        for archive in archives:
            subset = sorted([r for r in rows if r['seed']==seed and r['archive'].rsplit('/',1)[0]==archive],key=lambda r:r['count'])
            name = archive.rsplit('/',1)[-1]
            ax.plot([r['count'] for r in subset],[r['factual']['section_best_z'] for r in subset],'.-',label=name)
            ax.plot([r['count'] for r in subset],[r['noiseless_fixed_kernel']['section_best_z'] for r in subset],
                    '--',alpha=.65,label=name+' / noiseless, fixed kernel')
        ax.axhline(.783,color='black',linewidth=1,label='Analytic optimum (evaluation only)')
        ax.set_title(f'Seed {seed}: minimizer of GP mean scan at true I1/I2')
        ax.set_xlabel('Accepted width observations');ax.set_ylabel('Normalized I3');ax.set_ylim(0,1.05)
        ax.grid(alpha=.2)
    axes[0,0].legend(fontsize=7)
    fig.savefig(output/'posterior_bias_trace.png',dpi=160);plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--archives',type=Path,nargs='+',required=True)
    parser.add_argument('--seeds',type=int,nargs='+',default=[0,4,10,13])
    parser.add_argument('--counts',type=int,nargs='+',default=[10,20,40,60,80,100,120,140,160,179])
    parser.add_argument('--refit',action='store_true')
    parser.add_argument('--jobs',type=int,default=8)
    parser.add_argument('--output-dir',type=Path,required=True)
    args = parser.parse_args()
    paths = [d/f'multimodal_0.01_{s}_bax.json' for d in args.archives for s in args.seeds]
    if args.jobs<1 or min(args.counts)<10 or max(args.counts)>179:parser.error('jobs >= 1 and counts in [10,179] required')
    args.output_dir.mkdir(parents=True,exist_ok=False)
    sources = [Path(__file__),ROOT/'scripts/audit_emit_multipoint_bax.py',
               *sorted((ROOT/'src/apps/emit_measure/algorithms/multipoint_bax').glob('*.py'))]
    (args.output_dir/'metadata.json').write_text(json.dumps(dict(
        arguments={k:str(v) if isinstance(v,Path) else [str(x) for x in v] if k=='archives' else v for k,v in vars(args).items()},
        source_sha256={str(p.relative_to(ROOT)):hashlib.sha256(p.read_bytes()).hexdigest() for p in sources},
        input_sha256={str(p):hashlib.sha256(p.read_bytes()).hexdigest() for p in paths}),indent=2)+'\n')
    tasks = [(p,c,args.refit) for p in paths for c in args.counts]
    rows = []
    with ProcessPoolExecutor(args.jobs) as executor:
        futures = {executor.submit(task,item):i for i,item in enumerate(tasks)}
        for future in as_completed(futures):
            row = future.result(); rows.append(row)
            (args.output_dir/f'{futures[future]:04d}.json').write_text(json.dumps(row,indent=2,allow_nan=False)+'\n')
            if len(rows)%10==0 or len(rows)==len(tasks):print(f'{len(rows)}/{len(tasks)}',flush=True)
    (args.output_dir/'results.json').write_text(json.dumps(rows,indent=2,allow_nan=False)+'\n')
    plot_trace(rows,args.output_dir)


if __name__ == '__main__':main()
