#!/usr/bin/env python3
"""Run offline BAX/random/full-scan BO comparisons; never starts IOC or elegant."""
from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import asdict
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import platform
import subprocess
import sys

# Small GP workloads should not create nested BLAS thread pools in each worker.
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("OMP_NUM_THREADS", "1")
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from repo_bootstrap import ensure_repo_import_path
ROOT = ensure_repo_import_path(__file__)
from half_linac.src.apps.emit_measure.algorithms.multipoint_bax import Config
from half_linac.src.apps.emit_measure.algorithms.multipoint_bax.benchmark import run_case


def execute(task):
    try:
        return run_case(**task)
    except Exception as error:
        return {**task,"status":"exception","error":f"{type(error).__name__}: {error}"}


def write_json(path, value):
    temporary = path.with_suffix('.tmp')
    temporary.write_text(json.dumps(value,indent=2,allow_nan=False)+'\n')
    temporary.replace(path)


def result_name(task):
    return f"{task['case']}_{task['noise_std_mm']}_{task['seed']}_{task['method']}.json"


def prepare_output(output, metadata, sources, *, resume=False):
    if resume:
        original = json.loads((output/'metadata.json').read_text())
        # Worker count and an unrelated Git commit may change; numerical inputs,
        # runtime versions and every measured source hash must stay identical.
        ignored = {'jobs','git_commit'}
        if ({k:v for k,v in original.items() if k not in ignored}
                != {k:v for k,v in metadata.items() if k not in ignored}):
            raise ValueError('Resume requires identical experiment settings, source hashes and runtime versions')
        with (output/'resume.jsonl').open('a') as stream:
            stream.write(json.dumps(dict(time=datetime.now(timezone.utc).isoformat(),
                                         jobs=metadata['jobs'],git_commit=metadata['git_commit']))+'\n')
        return
    output.mkdir(parents=True,exist_ok=False)
    for source in sources:
        snapshot = output/'source_snapshot'/source.relative_to(ROOT)
        snapshot.parent.mkdir(parents=True,exist_ok=True)
        snapshot.write_bytes(source.read_bytes())
    write_json(output/'metadata.json',metadata)


def load_completed(output, tasks):
    completed, pending = [], []
    for task in tasks:
        path = output/result_name(task)
        if not path.exists():
            pending.append(task)
            continue
        row = json.loads(path.read_text())
        expected = dict(task['config'],seed=task['seed'],noise_std_mm=task['noise_std_mm'])
        if (any(row.get(k) != task[k] for k in ('case','noise_std_mm','seed','method','target'))
                or row.get('config') != (task['config'] if row.get('status') == 'exception' else expected)):
            raise ValueError(f'Existing result does not match its task: {path.name}')
        completed.append(row)
    return completed, pending


def summarize(results):
    import numpy as np
    groups = []
    for case,noise,method in sorted({(r['case'],r['noise_std_mm'],r['method']) for r in results}):
        rows = [r for r in results if (r['case'],r['noise_std_mm'],r['method']) == (case,noise,method)]
        regret = [r['relative_regret'] for r in rows if r.get('relative_regret') is not None]
        groups.append(dict(case=case,noise_std_mm=noise,method=method,runs=len(rows),
            usable_results=len(regret),verification_successes=sum(r.get('verified_emittance') is not None for r in rows),
            stopped_or_failed=sum(r['status'] != 'budget_exhausted' for r in rows),
            median_relative_regret=None if not regret else float(np.median(regret)),
            regret_quartiles=None if not regret else list(map(float,np.quantile(regret,[.25,.75]))),
            target_hits=sum(r.get('measurements_to_10_percent') is not None for r in rows),
            median_elapsed_seconds=float(np.median([r.get('elapsed_seconds',0) for r in rows]))))
    return groups


def plot(results, output):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    import numpy as np
    cases = sorted({(r['case'],r['noise_std_mm']) for r in results})
    methods = [method for method in ['bax','random','bo'] if any(r['method'] == method for r in results)]
    labels = {'bax':'BAX','random':'Random','bo':'BO'}
    fig,axes = plt.subplots(len(cases),2,figsize=(10,3*len(cases)),squeeze=False,layout='constrained')
    for (case,noise),row_axes in zip(cases,axes):
        for j,method in enumerate(methods):
            rows = [r for r in results if (r['case'],r['noise_std_mm'],r['method']) == (case,noise,method)]
            regret = [r['relative_regret'] for r in rows if r.get('relative_regret') is not None]
            if regret:
                row_axes[0].scatter(np.full(len(regret),j),regret,alpha=.6)
                row_axes[0].plot([j-.2,j+.2],[np.median(regret)]*2,color='black')
            row_axes[1].bar(j,sum(r.get('verified_emittance') is not None for r in rows),label=method)
        row_axes[0].set_ylabel('Final reference regret');row_axes[1].set_ylabel('Valid independent verifications')
        for ax in row_axes:
            ax.set_xticks(range(len(methods)),[labels[m] for m in methods]);ax.set_title(f'{case}; width noise = {noise:g} mm');ax.grid(axis='y',alpha=.2)
    fig.savefig(output/'comparison.png',dpi=150);plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output-dir',type=Path,required=True)
    parser.add_argument('--profile',choices=['full','smoke'],default='full')
    parser.add_argument('--seeds',type=int,default=None)
    parser.add_argument('--seed-start',type=int,default=0,help='First seed in the consecutive experiment range')
    parser.add_argument('--resume',action='store_true',help='Continue an identical interrupted run without replacing saved tasks')
    parser.add_argument('--budget',type=int,default=None)
    parser.add_argument('--jobs',type=int,default=1)
    parser.add_argument('--cases',nargs='+',choices=['interior','boundary','multimodal'],default=['interior','boundary','multimodal'])
    parser.add_argument('--methods',nargs='+',choices=['bax','random','bo'],default=['bax','random','bo'])
    parser.add_argument('--target',choices=['x','y','xy'],default='x')
    parser.add_argument('--noise-levels',type=float,nargs='+',default=[.002,.01])
    parser.add_argument('--config',type=Path,help='Optional JSON object overriding Config fields')
    args = parser.parse_args()
    config = asdict(Config())
    if args.profile == 'smoke':
        config.update(query_budget=40,posterior_samples=4,features=64,search_points=8,local_starts=1,
                      local_iterations=6,virtual_scan_points=5,path_support=8,output_neighbors=2,gp_restarts=1,gp_iterations=30)
    if args.config:config.update(json.loads(args.config.read_text()))
    if args.budget is not None:config['query_budget']=args.budget
    config = asdict(Config(**config))
    seeds = args.seeds if args.seeds is not None else (20 if args.profile=='full' else 2)
    if seeds < 1 or args.jobs < 1 or args.seed_start < 0:parser.error('seeds/jobs must be positive and seed-start nonnegative')
    import math
    if any(not math.isfinite(v) or v<=0 for v in args.noise_levels):parser.error('noise levels must be finite and positive')
    if len(set(args.noise_levels)) != len(args.noise_levels):parser.error('noise levels must be unique')
    tasks = [dict(case=case,noise_std_mm=noise,seed=seed,method=method,config=config,target=args.target)
             for case in args.cases for noise in args.noise_levels
             for seed in range(args.seed_start,args.seed_start+seeds) for method in args.methods]
    source_dir = ROOT/'src/apps/emit_measure/algorithms/multipoint_bax'
    sources = [Path(__file__),*source_dir.glob('*.py'),source_dir.parent/'emittance_bo.py',
               source_dir.parent/'emittance_constrained_bo.py',ROOT/'src/shared/beam_matrix.py']
    import numpy,scipy
    metadata = dict(profile=args.profile,config=config,seeds=seeds,cases=args.cases,methods=args.methods,target=args.target,
        noise_levels=args.noise_levels,jobs=args.jobs,seed_start=args.seed_start,
        python=platform.python_version(),numpy=numpy.__version__,scipy=scipy.__version__,
        source_sha256={str(p.relative_to(ROOT)):hashlib.sha256(p.read_bytes()).hexdigest() for p in sources},
        git_commit=subprocess.check_output(['git','rev-parse','HEAD'],cwd=ROOT,text=True).strip(),
        note='Analytic local benchmark; not original LCLS data. Full-scan verification consumes the query budget.')
    prepare_output(args.output_dir,metadata,sources,resume=args.resume)
    results,pending=load_completed(args.output_dir,tasks)
    if results:print(f'Resuming: {len(results)}/{len(tasks)} saved; {len(pending)} pending',flush=True)
    with ProcessPoolExecutor(max_workers=args.jobs) as executor:
        futures = [executor.submit(execute,task) for task in pending]
        for future in as_completed(futures):
            result=future.result();results.append(result)
            name=result_name(result)
            write_json(args.output_dir/name,result)
            print(f"{len(results)}/{len(tasks)} {name}: {result['status']}",flush=True)
    results.sort(key=lambda r:(r['case'],r['noise_std_mm'],r['seed'],r['method']))
    write_json(args.output_dir/'summary.json',summarize(results))
    plot(results,args.output_dir)
    if any(r['status']=='exception' for r in results):return 1
    return 0


if __name__=='__main__':
    raise SystemExit(main())
