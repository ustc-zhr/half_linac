#!/usr/bin/env python3
"""Offline scan-range/count/weighting factorial on frozen benchmark posteriors.

No optimizer is continued and no measurement is requested. All six virtual
objectives share observations, GP parameters, posterior paths and search seeds.
Ground truth is accessed only after all continuous searches have completed.
"""
from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
import hashlib
import itertools
import json
import os
from pathlib import Path
import platform
import subprocess
import sys

os.environ.setdefault('OPENBLAS_NUM_THREADS', '1')
os.environ.setdefault('OMP_NUM_THREADS', '1')
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from repo_bootstrap import ensure_repo_import_path
ROOT = ensure_repo_import_path(__file__)
import numpy as np
import scipy
from scipy.stats import qmc, spearmanr
from scripts.audit_emit_multipoint_bax import restore_history, sampled_widths
from scripts.benchmark_emit_multipoint_bax import prepare_output, write_json
from half_linac.src.apps.emit_measure.algorithms.multipoint_bax import ScanObjective
from half_linac.src.apps.emit_measure.algorithms.multipoint_bax.adaptive_scan import adapted_range
from half_linac.src.apps.emit_measure.algorithms.multipoint_bax.benchmark import AnalyticBeam, transport
from half_linac.src.apps.emit_measure.algorithms.multipoint_bax.model import FunctionPath
from half_linac.src.apps.emit_measure.algorithms.multipoint_bax.search import search_minimum
from half_linac.src.apps.emit_measure.algorithms.multipoint_bax.types import seed_for


VARIANTS = tuple(f'{grid}_{fit}' for grid in ('fixed21','fixed10','adaptive10')
                 for fit in ('unweighted','weighted'))


def fit_values(rows, widths_mm, beta_gamma, weighted):
    """Batch physical emittance solves; author's weights are computed in metres.

    Moment units stay mm², as in ScanObjective; the absolute scale of a row
    weight cancels in the solution. Invalid scans remain infinite.
    """
    widths = np.atleast_2d(np.asarray(widths_mm, float))
    n, points = widths.shape
    rows = np.broadcast_to(np.asarray(rows,float),(n,points,2))
    output = np.full(n,np.inf)
    valid = np.all(np.isfinite(widths) & (widths>0),axis=1) & np.all(np.isfinite(rows),axis=(1,2))
    indices = np.flatnonzero(valid)
    if points < 3 or not len(indices):return output
    y, r = widths[indices], rows[indices]
    design = np.stack((r[:,:,0]**2,2*r[:,:,0]*r[:,:,1],r[:,:,1]**2),axis=-1)
    weights = np.ones_like(y)
    if weighted:
        metres = y*1e-3
        weights = 1/metres+1/(2*.015*metres**2)
    matrix = design*weights[:,:,None]
    scales = np.linalg.norm(matrix,axis=1)
    nonsingular = np.all(scales>0,axis=1) & np.all(np.isfinite(scales),axis=1)
    indices,y,weights,matrix,scales = (a[nonsingular] for a in (indices,y,weights,matrix,scales))
    if not len(indices):return output
    stable = np.linalg.cond(matrix/scales[:,None,:]) <= 1e12
    indices,y,weights,matrix,scales = (a[stable] for a in (indices,y,weights,matrix,scales))
    if not len(indices):return output
    inverse = np.linalg.pinv(matrix/scales[:,None,:])/scales[:,:,None]
    moments = np.einsum('nij,nj->ni',inverse,weights*y*y)
    a,b,c = moments.T
    determinant = a*c-b*b
    physical = (a>0)&(c>0)&(determinant>0)&np.isfinite(determinant)
    output[indices[physical]] = beta_gamma*np.sqrt(determinant[physical])
    return output


def shared_widths(paths, coordinates):
    """Evaluate the same functions; batch shared RFF features where available."""
    first = paths[0]
    if isinstance(first,FunctionPath) and all(isinstance(p,FunctionPath) and p.gp is first.gp
            and p.frequencies is first.frequencies and p.phases is first.phases
            and p.coefficient == first.coefficient for p in paths):
        return sampled_widths(paths,coordinates)
    return np.asarray([p(coordinates) for p in paths])


class FactorialObjective:
    """Six diagnostic objectives, not selectable production optimizer backends."""
    def __init__(self, domain):
        self.domain = domain
        self.fixed = {n: ScanObjective(domain,transport,transport_id='analytic-thin-lens-v1',scan_points=n)
                      for n in (21,10)}
        self.beta_gamma = self.fixed[21].beta_gamma

    def values(self, paths, currents):
        currents = np.atleast_2d(currents)
        m,n = len(paths),len(currents)
        per_plane = []
        for plane in self.domain.planes:
            curves = [path[plane] for path in paths]
            values = np.full((m,n,len(VARIANTS)),np.inf)
            for grid_index,points in enumerate((21,10)):
                scan = self.fixed[points]
                coordinates = scan.coordinates(currents)
                widths = shared_widths(curves,coordinates.reshape(-1,self.domain.dimension+1)).reshape(m,n,points)
                for fit_index,weighted in enumerate((False,True)):
                    values[:,:,2*grid_index+fit_index] = fit_values(scan.projections[plane],widths.reshape(-1,points),
                                                                 self.beta_gamma,weighted).reshape(m,n)
                if points==10:coarse = widths
            for i,path in enumerate(curves):
                ranges = [adapted_range(self.fixed[10].scan_coordinates,w)[0] for w in coarse[i]]
                valid = [j for j,r in enumerate(ranges) if len(r)]
                if not valid:continue
                z = np.asarray([ranges[j] for j in valid])
                coordinates = np.concatenate((np.broadcast_to(currents[valid,None,:],(len(valid),10,self.domain.dimension)),
                                               z[:,:,None]),axis=2)
                widths = path(coordinates.reshape(-1,self.domain.dimension+1)).reshape(len(valid),10)
                low,high = self.domain.k1_bounds
                rows = transport((low+(high-low)*z).ravel(),plane).reshape(len(valid),10,2)
                for j,weighted in enumerate((False,True)):
                    values[i,valid,4+j] = fit_values(rows,widths,self.beta_gamma,weighted)
            per_plane.append(values)
        return per_plane[0] if len(per_plane)==1 else np.sqrt(per_plane[0]*per_plane[1])


class FrozenStatistics:
    def __init__(self, objective, paths, minimum_valid_fraction):
        self.objective,self.paths,self.minimum = objective,paths,minimum_valid_fraction
        self.cache = {}

    def __call__(self, currents):
        currents = np.atleast_2d(currents)
        pending = list(dict.fromkeys(tuple(c) for c in currents if tuple(c) not in self.cache))
        if pending:
            values = self.objective.values(self.paths,pending)
            valid = np.isfinite(values)
            fraction = valid.mean(axis=0)
            mean = np.where(valid,values,0).sum(axis=0)/np.maximum(valid.sum(axis=0),1)
            mean[fraction < self.minimum] = np.inf
            for i,key in enumerate(pending):self.cache[key] = (mean[i],fraction[i])
        return tuple(np.asarray([self.cache[tuple(c)][j] for c in currents]) for j in (0,1))


def path_digest(paths):
    digest = hashlib.sha256()
    for path in paths:
        for plane in sorted(path):
            for name in ('frequencies','phases','weights','correction'):
                digest.update(np.ascontiguousarray(getattr(path[plane],name)).tobytes())
    return digest.hexdigest()


def diagnose(path, count, *, samples=32, probe_points=128):
    archived = json.loads(Path(path).read_text())
    available = len(archived['checkpoint']['observations'])
    if count!='final' and int(count)>available:
        return dict(status='unavailable_prefix',available=available,count=count)
    row,core = restore_history(path,None if count=='final' else int(count))
    config = core.config
    if config.ict1 is not None or config.model_mode != 'ordinary':
        raise ValueError('This factorial is defined for unconstrained ordinary-GP histories')
    if config.max_relative_emittance_error is not None or config.virtual_scan_points!=21:
        raise ValueError('Factorial requires the unscreened 21-point benchmark baseline')
    if core.domain.current_low!=(0.,)*core.domain.dimension or core.domain.current_high!=(1.,)*core.domain.dimension:
        raise ValueError('This diagnostic only supports normalized analytic benchmark currents')
    draws_seed = seed_for(row['seed'],'scan-factorial-paths',len(core.observations))
    paths = core._paths(draws_seed,samples)
    before = core.to_checkpoint()
    digest = path_digest(paths)
    objective = FactorialObjective(core.domain)
    statistics = FrozenStatistics(objective,paths,config.minimum_valid_fraction)
    probe_seed = seed_for(row['seed'],'scan-factorial-probes',len(core.observations))
    probes = qmc.Sobol(core.domain.dimension,scramble=True,seed=probe_seed).random_base2(
        int(np.ceil(np.log2(probe_points))))[:probe_points]
    probes = np.unique(np.vstack((probes,np.array(list(itertools.product((0.,1.),repeat=core.domain.dimension))))),axis=0)
    probe_mean,probe_fraction = statistics(probes)
    search_seed = seed_for(row['seed'],'scan-factorial-search',len(core.observations))
    selected = []
    for j,variant in enumerate(VARIANTS):
        point,value,_ = search_minimum(lambda u:statistics(u)[0][:,j],core.domain.dimension,
            seed=search_seed,points=config.search_points,starts=config.local_starts,iterations=config.local_iterations)
        selected.append((point,value))
    # Only now instantiate the evaluator; no truth coordinates enter search.
    source = AnalyticBeam(row['case'],core.domain.dimension,0.,0)
    truth = row['reference_optimum']*source.emittance_factor(probes)
    optimal_mean,optimal_fraction = statistics(source.optimum)
    variants = {}
    for j,(name,(point,value)) in enumerate(zip(VARIANTS,selected)):
        valid = np.isfinite(probe_mean[:,j])
        rho = (float(spearmanr(probe_mean[valid,j],truth[valid]).statistic)
               if valid.sum()>2 and np.ptp(probe_mean[valid,j])>0 else None)
        variants[name] = dict(recommended_current=None if point is None else point.tolist(),predicted_emittance=value,
            reference_regret=None if point is None else float(source.emittance_factor(point)-1),
            selected_valid_fraction=None if point is None else float(statistics(point)[1][0,j]),
            optimum_predicted_emittance=optimal_mean[0,j],optimum_valid_fraction=optimal_fraction[0,j],
            valid_probe_fraction=float(valid.mean()),probe_rank_correlation=rho,
            median_probe_relative_bias=None if not valid.any() else float(np.median(probe_mean[valid,j]/truth[valid]-1)),
            median_probe_absolute_relative_error=None if not valid.any() else float(np.median(np.abs(probe_mean[valid,j]/truth[valid]-1))))
    assert core.to_checkpoint()==before
    assert path_digest(paths)==digest
    return dict(status='ok',case=row['case'],noise_std_mm=row['noise_std_mm'],seed=row['seed'],count=count,
        accepted_observations=len(core.observations),path_seed=draws_seed,path_sha256=digest,samples=samples,
        gp_parameters={p:g.parameters.tolist() for p,g in core._fit().items()},search_seed=search_seed,
        variants=variants,probe_coordinates=probes.tolist(),probe_truth=truth.tolist(),
        probe_predicted=probe_mean.tolist(),probe_valid_fraction=probe_fraction.tolist(),
        optimizer_state_unchanged=True,measurements_requested=0,
        note='Conditional posterior means with continuous multistart searches; not a new closed-loop optimization.')


def clean(value):
    if isinstance(value,dict):return {k:clean(v) for k,v in value.items()}
    if isinstance(value,(tuple,list)):return [clean(v) for v in value]
    if isinstance(value,(float,np.floating)):return float(value) if np.isfinite(value) else None
    if isinstance(value,np.integer):return int(value)
    return value


def execute(task):
    path,count,samples,probe_points = task
    try:result = diagnose(path,count,samples=samples,probe_points=probe_points)
    except Exception as error:result = dict(status='exception',error=f'{type(error).__name__}: {error}',count=count)
    return clean(dict(result,archive=os.path.relpath(Path(path).resolve(),ROOT)))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--archive',type=Path,required=True)
    parser.add_argument('--counts',nargs='+',default=['40','final'])
    parser.add_argument('--samples',type=int,default=32)
    parser.add_argument('--probe-points',type=int,default=128)
    parser.add_argument('--jobs',type=int,default=6)
    parser.add_argument('--resume',action='store_true')
    parser.add_argument('--output-dir',type=Path,required=True)
    args = parser.parse_args()
    if (args.samples<4 or args.probe_points<4 or args.jobs<1 or len(set(args.counts))!=len(args.counts)
            or any(c!='final' and (not c.isdigit() or int(c)<10) for c in args.counts)):
        parser.error('counts must be unique final/integers >=10; samples/probes >=4 and jobs >=1')
    inputs = sorted(args.archive.glob('*_bax.json'))
    if not inputs:parser.error('No benchmark result files found')
    sources = [Path(__file__),ROOT/'scripts/audit_emit_multipoint_bax.py',ROOT/'scripts/benchmark_emit_multipoint_bax.py',
               *sorted((ROOT/'src/apps/emit_measure/algorithms/multipoint_bax').glob('*.py')),ROOT/'src/shared/beam_matrix.py']
    metadata = dict(archive=str(args.archive.resolve()),counts=args.counts,samples=args.samples,probe_points=args.probe_points,
        jobs=args.jobs,python=platform.python_version(),numpy=np.__version__,scipy=scipy.__version__,
        git_commit=subprocess.check_output(['git','rev-parse','HEAD'],cwd=ROOT,text=True).strip(),
        input_sha256={p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in inputs},
        source_sha256={str(p.relative_to(ROOT)):hashlib.sha256(p.read_bytes()).hexdigest() for p in sources},
        note='No measurements; no GP/kernel fitting between variants; prefix histories refit without future observations.')
    prepare_output(args.output_dir,metadata,sources,resume=args.resume)
    tasks = [(p,c,args.samples,args.probe_points) for p in inputs for c in args.counts]
    results,pending = [],[]
    for task in tasks:
        name = f'{task[0].stem}_{task[1]}.json'
        saved = args.output_dir/name
        if saved.exists():results.append(json.loads(saved.read_text()))
        else:pending.append((task,name))
    with ProcessPoolExecutor(args.jobs) as executor:
        futures = {executor.submit(execute,task):name for task,name in pending}
        for future in as_completed(futures):
            result = future.result();results.append(result)
            write_json(args.output_dir/futures[future],result)
            print(f'{len(results)}/{len(tasks)} {futures[future]}: {result["status"]}',flush=True)
    results.sort(key=lambda r:(r['archive'],str(r['count'])))
    write_json(args.output_dir/'results.json',results)
    return int(any(r['status']=='exception' for r in results))


if __name__=='__main__':raise SystemExit(main())
