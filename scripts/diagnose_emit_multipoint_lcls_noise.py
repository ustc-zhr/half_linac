#!/usr/bin/env python3
"""Post-hoc noise/GP diagnosis from independent repeats at archived training points.

Repeated means never replace optimizer observations. This does not define noise
at future queries, run an optimizer, or create a machine calibration artifact.
"""
from __future__ import annotations

import argparse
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
from scipy.stats import qmc
from scripts.benchmark_emit_multipoint_bax import prepare_output, write_json
from half_linac.src.apps.emit_measure.algorithms.multipoint_bax import Config, MultipointBAX, make_scan_objective
from half_linac.src.apps.emit_measure.algorithms.multipoint_bax.lcls_noise import draw_width_noise, estimate_noise
from half_linac.src.apps.emit_measure.algorithms.multipoint_bax.lcls_surrogate import LCLSSurrogate
from half_linac.src.apps.emit_measure.algorithms.multipoint_bax.model import GaussianProcess
from half_linac.src.apps.emit_measure.algorithms.multipoint_bax.types import fingerprint, seed_for


def capture(source, coordinates, *, seed, repeats, relative_noise, absolute_noise_mm=0., event=None):
    if source.usage != 'algorithm_test_only' or source.domain.target != 'xy':
        raise ValueError('Require an offline xy source')
    points=np.asarray(coordinates,dtype=float)
    if (points.ndim!=2 or points.shape[1]!=4 or len(points)==0 or not np.isfinite(points).all()
            or np.any((points<0)|(points>1)) or type(repeats) is not int or repeats<10
            or type(seed) is not int or seed<0
            or any(not np.isfinite(v) or v<0 for v in (relative_noise,absolute_noise_mm))
            or relative_noise+absolute_noise_mm<=0):
        raise ValueError('Invalid coordinates, repeats, seed or noise')
    # Exact duplicates share one independently captured noise estimate.
    points=np.unique(points,axis=0)
    rng=np.random.default_rng(seed)
    groups=[]
    for index,point in enumerate(points):
        rows=[]
        for repeat in range(repeats):
            truth=source.widths(point[None,:])[0].astype(float)
            measured=truth+draw_width_noise(rng,truth,relative_noise,absolute_noise_mm)
            row=dict(measurement_id=f'noise:{index}:{repeat}',widths_mm={
                p:float(value) if np.isfinite(value) else None for p,value in zip(('x','y'),measured)})
            rows.append(row)
            if event is not None:
                event(dict(kind='noise_measurement',coordinate=point.tolist(),**row))
        groups.append(dict(coordinate=point.tolist(),measurements=rows))
    out=dict(usage='algorithm_test_only',source_fingerprint=fingerprint(source.provenance),
        seed=seed,repeats=repeats,relative_noise=relative_noise,absolute_noise_mm=absolute_noise_mm,
        measurements=len(points)*repeats,groups=groups)
    try:
        out.update(status='complete',report=estimate_noise(groups))
    except ValueError as error:
        out.update(status='failed',error=str(error))
    return out


def refit(original, widths, noise, *, seed, frozen_kernel):
    """Keep physical kernel amplitude, not normalized amplitude, when freezing."""
    parameters=None
    if frozen_kernel:
        scale=max(float(np.std(widths)),float(np.median(noise)),1e-8)
        parameters=original.parameters.copy()
        parameters[0]+=np.log(original.scale/scale)
    return GaussianProcess(original.x,widths,noise,seed=seed,restarts=8,iterations=200,parameters=parameters)


def inspect_models(models, objective, controls, truth_widths, width_coordinates, *, config, attempts):
    errors={}
    for index,plane in enumerate(objective.domain.planes):
        mean,variance=models[plane].predict(width_coordinates)
        errors[plane]=dict(rmse_mm=float(np.sqrt(np.mean((mean-truth_widths[:,index])**2))),
            median_latent_std_mm=float(np.median(np.sqrt(variance))),
            grid_latent_95pct_coverage=float(np.mean(np.abs(mean-truth_widths[:,index])<=1.96*np.sqrt(variance))),
            parameters=models[plane].parameters.tolist(),physical_kernel_amplitude_mm=models[plane].scale*models[plane].amplitude)
    seed=seed_for(config.seed,'recommend',attempts)
    arrays={p:gp.sample_paths(config.posterior_samples*2,config.features,seed_for(seed,p)) for p,gp in models.items()}
    values=np.array([objective.evaluate({p:arrays[p][i] for p in models},controls)
        for i in range(config.posterior_samples*2)])
    valid=np.isfinite(values)
    fractions=valid.mean(axis=0)
    gp_mean=objective.evaluate({p:(lambda x,p=p:models[p].predict(x)[0]) for p in models},controls)
    return dict(width_prediction=errors,valid_fractions=fractions.tolist(),
        max_valid_fraction=float(fractions.max()),qualifying_controls=int(np.sum(fractions>=config.minimum_valid_fraction)),
        gp_mean_valid_controls=int(np.isfinite(gp_mean).sum()),path_controls_with_any_valid=int(np.any(valid,axis=0).sum()))


def load(path):
    path=path.resolve()
    result=json.loads(path.read_text())
    metadata=json.loads((path.parent/'metadata.json').read_text())
    if (result.get('usage')!='algorithm_test_only' or result.get('method')!='bax'
            or metadata.get('usage')!='algorithm_test_only' or not result.get('checkpoint')):
        raise ValueError('Require an archived offline BAX result')
    tasks=[t for t in metadata['tasks'] if Path(t['output']).resolve()==path]
    if len(tasks)!=1:
        raise ValueError('Result must match one frozen task')
    task=tasks[0]
    if any(result.get(k,0.)!=task.get(k,0.) for k in ('relative_noise','absolute_noise_mm')):
        raise ValueError('Noise differs from archived task')
    config=Config(**result['config'])
    if config.model_mode!='ordinary' or config.ict1 is not None or config.ict2 is not None or config.width_noise_mode!='fixed':
        raise ValueError('This diagnostic requires an ordinary fixed-noise width GP without charge outputs')
    source=LCLSSurrogate(task['archive'],task['reference']['reference_simulation'])
    if json.loads(json.dumps(source.provenance))!=result['source']:
        raise ValueError('Source differs from archived result')
    objective=make_scan_objective(source.domain,source.transport,transport_id='lcls-e2987abc-historical-thin-lens-v1',config=config)
    core=MultipointBAX.from_checkpoint(objective,result['checkpoint'])
    return source,objective,core,result


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--results',type=Path,nargs='+',required=True)
    parser.add_argument('--repeats',type=int,default=20)
    parser.add_argument('--seed',type=int,default=9831)
    parser.add_argument('--output-dir',type=Path,required=True)
    args=parser.parse_args()
    if args.repeats<10 or args.seed<0 or len({p.resolve() for p in args.results})!=len(args.results):
        parser.error('Require at least ten repeats, a nonnegative seed and unique inputs')
    cases=[load(p) for p in args.results]
    sha=lambda p:hashlib.sha256(p.read_bytes()).hexdigest()
    sources=[Path(__file__),ROOT/'scripts/benchmark_emit_multipoint_bax.py',ROOT/'src/shared/beam_matrix.py',
             *sorted((ROOT/'src/apps/emit_measure/algorithms/multipoint_bax').glob('*.py'))]
    metadata=dict(usage='algorithm_test_only',seed=args.seed,repeats=args.repeats,
        inputs=[dict(path=str(p.resolve()),sha256=sha(p),metadata_sha256=sha(p.parent/'metadata.json')) for p in args.results],
        source_sha256={str(p.relative_to(ROOT)):sha(p) for p in sources},
        versions=dict(python=platform.python_version(),numpy=np.__version__,scipy=scipy.__version__),
        protocol=dict(grid_seed=9811,grid_points=128,refit_restarts=8,refit_iterations=200,
            arms='Fixed scalar or per-coordinate/plane repeat SD; archived physical kernel or refit kernel.',
            training='Original widths only. Independent repeat SD, not SEM, replaces likelihood noise in diagnostic clones.',
            scope='Post-hoc repeats at visited points. No future-query noise model, optimization, prior transfer or machine calibration.'),
        new_measurement_scope='All independent repeated windows, including failed captures; evaluator-only model queries excluded.')
    prepare_output(args.output_dir,metadata,sources)
    reports=[]
    for index,(source,objective,core,result) in enumerate(cases):
        before=core.to_checkpoint()
        models=core._fit()
        coordinates=np.array([source.domain.normalize(o.current_a,o.k1) for o in core.observations])
        with (args.output_dir/f'case{index}.events.jsonl').open('x') as stream:
            def event(row):
                stream.write(json.dumps(row,allow_nan=False)+'\n')
                stream.flush()
            captured=capture(source,coordinates,seed=seed_for(args.seed,index),repeats=args.repeats,
                relative_noise=result['relative_noise'],absolute_noise_mm=result.get('absolute_noise_mm',0.),event=event)
        write_json(args.output_dir/f'case{index}_capture.json',captured)
        if captured['status']!='complete':
            raise ValueError('Capture failed; raw attempts retained, no posterior diagnosis performed')
        estimates={tuple(g['coordinate']):g['std_mm'] for g in captured['report']['groups']}
        controls=qmc.Sobol(source.domain.dimension,scramble=True,seed=9811).random_base2(7)
        width_coordinates=np.column_stack((np.repeat(controls,10,axis=0),np.tile(np.linspace(0,1,10),len(controls))))
        truth_widths=source.widths(width_coordinates)
        truth_values=objective.evaluate({p:(lambda x,j=j:source.widths(x)[:,j]) for j,p in enumerate(source.domain.planes)},controls)
        arms=[]
        for noise_kind in ('fixed','repeat_sd'):
            for kernel_kind in ('archived','refit'):
                clone={}
                noise_report={}
                for plane in source.domain.planes:
                    widths=np.array([o.widths_mm[plane] for o in core.observations])
                    noise=np.full(len(widths),core.config.noise_std_mm) if noise_kind=='fixed' else np.array([estimates[tuple(c)][plane] for c in coordinates])
                    clone[plane]=refit(models[plane],widths,noise,seed=seed_for(core.config.seed,'gp',len(widths),plane),frozen_kernel=kernel_kind=='archived')
                    if kernel_kind=='archived':
                        np.testing.assert_allclose(clone[plane].scale**2*clone[plane].kernel(coordinates,coordinates),
                            models[plane].scale**2*models[plane].kernel(coordinates,coordinates),rtol=1e-12,atol=1e-14)
                    noise_report[plane]=dict(min=float(noise.min()),median=float(np.median(noise)),max=float(noise.max()))
                arm=dict(noise=noise_kind,kernel=kernel_kind,noise_std_mm=noise_report,
                    **inspect_models(clone,objective,controls,truth_widths,width_coordinates,config=core.config,attempts=core.attempts))
                arms.append(arm)
                print(json.dumps(dict(case=index,noise=noise_kind,kernel=kernel_kind,
                    max_valid_fraction=arm['max_valid_fraction'],qualifying_controls=arm['qualifying_controls'],
                    rmse={p:r['rmse_mm'] for p,r in arm['width_prediction'].items()})),flush=True)
        assert core.to_checkpoint()==before
        report=dict(case=index,condition=result['reference_case'],new_measurements=captured['measurements'],
            training_observations=len(core.observations),unique_training_coordinates=len(estimates),
            noiseless_valid_controls=int(np.isfinite(truth_values).sum()),controls=controls.tolist(),arms=arms)
        write_json(args.output_dir/f'case{index}_diagnostic.json',report)
        reports.append(report)
    write_json(args.output_dir/'summary.json',dict(usage='algorithm_test_only',new_measurements=sum(r['new_measurements'] for r in reports),cases=reports))


if __name__=='__main__':
    main()
