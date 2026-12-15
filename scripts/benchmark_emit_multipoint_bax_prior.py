#!/usr/bin/env python3
"""Offline BAX/prior/consBO comparisons on coupled linear optics.

This is a synthetic integration benchmark, not a HALF or paper performance claim.
No machine connection is imported or opened. Reference optics and a declared
reference covariance form the prior; future noisy measurements never enter it.
"""
from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import asdict, replace
import hashlib
import itertools
import json
import math
import os
from pathlib import Path
import platform
import subprocess
import sys
import time

os.environ.setdefault('OPENBLAS_NUM_THREADS','1')
os.environ.setdefault('OMP_NUM_THREADS','1')
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from repo_bootstrap import ensure_repo_import_path
ROOT = ensure_repo_import_path(__file__)
import numpy as np
import scipy
from scripts.benchmark_emit_multipoint_bax import prepare_output, write_json
from scripts.emit_multipoint_benchmark_model import OfflineBenchmarkModel
from half_linac.src.apps.emit_measure.algorithms.multipoint_bax import (
    ChargeLimit, Config, Domain, FrozenTransportPrior, MultipointBAX, Observation, make_scan_objective,
)
from half_linac.src.apps.emit_measure.algorithms.multipoint_bax.benchmark import transport
from half_linac.src.apps.emit_measure.algorithms.multipoint_bax.profiles import experiment_config
from half_linac.src.apps.emit_measure.algorithms.multipoint_bax.types import seed_for


REFERENCE_COVARIANCE = np.diag([2e-8,3e-8,8e-8,12e-8])


def optical_rows(u,k1,plane,*,shift=0.):
    """Transverse rotation, scan quadrupole, then a one-metre drift."""
    angle=np.pi*(np.asarray(u)-.23+shift)
    c,s=np.cos(angle),np.sin(angle)
    a=1+(-1 if plane=='x' else 1)*np.asarray(k1)
    return np.stack((a*c,c,a*s,s) if plane=='x' else (-a*s,-s,a*c,c),axis=-1)


def frozen_prior(domain,mode,*,current_nodes=17):
    if isinstance(current_nodes,bool) or not isinstance(current_nodes,int) or not 2<=current_nodes<=1025:
        raise ValueError('Prior current grid needs 2–1025 integer nodes')
    if mode=='ordinary':return None
    if mode not in ('matched','mismatched'):raise ValueError('Unknown model mode')
    shift,scale=(0.,1.) if mode=='matched' else (.15,1.5)
    axes=[np.linspace(0,1,current_nodes),np.linspace(0,1,3)]
    u,z=np.meshgrid(*axes,indexing='ij')
    rows={p:optical_rows(u,-1.5+3*z,p,shift=shift) for p in domain.planes}
    return FrozenTransportPrior(domain,axes,rows,REFERENCE_COVARIANCE*scale,
        model_id='synthetic-coupled-optics-v1',provenance={
            'usage':'algorithm_test_only',
            'source':'declared synthetic reference beam; no optimization measurements',
            'mean_mode':mode,'rotation_shift':shift,'covariance_scale':scale})


def exact_widths(u,k1,planes):
    result={}
    for plane in planes:
        rows=optical_rows(np.broadcast_to(u,np.shape(k1)),np.asarray(k1),plane)
        result[plane]=1e3*np.sqrt(np.einsum('...i,ij,...j->...',rows,REFERENCE_COVARIANCE,rows))
    return result


def synthetic_model(target,charges):
    domain=Domain((0.,),(1.,),(-1.5,1.5),50.,target)
    low=.28 if charges=='dual' else 0.;high=.75 if charges!='none' else 1.
    options=[np.clip(.23,low,high)] if target=='x' else [np.clip(.23,low,high),np.clip(.73,low,high)]
    return OfflineBenchmarkModel(domain=domain,
        widths=lambda current,k1,planes:exact_widths(current[0],k1,planes),
        charges=lambda current:{'ict1':.95-.2*current[0],'ict2':.65+.25*current[0]},
        transport=transport,transport_id='thin-lens-drift-v1',initial_current=(.5,),noise_std_mm=.002,
        charge_limits={'ict1':ChargeLimit(.8,.005),'ict2':ChargeLimit(.72,.005)},
        prior_factory=lambda mode,nodes:frozen_prior(domain,mode,current_nodes=nodes),
        optimum_candidates=tuple((float(u),) for u in options),
        provenance={'usage':'algorithm_test_only','model_id':'synthetic-coupled-optics-v1'})


def run_case(*,seed,mode,target,charges,budget,protocol='local_fixed',prior_current_nodes=17,
             measurement_scan='fixed',model=None,search_charge_windows=None,acquisition_validity='legacy_fraction',
             simulated_window_correlation=0.,assumed_window_correlation=None,
             search_image_failures=(),retain_failed_charge=True,record_all_charge=False,independent_terminal=False):
    if charges not in ('none','ict1','dual'):raise ValueError('Unknown charge mode')
    if mode not in ('ordinary','matched','mismatched','consbo'):raise ValueError('Unknown optimizer mode')
    if mode=='consbo' and charges=='none':raise ValueError('consBO requires at least ICT1')
    model=synthetic_model(target,charges) if model is None else model
    if not isinstance(model,OfflineBenchmarkModel) or model.domain.target!=target:
        raise ValueError('Offline model domain must match the requested target')
    domain=model.domain
    metadata=model.metadata()
    channels=() if charges=='none' else ('ict1',) if charges=='ict1' else ('ict1','ict2')
    if any(ch not in model.charge_limits for ch in channels):
        raise ValueError('Model must declare every requested charge limit')
    if type(record_all_charge) is not bool or type(independent_terminal) is not bool:
        raise ValueError('Charge recording and independent terminal noise options must be boolean')
    measured_channels=(tuple(ch for ch in ('ict1','ict2') if ch in model.charge_limits)
                       if record_all_charge else channels)
    if search_charge_windows is not None and (
            not channels or mode=='consbo' or not isinstance(search_charge_windows,(list,tuple))
            or len(search_charge_windows)!=2
            or any(type(n) is not int or n<1 for n in search_charge_windows)):
        raise ValueError('Declare positive initial and active charge-window counts for constrained BAX')
    initial_windows,active_windows=search_charge_windows or (1,1)
    if assumed_window_correlation is None:
        assumed_window_correlation=simulated_window_correlation
    correlations=(simulated_window_correlation,assumed_window_correlation)
    if any(not isinstance(rho,(int,float)) or isinstance(rho,bool) or not 0.<=rho<=1. for rho in correlations):
        raise ValueError('Charge-window correlations must be between zero and one')
    if search_charge_windows is None and any(correlations):
        raise ValueError('Correlated measurements require an explicit charge-window plan')

    def mean_noise(windows, correlation):
        # Each setting has a common Gaussian offset and independent window noise.
        if correlation==0.:
            return 1./math.sqrt(windows)
        return math.sqrt(correlation+(1.-correlation)/windows)

    active_limits={name:replace(model.charge_limits[name],
        noise_std_nc=model.charge_limits[name].noise_std_nc*mean_noise(active_windows,assumed_window_correlation))
        for name in channels}
    config=Config(seed=seed,query_budget=budget,noise_std_mm=model.noise_std_mm,
        posterior_samples=8,features=128,search_points=32,local_starts=2,local_iterations=15,
        output_neighbors=2,path_support=16,gp_restarts=1,gp_iterations=40,
        entropy_quadrature_order=8,information_qmc_samples=128,
        acquisition_validity=acquisition_validity,
        model_mode='ordinary' if mode in ('ordinary','consbo') else 'physics_mean',
        ict1=active_limits.get('ict1'),ict2=active_limits.get('ict2'))
    config=experiment_config(protocol,base=config)
    if measurement_scan not in ('fixed','adaptive_pyemittance'):
        raise ValueError('Unknown independent measurement scan protocol')
    if measurement_scan=='adaptive_pyemittance' and config.scan_backend!='adaptive_pyemittance':
        raise ValueError('Adaptive measurements require matching virtual scan backend')
    objective=make_scan_objective(domain,model.transport,transport_id=model.transport_id,config=config)
    scan_reserve=(len(objective.k1) if measurement_scan=='fixed' else
                  objective.measurement_scan([.5]*domain.dimension).maximum_attempts)
    if budget < config.initial_queries+scan_reserve:
        raise ValueError('Budget must cover initialization and held-out verification')
    if (not isinstance(search_image_failures,(tuple,list))
            or any(type(i) is not int or not 0<=i<budget-scan_reserve for i in search_image_failures)
            or len(set(search_image_failures))!=len(search_image_failures)
            or type(retain_failed_charge) is not bool):
        raise ValueError('Image failure indices must be distinct and within the search budget')
    if mode=='consbo' and (search_image_failures or not retain_failed_charge):
        raise ValueError('The image-loss comparison requires pointwise BAX')
    image_failures=set(search_image_failures)
    prior=None
    if mode in ('matched','mismatched'):
        if model.prior_factory is None:
            raise ValueError('Enhanced mode requires an independently frozen prior factory')
        prior=model.prior_factory(mode,prior_current_nodes)
        if prior is None or prior.to_dict().get('provenance',{}).get('usage')!='algorithm_test_only':
            raise ValueError('Benchmark prior must be explicitly limited to offline algorithm tests')
    core=MultipointBAX(domain,objective,config,physics_prior=prior)
    width_rng=np.random.default_rng(seed_for(seed,'width-measurement'))
    charge_rng=np.random.default_rng(seed_for(seed,'charge-measurement'))
    # An explicit plan pairs held-out noise across arms even if search stops early.
    terminal_width_rng,terminal_charge_rng=width_rng,charge_rng
    if independent_terminal or search_charge_windows is not None:
        terminal_width_rng=np.random.default_rng(seed_for(seed,'terminal-width-measurement'))
        terminal_charge_rng=np.random.default_rng(seed_for(seed,'terminal-charge-measurement'))
    records=[]
    started=time.perf_counter()

    def measure(current,k1,phase,*,charge_windows=1):
        if len(records)>=budget:raise RuntimeError('Measurement budget exhausted')
        widths=model.width_values(current,[k1],domain.planes)
        image_noise,electrometer_noise=((terminal_width_rng,terminal_charge_rng) if phase=='verification'
                                       else (width_rng,charge_rng))
        measured={p:float(w[0]+image_noise.normal(0,config.noise_std_mm)) for p,w in widths.items()}
        truth=model.charge_values(current,measured_channels)
        sampled_noise=mean_noise(charge_windows,simulated_window_correlation)
        assumed_noise=mean_noise(charge_windows,assumed_window_correlation)
        errors={p:model.charge_limits[p].noise_std_nc*assumed_noise for p in channels}
        charge={p:float(truth[p]+electrometer_noise.normal(0,model.charge_limits[p].noise_std_nc*sampled_noise))
                for p in measured_channels}
        injected_failure=phase=='search' and len(records) in image_failures
        valid=not injected_failure and all(np.isfinite(v) and v>0 for v in measured.values())
        if injected_failure:
            measured={}
        elif not valid:
            measured={p:v if np.isfinite(v) else None for p,v in measured.items()}
        row=dict(measurement_id=str(len(records)),current_a=list(current),k1=float(k1),phase=phase,
                 widths_mm=measured,charges_nc={p:charge[p] for p in channels},valid=valid)
        if record_all_charge:
            row['recorded_charges_nc']=charge
        if search_charge_windows is not None:
            row.update(charge_windows_per_monitor=charge_windows,charge_errors_nc=errors)
        records.append(row)
        return row

    def full_scan(current,phase):
        measured=[]
        if measurement_scan=='fixed':
            measured=[measure(current,k,phase) for k in objective.k1]
            value=objective.reconstruct({p:[r['widths_mm'][p] for r in measured] for p in domain.planes}) if all(r['valid'] for r in measured) else None
            return measured,value,None
        plan=objective.measurement_scan(domain.normalize(current,domain.k1_bounds[0])[:-1])
        while (request:=plan.next_request()) is not None:
            row=measure(request.current,request.k1,phase)
            row['scan_request']=asdict(request)
            measured.append(row)
            plan.observe(request,row['widths_mm'])
        return measured,plan.summary()['emittance_mm_mrad'],plan.to_checkpoint()

    status='budget_exhausted'
    scans=[]
    normalization_reference=None
    if mode=='consbo':
        from half_linac.src.apps.emit_measure.algorithms.emittance_constrained_bo import optimize_currents
        scan_budget=(budget-scan_reserve)//scan_reserve
        if scan_budget<3:raise ValueError('consBO needs three full search scans plus verification')
        best=None
        def evaluate(current):
            nonlocal best,normalization_reference
            measured,value,scan_checkpoint=full_scan(current,'search')
            values={name:float(np.mean([r['charges_nc'][name] for r in measured])) for name in core.charge_limits}
            feasible=value is not None and all(values[name]>=limit.minimum_nc for name,limit in core.charge_limits.items())
            # A failed scan remains invalid in the archive. The finite penalty is
            # only the existing optimizer's required numerical training value.
            penalty=1e6
            if value is not None and normalization_reference is None:normalization_reference=value
            optimizer_value=penalty if value is None else value/(value+normalization_reference)
            scans.append(dict(current_a=list(current),measurement_ids=[r['measurement_id'] for r in measured],
                emittance=value,charges_nc=values,feasible=feasible,optimizer_value=optimizer_value,
                failed_scan_penalty=penalty if value is None else None))
            if scan_checkpoint is not None:scans[-1]['scan_checkpoint']=scan_checkpoint
            if feasible and (best is None or value<best[0]):best=(value,tuple(current))
            return optimizer_value, tuple(values.values())
        optimize_currents(evaluate,domain.current_low,domain.current_high,model.initial_current,scan_budget,
            constraint_bounds=tuple((limit.minimum_nc,None) for limit in core.charge_limits.values()),
            initial_samples=3,random_seed=seed)
        current=None if best is None else best[1]
        recommendation=dict(current_a=current,status='no_feasible_scan' if best is None else 'best_measured_feasible_scan')
        status='no_feasible_scan' if best is None else 'scan_budget_exhausted'
        checkpoint=None
    else:
        for _ in range(budget-scan_reserve):
            suggestion=core.propose()
            if suggestion.status!='ready':
                status=suggestion.status;break
            windows=initial_windows if suggestion.phase=='initial' else active_windows
            row=measure(suggestion.current_a,suggestion.k1,'search',charge_windows=windows)
            charge_errors=row.get('charge_errors_nc')
            if row['valid']:
                core.observe(Observation(row['measurement_id'],suggestion.current_a,suggestion.k1,
                                         row['widths_mm'],charges_nc=row['charges_nc'],charge_errors_nc=charge_errors or {}))
            else:
                failed_charge=row['charges_nc'] if retain_failed_charge else None
                core.record_failure(row['measurement_id'],suggestion.current_a,suggestion.k1,
                    'invalid image width',charges_nc=failed_charge,
                    charge_errors_nc=charge_errors if retain_failed_charge else None)
        predicted=core.recommend()
        recommendation=asdict(predicted)
        current=predicted.current_a
        checkpoint=core.to_checkpoint()
    verification,verified,verification_scan=([],None,None) if current is None else full_scan(current,'verification')

    def summarize_charge(names, field):
        result={}
        if verification:
            for p in names:
                mean=float(np.mean([r[field][p] for r in verification]))
                minimum=model.charge_limits[p].minimum_nc
                result[p]=dict(mean_nc=mean,minimum_nc=minimum,passed=mean>=minimum)
        return result

    charge_verification=summarize_charge(channels,'charges_nc')
    recorded_charge=(dict(recorded_charge_verification=summarize_charge(measured_channels,'recorded_charges_nc'))
                     if record_all_charge else {})

    # Evaluator-only reference. It is never passed to GP, search or prior setup.
    def reference_value(current):
        if measurement_scan=='fixed':return objective.reconstruct(model.width_values(current,objective.k1,domain.planes))
        def path(points,plane):
            physical=[domain.physical(row) for row in points]
            currents,groups=np.unique(np.array([c for c,k in physical]),axis=0,return_inverse=True)
            k1=np.array([k for c,k in physical])
            values=np.empty(len(physical))
            for i,c in enumerate(currents):
                selected=groups==i
                values[selected]=model.width_values(c,k1[selected],domain.planes)[plane]
            return values
        paths={p:(lambda points,p=p:path(points,p)) for p in domain.planes}
        value=objective.evaluate(paths,[domain.normalize(current,domain.k1_bounds[0])[:-1]])[0]
        return float(value) if np.isfinite(value) else None
    reference=None
    if model.optimum_candidates is not None:
        reference_values=[]
        for c in model.optimum_candidates:
            charge=model.charge_values(c,core.charge_limits)
            value=reference_value(c)
            if (value is None or not np.isfinite(value) or value<=0
                    or any(charge[ch]<limit.minimum_nc for ch,limit in core.charge_limits.items())):
                raise ValueError('Declared optimum candidates must be feasible with a valid scan value')
            reference_values.append(value)
        reference=min(reference_values)
    truth=None if current is None else reference_value(current)
    true_charge={} if current is None else model.charge_values(current,core.charge_limits)
    truth_feasible=None if current is None else all(true_charge[ch]>=limit.minimum_nc for ch,limit in core.charge_limits.items())
    native=None if current is None or model.native_emittance is None else float(model.native_emittance(tuple(current)))
    if native is not None and (not np.isfinite(native) or native<=0):
        raise ValueError('Native reference emittance must be positive and finite')
    if model.metadata()!=metadata:
        raise ValueError('Model provenance changed during optimization')
    assert len(records)<=budget
    if mode=='consbo':
        trained={identifier for scan in scans for identifier in scan['measurement_ids']}
        assert len(trained)==len(records)-len(verification)
        assert not trained&{r['measurement_id'] for r in verification}
    else:
        assert len(core.observations)+len(core.failures)==len(records)-len(verification)
        assert not {r['measurement_id'] for r in verification}&core._ids
        assert core.to_checkpoint()==checkpoint
    charge_plan={} if search_charge_windows is None else dict(search_charge_plan=dict(
        initial_windows=initial_windows,active_windows=active_windows,
        simulated_correlation=simulated_window_correlation,assumed_correlation=assumed_window_correlation))
    image_loss={} if not image_failures and retain_failed_charge else dict(image_loss_test=dict(
        failed_search_indices=sorted(image_failures),retain_failed_charge=retain_failed_charge))
    return dict(seed=seed,mode=mode,target=target,charges=charges,protocol=protocol,status=status,config=asdict(config),
        prior_current_nodes=prior_current_nodes,measurement_scan=measurement_scan,
        maximum_scan_points=scan_reserve,verification_scan=verification_scan,
        measurements=len(records),verification_measurements=len(verification),recommendation=recommendation,
        unused_budget=budget-len(records),budget_scope='search_and_verification_no_baseline',search_scans=scans,
        consbo_normalization_reference=normalization_reference,
        initialization=f'consBO initial current {model.initial_current} then Latin hypercube' if mode=='consbo' else config.initial_design,
        domain=asdict(domain),model=metadata,transport_id=model.transport_id,
        initial_current_a=list(model.initial_current),
        verified_emittance=verified,charge_verification=charge_verification,reference_optimum=reference,
        reference_emittance=truth,reference_feasible=truth_feasible,
        native_reference_emittance=native,
        relative_regret=None if truth is None or not truth_feasible or reference is None else truth/reference-1,
        elapsed_seconds=time.perf_counter()-started,records=records,checkpoint=checkpoint,
        **charge_plan,**image_loss,**recorded_charge)


def execute(task):
    try:return run_case(**task)
    except Exception as error:return dict(**task,status='exception',error=f'{type(error).__name__}: {error}')


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--seeds',type=int,default=2)
    parser.add_argument('--seed-start',type=int,default=7001)
    parser.add_argument('--budget',type=int,default=42)
    parser.add_argument('--jobs',type=int,default=4)
    parser.add_argument('--targets',nargs='+',choices=['x','xy'],default=['x','xy'])
    parser.add_argument('--charges',nargs='+',choices=['none','ict1','dual'],default=['none','dual'])
    parser.add_argument('--modes',nargs='+',choices=['ordinary','matched','mismatched','consbo'],
                        default=['ordinary','matched','mismatched'])
    parser.add_argument('--protocol',choices=['local_fixed','paper_v5_adapted'],default='local_fixed')
    parser.add_argument('--prior-current-nodes',type=int,default=17,
                        help='Frozen prior current-axis nodes; default 17, no effect on ordinary BAX or consBO')
    parser.add_argument('--measurement-scan',choices=['fixed','adaptive_pyemittance'],default='fixed',
                        help='Independent and BO scan protocol; adaptive requires paper_v5_adapted')
    parser.add_argument('--output-dir',type=Path,required=True)
    parser.add_argument('--resume',action='store_true')
    args=parser.parse_args()
    scan_reserve=21 if args.measurement_scan=='fixed' else (30 if 'xy' in args.targets else 20)
    if args.measurement_scan=='adaptive_pyemittance' and args.protocol!='paper_v5_adapted':
        parser.error('Adaptive measurement scans require paper_v5_adapted')
    if args.seeds<1 or args.seed_start<0 or args.budget<10+scan_reserve or args.jobs<1:parser.error('Invalid budget/seeds/jobs')
    if not 2<=args.prior_current_nodes<=1025:parser.error('Prior current grid needs 2–1025 nodes')
    if any(len(set(values))!=len(values) for values in (args.targets,args.charges,args.modes)):parser.error('Duplicate conditions')
    if 'consbo' in args.modes and ('none' in args.charges or args.budget<4*scan_reserve):
        parser.error(f'consBO needs ICT1 or dual constraints and at least {4*scan_reserve} width measurements')
    tasks=[dict(seed=seed,mode=mode,target=target,charges=charge,budget=args.budget,protocol=args.protocol,
                prior_current_nodes=args.prior_current_nodes,measurement_scan=args.measurement_scan)
           for seed,mode,target,charge in itertools.product(range(args.seed_start,args.seed_start+args.seeds),
               args.modes,args.targets,args.charges)]
    sources=[Path(__file__),ROOT/'scripts/benchmark_emit_multipoint_bax.py',ROOT/'scripts/emit_multipoint_benchmark_model.py',
             *sorted((ROOT/'src/apps/emit_measure/algorithms/multipoint_bax').glob('*.py')),ROOT/'src/shared/beam_matrix.py']
    sklearn_version=None
    if 'consbo' in args.modes:
        import sklearn
        sklearn_version=sklearn.__version__
        sources.append(ROOT/'src/apps/emit_measure/algorithms/emittance_constrained_bo.py')
    metadata=dict(tasks=tasks,jobs=args.jobs,python=platform.python_version(),numpy=np.__version__,scipy=scipy.__version__,sklearn=sklearn_version,
        git_commit=subprocess.check_output(['git','rev-parse','HEAD'],cwd=ROOT,text=True).strip(),
        source_sha256={str(p.relative_to(ROOT)):hashlib.sha256(p.read_bytes()).hexdigest() for p in sources},
        protocol=f'Synthetic integration: search plus held-out verification counted; reserve up to {scan_reserve} verification points; no baseline scans or machine performance claim.',
        pairing_note='BAX modes share initialization; consBO uses its own full-scan initialization. Equal seeds do not imply identical query locations or noise at matching locations.',
        consbo_adaptation='Existing search adapter; objective normalized to the first valid billed search scan, without the GUI workflow baseline scans.')
    prepare_output(args.output_dir,metadata,sources,resume=args.resume)
    results=[];pending=[]
    for task in tasks:
        path=args.output_dir/f"{task['target']}_{task['charges']}_{task['seed']}_{task['mode']}.json"
        if path.exists():results.append(json.loads(path.read_text()))
        else:pending.append((task,path))
    with ProcessPoolExecutor(args.jobs) as executor:
        futures={executor.submit(execute,task):path for task,path in pending}
        for future in as_completed(futures):
            result=future.result();results.append(result);write_json(futures[future],result)
            print(f"{len(results)}/{len(tasks)} {futures[future].name}: {result['status']}",flush=True)
    results.sort(key=lambda r:(r['target'],r['charges'],r['seed'],r['mode']))
    write_json(args.output_dir/'results.json',results)
    return int(any(r['status']=='exception' for r in results))


if __name__=='__main__':raise SystemExit(main())
