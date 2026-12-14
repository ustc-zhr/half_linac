#!/usr/bin/env python3
"""Offline independent validation of a coordinate-dependent width-noise model.

Assume independent Gaussian repeated windows. Fit log(SD) GPs only to calibration
groups, accounting for finite-repeat log-chi-square moments. Validation is held
out; no BAX queries, hardware, or automatic calibration promotion.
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
ROOT=ensure_repo_import_path(__file__)
import numpy as np
import scipy
from scipy.special import digamma, polygamma
from scipy.stats import chi2, norm, qmc
from scripts.benchmark_emit_multipoint_bax import prepare_output,write_json
from half_linac.src.apps.emit_measure.algorithms.multipoint_bax.lcls_noise import capture_noise,estimate_noise
from half_linac.src.apps.emit_measure.algorithms.multipoint_bax.lcls_surrogate import LCLSSurrogate
from half_linac.src.apps.emit_measure.algorithms.multipoint_bax.model import GaussianProcess
from half_linac.src.apps.emit_measure.algorithms.multipoint_bax.types import fingerprint,seed_for

GATES=dict(median_ratio_low=.8,median_ratio_high=1.25,minimum_coverage=.9,maximum_median_interval_ratio=4.)


def repeat_log_moments(repeats):
    """Bias and variance of log(sample SD) under independent Gaussian noise."""
    counts=np.asarray(repeats)
    if not np.all(np.isfinite(counts)) or np.any(counts<10) or np.any(counts!=counts.astype(int)):
        raise ValueError('At least ten repeats per group required')
    df=counts-1
    return .5*(digamma(df/2)-np.log(df/2)), .25*polygamma(1,df/2)


def checked_report(capture):
    if capture.get('usage')!='algorithm_test_only' or capture.get('status')!='complete':
        raise ValueError('Require a completed offline repeat capture')
    report=estimate_noise(capture['groups'])
    if fingerprint(report)!=fingerprint(capture['report']) or report['measurements']!=capture['measurements']:
        raise ValueError('Repeat report does not match raw measurements')
    return report


class LogNoiseModel:
    usage='algorithm_test_only'
    schema='half_lcls_log_noise_gp_v1'

    def __init__(self,training,*,seed,parameters=None):
        if type(seed) is not int or seed<0:
            raise ValueError('Nonnegative model seed required')
        report=checked_report(training)
        if len(report['groups'])<8:
            raise ValueError('At least eight calibration coordinates required')
        self.training=json.loads(json.dumps(training))
        self.seed=seed
        x=np.array([g['coordinate'] for g in report['groups']])
        bias,variance=repeat_log_moments([g['repeats'] for g in report['groups']])
        self.models={p:GaussianProcess(x,np.log([g['std_mm'][p] for g in report['groups']])-bias,
            np.sqrt(variance),seed=seed_for(seed,p),restarts=8,iterations=200,
            parameters=None if parameters is None else parameters[p]) for p in ('x','y')}

    def predict(self,coordinates):
        points=np.asarray(coordinates,dtype=float)
        if points.ndim!=2 or points.shape[1]!=4 or not np.isfinite(points).all() or np.any((points<0)|(points>1)):
            raise ValueError('Noise query must lie inside the normalized calibration domain')
        out={}
        for plane,gp in self.models.items():
            mean,variance=gp.predict(points)
            # sqrt(E[sigma^2]) for a Gaussian posterior over log(sigma).
            sigma=np.exp(mean+variance)
            if not np.isfinite(sigma).all() or np.any(sigma<=0):
                raise FloatingPointError('Invalid predicted noise')
            out[plane]=dict(log_std_mean=mean,log_std_variance=variance,noise_std_mm=sigma)
        return out

    def to_dict(self):
        return dict(schema=self.schema,usage=self.usage,seed=self.seed,training=self.training,
            training_fingerprint=fingerprint(self.training),
            parameters={p:gp.parameters.tolist() for p,gp in self.models.items()})

    @classmethod
    def from_dict(cls,payload):
        if (payload.get('schema')!=cls.schema or payload.get('usage')!='algorithm_test_only'
                or fingerprint(payload['training'])!=payload['training_fingerprint']):
            raise ValueError('Invalid offline noise model artifact')
        return cls(payload['training'],seed=payload['seed'],parameters=payload['parameters'])


def assess(prediction,report,*,seed,gates):
    # Include the sampling distribution of an independent held-out sample SD.
    uniforms=qmc.Sobol(2,scramble=True,seed=seed).random_base2(11)
    uniforms=np.clip(uniforms,np.finfo(float).eps,1-np.finfo(float).eps)
    normal=norm.ppf(uniforms[:,0])
    df=np.array([g['repeats']-1 for g in report['groups']])
    log_sampling=.5*np.log(chi2.ppf(uniforms[None,:,1],df[:,None])/df[:,None])
    out={}
    for plane,values in prediction.items():
        log_draws=(values['log_std_mean'][:,None]+np.sqrt(values['log_std_variance'])[:,None]*normal+log_sampling)
        low,high=np.exp(np.quantile(log_draws,[.025,.975],axis=1))
        observed=np.array([g['std_mm'][plane] for g in report['groups']])
        predicted=values['noise_std_mm']
        ratio=float(np.median(predicted/observed))
        coverage=float(np.mean((observed>=low)&(observed<=high)))
        interval_ratio=float(np.median(high/low))
        passed=(gates['median_ratio_low']<=ratio<=gates['median_ratio_high']
            and coverage>=gates['minimum_coverage'] and interval_ratio<=gates['maximum_median_interval_ratio'])
        out[plane]=dict(passed=passed,median_predicted_over_observed_sd=ratio,
            heldout_sd_interval_coverage=coverage,median_interval_ratio=interval_ratio,
            log_sd_rmse=float(np.sqrt(np.mean(np.log(predicted/observed)**2))),
            observed_sd_mm=observed.tolist(),predicted_sd_mm=predicted.tolist(),
            interval_low_mm=low.tolist(),interval_high_mm=high.tolist(),
            log_std_mean=values['log_std_mean'].tolist(),log_std_variance=values['log_std_variance'].tolist())
    return dict(passed=all(r['passed'] for r in out.values()),planes=out)


def validate(model,validation,*,seed,gates=GATES):
    report=checked_report(validation)
    if (validation['source_fingerprint']!=model.training['source_fingerprint']
            or validation['relative_noise']!=model.training['relative_noise']
            or validation.get('absolute_noise_mm',0.)!=model.training.get('absolute_noise_mm',0.)):
        raise ValueError('Held-out capture source or noise law differs')
    train_points={tuple(g['coordinate']) for g in model.training['groups']}
    points=np.array([g['coordinate'] for g in report['groups']])
    if any(tuple(p) in train_points for p in points):
        raise ValueError('Validation coordinates overlap calibration')
    # capture_noise uses local group IDs, so independent streams are bound by seed.
    if validation['noise_seed']==model.training['noise_seed']:
        raise ValueError('Validation repeats must use an independent noise stream')
    before=fingerprint(model.to_dict())
    prediction=model.predict(points)
    candidate=assess(prediction,report,seed=seed,gates=gates)
    scalar=checked_report(model.training)['noise_std_mm']
    fixed={p:dict(log_std_mean=np.full(len(points),np.log(scalar)),log_std_variance=np.zeros(len(points)),
        noise_std_mm=np.full(len(points),scalar)) for p in ('x','y')}
    baseline=assess(fixed,report,seed=seed,gates=gates)
    assert fingerprint(model.to_dict())==before
    return dict(usage='algorithm_test_only',candidate=candidate,fixed_scalar_baseline=baseline,
        gates=gates,validation_fingerprint=fingerprint(validation),training_fingerprint=fingerprint(model.training))


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--model-archive',type=Path,required=True)
    parser.add_argument('--conditions-json',type=Path,required=True)
    parser.add_argument('--cases',nargs='+',default=['historical','nearest_raw_input'])
    parser.add_argument('--seed',type=int,default=9841)
    parser.add_argument('--output-dir',type=Path,required=True)
    args=parser.parse_args()
    conditions=json.loads(args.conditions_json.read_text())
    references={r['name']:r for r in conditions['reference_cases']}
    if (conditions.get('usage')!='algorithm_test_only' or args.seed<0 or not set(args.cases)<=references.keys()
            or len(set(args.cases))!=len(args.cases)):
        parser.error('Require offline conditions, unique known cases and nonnegative seed')
    sources={case:LCLSSurrogate(args.model_archive,references[case]['reference_simulation']) for case in args.cases}
    files=[Path(__file__),ROOT/'scripts/benchmark_emit_multipoint_bax.py',
        *sorted((ROOT/'src/apps/emit_measure/algorithms/multipoint_bax').glob('*.py'))]
    sha=lambda p:hashlib.sha256(p.read_bytes()).hexdigest()
    metadata=dict(usage='algorithm_test_only',seed=args.seed,training_groups=64,validation_groups=32,repeats=20,
        relative_noise=.1,absolute_noise_mm=0.,gates=GATES,
        sources={case:s.provenance for case,s in sources.items()},
        conditions_sha256=sha(args.conditions_json),source_sha256={str(p.relative_to(ROOT)):sha(p) for p in files},
        versions=dict(python=platform.python_version(),numpy=np.__version__,scipy=scipy.__version__),
        protocol='Fit once to 64 independent Sobol groups; freeze before capturing 32 held-out groups; no holdout tuning.',
        sampling_model='Independent Gaussian windows; exact log sample-SD moments, Gaussian GP likelihood approximation.',
        limitations=['Engineering gates for this offline pilot, not statistical proof or machine acceptance.',
            'Noise-model uncertainty is evaluated but not integrated into the BAX acquisition or width GP.',
            'A passing noise model would not establish calibrated beam-width posteriors or successful optimization.'])
    prepare_output(args.output_dir,metadata,files)
    summaries=[]
    for case,source in sources.items():
        training=capture_noise(source,relative_noise=.1,seed=seed_for(args.seed,case,'train'),groups=64,repeats=20)
        write_json(args.output_dir/f'{case}_training.json',training)
        model=LogNoiseModel(training,seed=seed_for(args.seed,case,'model'))
        frozen=model.to_dict()
        write_json(args.output_dir/f'{case}_model.json',frozen)
        validation=capture_noise(source,relative_noise=.1,seed=seed_for(args.seed,case,'validation'),groups=32,repeats=20)
        write_json(args.output_dir/f'{case}_validation.json',validation)
        report=validate(model,validation,seed=seed_for(args.seed,case,'assessment'))
        assert model.to_dict()==frozen
        report['measurements']=training['measurements']+validation['measurements']
        write_json(args.output_dir/f'{case}_assessment.json',report)
        summaries.append(dict(case=case,measurements=report['measurements'],passed=report['candidate']['passed'],
            planes={p:{k:v for k,v in r.items() if k in ('passed','median_predicted_over_observed_sd','heldout_sd_interval_coverage','median_interval_ratio','log_sd_rmse')}
                for p,r in report['candidate']['planes'].items()}))
        print(json.dumps(summaries[-1]),flush=True)
    write_json(args.output_dir/'summary.json',summaries)


if __name__=='__main__':
    main()
