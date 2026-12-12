#!/usr/bin/env python3
"""Offline sensitivity audit at one fixed history; no measurements or device I/O."""
from dataclasses import asdict, replace
import argparse
import json
import os
from pathlib import Path
import sys
import time

os.environ.setdefault('OPENBLAS_NUM_THREADS','1')
os.environ.setdefault('OMP_NUM_THREADS','1')
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from repo_bootstrap import ensure_repo_import_path
ensure_repo_import_path(__file__)
import numpy as np
from scipy.stats import spearmanr, qmc
from half_linac.src.apps.emit_measure.algorithms.multipoint_bax import Config, Domain, Observation, ScanObjective, MultipointBAX
from half_linac.src.apps.emit_measure.algorithms.multipoint_bax.benchmark import AnalyticBeam, transport
from half_linac.src.apps.emit_measure.algorithms.multipoint_bax.types import seed_for


def audit():
    domain=Domain((0.,)*2,(1.,)*2,(-1.5,1.5),50.)
    base=Config(noise_std_mm=.002,posterior_samples=16,features=256,search_points=32,local_starts=2,local_iterations=12,path_support=24,output_neighbors=4)
    objective=ScanObjective(domain,transport,transport_id='analytic-thin-lens-v1')
    source=AnalyticBeam('interior',2,.002,0)
    queries=qmc.Sobol(d=3,scramble=True,seed=17).random_base2(5)
    history=[]
    for i,coordinate in enumerate(qmc.Sobol(d=3,scramble=True,seed=11).random_base2(5)):
        current,k1=domain.physical(coordinate)
        history.append(Observation(str(i),current,k1,source.measure(current,k1,domain.planes)))
    variants={'baseline':base,'independent_seed':base,'more_features':replace(base,features=1024),
              'more_posterior_samples':replace(base,posterior_samples=32),
              'wider_output_neighborhood':replace(base,output_neighbors=8),
              'more_path_support':replace(base,path_support=96),
              'more_search':replace(base,search_points=128,local_starts=4,local_iterations=30)}
    rows=[];reference=None
    for name,config in variants.items():
        started=time.perf_counter();core=MultipointBAX(domain,objective,config)
        for observation in history:core.observe(observation)
        acquisition_seed=seed_for(1 if name=='independent_seed' else 0,'sensitivity')
        information,outputs=core._information(acquisition_seed,1)
        scores=information(queries)
        if reference is None:reference=scores.copy()
        rho=spearmanr(reference,scores).statistic
        rows.append(dict(variant=name,config=asdict(config),acquisition_seed=acquisition_seed,eig_scores=scores.tolist(),
                         best_query=queries[int(np.argmax(scores))].tolist(),
                         rank_correlation_to_baseline=None if not np.isfinite(rho) else float(rho),
                         negative_fraction=float(np.mean(scores < 0)),
                         valid_output_fraction=information.valid_output_fraction,
                         recommendation=asdict(core.recommend()),elapsed_seconds=time.perf_counter()-started))
    return dict(history=[asdict(o) for o in history],queries=queries.tolist(),variants=rows,
                interpretation='Fixed-history numerical sensitivity, not an optimization performance claim.')


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output',type=Path,required=True)
    args=parser.parse_args()
    args.output.parent.mkdir(parents=True,exist_ok=True)
    with args.output.open('x') as stream:json.dump(audit(),stream,indent=2,allow_nan=False)
