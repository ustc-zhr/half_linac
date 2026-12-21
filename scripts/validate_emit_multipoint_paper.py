#!/usr/bin/env python3
"""Run the paired P1 synthetic dual-ICT study. No hardware or runtime data imports."""
import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import asdict
import hashlib
import json
import os
from pathlib import Path
import platform
import sys

for name in ('OPENBLAS_NUM_THREADS', 'OMP_NUM_THREADS', 'MKL_NUM_THREADS'):
    os.environ[name] = '1'
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import numpy as np
import scipy
from scipy.stats import qmc
import sklearn

from scripts import ablate_emit_multipoint_queries as sim
from half_linac.src.apps.emit_measure.algorithms.emittance_constrained_bo import optimize_currents


CASES = ('boundary', 'interior', 'edge', 'sphere', 'rosenbrock', 'rastrigin')
BAX = {'A': (1., False), 'W': (.01, False), 'R': (1., True), 'E': (.01, True)}
METHODS = ('consBO', 'LHS', *BAX)
GRID = 8
SEARCH = 88
START = sim.START
CENTER = np.array([.30, .68, .72])
LIMITS = tuple(l.minimum_nc for l in sim.LIMITS.values())


class Source(sim.AnalyticBeam):
    """Same thin-lens projections for all six landscapes."""
    def __init__(self, case, seed):
        if case not in CASES:
            raise ValueError(case)
        super().__init__('boundary' if case == 'boundary' else 'interior', 3, .005, seed)
        self.case = case

    def emittance_factor(self, current):
        if self.case in ('boundary', 'interior'):
            return super().emittance_factor(current)
        x = np.asarray(current)
        d = x - CENTER
        if self.case == 'edge':
            return 1 + 4*np.sum((x - [0., .5, .5])**2, axis=-1)
        if self.case == 'sphere':
            return 1 + 4*np.sum(d**2, axis=-1)
        if self.case == 'rosenbrock':
            z = 1 + 1.5*d
            v = np.sum(100*(z[..., 1:] - z[..., :-1]**2)**2 + (1-z[..., :-1])**2, axis=-1)
            return 1 + np.log1p(v)/5
        z = 4*d
        return 1 + np.sum(z**2 + 10*(1-np.cos(2*np.pi*z)), axis=-1)/30


def setup():
    domain = sim.Domain((0.,)*3, (1.,)*3, (-1.5, 1.5), 50.)
    objective = sim.ScanObjective(domain, sim.transport, transport_id='analytic-thin-lens-v1', scan_points=GRID)
    return domain, objective


def config(seed, method):
    floor, penalty = BAX[method]
    return sim.Config(seed=seed, query_budget=SEARCH, virtual_scan_points=GRID, noise_std_mm=.005,
                      posterior_samples=8, features=128, search_points=32, local_iterations=15,
                      output_neighbors=2, path_support=16, gp_restarts=1, gp_iterations=40,
                      information_qmc_samples=128, feasibility_weight_floor=floor,
                      penalize_repeats=penalty, **sim.LIMITS)


def scan_result(objective, records):
    widths = [r['width'] for r in records]
    emit = objective.reconstruct({'x': widths}) if min(widths) > 0 else None
    mean = {k: float(np.mean([r['charge'][k] for r in records])) for k in sim.LIMITS}
    return dict(emittance=emit, charge=mean, passed=emit is not None and sim.passes(mean))


class Measurements:
    def __init__(self, case, seed, objective):
        self.source = Source(case, seed)
        self.objective = objective
        self.rng = {p: np.random.default_rng(sim.seed_for(seed, p)) for p in ('baseline', 'search', 'verification')}
        self.records = []

    def point(self, u, k, phase):
        rng = self.rng[phase]
        width = self.source.widths(u, [k], ('x',))['x'][0] + rng.normal(0., self.source.noise)
        q = {key: float(v + rng.normal(0., sim.LIMITS[key].noise_std_nc)) for key, v in sim.charges(u).items()}
        row = dict(phase=phase, current=tuple(u), k1=float(k), width=float(width), charge=q)
        self.records.append(row)
        return row

    def scan(self, u, phase):
        rows = [self.point(u, k, phase) for k in self.objective.k1]
        return scan_result(self.objective, rows)


def bax_search(data, domain, seed, method, initial):
    n = len(data.records)
    errors = {k: sim.baseline_mean_error([r['charge'][k] for r in data.records], [l.noise_std_nc]*n)
              for k, l in sim.LIMITS.items()}
    core = sim.MultipointBAX(domain, data.objective, config(seed, method),
                            charge_baseline=sim.ChargeBaseline(START, initial, errors))
    status = 'budget_exhausted'
    for i in range(SEARCH):
        ask = core.propose()
        if ask.status != 'ready':
            status = ask.status
            break
        u, k = ask.current_a, ask.k1
        r = data.point(u, k, 'search')
        if r['width'] > 0:
            core.observe(sim.Observation(str(i+1), u, k, {'x': r['width']}, charges_nc=r['charge']))
        else:
            core.record_failure(str(i+1), u, k, 'invalid width', charges_nc=r['charge'])
    rec = core.recommend()
    return dict(selected=rec.current_a, status=status, recommendation=asdict(rec), checkpoint=core.to_checkpoint())


def scan_search(data, domain, seed, method, initial, base):
    candidates = []

    def evaluate(u):
        scan = data.scan(u, 'search')
        value = scan['emittance']
        if scan['passed']:
            candidates.append((value, tuple(u)))
        return (2. if value is None else value/(value+base)), tuple(scan['charge'].values())

    n = SEARCH//GRID
    if method == 'consBO':
        optimize_currents(evaluate, domain.current_low, domain.current_high, START, n,
                          constraint_bounds=tuple((l, None) for l in LIMITS),
                          initial_samples=7, random_seed=seed,
                          seed_observations=((START, .5, tuple(initial.values())),))
    elif method == 'LHS':
        for x in qmc.LatinHypercube(d=3, seed=seed).random(n):
            evaluate(tuple(x))
    else:
        raise ValueError(method)
    best = min(candidates, key=lambda item: item[0])[1] if candidates else None
    return dict(selected=best, status='budget_exhausted', recommendation=None, checkpoint=None)


def trial(case, seed, method):
    domain, objective = setup()
    data = Measurements(case, seed, objective)
    baseline = [data.scan(START, 'baseline') for _ in range(2)]
    if not all(r['passed'] for r in baseline):
        raise ValueError(f'Invalid baseline in block {case} {seed}')
    initial = {k: float(np.mean([s['charge'][k] for s in baseline])) for k in sim.LIMITS}
    if method in BAX:
        result = bax_search(data, domain, seed, method, initial)
    else:
        base = float(np.mean([s['emittance'] for s in baseline]))
        result = scan_search(data, domain, seed, method, initial, base)
    u = result['selected']
    verify = [] if u is None else [data.scan(u, 'verification') for _ in range(2)]
    return dict(case=case, seed=seed, method=method, baseline=baseline, verification=verify,
                records=data.records, **result)


def protocol(start, count):
    pkg = ROOT/'src/apps/emit_measure/algorithms'
    files = [Path(__file__).resolve(), Path(sim.__file__), pkg/'emittance_constrained_bo.py',
             ROOT/'src/shared/beam_matrix.py', *sorted((pkg/'multipoint_bax').glob('*.py'))]
    return dict(schema='half_bax_p1_v1', cases=list(CASES), methods=list(METHODS),
                seed_start=start, seeds_per_case=count, grid=GRID, search=SEARCH,
                algorithms={k: asdict(config(start, k)) for k in BAX},
                versions=[platform.python_version(), np.__version__, scipy.__version__, sklearn.__version__],
                sha256={str(p.relative_to(ROOT)): hashlib.sha256(p.read_bytes()).hexdigest() for p in files})


def tasks(start, count):
    for j in range(count):
        for i, case in enumerate(CASES):
            for method in METHODS:
                yield case, start + 1000*i + j, method


def path_for(out, task):
    case, seed, method = task
    return out/'records'/f'{case}_{seed}_{method}.json'


def execute(out, task):
    row = trial(*task)
    sim.write_json(path_for(out, task), row)
    return task, row['status'], len(row['records'])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--seed-start', type=int, default=61000)
    parser.add_argument('--seeds', type=int, default=3, help='Paired seeds per case')
    parser.add_argument('--jobs', type=int, default=4)
    parser.add_argument('--resume', action='store_true')
    args = parser.parse_args()
    if args.jobs < 1 or not 1 <= args.seeds <= 1000 or args.seed_start < 0:
        parser.error('Require positive workers, 1..1000 seeds per case and a nonnegative first seed')
    out = args.output
    manifest = out/'protocol.json'
    spec = protocol(args.seed_start, args.seeds)
    if args.resume:
        if json.loads(manifest.read_text()) != spec:
            parser.error('Protocol, environment or code changed. Use a fresh output directory.')
    else:
        out.mkdir(parents=True, exist_ok=False)
        (out/'records').mkdir()
        sim.write_json(manifest, spec)
    pending = [t for t in tasks(args.seed_start, args.seeds) if not path_for(out, t).exists()]
    with ProcessPoolExecutor(max_workers=args.jobs) as pool:
        jobs = [pool.submit(execute, out, task) for task in pending]
        for i, job in enumerate(as_completed(jobs), 1):
            print(f'{i}/{len(jobs)}', *job.result(), flush=True)


if __name__ == '__main__':
    main()
