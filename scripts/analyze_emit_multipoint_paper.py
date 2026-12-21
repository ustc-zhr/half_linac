#!/usr/bin/env python3
"""Audit a complete P1 experiment and compute paired metrics without hardware access."""
import argparse
from concurrent.futures import ProcessPoolExecutor
import csv
from functools import lru_cache
import json
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from scripts import validate_emit_multipoint_paper as p
from half_linac.src.apps.emit_measure.algorithms.multipoint_bax.search import refine_candidates
import numpy as np
from scipy.optimize import minimize, nnls


def require(condition, message):
    if not condition:
        raise ValueError(message)


@lru_cache(maxsize=None)
def optimum(case):
    """Minimum factor, using the convex KKT conditions for the double boundary."""
    source = p.Source(case, 0)
    if case == 'boundary':
        def slack(x):
            return np.array(list(p.sim.charges(x).values())) - p.LIMITS

        def jac(x):
            a, b, c = x - .5
            return np.array([[-.38*a, 0., -.08*c], [-.08*a, -.42*b, .01]])

        def grad(x):
            return 8*(x-source.optimum)

        result = minimize(source.emittance_factor, p.START, jac=grad, bounds=[(0., 1.)]*3,
                          constraints=dict(type='ineq', fun=slack, jac=jac),
                          method='SLSQP', options={'ftol': 1e-13})
        x = result.x
        multipliers, residual = nnls(jac(x).T, grad(x))
        require(min(x) > 0 and max(x) < 1 and min(slack(x)) >= -1e-9 and
                residual < 1e-6 and max(abs(multipliers*slack(x))) < 1e-7, 'Invalid reference optimum')
    elif case == 'edge':
        x = [.5-np.sqrt(.020/.19), .5, .5]
    elif case == 'interior':
        x = source.optimum
    else:
        x = p.CENTER
    require(np.all(np.array(list(p.sim.charges(x).values())) >= np.array(p.LIMITS)-1e-9),
            'Infeasible reference point')
    return float(source.emittance_factor(x))


def score(source, baseline, current, checks):
    """The primary outcome uses measurements only. Truth is diagnostic."""
    require(len(baseline) == 2 and all(scan['passed'] for scan in baseline), 'Invalid baseline')
    require(len(checks) == (0 if current is None else 2), 'Unexpected verification count')
    measured = current is not None and all(s['passed'] for s in checks)
    change = None
    if checks and all(s['emittance'] is not None for s in checks):
        change = 100*(1-sum(s['emittance'] for s in checks)/sum(s['emittance'] for s in baseline))
    moved = current is not None and not np.allclose(current, p.START, atol=1e-10, rtol=0.)
    gain = max(0., change) if moved and measured else 0.
    feasible = current is not None and p.sim.passes(p.sim.charges(current))
    charge_pass = bool(checks) and all(p.sim.passes(r['charge']) for r in checks)
    retained = gain > 0 and feasible
    start = float(source.emittance_factor(p.START))
    value = float(source.emittance_factor(current)) if retained else start
    gap = 100*(value/optimum(source.case)-1)
    require(gap >= -1e-6, 'Retained value below feasible optimum')
    return dict(gain_pct=gain, raw_change_pct=change, no_recommendation=current is None,
                measured_pass=measured, true_feasible=bool(feasible) if checks else None,
                false_accept=bool(charge_pass and not feasible), false_reject=bool(feasible and not charge_pass),
                true_gain_pct=100*(1-value/start), gap_pct=gap, hit=bool(retained and gap <= 5.))


def audit_trial(row, task):
    case, seed, method = task
    require((row['case'], row['seed'], row['method']) == task, 'Incorrect task identity')
    domain, obj = p.setup()
    data = p.Measurements(case, seed, obj)
    base = [data.scan(p.START, 'baseline') for _ in range(2)]
    require(base == row['baseline'], 'Baseline replay mismatch')
    search = [r for r in row['records'] if r['phase'] == 'search']
    u = row['selected']
    require(0 < len(search) <= p.SEARCH and (len(search) == p.SEARCH or row['status'] != 'budget_exhausted'),
            'Incorrect search budget')
    for r in search:
        domain.normalize(r['current'], r['k1'])
        data.point(r['current'], r['k1'], 'search')
    if method in p.BAX:
        core = p.sim.MultipointBAX.from_checkpoint(obj, row['checkpoint'])
        require(core.config == p.config(seed, method) and core.attempts == len(search), 'Wrong BAX protocol')
        require(tuple(core.charge_baseline.current_a) == p.START and
                all(core.charge_baseline.charges_nc[k] == np.mean([s['charge'][k] for s in base])
                    for k in p.sim.LIMITS), 'Wrong baseline charge')
        trained = {r['measurement_id']: r for key in ('observations', 'failures') for r in row['checkpoint'][key]}
        for i, r in enumerate(search, 1):
            obs = trained[str(i)]
            require(obs['current_a'] == r['current'] and obs['k1'] == r['k1'] and
                    obs['charges_nc'] == r['charge'] and
                    (obs['widths_mm']['x'] == r['width'] if r['width'] > 0 else 'widths_mm' not in obs),
                    'Training journal mismatch')
        rec = row['recommendation']
        require(rec['current_a'] == u, 'Selection disagrees with recommendation')
        replayed = core.recommend()
        require(replayed.status == rec['status'], 'Recommendation status mismatch')
        if u is not None:
            require(np.allclose(replayed.current_a, u, atol=1e-7, rtol=0.) and
                    abs(replayed.emittance_mm_mrad - rec['emittance_mm_mrad']) < 1e-7,
                    'Recommendation replay mismatch')
            require(rec['joint_charge_feasibility'] >= core.config.minimum_feasibility_probability and
                    rec['valid_fraction'] >= core.config.minimum_valid_fraction, 'Model gate failed')
    else:
        require(len(search) == p.SEARCH, 'Incomplete full-scan search')
        eligible = []
        for i in range(0, p.SEARCH, p.GRID):
            scan = search[i:i+p.GRID]
            require([r['k1'] for r in scan] == list(obj.k1) and
                    all(r['current'] == scan[0]['current'] for r in scan), 'Incorrect full scan')
            summary = p.scan_result(obj, scan)
            if summary['passed']:
                eligible.append((summary['emittance'], scan[0]['current']))
        require(u == min(eligible, key=lambda x: x[0], default=(None, None))[1], 'Wrong full-scan selection')
    checks = [] if u is None else [data.scan(u, 'verification') for _ in range(2)]
    require(checks == row['verification'] and json.loads(json.dumps(data.records)) == row['records'],
            'Independent measurement replay mismatch')
    metrics = score(data.source, base, u, checks)
    q = np.asarray([[r['charge'][key] for key in p.sim.LIMITS] for r in search])
    passed = (q >= p.LIMITS).all(axis=1)
    active = passed[p.config(seed, method).initial_queries:] if method in p.BAX else []
    return dict(case=case, seed=seed, method=method, status=row['status'], points=len(row['records']),
                search_points=len(search), search_pass_pct=100*passed.mean(),
                deficit_pc=1000*np.maximum(p.LIMITS-q, 0.).sum(axis=1).mean(),
                active_pass_pct=100*np.mean(active) if len(active) else None, **metrics)


class Replay(p.sim.MultipointBAX):
    """Re-score the original branch and its union with unrefined historical currents."""
    def _recommendation_search(self, statistics, constraints, seed):
        def evaluate(x):
            return statistics(x)[0]

        x, score0, _ = self._search(evaluate, self.domain.dimension, seed,
                                    extras=self._current_starts(), constraints=constraints)
        self.original = (x, score0)
        currents = np.unique([self.domain.normalize(o.current_a, o.k1)[:-1] for o in self.observations], axis=0)
        y, score1, _ = refine_candidates(evaluate, currents, starts=0, iterations=self.config.local_iterations,
                                          constraints=constraints)
        if score1 < score0:
            return y, score1, {}
        return x, score0, {}


def ablate(row):
    case, seed = row['case'], row['seed']
    domain, obj = p.setup()
    core = Replay.from_checkpoint(obj, row['checkpoint'])
    history = core.recommend()
    rec = row['recommendation']
    require(rec['diagnostics'] and hasattr(core, 'original'), 'No paired recommendation diagnosis')
    x, value = core.original
    original = None if x is None else domain.physical(np.r_[x, .5])[0]
    expected = rec['diagnostics']['global_search']['best_emittance_mm_mrad']
    require((expected is None and original is None) or
            (expected is not None and abs(value-expected) < 1e-7), 'Original branch replay mismatch')
    results = []
    for variant, u in [('global', original), ('history', history.current_a), ('refined', row['selected'])]:
        data = p.Measurements(case, seed, obj)
        scans = [] if u is None else [data.scan(u, 'verification') for _ in range(2)]
        metrics = score(data.source, row['baseline'], u, scans)
        results.append(dict(case=case, seed=seed, method=row['method'], variant=variant,
                            current=json.dumps(u), **metrics))
    return results


def analyze_block(args):
    out, case, seed = args
    rows, controls = [], []
    initial = None
    for method in p.METHODS:
        task = case, seed, method
        trial = json.loads(p.path_for(out, task).read_text())
        rows.append(audit_trial(trial, task))
        if method in p.BAX:
            n = p.config(seed, method).initial_queries
            points = trial['records'][2*p.GRID:2*p.GRID+n]
            if initial is None:
                initial = points
            require(points == initial, 'BAX initialization mismatch')
            controls.extend(ablate(trial))
    return rows, controls


def summaries(rows):
    for case in (*p.CASES, 'all'):
        for method in p.METHODS:
            g = [r for r in rows if r['method'] == method and (case == 'all' or r['case'] == case)]
            means = {k: np.mean([r[k] for r in g]) for k in
                     ('gain_pct', 'search_pass_pct', 'deficit_pc', 'true_gain_pct', 'gap_pct')}
            counts = {k: sum(r[k] for r in g) for k in ('no_recommendation', 'hit', 'false_accept', 'false_reject')}
            yield dict(case=case, method=method, n=len(g), **means, **counts,
                       positive=sum(r['gain_pct'] > 0 for r in g), median_gap_pct=np.median([r['gap_pct'] for r in g]))


def contrasts(blocks):
    for trials, _ in blocks:
        lookup = {r['method']: r for r in trials}
        for metric in ('gain_pct', 'search_pass_pct', 'deficit_pc', 'true_gain_pct'):
            a, w, r, e, cbo = [lookup[m][metric] for m in ('A', 'W', 'R', 'E', 'consBO')]
            yield dict(case=trials[0]['case'], seed=trials[0]['seed'], metric=metric,
                       E_minus_consBO=e-cbo, E_minus_A=e-a, weight_effect=((w-a)+(e-r))/2,
                       repeat_effect=((r-a)+(e-w))/2, interaction=e-w-r+a)


def write_csv(path, rows):
    rows = list(rows)
    with path.open('w', encoding='utf-8-sig', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('output', type=Path)
    parser.add_argument('--jobs', type=int, default=2)
    args = parser.parse_args()
    spec = json.loads((args.output/'protocol.json').read_text())
    start, count = spec['seed_start'], spec['seeds_per_case']
    require(spec == p.protocol(start, count), 'Protocol, code or environment mismatch')
    tasks = list(p.tasks(start, count))
    missing = [t for t in tasks if not p.path_for(args.output, t).exists()]
    require(not missing, f'Missing {len(missing)} trials')
    groups = [(args.output, c, s) for c, s, m in tasks if m == 'A']
    with ProcessPoolExecutor(max_workers=args.jobs) as pool:
        blocks = list(pool.map(analyze_block, groups))
    rows = [r for group, _ in blocks for r in group]
    write_csv(args.output/'trials.csv', rows)
    write_csv(args.output/'summary.csv', summaries(rows))
    write_csv(args.output/'paired.csv', contrasts(blocks))
    write_csv(args.output/'recommendations.csv', (r for _, group in blocks for r in group))
    print(f'Audited {len(rows)} trials in {len(blocks)} paired blocks.')


if __name__ == '__main__':
    main()
