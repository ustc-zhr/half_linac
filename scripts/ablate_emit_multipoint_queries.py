#!/usr/bin/env python3
"""Paired synthetic dual-ICT experiments for query weighting and recommendation calibration."""
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict
import argparse
import itertools
import os
from pathlib import Path
import sys

os.environ.setdefault('OPENBLAS_NUM_THREADS', '1')
os.environ.setdefault('OMP_NUM_THREADS', '1')
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from repo_bootstrap import ensure_repo_import_path
ensure_repo_import_path(__file__)

import numpy as np
from scipy.stats import binomtest
from scripts.benchmark_emit_multipoint_bax import write_json
from half_linac.src.apps.emit_measure.algorithms.multipoint_bax import (
    ChargeLimit, Config, Domain, MultipointBAX, Observation, ScanObjective,
)
from half_linac.src.apps.emit_measure.algorithms.multipoint_bax.benchmark import AnalyticBeam, transport
from half_linac.src.apps.emit_measure.algorithms.multipoint_bax.charge import ChargeBaseline, baseline_mean_error
from half_linac.src.apps.emit_measure.algorithms.multipoint_bax.types import seed_for


ARMS = {'A': (1., False), 'B': (.15, False), 'C': (1., True), 'D': (.15, True), 'E': (.01, True)}
LIMITS = {'ict1': ChargeLimit(.415, .004), 'ict2': ChargeLimit(.390, .004)}
START = (.5, .5, .5)


def charges(current):
    # Synthetic smooth constraints on different axes, independent of scan K1.
    a, b, c = np.asarray(current) - .5
    return {'ict1': .435 - .19*a*a - .04*c*c, 'ict2': .410 - .21*b*b - .04*a*a + .01*c}


def passes(values):
    return all(values[name] >= limit.minimum_nc for name, limit in LIMITS.items())


def terminal_charge(prediction, measured):
    """Score the selected current only. Never feed these labels back into BAX."""
    if prediction.current_a is None:
        return None
    truth = charges(prediction.current_a)
    return dict(probability=prediction.joint_charge_feasibility, truth_nc=truth,
                true_pass=bool(passes(truth)), measured_pass=bool(passes(measured)))


def calibration(rows):
    """One independent seed per recommendation within a single case and arm."""
    trials = [row['terminal_charge'] for row in rows if row['terminal_charge'] is not None]
    near = [t for t in trials if .95 <= t['probability'] < .96]

    def stats(group):
        n = len(group)
        hits = sum(t['true_pass'] for t in group)
        interval = binomtest(hits, n).proportion_ci(method='wilson') if n else None
        return dict(n=n, mean_probability=sum(t['probability'] for t in group)/n if n else None,
                    true_passes=hits, true_rate=hits/n if n else None,
                    true_rate_wilson95=list(interval) if interval else None,
                    measured_passes=sum(t['measured_pass'] for t in group),
                    false_accepts=sum(t['measured_pass'] and not t['true_pass'] for t in group),
                    false_rejects=sum(not t['measured_pass'] and t['true_pass'] for t in group))

    return dict(no_recommendation=len(rows)-len(trials), all_recommendations=stats(trials),
                probability_95_to_96_pct=stats(near))


def run_case(case, seed, arm, budget, minimum_probability=.95):
    floor, penalty = ARMS[arm]
    domain = Domain((0.,)*3, (1.,)*3, (-1.5, 1.5), 50.)
    objective = ScanObjective(domain, transport, transport_id='analytic-thin-lens-v1')
    search_budget = budget - 2*len(objective.k1)
    config = Config(seed=seed, query_budget=search_budget, noise_std_mm=.005, posterior_samples=8,
                    features=128, search_points=32, local_iterations=15, output_neighbors=2,
                    path_support=16, gp_restarts=1, gp_iterations=40, information_qmc_samples=128,
                    feasibility_weight_floor=floor, penalize_repeats=penalty,
                    minimum_feasibility_probability=minimum_probability, **LIMITS)
    beam = AnalyticBeam(case, 3, config.noise_std_mm, seed)
    # Separate paired noise streams prevent different stop times shifting verification noise.
    rng = {p: np.random.default_rng(seed_for(seed, p)) for p in ('baseline', 'search', 'verification')}

    def measure(current, k1, phase):
        w = beam.widths(current, [k1], domain.planes)['x'][0]
        width = float(w + rng[phase].normal(0., config.noise_std_mm))
        q = {k: float(v + rng[phase].normal(0., LIMITS[k].noise_std_nc)) for k, v in charges(current).items()}
        return width, q

    def scan(current, phase):
        widths, windows = zip(*(measure(current, k, phase) for k in objective.k1))
        means = {k: float(np.mean([q[k] for q in windows])) for k in LIMITS}
        return objective.reconstruct({'x': widths}), means, windows

    initial, means, windows = scan(START, 'baseline')
    if initial is None or not passes(means):
        raise ValueError('Invalid synthetic baseline')
    errors = {k: baseline_mean_error([q[k] for q in windows], [limit.noise_std_nc]*len(windows))
              for k, limit in LIMITS.items()}
    core = MultipointBAX(domain, objective, config, charge_baseline=ChargeBaseline(START, means, errors))
    records, checks = [], []
    status = 'budget_exhausted'
    for step in range(search_budget):
        suggestion = core.propose()
        if suggestion.status != 'ready':
            status = suggestion.status
            break
        current, k1 = suggestion.current_a, suggestion.k1
        width, q = measure(current, k1, 'search')
        records.append(dict(current=current, k1=k1, width=width, charges=q, passed=passes(q),
                            suggestion=asdict(suggestion)))
        if width > 0:
            core.observe(Observation(str(step), current, k1, {'x': width}, charges_nc=q))
        else:
            core.record_failure(str(step), current, k1, 'invalid width', charges_nc=q)
        # Evaluator-only noiseless checks, never fed back into the search.
        if core.attempts % 20 == 0 or core.attempts == search_budget:
            point = core.recommend().current_a
            improved = (point is not None and passes(charges(point))
                        and beam.emittance_factor(point) < beam.emittance_factor(START))
            checks.append(dict(search_points=core.attempts, improved=bool(improved)))

    prediction = core.recommend()
    verified = verification_charge = None
    if prediction.current_a is not None:
        verified, verification_charge, _ = scan(prediction.current_a, 'verification')
    accepted = verified is not None and passes(verification_charge)
    keys = {(r['current'], r['k1']) for r in records}
    metrics = dict(case=case, seed=seed, arm=arm, status=status, search_points=len(records),
                   passed=sum(p['passed'] for p in records), repeats=len(records)-len(keys),
                   first_improved_check=next((c['search_points'] for c in checks if c['improved']), None),
                   baseline=initial, verified=verified, accepted=accepted,
                   improved=accepted and verified < initial,
                   terminal_charge=terminal_charge(prediction, verification_charge))
    return dict(metrics=metrics, config=asdict(config), baseline_charge=means, checks=checks, records=records,
                recommendation=asdict(prediction), verification_charge=verification_charge)


def execute(task):
    output, case, seed, arm, budget, minimum_probability = task
    result = run_case(case, seed, arm, budget, minimum_probability)
    write_json(output / f'{case}_{seed}_{arm}.json', result)
    return result['metrics']


def summarize(rows):
    summary = {}
    for arm in dict.fromkeys(row['arm'] for row in rows):
        group = [row for row in rows if row['arm'] == arm]
        points = sum(row['search_points'] for row in group)
        improvements = [100*(1-row['verified']/row['baseline']) for row in group if row['accepted']]
        summary[arm] = dict(
            runs=len(group), search_points=points,
            joint_pass_pct=100*sum(row['passed'] for row in group)/points if points else None,
            exact_repeat_pct=100*sum(row['repeats'] for row in group)/points if points else None,
            verified_feasible=len(improvements), improved=sum(row['improved'] for row in group),
            mean_improvement_pct_on_verified_feasible=float(np.mean(improvements)) if improvements else None,
        )
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--budget', type=int, default=120, help='Includes 21 baseline and 21 verification points')
    parser.add_argument('--seeds', type=int, default=4)
    parser.add_argument('--seed-start', type=int, default=0)
    parser.add_argument('--minimum-probability', type=float, default=.95,
                        help='Joint latent ICT probability required for synthetic recommendations')
    parser.add_argument('--arms', nargs='+', choices=ARMS, default=list('ABCD'))
    parser.add_argument('--cases', nargs='+', choices=('interior', 'boundary'), default=['interior', 'boundary'])
    parser.add_argument('--jobs', type=int, default=4)
    args = parser.parse_args()
    if not 0 < args.minimum_probability <= 1:
        parser.error('Minimum probability must be in (0, 1]')
    if args.budget < 53 or args.seeds < 1 or args.jobs < 1 or args.seed_start < 0:
        parser.error('Require budget >=53, positive seed and worker counts and nonnegative starting seed')
    args.output.mkdir(parents=True, exist_ok=False)
    arms = {name: ARMS[name] for name in args.arms}
    cases = list(dict.fromkeys(args.cases))
    seeds = range(args.seed_start, args.seed_start + args.seeds)
    tasks = itertools.product([args.output], cases, seeds, arms, [args.budget], [args.minimum_probability])
    with ProcessPoolExecutor(args.jobs) as pool:
        rows = list(pool.map(execute, tasks))
    summary = summarize(rows)
    by_case = {case: {arm: calibration([r for r in rows if r['case'] == case and r['arm'] == arm])
                      for arm in arms} for case in cases}
    write_json(args.output / 'summary.json', dict(usage='synthetic_algorithm_test_only', budget=args.budget,
                                                minimum_probability=args.minimum_probability, arms=arms,
                                                summary=summary, calibration=by_case, runs=rows))
    for arm, metrics in summary.items():
        print(arm, metrics)


if __name__ == '__main__':
    main()
