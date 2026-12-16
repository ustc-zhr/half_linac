#!/usr/bin/env python3
"""Audit paired archived BAX workflows without opening a device or running a model.

This checks recorded contracts, accounting and held-out scans. It does not certify
source-code identity, physical accuracy, native particle emittance or performance.
Early stops remain in the report; they are never replaced by successful runs.
"""
from __future__ import annotations

import argparse
from collections import Counter
import copy
import hashlib
from itertools import islice
import json
import math
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from repo_bootstrap import ensure_repo_import_path
ensure_repo_import_path(__file__)
from half_linac.src.apps.emit_measure.algorithms.multipoint_bax import FrozenTransportPrior
from half_linac.src.apps.emit_measure.algorithms.multipoint_bax.types import fingerprint
from half_linac.src.apps.emit_measure.infobax_ict1 import scan_charge_summary
from half_linac.src.apps.emit_measure.multipoint_framework import CONTRACT_FILE, CONTRACT_SCHEMA, _objective, _validate_prior
from half_linac.src.apps.emit_measure.multipoint_workflow import (
    ExperimentConfig, MultipointExperiment, validate_verification_outcome,
)
from half_linac.src.apps.emit_measure.optimization import ChargeConstraint
from scripts.validate_emit_multipoint_prior_holdout import audit_holdout_files


class ArchiveIdentity:
    """Only the recorded identity is available; every device operation is forbidden."""
    def __init__(self, fingerprint):
        self.fingerprint = fingerprint

    def __getattr__(self, name):
        raise RuntimeError(f'Offline audit attempted device access: {name}')


def common_contract(contract):
    result = copy.deepcopy(contract)
    del result['config']['numerical']['model_mode']
    return result


def differing_fields(left, right, path=''):
    if isinstance(left, dict) and isinstance(right, dict):
        for key in sorted(left.keys() | right.keys()):
            field = f'{path}.{key}' if path else key
            if key not in left or key not in right:
                yield field
            elif left[key] != right[key]:
                yield from differing_fields(left[key], right[key], field)
    elif left != right:
        yield path


def audit_verification_charge_windows(records, settings, limits):
    """Recompute the charge at each accepted verification K1 from raw windows."""
    if not settings:
        return None
    windows = []
    for record in records:
        observed = record['measurement']['charge_windows']
        values, below = {}, []
        for name, parameters in settings.items():
            window = observed[name]
            summary = scan_charge_summary(parameters, [window])
            value = summary['value'] if window['completed'] and summary['status'] == 'valid' else None
            values[name] = value
            if value is not None and value < limits[name].minimum_nc:
                below.append(name)
        windows.append(dict(k1=record['k1'], scan_index=record['scan_index'],
                            charge_nc=values, below_limits=below))
    valid = [window for window in windows if all(value is not None for value in window['charge_nc'].values())]
    return dict(valid_windows=len(valid), windows_below_any_limit=sum(bool(w['below_limits']) for w in valid),
                windows=windows)


def audit_run(directory):
    directory = Path(directory)
    paths = [directory/CONTRACT_FILE, directory/MultipointExperiment.filename]
    contents = [p.read_bytes() for p in paths]
    contract, data = [json.loads(content) for content in contents]
    if contract.get('schema') != CONTRACT_SCHEMA:
        raise ValueError('Unsupported framework contract')
    config = ExperimentConfig.from_archive(contract['config'])
    if ExperimentConfig.from_archive(data['config']) != config or data['domain'] != contract['domain']:
        raise ValueError('Workflow and framework contract disagree')
    objective = _objective(contract)
    # Reuse the workflow's checkpoint, coordinate, prior and journal validation.
    # No profile, camera, model backend or machine adapter is instantiated.
    workflow = MultipointExperiment.load(config, objective,
        ArchiveIdentity(data['machine_fingerprint']), directory)
    records = data['records']
    phase_order = [{'baseline': 0, 'search': 1, 'verification': 2}[r['phase']] for r in records]
    if phase_order != sorted(phase_order):
        raise ValueError('Measurement phases are out of order')
    phases = Counter(r['phase'] for r in records)
    states = Counter(r['state'] for r in records)
    expected_cost = dict(attempted_points=len(records), total_budget=config.numerical.query_budget)
    if data['cost'] != expected_cost:
        raise ValueError('Reported measurement cost disagrees with the journal')
    search = [r for r in records if r['phase'] == 'search']
    committed = set()
    if data['core'] is not None:
        rows = data['core']['observations']+data['core']['failures']
        committed = {r['measurement_id'] for r in rows}
        if len(committed) != len(rows):
            raise ValueError('Duplicate numerical measurement identifiers')
    journal_ids = {r['measurement_id'] for r in search}
    fully_committed = committed == journal_ids
    complete_scans, verification_charge_windows = {}, None
    for phase in ('baseline', 'verification'):
        accepted = [r for r in records if r['phase'] == phase and r['state'] == 'observed']
        indices = [r['scan_index'] for r in accepted]
        if len(set(indices)) != len(indices):
            raise ValueError('Duplicate accepted scan index')
        if phase == 'verification' and workflow.core is not None:
            verification_charge_windows = audit_verification_charge_windows(
                accepted, config.charge_settings, workflow.core.charge_limits)
        if config.measurement_scan=='adaptive_pyemittance':
            current=(data['initial']['current_a'] if phase=='baseline' and data['initial'] is not None else
                     data['recommendation']['current_a'] if phase=='verification' and data['recommendation'] is not None else None)
            summary=None if current is None else workflow.replay_measurement_scan(phase,current).summary()
            complete=summary is not None and summary['status']=='complete'
            fit=None if summary is None else summary['emittance_mm_mrad']
        else:
            complete = set(indices) == set(range(len(objective.k1)))
        complete_scans[phase] = complete
        if not complete:
            if data[phase+'_fit'] is not None:
                raise ValueError('Stored scan fit has no complete independent scan')
            continue
        accepted.sort(key=lambda r: r['scan_index'])
        if config.measurement_scan=='fixed':
            fit = objective.reconstruct({p: [r['measurement']['widths_mm'][p] for r in accepted]
                                         for p in objective.domain.planes})
        stored = data[phase+'_fit']
        # A failed fit or a crash before its commit remains an incomplete outcome.
        if stored is not None and (fit is None or not math.isclose(fit, stored, rel_tol=1e-10, abs_tol=1e-12)):
            raise ValueError('Stored emittance disagrees with the independent scan')
        if stored is None:
            complete_scans[phase] = False
            continue
        for name, settings in config.charge_settings.items():
            summary = scan_charge_summary(settings, [r['measurement']['charge_windows'][name] for r in accepted])
            saved = dict(data[phase+'_charge'][name])
            if phase == 'verification':
                minimum = saved.pop('minimum_nc', None)
                passed = saved.pop('passed', None)
                if minimum != workflow.core.charge_limits[name].minimum_nc or passed != (summary['value'] >= minimum):
                    raise ValueError('Verification charge decision disagrees with its threshold')
            if summary != saved:
                raise ValueError('Stored charge summary disagrees with raw windows')
    finished = data['status'] in ('completed', 'verification_charge_failed')
    if finished and (not all(complete_scans.values()) or not fully_committed or states['pending']):
        raise ValueError('Finished run has incomplete scans or numerical commits')
    verified_improvement = validate_verification_outcome(data) if finished else None
    initial = []
    successes = 0
    for record in search:
        initial.append(dict(current_a=record['current_a'], k1=record['k1'], state=record['state']))
        successes += record['state'] == 'observed'
        if successes >= config.numerical.initial_queries:
            break
    result = dict(status=data['status'], error=data['error'], restoration_status=data['restoration_status'],
        measurements=expected_cost, points_by_phase=dict(phases), points_by_state=dict(states),
        numerical_attempts=len(committed), fully_committed=fully_committed,
        complete_scans=complete_scans, initialization_complete=successes >= config.numerical.initial_queries,
        baseline_emittance=data['baseline_fit'], verified_emittance=data['verification_fit'],
        baseline_charge=data['baseline_charge'], verified_charge=data['verification_charge'],
        verification_charge_windows=verification_charge_windows,
        confirmed_improvement=data['confirmed_improvement'],
        verification_demonstrated_improvement=verified_improvement,
        physics_prior_fingerprint=data['physics_prior_fingerprint'],
        resolved_charge_limits=None if data['core'] is None else
            {name: data['core']['config'][name] for name in ('ict1', 'ict2')},
        sources=[dict(path=str(path.resolve()), sha256=hashlib.sha256(content).hexdigest())
                 for path, content in zip(paths, contents)])
    if any(path.read_bytes() != content for path, content in zip(paths, contents)):
        raise ValueError('Archive changed during the audit')
    return contract, data, initial, result


def compare_charge_limits(settings, runs):
    """Show how the common policy resolved in each independently sampled baseline."""
    comparison = {}
    for name, configured in settings.items():
        constraint = ChargeConstraint.from_settings(configured)
        policy = ({'minimum_nc': constraint.minimum_nc} if constraint.minimum_nc is not None
                  else {'retention': constraint.retention})
        actual = {}
        for mode, run in runs.items():
            limit = (run['resolved_charge_limits'] or {}).get(name) or {}
            actual[mode] = dict(baseline_nc=run['baseline_charge'].get(name, {}).get('value'),
                                minimum_nc=limit.get('minimum_nc'), noise_std_nc=limit.get('noise_std_nc'))
        ordinary, physics = actual['ordinary'], actual['physics_mean']
        difference = {key: None if ordinary[key] is None or physics[key] is None else physics[key]-ordinary[key]
                      for key in ordinary}
        comparison[name] = dict(policy=policy, runs=actual, physics_mean_minus_ordinary=difference)
    return comparison


def compare_runs(ordinary, physics_mean, *, holdout_paths=(), repeat_windows=False, max_relative_error=None,
                 error_calibration_paths=()):
    a, b = audit_run(ordinary), audit_run(physics_mean)
    for entry, mode in ((a, 'ordinary'), (b, 'physics_mean')):
        if entry[0]['config']['numerical']['model_mode'] != mode:
            raise ValueError(f'Expected {mode} run')
    differences = list(islice(differing_fields(common_contract(a[0]), common_contract(b[0])),5))
    if differences:
        fields = ', '.join(differences[:4])+(' …' if len(differences)>4 else '')
        raise ValueError(f'Paired contracts differ beyond the prior mode ({fields})')
    if a[1]['machine_fingerprint'] != b[1]['machine_fingerprint']:
        raise ValueError('Recorded machine identities differ')
    if a[1]['core'] is not None and b[1]['core'] is not None:
        if a[1]['core']['implementation'] != b[1]['core']['implementation']:
            raise ValueError('Recorded numerical implementation versions differ')
    checks = dict(same_initial_settings=a[1]['initial'] == b[1]['initial'],
        same_initial_queries=a[2] == b[2],
        initialization_complete=a[3]['initialization_complete'] and b[3]['initialization_complete'],
        same_resolved_charge_limits=a[3]['resolved_charge_limits'] == b[3]['resolved_charge_limits'])
    runs = {'ordinary': a[3], 'physics_mean': b[3]}
    report = dict(schema='half_multipoint_paired_audit_v1', scope='recorded_workflow_contracts_and_measurements',
        pairing_checks=checks, pairing_passed=all(checks.values()), runs=runs,
        initial_settings_differences=list(differing_fields(a[1]['initial'],b[1]['initial'],'initial')),
        charge_comparison=compare_charge_limits(ExperimentConfig.from_archive(a[0]['config']).charge_settings, runs),
        limitations=['Source-version and model inputs require independent records.',
                     'Width evidence applies to sampled settings; it does not establish machine readiness or statistical gain.',
                     'Matching initial queries does not assert matching measurement noise.',
                     'Early stops and failed runs are retained; pairing_passed is not optimization success.'])
    if holdout_paths:
        if 'operating_conditions' not in b[0]:
            raise ValueError('Archived enhancement run needs fixed operating conditions to compare holdout evidence')
        prior = FrozenTransportPrior.from_dict(b[1]['physics_prior'])
        _validate_prior(prior, b[0])
        optimization_records = [r for entry in (a, b) for r in entry[1]['records']]
        measurement_ids = {r['measurement_id'] for r in optimization_records}
        intervals = [r['acquisition_interval_s'] for r in optimization_records if 'acquisition_interval_s' in r]
        evidence = audit_holdout_files(prior, holdout_paths, repeat_windows=repeat_windows,
                                       max_relative_error=max_relative_error,
                                       error_calibration_paths=error_calibration_paths, optimization_ids=measurement_ids,
                                       optimization_intervals=intervals)
        evidence['optimization_overlap_check']['optimization_attempts'] = len(optimization_records)
        measurement = b[0]['measurement_contract']['measurement']
        evidence['matches_experiment_width_method'] = evidence['observed_width_method'] == measurement['method']
        evidence['matches_experiment_image_processing'] = None
        evidence['matches_experiment_exposure'] = None
        if repeat_windows:
            acquisition = evidence['repeat_window_acquisition']
            if acquisition['configured_backend'] != b[0]['backend']:
                raise ValueError('Holdout capture backend differs from the archived experiment')
            if acquisition['operating_conditions_fingerprint'] != fingerprint(b[0]['operating_conditions']):
                raise ValueError('Holdout capture fixed channel mappings differ from the archived experiment')
            evidence['matches_experiment_image_processing'] = (
                acquisition['image_processing_fingerprint'] == fingerprint(measurement))
            initial = b[1]['initial']
            if initial is not None and initial.get('exposure') is not None:
                evidence['matches_experiment_exposure'] = acquisition['exposure'] == initial['exposure']
        report['prior_holdout'] = evidence
    elif repeat_windows or max_relative_error is not None or error_calibration_paths:
        raise ValueError('Supply holdout files before setting holdout options')
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--ordinary', type=Path, required=True)
    parser.add_argument('--physics-mean', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    holdout = parser.add_mutually_exclusive_group()
    holdout.add_argument('--prior-holdout', type=Path, help='Independent screen-width observations JSON')
    holdout.add_argument('--prior-repeat-windows', type=Path, nargs='+', help='Completed independent repeat-window captures')
    parser.add_argument('--error-calibration-repeat-windows', type=Path, nargs='+',
                        help='Completed prior error calibration archives at disjoint currents')
    parser.add_argument('--max-relative-error', type=float, help='Optional maximum absolute relative prior width error')
    args = parser.parse_args()
    paths = [args.prior_holdout] if args.prior_holdout else args.prior_repeat_windows or []
    try:
        report = compare_runs(args.ordinary, args.physics_mean, holdout_paths=paths,
                              repeat_windows=bool(args.prior_repeat_windows), max_relative_error=args.max_relative_error,
                              error_calibration_paths=args.error_calibration_repeat_windows or ())
        encoded_report = json.dumps(report, indent=2, sort_keys=True, allow_nan=False)+'\n'
        with args.output.open('x') as stream:
            stream.write(encoded_report)
    except (OSError, ValueError, KeyError, TypeError, AttributeError, ArithmeticError) as error:
        parser.error(str(error))
    print(json.dumps(dict(pairing_passed=report['pairing_passed'], output=str(args.output))))
    return int(report.get('prior_holdout', {}).get('within_sample_error_limit') is False)


if __name__ == '__main__':
    sys.exit(main())
