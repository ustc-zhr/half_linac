"""Offline comparison must reject unpaired or corrupted experiment evidence."""
import copy
from dataclasses import asdict
import json
from pathlib import Path
import tempfile
import unittest

import test_multipoint_workflow as workflow_tests
from scripts.compare_emit_multipoint_experiments import audit_run, compare_charge_limits, compare_runs
from half_linac.src.apps.emit_measure.algorithms.multipoint_bax.benchmark import transport
from half_linac.src.apps.emit_measure.algorithms.multipoint_bax.types import fingerprint
from half_linac.src.apps.emit_measure.multipoint_framework import CONTRACT_SCHEMA, _objective


class ExperimentComparisonTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        fixture = workflow_tests.WorkflowTests()
        fixture.setUp()
        try:
            cls.archives = {}
            for name, mode in (('ordinary', 'ordinary'), ('physics_mean', 'physics_mean'),
                               ('shifted_ict2', 'physics_mean'), ('one_ict2_dip', 'physics_mean')):
                workflow, machine = fixture.make(mode=mode, name=name)
                if name == 'shifted_ict2':
                    original = machine.acquire_charge
                    baseline_points = workflow.config.scan_budget(workflow.domain.target)

                    def varied_baseline(current, k1, check):
                        windows = original(current, k1, check)
                        if machine.calls <= baseline_points:
                            for sample, delta in zip(windows['ict2']['samples'], (-.03, -.02, -.01), strict=True):
                                sample['value'] += delta
                        return windows

                    machine.acquire_charge = varied_baseline
                if name == 'one_ict2_dip':
                    original = machine.acquire_charge

                    def varied_verification(current, k1, check):
                        windows = original(current, k1, check)
                        if workflow.phase == 'verification' and k1 == -1.5:
                            for sample in windows['ict2']['samples']:
                                sample['value'] = workflow.core.charge_limits['ict2'].minimum_nc - .001
                        return windows

                    machine.acquire_charge = varied_verification
                contract = dict(schema=CONTRACT_SCHEMA, config=asdict(workflow.config),
                    domain=asdict(workflow.domain), scan_k1=workflow.objective.k1.tolist(),
                    projections={p: transport(workflow.objective.k1, p).tolist() for p in workflow.domain.planes})
                workflow.objective = _objective(contract)
                result = workflow.run()
                if result['status'] != 'completed':
                    raise AssertionError(result['error'])
                if name == 'shifted_ict2':
                    cls.shifted_ict2 = (contract, result)
                elif name == 'one_ict2_dip':
                    cls.one_ict2_dip = (contract, result)
                else:
                    cls.archives[mode] = (contract, result)
        finally:
            fixture.doCleanups()

    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name)
        self.data = copy.deepcopy(self.archives)
        self.write()

    def write(self):
        for mode, (contract, result) in self.data.items():
            directory = self.root/mode
            directory.mkdir(exist_ok=True)
            (directory/'multipoint_framework.json').write_text(json.dumps(contract))
            (directory/'multipoint_experiment.json').write_text(json.dumps(result))

    def compare(self):
        return compare_runs(self.root/'ordinary', self.root/'physics_mean')

    def test_paired_budget_charge_and_no_archive_writes(self):
        before = {p: p.read_bytes() for p in self.root.rglob('*.json')}
        report = self.compare()
        self.assertTrue(report['pairing_passed'])
        self.assertEqual(report['initial_settings_differences'], [])
        for run in report['runs'].values():
            self.assertEqual(run['measurements']['attempted_points'], 24)
            self.assertEqual(run['points_by_phase'], {'baseline': 5, 'search': 14, 'verification': 5})
            self.assertEqual(run['numerical_attempts'], 14)
            self.assertTrue(all(s['passed'] for s in run['verified_charge'].values()))
        self.assertEqual(before, {p: p.read_bytes() for p in self.root.rglob('*.json')})

    def test_retention_policy_reports_resolved_ict2_difference(self):
        self.data['physics_mean'] = copy.deepcopy(self.shifted_ict2)
        self.write()
        report = self.compare()
        self.assertTrue(report['pairing_checks']['same_initial_settings'])
        self.assertTrue(report['pairing_checks']['same_initial_queries'])
        self.assertFalse(report['pairing_checks']['same_resolved_charge_limits'])
        self.assertFalse(report['pairing_passed'])
        comparison = report['charge_comparison']
        self.assertEqual(comparison['ict2']['policy'], {'retention': .9})
        for entry in comparison['ict2']['runs'].values():
            self.assertAlmostEqual(entry['minimum_nc'], .9*entry['baseline_nc'])
        self.assertEqual(comparison['ict1']['physics_mean_minus_ordinary'],
                         dict(baseline_nc=0., minimum_nc=0., noise_std_nc=0.))
        differences = comparison['ict2']['physics_mean_minus_ordinary']
        self.assertAlmostEqual(differences['baseline_nc'], -.02)
        self.assertAlmostEqual(differences['minimum_nc'], -.018)
        self.assertGreater(differences['noise_std_nc'], 0.)

    def test_verification_window_dip_visible_despite_scan_means_pass(self):
        self.data['physics_mean'] = copy.deepcopy(self.one_ict2_dip)
        self.write()
        report = self.compare()
        self.assertTrue(report['pairing_passed'])
        run = report['runs']['physics_mean']
        self.assertTrue(all(item['passed'] for item in run['verified_charge'].values()))
        windows = run['verification_charge_windows']
        self.assertEqual(windows['valid_windows'], 5)
        self.assertEqual(windows['windows_below_any_limit'], 1)
        dips = [w for w in windows['windows'] if w['below_limits']]
        self.assertEqual(dips[0]['k1'], -1.5)
        self.assertEqual(dips[0]['below_limits'], ['ict2'])
        self.assertAlmostEqual(dips[0]['charge_nc']['ict2'], run['resolved_charge_limits']['ict2']['minimum_nc']-.001)

    def test_charge_comparison_distinguishes_missing_resolution_from_absolute_policy(self):
        settings = {'ict1': dict(element_id='ICT01', minimum_nc=.7)}
        ordinary = dict(baseline_charge={'ict1': {'value': .8}},
                        resolved_charge_limits={'ict1': dict(minimum_nc=.7, noise_std_nc=.002)})
        incomplete = dict(baseline_charge={}, resolved_charge_limits=None)
        comparison = compare_charge_limits(settings, dict(ordinary=ordinary, physics_mean=incomplete))['ict1']
        self.assertEqual(comparison['policy'], {'minimum_nc': .7})
        self.assertEqual(comparison['physics_mean_minus_ordinary'],
                         dict(baseline_nc=None, minimum_nc=None, noise_std_nc=None))

    def test_reject_verification_leaking_into_training(self):
        data = self.data['ordinary'][1]
        data['core']['observations'][0]['measurement_id'] = data['records'][-1]['measurement_id']
        self.write()
        with self.assertRaisesRegex(ValueError, 'verification measurements'):
            self.compare()

    def test_reject_cost_and_scan_result_corruption(self):
        for mutate, message in (
            (lambda d: d['cost'].update(attempted_points=1), 'cost'),
            (lambda d: d.update(verification_fit=d['verification_fit']*.5), 'emittance'),
            (lambda d: d['verification_charge']['ict2'].update(passed=False), 'charge decision'),
        ):
            with self.subTest(message=message):
                self.data = copy.deepcopy(self.archives)
                mutate(self.data['ordinary'][1]); self.write()
                with self.assertRaisesRegex(ValueError, message):
                    self.compare()

    def test_reject_changed_contract_even_when_individually_valid(self):
        contract, data = self.data['physics_mean']
        contract['config']['max_minutes'] += 1
        data['config'] = copy.deepcopy(contract['config'])
        data['config_fingerprint'] = fingerprint(data['config'])
        data['objective_fingerprint'] = _objective(contract).fingerprint
        data['core']['objective_fingerprint'] = data['objective_fingerprint']
        self.write()
        with self.assertRaisesRegex(ValueError, r'contracts differ.*config\.max_minutes'):
            self.compare()

    def test_initial_readback_difference_identifies_the_field(self):
        self.data['physics_mean'][1]['initial']['exposure'] = 1.
        self.data['ordinary'][1]['initial']['exposure'] = 2.
        self.write()
        report = self.compare()
        self.assertFalse(report['pairing_passed'])
        self.assertFalse(report['pairing_checks']['same_initial_settings'])
        self.assertEqual(report['initial_settings_differences'], ['initial.exposure'])

    def test_keep_early_stop_without_counting_it_as_success(self):
        data = self.data['ordinary'][1]
        data['records'] = [r for r in data['records'] if r['phase'] != 'verification']
        data['cost']['attempted_points'] = len(data['records'])
        data.update(status='no_valid_recommendation', phase='search', verification_fit=None,
                    verification_charge={}, confirmed_improvement=False, recommendation=None)
        self.write()
        report = self.compare()
        self.assertTrue(report['pairing_passed'])
        self.assertEqual(report['runs']['ordinary']['status'], 'no_valid_recommendation')
        self.assertFalse(report['runs']['ordinary']['complete_scans']['verification'])
        self.assertEqual(report['runs']['ordinary']['measurements']['attempted_points'], 19)

    def test_detect_uncommitted_checkpoint_in_finished_run(self):
        data = self.data['ordinary'][1]
        data['core']['observations'].pop()
        # Journal replay can recover this after a crash, but a finished benchmark
        # must not silently claim the original checkpoint was fully committed.
        self.write()
        with self.assertRaisesRegex(ValueError, 'incomplete scans or numerical commits'):
            audit_run(self.root/'ordinary')

    def test_changed_initial_query_is_reported_as_unpaired(self):
        data = self.data['physics_mean'][1]
        record = next(r for r in data['records'] if r['phase'] == 'search')
        record['current_a'][0] = .4
        observation = next(r for r in data['core']['observations']
                           if r['measurement_id'] == record['measurement_id'])
        observation['current_a'] = [.4]
        self.write()
        report = self.compare()
        self.assertFalse(report['pairing_passed'])
        self.assertFalse(report['pairing_checks']['same_initial_queries'])

    def test_improvement_flag_must_match_recomputed_outcome(self):
        data = self.data['ordinary'][1]
        data['confirmed_improvement'] = not data['confirmed_improvement']
        self.write()
        with self.assertRaisesRegex(ValueError, 'outcome disagrees'):
            self.compare()

    def test_verification_cannot_precede_search(self):
        records = self.data['ordinary'][1]['records']
        records.insert(0, records.pop())
        self.write()
        with self.assertRaisesRegex(ValueError, 'phases are out of order'):
            self.compare()


if __name__ == '__main__':
    unittest.main()
