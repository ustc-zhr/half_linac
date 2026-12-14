"""Offline comparison must reject unpaired or corrupted experiment evidence."""
import copy
from dataclasses import asdict
import json
from pathlib import Path
import tempfile
import unittest

import test_multipoint_workflow as workflow_tests
from scripts.compare_emit_multipoint_experiments import audit_run, compare_runs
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
            for mode in ('ordinary', 'physics_mean'):
                workflow, _ = fixture.make(mode=mode, name=mode)
                contract = dict(schema=CONTRACT_SCHEMA, config=asdict(workflow.config),
                    domain=asdict(workflow.domain), scan_k1=workflow.objective.k1.tolist(),
                    projections={p: transport(workflow.objective.k1, p).tolist() for p in workflow.domain.planes})
                workflow.objective = _objective(contract)
                result = workflow.run()
                if result['status'] != 'completed':
                    raise AssertionError(result['error'])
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
        for run in report['runs'].values():
            self.assertEqual(run['measurements']['attempted_points'], 24)
            self.assertEqual(run['points_by_phase'], {'baseline': 5, 'search': 14, 'verification': 5})
            self.assertEqual(run['numerical_attempts'], 14)
            self.assertTrue(all(s['passed'] for s in run['verified_charge'].values()))
        self.assertEqual(before, {p: p.read_bytes() for p in self.root.rglob('*.json')})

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
        with self.assertRaisesRegex(ValueError, 'contracts differ'):
            self.compare()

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
