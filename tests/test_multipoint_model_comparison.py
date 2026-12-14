"""Pairing and wait semantics for existing model jobs; never run an engine."""
import copy
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

from scripts.compare_emit_multipoint_model import (
    USAGE, compare_samples, digest, save, terminal_inputs, validate_pair,
)


class ModelComparisonTests(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory(); self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name)
        self.cases = [self.root/'nominal', self.root/'probe']
        for case in self.cases:
            case.mkdir()
            save(case/'algorithm_test.json', dict(usage=USAGE, command='upstream', status='running',
                model_repository='/unused', model_code_sha256={}))

    def test_only_explicit_completion_allows_downstream(self):
        self.assertIsNone(terminal_inputs(self.cases))
        for state in ('failed', 'interrupted', 'prepared'):
            row = json.loads((self.cases[0]/'algorithm_test.json').read_text()); row['status'] = state
            save(self.cases[0]/'algorithm_test.json', row)
            with self.subTest(state=state), self.assertRaises((ValueError, RuntimeError)):
                terminal_inputs(self.cases)
        (self.cases[0]/'algorithm_test.json').write_text('{')
        self.assertIsNone(terminal_inputs(self.cases))

    def test_relocated_snapshot_requires_identical_model_content(self):
        for index, case in enumerate(self.cases):
            save(case/'algorithm_test.json', dict(usage=USAGE, command='upstream', status='complete',
                 model_repository=f'/checkout-{index}', model_code_sha256={'implementation': 'same'}))
        self.assertEqual(len(terminal_inputs(self.cases)), 2)
        record = json.loads((self.cases[1]/'algorithm_test.json').read_text())
        record['model_code_sha256']['implementation'] = 'different'
        save(self.cases[1]/'algorithm_test.json', record)
        with self.assertRaisesRegex(ValueError, 'same model implementation'):
            terminal_inputs(self.cases)

    def test_pair_checks_actual_model_inputs_and_declared_variable(self):
        for index, case in enumerate(self.cases):
            folder = case/'upstream/impact'; folder.mkdir(parents=True)
            for name in ('ImpactT.in', 'partcl.data'):
                (folder/name).write_text('same physical input')
            (folder/'1T2.T7').write_text(str(index))
            (case/'upstream/inputs.sha256').write_text('\n'.join('source-hash input/'+name for name in
                                                       ('1T2.T7', 'ImpactT.in', 'partcl.data')))
            (case/'upstream/ImpactTexe').write_text('same engine')
            save(case/'upstream/manifest.json', {'numerical_settings': {'sampling': 'original'}})
            save(case/'currents.json', {'SS01': 4.+index*.2, 'SS02': 5.})
        result = validate_pair(self.cases, 'SS01')
        self.assertEqual(result['different_input_files'], ['1T2.T7'])
        (self.cases[1]/'upstream/impact/partcl.data').write_text('different distribution')
        with self.assertRaises(ValueError): validate_pair(self.cases, 'SS01')

    def test_wait_timeout_does_not_stop_or_restart_solver(self):
        snapshot = self.root/'snapshot.json'; save(snapshot, {'offline': True})
        out = self.root/'report'
        hashes = [digest(p/'algorithm_test.json') for p in self.cases]
        result = subprocess.run([sys.executable, '-B', 'scripts/compare_emit_multipoint_model.py',
            '--nominal', str(self.cases[0]), '--probe', str(self.cases[1]), '--variable', 'SS01',
            '--snapshot', str(snapshot), '--output', str(out), '--k1', '1', '2'], capture_output=True, text=True)
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertEqual(json.loads((out/'status.json').read_text())['status'], 'waiting_timeout')
        self.assertEqual([digest(p/'algorithm_test.json') for p in self.cases], hashes)
        self.assertFalse((out/'nominal').exists())

    def test_scan_pair_preserves_width_method_and_reports_charge_k1_dependence(self):
        base = dict(usage=USAGE, status='complete', quad='QT02', screen='PRF07', width_method='RMS moments',
            source_snapshot={'sha256': 'same'}, lattice_sha256='same', charge_definition='model only', samples=[
                dict(k1=k, status='complete', widths_mm={'x': 1., 'y': 2.}, charge_proxies_nc={'ict1': .4, 'ict2': q})
                for k, q in ((1., .3), (2., .25))])
        probe = copy.deepcopy(base); probe['samples'][0]['widths_mm']['x'] = 1.2
        result = compare_samples(base, probe)
        self.assertAlmostEqual(result['samples'][0]['delta_widths_mm']['x'], .2)
        self.assertAlmostEqual(result['charge_k1_span_nc'][0]['ict2'], .05)
        probe['width_method'] = 'Gaussian fit'
        with self.assertRaises(ValueError): compare_samples(base, probe)
