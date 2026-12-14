"""Independent covariance recovery and held-out model interpolation checks."""
from dataclasses import replace
import copy
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

import numpy as np

from repo_bootstrap import ensure_repo_import_path
ROOT = ensure_repo_import_path(__file__)
from half_linac.src.apps.emit_measure.algorithms.multipoint_bax import FrozenTransportPrior
from half_linac.src.apps.emit_measure.multipoint_prior_builder import (
    PriorBuildLimits, build_prior_from_export, fit_reference_covariance, synthetic_export,
)


def calibration(covariance, rows=None):
    rows = np.random.default_rng(891).normal(size=(50, 4)) if rows is None else rows
    return [dict(measurement_id=f'pre-run-{i}', row=r.tolist(),
                 width_mm=float(1000*np.sqrt(r@covariance@r)), error_mm=.001)
            for i, r in enumerate(rows)]


class PriorBuilderTests(unittest.TestCase):
    def test_full_reference_fit_recovers_coupling_and_known_error_covariance(self):
        factor = np.array([[1., 0., 0., 0.], [.1, 1.2, 0., 0.],
                           [.2, -.3, .8, 0.], [.1, .15, -.2, 1.1]])*1e-4
        expected = factor@factor.T
        data = calibration(expected)
        actual, report = fit_reference_covariance(data)
        np.testing.assert_allclose(actual, expected, rtol=1e-11, atol=1e-22)
        self.assertEqual(report['rank'], 10)
        self.assertEqual(report['degrees_of_freedom'], 40)
        pairs = report['parameter_order']
        design = np.array([[r['row'][i]*r['row'][j]*(1 if i == j else 2) for i, j in pairs] for r in data])
        errors = np.array([2*r['width_mm']*r['error_mm']*1e-6 for r in data])
        expected_error = np.linalg.inv(design.T@np.diag(errors**-2)@design)
        np.testing.assert_allclose(report['parameter_covariance_mks'], expected_error, rtol=1e-11)

    def test_unidentifiable_cross_plane_moments_require_explicit_assumption(self):
        rows = np.random.default_rng(12).normal(size=(40, 4))
        rows[:20, 2:] = 0; rows[20:, :2] = 0
        covariance = np.diag([1e-8, 2e-8, 3e-8, 4e-8])
        data = calibration(covariance, rows)
        with self.assertRaisesRegex(ValueError, 'identify|rank deficient'):
            fit_reference_covariance(data)
        actual, report = fit_reference_covariance(data, structure='block_diagonal')
        np.testing.assert_allclose(actual, covariance, atol=1e-21)
        self.assertIn('zero inter-plane', ' '.join(report['assumptions']))

    def test_nonphysical_fit_and_inconsistent_measurements_are_rejected(self):
        rows = np.random.default_rng(14).normal(size=(40, 4)); rows[:, 1] += 5
        invalid = np.diag([-1e-10, 2e-8, 3e-8, 4e-8])
        with self.assertRaisesRegex(ValueError, 'positive definite'):
            fit_reference_covariance(calibration(invalid, rows))
        data = calibration(np.eye(4)*1e-8)
        data[0]['width_mm'] *= 1.5
        with self.assertRaisesRegex(ValueError, 'inconsistent|positive definite'):
            fit_reference_covariance(data)
        data = calibration(np.eye(4)*1e-8)
        data[0]['measurement_id'] = data[1]['measurement_id']
        with self.assertRaisesRegex(ValueError, 'unique'):
            fit_reference_covariance(data)

    def test_export_build_and_embedded_reference_fit(self):
        export = synthetic_export()
        original = copy.deepcopy(export)
        prior, report = build_prior_from_export(export)
        self.assertEqual(export, original)
        self.assertEqual(FrozenTransportPrior.from_dict(prior.to_dict()).fingerprint, prior.fingerprint)
        for plane in report['interpolation_validation']['planes'].values():
            self.assertLess(plane['max_relative_width_error'], .005)
        self.assertEqual(report['interpolation_validation']['covered_cells'], 32)
        reference = export['reference_beam']
        covariance = np.asarray(reference.pop('covariance_mks'))
        reference['measurements'] = calibration(covariance)
        prior, report = build_prior_from_export(export)
        self.assertEqual(report['reference_fit']['rank'], 10)
        self.assertEqual(prior.to_dict()['provenance']['reference_fit'], report['reference_fit'])

    def test_legacy_export_remains_available_for_offline_analysis(self):
        export = synthetic_export(); del export['operating_conditions']
        prior, report = build_prior_from_export(export)
        self.assertIsNone(report['operating_conditions'])
        self.assertNotIn('operating_conditions', prior.to_dict()['provenance'])

    def test_validation_rejects_coarse_grid_nodes_missing_cells_and_wrong_units(self):
        base = synthetic_export()
        cases = []
        coarse = copy.deepcopy(base)
        coarse['axes_normalized'][0] = [0., 1.]
        for p in ('x', 'y'):
            coarse['rows'][p] = [coarse['rows'][p][0], coarse['rows'][p][-1]]
        cases.append((coarse, 'exceeds tolerance'))
        nodes = copy.deepcopy(base)
        nodes['validation'][0] = dict(current_a=[0.], k1=-1., rows={p: base['rows'][p][0][0] for p in ('x', 'y')})
        cases.append((nodes, 'grid nodes'))
        missing = copy.deepcopy(base); missing['validation'].pop()
        cases.append((missing, 'every interpolation cell'))
        duplicate = copy.deepcopy(base); duplicate['validation'][0] = duplicate['validation'][1]
        cases.append((duplicate, 'Duplicate'))
        units = copy.deepcopy(base); units['units']['screen_width'] = 'm'
        cases.append((units, 'units'))
        mismatched = copy.deepcopy(base); mismatched['reference_beam']['reference_point'] = 'other entrance'
        cases.append((mismatched, 'reference source'))
        future = copy.deepcopy(base); future['reference_beam']['purpose'] = 'optimization_verification'
        cases.append((future, 'pre-optimization'))
        budget = replace(PriorBuildLimits(), max_grid_nodes=10)
        with self.assertRaisesRegex(ValueError, 'node budget'):
            build_prior_from_export(base, limits=budget)
        for export, message in cases:
            with self.subTest(message=message), self.assertRaisesRegex(ValueError, message):
                build_prior_from_export(export)

    def test_cli_writes_reviewable_bundle_and_never_overwrites(self):
        with tempfile.TemporaryDirectory() as directory:
            export = Path(directory)/'export.json'; output = Path(directory)/'prior'
            command = [sys.executable, str(ROOT/'scripts/build_emit_multipoint_prior.py'), str(export)]
            result = subprocess.run(command+['--example'], capture_output=True, text=True)
            self.assertEqual(result.returncode, 0, result.stderr)
            result = subprocess.run(command+['--output', str(output)], capture_output=True, text=True)
            self.assertEqual(result.returncode, 0, result.stderr)
            prior = FrozenTransportPrior.from_dict(json.loads((output/'prior.json').read_text()))
            self.assertEqual(prior.to_dict()['provenance']['machine_id'], 'synthetic_example')
            report = json.loads((output/'report.json').read_text())
            self.assertEqual(report['prior_fingerprint'], prior.fingerprint)
            original = (output/'prior.json').read_bytes()
            result = subprocess.run(command+['--output', str(output)], capture_output=True, text=True)
            self.assertNotEqual(result.returncode, 0)
            self.assertEqual((output/'prior.json').read_bytes(), original)

    def test_generated_prior_runs_through_injected_machine_framework_and_reload(self):
        import test_multipoint_framework as framework_tests
        from half_linac.src.apps.emit_measure.multipoint_framework import load_multipoint_experiment
        fixture = framework_tests.FrameworkTests(); fixture.setUp()
        self.addCleanup(fixture.doCleanups)
        export = synthetic_export()
        export['domain'].update(current_high=[2.], target='x')
        export['identity'].update(machine_id='half', variables=['SS01'], quad='QT02', screen='PRF07',
                                  source='injected device test only; not a HALF model')
        export['operating_conditions'] = fixture.conditions
        del export['rows']['y']
        for sample in export['validation']:
            sample['current_a'][0] *= 2
            del sample['rows']['y']
        prior, _ = build_prior_from_export(export)
        fixture.config = replace(fixture.config, model_mode='physics_mean')
        workflow = fixture.build(physics_prior=prior)
        result = workflow.run()
        self.assertEqual(result['status'], 'completed', result['error'])
        self.assertEqual(result['restoration_status'], 'succeeded')
        loaded = load_multipoint_experiment(fixture.context, fixture.directory, machine_options=fixture.options)
        self.assertEqual(loaded.physics_prior.fingerprint, prior.fingerprint)
        self.assertEqual(loaded.core.to_checkpoint(), workflow.core.to_checkpoint())


if __name__ == '__main__':
    unittest.main()
