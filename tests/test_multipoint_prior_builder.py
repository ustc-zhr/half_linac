"""Independent covariance recovery and held-out model interpolation checks."""
from dataclasses import replace
import copy
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch

import numpy as np

from repo_bootstrap import ensure_repo_import_path
ROOT = ensure_repo_import_path(__file__)
from half_linac.src.apps.emit_measure.algorithms.multipoint_bax import FrozenTransportPrior
from half_linac.src.apps.emit_measure.algorithms.multipoint_bax.physics_prior import require_offline_prior
from half_linac.src.apps.emit_measure.multipoint_noise import export_template
from half_linac.src.apps.emit_measure.multipoint_prior_builder import (
    PriorBuildLimits, bind_repeat_reference, build_prior_from_export, fit_reference_covariance, synthetic_export,
)
from scripts.validate_emit_multipoint_prior_holdout import holdout_from_repeat_windows, validate_holdout


def calibration(covariance, rows=None):
    rows = np.random.default_rng(891).normal(size=(50, 4)) if rows is None else rows
    return [dict(measurement_id=f'pre-run-{i}', row=r.tolist(),
                 width_mm=float(1000*np.sqrt(r@covariance@r)), error_mm=.001)
            for i, r in enumerate(rows)]


def linked_reference_export():
    export = synthetic_export()
    reference = export['reference_beam']
    covariance = np.asarray(reference.pop('covariance_mks'))
    points = [dict(current_a=[export['axes_normalized'][0][i]], k1=-1.+j,
                   rows={plane: export['rows'][plane][i][j] for plane in ('x', 'y')})
              for i in (0, 8, 16) for j in range(3)]
    points.extend(export['validation'][i] for i in (3, 28))
    measurements = []
    for i, point in enumerate(points):
        for plane, row_values in point['rows'].items():
            row = np.asarray(row_values)
            measurements.append(dict(measurement_id=f'calibration-{i}-{plane}', observation_id=f'calibration-{i}',
                current_a=list(point['current_a']), k1=point['k1'], plane=plane,
                width_mm=float(1000*np.sqrt(row@covariance@row)), error_mm=.001))
    measurements.append(calibration(covariance)[0])
    reference.update(structure='block_diagonal', measurements=measurements)
    return export, covariance


def reference_windows():
    model, covariance = linked_reference_export()
    model['operating_conditions']['checks'] = [
        dict(element_id='RF', channel='phase', value=15., absolute_tolerance=.01, units='native_pv')]
    identity = model['identity']
    binding = dict(element_id='RF', channel='phase', pv='synthetic:phase')
    contract = dict(machine_id=identity['machine_id'], variables=[dict(element_id=v) for v in identity['variables']],
        domain=model['domain'], backend='synthetic', exposure_pv=None, solenoid_settle=0., model_checks={},
        operating_conditions=dict(spec=model['operating_conditions'], bindings=[binding]),
        measurement_contract=dict(quad=identity['quad'], screen=identity['screen'],
            measurement=dict(method='Gaussian', samples=3, freshness='timed_unverified')))
    capture = export_template(contract, None)
    capture.update(source='synthetic reference capture', capture_status='completed')
    points = {}
    for item in model['reference_beam'].pop('measurements')[:-1]:
        points.setdefault((tuple(item['current_a']), item['k1']), {})[item['plane']] = item['width_mm']
    for g, ((current, k1), widths) in enumerate(points.items()):
        snapshot = dict(exposure=None, current_a=list(current), scan_k1=k1,
                        operating_condition_values={'synthetic:phase': 15.})
        windows = []
        for i in range(10):
            offset = (i-4.5)*.0001
            frames = [dict(sigx=widths['x']+offset, sigy=widths['y']+offset,
                           quality={p: {'usable': True} for p in widths}) for _ in range(3)]
            windows.append(dict(id=f'{g}-{i}', started_at=1000+100*g+3*i, finished_at=1001+100*g+3*i,
                readback_start=copy.deepcopy(snapshot), readback_end=copy.deepcopy(snapshot),
                point=dict(k1=k1, method='Gaussian', frames=frames)))
        capture['groups'].append(dict(current_a=list(current), k1=k1, windows=windows))
    return model, capture, covariance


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

    def test_reference_coordinates_link_grid_and_exact_off_grid_rows(self):
        export, covariance = linked_reference_export()
        before = copy.deepcopy(export)
        prior, report = build_prior_from_export(export)
        self.assertEqual(export, before)
        np.testing.assert_allclose(prior.to_dict()['covariance_mks'], covariance, atol=1e-20)
        self.assertEqual(report['reference_fit']['row_sources'], dict(explicit=1, grid=18, validation=4))
        self.assertEqual(len(report['reference_fit']['observation_ids']), 11)
        self.assertEqual(report['reference_fit']['rank'], 6)
        for changes, reason in ((dict(current_a=[.1234]), 'no exact exported transport row'),
                                (dict(plane='z'), 'target planes')):
            bad = copy.deepcopy(export)
            bad['reference_beam']['measurements'][0].update(changes)
            with self.subTest(reason=reason), self.assertRaisesRegex(ValueError, reason):
                build_prior_from_export(bad)

    def test_reference_windows_cli_preserves_ids_and_refuses_reuse_for_holdout(self):
        export, capture, covariance = reference_windows()
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            model_path, capture_path, output = root/'model.json', root/'repeat_windows.json', root/'prior'
            model_path.write_text(json.dumps(export))
            capture_path.write_text(json.dumps(capture))
            command = [sys.executable, str(ROOT/'scripts/build_emit_multipoint_prior.py'), str(model_path),
                       '--reference-repeat-windows', str(capture_path), '--output', str(output)]
            result = subprocess.run(command, capture_output=True, text=True)
            self.assertEqual(result.returncode, 0, result.stderr)
            prior = FrozenTransportPrior.from_dict(json.loads((output/'prior.json').read_text()))
            report = json.loads((output/'report.json').read_text())['reference_fit']
            np.testing.assert_allclose(prior.to_dict()['covariance_mks'], covariance, atol=1e-20)
            self.assertEqual(report['measurement_count'], 22)
            self.assertEqual(report['row_sources'], dict(explicit=0, grid=18, validation=4))
            acquisition = report['repeat_window_acquisition']
            self.assertEqual(acquisition['window_count'], 110)
            self.assertEqual(acquisition['setting_count'], 11)
            self.assertEqual(acquisition['window_intervals_s'][0], [1000., 1001.])
            self.assertEqual(set(acquisition['capture_fingerprints']), {capture['source']})
            self.assertEqual(len(report['observation_ids']), 110)
            linked = json.loads((output/'transport_export.json').read_text())
            measurement = linked['reference_beam']['measurements'][0]
            self.assertEqual(len(measurement['observation_ids']), 10)
            self.assertAlmostEqual(measurement['error_mm'], np.std((np.arange(10)-4.5)*.0001, ddof=1))
            with self.assertRaisesRegex(ValueError, 'algorithm.test|offline'):
                require_offline_prior(prior, 'real')
            with self.assertRaisesRegex(ValueError, 'already used in the reference fit'):
                validate_holdout(prior, holdout_from_repeat_windows(prior, [capture]))
            renamed = dict(capture, source='renamed capture', groups=capture['groups'][:1])
            with self.assertRaisesRegex(ValueError, 'overlaps an acquisition window used in the reference fit'):
                validate_holdout(prior, holdout_from_repeat_windows(prior, [renamed]))

    def test_reference_windows_reject_incompatible_input(self):
        export, capture, covariance = reference_windows()
        with self.assertRaisesRegex(ValueError, 'Remove the supplied covariance'):
            model = copy.deepcopy(export)
            model['reference_beam']['covariance_mks'] = covariance.tolist()
            bind_repeat_reference(model, [capture])
        with self.assertRaisesRegex(ValueError, 'energy differs'):
            changed = copy.deepcopy(capture)
            changed['context']['domain']['energy_mev'] += 1.
            bind_repeat_reference(export, [changed])
        with self.assertRaisesRegex(ValueError, 'operating_readbacks_end.*condition changed'):
            changed = copy.deepcopy(capture)
            changed['groups'][0]['windows'][0]['readback_end']['operating_condition_values']['synthetic:phase'] += 1.
            bind_repeat_reference(export, [changed])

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
            self.assertEqual(prior.to_dict()['provenance']['usage'], 'algorithm_test_only')
            report = json.loads((output/'report.json').read_text())
            self.assertEqual(report['prior_fingerprint'], prior.fingerprint)
            original = (output/'prior.json').read_bytes()
            result = subprocess.run(command+['--output', str(output)], capture_output=True, text=True)
            self.assertNotEqual(result.returncode, 0)
            self.assertEqual((output/'prior.json').read_bytes(), original)

    def test_generated_prior_runs_through_injected_machine_framework_and_reload(self):
        import epics
        import test_multipoint_framework as framework_tests
        from half_linac.src.apps.emit_measure import multipoint_framework, multipoint_workflow
        fixture = framework_tests.FrameworkTests(); fixture.setUp()
        self.addCleanup(fixture.doCleanups)
        export, _ = linked_reference_export()
        export['domain'].update(current_high=[2.], target='x')
        export['identity'].update(machine_id='half', variables=['SS01'], quad='QT02', screen='PRF07',
                                  source='injected device test only; not a HALF model')
        export['operating_conditions'] = fixture.conditions
        del export['rows']['y']
        for sample in export['validation']:
            sample['current_a'][0] *= 2
            del sample['rows']['y']
        reference = export['reference_beam']
        reference['measurements'] = [m for m in reference['measurements'] if m.get('plane') == 'x' or 'row' in m]
        for measurement in reference['measurements']:
            if 'current_a' in measurement:
                measurement['current_a'] = [2.*measurement['current_a'][0]]
        prior, report = build_prior_from_export(export)
        self.assertEqual(report['reference_fit']['row_sources'], dict(explicit=1, grid=9, validation=2))
        fixture.config = replace(fixture.config, model_mode='physics_mean')
        with self.assertRaisesRegex(ValueError, 'offline algorithm tests only'):
            fixture.build(physics_prior=prior)
        self.assertFalse(fixture.fixture.reads or fixture.fixture.writes)

        def injected_only(candidate, backend):
            if candidate is None or candidate.fingerprint != prior.fingerprint:
                require_offline_prior(candidate, backend)

        def reject_epics(*args, **kwargs):
            raise AssertionError('This fixture uses injected device I/O')

        with patch.multiple(epics,caget=reject_epics,caput=reject_epics,PV=reject_epics), \
                patch.object(multipoint_framework,'require_offline_prior',injected_only), \
                patch.object(multipoint_workflow,'require_offline_prior',injected_only):
            workflow = fixture.build(physics_prior=prior)
            result = workflow.run()
        self.assertEqual(result['status'], 'completed', result['error'])
        self.assertEqual(result['restoration_status'], 'succeeded')
        loaded = multipoint_framework.load_multipoint_experiment(
            fixture.context,fixture.directory,machine_options=fixture.options)
        self.assertEqual(loaded.physics_prior.fingerprint, prior.fingerprint)
        self.assertEqual(loaded.core.to_checkpoint(), workflow.core.to_checkpoint())


if __name__ == '__main__':
    unittest.main()
