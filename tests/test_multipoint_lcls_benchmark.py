"""Offline comparison costs, failure handling and pinned public-model parity."""
from dataclasses import replace
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np

from scripts import benchmark_emit_multipoint_lcls as benchmark
from half_linac.src.apps.emit_measure.algorithms.multipoint_bax import Domain
from half_linac.src.apps.emit_measure.algorithms.multipoint_bax.benchmark import transport
from half_linac.src.apps.emit_measure.algorithms.multipoint_bax.measurement_scan import AdaptiveMeasurementScan
from half_linac.src.apps.emit_measure.algorithms.multipoint_bax.lcls_surrogate import (
    LCLSSurrogate, K1_PER_BDES, PINNED_FILES, WEIGHTS,
)


class AnalyticSource:
    usage = 'algorithm_test_only'
    provenance = {'usage': usage, 'source': 'analytic test fixture'}
    domain = Domain((0.,)*3, (1.,)*3, (-1.5, 1.5), 50., 'xy')
    transport = staticmethod(transport)

    def widths(self, coordinates):
        coordinates = np.asarray(coordinates)
        k1 = -1.5+3*coordinates[:, -1]
        scale = 1+np.sum((coordinates[:, :3]-.3)**2, axis=1)
        result = []
        for plane in ('x', 'y'):
            rows = self.transport(k1, plane)
            result.append(1000*np.sqrt(scale*(rows[:, 0]**2*2e-8+rows[:, 1]**2*3e-8)))
        return np.column_stack(result)


def config():
    return benchmark.experiment_config('paper_v5_adapted', base=benchmark.Config(
        posterior_samples=4, features=64, search_points=16, local_iterations=6,
        gp_restarts=1, gp_iterations=20, output_neighbors=2, path_support=12,
        noise_std_mm=.002, entropy_quadrature_order=4, information_qmc_samples=32))


class LCLSBenchmarkTests(unittest.TestCase):
    def test_bo_cost_replay_and_acquisition_after_three_random_scans(self):
        source = AnalyticSource()
        result = benchmark.run_case(source, method='bo', seed=8101, budget=150, config=config(), relative_noise=0)
        self.assertEqual(result['measurements'], 150)
        self.assertEqual(result['unused_budget'], 0)
        self.assertEqual([s['selection']['stage'] for s in result['search_scans']], ['initial']*3+['acquisition'])
        self.assertIsNone(result['checkpoint'])
        self.assertIsNotNone(result['verified_emittance'])
        objective = benchmark.make_scan_objective(source.domain, source.transport,
            transport_id='lcls-e2987abc-historical-thin-lens-v1', config=config())
        records = {r['measurement_id']: r for r in result['records']}
        scans = result['search_scans']+[result['verification']]
        all_ids = [i for s in scans for i in s['measurement_ids']]
        self.assertEqual(len(all_ids), len(set(all_ids)))
        self.assertEqual(set(all_ids), set(records))
        for scan in scans:
            replay = AdaptiveMeasurementScan.from_checkpoint(objective, scan['scan_checkpoint'])
            self.assertEqual(replay.summary()['emittance_mm_mrad'], scan['emittance_mm_mrad'])
            for identifier, archived in zip(scan['measurement_ids'], replay.records):
                row = records[identifier]
                self.assertEqual(row['widths_mm'], archived['widths_mm'])
                self.assertEqual(row['normalized_coordinate'], list(archived['request']['coordinate']))
                self.assertNotIn('charges_nc', row)

    def test_invalid_scans_are_billed_excluded_and_not_recommended(self):
        source = AnalyticSource()
        with patch.object(source, 'widths', side_effect=lambda x: np.full((len(x), 2), -1.)):
            result = benchmark.run_case(source, method='bo', seed=8101, budget=120, config=config(), relative_noise=0)
        # Each failed first query costs one. Stop when a full scan cannot fit.
        self.assertEqual(result['measurements'], 61)
        self.assertEqual(len(result['search_scans']), 61)
        self.assertIsNone(result['recommendation'])
        self.assertIsNone(result['verification'])
        self.assertTrue(all(s['emittance_mm_mrad'] is None for s in result['search_scans']))
        self.assertTrue(all(s['selection']['gp_training_scans'] == 0 for s in result['search_scans']))
        json.dumps(result, allow_nan=False)

    def test_failed_fit_excluded_from_gp_and_visited_points(self):
        scans = [dict(normalized_current=[.1]*3, emittance_mm_mrad=1.),
                 dict(normalized_current=[.5]*3, emittance_mm_mrad=None),
                 dict(normalized_current=[.9]*3, emittance_mm_mrad=2.)]
        point, selection = benchmark.bo_proposal(scans, 8101)
        self.assertEqual(selection['gp_training_scans'], 2)
        self.assertEqual(selection['stage'], 'acquisition')
        self.assertTrue(np.all((point >= 0) & (point <= 1)))
        self.assertGreater(min(np.linalg.norm(point-s['normalized_current']) for s in scans), 1e-6)

    def test_bax_independent_verification_does_not_enter_training(self):
        source = AnalyticSource()
        result = benchmark.run_case(source, method='bax', seed=8101, budget=40, config=config(), relative_noise=0)
        training = {r['measurement_id'] for r in result['checkpoint']['observations']}
        search = {r['measurement_id'] for r in result['records'] if r['phase'] == 'search'}
        verification = {r['measurement_id'] for r in result['records'] if r['phase'] == 'verification'}
        self.assertEqual(len(search), 10)
        self.assertEqual({s['measurement_id'] for s in result['selection_history']}, search)
        self.assertTrue(all(s['suggestion']['phase'] == 'initial' for s in result['selection_history']))
        self.assertEqual(training, search)
        self.assertFalse(training & verification)
        self.assertLessEqual(result['measurements'], 40)
        json.dumps(result, allow_nan=False)
        with self.assertRaises(ValueError):
            benchmark.run_case(source, method='bo', seed=8101, budget=119, config=config())
        with self.assertRaises(ValueError):
            benchmark.run_case(source, method='bax', seed=8101, budget=40,
                config=replace(config(), model_mode='physics_mean'))

    def test_pinned_hash_rejected_before_hdf5_parsing(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder)/WEIGHTS
            path.parent.mkdir()
            path.write_bytes(b'not a model')
            with self.assertRaisesRegex(ValueError, 'hash mismatch'):
                LCLSSurrogate(folder, np.ones(16))

    def test_published_widths_when_public_archive_is_available(self):
        root = Path(__file__).resolve().parents[1]
        archive = root/'runs/multipoint-bax/lcls_public_model_20261213'
        conditions = root/'runs/multipoint-bax/lcls_preflight_20261213/adaptive_protocol.json'
        if not conditions.exists() or not all((archive/n).exists() for n in PINNED_FILES):
            self.skipTest('Pinned public-model data is an optional offline artifact')
        reference = next(r['reference_simulation'] for r in json.loads(conditions.read_text())['reference_cases'] if r['name'] == 'historical')
        source = LCLSSurrogate(archive, reference)
        coordinate = source.domain.normalize((.4657, -.007063, -.01989), -3*K1_PER_BDES)
        np.testing.assert_allclose(source.widths(coordinate[None, :])[0], [.41913, .57913], rtol=0, atol=5e-6)
        self.assertEqual(source.provenance['reference_outside_marginal_bounds'], ['QE01:b1_gradient'])
        with self.assertRaises(ValueError):
            source.widths([[1.1, .5, .5, .5]])
        with self.assertRaises(ValueError):
            source.widths([[np.nan, .5, .5, .5]])


if __name__ == '__main__':
    unittest.main()
