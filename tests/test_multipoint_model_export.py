"""Archive assembly keeps grid data, independent checks and evaluator truth distinct."""
import copy
import unittest

import numpy as np

from scripts.export_emit_multipoint_model import assemble_export, merge_records
from scripts.compare_emit_multipoint_model import compare_current_interpolation
from half_linac.src.apps.emit_measure.multipoint_simulation_prior_builder import build_simulation_prior_from_export


class ModelExportTests(unittest.TestCase):
    def record(self, current, points):
        # A declared multiaffine width surface checks the interpolation contract.
        samples = [dict(k1=float(k), status='complete', widths_mm=dict(x=1+.1*current+.2*k, y=2+.2*current-.1*k),
                        charge_proxies_nc=dict(ict1=.4-.01*current, ict2=.3),
                        scan_entrance=dict(s_m=2., energy_mev=150., native_normalized_mm_mrad=dict(x=1., y=2.),
                                           native_geometric_mm_mrad=dict(x=.01, y=.02))) for k in points]
        return dict(currents=dict(SS01=current, SS02=5.), evidence=dict(samples_path=f'synthetic/{current}',
                    samples_sha256=str(current), model_code_sha256={'model': 'same'}, upstream={'timing_s': 1.}),
                    data=dict(schema='half_multipoint_model_samples_v1', usage='algorithm_test_only',
                              status='complete', width_method='RMS moments', quad='Q', screen='P',
                              lattice_sha256='lattice', source_snapshot={'sha256': 'snapshot'},
                              upstream_beam={'sha256': str(current), 'payload_sha256': str(current)},
                              handoff_sha256=str(current),
                              charge_definition='model survivor counts', samples=samples))

    def dataset(self):
        k = np.linspace(-1, 1, 9)
        return ([self.record(c, k) for c in (1., 2., 3.)],
                [self.record(c, (k[:-1]+k[1:])/2) for c in (1.5, 2.5)])

    def export(self, grid, validation):
        return assemble_export(grid, validation, variable='SS01', model_id='synthetic-test', energy_mev=150.)

    def test_export_build_and_continuous_queries(self):
        grid, held = self.dataset()
        original = copy.deepcopy((grid, held))
        export, diagnostics = self.export(list(reversed(grid)), held)
        prior, report = build_simulation_prior_from_export(export)
        self.assertEqual(prior.to_dict()['provenance']['usage'], 'algorithm_test_only')
        self.assertEqual(report['interpolation_validation']['covered_cells'], 16)
        point = prior.domain.normalize([1.78], .13)
        self.assertAlmostEqual(float(prior.plane('x')(point)[0]), 1+.178+.026)
        self.assertEqual([d['role'] for d in diagnostics['cases']], ['prior_grid']*3+['validation']*2)
        self.assertEqual((grid, held), original)
        self.assertNotIn('native_normalized_mm_mrad', str(export))

    def test_validation_values_do_not_enter_grid_and_bad_interpolation_still_fails(self):
        grid, held = self.dataset()
        before, _ = self.export(grid, held)
        held[0]['data']['samples'][0]['widths_mm']['x'] *= 2
        export, _ = self.export(grid, held)
        self.assertEqual(export['widths_mm'], before['widths_mm'])
        with self.assertRaisesRegex(ValueError, 'exceeds tolerance'):
            build_simulation_prior_from_export(export)

    def test_current_interpolation_is_separate_from_k1_interpolation(self):
        k1 = np.linspace(-1, 1, 9)
        grid = [self.record(c, k1) for c in (1., 2., 3.)]
        held = [self.record(c, k1) for c in (1.5, 2.5)]
        held[0]['data']['source_snapshot']['path'] = '/relocated/snapshot.json'
        result = compare_current_interpolation(grid, held, variable='SS01')
        self.assertTrue(result['passed_at_sampled_points'])
        self.assertEqual(result['covered_current_cells'], 2)
        held[0]['data']['samples'][0]['widths_mm']['x'] *= 1.2
        result = compare_current_interpolation(grid, held, variable='SS01')
        self.assertFalse(result['passed_at_sampled_points'])
        self.assertAlmostEqual(result['cells'][0]['planes']['x']['max_relative_error'], 1-1/1.2)
        with self.assertRaisesRegex(ValueError, 'every current cell'):
            compare_current_interpolation(grid, held[:1], variable='SS01')
        held[0]['data']['samples'][0]['k1'] = -.99
        with self.assertRaisesRegex(ValueError, 'K1 settings differ'):
            compare_current_interpolation(grid, held, variable='SS01')

    def test_merge_measured_batches_preserves_sources_and_selects_only_requested_nodes(self):
        first = self.record(1., [-1., 0., 1.])
        second = self.record(1., [-.5, 0., .5])
        second['evidence'].update(samples_path='synthetic/refinement', samples_sha256='refinement')
        original = copy.deepcopy([first, second])
        result = merge_records([first, second], k1_axis=[-1., -.5, 0., .5, 1.])
        self.assertEqual(len(result), 1)
        self.assertEqual([s['k1'] for s in result[0]['data']['samples']], [-1., -.5, 0., .5, 1.])
        self.assertEqual(len(result[0]['data']['samples'][2]['source_records']), 2)
        self.assertEqual(len(result[0]['evidence']['source_scans']), 2)
        selected = merge_records([first, second], k1_axis=[-1., 0., 1.])
        self.assertEqual(len(selected[0]['data']['samples']), 3)
        self.assertEqual([first, second], original)

    def test_merge_rejects_missing_nodes_conflicting_repeats_and_changed_beams(self):
        first = self.record(1., [-1., 0., 1.])
        with self.assertRaisesRegex(ValueError, 'not been measured'):
            merge_records([first], k1_axis=[-1., .25, 1.])
        second = copy.deepcopy(first)
        second['data']['samples'][1]['widths_mm']['x'] += .01
        with self.assertRaisesRegex(ValueError, 'Conflicting'):
            merge_records([first, second])
        second = copy.deepcopy(first)
        second['data']['upstream_beam']['payload_sha256'] = 'different'
        with self.assertRaisesRegex(ValueError, 'different beams'):
            merge_records([first, second])

    def test_mixed_sources_fixed_currents_duplicate_coordinates_and_leakage_rejected(self):
        for change in ('current', 'snapshot', 'model', 'method', 'failed', 'grid_axis', 'overlap', 'duplicate', 'energy', 'entrance'):
            grid, held = self.dataset()
            if change == 'current': held[0]['currents']['SS02'] = 6.
            elif change == 'snapshot': held[0]['data']['source_snapshot']['sha256'] = 'other'
            elif change == 'model': held[0]['evidence']['model_code_sha256']['model'] = 'changed'
            elif change == 'method': held[0]['data']['width_method'] = 'Gaussian fit'
            elif change == 'failed': held[0]['data']['samples'][0]['status'] = 'failed'
            elif change == 'grid_axis': grid[0]['data']['samples'].pop()
            elif change == 'overlap': held[0]['currents']['SS01'] = 1.
            elif change == 'duplicate': held[0]['data']['samples'][0]['k1'] = held[0]['data']['samples'][1]['k1']
            elif change == 'energy': held[0]['data']['samples'][0]['scan_entrance']['energy_mev'] = 50.
            else: held[0]['data']['samples'][0]['scan_entrance']['native_normalized_mm_mrad']['x'] = 3.
            with self.subTest(change=change), self.assertRaises(ValueError):
                self.export(grid, held)
