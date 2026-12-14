"""Independent native moments must detect biases hidden by a good scan fit."""
import copy
import unittest

import numpy as np

from scripts.analyze_emit_multipoint_scan import analyze_scan
from scripts.run_emit_multipoint_model import scan_entrance_statistics
from half_linac.src.shared.beam_matrix import normalized_emittance


class ModelScanTests(unittest.TestCase):
    def scan(self):
        covariance = np.array([[4e-6, 1e-7], [1e-7, 9e-8]])
        geometric = float(np.sqrt(np.linalg.det(covariance)))*1e6
        entrance = dict(s_m=2., energy_mev=150.,
                        native_geometric_mm_mrad=dict(x=geometric, y=geometric),
                        native_normalized_mm_mrad={p: normalized_emittance(geometric, 150.) for p in ('x', 'y')})
        samples = []
        for k1 in np.linspace(-2, 2, 9):
            rows = dict(x=[1-k1, 2.], y=[1+k1, 2.])
            samples.append(dict(k1=k1, status='complete', scan_entrance=copy.deepcopy(entrance),
                                scan_optics=dict(sequence='ent2exit', energy_mev=150., rows=rows),
                                widths_mm={p: float(np.sqrt(np.asarray(r)@covariance@r))*1e3 for p, r in rows.items()},
                                charge_proxies_nc=dict(ict1=.4, ict2=.3)))
        return dict(schema='half_multipoint_model_samples_v1', usage='algorithm_test_only', status='complete',
                    width_method='RMS moments', quad='Q', screen='P', samples=samples)

    def test_exact_scan_and_native_normalization(self):
        report = analyze_scan(self.scan())
        self.assertTrue(report['agreement_within_tolerance'])
        for plane in report['planes'].values():
            self.assertAlmostEqual(plane['relative_error'], 0.)
            self.assertTrue(plane['sampled_minimum_inside_range'])
            self.assertAlmostEqual(plane['native_normalized_mm_mrad'], plane['native_geometric_times_beta_gamma_mm_mrad'])

    def test_good_width_fit_does_not_hide_emittance_bias_or_charge_variation(self):
        scan = self.scan()
        for sample in scan['samples']:
            sample['widths_mm']['x'] *= 1.1
        scan['samples'][0]['charge_proxies_nc']['ict2'] = .1
        report = analyze_scan(scan)
        self.assertFalse(report['agreement_within_tolerance'])
        self.assertAlmostEqual(report['planes']['x']['relative_error'], .21)
        self.assertLess(report['planes']['x']['max_abs_width_residual_mm'], 1e-10)
        self.assertAlmostEqual(report['charge_proxies']['ict2']['span_nc'], .2)

    def test_incomplete_mixed_observable_and_changed_entrance_rejected(self):
        for change in ('status', 'width', 'energy', 'moments', 'duplicates'):
            scan = self.scan()
            if change == 'status': scan['samples'][-1]['status'] = 'failed'
            elif change == 'width': scan['width_method'] = 'Gaussian fit'
            elif change == 'energy': scan['samples'][-1]['scan_optics']['energy_mev'] = 50.
            elif change == 'moments': scan['samples'][-1]['scan_entrance']['native_geometric_mm_mrad']['x'] *= 2
            else: scan['samples'][-1]['k1'] = scan['samples'][0]['k1']
            with self.subTest(change=change), self.assertRaises(ValueError):
                analyze_scan(scan)

    def test_unidentifiable_scan_is_reported_without_clipping_or_json_infinity(self):
        scan = self.scan()
        for sample in scan['samples']:
            sample['scan_optics']['rows']['x'] = [1., 2.]
        report = analyze_scan(scan)
        self.assertFalse(report['agreement_within_tolerance'])
        self.assertIsNone(report['planes']['x']['condition_number'])
        self.assertNotIn('reconstructed_normalized_mm_mrad', report['planes']['x'])

    def test_native_statistics_use_exact_position_and_reject_ambiguous_boundary(self):
        view = dict(elements=[dict(name='Q', s=2.)], curves={})
        for label, unit in [('Kinetic Energy', 'MeV'), ('Normalized Emittance', 'mm·mrad'), ('Geometric Emittance', 'mm·mrad')]:
            view['curves'][label] = dict(s=[0., 2., 2., 3.], x=[50., 150., 150., 200.], y=[1., 2., 2., 3.], unit=unit)
        self.assertEqual(scan_entrance_statistics(view, 'Q')['energy_mev'], 150.)
        view['curves']['Kinetic Energy']['x'][2] = 151.
        with self.assertRaisesRegex(ValueError, 'Ambiguous'):
            scan_entrance_statistics(view, 'Q')
