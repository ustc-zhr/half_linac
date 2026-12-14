"""Measurement/virtual parity, physical recovery, accounting and replay guards."""
from dataclasses import replace
import copy
import json
import unittest

import numpy as np

from repo_bootstrap import ensure_repo_import_path
ensure_repo_import_path(__file__)
from half_linac.src.apps.emit_measure.algorithms.multipoint_bax import Config, Domain, make_scan_objective
from half_linac.src.apps.emit_measure.algorithms.multipoint_bax.measurement_scan import AdaptiveMeasurementScan


def setup(target='xy', same_planes=False, **config_changes):
    domain = Domain((2., -4.), (6., -1.), (-3., 3.), 135., target)
    def transport(k1, plane):
        sign = 1 if same_planes or plane == 'x' else -1
        return np.column_stack([1-sign*np.asarray(k1)*.15*2, np.full(len(k1), 2.)])
    objective = make_scan_objective(domain, transport, transport_id='measurement-scan-analytic',
        config=Config(scan_backend='adaptive_pyemittance', max_relative_emittance_error=.7, **config_changes))
    # Known, positive-definite covariance in mm/mrad conventions; det = .01².
    moments = np.array([[.015, -.002], [-.002, .0104/1.5]])
    def path(points, plane):
        rows = transport(-3+6*np.asarray(points)[:, -1], plane)
        return np.sqrt(np.einsum('ni,ij,nj->n', rows, moments, rows))
    return objective, {p: (lambda points, p=p: path(points, p)) for p in domain.planes}


def run(scan, paths):
    requests = []
    while (request := scan.next_request()) is not None:
        requests.append(request)
        scan.observe(request, {p: float(path(np.array([request.coordinate]))[0]) for p, path in paths.items()})
    return requests


class MeasurementScanTests(unittest.TestCase):
    def test_known_physics_and_virtual_execution_match_for_all_targets(self):
        for target in ('x', 'y', 'xy'):
            with self.subTest(target=target):
                objective, paths = setup(target)
                scan = objective.measurement_scan([.2, .8])
                requests = run(scan, paths)
                self.assertEqual(scan.summary()['status'], 'complete')
                self.assertEqual(scan.attempts, 10+10*len(target))
                np.testing.assert_allclose(scan.summary()['emittance_mm_mrad'], .01*objective.beta_gamma, rtol=1e-12)
                virtual = objective.scans(paths, [[.2, .8]])[0]
                trace = objective.execution_coordinates(paths, [[.2, .8]])
                np.testing.assert_array_equal([r.coordinate for r in requests], trace)
                for p in target:
                    np.testing.assert_allclose(scan.fits()[p].emittance_mm_mrad, virtual['planes'][p]['fit'].emittance_mm_mrad, rtol=1e-12)
                    np.testing.assert_allclose(scan.fits()[p].relative_error, virtual['planes'][p]['fit'].relative_error, rtol=1e-12)
                for request in requests:
                    np.testing.assert_allclose(objective.domain.normalize(request.current, request.k1), request.coordinate, atol=1e-16)

    def test_repeated_coordinates_are_separate_attempts_and_distinct_readings(self):
        objective, paths = setup(same_planes=True)
        scan = objective.measurement_scan([.2, .8])
        requests = []
        while (request := scan.next_request()) is not None:
            requests.append(request)
            widths = {p: float(path(np.array([request.coordinate]))[0]) for p, path in paths.items()}
            # Same fine coordinates, but independent second-plane measurements.
            if request.plane == 'y':
                widths['y'] *= 1.01
            scan.observe(request, widths)
        self.assertEqual(scan.attempts, 30)
        np.testing.assert_array_equal([r.k1 for r in requests[10:20]], [r.k1 for r in requests[20:30]])
        self.assertAlmostEqual(scan.fits()['y'].emittance_mm_mrad/scan.fits()['x'].emittance_mm_mrad, 1.01**2)

    def test_round_trip_at_every_measurement_preserves_next_request_and_cost(self):
        objective, paths = setup()
        reference = objective.measurement_scan([.2, .8])
        expected = run(reference, paths)
        scan = objective.measurement_scan([.2, .8])
        for index, request in enumerate(expected):
            scan = AdaptiveMeasurementScan.from_checkpoint(objective, json.loads(json.dumps(scan.to_checkpoint(), allow_nan=False)))
            self.assertEqual(scan.attempts, index)
            self.assertEqual(scan.next_request(), request)
            self.assertEqual(scan.next_request(), request)
            scan.observe(request, {p: float(path(np.array([request.coordinate]))[0]) for p, path in paths.items()})
        self.assertEqual(scan.summary(), reference.summary())
        restored = AdaptiveMeasurementScan.from_checkpoint(objective, json.loads(json.dumps(scan.to_checkpoint())))
        self.assertIsNone(restored.next_request())
        self.assertEqual(restored.summary(), scan.summary())

    def test_bad_measurements_count_once_and_cannot_be_retried_silently(self):
        objective, _ = setup()
        for widths in (None, {}, {'x': 1.}, {'x': -1., 'y': 1.}, {'x': np.nan, 'y': 1.}, {'x': 0., 'y': 1.}):
            with self.subTest(widths=widths):
                scan = objective.measurement_scan([.2, .8])
                request = scan.next_request()
                scan.observe(request, widths)
                self.assertEqual(scan.attempts, 1)
                self.assertEqual(scan.summary()['status'], 'measurement_failed')
                self.assertIsNone(scan.next_request())
                with self.assertRaises(ValueError):
                    scan.observe(request, {'x': 1., 'y': 1.})
                restored = AdaptiveMeasurementScan.from_checkpoint(objective, json.loads(json.dumps(scan.to_checkpoint(), allow_nan=False)))
                self.assertEqual(restored.summary(), scan.summary())
        scan = objective.measurement_scan([.2, .8])
        scan.observe(scan.next_request(), error='interrupted after device motion')
        self.assertEqual(scan.attempts, 1)
        self.assertIsNone(scan.next_request())

    def test_invalid_plane_range_preserves_failure_and_scans_other_plane(self):
        objective, paths = setup()
        paths['x'] = lambda points: np.ones(len(points))
        scan = objective.measurement_scan([.2, .8])
        requests = run(scan, paths)
        self.assertEqual(scan.attempts, 20)
        self.assertEqual(scan.summary()['status'], 'fit_failed')
        self.assertIsNone(scan.summary()['emittance_mm_mrad'])
        self.assertEqual(scan.fits()['x'].status, 'flat_or_linear_scan')
        self.assertEqual(scan.fits()['y'].status, 'ok')
        np.testing.assert_array_equal([r.coordinate for r in requests], objective.execution_coordinates(paths, [[.2, .8]]))

    def test_replay_rejects_stale_requests_changed_plan_and_changed_protocol(self):
        objective, paths = setup()
        scan = objective.measurement_scan([.2, .8])
        request = scan.next_request()
        with self.assertRaises(ValueError):
            scan.observe(replace(request, k1=request.k1+.1), {'x': 1., 'y': 1.})
        self.assertEqual(scan.attempts, 0)
        run(scan, paths)
        original = scan.to_checkpoint()
        mutations = [lambda p: p['records'][11]['request'].update(k1=0.),
                     lambda p: p['records'][0]['widths_mm'].update(x=10.),
                     lambda p: p['records'].append(copy.deepcopy(p['records'][-1])),
                     lambda p: p.update(current=[.3, .8]),
                     lambda p: p.update(schema='unknown')]
        for mutate in mutations:
            payload = copy.deepcopy(original)
            mutate(payload)
            with self.subTest(mutation=mutate), self.assertRaises(ValueError):
                AdaptiveMeasurementScan.from_checkpoint(objective, payload)
        other, _ = setup(virtual_scan_points=19)
        with self.assertRaises(ValueError):
            AdaptiveMeasurementScan.from_checkpoint(other, original)
        for domain in (replace(objective.domain, energy_mev=50.),
                       replace(objective.domain, current_high=(7., -1.))):
            other = make_scan_objective(domain, objective._transport, transport_id='measurement-scan-analytic',
                config=Config(scan_backend='adaptive_pyemittance', max_relative_emittance_error=.7))
            self.assertEqual(other.fingerprint, objective.fingerprint)
            with self.subTest(domain=domain), self.assertRaises(ValueError):
                AdaptiveMeasurementScan.from_checkpoint(other, original)
        controlled = make_scan_objective(objective.domain, objective._transport, transport_id='other',
                                         config=Config(scan_backend='adaptive_controlled'))
        with self.assertRaises(ValueError):
            controlled.measurement_scan([.2, .8])


if __name__ == '__main__':
    unittest.main()
