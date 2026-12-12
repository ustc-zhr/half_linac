"""Independent physical, author-reference and execution-trace checks."""
from dataclasses import asdict, replace
import json
from pathlib import Path
import unittest

import numpy as np

from repo_bootstrap import ensure_repo_import_path
ensure_repo_import_path(__file__)
from half_linac.src.apps.emit_measure.algorithms.multipoint_bax import (
    Config, Domain, MultipointBAX, ScanObjective, make_scan_objective,
)
from half_linac.src.apps.emit_measure.algorithms.multipoint_bax.adaptive_scan import (
    adapted_range, weighted_fit,
)
from half_linac.src.apps.emit_measure.algorithms.multipoint_bax.benchmark import run_case, transport
from test_multipoint_bax import populate


class AdaptiveScanTests(unittest.TestCase):
    def setup_objective(self, target='xy', **changes):
        domain = Domain((0.,), (1.,), (-1.5,1.5), 50., target)
        config = Config(scan_backend='adaptive_pyemittance',posterior_samples=4,features=32,
                        search_points=8,local_starts=1,local_iterations=4,path_support=8,
                        output_neighbors=2,gp_restarts=1, **changes)
        return config, make_scan_objective(domain,transport,transport_id='test-transport',config=config)

    def physical_paths(self, objective):
        paths = {}
        for plane in objective.domain.planes:
            def path(points, plane=plane):
                rows = transport(-1.5+3*points[:,-1],plane)
                emit = .01*(1+(points[:,0]-.3)**2)
                return np.sqrt(emit*(1.5*rows[:,0]**2-.4*rows[:,0]*rows[:,1]+1.04/1.5*rows[:,1]**2))
            paths[plane] = path
        return paths

    def test_matches_pinned_author_range_and_weighted_fit_outputs(self):
        data = json.loads((Path(__file__).parent/'fixtures/multipoint_bax_scan_reference.json').read_text())
        for case in data['ranges']:
            with self.subTest(range=case['expected']):
                actual,status = adapted_range(case['coordinates'],case['widths_mm'])
                self.assertEqual(status,'ok')
                np.testing.assert_allclose(actual,case['expected'],atol=2e-7,rtol=2e-7)
        for case in data['fits']:
            with self.subTest(plane=case['plane'],length=case['length']):
                actual = weighted_fit(case['rows'],case['widths_mm'],case['beta_gamma'],errors_mm=case['errors_mm'])
                self.assertEqual(actual.status,'ok')
                self.assertAlmostEqual(actual.emittance_mm_mrad,case['expected_emittance_mm_mrad'],places=11)
                self.assertAlmostEqual(actual.relative_error,case['expected_relative_error'],places=11)

    def test_adaptive_scan_recovers_known_moments_and_keeps_validation_fixed(self):
        for target in ('x','y','xy'):
            _,o = self.setup_objective(target)
            currents = np.array([[.1],[.3],[.8]])
            paths = self.physical_paths(o)
            np.testing.assert_allclose(o.evaluate(paths,currents), .01*(1+(currents[:,0]-.3)**2)*o.beta_gamma,rtol=1e-12)
            fixed = ScanObjective(o.domain,transport,transport_id='test-transport')
            widths = {p:paths[p](o.coordinates([.3])[0]) for p in o.domain.planes}
            self.assertEqual(o.reconstruct(widths),fixed.reconstruct(widths))
            self.assertEqual(len(o.k1),21)
            self.assertIsNone(o.value_gradient)

    def test_execution_support_includes_every_plane_query_and_adapts(self):
        _,o = self.setup_objective()
        paths = self.physical_paths(o)
        recorded = {p:[] for p in paths}
        def record(p):
            def call(points):
                recorded[p].extend(points.tolist())
                return paths[p](points)
            return call
        scanned = o.scans({p:record(p) for p in paths},[[.2],[.7]])
        support = o.execution_coordinates(paths,[[.2],[.7]])
        expected = set(map(tuple,support))
        for p in paths:
            self.assertEqual(set(map(tuple,recorded[p])),expected)
        for scan in scanned:
            self.assertEqual(len(scan['coarse_coordinates']),10)
            for plane in paths:
                fine = scan['planes'][plane]['fine_coordinates']
                self.assertEqual(len(fine),10)
                self.assertTrue(np.all((fine>=0)&(fine<=1)))
            self.assertFalse(np.array_equal(scan['planes']['x']['fine_coordinates'],
                                           scan['planes']['y']['fine_coordinates']))

    def test_invalid_scans_report_reasons_without_clipping(self):
        x = np.linspace(0,1,10)
        for y,status in [(np.ones(10),'flat_or_linear_scan'),(np.full(10,np.nan),'invalid_width'),
                         (np.full(10,-.1),'invalid_width'),(np.sqrt(1+x),'flat_or_linear_scan'),
                         (np.sqrt(1-.2*(x-.5)**2),'collapsed_range')]:
            self.assertEqual(adapted_range(x,y)[1],status)
        rows = transport(np.linspace(-1.5,1.5,10),'x')
        self.assertEqual(weighted_fit(rows,np.full(10,-.1),100).status,'invalid_width')
        self.assertEqual(weighted_fit(np.ones((10,2)),np.ones(10),100).status,'singular_transport')
        self.assertEqual(weighted_fit(rows,np.ones(10),100,errors_mm=np.zeros(10)).status,'invalid_width_error')
        # Positive widths, indefinite fitted covariance.
        bad = np.sqrt(.01*(rows[:,0]**2+2.2*rows[:,0]+1))
        self.assertEqual(weighted_fit(rows,bad,100).status,'nonphysical_moments')
        _,o = self.setup_objective()
        paths = self.physical_paths(o)
        paths['y'] = lambda points: np.full(len(points),-.1)
        self.assertTrue(np.isinf(o.evaluate(paths,[[.4]])[0]))
        scan = o.scans(paths,[[.4]])[0]
        self.assertEqual(scan['planes']['y']['fit'].status,'invalid_width')
        self.assertEqual(len(scan['planes']['y']['fine_coordinates']),0)
        self.assertEqual(scan['planes']['x']['fit'].status,'ok')

    def test_uncertainty_uses_width_errors_and_flags_even_exact_fits(self):
        rows = transport(np.linspace(-1.5,1.5,10),'x')
        widths = np.sqrt(.01*(1.5*rows[:,0]**2-.4*rows[:,0]+1.04/1.5))
        fit = weighted_fit(rows,widths,100)
        self.assertGreater(fit.relative_error,0)
        self.assertEqual(weighted_fit(rows,widths,100,max_relative_error=fit.relative_error/2).status,'fit_error_limit')
        rng = np.random.default_rng(42)
        draws = [weighted_fit(rows,widths+rng.normal(0,.015*widths),100) for _ in range(400)]
        self.assertTrue(all(d.status=='ok' for d in draws))
        coverage = np.mean([abs(d.emittance_mm_mrad-1) <= 1.96*d.relative_error*d.emittance_mm_mrad for d in draws])
        self.assertGreater(coverage,.90)
        self.assertLess(coverage,.99)

    def test_checkpoint_backend_guard_replay_and_v4_compatibility(self):
        config,o = self.setup_objective('x')
        core = MultipointBAX(o.domain,o,config)
        populate(core)
        pending = core.propose()
        self.assertEqual(pending.status,'ready')
        restored = MultipointBAX.from_checkpoint(o,json.loads(json.dumps(core.to_checkpoint())))
        self.assertEqual(restored.propose(),pending)
        self.assertEqual(restored.recommend(),core.recommend())
        restored._last_suggestion = None
        self.assertEqual(restored.propose(),pending)
        fixed = ScanObjective(o.domain,transport,transport_id='test-transport')
        with self.assertRaises(ValueError):MultipointBAX.from_checkpoint(fixed,core.to_checkpoint())
        with self.assertRaises(ValueError):MultipointBAX(o.domain,fixed,config)
        legacy = MultipointBAX(o.domain,fixed,replace(config,scan_backend='fixed'))
        populate(legacy)
        checkpoint = legacy.to_checkpoint()
        checkpoint['implementation'] = 'rbf-width-output-neighborhood-v4'
        del checkpoint['config']['scan_backend']
        replay = MultipointBAX.from_checkpoint(fixed,checkpoint)
        self.assertEqual(replay.config.information_estimator,'mixture_marginal')
        self.assertEqual(replay.propose(),legacy.propose())

    def test_switch_preserves_initial_measurements_and_budget_accounting(self):
        config,_ = self.setup_objective('x',query_budget=32)
        rows = [run_case(case='interior',noise_std_mm=.002,seed=17,method='bax',dimension=1,
                         config=asdict(replace(config,scan_backend=backend)))
                for backend in ('fixed','adaptive_pyemittance')]
        for row in rows:
            self.assertEqual(row['measurements'],32)
            self.assertEqual(row['verification_measurements'],21)
            self.assertEqual(len(row['checkpoint']['observations']),11)
            self.assertIsNotNone(row['verified_emittance'])
        self.assertEqual(rows[0]['records'][:10],rows[1]['records'][:10])


if __name__=='__main__':unittest.main()
