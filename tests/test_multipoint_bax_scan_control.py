"""Bounded scan recovery and support accounting, independent of device I/O."""
from dataclasses import replace
import json
import unittest
from unittest.mock import patch

import numpy as np

from repo_bootstrap import ensure_repo_import_path
ensure_repo_import_path(__file__)
from half_linac.src.apps.emit_measure.algorithms.multipoint_bax import MultipointBAX, make_scan_objective
from half_linac.src.apps.emit_measure.algorithms.multipoint_bax.scan_control import (
    ControlledScanObjective, convex_indices, symmetry_points,
)
from half_linac.src.apps.emit_measure.algorithms.multipoint_bax.benchmark import transport
from test_multipoint_bax import populate
import test_multipoint_bax_adaptive_scan as adaptive_tests


class ScanControlTests(unittest.TestCase):
    def setup(self, target='xy'):
        config,old = adaptive_tests.AdaptiveScanTests().setup_objective(target)
        config = replace(config,scan_backend='adaptive_controlled')
        obj = make_scan_objective(old.domain,transport,transport_id='test-transport',config=config)
        return config,obj,adaptive_tests.AdaptiveScanTests().physical_paths(obj)

    def test_symmetry_matches_author_formula_and_deduplicates_boundary(self):
        x = np.linspace(.2,.6,5)
        y = np.array([3.,2.,1.,2.,3.])
        self.assertEqual(len(symmetry_points(x,y)),0)
        np.testing.assert_allclose(symmetry_points(x,[5,4,3,2,1]),[.68,.7866666666666666,.8933333333333333,1.])
        edge = symmetry_points(np.linspace(.4,1,5),[5,4,3,2,1])
        self.assertEqual(len(edge),0)

    def test_convex_region_uses_uneven_spacing_and_rejects_concave_curve(self):
        x = np.array([0.,.07,.2,.4,.5,.6,.8,.93,1.])
        widths = np.sqrt(.02+.1*(x-.5)**2-.2*(x-.5)**4)
        keep = convex_indices(x,widths)
        self.assertIn(4,keep)
        self.assertGreater(keep[0],0)
        self.assertLess(keep[-1],len(x)-1)
        for scale in (1.,1e-12):
            np.testing.assert_array_equal(convex_indices(x,scale*np.sqrt(.02+.1*(x-.5)**2)),np.arange(len(x)))
        self.assertEqual(len(convex_indices(x,np.sqrt(1-.1*(x-.5)**2))),0)

    def test_known_beam_recovery_and_single_plane_targets(self):
        for target in ('x','y','xy'):
            _,obj,paths = self.setup(target)
            currents = np.array([[.1],[.3],[.8]])
            expected = .01*(1+(currents[:,0]-.3)**2)*obj.beta_gamma
            np.testing.assert_allclose(obj.evaluate(paths,currents),expected,rtol=1e-11)
            for row in obj.scans(paths,currents):
                queries = row['execution_coordinates']
                self.assertEqual(len(queries),len(np.unique(queries,axis=0)))
                self.assertLessEqual(len(queries),10+22*len(obj.domain.planes))
                self.assertTrue(np.all((queries>=0)&(queries<=1)))
                for plane in obj.domain.planes:
                    self.assertEqual(row['planes'][plane]['fit'].status,'ok')
                    self.assertGreaterEqual(len(row['planes'][plane]['fit_coordinates']),10)

    def test_complete_execution_support_and_session_cache_isolation(self):
        _,obj,paths = self.setup()
        paths = {p:lambda x:np.sqrt(.01+.1*(x[:,-1]-.5)**2) for p in paths}
        recorded = {p:[] for p in paths}
        def track(p):
            def call(x):
                recorded[p].extend(x.tolist())
                return paths[p](x)
            return call
        tracked = {p:track(p) for p in paths}
        with obj.execution_session(tracked):
            scan = obj.scans(tracked,[[.2]])[0]
            before = len(recorded['x'])
            support = obj.execution_coordinates(tracked,[[.2]])
            self.assertEqual(len(recorded['x']),before)
            for p in paths:np.testing.assert_array_equal(recorded[p],support)
            self.assertTrue(any(v['extra_queries']>0 for v in scan['planes'].values()))
        self.assertIsNone(obj._execution_cache)
        with obj.execution_session(tracked):obj.evaluate(tracked,[[.2]])
        self.assertGreater(len(recorded['x']),before)
        try:
            with obj.execution_session(tracked):raise RuntimeError('test failure')
        except RuntimeError:pass
        self.assertIsNone(obj._execution_paths)

    def test_failure_and_recovery_limits_are_visible(self):
        _,obj,paths = self.setup('x')
        paths = {'x':lambda x:np.sqrt(.01+.1*(x[:,-1]-.5)**2)}
        bad = {'x':lambda x:np.full(len(x),np.nan)}
        scan = obj.scans(bad,[[.2]])[0]
        self.assertEqual(scan['planes']['x']['fit'].status,'invalid_width')
        self.assertEqual(len(scan['execution_coordinates']),10)
        with patch('half_linac.src.apps.emit_measure.algorithms.multipoint_bax.scan_control.EXTRA_POINTS',0):
            scan = obj.scans(paths,[[.2]])[0]
            self.assertEqual(scan['planes']['x']['fit'].status,'recovery_budget_exhausted')
            self.assertTrue(np.isinf(obj.evaluate(paths,[[.2]])[0]))
        with patch('half_linac.src.apps.emit_measure.algorithms.multipoint_bax.scan_control.convex_indices',
                   side_effect=lambda x,y:np.arange(3)):
            scan = obj.scans(paths,[[.2]])[0]
            self.assertIn(scan['planes']['x']['fit'].status,('insufficient_convex_points','recovery_budget_exhausted'))
            self.assertLessEqual(scan['planes']['x']['extra_queries'],12)
            self.assertGreater(scan['planes']['x']['discarded_points'],0)
            self.assertGreater(len(scan['execution_coordinates']),len(scan['planes']['x']['fit_coordinates']))

    def test_checkpoint_replay_and_backend_mismatch(self):
        config,obj,_ = self.setup('x')
        core = MultipointBAX(obj.domain,obj,config)
        populate(core)
        pending = core.propose()
        self.assertEqual(pending.status,'ready')
        saved = json.loads(json.dumps(core.to_checkpoint()))
        replay = MultipointBAX.from_checkpoint(obj,saved)
        replay._last_suggestion = None
        self.assertEqual(replay.propose(),pending)
        self.assertEqual(replay.recommend(),core.recommend())
        plain = make_scan_objective(obj.domain,transport,transport_id='test-transport',
                                   config=replace(config,scan_backend='adaptive_pyemittance'))
        with self.assertRaises(ValueError):MultipointBAX.from_checkpoint(plain,saved)


if __name__=='__main__':unittest.main()
