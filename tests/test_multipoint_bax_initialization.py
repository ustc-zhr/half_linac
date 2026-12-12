"""Initialization coverage, failure accounting, and archived-policy compatibility."""
import json
import unittest
from dataclasses import replace

import numpy as np

from repo_bootstrap import ensure_repo_import_path
ensure_repo_import_path(__file__)
from half_linac.src.apps.emit_measure.algorithms.multipoint_bax import Config, Domain, MultipointBAX, Observation, ScanObjective
from half_linac.src.apps.emit_measure.algorithms.multipoint_bax.initialization import initial_coordinate
from half_linac.src.apps.emit_measure.algorithms.multipoint_bax.benchmark import transport
from half_linac.src.apps.emit_measure.algorithms.multipoint_bax.types import seed_for
from scripts.audit_emit_multipoint_bax import sampled_widths
from half_linac.src.apps.emit_measure.algorithms.multipoint_bax.model import GaussianProcess


class InitializationTests(unittest.TestCase):
    def test_stratified_design_covers_knob_strata_and_both_scan_limits(self):
        for dimension in (1, 3, 5):
            for seed in (0, 12, 14, 37):
                cfg = Config(seed=seed, initial_design='stratified')
                points = np.array([initial_coordinate(cfg, dimension, observations=i, attempts=i) for i in range(10)])
                np.testing.assert_allclose(np.sort(points[:, -1]), np.linspace(0, 1, 10))
                for axis in range(dimension):
                    self.assertEqual(len(set(np.floor(points[:, axis]*10).astype(int))), 10)
                self.assertTrue(np.all((points >= 0) & (points <= 1)))

    def test_sparse_scans_preserve_total_budget_and_cover_each_curve(self):
        for count in (3, 5, 6, 10, 11):
            cfg = Config(initial_queries=count)
            points = np.array([initial_coordinate(cfg, 3, observations=i, attempts=i) for i in range(count)])
            currents = np.unique(points[:, :-1], axis=0)
            self.assertEqual(len(currents), min(2, count//3))
            for current in currents:
                scan = points[np.all(points[:, :-1] == current, axis=1), -1]
                self.assertGreaterEqual(len(scan), 3)
                self.assertEqual((min(scan), max(scan)), (0., 1.))

    def test_failed_initial_measurement_is_retried_and_billed_after_resume(self):
        domain = Domain((0.,), (1.,), (-1.5, 1.5), 50.)
        objective = ScanObjective(domain, transport, transport_id='test')
        core = MultipointBAX(domain, objective, Config(query_budget=12))
        first = core.propose()
        core.record_failure('bad', first.current_a, first.k1, 'missing image')
        restored = MultipointBAX.from_checkpoint(objective, json.loads(json.dumps(core.to_checkpoint())))
        retry = restored.propose()
        self.assertEqual((retry.current_a, retry.k1), (first.current_a, first.k1))
        self.assertEqual(restored.attempts, 1)
        restored.observe(Observation('good', retry.current_a, retry.k1, {'x': .2}))
        self.assertEqual(restored.attempts, 2)
        following = restored.propose()
        self.assertNotEqual(following.k1, first.k1)

    def test_v2_checkpoint_keeps_original_random_sequence(self):
        domain = Domain((0.,), (1.,), (-1.5, 1.5), 50.)
        objective = ScanObjective(domain, transport, transport_id='test')
        core = MultipointBAX(domain, objective, Config(seed=12, initial_design='random'))
        first = core.propose()
        core.observe(Observation('first', first.current_a, first.k1, {'x': .2}))
        checkpoint = core.to_checkpoint()
        checkpoint['implementation'] = 'rbf-width-output-neighborhood-v2'
        del checkpoint['config']['initial_design']
        restored = MultipointBAX.from_checkpoint(objective, checkpoint)
        self.assertEqual(restored.config.initial_design, 'random')
        expected = domain.physical(np.random.default_rng(seed_for(12, 'initial', 1)).random(2))
        actual = restored.propose()
        self.assertEqual((actual.current_a, actual.k1), expected)
        self.assertEqual(core.propose(), actual)

    def test_batched_diagnostic_samples_match_individual_functions(self):
        gp = GaussianProcess([[0.], [1.]], [.2, .3], [.02, .02], parameters=np.log([1., .3]))
        paths = gp.sample_paths(20, 128, 3)
        points = np.linspace(0, 1, 23)[:, None]
        np.testing.assert_allclose(sampled_widths(paths, points), np.array([p(points) for p in paths]), atol=1e-14)

    def test_invalid_initial_design_rejected(self):
        with self.assertRaises(ValueError):replace(Config(), initial_design='unknown')


if __name__ == '__main__':unittest.main()
