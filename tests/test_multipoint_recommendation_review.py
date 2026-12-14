"""Independent recommendation samples must not become another selection set."""
from copy import deepcopy
from dataclasses import asdict, replace
import json
import unittest
from unittest.mock import patch

import numpy as np

from tests.test_multipoint_bax import setup, populate
from half_linac.src.apps.emit_measure.algorithms.multipoint_bax import Config, ChargeLimit, MultipointBAX
from half_linac.src.apps.emit_measure.algorithms.multipoint_bax.types import seed_for


class RecommendationReviewTests(unittest.TestCase):
    def core(self, **kwargs):
        domain, config, objective = setup(**kwargs)
        core = MultipointBAX(domain, objective, config)
        populate(core)
        return core

    def test_disabled_review_preserves_the_original_sampling_and_statistics(self):
        core = self.core()
        with patch.object(core, '_paths', wraps=core._paths) as paths:
            recommendation = core.recommend()
        paths.assert_called_once_with(seed_for(core.config.seed, 'recommend', core.attempts), 8)
        self.assertIsNone(recommendation.review)

    def test_review_freezes_candidate_uses_fresh_seed_and_never_retries(self):
        for successes in (0, 23, 24, 32):
            with self.subTest(successes=successes):
                core = self.core(recommendation_review_samples=32, recommendation_review_features=256)
                before = core.to_checkpoint()
                selected = [{'value': 1.} for _ in range(8)]
                reviewed = [{'value': 2. if i < successes else np.inf} for i in range(32)]
                reviewed_coordinates = []
                def evaluate(path, coordinates):
                    coordinates = np.atleast_2d(coordinates)
                    if path in reviewed:
                        reviewed_coordinates.append(coordinates.copy())
                    return np.full(len(coordinates), path['value'])
                with patch.object(core, '_paths', side_effect=[selected, reviewed]) as paths, \
                        patch.object(core.objective, 'evaluate', side_effect=evaluate), \
                        patch.object(core, '_search', wraps=core._search) as search:
                    result = core.recommend()
                self.assertEqual(search.call_count, 1)
                self.assertEqual(paths.call_count, 2)
                self.assertNotEqual(paths.call_args_list[0].args[0], paths.call_args_list[1].args[0])
                self.assertEqual(paths.call_args_list[1].kwargs, {'features': 256})
                self.assertEqual(len(reviewed_coordinates), 32)
                for coordinates in reviewed_coordinates:
                    np.testing.assert_array_equal(coordinates, reviewed_coordinates[0])
                    self.assertEqual(coordinates.shape, (1, 1))
                self.assertEqual(result.valid_fraction, successes/32)
                self.assertEqual(result.review['search_valid_fraction'], 1.)
                self.assertEqual(result.review['search_emittance_mm_mrad'], 1.)
                self.assertEqual(result.review['valid_count'], successes)
                self.assertEqual(result.review['passed'], successes >= 24)
                if successes >= 24:
                    self.assertEqual(result.status, 'predicted')
                    self.assertEqual(list(result.current_a), result.review['candidate_current_a'])
                    self.assertEqual(result.emittance_mm_mrad, 2.)
                    self.assertEqual(result.interval_mm_mrad, (2., 2.))
                else:
                    self.assertEqual(result.status, 'recommendation_review_failed')
                    self.assertIsNone(result.current_a)
                    self.assertIsNone(result.emittance_mm_mrad)
                    self.assertIsNone(result.interval_mm_mrad)
                self.assertEqual(before, core.to_checkpoint())
                json.dumps(asdict(result), allow_nan=False)

    def test_ordinary_and_physics_review_keep_joint_ict_constraint_and_replay(self):
        from tests.test_multipoint_bax_charge import core_with_data
        from scripts.benchmark_emit_multipoint_bax_prior import frozen_prior
        fixture = core_with_data(target='xy')
        for mode in ('ordinary', 'physics_mean'):
            with self.subTest(mode=mode):
                config = replace(fixture.config, model_mode=mode, recommendation_review_samples=32)
                prior = None if mode == 'ordinary' else frozen_prior(fixture.domain, 'matched')
                core = MultipointBAX(fixture.domain, fixture.objective, config, physics_prior=prior)
                for observation in fixture.observations:
                    core.observe(observation)
                result = core.recommend()
                self.assertIsNotNone(result.review)
                self.assertGreaterEqual(result.joint_charge_feasibility, config.minimum_feasibility_probability)
                self.assertEqual(set(result.charge_feasibility), {'ict1', 'ict2'})
                checkpoint = json.loads(json.dumps(core.to_checkpoint()))
                restored = MultipointBAX.from_checkpoint(core.objective, checkpoint)
                self.assertEqual(result, restored.recommend())
                self.assertEqual(result, core.recommend())
                core.config = replace(core.config, ict2=ChargeLimit(5., .005))
                infeasible = core.recommend()
                self.assertEqual(infeasible.status, 'no_feasible_recommendation')
                self.assertIsNone(infeasible.review)

    def test_v10_fixed_noise_informative_policy_stays_without_review(self):
        core = self.core(width_noise_mode='fixed', acquisition_validity='informative_output')
        saved = json.loads(json.dumps(core.to_checkpoint()))
        saved['implementation'] = 'rbf-width-output-neighborhood-v10'
        for name in ('recommendation_review_samples', 'recommendation_review_features'):
            del saved['config'][name]
        restored = MultipointBAX.from_checkpoint(core.objective, saved)
        self.assertEqual(core.recommend(), restored.recommend())
        self.assertEqual(restored.config.recommendation_review_samples, 0)
        self.assertEqual(restored.config.acquisition_validity, 'informative_output')
        for engine in ('v9', 'v10'):
            bad = deepcopy(saved)
            bad['implementation'] = 'rbf-width-output-neighborhood-'+engine
            if engine == 'v9':
                bad['config']['acquisition_validity'] = 'legacy_fraction'
            bad['config']['recommendation_review_samples'] = 32
            with self.assertRaisesRegex(ValueError, 'Legacy checkpoints cannot enable recommendation review'):
                MultipointBAX.from_checkpoint(core.objective, bad)

    def test_invalid_review_configuration_is_rejected(self):
        for values in ({'recommendation_review_samples': -1}, {'recommendation_review_samples': 31},
                       {'recommendation_review_samples': True}, {'recommendation_review_samples': 32.},
                       {'recommendation_review_features': 128},
                       {'recommendation_review_samples': 32, 'recommendation_review_features': -1},
                       {'recommendation_review_samples': 32, 'recommendation_review_features': True}):
            with self.subTest(values=values), self.assertRaises(ValueError):
                Config(**values)

    def test_failed_review_restores_and_never_starts_verification_or_apply(self):
        from tests.test_multipoint_workflow import WorkflowTests
        from half_linac.src.apps.emit_measure.multipoint_workflow import MultipointExperiment
        fixture = WorkflowTests()
        fixture.setUp()
        self.addCleanup(fixture.doCleanups)
        original = MultipointBAX._paths
        def paths(core, seed, count, **kwargs):
            if seed == seed_for(core.config.seed, 'recommend-review', core.attempts):
                return [{p: lambda x: -np.ones(len(x)) for p in core.domain.planes} for _ in range(count)]
            return original(core, seed, count, **kwargs)
        for mode in ('ordinary', 'physics_mean'):
            with self.subTest(mode=mode):
                workflow, machine = fixture.make(mode=mode, target='xy', name=mode)
                workflow.config = replace(workflow.config, numerical=replace(workflow.config.numerical,
                    recommendation_review_samples=32))
                initial = machine.snapshot()
                with patch.object(MultipointBAX, '_paths', paths):
                    result = workflow.run()
                self.assertEqual(result['status'], 'recommendation_review_failed', result['error'])
                self.assertEqual(result['restoration_status'], 'succeeded')
                self.assertEqual(machine.snapshot(), initial)
                self.assertFalse(any(r['phase'] == 'verification' for r in workflow.records))
                self.assertFalse(result['confirmed_improvement'])
                before_moves = list(machine.moves)
                with self.assertRaisesRegex(ValueError, 'No verified improvement'):
                    workflow.manual_move(apply_verified=True)
                self.assertEqual(machine.moves, before_moves)
                saved = (workflow.run_dir/workflow.filename).read_bytes()
                loaded = MultipointExperiment.load(workflow.config, workflow.objective, machine, workflow.run_dir)
                self.assertEqual(loaded.recommendation, json.loads(saved)['recommendation'])
                self.assertEqual((workflow.run_dir/workflow.filename).read_bytes(), saved)


if __name__ == '__main__':
    unittest.main()
