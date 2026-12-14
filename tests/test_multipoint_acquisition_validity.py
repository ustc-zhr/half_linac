"""Informative failure outputs may guide exploration, not unreliable recommendations."""
from copy import deepcopy
from dataclasses import asdict, replace
import json
import unittest
from unittest.mock import patch

import numpy as np

from tests.test_multipoint_bax import setup, populate
from half_linac.src.apps.emit_measure.algorithms.multipoint_bax import ChargeLimit, Config, MultipointBAX
from half_linac.src.apps.emit_measure.algorithms.multipoint_bax.acquisition import OutputInformation


class AcquisitionValidityTests(unittest.TestCase):
    def test_dual_ict_recommendation_gates_are_unchanged_with_and_without_prior(self):
        from tests.test_multipoint_bax_charge import core_with_data
        from scripts.benchmark_emit_multipoint_bax_prior import frozen_prior
        fixture = core_with_data(dual=True)
        for mode in ('ordinary', 'physics_mean'):
            with self.subTest(mode=mode):
                prior = None if mode == 'ordinary' else frozen_prior(fixture.domain, 'matched')
                cores = []
                for policy in ('legacy_fraction', 'informative_output'):
                    config = replace(fixture.config, model_mode=mode, acquisition_validity=policy)
                    core = MultipointBAX(fixture.domain, fixture.objective, config, physics_prior=prior)
                    for row in fixture.observations:
                        core.observe(row)
                    cores.append(core)
                self.assertEqual(asdict(cores[0].recommend()), asdict(cores[1].recommend()))
                self.assertEqual(cores[1].config.minimum_feasibility_probability, .95)
                cores[1].config = replace(cores[1].config, ict2=ChargeLimit(5., .005))
                self.assertEqual(cores[1].recommend().status, 'no_feasible_recommendation')
                restored = MultipointBAX.from_checkpoint(fixture.objective, json.loads(json.dumps(cores[1].to_checkpoint())))
                self.assertEqual(restored.recommend().status, 'no_feasible_recommendation')
                self.assertEqual(restored.config.acquisition_validity, 'informative_output')

    def core(self, policy):
        domain, config, objective = setup(acquisition_validity=policy)
        core = MultipointBAX(domain, objective, config)
        populate(core)
        return core

    def information(self, core, *, all_failed=False):
        paths = core._paths(42, 4)
        outputs = [None]*4 if all_failed else [np.array([.4]), None, None, None]
        supports = [np.array([[.2, .2], [.4, .5], [.8, .8]]) for _ in paths]
        info = OutputInformation(core._fit(), paths, outputs, supports,
            neighbors=2, noise_std_mm=core.config.noise_std_mm, quadrature_order=8)
        return info, outputs

    def test_mixed_failure_output_has_real_information_and_can_be_queried(self):
        legacy = self.core('legacy_fraction')
        informative = self.core('informative_output')
        info, outputs = self.information(legacy)
        self.assertEqual(info.valid_output_fraction, .25)
        self.assertEqual([g.tolist() for g in info.neighborhoods], [[0], [1, 2, 3], [1, 2, 3], [1, 2, 3]])
        self.assertGreater(float(info([[.4, .5]])[0]), 1e-5)
        with patch.object(legacy, '_information', return_value=(info, outputs)):
            self.assertEqual(legacy.propose().status, 'insufficient_valid_outputs')
        with patch.object(informative, '_information', return_value=(info, outputs)):
            suggestion = informative.propose()
        self.assertEqual(suggestion.status, 'ready')
        self.assertGreater(suggestion.eig_nats, informative.config.eig_tolerance)
        self.assertEqual(suggestion.diagnostics['attempts'][0]['valid_output_fraction'], .25)
        self.assertEqual(suggestion.diagnostics['attempts'][0]['acquisition_validity'], 'informative_output')
        # Exploration does not change the final recommended-point validity gate.
        paths = [{'index': i} for i in range(8)]
        with patch.object(informative, '_paths', return_value=paths), patch.object(informative.objective, 'evaluate',
                side_effect=lambda path, x: np.full(len(np.atleast_2d(x)), 1. if path['index'] < 2 else np.inf)):
            self.assertEqual(informative.recommend().status, 'no_valid_recommendation')
        self.assertEqual(informative.config.minimum_valid_fraction, .75)

    def test_all_failed_outputs_still_stop_without_fabricating_information(self):
        core = self.core('informative_output')
        info, outputs = self.information(core, all_failed=True)
        np.testing.assert_array_equal(info([[.2, .3], [.8, .7]]), [0., 0.])
        with patch.object(core, '_information', return_value=(info, outputs)):
            result = core.propose()
        self.assertEqual(result.status, 'insufficient_valid_outputs')
        self.assertIsNone(result.current_a)
        self.assertEqual(len(result.diagnostics['attempts']), 2)

    def test_nonpositive_and_numerically_invalid_information_still_stop(self):
        for score, status in [(0., 'information_stalled'), (-.1, 'numerical_failure'), (np.nan, 'numerical_failure')]:
            core = self.core('informative_output')
            info, outputs = self.information(core)
            with self.subTest(score=score), patch.object(core, '_information', return_value=(info, outputs)), \
                    patch.object(OutputInformation, '__call__', lambda self, x: np.full(len(np.atleast_2d(x)), score)):
                result = core.propose()
            self.assertEqual(result.status, status)
            self.assertIsNone(result.current_a)
        core = self.core('informative_output')
        with patch.object(core, '_information', side_effect=FloatingPointError('invalid covariance')):
            self.assertEqual(core.propose().status, 'numerical_failure')

    def test_explicit_policy_and_v9_fixed_noise_compatibility(self):
        with self.assertRaises(ValueError):
            Config(acquisition_validity='unknown')
        with self.assertRaises(ValueError):
            Config(acquisition_validity='informative_output', information_estimator='analytic_marginal')
        domain, config, objective = setup(width_noise_mode='fixed')
        original = MultipointBAX(domain, objective, config)
        populate(original)
        saved = json.loads(json.dumps(original.to_checkpoint()))
        saved['implementation'] = 'rbf-width-output-neighborhood-v9'
        del saved['config']['acquisition_validity']
        restored = MultipointBAX.from_checkpoint(objective, saved)
        self.assertEqual(restored.config.acquisition_validity, 'legacy_fraction')
        self.assertEqual(restored.config.width_noise_mode, 'fixed')
        self.assertEqual(original.propose(), restored.propose())
        bad = deepcopy(saved)
        bad['config']['acquisition_validity'] = 'informative_output'
        with self.assertRaisesRegex(ValueError, 'Legacy checkpoints'):
            MultipointBAX.from_checkpoint(objective, bad)
        bad = deepcopy(saved)
        bad['implementation'] = 'rbf-width-output-neighborhood-v8'
        with self.assertRaisesRegex(ValueError, 'likelihood mode'):
            MultipointBAX.from_checkpoint(objective, bad)

    def test_new_checkpoint_preserves_explicit_policy_and_cached_suggestion(self):
        core = self.core('informative_output')
        info, outputs = self.information(core)
        with patch.object(core, '_information', return_value=(info, outputs)):
            expected = core.propose()
        checkpoint = json.loads(json.dumps(core.to_checkpoint()))
        restored = MultipointBAX.from_checkpoint(core.objective, checkpoint)
        self.assertEqual(restored.config.acquisition_validity, 'informative_output')
        self.assertEqual(restored.propose(), expected)
        self.assertEqual(restored.to_checkpoint(), core.to_checkpoint())


if __name__ == '__main__':
    unittest.main()
