"""Terminal history comparison must not change the acquisition or bypass verification."""
from dataclasses import asdict, replace
import json
import unittest
from unittest.mock import patch

import numpy as np
from scipy.optimize import OptimizeResult

from tests.test_multipoint_bax import setup, populate
from tests.test_multipoint_bax_charge import core_with_data
from half_linac.src.apps.emit_measure.algorithms.multipoint_bax import MultipointBAX, search


class RecommendationSearchTests(unittest.TestCase):
    def test_failed_local_solves_retain_eligible_history_and_record_source(self):
        core = core_with_data()
        core.record_failure('lost', (.31,), 0., 'lost frame')
        before = core.to_checkpoint()

        def evaluate(path, u):
            x = np.atleast_2d(u)[:, 0]
            # The best historical width prediction violates the ICT gate.
            return np.where(x == .9, .1, np.where(x == .3, 1., 2.))

        def failed(*args, **kwargs):
            return OptimizeResult(x=np.array([.9]), success=False, status=8, nit=3, message='line search')

        with patch.object(core.objective, 'evaluate', side_effect=evaluate), \
                patch.object(search, 'minimize', side_effect=failed):
            result = core.recommend()
        self.assertEqual(result.current_a, (.3,))
        self.assertEqual(result.emittance_mm_mrad, 1.)
        self.assertGreaterEqual(result.joint_charge_feasibility, .95)
        info = result.diagnostics
        self.assertEqual(info['selected_source'], 'history')
        self.assertEqual(info['measurement_id'], '5')
        self.assertEqual(info['history_search']['candidates'], 4)  # 20 observations, 4 currents
        self.assertEqual(info['history_search']['eligible'], 1)
        self.assertEqual(info['history_search']['solves'], [
            dict(success=False, status=8, iterations=3, message='line search')])
        self.assertEqual(info['global_search']['best_emittance_mm_mrad'], 2.)
        self.assertEqual(before, core.to_checkpoint())
        json.dumps(asdict(result), allow_nan=False)

    def test_feasible_intermediate_point_can_improve_on_history(self):
        core = core_with_data()

        def evaluate(path, u):
            x = np.atleast_2d(u)[:, 0]
            return np.where(x == .31, .8, np.where(x == .3, 1., 2.))

        def stalled(function, start, **kwargs):
            if start[0] == .3:
                function(np.array([.31]))
            return OptimizeResult(x=np.array([.9]), success=False, status=9, nit=20, message='limit')

        with patch.object(core.objective, 'evaluate', side_effect=evaluate), \
                patch.object(search, 'minimize', side_effect=stalled):
            result = core.recommend()
        self.assertEqual(result.current_a, (.31,))
        self.assertGreaterEqual(result.joint_charge_feasibility, .95)
        self.assertEqual(result.diagnostics['selected_source'], 'history_local')
        self.assertNotIn('measurement_id', result.diagnostics)

    def test_insufficient_width_support_cannot_win_from_history(self):
        core = core_with_data()
        paths = list(range(core.config.posterior_samples*2))

        def evaluate(path, u):
            x = np.atleast_2d(u)[:, 0]
            return np.where(x == .3, .1 if path < len(paths)//2 else np.inf, 2.)

        with patch.object(core, '_paths', return_value=paths), \
                patch.object(core.objective, 'evaluate', side_effect=evaluate):
            result = core.recommend()
        self.assertEqual(result.emittance_mm_mrad, 2.)
        self.assertEqual(result.diagnostics['history_search']['eligible'], 0)
        self.assertIsNone(result.diagnostics['history_search']['best_emittance_mm_mrad'])
        self.assertEqual(result.diagnostics['history_search']['solves'], [])
        json.dumps(asdict(result), allow_nan=False)

    def test_recommendation_does_not_mutate_pending_query_or_future_search(self):
        core = core_with_data()
        core.config = replace(core.config, feasibility_weight_floor=.01, penalize_repeats=True)
        pending = core.propose()
        saved = json.loads(json.dumps(core.to_checkpoint()))
        restored = MultipointBAX.from_checkpoint(core.objective, saved)
        result = core.recommend()
        self.assertEqual(saved, json.loads(json.dumps(core.to_checkpoint())))
        self.assertEqual(core.propose(), pending)
        self.assertEqual(asdict(result), asdict(MultipointBAX.from_checkpoint(core.objective, saved).recommend()))
        obs = replace(core.observations[0], measurement_id='extra', current_a=pending.current_a, k1=pending.k1)
        core.observe(obs)
        restored.observe(obs)
        self.assertEqual(core.propose(), restored.propose())

    def test_global_and_posterior_candidates_remain_available_without_charge(self):
        domain, config, objective = setup()
        core = MultipointBAX(domain, objective, config)
        populate(core)
        core._previous_minima = [[.314159]]
        for u, source in ((.314159, 'posterior'), (.5, 'global_search')):
            with self.subTest(source=source), patch.object(objective, 'evaluate', side_effect=lambda path, x:
                    np.where(np.atleast_2d(x)[:, 0] == u, 1., 2.)):
                result = core.recommend()
                self.assertEqual(result.current_a, (u,))
                self.assertEqual(result.diagnostics['selected_source'], source)
                self.assertEqual(result.diagnostics['history_search']['solver'], 'L-BFGS-B')
                self.assertEqual(result.diagnostics['history_search']['candidates'], 2)


if __name__ == '__main__':
    unittest.main()
