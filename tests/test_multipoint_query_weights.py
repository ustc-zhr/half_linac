"""Outer-query ranking, independent verification and archive compatibility."""
from dataclasses import replace
import json
import unittest
from unittest.mock import Mock, patch

import numpy as np

from tests.test_multipoint_bax import setup, populate
from tests.test_multipoint_bax_charge import core_with_data
from half_linac.src.apps.emit_measure.algorithms.multipoint_bax import Config, MultipointBAX
from half_linac.src.apps.emit_measure.algorithms.multipoint_bax.charge import ChargeBaseline, feasibility
from scripts.ablate_emit_multipoint_queries import ARMS, calibration, run_case, summarize, terminal_charge


class QueryWeightTests(unittest.TestCase):
    def test_defaults_and_validation(self):
        self.assertFalse(Config().weighted_queries)
        for bad in (True, 0., -.1, 1.01, np.nan, np.inf, '0.15'):
            with self.assertRaises(ValueError):
                Config(feasibility_weight_floor=bad)
        with self.assertRaises(ValueError):
            Config(penalize_repeats=1)

    def test_weights_use_current_for_charge_and_all_coordinates_for_repeats(self):
        for dual in (True, False):
            core = core_with_data(dual)
            queries = np.array([[.3, 0.], [.3, .25], [.9, 0.], [.3, 1.e-8]])
            history = np.repeat(queries[:1], 2, axis=0)
            probabilities, _ = feasibility(core._fit(), core.charge_limits, queries[:, :-1])
            for floor in (.15, .01):
                with self.subTest(dual=dual, floor=floor):
                    core.config = replace(core.config, feasibility_weight_floor=floor, penalize_repeats=True)
                    weight, joint, counts = core._query_weights(queries, history)
                    np.testing.assert_allclose(joint, np.prod(list(probabilities.values()), axis=0))
                    np.testing.assert_array_equal(counts, [2, 0, 0, 2])
                    np.testing.assert_allclose(weight, (floor+(1-floor)*joint)/[3, 1, 1, 3])
                    self.assertGreater(weight[1], weight[2])
                    self.assertGreaterEqual(weight[2], floor)

    def test_ranking_changes_but_eig_and_stopping_threshold_stay_unweighted(self):
        core = core_with_data()
        core.config = replace(core.config, penalize_repeats=True, eig_tolerance=.45)
        core.record_failure('retry', (.4,), -1.5, 'lost frame')
        # First query was observed, second failed. Neither requires changing K1.
        candidates = np.array([[.3, 0.], [.4, 0.]])
        info = Mock(valid_output_fraction=1., side_effect=lambda x: np.where(x[:, 0] == .3, .8, .5))

        def search(loss, *args, **kwargs):
            scores = loss(candidates)
            np.testing.assert_allclose(scores, [-.4, -.5])
            return candidates[scores.argmin()], scores.min(), candidates

        with patch.object(core, '_information', return_value=(info, [None]*4)), \
                patch.object(core, '_search', side_effect=search):
            suggestion = core.propose()
            self.assertEqual(suggestion.current_a, (.4,))
            self.assertEqual(suggestion.diagnostics['attempts'][0]['repeat_count'], 0)
        core.observe(replace(core.observations[0], measurement_id='second', current_a=(.4,)))
        with patch.object(core, '_information', return_value=(info, [None]*4)), \
                patch.object(core, '_search', side_effect=lambda loss, *a, **kw:
                             (candidates[0], loss(candidates[:1])[0], candidates)):
            selected = core.propose()
        self.assertEqual(selected.status, 'ready')
        self.assertEqual(selected.eig_nats, .8)
        self.assertEqual(selected.diagnostics['attempts'][0]['weighted_score'], .4)

    def test_weighted_replay_and_recommendation_invariance(self):
        original = core_with_data()
        for baseline in (None, ChargeBaseline((.3,), {'ict1': .7, 'ict2': .5}, {'ict1': .005, 'ict2': .005})):
            plain = MultipointBAX(original.domain, original.objective, original.config, charge_baseline=baseline)
            weighted = MultipointBAX(original.domain, original.objective,
                replace(original.config, feasibility_weight_floor=.15, penalize_repeats=True),
                charge_baseline=baseline)
            for row in original.observations:
                plain.observe(row)
                weighted.observe(row)
            self.assertEqual(plain.recommend(), weighted.recommend())
            pending = weighted.propose()
            self.assertEqual(pending.status, 'ready')
            attempt = pending.diagnostics['attempts'][-1]
            self.assertAlmostEqual(pending.eig_nats * attempt['query_weight'], attempt['weighted_score'])
            saved = json.loads(json.dumps(weighted.to_checkpoint(), allow_nan=False))
            restored = MultipointBAX.from_checkpoint(original.objective, saved)
            self.assertEqual(restored.propose(), pending)
            self.assertEqual(restored.config, weighted.config)
            saved['implementation'] = plain.to_checkpoint()['implementation']
            with self.assertRaisesRegex(ValueError, 'weighting'):
                MultipointBAX.from_checkpoint(original.objective, saved)
            legacy = plain.to_checkpoint()
            for name in ('feasibility_weight_floor', 'penalize_repeats'):
                legacy['config'].pop(name)
            self.assertEqual(MultipointBAX.from_checkpoint(original.objective, legacy).config, plain.config)

    def test_no_charge_model_is_neutral(self):
        domain, config, objective = setup()
        plain = MultipointBAX(domain, objective, config)
        weighted = MultipointBAX(domain, objective, replace(config, feasibility_weight_floor=.15))
        for core in (plain, weighted):
            populate(core)
        self.assertEqual(plain.observations, weighted.observations)
        a, b = plain.propose(), weighted.propose()
        self.assertEqual((a.status, a.current_a, a.k1, a.eig_nats), (b.status, b.current_a, b.k1, b.eig_nats))

    def test_offline_arms_pair_initialization_and_reserve_verification(self):
        self.assertEqual(ARMS['E'], (.01, True))
        runs = [run_case('interior', 0, arm, 53) for arm in ARMS]
        for run in runs:
            self.assertEqual(run['records'][:10], runs[0]['records'][:10])
            self.assertEqual(run['baseline_charge'], runs[0]['baseline_charge'])
            self.assertEqual(run['metrics']['search_points'], 11)
            self.assertIsNotNone(run['metrics']['verified'])
            self.assertEqual(run['metrics']['terminal_charge']['probability'],
                             run['recommendation']['joint_charge_feasibility'])
            json.dumps(run, allow_nan=False)

    def test_calibration_distinguishes_latent_charge_from_noisy_verification(self):
        def score(current, p, ict1):
            rec = Mock(current_a=current, joint_charge_feasibility=p)
            return dict(terminal_charge=terminal_charge(rec, {'ict1': ict1, 'ict2': .40}))

        result = calibration([score((0., .5, .5), .95, .42), score((.5, .5, .5), .955, .40),
                              score((.5, .5, .5), .96, .42), score(None, None, None)])
        self.assertEqual(result['no_recommendation'], 1)
        self.assertEqual(result['all_recommendations']['n'], 3)
        near = result['probability_95_to_96_pct']
        self.assertEqual(near['n'], 2)
        self.assertAlmostEqual(near['mean_probability'], .9525)
        self.assertEqual(near['true_rate'], .5)
        self.assertEqual(near['false_accepts'], 1)
        self.assertEqual(near['false_rejects'], 1)
        self.assertIsNone(calibration([])['all_recommendations']['true_rate_wilson95'])
        json.dumps(result, allow_nan=False)

    def test_summary_includes_failed_runs_but_does_not_impute_their_emittance(self):
        row = dict(arm='A', search_points=10, passed=4, repeats=1, baseline=2.,
                   verified=1.5, accepted=True, improved=True)
        summary = summarize([row, dict(row, verified=None, accepted=False, improved=False)])
        self.assertEqual(summary['A']['runs'], 2)
        self.assertEqual(summary['A']['verified_feasible'], 1)
        self.assertEqual(summary['A']['mean_improvement_pct_on_verified_feasible'], 25.)
