"""Limited PRFD review reads only supplied observations and charges every check."""
import unittest

import numpy as np

from scripts import validate_matching_dump_budget as study

review = study.review
YES = review.Confirmation(1.005, 1.004, 1.006)
NO = review.Confirmation(1.015, 1.011, 1.019)


def point(i, score=1.05, eligible=True):
    return review.Candidate((float(i),), score, eligible)


class ReviewTests(unittest.TestCase):
    def test_stops_without_looking_at_future_suggestions(self):
        def search():
            yield point(0, 1.)
            yield point(1, 1.002, False)
            yield point(2, 1.007)
            self.fail("consumed future observations")

        decision = review.review(search(), lambda _: YES, budget=12, early_after=3, limit=1.01)
        self.assertEqual(decision.selected, 2)
        self.assertEqual(decision.reviewed, (2,))
        self.assertEqual(decision.scans, 5)

    def test_early_rejection_retires_setting_and_reduces_search_budget(self):
        history = [point(0), point(1, 1.003), point(2), point(1, 1.001), point(4, 1.006),
                   point(5), point(6, 1.0001)]
        result = review.review(history, lambda i: NO if i == 1 else YES,
                               budget=10, limit=1.01, early_after=3)
        self.assertEqual(result.reviewed, (1, 4))
        self.assertEqual((result.selected, result.evaluations, result.scans), (4, 6, 10))

    def test_unavailable_setting_and_no_confirmation_are_holds(self):
        result = review.review([point(0), point(1, 1., False)], self.fail, budget=4, limit=1.01)
        self.assertEqual(result.reason, "no_candidate")
        self.assertEqual(result.scans, 2)
        result = review.review([point(0), point(1, 1.01)], lambda _: NO, budget=4, limit=1.01)
        self.assertIsNone(result.selected)
        self.assertEqual((result.scans, result.reason), (4, "not_confirmed"))

    def test_two_consistent_scores_and_pooled_widths_are_distinct(self):
        mixed = review.Confirmation(1.009, 1.002, 1.018)
        for strict in (True, False):
            choice = review.review([point(0), point(1, 1.01)], lambda _: mixed, budget=4,
                                   limit=1.01, require_both=strict)
            self.assertEqual(choice.selected, None if strict else 1)

    def test_invalid_feedback_or_partial_scan_fails_closed(self):
        for value in (np.nan, .95, np.inf):
            with self.assertRaises(ValueError):
                point(0, value)
            with self.assertRaises(ValueError):
                review.Confirmation(1., value, 1.)
        with self.assertRaises(ValueError):
            study.choose([], 31, "early", self.fail)
        with self.assertRaises(ValueError):
            review.review([point(0)], self.fail, budget=4, limit=1.01)
        with self.assertRaises(ValueError):
            review.review([point(0), point(1, 1.)], lambda _: None, budget=4, limit=1.01)

    def test_quality_reserve_uses_only_accepted_model_predictions(self):
        def row(i):
            return dict(k1=dict.fromkeys(study.guard.QT, i), score=1.002, actual=1.5, violations=["loss"])

        def model(x):
            return dict(x=dict(peak_mm=x), y=dict(peak_mm=1.))

        run = dict(rows=[row(0), row(1), row(2)])
        gate = dict(baseline=model(1.), history=[
            dict(model=model(1.2), failed=["X peak RMS"]),
            dict(model=model(1.045), failed=[]), dict(model=model(1.039), failed=[])])
        available = study.candidates(run, gate, .04)
        self.assertEqual([x.eligible for x in available], [True, False, True])
        self.assertTrue(all(x.eligible for x in study.candidates(run, gate, .05)))

    def test_independent_confirmation_is_paired_and_uses_clean_images(self):
        design = study.two.read(study.loop.CALIBRATION)["designs"]["joint_3"]
        widths = [[.1, .99], [.075, 1.2], [.1, .84]]
        images = [dict(k=a, qdu02=b, image=w) for (a, b), w in zip(design["optics"], widths)]
        a = study.confirmations(images, design, .02, 301, 2)
        self.assertEqual(a, study.confirmations(images, design, .02, 301, 2))
        self.assertNotEqual(a, study.confirmations(images, design, .02, 301, 3))
        self.assertNotEqual(a[0].first, a[0].second)
        clean = study.confirmations(images, design, 0., 301, 2)
        self.assertAlmostEqual(clean[0].pooled, max(study.loop.joint.score_images(images, design)))
