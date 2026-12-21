"""Offline checks for trial limits, stop accounting and exposure before confirmation."""
import unittest

from scripts import validate_matching_dump_preflight as study

budget, guard = study.budget, study.guard


def metrics(x=1., y=1., norm=1.):
    return dict(lost=0, x=dict(norm_um=norm, peak_mm=x), y=dict(norm_um=norm, peak_mm=y))


def row(i, score=1.1, violation=False):
    return dict(k1=dict.fromkeys(guard.QT, float(i)), score=score, actual=score,
                violations=["X peak RMS"] if violation else [])


class PreflightTests(unittest.TestCase):
    def test_peak_margin_only_tightens_peaks_and_respects_absolute_bound(self):
        baseline = metrics()
        limits = guard.prediction_limits(baseline, {"y": .00102}, .04)
        self.assertEqual(limits, dict(lost=0, x=dict(peak_mm=1.04, norm_um=1.05),
                                     y=dict(peak_mm=1.02, norm_um=1.05)))
        self.assertEqual(guard.bb.assess(metrics(1.04, 1.03, 1.045), limits)[1], ["Y peak RMS"])
        for margin in (-.01, .051, float("nan")):
            with self.assertRaises(ValueError):
                guard.prediction_limits(baseline, {}, margin)

    def test_tightening_changes_measured_step_and_audit_but_not_truth_limits(self):
        current = dict.fromkeys(guard.QT, -.03)
        center = dict.fromkeys(guard.QT, 0.)
        point = [.02]*6

        def predict(k):
            return metrics(1+2.25*max(0., k["QT01"]))

        normal = guard.Guard(predict, current, center, {})
        self.assertEqual(list(normal(point)), point)
        tight = guard.Guard(predict, current, center, {}, peak_margin=.04)
        checked = tight(point)
        self.assertEqual(list(checked), [.01]*6)
        self.assertEqual(tight.history[1]["failed"], ["X peak RMS"])
        self.assertEqual(guard.bb.assess(tight.history[1]["model"], normal.limits)[1], [])

    def test_half_step_can_block_before_measuring_and_cannot_be_relabelled(self):
        current = dict.fromkeys(guard.QT, 0.)
        linear = dict.fromkeys(guard.QT, 2.)
        setup = None, None, current, linear, None, {}
        center = dict.fromkeys(guard.QT, 1.)
        anchor = dict(bias=-.005, baseline=metrics(), half=metrics(1.045))
        with self.assertRaises(guard.CenterRejected) as failure:
            guard.Guard(lambda k: metrics(1.045 if k == center else 1.), current, center, {}, peak_margin=.04)
        stopped = failure.exception
        record = dict(bias=-.005, margin=.04, baseline=stopped.baseline, prediction=stopped.prediction)
        study.check_center(record, anchor, setup, .04, stopped=True)
        with self.assertRaisesRegex(ValueError, "verdict"):
            study.check_center(record, anchor, setup, .05, stopped=True)

    def test_exposure_includes_previous_attempts_and_excludes_unused_suffix(self):
        rows = [row(i) for i in range(budget.SEARCH)]
        rows[3] = row(3, 1.002)
        rows[8] = row(8, 1.001, True)
        fresh = {3: [budget.review.Confirmation(1.002, 1.002, 1.002)]*budget.DRAWS}
        observations, indices = study.reachable(rows)
        self.assertEqual(indices, (3, 8))
        for violated in (False, True):
            rows[1] = row(1, violation=violated)
            result = budget.evaluate(observations, study.CAP, study.POLICY, fresh, rows, include_exposure=True)
            self.assertEqual((result["images"], result["passed"]), (30, 1.))
            self.assertEqual((result["over_limit"], result["exposed"]), (violated, violated))
            self.assertEqual(result["clean_pass"], 1.-violated)

    def test_review_filter_cannot_undo_exposure_to_an_earlier_setting(self):
        rows = [row(i) for i in range(budget.SEARCH)]
        rows[1] = row(1, 1.001, True)
        rows[5] = row(5, 1.003)
        history = [dict(model=metrics(1.045 if i == 1 else 1.), failed=[]) for i in range(1, len(rows))]
        observations, indices = study.reachable(rows, dict(baseline=metrics(), history=history))
        self.assertEqual(study.reachable(rows)[1], (1, 5))
        self.assertEqual(indices, (5,))
        fresh = {5: [budget.review.Confirmation(1.003, 1.003, 1.003)]*budget.DRAWS}
        result = budget.evaluate(observations, study.CAP, study.POLICY, fresh, rows, include_exposure=True)
        self.assertEqual((result["passed"], result["exposed"], result["clean_pass"]), (1., 1., 0.))

    def test_failed_review_counts_later_trials_even_when_holding(self):
        rows = [row(i) for i in range(budget.SEARCH)]
        rows[1] = row(1, 1.001)
        rows[9] = row(9, violation=True)
        rows[20] = row(20, violation=True)
        fresh = {1: [budget.review.Confirmation(1.04, 1.04, 1.04)]*budget.DRAWS}
        observations, indices = study.reachable(rows)
        self.assertEqual(indices, (1,))
        result = budget.evaluate(observations, study.CAP, study.POLICY, fresh, rows, include_exposure=True)
        self.assertEqual((result["images"], result["hold"]), (66, 1.))
        self.assertEqual((result["over_limit"], result["exposed"], result["clean_pass"]), (1., 1., 0.))
