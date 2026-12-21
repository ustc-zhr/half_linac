"""Offline scan-to-matching checks. No GUI, EPICS or tracking subprocesses."""
from types import SimpleNamespace
from unittest import TestCase

import numpy as np

from scripts import validate_matching_scan_workflow as study


class ScanWorkflowTests(TestCase):
    def test_scan_pairing_and_fixed_windows(self):
        self.assertEqual([(f, g) for _, f, _, g in study.scenarios()],
                         [("PRF03", "A"), ("PRF03", "B"), ("PRF07", "B"), ("PRF07", "D"),
                          ("PRF08", "B"), ("PRF08", "D")])
        self.assertNotIn("subset", study.methods("PRF08"))
        with self.assertRaises(ValueError):
            study.fit_summary([], "PRF08", "subset", 2200.)

    def test_selected_image_fits_and_archive_units(self):
        rows = []
        for k in np.linspace(-1, 1, 15):
            sigma = np.sqrt(.04+.01*k*k)
            rows.append(dict(k=k, maps=[[1., k], [1., k]], image=[sigma, sigma]))
        rows[0]["image"] = [None, None]
        invalid = study.fit_summary(rows, "PRF03", "image", 114.)
        self.assertEqual(invalid["xplane"]["status"], "invalid_width")
        summary = study.fit_summary(rows, "PRF03", "subset", 114.)
        model = SimpleNamespace(names=[*study.env.QL, "PRF03"], fingerprint="f",
                                backend=SimpleNamespace(line_name="ALL_ESA"))
        k = {n: i*.1 for i, n in enumerate(study.env.QL)}
        m = study.measurement(model, "QL09", "PRF03", 114., summary, k)
        self.assertEqual(m.point, study.match.Point("QL09"))
        self.assertEqual(m.overrides, {n: {"K1": v} for n, v in k.items()})
        for p in "xy":
            self.assertAlmostEqual(m.planes[p].beta, 2.)
            self.assertAlmostEqual(m.planes[p].emittance, 2.e-8, places=14)

    def test_decision_requires_both_planes(self):
        good = dict(x=1.01, y=1.)
        bad = dict(x=1., y=1.011)
        self.assertEqual(study.decision(None, good), "invalid")
        self.assertEqual(study.decision(good, good), "accept")
        self.assertEqual(study.decision(bad, bad), "continue")
        self.assertEqual(study.decision(good, bad), "false_accept")
        self.assertEqual(study.decision(bad, good), "false_reject")

    def test_limit_center_is_original_even_after_first_stage(self):
        bounds = study.limits({"QL07": 2.2, "QT01": -1.7}, {"QL07": 4., "QT01": -1.3})
        self.assertEqual(bounds["QL07"].bounds(2.2), (2., 3.2))
        self.assertEqual(bounds["QT01"].bounds(-1.7), (-2.3, -.7))
