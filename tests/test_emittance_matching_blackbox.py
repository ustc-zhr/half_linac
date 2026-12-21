"""VM-only black-box search and frozen tracking integration."""
from copy import deepcopy
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np

from repo_bootstrap import ensure_repo_import_path
ensure_repo_import_path(__file__)
from half_linac.src.apps.emit_measure import matching_tracking as tracking
from half_linac.src.apps.emit_measure.algorithms import matching_blackbox as bb
from half_linac.src.apps.emit_measure.matching import Cancelled, load_result, save_result
from tests import test_emittance_matching_tracking as fixtures


def stage(value=1.05):
    plane = dict(beta=1., alpha=0., bmag=value, peak_mm=.5, norm_um=10.)
    return dict(particles=20, lost=0, x=plane.copy(), y=plane.copy())


class SearchTests(unittest.TestCase):
    def test_clipped_local_bounds_and_budget_both_algorithms(self):
        for method in ("BO", "RCDS"):
            options = bb.SearchOptions(method, 6, .2)
            seen = []
            report = bb.search(options, {"q": 0.}, {"q": .95}, {"q": (-1., 1.)}, {},
                               lambda k: stage(1+(k["q"]-.88)**2), seen.append)
            self.assertEqual(report["bounds"]["q"], [.75, 1.])
            self.assertEqual(len(seen), 8)
            self.assertTrue(all(.75 <= r["k1"]["q"] <= 1. for r in seen[1:]))
            self.assertLessEqual(seen[report["best"]]["worst"], seen[1]["worst"])

    def test_optical_improvement_cannot_offset_quality_violations(self):
        samples = [stage(1.2), stage(1.1), stage(1.), stage(1.), stage(1.), stage(1.02)]
        samples[2]["lost"] = 1
        samples[3]["x"]["norm_um"] = 10.51
        samples[4]["y"]["peak_mm"] = .52
        with patch.object(bb.emittance_constrained_bo, "optimize_currents",
                          side_effect=lambda sample, *a, **k: [sample([p]) for p in (.91, .9, .89, .88)]):
            report = bb.search(bb.SearchOptions(budget=4, radius=.2), {"q": 0.}, {"q": 1.},
                               {"q": (-2., 2.)}, {"y": .00051}, lambda k: samples.pop(0))
        self.assertEqual(report["best"], 5)
        self.assertEqual([r["violations"] for r in report["history"][2:]],
                         [["loss"], ["X εₙ"], ["Y peak RMS"], []])

    def test_no_solution_and_invalid_inputs(self):
        for kwargs in ({"method": "test"}, {"budget": 3}, {"radius": np.nan}, {"margin": -1.}):
            with self.assertRaises(ValueError):
                bb.SearchOptions(**kwargs)
        opt = bb.SearchOptions(budget=4)
        for seed in (np.nan, 3.):
            with self.assertRaises(ValueError):
                bb.search(opt, {"q": 0.}, {"q": seed}, {"q": (-1., 1.)}, {}, self.fail)
        report = bb.search(opt, {"q": 0.}, {"q": 0.}, {"q": (-1., 1.)}, {"x": .0002}, lambda k: stage())
        self.assertIsNone(report["best"])
        self.assertTrue(report["history"][1]["cached"])


class TrackingSearchTests(unittest.TestCase):
    def setUp(self):
        fixture = fixtures.MatchingTrackingTests()
        self.fixture = fixture
        self.addCleanup(fixture.doCleanups)
        fixture.setUp()
        fixture.maps[-1, 1, 5] = 0.
        fixture.result.request.update(tolerance=.01, envelope_m={},
                                      magnets=dict(QL07=dict(lower=.3, upper=.81, max_change=.2)))
        self.options = bb.SearchOptions(budget=4)

    def optimize(self, **kwargs):
        f = self.fixture
        return tracking.optimize_tracking(f.context, f.model, f.result, self.options, **kwargs)

    def test_original_suggestion_and_vm_unchanged_archive_checked(self):
        f = self.fixture
        original = deepcopy(f.result)
        obs = deepcopy(f.run)
        report = self.optimize()
        f.freeze.assert_called_once()
        f.read.assert_called_once()
        self.assertEqual(original, f.result)
        self.assertEqual(f.run, obs)
        self.assertEqual(len(f.states), 6)
        self.assertEqual(report["best"], 0)
        for state in f.states[1:]:
            self.assertLessEqual(float(state["lattice"]["QL07"]["K1"]), .8)
            self.assertEqual(float(state["lattice"]["QL08"]["K1"]), -.3)
        f.result.blackbox = report
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp)/"matching.json"
            save_result(path, f.result)
            self.assertEqual(load_result(path)[0].blackbox, report)
            payload = json.loads(path.read_text())
            self.assertNotIn("blackbox", payload["result"])
            for update in ({"record_id": "other"}, {"target_twiss": {}}, {"best": 4}):
                with patch.dict(payload["blackbox"], update):
                    path.write_text(json.dumps(payload))
                    with self.assertRaisesRegex(ValueError, "Black-box|black-box"):
                        load_result(path)

    def test_cancel_and_entrance_change_abort_without_publishing(self):
        f = self.fixture
        with self.assertRaises(Cancelled):
            self.optimize(cancelled=lambda: bool(f.states))
        self.assertIsNone(f.result.blackbox)
        f.states.clear()

        def drift(*args):
            cen, sigma = f.particles(*args)
            sigma[f.start, 0, 0] *= len(f.states)
            return cen, sigma

        f.track.side_effect = drift
        with self.assertRaisesRegex(ValueError, "entrance"):
            self.optimize()

    def test_reject_wrong_backend_and_dispersive_planes(self):
        f = self.fixture
        with patch.dict(f.result.request["measurement"], backend="real"):
            with self.assertRaisesRegex(ValueError, "HALF VM"):
                self.optimize()
        f.read.assert_not_called()
        f.maps[-1, 1, 5] = .001
        with self.assertRaisesRegex(ValueError, "dispersion"):
            self.optimize()
