"""Paired Matching verification without devices or a running VM."""
from copy import deepcopy
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np

from scripts.check_emittance_matching import isolated_model, load_app_context
from half_linac.src.apps.emit_measure import matching_tracking as tracking
from half_linac.src.apps.emit_measure.matching import Cancelled, MatchingResult, load_result, save_result
from half_linac.src.apps.emit_measure.matching_tracking_quality import comparison_notes, history_rows, target_rows


class MatchingTrackingTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.context = load_app_context("emit_measure", machine_id="half", control_backend="vm")
        self.model = isolated_model(Path(temp.name))
        state = deepcopy(self.model.state)
        # A VM branch may differ beyond the target.
        self.start = self.model.names.index("QL07")
        self.stop = self.model.names.index("QL09")
        state["usedline"] = self.model.names[:self.stop+1] + ["OTHER"]
        self.run = dict(input_state=state, session="offline", calculation=1, input_version="test")
        self.states = []
        self.addCleanup(patch.stopall)
        self.read = patch.object(tracking.particles, "read_observation", return_value=self.run).start()
        self.freeze = patch.object(tracking.particles, "freeze_vm_inputs", return_value={
            "vm_run": {"session": "test", "calculation": 3}, "rf": {"C1": {"PHASE": 3}},
            "files": {"beam.sdds": {"sha256": "abc"}}, "charge": {}}).start()
        self.track = patch.object(tracking.particles, "run_particle_tracking", side_effect=self.particles).start()
        n = self.stop-self.start+1
        self.maps = np.stack([np.eye(6)]*n)
        self.maps[-1, 1, 5] = .3
        patch.object(tracking.particles, "_segment_maps", return_value=self.maps).start()
        rows = [dict(element="QL07", edge="entrance", s_m=0.)]
        rows.extend(dict(element=name, edge="exit", s_m=i+1)
                    for i, name in enumerate(self.model.names[self.start:self.stop]))
        rows[-1].update(element="QL09", edge="entrance")
        rows.insert(1, dict(element="QL07", edge="interior", s_m=.2))
        request = dict(measurement=dict(machine="half", backend="vm", line="ALL_MAIN",
                                        overrides={"QL07": {"K1": .6}, "QL08": {"K1": -.3}}),
                       target=dict(element="QL09", edge="entrance"),
                       target_twiss={p: dict(beta=1., alpha=0.) for p in "xy"})
        initial = dict(energy_mev=114., planes={p: dict(beta=1., alpha=0., emittance=1e-6) for p in "xy"})
        start = dict(element="QL07", edge="entrance")
        self.result = MatchingResult(request, self.model.snapshot, start, initial, {}, {},
                                     {"x": rows}, {"QL07": dict(current=.6, suggested=.8)}, "model_improved", {})

    def particles(self, section, state, folder, cancelled):
        self.states.append(deepcopy(state))
        n = len(section.names)+1
        counts = np.full(n, 80)
        counts[0], counts[-1] = 100, 78 if len(self.states) == 1 else 79
        cen = dict(Particles=counts, pCentral=[220.]*n, Cdelta=[0.]*n, s=np.arange(n))
        sigma = np.stack([np.eye(6)*1e-6]*n)
        sigma[-2, 0, 0] *= 9
        sigma[-1, 0, 0] *= 4
        return cen, sigma

    def verify(self):
        return tracking.verify_tracking(self.context, self.model, self.result)

    def test_single_snapshot_target_entrance_projected_metrics_and_segment_loss(self):
        original = deepcopy(self.run)
        report = self.verify()
        self.read.assert_called_once()
        self.freeze.assert_called_once()
        self.assertEqual(self.run, original)
        before, after = self.states
        self.assertEqual(before["usedline"], self.model.names[:self.stop])
        self.assertEqual(before["lattice"]["QL07"]["K1"], "0.6")
        self.assertEqual(before["lattice"]["QL08"]["K1"], "-0.3")
        before["lattice"]["QL07"]["K1"] = "0.8"
        self.assertEqual(before, after)
        self.assertEqual(report["before"]["lost"], 2)
        self.assertEqual(report["after"]["transmission"], 98.75)
        x = report["after"]["x"]
        self.assertIsNone(x["bmag"])
        self.assertAlmostEqual(report["after"]["y"]["bmag"], 1.)
        self.assertAlmostEqual(x["peak_mm"], 3.)
        self.assertEqual(x["peak_m"], self.stop-self.start-1)
        self.assertAlmostEqual(x["growth_pct"], 100.)
        self.assertAlmostEqual(x["rms_mm"], 2.)
        self.assertAlmostEqual(x["linear6"][-1], 1.)

    def test_reject_stale_and_incompatible_inputs_before_tracking(self):
        request = self.result.request
        with patch.dict(request["measurement"], backend="live"):
            with self.assertRaisesRegex(ValueError, "HALF VM"):
                self.verify()
        self.read.assert_not_called()
        with patch.dict(request["measurement"]["overrides"]["QL08"], K1=None):
            with self.assertRaisesRegex(ValueError, "QL08"):
                self.verify()
        with patch.dict(self.result.magnets["QL07"], current=.7):
            with self.assertRaisesRegex(ValueError, "QL07"):
                self.verify()
        self.run["input_state"]["usedline"][self.stop] = "WRONG"
        with self.assertRaisesRegex(ValueError, "paths differ"):
            self.verify()
        self.track.assert_not_called()

    def test_roundtrip_keeps_provenance_and_rejects_unrelated_or_incomplete_reports(self):
        self.result.tracking = self.verify()
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder)/"matching.json"
            save_result(path, self.result)
            data = json.loads(path.read_text())
            self.assertNotIn("tracking", data["result"])
            saved = load_result(path)[0].tracking
            self.assertEqual(saved, self.result.tracking)
            self.assertEqual(saved["inputs"]["rf"]["C1"]["PHASE"], 3)
            self.assertEqual(saved["inputs"]["files"]["beam.sdds"]["sha256"], "abc")
            self.assertEqual(saved["inputs"]["suggested_k1"], {"QL07": .8, "QL08": -.3})
            for edit in ({"record_id": "another"}, {"fingerprint": "another"},
                         {"inputs": dict(saved["inputs"], suggested_k1={})},
                         {"after": dict(saved["after"], s_m=[0.])}):
                with patch.dict(data["tracking"], edit):
                    path.write_text(json.dumps(data))
                    with self.assertRaisesRegex(ValueError, "[Tt]racking"):
                        load_result(path)

    def test_four_way_comparison_partial_measurement_and_k1_disagreement(self):
        r = self.result
        r.tracking = self.verify()
        r.request.update(target_twiss=None, envelope_m={"x": .002})
        row = dict(beta=2., alpha=1., emittance=2e-6, energy_mev=114., sigma_m=.002)
        r.design = r.candidate = {p: [row] for p in "xy"}
        r.diagnostics["after_bmag"] = dict(x=1., y=1.)
        comparison = dict(energy_mev=114., kind="remeasurement_transport", tolerance=.02,
                          measurement=dict(overrides={"QL07": {"K1": .9}}),
                          planes={"x": dict(measured=row, bmag=1.05), "y": dict(measured=None)})
        rows = {label: values for label, *values in target_rows(r, comparison)}
        self.assertEqual(rows["X Bmag"], [1., 1., None, None])
        self.assertEqual(rows["X RMS [mm]"][:2], [2., 2.])
        self.assertAlmostEqual(rows["X RMS [mm]"][-1], 2.)
        self.assertGreater(rows["X εₙ [µm]"][-1], 400)
        self.assertIsNone(rows["Y β [m]"][-1])
        self.assertEqual(rows["Transmission [%]"], [None, None, 98.75, None])
        notes = "\n".join(comparison_notes(r, comparison))
        for expected in ("X vs 6D", "Y vs 2D", "limit 2", "Transported", "QL07 +0.1", "QL08"):
            self.assertIn(expected, notes)

    def test_history_identifies_changed_physics_and_rejects_different_targets(self):
        r = self.result
        r.tracking = self.verify()
        other = deepcopy(r)
        other.tracking["inputs"]["rf"]["C1"]["PHASE"] = 4
        other.tracking["inputs"]["files"]["beam.sdds"]["sha256"] = "def"
        other.tracking["after"]["x"]["beta"] = 4.
        rows, changes = history_rows(r, other)
        self.assertEqual(changes, ["RF", "particle/wake files"])
        self.assertEqual(rows[0][1], 4.)
        self.assertNotEqual(rows[0][1], rows[0][2])
        other.request["target"]["edge"] = "exit"
        with self.assertRaisesRegex(ValueError, "segment"):
            history_rows(r, other)

    def test_different_entrance_or_cancelled_pair_cannot_be_compared(self):
        def changed(*args):
            cen, sigma = self.particles(*args)
            if len(self.states) == 2:
                sigma[self.start, 0, 0] *= 2
            return cen, sigma

        self.track.side_effect = changed
        with self.assertRaisesRegex(ValueError, "beam changed"):
            self.verify()
        self.track.side_effect = InterruptedError
        with self.assertRaises(Cancelled):
            self.verify()
