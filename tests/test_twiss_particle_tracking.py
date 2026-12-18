"""No EPICS access or VM process. Integration uses a local HALF model and SDDS file."""
from copy import deepcopy
import json
from pathlib import Path
import shutil
import tempfile
import unittest
from unittest.mock import patch

import numpy as np

from scripts.check_emittance_matching import isolated_model, load_app_context
from half_linac.src.apps.emit_measure import twiss_particle_tracking as pt
from half_linac.src.apps.emit_measure.twiss_snapshot import design_snapshot, select_snapshot


class ParticleTrackingTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.context = load_app_context("emit_measure", machine_id="half", control_backend="vm")
        self.model = isolated_model(self.root, line_name="ALL_ESA")
        state = deepcopy(self.model.state)
        state["control"].pop("bunched_beam")
        state["control"]["sdds_beam"] = dict(input='"HALFpre_1A_main_n30000.dat"', input_type='"elegant"',
                                              center_arrival_time="1", sample_interval="1")
        self.run_data = dict(input_state=state, calculation=5, input_version="test", session="offline")
        self.observation = patch.object(pt, "read_observation", return_value=self.run_data).start()
        self.addCleanup(patch.stopall)
        selection = select_snapshot(self.context, self.model, design_snapshot(self.context, self.model))
        self.req = dict(line="ALL_ESA", source="QT02", edge="entrance", snapshot=selection,
                        snapshot_source="Design")

    def prepare(self):
        return pt.prepare_tracking_case(self.context, self.model, self.req, self.root)

    def test_freeze_files_and_k1_override_preserves_vm(self):
        original = deepcopy(self.run_data)
        for item in self.req["snapshot"]["fields"]:
            if item["element_id"] == "QT02":
                item["value"] = 1.65
        self.req["edge"] = "exit"
        state, ref, inputs = self.prepare()
        self.assertEqual(ref, self.model.names.index("QT02")+1)
        self.assertEqual(state["lattice"]["QT02"]["K1"], "1.65")
        self.assertEqual(state["lattice"]["PRF09"]["DISABLE"], "1")
        self.assertEqual(len(inputs["files"]), 3)
        self.assertTrue(all((self.root / item["file"]).is_file() for item in inputs["files"].values()))
        self.assertEqual(self.run_data, original)
        self.req["archived_inputs"] = inputs
        next(iter(inputs["files"].values()))["sha256"] = "changed"
        with self.assertRaisesRegex(ValueError, "differ from archive"):
            self.prepare()

    def test_missing_snapshot_beam_or_incompatible_line(self):
        fields = self.req["snapshot"]["fields"]
        field = fields.pop()
        with self.assertRaisesRegex(ValueError, "Complete"):
            self.prepare()
        self.observation.assert_not_called()
        fields.append(field)
        state = self.run_data["input_state"]
        state["control"]["sdds_beam"]["input"] = "no_such_file_for_test"
        with self.assertRaisesRegex(ValueError, "Missing VM input"):
            self.prepare()
        state["usedline"].pop()
        with self.assertRaisesRegex(ValueError, "full line"):
            self.prepare()

    def test_coupled_transport_with_dispersion_matches_particles(self):
        rng = np.random.default_rng(2)
        beam = rng.normal(size=(6, 2000))
        beam[0] += .5*beam[5]
        beam[3] -= beam[4]
        sigma = np.cov(beam, bias=True)
        maps = np.stack([np.eye(6), np.eye(6)])
        maps[1, 0, 1] = maps[1, 2, 3] = 1.5
        maps[1, 0, 5] = .6
        maps[1, 2, 4] = .2
        maps[1, 3, 1] = -.1
        for offset in (0, 2):
            result = pt.build_linear_profiles(sigma, maps, offset)
            for key in pt.LINEAR:
                np.testing.assert_allclose(result[key][0], sigma[offset:offset+2, offset:offset+2], atol=1e-12)
            expected = np.cov((maps[1] @ beam)[offset:offset+2], bias=True)
            np.testing.assert_allclose(result["linear6"][1], expected, rtol=1e-12)
            self.assertFalse(np.allclose(result["linear2"][1], expected))

    def test_loss_invalid_moments_and_reference_boundaries(self):
        state = dict(usedline=["M", "M"], lattice={"M": {"TYPE": "MARK"}})
        cen = dict(Particles=[100, 95, 0], pCentral=[20, 30, 30], Cdelta=[0]*3, s=[0., 0., 1.])
        sigma = np.stack([np.eye(6), np.eye(6), np.zeros((6, 6))])
        maps = np.stack([np.eye(6)]*2)
        result = pt.compare_tracking_profiles(state, cen, sigma, maps, 1)
        for profile in result.values():
            tr = profile["curves"]["tracking"]
            self.assertEqual(tr[1]["transmission"], 95.)
            self.assertIsNone(tr[2]["beta"])
            self.assertAlmostEqual(tr[1]["norm_um"]/tr[0]["norm_um"], 1.5)
            self.assertEqual([r["index"] for r in profile["differences"]["linear6"]], [1])
        with self.assertRaisesRegex(ValueError, "reference"):
            pt.compare_tracking_profiles(state, cen, sigma, maps[:1], 2)

    def test_cancel_only_the_child_and_reap(self):
        state, _, _ = self.prepare()
        with patch.object(pt.subprocess, "Popen") as factory:
            child = factory.return_value.__enter__.return_value
            child.poll.return_value = None
            child.wait.side_effect = [pt.subprocess.TimeoutExpired("elegant", 2), 0]
            with self.assertRaises(InterruptedError):
                pt.run_particle_tracking(self.model, state, self.root, iter([False, True]).__next__)
            child.terminate.assert_called_once()
            child.kill.assert_called_once()
            self.assertEqual(child.wait.call_count, 2)
            self.assertEqual(factory.call_args.kwargs["cwd"], self.root)

    @unittest.skipUnless(shutil.which("elegant"), "requires Elegant")
    def test_full_esa_and_reference_closure(self):
        result = pt.run_tracking_comparison(self.context, self.model, self.req)
        self.assertTrue(result["inputs"]["particles"] > 0)
        self.assertEqual(result["end_element"], "ENY")
        json.dumps(result, allow_nan=False)
        for plane in pt.PLANES:
            data = result["profiles"][plane]
            self.assertEqual(len(data["curves"]["tracking"]), len(self.model.names)+1)
            for key in pt.LINEAR:
                delta = data["differences"][key][0]
                self.assertEqual(delta["index"], self.model.names.index("QT02"))
                for field in ("bmag", "rms_relative", "emit_relative", "beta_relative", "delta_alpha"):
                    self.assertLess(abs(delta[field]), 1e-8)
