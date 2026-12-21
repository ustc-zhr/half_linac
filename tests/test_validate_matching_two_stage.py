"""Offline regression checks for HALF V3.6. No Elegant processes or PV access."""
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase
from unittest.mock import patch

import numpy as np

from scripts import validate_matching_two_stage as study


class TwoStageTests(TestCase):
    def test_second_stage_uses_matched_entrance_and_same_injector(self):
        with TemporaryDirectory() as tmp:
            base, branch, updated = [Path(tmp)/n for n in ("inputs", "B", "updated")]
            base.mkdir()
            branch.mkdir()
            for name in ("workflow.json", "input.sdds", "check.json", "check.cen", "QT01.out"):
                (base/name).write_text("original "+name)
            for name in ("tracking.json", "tracking.cen", "QT01.out"):
                (branch/name).write_text("matched "+name)
            study.qt_inputs(base, branch, updated)
            self.assertEqual((updated/"QT01.out").read_text(), "matched QT01.out")
            self.assertEqual((updated/"check.cen").read_text(), "matched tracking.cen")
            self.assertEqual((updated/"check.json").read_text(), "matched tracking.json")
            self.assertEqual((updated/"input.sdds").read_text(), "original input.sdds")
            self.assertEqual((base/"QT01.out").read_text(), "original QT01.out")

    def test_same_particle_count_cannot_hide_a_stale_entrance(self):
        beam = np.zeros((6, 2))
        changed = beam.copy()
        changed[4, 1] = 1.e-12
        with patch.object(study.study, "source_data", return_value=(beam, 1., 1.)), \
                patch.object(study.v2, "load_beam", return_value=changed):
            with self.assertRaises(AssertionError):
                study.check_source(Path("."), Path("."), dict(ElementName=["CHECK_QT01"]), "QT01")

    def test_lattice_changes_are_limited_to_selected_settings(self):
        original = {"QL": {"K1": "1.0"}, "QT": {"K1": "2.0"}}
        actual = {"QL": {"K1": "1.5"}, "QT": {"K1": "2.0"}}
        study.check_settings(original, actual, {"QL": 1.5})
        with self.assertRaisesRegex(ValueError, "QL"):
            study.check_settings(original, actual, {})
        with self.assertRaisesRegex(ValueError, "QT"):
            study.check_settings(original, actual, {"QL": 1.5, "QT": 2.5})

    def test_dispersion_suppresses_only_affected_bmag(self):
        sigma = np.eye(6)
        sigma[0, 5] = sigma[5, 0] = .2
        design = dict(beta_x_m=1., alpha_x=0., dx_m=0., dxp_rad=0.)
        twi = dict(etax=[0.], etaxp=[0.])
        def score():
            return study.optics(sigma, 100., design, twi, 0, "x", 0)
        self.assertEqual(score()["x_bmag"], 1.)
        self.assertEqual(score()["x_delta_slope_m"], .2)
        twi["etaxp"] = [.02]
        self.assertIsNone(score()["x_bmag"])
        twi["etaxp"] = [0.]
        design["dx_m"] = -.75
        self.assertIsNone(score()["x_bmag"])
        self.assertEqual(score()["x_rms_mm"], 1000.)

    def test_segment_peaks_and_losses_keep_repeated_elements_separate(self):
        names = ["QL07_in", "QL12", "COLLI", "COLLI", "QT01_in", "QT06", "ENY"]
        rows = [dict(element=n, s_m=i, particles=count, x_rms_mm=i, y_rms_mm=7-i)
                for i, (n, count) in enumerate(zip(names, (100, 100, 95, 92, 92, 92, 92)))]
        result = study.summarize(rows)
        self.assertEqual([r["count"] for r in result["losses"]], [5, 3])
        self.assertEqual(result["peaks"]["QT01_in"]["x"]["rms_mm"], 4)
        self.assertEqual(result["peaks"]["QT01_in"]["y"]["rms_mm"], 6)
        rows[-1]["particles"] += 1
        with self.assertRaises(ValueError):
            study.summarize(rows)

    def test_qt_reuse_pairs_settings_and_entrances(self):
        assets = study.ROOT/"docs/analysis/assets"
        original = study.read(assets/"half_matching_two_stage.json")
        replay = study.read(assets/"half_matching_two_stage_qt_reuse.json")
        self.assertEqual(replay["C"]["magnets"], replay["E"]["magnets"])
        self.assertNotEqual(replay["D"]["magnets"], replay["E"]["magnets"])
        for key in "BCED":
            row = replay[key]
            stations = original["groups"]["B" if key == "E" else key]["stations"]
            self.assertEqual(row["qt01_particles"], stations["QT01_in"]["particles"])
            expected = original["original_k1"] if key == "B" else original["stages"][
                "second" if key == "D" else "single"]["k1"]
            self.assertEqual(set(row["magnets"]), set(original["stages"]["second"]["k1"]))
            for n, values in row["magnets"].items():
                self.assertEqual(values["K1"], expected[n])
            for p in ("x", "y"):
                self.assertGreaterEqual(row[p]["linear"], 1.-1.e-10)
                if key != "E":
                    self.assertAlmostEqual(row[p]["tracking"], stations["QT06"][p+"_bmag"])
