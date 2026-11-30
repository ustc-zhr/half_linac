import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import numpy as np

from scripts import preview_wp2_01_sensitivity as study
from scripts.check_wp2_01_contract import CONTRACT, load_json


PROTOCOL = CONTRACT / "protocol.json"
INPUTS = CONTRACT / "examples/synthetic/sensitivity-input.json"


class TestWP201Sensitivity(unittest.TestCase):
    def test_preview_uses_registered_strengths_and_calibration_only_design(self):
        def synthetic_map(context, request, state, snapshot, run_dir):
            self.assertEqual((request.reference_element, request.reference_edge), ("QT02", "entrance"))
            self.assertTrue(run_dir.is_dir())
            self.assertEqual(set(snapshot.lattice_overrides), {"QT02"})
            k1 = snapshot.lattice_overrides["QT02"]["K1"]
            matrix = np.eye(6)
            matrix[0, 1] = k1
            matrix[2, 3] = 2 * k1
            return {"PRF06/sigx": (2 - k1) / 1000, "PRF06/sigy": k1 / 1000}, {"PRF06": matrix.tolist()}

        with TemporaryDirectory() as directory, patch.object(study, "predict", side_effect=synthetic_map) as predict:
            output = Path(directory) / "preview"
            with patch.object(study.shutil, "which", return_value=sys.executable):
                report = load_json(study.preview(PROTOCOL, INPUTS, output))
                with self.assertRaises(FileExistsError):
                    study.preview(PROTOCOL, INPUTS, output)
            self.assertEqual(predict.call_count, 13)
        self.assertEqual(report["site_envelope_status"], "pending_site_confirmation")
        self.assertEqual(report["sampled_k1_range_m2"], [0.6, 1.4])
        design = report["calibration_design_unweighted"]["x"]
        self.assertEqual(design["measurement_count"], 7)
        self.assertEqual(design["rank"], 3)
        for point in report["points"]:
            self.assertAlmostEqual(point["d_sigma_d_k1_mm_per_m_inv2"]["x"], -1.0)
            self.assertAlmostEqual(point["d_sigma_d_k1_mm_per_m_inv2"]["y"], 1.0)
            self.assertAlmostEqual(point["roi_margin_mm"]["y"], 8.262 - 4 * point["sigma_mm"]["y"])

    def test_wrong_protocol_hash_is_rejected_before_model_preparation(self):
        inputs = load_json(INPUTS)
        inputs["protocol_sha256"] = "0" * 64
        with TemporaryDirectory() as directory, patch.object(study, "prepare_model") as prepare:
            path = Path(directory) / "inputs.json"
            path.write_text(json.dumps(inputs), encoding="utf-8")
            output = Path(directory) / "preview"
            with self.assertRaisesRegex(ValueError, "Manifest protocol SHA-256"):
                study.preview(PROTOCOL, path, output)
            prepare.assert_not_called()
            self.assertFalse(output.exists())

    def test_rank_deficiency_and_roi_clipping_are_reported(self):
        points = study._scan_points(load_json(PROTOCOL), 1.0, 0.4)
        for point in points:
            point.update(transfer_matrix=np.eye(6).tolist(), sigma_mm={"x": 1.0, "y": 2.0})
        fov = {"roi_bounds_mm": {"x": [-10, 10], "y": [-5, 5]}}
        design, envelope = study._summarize(points, fov, 4, {"x": 0, "y": 0})
        self.assertEqual(design["x"]["rank"], 1)
        self.assertIsNone(design["x"]["condition_number"])
        self.assertTrue(envelope["x"]["inside_roi_at_all_points"])
        self.assertFalse(envelope["y"]["inside_roi_at_all_points"])
        self.assertEqual(envelope["y"]["min_roi_margin_mm"], -3.0)


if __name__ == "__main__":
    unittest.main()
