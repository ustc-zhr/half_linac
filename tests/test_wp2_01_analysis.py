from copy import deepcopy
from datetime import datetime, timedelta, timezone
from fractions import Fraction
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import numpy as np

from scripts import analyze_wp2_01 as analysis
from scripts.check_wp2_01_contract import CONTRACT, load_json, protocol_digest


TRUE_MOMENTS = {"x": (1.1e-6, -0.7e-6, 2.6e-6), "y": (0.9e-6, 0.2e-6, 1.9e-6)}
PSF_MM = {"x": 0.15, "y": 0.12}


def _json_file(path, payload):
    with path.open("x", encoding="utf-8") as stream:
        json.dump(payload, stream, indent=2, allow_nan=False)
    return path


def _reference(root, file):
    return {"path": file.relative_to(root).as_posix(), "sha256": analysis.file_digest(file)}


def _model_run(root, point, k1, matrix, start):
    run = root / point["point_id"]
    run.mkdir()
    run_id = f"synthetic-{point['point_id']}"
    pv_name = "SYNTHETIC:QT02:K1_TOTAL"
    machine = {"schema_version": "1", "snapshot_id": run_id, "machine": {"id": "half", "control_backend": "real"},
               "capture": {"status": "complete", "consistency": "synthetic", "started_at": start.isoformat(),
                           "finished_at": (start + timedelta(seconds=1)).isoformat()},
               "entries": [{"key": "QT02/K1_total", "quality": "ok", "alarm_severity": 0, "alarm_status": 0,
                            "native_count": 1, "unit": "1/m^2", "pv_name": pv_name, "value": k1,
                            "source_timestamp": start.timestamp()}]}
    machine_hash = analysis.digest(machine)
    model = {"schema_version": "1", "machine_id": "half", "control_backend": "real",
             "extra_metadata": {"machine_snapshot_id": run_id, "machine_snapshot_hash": machine_hash, "synthetic": True},
             "fields": [{"element_id": "QT02", "field_name": "K1", "source_pv": pv_name, "source_value": k1,
                         "model_unit": "1/m^2", "conversion": {"type": "direct"}, "status": "ok", "value": k1}]}
    request = {"schema": "digital_shadow_request_v1", "model_line": "EMIT_QT02_PRF06", "reference_element": "QT02",
               "reference_edge": "entrance", "beam": {"energy_mev": 100.0, "provenance": "synthetic"}}
    input_hash = analysis.digest({"machine": machine, "model": model, "request": request})
    result = {"run_id": run_id, "input_hash": input_hash, "transfer_matrices": {"PRF06": matrix.tolist()}}
    payloads = {"machine_snapshot": machine, "model_snapshot": model, "model_result": result, "request": request}
    files = {name: _json_file(run / ("result.json" if name == "model_result" else f"{name}.json"), payload)
             for name, payload in payloads.items()}
    _json_file(run / "manifest.json", {"schema": "digital_shadow_run_v1", "run_id": run_id, "status": "complete",
                                      "snapshot_id": run_id, "snapshot_hash": machine_hash, "input_hash": input_hash,
                                      "artifacts": {file.name: analysis.file_digest(file) for file in files.values()}})
    return {name: _reference(root, files[name]) for name in ("machine_snapshot", "model_snapshot", "model_result")}


def write_synthetic_session(root):
    """Create a deterministic 13-point archive using analytic transport and synthetic pixels."""
    root.mkdir()
    protocol = load_json(CONTRACT / "protocol.json")
    manifest = load_json(CONTRACT / "sample-manifest.template.json")
    manifest.update(session_id="wp2-01-synthetic-full", data_origin="synthetic")
    pixel, shape = 0.20, (96, 96)
    y, x = np.indices(shape, dtype=float)
    x = (x - (shape[1] - 1) / 2) * pixel
    y = (y - (shape[0] - 1) / 2) * pixel
    dark = np.full(shape, 100, dtype=np.float32)
    dark_path = root / "dark.npy"
    np.save(dark_path, dark)
    camera = {"schema": "half_wp2_01_camera_v1", "screen": "PRF06", "algorithm": "projection_rms_v1",
              "geometry": {"shape": [shape[1], shape[0]], "pixel_width_mm": pixel, "flip_y": True,
                           "roi": {"x": 0, "y": 0, "width": shape[1], "height": shape[0]}},
              "dark_frame": _reference(root, dark_path), "bad_pixel_mask": None, "saturation_level": 65_535,
              "psf_sigma_mm": PSF_MM}
    manifest["camera_evidence"] = _reference(root, _json_file(root / "camera.json", camera))
    start = datetime(2026, 11, 26, tzinfo=timezone.utc)
    for index, point in enumerate(protocol["scan"]["points"]):
        point_id = point["point_id"]
        u = float(Fraction(**point["u"]))
        k1 = 1.0 + 0.40 * u
        matrix = np.eye(6)
        sigma = {}
        for offset, plane in zip((0, 2), analysis.PLANES):
            r11 = 1 + (0.75 if plane == "x" else -0.8) * u
            r12 = 0.60
            matrix[offset:offset + 2, offset:offset + 2] = [[r11, r12], [0, 1 / r11]]
            variance = np.dot([r11**2, 2 * r11 * r12, r12**2], TRUE_MOMENTS[plane])
            sigma[plane] = np.sqrt(1e6 * variance + PSF_MM[plane] ** 2)
        captured = start + timedelta(seconds=index * 2)
        artifacts = _model_run(root, point, k1, matrix, captured)
        frames = []
        for frame_number in range(10):
            frame_id = f"synthetic-{point_id}-{frame_number:02d}"
            raw = root / point_id / f"{frame_id}.npy"
            jitter = (frame_number - 4.5) * 0.001
            sx, sy = sigma["x"] * (1 + jitter), sigma["y"] * (1 - jitter)
            signal = 9_000 * np.exp(-0.5 * (((x - 0.012 * index) / sx) ** 2 + (y / sy) ** 2))
            np.save(raw, (dark + signal).astype(np.float32))
            source = captured + timedelta(seconds=0.06 * frame_number)
            frames.append({"frame_id": frame_id, "screen": "PRF06", "raw_image": _reference(root, raw),
                           "exposure_s": 0.01, "source_at": source.isoformat(),
                           "received_at": (source + timedelta(milliseconds=30)).isoformat()})
        manifest["samples"].append({"point_id": point_id, "sample_id": f"synthetic-{point_id}", "group": point["group"],
                                    "target_k1_m2": k1, "readback_k1_m2": k1, "frames": frames, **artifacts})
    return _json_file(root / "protocol.json", protocol), _json_file(root / "sample-manifest.json", manifest)


class TestWP201Analysis(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        directory = TemporaryDirectory()
        cls.addClassCleanup(directory.cleanup)
        cls.root = Path(directory.name) / "archive"
        cls.protocol, cls.manifest = write_synthetic_session(cls.root)
        cls.freeze = analysis.freeze_calibration(cls.protocol, cls.manifest)
        cls.frozen_file = _json_file(cls.root / "frozen.json", cls.freeze)

    def test_fit_and_holdout_use_separate_points(self):
        self.assertEqual(set(self.freeze["calibration_observations"]), {f"C{i:02d}" for i in range(1, 8)})
        for plane in analysis.PLANES:
            fit = self.freeze["planes"][plane]
            np.testing.assert_allclose(fit["moments_si"], TRUE_MOMENTS[plane], rtol=0.01)
            self.assertEqual(fit["rank"], 3)
        report = analysis.evaluate_holdout(self.protocol, self.manifest, self.frozen_file)
        self.assertEqual(set(report["points"]), {f"V{i:02d}" for i in range(1, 7)})
        self.assertEqual(report["analysis_status"], "complete")
        self.assertEqual(report["physics_status"], "insufficient_evidence")
        self.assertEqual(report["image_evidence"]["status"], "unverified")
        self.assertEqual(len(report["image_evidence"]["unverified_point_ids"]), 13)
        self.assertIn("image_evidence_unverified", report["physics_blockers"])
        for plane in analysis.PLANES:
            self.assertLess(report["metrics"][plane]["rmse_mm"], 0.002)
            self.assertEqual(report["metrics"][plane]["partial_z_count"], 6)

    def test_freeze_is_identical_when_holdout_artifacts_are_unreadable(self):
        manifest = load_json(self.manifest)
        for sample in manifest["samples"]:
            if sample["group"] == "validation":
                sample["frames"][0]["raw_image"]["path"] = "sealed/raw.npy"
                sample["model_result"]["path"] = "sealed/result.json"
        path = _json_file(self.root / "sealed-holdout.json", manifest)
        self.assertEqual(analysis.freeze_calibration(self.protocol, path), self.freeze)

    def test_holdout_does_not_reopen_calibration_artifacts(self):
        def guard(root, reference):
            self.assertFalse(str(reference["path"]).startswith("C"), reference)
            return verified_path(root, reference)

        verified_path = analysis.evidence.verified_path
        with patch.object(analysis.evidence, "verified_path", side_effect=guard):
            report = analysis.evaluate_holdout(self.protocol, self.manifest, self.frozen_file)
        self.assertEqual(report["analysis_status"], "complete")

    def test_tampered_freeze_is_rejected_before_evidence_is_opened(self):
        frozen = deepcopy(self.freeze)
        frozen["planes"]["x"]["moments_si"] = [1e-6, 0, 1e-6]
        path = _json_file(self.root / "tampered.json", frozen)
        with patch.object(analysis.evidence, "measure_frame") as measure:
            with self.assertRaisesRegex(ValueError, "Frozen calibration SHA-256"):
                analysis.evaluate_holdout(self.protocol, self.manifest, path)
        measure.assert_not_called()

    def test_new_camera_config_is_rejected_after_freeze(self):
        for option in ("psf_sigma_mm", "dark_frame", "geometry", "saturation_level"):
            with self.subTest(option=option):
                manifest = load_json(self.manifest)
                camera = load_json(self.root / manifest["camera_evidence"]["path"])
                camera[option] = None
                path = _json_file(self.root / f"changed-camera-{option}.json", camera)
                manifest["camera_evidence"] = _reference(self.root, path)
                path = _json_file(self.root / f"changed-camera-manifest-{option}.json", manifest)
                with patch.object(analysis.evidence, "load_camera") as load_camera:
                    with self.assertRaisesRegex(ValueError, "Frozen calibration belongs to different"):
                        analysis.evaluate_holdout(self.protocol, path, self.frozen_file)
                load_camera.assert_not_called()

    def test_threshold_changes_are_rejected_after_freeze(self):
        protocol, manifest = load_json(self.protocol), load_json(self.manifest)
        protocol["confirmations"]["site_thresholds"] = {"max_image_state_offset_s": 0.5}
        protocol["protocol_version"] = "1.0.1-draft"
        protocol["protocol_sha256"] = protocol_digest(protocol)
        manifest.update(protocol_version=protocol["protocol_version"], protocol_sha256=protocol["protocol_sha256"])
        protocol_path = _json_file(self.root / "changed-threshold-protocol.json", protocol)
        manifest_path = _json_file(self.root / "changed-threshold-manifest.json", manifest)
        with patch.object(analysis.evidence, "load_camera") as load_camera:
            with self.assertRaisesRegex(ValueError, "Frozen calibration belongs to different"):
                analysis.evaluate_holdout(protocol_path, manifest_path, self.frozen_file)
        load_camera.assert_not_called()

    def test_changed_holdout_k1_cannot_recalibrate_or_override_model_k1(self):
        manifest = load_json(self.manifest)
        sample = next(row for row in manifest["samples"] if row["point_id"] == "V03")
        sample["readback_k1_m2"] += 0.001
        path = _json_file(self.root / "changed-holdout-k1.json", manifest)
        self.assertEqual(analysis.freeze_calibration(self.protocol, path), self.freeze)
        report = analysis.evaluate_holdout(self.protocol, path, self.frozen_file)
        self.assertIn("K1_total does not match", report["points"]["V03"]["detail"])

    def test_changed_holdout_pixels_change_residual_only(self):
        manifest = load_json(self.manifest)
        sample = next(row for row in manifest["samples"] if row["point_id"] == "V03")
        frame = sample["frames"][0]
        raw = np.load(self.root / frame["raw_image"]["path"], allow_pickle=False)
        path = self.root / "changed-holdout-pixels.npy"
        np.save(path, 100 + np.maximum(raw - 100, 0) ** 0.9)
        frame["raw_image"] = _reference(self.root, path)
        manifest_path = _json_file(self.root / "changed-holdout-pixels.json", manifest)
        self.assertEqual(analysis.freeze_calibration(self.protocol, manifest_path), self.freeze)
        original = analysis.evaluate_holdout(self.protocol, self.manifest, self.frozen_file)
        changed = analysis.evaluate_holdout(self.protocol, manifest_path, self.frozen_file)
        before, after = (report["points"]["V03"]["planes"]["x"] for report in (original, changed))
        self.assertEqual(before["predicted_mm"], after["predicted_mm"])
        self.assertGreater(abs(after["residual_mm"] - before["residual_mm"]), 0.001)

    def test_validation_cannot_borrow_a_calibration_frame(self):
        manifest = load_json(self.manifest)
        calibration, holdout = manifest["samples"][:2]
        holdout["frames"][0]["raw_image"] = calibration["frames"][0]["raw_image"]
        path = _json_file(self.root / "borrowed.json", manifest)
        with self.assertRaisesRegex(ValueError, "Repeated raw image SHA-256"):
            analysis.evaluate_holdout(self.protocol, path, self.frozen_file)

    def test_validation_cannot_repack_a_calibration_frame(self):
        manifest = load_json(self.manifest)
        calibration, holdout = manifest["samples"][:2]
        source = self.root / calibration["frames"][0]["raw_image"]["path"]
        repacked = self.root / "repacked.npz"
        np.savez_compressed(repacked, image=np.load(source, allow_pickle=False))
        holdout["frames"][0]["raw_image"] = _reference(self.root, repacked)
        path = _json_file(self.root / "repacked.json", manifest)
        with self.assertRaisesRegex(ValueError, "Repeated raw image array"):
            analysis.evaluate_holdout(self.protocol, path, self.frozen_file)

    def test_archived_label_alone_cannot_verify_image_evidence(self):
        manifest = load_json(self.manifest)
        manifest["data_origin"] = "archived"
        path = _json_file(self.root / "unverified-archive.json", manifest)
        frozen = analysis.freeze_calibration(self.protocol, path)
        report = analysis.evaluate_holdout(self.protocol, path, _json_file(self.root / "unverified-archive-freeze.json", frozen))
        self.assertEqual(report["analysis_status"], "complete")
        self.assertEqual(report["image_evidence"]["status"], "unverified")
        self.assertEqual(report["physics_status"], "insufficient_evidence")
        first = report["points"]["V01"]["frames"][0]["image_evidence"]
        self.assertEqual(first["detail"], "Missing Real image capture manifest")

    def test_real_capture_archive_binding(self):
        # Simulate the on-disk Real format with synthetic pixels and timestamps.
        manifest, protocol = load_json(self.manifest), load_json(self.protocol)
        sample = next(row for row in manifest["samples"] if row["point_id"] == "V03")
        frame = deepcopy(sample["frames"][0])
        camera = analysis.evidence.load_camera(self.root, manifest["camera_evidence"])
        measured = analysis.evidence.measure_frame(self.root, frame, camera)
        protocol["confirmations"]["site_thresholds"] = {"max_image_state_offset_s": 0.5, "qt02_readback_tolerance_m2": 0}
        working_point = {"native_real_capture": True, "readback_k1_m2": sample["readback_k1_m2"]}
        profile = analysis.evidence.load_profile("half")
        resolve = analysis.evidence.resolve_channel
        key_k1, key_exposure = "QT02/K1_total", "PRF06/exposure_time"
        source = analysis.evidence.timestamp(frame["source_at"])
        common = {"native_count": 1, "source_timestamp": source, "received_at": frame["received_at"],
                  "quality": "ok", "alarm_status": 0, "alarm_severity": 0}
        snapshot = {"schema_version": "1", "snapshot_id": "real_capture_test_fixture",
                    "machine": {"id": "half", "control_backend": "real"},
                    "capture": {"status": "complete", "started_at": frame["source_at"], "finished_at": frame["received_at"]},
                    "entries": [
                        {**common, "key": key_k1, "pv_name": resolve(profile, "QT02", "K1_total", "real"),
                         "unit": "1/m^2", "value": working_point["readback_k1_m2"]},
                        {**common, "key": key_exposure, "pv_name": resolve(profile, "PRF06", "exposure_time", "real"),
                         "unit": "s", "value": frame["exposure_s"]},
                    ]}
        original = {"screen": "PRF06", "pv_name": resolve(profile, "PRF06", "image", "real"), "reader_kind": "live",
                    "synthetic": False, "quality": "ok", "alarm_status": 0, "alarm_severity": 0,
                    "source_timestamp": source, "received_at": frame["received_at"], "returned_count": np.prod(camera.shape).item(),
                    "geometry": {"shape": camera.shape, "flip_y": camera.flip_y, "pixel_width_mm": camera.pixel_width_mm},
                    "object": {"file_sha256": frame["raw_image"]["sha256"], "sha256": measured["raw_array_sha256"]},
                    "background": {"object": {"sha256": camera.dark_array_sha256}}}
        index = {"schema": "digital_shadow_images_v1", "machine": "half", "backend": "real",
                 "snapshot_id": snapshot["snapshot_id"], "frames": [original]}

        def capture_manifest(case, index_payload, snapshot_payload=snapshot):
            directory = self.root / f"real-format-{case}"
            directory.mkdir()
            snapshot_hash = analysis.digest(snapshot_payload)
            capture = {"schema": "digital_shadow_real_capture_v1", "reader_kind": "live", "snapshot_hash": snapshot_hash,
                       "captured_keys": [entry["key"] for entry in snapshot_payload["entries"]]}
            run = {"schema": "digital_shadow_run_v1", "status": "complete", "reader_kind": "live", "synthetic": False,
                   "snapshot_id": snapshot_payload["snapshot_id"], "snapshot_hash": snapshot_hash}
            payloads = {"machine_snapshot.json": snapshot_payload, "image_index.json": {**index_payload, "snapshot_hash": snapshot_hash},
                        "real_capture_evidence.json": capture}
            run["artifacts"] = {name: analysis.file_digest(_json_file(directory / name, payload)) for name, payload in payloads.items()}
            return _reference(self.root, _json_file(directory / "manifest.json", run))

        frame["capture_manifest"] = capture_manifest("consistent", index)
        gate = analysis.evidence.verify_real_image(self.root, frame, measured, camera, working_point, protocol)
        self.assertEqual(gate["status"], "verified")
        self.assertFalse(gate["same_bunch_confirmed"])
        for field, value, reason in (("alarm_severity", 2, "quality is unusable"),
                                     ("source_timestamp", source + 1, "time differs"),
                                     ("background", {}, "dark frame differs")):
            with self.subTest(field=field):
                broken = deepcopy(index)
                broken["frames"][0][field] = value
                frame["capture_manifest"] = capture_manifest(field, broken)
                with self.assertRaisesRegex(ValueError, reason):
                    analysis.evidence.verify_real_image(self.root, frame, measured, camera, working_point, protocol)

        missing_exposure = {**snapshot, "entries": snapshot["entries"][:1]}
        stale_exposure = deepcopy(snapshot)
        stale_exposure["entries"][1]["source_timestamp"] -= 1.0
        drifted_qt02 = deepcopy(snapshot)
        drifted_qt02["entries"][0]["value"] += 0.002
        for name, payload, reason in (
            ("missing-exposure", missing_exposure, "Missing original image-state readbacks"),
            ("stale-exposure", stale_exposure, "PRF06/exposure_time is outside the frozen image pairing window"),
            ("drifted-qt02", drifted_qt02, "Archived QT02 strength or exposure disagrees with the sample"),
        ):
            with self.subTest(name=name):
                frame["capture_manifest"] = capture_manifest(name, index, payload)
                gate = analysis._image_evidence(self.root, frame, {**measured, "status": "valid"}, camera,
                                                working_point, protocol, "archived")
                self.assertEqual(gate, {"status": "unverified", "detail": reason})
        wider_protocol = deepcopy(protocol)
        wider_protocol["confirmations"]["site_thresholds"]["qt02_readback_tolerance_m2"] = 0.003
        frame["capture_manifest"] = capture_manifest("within-tolerance-qt02", index, drifted_qt02)
        gate = analysis.evidence.verify_real_image(self.root, frame, measured, camera, working_point, wider_protocol)
        self.assertEqual(gate["status"], "verified")

        frame["capture_manifest"] = capture_manifest("tampered-index", index)
        manifest_file = self.root / frame["capture_manifest"]["path"]
        with (manifest_file.parent / "image_index.json").open("a", encoding="utf-8") as stream:
            stream.write("\n")
        with self.assertRaisesRegex(ValueError, "SHA-256 mismatch"):
            analysis.evidence.verify_real_image(self.root, frame, measured, camera, working_point, protocol)

    def test_missing_validation_point_keeps_report_from_aggregating_subset(self):
        manifest = load_json(self.manifest)
        manifest["samples"] = [row for row in manifest["samples"] if row["point_id"] != "V02"]
        path = _json_file(self.root / "missing.json", manifest)
        report = analysis.evaluate_holdout(self.protocol, path, self.frozen_file)
        self.assertIsNone(report["metrics"])
        self.assertEqual(report["analysis_status"], "insufficient_evidence")
        self.assertEqual(report["points"]["V02"]["status"], "insufficient_evidence")

    def test_frame_hash_mismatch_marks_point_insufficient_even_with_nine_other_frames(self):
        manifest = load_json(self.manifest)
        sample = next(row for row in manifest["samples"] if row["point_id"] == "V03")
        sample["frames"][0]["raw_image"]["sha256"] = "1" * 64
        path = _json_file(self.root / "wrong-frame-hash.json", manifest)
        report = analysis.evaluate_holdout(self.protocol, path, self.frozen_file)
        self.assertIsNone(report["metrics"])
        self.assertIn("SHA-256 mismatch", report["points"]["V03"]["detail"])

    def test_quality_gate_requires_eight_valid_frames(self):
        manifest = load_json(self.manifest)
        sample = next(row for row in manifest["samples"] if row["point_id"] == "V03")
        for frame in sample["frames"][:3]:
            frame["exposure_s"] = None
        path = _json_file(self.root / "missing-exposure.json", manifest)
        report = analysis.evaluate_holdout(self.protocol, path, self.frozen_file)
        self.assertEqual(report["points"]["V03"]["valid_frames"], 7)
        self.assertIsNone(report["metrics"])

    def test_independent_entrance_path_uses_no_calibration_samples(self):
        protocol, manifest = load_json(self.protocol), load_json(self.manifest)
        protocol["confirmations"]["entrance_moments_basis"] = "independent_measurement"
        protocol["protocol_version"] = "1.0.1-draft"
        protocol["protocol_sha256"] = protocol_digest(protocol)
        manifest.update(protocol_version=protocol["protocol_version"], protocol_sha256=protocol["protocol_sha256"])
        manifest["samples"] = [row for row in manifest["samples"] if row["group"] == "validation"]
        beam = {"schema": "half_wp2_01_entrance_beam_v1", "basis": "independent_measurement", "reference_element": "QT02",
                "reference_edge": "entrance", "provenance": "Synthetic entrance evidence for interface test",
                "moments_si": TRUE_MOMENTS}
        manifest["entrance_beam"] = _reference(self.root, _json_file(self.root / "independent-entrance.json", beam))
        protocol_path = _json_file(self.root / "independent-protocol.json", protocol)
        manifest_path = _json_file(self.root / "independent-manifest.json", manifest)
        frozen = analysis.freeze_calibration(protocol_path, manifest_path)
        self.assertEqual(frozen["basis"], "independent_measurement")
        self.assertNotIn("calibration_observations", frozen)
        report = analysis.evaluate_holdout(protocol_path, manifest_path, _json_file(self.root / "independent-freeze.json", frozen))
        self.assertEqual(report["analysis_status"], "complete")
        self.assertEqual(report["metrics"]["x"]["partial_z_count"], 0)


if __name__ == "__main__":
    unittest.main()
