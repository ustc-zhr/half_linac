"""Portable QT02 and Emittance records without a simulator or PV connection."""
import csv
import json
from pathlib import Path
import shutil
from zipfile import ZipFile

import numpy as np
import pytest

from half_linac.src.shared.digital_shadow.emittance_comparison import compare_emittance, compare_endpoints
from half_linac.src.shared.digital_shadow.session import file_digest
from half_linac.src.shared.digital_shadow.what_if import WHAT_IF_KIND, FrozenHorizontalBeam, WhatIfRequest
from half_linac.src.shared.digital_shadow.what_if_archive import (
    archive_directory, read_object, read_prediction, replay_prediction, verify_artifacts,
)
from half_linac.src.shared.runtime_state import write_runtime_state


@pytest.fixture
def prediction(tmp_path):
    job = tmp_path / "job_prediction"
    run = job / "shadow_abcdef"
    beam = FrozenHorizontalBeam("test_QT02_PRF08", 2224, (4e-8, 1e-9, 2e-10), "a" * 64, (1.05, 1.25))
    write_runtime_state(run / "request.json", WhatIfRequest(beam, 1.4022, 1.6).as_metadata())
    write_runtime_state(run / "result.json", {
        "kind": WHAT_IF_KIND, "status": "complete", "input_hash": "input_hash", "comparisons": [],
        "cases": {"current": {"k1_m2": 1.4022, "sigma_x_mm": 0.4}, "candidate": {"k1_m2": 1.6, "sigma_x_mm": 0.7}},
        "delta_sigma_x_um": 300,
    })
    write_runtime_state(run / "manifest.json", {
        "schema": "digital_shadow_run_v1", "run_id": run.name, "kind": WHAT_IF_KIND, "status": "complete",
        "input_hash": "input_hash", "artifacts": {name: file_digest(run / name) for name in ("request.json", "result.json")},
    })
    write_runtime_state(job / "job.json", {
        "schema": "digital_shadow_gui_job_v1", "mode": "what-if", "status": "complete",
        "run_dir": str(tmp_path / "original_machine" / job.name / run.name), "finished_at": "2026-12-02T15:37:01+08:00",
    })
    return job


@pytest.fixture
def scan(tmp_path):
    directory = tmp_path / "scan_QT02_PRF08"
    frames = directory / "frames"
    frames.mkdir(parents=True)
    write_runtime_state(directory / "metadata.json", {
        "machine_id": "half", "backend": "real", "quad": "QT02", "flag": "PRF08",
        "k1_unit": "1/m^2", "k1_mode": "absolute", "beam_sizes_file": "beam_sizes.csv",
        "raw_frame_index": "frames/index.jsonl", "scan_strategy": "grid", "k1_steps": 21,
        "k1_from": 1.4, "k1_end": 1.6,
        "image_geometry": {"shape": [160, 120], "extent_mm": [-8, 8, -6, 6], "flip_y": False},
    })
    y, x = np.mgrid[-6:6:0.1, -8:8:0.1]
    with (frames / "index.jsonl").open("w") as index, (directory / "beam_sizes.csv").open("w", newline="") as samples:
        writer = csv.DictWriter(samples, fieldnames=("k1", "sample", "attempt", "sample_time"))
        writer.writeheader()
        for k1, width in ((1.4, .9), (1.6, .4)):
            for sample in (1, 2, 3):
                row = {"k1": k1, "sample": sample, "attempt": 1}
                writer.writerow({**row, "sample_time": f"2026-12-02T15:39:1{sample}+08:00"})
                if sample == 3:
                    continue
                name = f"{k1}-{sample}.npz"
                image = 20 + x + y + 1200 * np.exp(-0.5 * ((x / (width + sample / 100))**2 + (y / .4)**2))
                np.savez_compressed(frames / name, raw=image.astype(np.uint16))
                index.write(json.dumps({**row, "file": name}) + "\n")
    return directory


def test_moved_zip_can_be_compared_and_comparison_carries_its_evidence(tmp_path, prediction, scan):
    archive = shutil.make_archive(str(tmp_path / "prediction"), "zip", prediction.parent, prediction.name)
    with archive_directory(archive) as extracted:
        assert read_prediction(extracted)[0].name == "shadow_abcdef"
    with (scan / "frames" / "index.jsonl").open("a") as index:
        index.write(json.dumps({"k1": 1.7, "sample": 1, "attempt": 1, "file": "1.6-1.npz"}) + "\n")
    result = compare_emittance(archive, scan, tmp_path / "output")
    assert result["direction"] == "opposite"
    assert result["prediction_order"] == "before_scan"
    cases = result["cases"]
    assert cases["current"]["status"] == "approximate"
    assert cases["current"]["measured_k1_m2"] == 1.4
    assert cases["candidate"]["status"] == "exact"
    assert result["measured_delta_mm"] == pytest.approx(-0.5, abs=0.02)
    assert result["measurement"]["frame_count"] == 4
    assert result["measurement"]["valid_frames"] == 4
    assert len(result["measurement"]["points"]) == 2
    assert result["measurement"]["unpaired_frames"][0]["status"] == "rejected"
    assert result["measurement"]["points"][0]["frames"][2]["status"] == "rejected"
    output = Path(result["run_dir"])
    manifest = read_object(output / "manifest.json")
    artifacts = manifest["artifacts"]
    assert (output / "prediction" / "result.json").read_bytes() == (prediction / "shadow_abcdef" / "result.json").read_bytes()
    verify_artifacts(output, artifacts)
    with pytest.raises(ValueError, match="missing its ELEGANT input"):
        replay_prediction(output, tmp_path / "replays")
    (output / "measurement" / "frames" / "1.4-1.npz").write_bytes(b"damaged")
    with pytest.raises(ValueError, match="Archive integrity"):
        verify_artifacts(output, artifacts)


def test_relative_prediction_rejects_wrong_screen_or_tampered_result(tmp_path, prediction, scan):
    job = read_object(prediction / "job.json")
    job["run_dir"] = "shadow_abcdef"
    write_runtime_state(prediction / "job.json", job)
    assert read_prediction(prediction)[0] == prediction / "shadow_abcdef"
    metadata = read_object(scan / "metadata.json")
    write_runtime_state(scan / "metadata.json", {**metadata, "flag": "PRF06"})
    with pytest.raises(ValueError, match="QT02 → PRF08"):
        compare_emittance(prediction, scan, tmp_path / "output")
    (prediction / "shadow_abcdef" / "result.json").write_text("{}")
    with pytest.raises(ValueError, match="Archive integrity"):
        read_prediction(prediction)


def test_zip_cannot_write_above_extraction_root(tmp_path):
    path = tmp_path / "prediction.zip"
    with ZipFile(path, "w") as archive:
        archive.writestr("../outside.json", "{}")
    with pytest.raises(ValueError, match="Invalid archive path"):
        with archive_directory(path):
            pytest.fail("Traversal ZIP was accepted")


def test_pairing_keeps_unmatched_and_missing_frames_visible():
    result = {"cases": {"current": {"k1_m2": 1.45, "sigma_x_mm": 0.4},
                        "candidate": {"k1_m2": 1.5, "sigma_x_mm": 0.7}}, "delta_sigma_x_um": 300}
    points = [{"k1_m2": 1.4, "mean_mm": .9, "sem_mm": .02, "valid_frames": 3},
              {"k1_m2": 1.5, "mean_mm": None, "sem_mm": None, "valid_frames": 1}]
    paired = compare_endpoints(result, points)
    assert paired["direction"] == "unavailable" and paired["measured_delta_mm"] is None
    assert paired["cases"]["current"]["status"] == "unmatched"
    assert paired["cases"]["candidate"]["status"] == "exact"
    assert paired["cases"]["candidate"]["reason"] == "Fewer than two valid raw frames"
    result["cases"]["current"]["k1_m2"] = 1.39
    assert "outside" in compare_endpoints(result, points)["cases"]["current"]["reason"]
    result["cases"]["current"]["k1_m2"] = 1.42
    assert "half a scan step" in compare_endpoints(result, points, step=.01)["cases"]["current"]["reason"]
