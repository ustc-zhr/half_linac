"""An off-center ROI, camera orientation and calibrated pixel size affect both fits."""
from types import SimpleNamespace

import numpy as np
import pytest

from half_linac.src.shared.digital_shadow.profile_replay import _real_model_matched, _record_sigma_differences, camera_profiles


def test_camera_fit_applies_orientation_and_roi_to_both_sources():
    w, h, pixel = 80, 64, .12
    cx, cy = [(np.arange(n) + .5 - n/2) * pixel for n in (w, h)]
    sx, sy = .67, .84
    mx, my = .75, -.48
    clean = np.rint(200 * np.exp(-.5 * (((cx[None, :] - mx)/sx)**2 + ((cy[:, None] - my)/sy)**2))).astype(int)
    j, i = np.indices(clean.shape)
    # Simulated X is reversed relative to the camera's oriented pixel grid.
    x = np.repeat(-cx[i.ravel()], clean.ravel())
    y = np.repeat(cy[j.ravel()], clean.ravel())
    background = np.full(clean.shape, 20)
    geometry = {"shape": [w, h], "pixel_width_mm": pixel, "flip_y": True, "model_to_image_x_sign": -1,
                "model_zero_mm": [0.36, -.12], "model_to_image_y_sign": -1,
                "default_roi": {"x": 20, "y": 3, "width": 56, "height": 53}}
    # Add halo particles outside the ROI so the full RMS carries different information.
    profiles = camera_profiles(np.r_[x+.36, [4.72]*300], np.r_[-y-.12, [.66]*300],
                               np.flipud(clean) + background, geometry, background)
    assert profiles["background_subtracted"]
    assert profiles["particles_in_roi_fraction"] < profiles["particles_in_frame_fraction"]
    for plane, center, sigma in (("x", mx, sx), ("y", my, sy)):
        record = profiles["planes"][plane]
        model, image = record["model"], record["observed"]
        assert model["status"] == image["status"] == "usable"
        assert model["relative_signal"] == image["relative_signal"]
        assert model["center_mm"] == pytest.approx(center, abs=.02)
        assert model["sigma_mm"] == image["sigma_mm"] == pytest.approx(sigma, abs=.02)
    assert profiles["planes"]["x"]["particle_rms_mm"] > sx


@pytest.mark.parametrize("problem", [None, "synthetic", "snapshot", "timing", "saturation", "roi", "registration", "fit"])
def test_real_sigma_difference_requires_pairing_and_usable_image(problem):
    snapshot = SimpleNamespace(backend="real", capture_status="complete",
        capture_started_at="2026-12-06T01:00:00Z", capture_finished_at="2026-12-06T01:00:04Z")
    bundle = {"source": "real", "snapshot_hash": "point"}
    parent = {"capture_source": "real", "snapshot_hash": "point", "scope": "coupled"}
    downstream = {**parent}
    frame = {"source_timestamp": 1796518802., "geometry": {"model_zero_mm": [0, 0]},
             "calibration": {"registration_source": "camera calibration", "saturation_level": 4095}}
    model = {"sigma_mm": .7, "status": "usable", "quality": {"usable": True}}
    observed = {**model, "sigma_mm": .8}
    row = {"raw_roi_peak": 2300, "particles_in_roi_fraction": 1., "planes": {"x": {"model": model, "observed": observed}}}
    pairing = "snapshot_matched"
    if problem == "synthetic":
        bundle["source"], pairing = "synthetic", "synthetic"
    elif problem == "snapshot":
        downstream["snapshot_hash"] = "other"
    elif problem == "timing":
        frame["source_timestamp"] += 60
    elif problem == "saturation":
        row["raw_roi_peak"] = 4095
    elif problem == "roi":
        row["particles_in_roi_fraction"] = .92
    elif problem == "registration":
        frame["geometry"].clear()
    elif problem == "fit":
        observed.update(status="clipped", quality={"usable": False})
    matched = _real_model_matched(pairing, snapshot, bundle, parent, downstream)
    _record_sigma_differences(row, frame, snapshot, matched=matched, pairing=pairing)
    record = row["planes"]["x"]
    if problem is None:
        assert record["sigma_difference_mm"] == pytest.approx(.1)
        assert not record["comparison_notes"]
    else:
        assert record["sigma_difference_mm"] is None
        assert record["comparison_notes"]
