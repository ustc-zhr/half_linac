from __future__ import annotations

from contextlib import contextmanager
from copy import deepcopy
from dataclasses import replace
import json
import os
from pathlib import Path
from threading import Event
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import pytest
from matplotlib.figure import Figure

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from PyQt5.QtCore import Qt
from PyQt5.QtWidgets import QApplication, QFileDialog, QMessageBox

from half_linac.src.shared.machine_profile import (
    MachineProfileError,
    get_workflow,
    load_profile,
)
from half_linac.src.shared.machine_profile.loader import (
    _validate_linked_timing_energy_scan,
)
from half_linac.src.apps.power_source_timing.main import TimingWindow
from half_linac.src.apps.power_source_timing import scan_dialog, scan_executor
from half_linac.src.apps.power_source_timing.model import DEVICES
from half_linac.src.apps.power_source_timing.profile_runtime import (
    TimingGroup,
    load_timing_runtime,
)
from half_linac.src.apps.power_source_timing.scan import (
    TimingEnergyMatchResult,
    TimingEnergyScanPoint,
    TimingEnergyScanResult,
    TimingEnergyScanner,
    TimingEnergyScanSettings,
    delay_targets,
    select_best_point,
    select_stable_point,
)
from half_linac.src.apps.power_source_timing.scan_dialog import (
    LinkedTimingEnergyScanDialog,
)
from half_linac.src.apps.power_source_timing.scan_executor import (
    TimingEnergyScanExecutor,
    TimingEnergyScanRequest,
)
from half_linac.src.apps.power_source_timing.scan_log import TimingEnergyScanLog, load_scan_history
from half_linac.src.apps.power_source_timing.scan_review import ScanHistoryDialog


def _settings(**updates):
    values = {
        "low_offset_us": -0.2,
        "high_offset_us": 0.2,
        "step_us": 0.1,
        "hard_limit_us": 1.0,
        "timing_settle_time_s": 1.0,
        "energy_settle_time_s": 3.0,
        "tracking_half_window_mev": 50.0,
        "energy_low_mev": 0.0,
        "energy_high_mev": 2450.0,
        "minimum_delay_us": 0.0,
        "min_relative_brightness": 0.05,
    }
    values.update(updates)
    return TimingEnergyScanSettings(**values)


def _match(energy, *, setpoint=None, brightness=100.0, status="DONE"):
    return TimingEnergyMatchResult(
        True,
        status,
        energy_mev=float(energy),
        energy_setpoint_mev=float(setpoint if setpoint is not None else energy),
        energy_standard_error_mev=0.1,
        brightness=brightness,
        valid_frames=5,
        total_frames=5,
    )


def test_offset_order_and_grid_validation():
    assert _settings().offsets() == (0.0, 0.1, 0.2, -0.1, -0.2)
    with pytest.raises(ValueError, match="step grid"):
        _settings(high_offset_us=0.25)


def test_common_offset_preserves_relative_delays_and_minimum():
    initial = {"hv": 10.0, "llrf": 11.0, "ssa": 12.0, "kly": 13.0}
    targets = delay_targets(initial, -0.5, minimum_us=0.0)
    assert targets == {"hv": 9.5, "llrf": 10.5, "ssa": 11.5, "kly": 12.5}
    assert targets["kly"] - targets["hv"] == initial["kly"] - initial["hv"]
    with pytest.raises(ValueError, match="below"):
        delay_targets(initial, -10.1, minimum_us=0.0)


def test_scanner_returns_through_center_waits_twice_energy_settle_and_restores():
    initial = {"hv": 10.0, "llrf": 11.0, "ssa": 12.0, "kly": 13.0}
    delay_writes = []
    center_energy_writes = []
    restored_energy = []
    waits = []
    events = []
    search_centers = []
    measured = {
        0.0: (2200.0, 2201.0),
        0.1: (2202.0, 2203.0),
        0.2: (2205.0, 2206.0),
        -0.1: (2204.0, 2205.0),
        -0.2: (2201.0, 2202.0),
    }

    def set_delays(targets):
        delay_writes.append(dict(targets))
        return dict(targets)

    def match_energy(offset, center, *_args):
        search_centers.append((offset, center))
        return _match(
            measured[offset][0],
            setpoint=measured[offset][1],
        )

    scanner = TimingEnergyScanner(
        _settings(),
        read_delays=lambda: initial,
        set_delays=set_delays,
        read_energy=lambda: 2190.0,
        set_energy=lambda value: restored_energy.append(value),
        write_center_energy=lambda value: center_energy_writes.append(value),
        match_energy=match_energy,
        progress_callback=events.append,
        wait_callback=lambda duration, cancellable: waits.append(
            (duration, cancellable)
        ),
    )
    result = scanner.run()

    assert result.status == "DONE"
    assert [point.offset_us for point in result.points] == [
        0.0,
        0.1,
        0.2,
        -0.1,
        -0.2,
    ]
    # Point writes, one explicit branch-center write, and the final restore.
    assert [write["hv"] - initial["hv"] for write in delay_writes] == pytest.approx(
        [0.0, 0.1, 0.2, 0.0, -0.1, -0.2, 0.0]
    )
    assert center_energy_writes == [2201.0]
    assert (6.0, True) in waits
    assert search_centers == [
        (0.0, 2190.0),
        (0.1, 2201.0),
        (0.2, 2203.0),
        (-0.1, 2201.0),
        (-0.2, 2205.0),
    ]
    assert restored_energy == [2190.0]
    assert result.restore_readbacks_us == initial
    assert result.timing_restored
    assert result.energy_restored
    assert result.best_point.offset_us == pytest.approx(0.2)
    assert result.best_at_boundary
    assert any(event["event"] == "center_return" for event in events)
    assert any(event["event"] == "center_return_verified" for event in events)


def test_scanner_aborts_on_timing_failure_and_still_restores():
    initial = {device: 10.0 + index for index, device in enumerate(DEVICES)}
    calls = 0

    def set_delays(targets):
        nonlocal calls
        calls += 1
        offset = float(targets["hv"] - initial["hv"])
        if offset > 0.05 and calls < 4:
            raise RuntimeError("readback timeout")
        return dict(targets)

    restored_energy = []
    scanner = TimingEnergyScanner(
        _settings(),
        read_delays=lambda: initial,
        set_delays=set_delays,
        read_energy=lambda: 2200.0,
        set_energy=lambda value: restored_energy.append(value),
        write_center_energy=lambda _value: None,
        match_energy=lambda *_args: _match(2200.0),
        wait_callback=lambda *_args: None,
    )
    result = scanner.run()

    assert result.status == "FAILED"
    assert "readback timeout" in result.message
    assert result.timing_restored
    assert result.energy_restored
    assert restored_energy == [2200.0]


def test_best_point_uses_maximum_and_exact_tie_prefers_center():
    def point(offset, energy, index):
        return TimingEnergyScanPoint(
            index=index,
            acquisition_index=index,
            offset_us=offset,
            status="ok",
            targets_us={device: 1.0 for device in DEVICES},
            readbacks_us={device: 1.0 for device in DEVICES},
            search_low_mev=0.0,
            search_high_mev=2450.0,
            matched_energy_mev=energy,
        )

    points = [point(-0.2, 2200.0, 0), point(0.1, 2201.0, 1), point(0.2, 2201.0, 2)]
    assert select_best_point(points).offset_us == pytest.approx(0.1)


@pytest.mark.parametrize(("drop", "valid", "sigma", "winner"), [
    (0.5, 4, 0.1, 1), (0.0, 5, 0.1, 0), (0.5, 3, 0.1, 0),
    (0.5, 5, 0.8, 0), (0.5, 5, float("nan"), 0),
])
def test_stable_selection(drop, valid, sigma, winner):
    peak = TimingEnergyScanPoint(
        0, 0, 0.0, "ok", {}, {}, 0, 2450, matched_energy_mev=2200,
        energy_standard_deviation_mev=0.8, valid_frames=5, total_frames=5,
    )
    candidate = replace(peak, acquisition_index=1, offset_us=0.1, matched_energy_mev=2199.5,
                        energy_standard_deviation_mev=sigma, valid_frames=valid)
    outside = replace(candidate, acquisition_index=2, matched_energy_mev=2199.499,
                      energy_standard_deviation_mev=0)
    settings = _settings(max_energy_drop_mev=drop)
    _, best, reason = select_stable_point([peak, candidate, outside], peak, settings)
    assert best.acquisition_index == winner and reason is None
    one_frame = replace(peak, valid_frames=1, total_frames=1, energy_standard_deviation_mev=0)
    assert select_stable_point([one_frame], one_frame, settings)[1] is None


def test_retest_rechecks_energy_floor_and_uses_only_qualified_retests():
    peak = TimingEnergyScanPoint(
        0, 0, 0.0, "ok", {}, {}, 0, 2450, matched_energy_mev=2200.0,
        energy_standard_deviation_mev=0.0, valid_frames=5, total_frames=5,
    )
    old_peak = replace(peak, stage="retest", matched_energy_mev=2199.4, valid_frames=16,
                       total_frames=20)
    new_peak = replace(old_peak, offset_us=0.1, matched_energy_mev=2200.0,
                       energy_standard_deviation_mev=0.8)
    excluded = replace(new_peak, offset_us=0.2, matched_energy_mev=2201.0, valid_frames=15)
    settings = _settings(max_energy_drop_mev=0.5, retest_frames=20)
    assert select_stable_point([peak, old_peak, new_peak, excluded], peak, settings) == (
        new_peak, new_peak, None,
    )
    _, best, reason = select_stable_point([peak, new_peak], peak, settings)
    assert best is None and "Peak retest failed" in reason


def _fake_request(write_many, read_pv, *, readback_tolerance_us=0.001):
    context = SimpleNamespace(
        machine=SimpleNamespace(id="test-machine"),
        control_backend=SimpleNamespace(name="real"),
    )
    channels = {
        device: {
            "delay_set": f"{device}:set",
            "delay_readback": f"{device}:rb",
            "enable": f"{device}:enable",
            "width_set": f"{device}:width:set",
            "width_readback": f"{device}:width:rb",
        }
        for device in DEVICES
    }
    group = TimingGroup("KLY01", "KLY01", channels, {})
    image = SimpleNamespace(get=lambda: [0.0] * 16)
    request = TimingEnergyScanRequest(
        context=context,
        group=group,
        settings=_settings(
            timing_settle_time_s=0.0, energy_settle_time_s=0.0
        ),
        scan={"design_eta_m": -0.7},
        image_pv=image,
        image_shape=(4, 4),
        pixel_width_mm=0.1,
        energy_pv="energy:set",
        point_measurement={"samples": 2, "min_valid_samples": 1, "interval_s": 0},
        readback_tolerance_us=readback_tolerance_us,
        readback_timeout_s=0.0,
    )
    return TimingEnergyScanExecutor(
        request,
        manage_locks=False,
        write_many=write_many,
        read_pv=read_pv,
    )


@pytest.mark.parametrize("mode", ["single", "retest", "peak_failed", "cancel", "restore_failed"])
def test_stability_scan_with_timestamped_images(mode, tmp_path, monkeypatch):
    from half_linac.src.apps.rf_phase_scan import energy_match_tuner

    values = {"energy:set": 2200.0, **{f"{d}:enable": 1 for d in DEVICES},
              **{f"{d}:set": 10.0 for d in DEVICES}}
    energy_writes = []

    def write_many(names, delays, **kwargs):
        for name, value in zip(names, delays):
            values[name] = values[name.replace(":set", ":rb")] = value
        return [1] * len(names)

    def write_energy(name, value, **kwargs):
        energy_writes.append(value)
        if mode == "restore_failed" and len(images_read) == 55:
            return False
        values[name] = value
        return True

    executor = _fake_request(write_many, values.get)
    y, x = np.indices((40, 40))
    images_read = []
    retesting = False

    def get_frame(*, form, use_monitor):
        assert form == "time" and not use_monitor
        offset = round(values["hv:set"] - 10.0, 1)
        index = len(images_read)
        images_read.append(offset)
        mean = {0.0: 19.5, 0.1: 20.5, 0.2: 23.5}[offset]
        jitter = 1.0 if offset == 0 else 0.05
        center = mean + jitter * (-1, 0, 0, 0, 1)[index % 5]
        frame = 100 * np.exp(-((x-center)**2 + (y-20)**2) / 8)
        stamp = 1 if retesting and offset == 0 and mode == "peak_failed" else index + 1
        return {"value": frame, "timestamp": stamp}

    def on_state(text):
        nonlocal retesting
        if text.startswith("Retesting"):
            retesting = True

    request = replace(
        executor.request,
        settings=replace(executor.request.settings, low_offset_us=0.0, max_energy_drop_mev=0.5,
                         retest_frames=None if mode == "single" else 20),
        scan={"design_eta_m": -0.7, "center_lock_trigger_mm": 10.0,
              "settle_time_s": 0, "profile_fit_method": "Projection RMS", "beam_presence_min_area_px": 5},
        image_shape=(40, 40), image_pv=SimpleNamespace(get=None, get_with_metadata=get_frame),
        point_measurement={"samples": 5, "min_valid_samples": 2, "interval_s": 0},
    )
    monkeypatch.setattr(scan_executor, "require_workflow_write_allowed", lambda *_: None)
    monkeypatch.setattr(scan_executor.epics.ca, "use_initial_context", lambda: None)
    monkeypatch.setattr(energy_match_tuner, "caget", values.get)
    monkeypatch.setattr(energy_match_tuner, "caput", write_energy)
    executor = TimingEnergyScanExecutor(
        request, runs_dir=tmp_path, read_pv=values.get, write_pv=write_energy, write_many=write_many,
        manage_locks=False, callbacks=scan_executor.TimingEnergyScanCallbacks(state=on_state),
        cancel_requested=lambda: mode == "cancel" and retesting and len(images_read) > 15,
    )
    result = executor.run()
    assert result.timing_restored and result.energy_restored == (mode != "restore_failed")
    assert values["hv:set"] == 10.0 and values["energy:set"] == 2200.0
    expected = {"cancel": "CANCELLED", "restore_failed": "RESTORE_FAILED"}.get(mode, "DONE")
    assert result.status == expected, result.message
    assert result.peak_point.offset_us == 0
    if mode in {"single", "retest"}:
        assert result.best_point.offset_us == 0.1
        assert result.best_point.stage == ("scan" if mode == "single" else "retest")
        assert result.best_point.total_frames == (5 if mode == "single" else 20)
        assert len(images_read) == (15 if mode == "single" else 55)
        for automatic in (False, True):
            applied = executor.apply_best(result, automatic=automatic)
            assert applied["status"] == "APPLIED"
            assert applied["offset_us"] == result.best_point.offset_us
            assert values["hv:set"] == pytest.approx(10.1)
            assert values["energy:set"] == result.best_point.energy_setpoint_mev
    else:
        assert result.best_point is None and not result.can_write_best
        if mode == "peak_failed":
            assert "Peak retest failed" in result.message
            failed, good = result.points[-2:]
            assert failed.valid_frames == 0 and good.valid_frames == 20
            assert failed.diagnostics["frame_rejection_reasons"]["Repeated ENY image timestamp."] == 20
            writes_before = len(energy_writes)
            assert executor.apply_best(result, automatic=True)["status"] == "SKIPPED"
            assert len(energy_writes) == writes_before
    for path in (result.json_path, result.csv_path):
        record = load_scan_history(Path(path))
        assert record.max_energy_drop_mev == 0.5 and record.retest_frames == request.settings.retest_frames
        assert record.peak_point.offset_us == result.peak_point.offset_us
        assert [p.stage for p in record.points] == [p.stage for p in result.points]
        assert [p.valid_frames for p in record.points] == [p.valid_frames for p in result.points]
        if result.best_point:
            assert record.best_point.acquisition_index == result.best_point.acquisition_index
            assert record.best_point.energy_standard_deviation_mev == result.best_point.energy_standard_deviation_mev
        else:
            assert record.best_point is None
    if mode in {"retest", "peak_failed"}:
        app = QApplication.instance() or QApplication([])
        dialog = ScanHistoryDialog(tmp_path, "light", None)
        try:
            energy, jitter = dialog.plot.fig.axes
            assert energy.get_shared_x_axes().joined(energy, jitter)
            labels = energy.get_legend_handles_labels()[1]
            assert {"Peak", "Allowed minimum", "Scan", "Retest"}.issubset(labels)
            assert ("Recommended" in labels) == (mode == "retest")
            np.testing.assert_allclose(jitter.lines[1].get_xdata(), [0, 0.1])
            if mode == "peak_failed":
                assert np.isnan(jitter.lines[1].get_ydata()[0])
                assert "Peak retest failed" in dialog.summary.text()
            else:
                assert "Recommended +0.100" in dialog.summary.text()
            assert dialog.table.item(4, 14).text() == "20/20"
        finally:
            dialog.close()


def test_executor_rejects_partial_timing_write():
    executor = _fake_request(
        lambda *_args, **_kwargs: [1, 1, 0, 1],
        lambda _pv: 10.0,
    )
    with pytest.raises(RuntimeError, match="SSA"):
        executor.set_delays({device: 10.0 for device in DEVICES})


def test_executor_verifies_all_four_readbacks():
    values = {
        f"{device}:rb": 10.0 for device in DEVICES
    }
    executor = _fake_request(
        lambda *_args, **_kwargs: [1, 1, 1, 1],
        lambda pv: values[pv],
    )
    actual = executor.set_delays({device: 10.0 for device in DEVICES})
    assert actual == {device: 10.0 for device in DEVICES}


def test_executor_reads_live_values_instead_of_monitor_cache(monkeypatch):
    def fake_caget(_pv, *, use_monitor=True):
        return 9.0 if use_monitor else 10.0

    monkeypatch.setattr(scan_executor, "caget", fake_caget)
    executor = _fake_request(lambda *_args, **_kwargs: [1] * len(DEVICES), None)

    actual = executor.set_delays({device: 10.0 for device in DEVICES})

    assert actual == {device: 10.0 for device in DEVICES}


def test_executor_identifies_each_readback_mismatch_on_timeout():
    readbacks = {"hv:rb": 10.0, "llrf:rb": 10.015, "ssa:rb": None, "kly:rb": 10.0}
    executor = _fake_request(lambda *_args, **_kwargs: [1] * len(DEVICES), readbacks.get)

    with pytest.raises(RuntimeError, match="Timing readback verification failed") as exc:
        executor.set_delays({device: 10.0 for device in DEVICES})

    message = str(exc.value)
    assert "LLRF target=10, readback=10.015, delta=+0.015" in message
    assert "SSA target=10, readback unavailable" in message
    assert "HV target=" not in message
    assert "Tolerance=0.001 us" in message


@pytest.mark.parametrize("direction", [-1, 1])
def test_executor_accepts_two_ns_and_rejects_larger_deviations(direction):
    target = 228.26326530612244
    readback = target + direction * 0.002
    executor = _fake_request(
        lambda *_args, **_kwargs: [1] * len(DEVICES),
        lambda _pv: readback,
        readback_tolerance_us=0.002,
    )
    targets = dict.fromkeys(DEVICES, target)

    assert executor.set_delays(targets) == dict.fromkeys(DEVICES, readback)
    readback = target + direction * 0.002001
    with pytest.raises(RuntimeError, match="Tolerance=0.002 us"):
        executor.set_delays(targets)


def test_executor_verifies_energy_setpoint_after_write():
    values = {"energy:set": 2200.0}
    executor = _fake_request(
        lambda *_args, **_kwargs: [1, 1, 1, 1],
        lambda pv: values[pv],
    )
    writes = []

    def write(pv, value, **_kwargs):
        writes.append((pv, value))
        values[pv] = value
        return True

    executor.write_pv = write
    executor.write_energy(2205.0)
    assert writes == [("energy:set", 2205.0)]

    values["energy:set"] = 2200.0
    executor.write_pv = lambda *_args, **_kwargs: True
    with pytest.raises(RuntimeError, match="verification failed"):
        executor.write_energy(2205.0)


def test_scan_log_serializes_numpy_diagnostics(tmp_path):
    log = TimingEnergyScanLog.create(
        tmp_path,
        {"machine_id": "test", "backend": "real", "group": "KLY01"},
    )
    try:
        log.finish(
            {
                "status": "DONE",
                "timing_restored": True,
                "energy_restored": True,
                "points": [
                    {"diagnostics": {"frame_energies_mev": np.array([1.0, 2.0])}}
                ],
            }
        )
    finally:
        log.close()
    payload = json.loads(log.json_path.read_text(encoding="utf-8"))
    assert payload["points"][0]["diagnostics"]["frame_energies_mev"] == [
        1.0,
        2.0,
    ]


def test_history_navigates_batch_and_loads_exported_csv(tmp_path, monkeypatch):
    runs = tmp_path / "runs"
    batch = runs / "linked_timing_batch_20261123_163449_test"

    def save_scan(directory, group, offset, energy):
        metadata = {"machine_id": "half", "backend": "real", "group": group}
        log = TimingEnergyScanLog.create(directory, metadata)
        try:
            point = {"offset_us": offset, "status": "ok", "matched_energy_mev": energy}
            log.record_point(point)
            log.finish({"points": [point], "best_point": point, "status": "DONE"})
        finally:
            log.close()
        return log

    save_scan(batch, "KLY01", 0.1, 2200.0)
    save_scan(batch, "KLY03", -0.2, 2300.0).json_path.unlink()
    export = save_scan(tmp_path / "export", "KLY04", 0.3, 2400.0)
    monkeypatch.setattr(QFileDialog, "getOpenFileName", lambda *_: (str(export.csv_path), ""))

    app = QApplication.instance() or QApplication([])
    dialog = ScanHistoryDialog(runs, "dark", None)
    try:
        assert dialog.runs.count() == 1
        assert dialog.groups.count() == 2
        assert dialog.table.item(0, 1).text() == "+0.100"
        dialog.groups.setCurrentIndex(1)
        assert dialog.table.item(0, 1).text() == "-0.200"
        assert "2300.000 MeV" in dialog.summary.text()
        assert "Best" in dialog.plot.axes.get_legend_handles_labels()[1]
        dialog._browse()
        assert dialog.groups.currentText() == "KLY04"
        assert "2400.000 MeV" in dialog.summary.text()
    finally:
        dialog.close()


@pytest.mark.parametrize("lock_busy", [False, True])
def test_apply_best_only_rolls_back_after_write_attempt(lock_busy, monkeypatch):
    executor = _fake_request(
        lambda *_args, **_kwargs: [1, 1, 1, 1],
        lambda pv: 2202.0 if pv == "energy:set" else 10.2,
    )
    writes = []
    energies = []
    executor.set_delays = lambda targets: writes.append(dict(targets)) or dict(targets)

    def set_energy(value):
        energies.append(value)
        if len(energies) == 1:
            raise RuntimeError("energy write failed")

    executor.set_energy = set_energy
    point = TimingEnergyScanPoint(
        index=0,
        acquisition_index=0,
        offset_us=0.1,
        status="ok",
        targets_us={device: 10.1 for device in DEVICES},
        readbacks_us={device: 10.1 for device in DEVICES},
        search_low_mev=2100,
        search_high_mev=2300,
        matched_energy_mev=2205,
        energy_setpoint_mev=2204,
    )
    result = TimingEnergyScanResult(
        status="DONE",
        initial_delays_us={device: 10.0 for device in DEVICES},
        initial_energy_mev=2200.0,
        points=(point,),
        best_point=point,
        timing_restored=True,
        energy_restored=True,
        restore_errors={},
    )
    monkeypatch.setattr(scan_executor, "require_workflow_write_allowed", lambda *_: None)
    if lock_busy:
        executor.manage_locks = True

        @contextmanager
        def busy_lock():
            raise RuntimeError("Energy control is busy")
            yield

        monkeypatch.setattr(scan_executor.EnergyControlLock, "for_machine", lambda *_: busy_lock())
        with pytest.raises(RuntimeError, match="Energy control is busy"):
            executor.apply_best(result)
        assert writes == []
        assert energies == []
        return

    payload = executor.apply_best(result)
    assert payload["status"] == "APPLY_FAILED"
    assert writes == [dict(point.targets_us), {device: 10.2 for device in DEVICES}]
    assert energies == [2204.0, 2202.0]


def test_energy_plot_connects_by_offset_and_leaves_gaps_at_invalid_points():
    points = [
        {"offset_us": offset, "matched_energy_mev": energy, "status": status}
        for offset, energy, status in (
            (0.0, 2219.0, "ok"),
            (0.1, 2210.0, "ok"),
            (-0.1, 2214.0, "ok"),
            (-0.2, 2195.0, "low_signal"),
            (-0.3, 2180.0, "ok"),
            (-0.4, None, "failed"),
            (-0.5, 2170.0, "ok"),
        )
    ]
    figure = Figure()
    axes = figure.subplots()
    dialog = SimpleNamespace(
        points_data=points,
        energy_plot=SimpleNamespace(axes=axes, canvas=figure.canvas),
    )

    LinkedTimingEnergyScanDialog._redraw_energy_plot(dialog, best=points[0])

    line = axes.containers[0].lines[0]
    np.testing.assert_array_equal(
        line.get_xdata(orig=False), [-0.5, -0.4, -0.3, -0.2, -0.1, 0.0, 0.1]
    )
    np.testing.assert_array_equal(
        line.get_ydata(orig=False),
        [2170.0, np.nan, 2180.0, np.nan, 2214.0, 2219.0, 2210.0],
    )
    markers = {artist.get_label(): artist for artist in axes.collections}
    np.testing.assert_array_equal(markers["Excluded"].get_offsets(), [[-0.2, 2195.0]])
    np.testing.assert_array_equal(markers["Current"].get_offsets(), [[-0.5, 2170.0]])
    np.testing.assert_array_equal(markers["Best"].get_offsets(), [[0.0, 2219.0]])


def test_runtime_and_dialog_expose_linked_scan_defaults():
    with patch.dict(
        os.environ,
        {
            "HALF_LINAC_MACHINE_ID": "half",
            "HALF_LINAC_CONTROL_BACKEND": "real",
        },
    ):
        runtime = load_timing_runtime()
    config = runtime.linked_energy_scan
    assert config is not None
    assert config.offset_low_us == -1.0
    assert config.offset_high_us == 1.0
    assert config.offset_step_us == 0.1
    assert config.timing_settle_time_s == 1.0

    app = QApplication.instance() or QApplication([])
    group = next(item for item in runtime.groups if item.element_id == "KLY01")
    dialog = LinkedTimingEnergyScanDialog(runtime, group)
    try:
        request = dialog._build_request(group)
        assert len(request.settings.offsets()) == 21
        assert request.settings.offsets()[1] == 0.1
        assert request.readback_tolerance_us == config.readback_tolerance_us
        assert request.settings.energy_settle_time_s == 3.0
    finally:
        dialog.close()


def test_unified_scan_entry_and_default_group(
    monkeypatch,
):
    with patch.dict(
        os.environ,
        {
            "HALF_LINAC_MACHINE_ID": "half",
            "HALF_LINAC_CONTROL_BACKEND": "real",
        },
    ):
        runtime = load_timing_runtime()
    app = QApplication.instance() or QApplication([])
    monkeypatch.setattr(
        "half_linac.src.apps.power_source_timing.main.GroupMonitor.bind",
        lambda *_args: None,
    )
    monkeypatch.setattr(
        "half_linac.src.apps.power_source_timing.waveform_view.WaveformMonitor.bind",
        lambda *_args: None,
    )
    window = TimingWindow(runtime)
    opened = []
    monkeypatch.setattr(
        LinkedTimingEnergyScanDialog, "exec_", lambda dialog: opened.append(dialog)
    )
    try:
        window._select_group("PREBUNCHER")
        assert window.scan_button.isEnabled()
        for theme in ("dark", "light"):
            if window._theme != theme:
                window.theme_button.click()
            window.scan_button.click()
            dialog = opened[-1]
            assert dialog.batch_groups == runtime.scan_groups and dialog.theme == theme
            assert all(group.devices == DEVICES for group in dialog.batch_groups)
            dialog.show()
            app.processEvents()
            dialog.roi_button.click()
            assert dialog.roi_dialog.isVisible() and dialog.roi_control.isVisible()
            dialog.roi_control.use_roi.setChecked(False)
            assert "Off" in dialog.roi_button.text()
            dialog.roi_control.use_roi.setChecked(True)
            roi = dialog.roi_control.active_roi()
            assert f"{roi.width} × {roi.height}" in dialog.roi_button.text()
            dialog.roi_dialog.close()
            assert dialog._build_request(runtime.scan_groups[0]).roi == roi
            assert not dialog.stability.isChecked() and dialog.energy_drop.isHidden()
            assert len(dialog.energy_plot.fig.axes) == 1
            dialog.stability.click()
            assert not dialog.energy_drop.isHidden() and dialog.retest_frames.isHidden()
            assert not dialog.retest.isChecked() and dialog.energy_drop.value() == 0.5
            assert len(dialog.energy_plot.fig.axes) == 2
            assert "σE" in dialog.energy_plot.fig.axes[1].get_ylabel()
            dialog.retest.click()
            assert dialog.retest_frames.isVisible()
            assert dialog._build_request(runtime.scan_groups[0]).settings.retest_frames == 20
            dialog.stability.click()
            settings = dialog._build_request(runtime.scan_groups[0]).settings
            assert settings.retest_frames is None and settings.max_energy_drop_mev is None
            assert len(dialog.energy_plot.fig.axes) == 1
            assert not dialog._selected_batch_groups() and not dialog.start.isEnabled()
            assert not dialog.write_best.isChecked()
            dialog.batch_table.item(0, 0).setCheckState(Qt.Checked)
            dialog.batch_table.setCurrentCell(1, 0)
            assert dialog._selected_batch_groups() == (runtime.scan_groups[0],)
            assert dialog.start.isEnabled()
            dialog.write_best.click()
            with patch.object(QMessageBox, "question", return_value=QMessageBox.No) as confirm:
                dialog.start.click()
            assert confirm.call_args.args[-1] == QMessageBox.No
            assert runtime.scan_groups[0].element_id in confirm.call_args.args[2]
            assert "shared energy setpoint" in confirm.call_args.args[2]
            assert dialog.worker is None
            dialog.close()

        window._select_group("KLY01")

        def check_live_readiness(dialog):
            assert dialog._selected_batch_groups() == (window.current_group,)
            assert dialog._selected_result() == (window.current_group, None)
            assert not dialog.start.isEnabled()
            assert "Waiting" in dialog.start.toolTip()
            for device in DEVICES:
                for field in ("delay_set", "delay_readback", "enable"):
                    window._on_connection(device, field, True)
                window._on_pv_value(device, "delay_set", 10.0)
                window._on_pv_value(device, "delay_readback", 10.0)
                window._on_pv_value(device, "enable", 1)
            assert dialog.start.isEnabled()
            window._on_connection("hv", "delay_readback", False)
            assert not dialog.start.isEnabled()

        monkeypatch.setattr(LinkedTimingEnergyScanDialog, "exec_", check_live_readiness)
        window.scan_button.click()
    finally:
        window.close()


@pytest.mark.parametrize(("outcome", "write_best"), [
    ("DONE", False), ("SINGLE", False), ("SINGLE", True), ("RESTORE_FAILED", False), ("CANCELLED", False),
    ("DONE", True), ("MISSING_SETPOINT", True), ("RESTORE_FAILED", True), ("CANCEL_AFTER_SCAN", True),
    ("WRITE_FAILED", True), ("ROLLBACK_FAILED", True),
])
def test_batch_scan_runs_in_order_and_stops_after_failed_restore_or_cancel(
    outcome, write_best, monkeypatch, tmp_path,
):
    monkeypatch.setenv("HALF_LINAC_MACHINE_ID", "half")
    monkeypatch.setenv("HALF_LINAC_CONTROL_BACKEND", "real")
    runtime = load_timing_runtime()
    config = runtime.linked_energy_scan
    assert config is not None
    groups = tuple(group for group in runtime.groups if group.devices == DEVICES)
    active_locks = []
    started = Event()
    finish_scan = Event()
    scanned = []
    offsets = []
    written = []
    initial_energies = []

    @contextmanager
    def lock(name):
        active_locks.append(name)
        try:
            yield
        finally:
            assert active_locks.pop() == name

    def executor(request, *, cancel_requested, callbacks, runs_dir, manage_locks):
        def run():
            assert active_locks == ["timing", "energy"]
            assert runs_dir == (None if outcome == "SINGLE" else tmp_path)
            assert not manage_locks
            assert request.readback_tolerance_us == config.readback_tolerance_us
            scanned.append(request.group.element_id)
            initial_energies.append(values[config.energy_pv])
            offsets.append(request.settings.offsets())
            started.set()
            if outcome in ("CANCELLED", "CANCEL_AFTER_SCAN"):
                assert finish_scan.wait(5)
                assert cancel_requested()
            best = None
            if request.group != groups[2] or outcome in ("MISSING_SETPOINT", "WRITE_FAILED", "ROLLBACK_FAILED"):
                best = TimingEnergyScanPoint(
                    index=0,
                    acquisition_index=0,
                    offset_us=0.1,
                    status="ok",
                    targets_us={device: 10.1 for device in DEVICES},
                    readbacks_us={device: 10.1 for device in DEVICES},
                    search_low_mev=2150.0,
                    search_high_mev=2250.0,
                    matched_energy_mev=2201.0,
                    energy_setpoint_mev=values[config.energy_pv] + 0.75,
                )
                if outcome == "MISSING_SETPOINT" and request.group == groups[2]:
                    best = replace(best, energy_setpoint_mev=None)
                callbacks.point(best.to_mapping())
            result = TimingEnergyScanResult(
                status="CANCELLED" if outcome == "CANCELLED" else "DONE",
                initial_delays_us={device: 10.0 for device in DEVICES},
                initial_energy_mev=values[config.energy_pv],
                points=(best,) if best else (),
                best_point=best,
                timing_restored=outcome != "RESTORE_FAILED",
                energy_restored=True,
                restore_errors={},
            )
            log = TimingEnergyScanLog.create(tmp_path, {"group": request.group.element_id})
            try:
                result = replace(result, json_path=str(log.json_path), csv_path=str(log.csv_path))
                log.finish(result.to_mapping())
            finally:
                log.close()
            return result

        adapter = write_executor(request, manage_locks=manage_locks, cancel_requested=cancel_requested)
        adapter.run = run
        return adapter

    values = {config.energy_pv: 2200.0}

    def write_executor(request, **kwargs):
        for device in DEVICES:
            values.setdefault(request.group.pv(device, "enable"), 1)
            values.setdefault(request.group.pv(device, "delay_set"), 10.0)

        def write_many(names, delays, **_kwargs):
            assert active_locks == ["timing", "energy"]
            assert names == [request.group.pv(device, "delay_set") for device in DEVICES]
            for device, name, delay in zip(DEVICES, names, delays):
                values[name] = delay
                values[request.group.pv(device, "delay_readback")] = delay
            return [1] * len(names)

        def write_energy(name, energy, **_kwargs):
            assert active_locks == ["timing", "energy"]
            written.append((request.group.element_id, energy))
            if request.group == groups[2] and (
                outcome == "ROLLBACK_FAILED" or (outcome == "WRITE_FAILED" and energy > 2200.75)
            ):
                return False
            values[name] = energy
            return True

        return TimingEnergyScanExecutor(
            replace(request, settings=replace(
                request.settings, timing_settle_time_s=0.0, energy_settle_time_s=0.0,
            )),
            read_pv=values.get, write_many=write_many, write_pv=write_energy, **kwargs,
        )

    monkeypatch.setattr(
        scan_executor.TimingControlLock, "for_machine", lambda *_: lock("timing")
    )
    monkeypatch.setattr(
        scan_executor.EnergyControlLock, "for_machine", lambda *_: lock("energy")
    )
    monkeypatch.setattr(scan_executor.epics.ca, "use_initial_context", lambda: None)
    monkeypatch.setattr(
        scan_executor, "new_app_run_dir", lambda *_args, **_kwargs: tmp_path
    )
    monkeypatch.setattr(scan_executor, "TimingEnergyScanExecutor", executor)
    monkeypatch.setattr(scan_dialog, "TimingEnergyScanExecutor", write_executor)
    monkeypatch.setattr(QMessageBox, "question", lambda *_: QMessageBox.Yes)

    app = QApplication.instance() or QApplication([])
    dialog = LinkedTimingEnergyScanDialog(runtime, groups[0] if outcome == "SINGLE" else None)
    dialog.show()
    try:
        assert dialog.start.isEnabled() == (outcome == "SINGLE")
        assert not dialog.write_best.isChecked()
        assert dialog.apply_best.isVisible() and not dialog.apply_best.isEnabled()
        assert dialog.history.isEnabled() and not dialog.restore.isEnabled()
        if outcome == "DONE":
            for widget in (dialog.batch_tabs, dialog.energy_plot):
                splitter = widget.parentWidget()
                upper, lower = splitter.sizes()
                splitter.moveSplitter(upper - 60, 1)
                assert splitter.sizes()[0] < upper and splitter.sizes()[1] > lower
        if outcome != "SINGLE":
            dialog.batch_table.item(2, 0).setCheckState(Qt.Checked)
            dialog.batch_table.item(0, 0).setCheckState(Qt.Checked)
            if write_best:
                dialog.batch_table.item(3, 0).setCheckState(Qt.Checked)
        dialog.high.setValue(0.2)
        dialog.write_best.setChecked(write_best)
        dialog.start.click()
        assert not dialog.write_best.isEnabled()
        worker = dialog.worker
        assert worker is not None
        if outcome in ("CANCELLED", "CANCEL_AFTER_SCAN"):
            assert started.wait(5)
            dialog.reject()
            assert dialog.isVisible()
            finish_scan.set()
        assert worker.wait(5000)
        app.processEvents()

        assert not active_locks
        assert dialog.worker is None
        assert dialog.batch_table.item(1, 1).text() == "—"
        if outcome == "SINGLE":
            first = groups[0].element_id
            assert scanned == [first]
            assert written == ([(first, 2200.75)] if write_best else [])
            assert dialog.table.rowCount() == 1
            assert dialog.batch_tabs.currentWidget() is dialog.table
            assert dialog.apply_best.isEnabled() and dialog.restore.isEnabled()
            assert "best point is on the scan boundary" in dialog.status.text()
            return
        if write_best and outcome != "RESTORE_FAILED":
            first = groups[0].element_id
            if outcome == "CANCEL_AFTER_SCAN":
                assert scanned == [first] and not written
                assert dialog.batch_table.item(0, 1).text() == "Cancelled"
                assert dialog.batch_table.item(2, 1).text() == "Not run"
                return
            assert dialog.batch_table.item(0, 1).text() == "Best written · boundary"
            assert all(values[groups[0].pv(device, "delay_set")] == 10.1 for device in DEVICES)
            records = {group: json.loads(Path(result.json_path).read_text())["batch_apply"]
                       for group, result in dialog.batch_results.items()}
            assert records[first]["status"] == "APPLIED"
            assert records[first]["energy_setpoint_mev"] == 2200.75
            if outcome in ("DONE", "MISSING_SETPOINT"):
                assert scanned == [first, groups[2].element_id, groups[3].element_id]
                assert initial_energies == [2200.0, 2200.75, 2200.75]
                assert written == [(first, 2200.75), (groups[3].element_id, 2201.5)]
                assert values[config.energy_pv] == 2201.5
                assert records[groups[2].element_id]["status"] == "SKIPPED"
                assert dialog.batch_table.item(2, 1).text() == "Skipped"
                assert "2 best written · 1 skipped" in dialog.status.text()
            else:
                assert scanned == [first, groups[2].element_id]
                assert initial_energies == [2200.0, 2200.75]
                assert written[-1] == (groups[2].element_id, 2200.75)
                assert records[groups[2].element_id]["status"] == "APPLY_FAILED"
                assert dialog.batch_table.item(3, 1).text() == "Not run"
                assert all(values[groups[2].pv(device, "delay_set")] == 10.0 for device in DEVICES)
                if outcome == "ROLLBACK_FAILED":
                    assert "RESTORE FAILED" in dialog.machine_state.text()
                else:
                    assert dialog.batch_table.item(2, 1).text() == "Apply failed"
            return
        if outcome == "DONE":
            assert not written
            assert scanned == [groups[0].element_id, groups[2].element_id]
            assert offsets[0] == offsets[1]
            assert offsets[0][2] == pytest.approx(0.2)
            assert dialog.batch_table.item(0, 2).text() == "+0.100"
            assert dialog.batch_table.item(0, 3).text() == "2201.000"
            assert dialog.batch_table.item(2, 1).text() == "No valid point"
            assert dialog.table.rowCount() == 0
            dialog.batch_table.setCurrentCell(0, 0)
            assert dialog.table.rowCount() == 1
            for button, status in ((dialog.apply_best, "Applied"), (dialog.restore, "Restored")):
                assert button.isEnabled()
                button.click()
                assert not dialog.history.isEnabled()
                assert dialog.write_worker.wait(5000)
                app.processEvents()
                assert not active_locks
                assert dialog.batch_table.item(0, 1).text() == status
                expected_delay = 10.1 if status == "Applied" else 10.0
                assert all(values[groups[0].pv(device, "delay_set")] == expected_delay for device in DEVICES)
            assert written == [(groups[0].element_id, 2200.75), (groups[0].element_id, 2200.0)]
        else:
            assert scanned == [groups[0].element_id]
            assert dialog.batch_table.item(2, 1).text() == "Not run"
            if outcome == "RESTORE_FAILED":
                assert dialog.batch_table.item(0, 1).text() == "Restore failed"
                assert "RESTORE FAILED" in dialog.machine_state.text()
                assert dialog.restore.isEnabled() and not dialog.apply_best.isEnabled()
            else:
                assert dialog.batch_table.item(0, 1).text() == "Cancelled"
                assert not dialog.isVisible()
    finally:
        finish_scan.set()
        if dialog.worker is not None:
            dialog.worker.wait(5000)
            app.processEvents()
        dialog.close()


def test_machine_profile_rejects_invalid_linked_scan_grid_and_hard_limit():
    profile = load_profile("half")
    workflow = deepcopy(get_workflow(profile, "power_source_timing"))
    workflow["linked_energy_scan"]["offset"]["high"] = 0.95
    with pytest.raises(MachineProfileError, match="step grid"):
        _validate_linked_timing_energy_scan(
            profile, workflow, backends=("real",)
        )

    workflow = deepcopy(get_workflow(profile, "power_source_timing"))
    workflow["linked_energy_scan"]["offset"]["hard_limit"] = 1.1
    with pytest.raises(MachineProfileError, match="hard_limit"):
        _validate_linked_timing_energy_scan(
            profile, workflow, backends=("real",)
        )


def test_machine_profile_reuses_energy_match_validation_for_timing_scan():
    profile = load_profile("half")
    workflow = deepcopy(get_workflow(profile, "power_source_timing"))
    defaults = workflow["linked_energy_scan"]["energy_match_defaults"]
    defaults["measurement"]["min_fit_r_squared"] = 1.1
    with pytest.raises(MachineProfileError, match="min_fit_r_squared"):
        _validate_linked_timing_energy_scan(
            profile, workflow, backends=("real",)
        )
