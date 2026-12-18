from __future__ import annotations

import json
import math
import os
from copy import deepcopy
from dataclasses import asdict, replace
from pathlib import Path
from types import SimpleNamespace

import pytest

from half_linac.src.apps.rf_phase_scan.batch import (
    CrestQualitySettings,
    RFPhaseBatchDevice,
    RFPhaseBatchRunner,
    RFPhaseBatchTask,
    discover_batch_devices,
    evaluate_crest_quality,
)
from half_linac.src.apps.rf_phase_scan.executor import RFPhaseScanRequest
from half_linac.src.apps.rf_phase_scan.history import load_batch_history, load_crest_history
from half_linac.src.apps.rf_phase_scan.phase_energy_scan import (
    EnergyMatchResult,
    PhaseScanPoint,
    PhaseScanSettings,
    wrap_phase_deg,
)
from half_linac.src.shared.machine_profile import (
    MachineProfileError,
    get_workflow,
    load_app_context,
    load_profile,
)
from half_linac.src.shared.machine_profile.loader import _validate_basic_app_support


def _scan_result(
    *, crest=0.0, baseline=1000.0, amplitude=10.0, r_squared=0.98,
    points_used=7, rmse=0.2, status="DONE", restored=True,
    phases=range(-30, 31, 10), measured_crest=None, invalid_phases=(),
):
    measured_crest = crest if measured_crest is None else measured_crest
    return {
        "status": status,
        "message": None,
        "initial_phase_deg": 0.0,
        "initial_energy_mev": baseline,
        "phase_restored": restored,
        "energy_restored": restored,
        "points": [
            asdict(PhaseScanPoint(
                index=index, offset_deg=phase, requested_phase_unwrapped_deg=phase,
                command_phase_deg=wrap_phase_deg(phase),
                status="failed" if phase in invalid_phases else "ok", attempts=1,
                search_low_mev=950.0, search_high_mev=1050.0,
                matched_energy_mev=baseline + amplitude * math.cos(math.radians(phase - measured_crest)),
            ))
            for index, phase in enumerate(phases)
        ],
        "fit": {
            "baseline_energy_mev": baseline,
            "amplitude_mev": amplitude,
            "crest_phase_unwrapped_deg": crest,
            "crest_phase_command_deg": wrap_phase_deg(crest),
            "rmse_mev": rmse,
            "r_squared": r_squared,
            "points_used": points_used,
        },
        "csv_path": "scan.csv",
        "json_path": "scan.json",
    }


def test_crest_quality_accepts_valid_fit_and_one_step_boundary():
    assessment = evaluate_crest_quality(
        _scan_result(crest=-20.0),
        CrestQualitySettings(),
        energy_low_mev=0.0,
        energy_high_mev=2450.0,
    )

    assert assessment.accepted
    assert assessment.crest_phase_deg == pytest.approx(-20.0)
    assert assessment.crest_energy_mev == pytest.approx(1010.0)


@pytest.mark.parametrize("filename", ["crest_gain.json", "batch.json"])
def test_batch_history_loads_fitted_and_applied_crests(tmp_path, filename):
    batch_path = tmp_path / filename
    batch_path.write_text(
        json.dumps(
            {
                "schema_version": "rf_crest_batch_v1",
                "machine_id": "half",
                "backend": "real",
                "status": "completed_with_skips",
                "updated_at": "2026-10-29T12:30:00+08:00",
                "error": None,
                "items": [
                    {
                        "element_id": "LLRF01",
                        "display_name": "LLRF 01",
                        "status": "applied",
                        "applied_phase_deg": 5.0,
                        "json_path": "001_LLRF01/phase_energy_scan.json",
                        "quality": {
                            "accepted": True,
                            "reasons": [],
                            "crest_phase_deg": 5.0,
                            "energy_gain_mev": 15.0,
                            "r_squared": 0.99,
                        },
                    },
                    {
                        "element_id": "LLRF02",
                        "display_name": "LLRF 02",
                        "status": "skipped",
                        "quality": {
                            "accepted": False,
                            "reasons": ["Curve R2 is below threshold."],
                            "crest_phase_deg": -8.0,
                            "energy_gain_mev": 9.0,
                            "r_squared": 0.75,
                        },
                    },
                ],
            }
        ),
        encoding="utf-8",
    )

    history = load_crest_history(batch_path)

    assert history.status == "completed_with_skips"
    assert len(history.items) == 2
    assert history.items[0].crest_phase_deg == pytest.approx(5.0)
    assert history.items[0].applied_phase_deg == pytest.approx(5.0)
    assert history.items[0].json_path == (
        tmp_path / "001_LLRF01/phase_energy_scan.json"
    )
    assert history.items[1].crest_phase_deg == pytest.approx(-8.0)
    assert history.items[1].applied_phase_deg is None
    assert history.items[1].accepted is False
    assert history.items[1].reasons == ("Curve R2 is below threshold.",)


@pytest.mark.parametrize("theme,filename", [("light", "batch.json"), ("dark", "crest_gain.json")])
def test_history_opens_station_and_verification_curves(tmp_path, monkeypatch, theme, filename):
    monkeypatch.setenv("QT_QPA_PLATFORM", "offscreen")
    monkeypatch.setenv("HALF_LINAC_MACHINE_ID", "half")
    monkeypatch.setenv("HALF_LINAC_CONTROL_BACKEND", "vm")
    from PyQt5.QtWidgets import QApplication, QDialog, QPushButton, QTableWidget
    from matplotlib.colors import to_rgba
    from half_linac.src.apps.rf_phase_scan import main

    archive = tmp_path / "001_LLRF02"
    (archive / "verification").mkdir(parents=True)
    scan = archive / "scan.json"
    verification = archive / "verification" / "scan.json"
    result = dict(_scan_result(), schema_version="phase_energy_scan_v1", phase_mode="relative")
    scan.write_text(json.dumps(result))
    verification.write_text(json.dumps(dict(result, phase_mode="absolute", fit=None)))
    copied_from = Path("/original/runs/001_LLRF02")
    summary = tmp_path / filename
    summary.write_text(json.dumps(dict(schema_version="rf_crest_batch_v1", items=[
        dict(element_id="LLRF02", archive=str(copied_from), json_path=str(copied_from / "scan.json"),
             extrapolation=dict(json_path=str(copied_from / "verification" / "scan.json"))),
        dict(element_id="LLRF03", status="not_run"),
    ])))

    app = QApplication.instance() or QApplication([])
    window = main.RFPhaseScanWindow()
    window.current_theme = theme
    window._apply_theme()
    live_result = deepcopy(window.last_result)
    chosen = iter([summary, scan])
    monkeypatch.setattr(main.QFileDialog, "getOpenFileName", lambda *_: (str(next(chosen)), ""))
    curves, disabled = [], []

    def visit(dialog):
        dialog.show()
        app.processEvents()
        if isinstance(dialog, main.RFPhaseBatchHistoryDialog):
            table = dialog.findChild(QTableWidget)
            buttons = {b.text(): b for b in dialog.findChildren(QPushButton)}
            table.selectRow(1)
            disabled.append(not buttons["View scan curve…"].isEnabled())
            table.selectRow(0)
            buttons["View scan curve…"].click()
            buttons["View verification curve…"].click()
        else:
            plot = dialog.findChild(main.SpectrumPlot)
            curves.append((plot.axes.get_xlabel(), [line.get_label() for line in plot.axes.lines],
                           plot.fig.get_facecolor(), len(plot.axes.lines[0].get_xdata())))
        dialog.close()
        return QDialog.Rejected

    monkeypatch.setattr(QDialog, "exec_", visit)
    window.history_button.click()
    window.history_button.click()
    assert disabled == [True]
    assert curves == [
        ("Phase offset (deg)", ["phase mean", "phase fit"], to_rgba(main.PALETTES[theme]["plot"]), 7),
        ("Phase (deg)", ["phase mean"], to_rgba(main.PALETTES[theme]["plot"]), 7),
        ("Phase offset (deg)", ["phase mean", "phase fit"], to_rgba(main.PALETTES[theme]["plot"]), 7),
    ]
    assert not window.points_data and window.last_result == live_result
    window.close()


def test_review_curve_uses_reviewed_points_and_source_frames(tmp_path):
    result = dict(_scan_result(phases=[10, -10]), schema_version="phase_energy_scan_v2", phase_mode="absolute")
    result["points"][0]["frame_energies_mev"] = [1000, 1002, 1050]
    (tmp_path / "scan.json").write_text(json.dumps(result))
    review = tmp_path / "scan_review.json"
    review.write_text(json.dumps(dict(
        schema_version="phase_energy_review_v1", source_json_path="/old/scan.json", fit=result["fit"],
        points=[dict(index=0, matched_energy_mev=1001, use_in_fit=True, frame_use=[True, True, False]),
                dict(index=1, use_in_fit=False)],
    )))
    history = load_crest_history(review)
    excluded, included = history.points
    assert history.reviewed and history.source_json_path == tmp_path / "scan.json"
    assert excluded["requested_phase_unwrapped_deg"] == -10 and not excluded["use_in_fit"]
    assert included["matched_energy_mev"] == 1001
    assert included["frame_energies_mev"] == [1000, 1002, 1050]
    assert included["frame_use"] == [True, True, False]


def test_history_picker_prefers_latest_run_summary_and_falls_back_to_scan(tmp_path, monkeypatch):
    from unittest.mock import Mock
    from half_linac.src.apps.rf_phase_scan import main

    picker = Mock(return_value=("", ""))
    monkeypatch.setattr(main.QFileDialog, "getOpenFileName", picker)
    window = SimpleNamespace(runtime_paths={"runs_dir": tmp_path})

    def assert_start(expected):
        main.RFPhaseScanWindow._show_peak_history(window)
        assert Path(picker.call_args.args[2]) == expected
        filters = picker.call_args.args[3]
        assert all(name in filters for name in ("crest_gain.json", "batch.json", "phase_energy_scan_*.json"))

    assert_start(tmp_path)
    scan = tmp_path / "phase_energy_scan_20261029_120000.json"
    scan.touch()
    assert_start(scan)
    legacy = tmp_path / "batch_older" / "batch.json"
    current = tmp_path / "crest_gain_newer" / "crest_gain.json"
    for stamp, path in enumerate((legacy, current), 1):
        path.parent.mkdir()
        path.touch()
        os.utime(path, (stamp, stamp))
        assert_start(path)
    # An archive written by the older application can still be the latest run.
    os.utime(legacy, (3, 3))
    assert_start(legacy)


@pytest.mark.parametrize(
    ("changes", "reason"),
    [
        ({"r_squared": 0.89}, "R2"),
        ({"points_used": 4}, "points"),
        ({"rmse": float("nan")}, "not finite"),
        ({"crest": -21.0}, "interior"),
        ({"baseline": 2445.0, "amplitude": 10.0}, "energy limits"),
    ],
)
def test_crest_quality_rejects_invalid_fit(changes, reason):
    assessment = evaluate_crest_quality(
        _scan_result(**changes),
        CrestQualitySettings(),
        energy_low_mev=0.0,
        energy_high_mev=2450.0,
    )

    assert not assessment.accepted
    assert reason.lower() in " ".join(assessment.reasons).lower()


def test_half_batch_candidates_are_profile_ordered_and_exclude_prebuncher():
    context = load_app_context(
        "rf_phase_scan", machine_id="half", control_backend="real"
    )
    workflow = get_workflow(context.profile, "rf_phase_scan")
    devices = discover_batch_devices(
        context,
        workflow,
        workflow["scan"]["phase"]["readback_verification"]["channel"],
    )

    assert [device.element_id for device in devices] == [
        f"LLRF{index:02d}" for index in range(1, 21)
    ]
    assert all(
        left.order < right.order for left, right in zip(devices, devices[1:])
    )


def test_rf_batch_profile_is_optional_and_rejects_invalid_quality():
    profile = load_profile("half")
    workflow = deepcopy(get_workflow(profile, "rf_phase_scan"))
    workflow.pop("batch")
    profile.workflows["rf_phase_scan"] = workflow
    _validate_basic_app_support(profile, "rf_phase_scan", "real")

    workflow = deepcopy(get_workflow(load_profile("half"), "rf_phase_scan"))
    workflow["batch"]["quality"]["min_points_used"] = 14
    profile.workflows["rf_phase_scan"] = workflow
    with pytest.raises(MachineProfileError, match="min_points_used"):
        _validate_basic_app_support(profile, "rf_phase_scan", "real")


def test_rf_batch_profile_rejects_unknown_exclusion_tag():
    profile = load_profile("half")
    workflow = deepcopy(get_workflow(profile, "rf_phase_scan"))
    workflow["batch"]["exclude_tags"] = ["not-a-physical-tag"]
    profile.workflows["rf_phase_scan"] = workflow

    with pytest.raises(MachineProfileError, match="unknown RF tag"):
        _validate_basic_app_support(profile, "rf_phase_scan", "real")


def test_rf_batch_extrapolation_profile_limit_is_optional_and_validated():
    profile = load_profile("half")
    workflow = deepcopy(get_workflow(profile, "rf_phase_scan"))
    profile.workflows["rf_phase_scan"] = workflow
    workflow["batch"]["extrapolation"]["max_extension_deg"] = 0
    with pytest.raises(MachineProfileError, match="max_extension_deg"):
        _validate_basic_app_support(profile, "rf_phase_scan", "real")
    workflow["batch"].pop("extrapolation")
    _validate_basic_app_support(profile, "rf_phase_scan", "real")


def test_crest_station_selection_and_apply_policy(monkeypatch):
    monkeypatch.setenv("QT_QPA_PLATFORM", "offscreen")
    monkeypatch.setenv("HALF_LINAC_MACHINE_ID", "half")
    monkeypatch.setenv("HALF_LINAC_CONTROL_BACKEND", "real")
    from PyQt5.QtWidgets import QApplication
    from half_linac.src.apps.rf_phase_scan.main import RFPhaseScanWindow

    app = QApplication.instance() or QApplication([])
    window = RFPhaseScanWindow()
    stations = window.crest_stations
    try:
        expected_stations = [f"LLRF{index:02d}" for index in range(1, 21)]
        assert list(stations.rows) == expected_stations
        assert stations.table.rowCount() == len(expected_stations)
        header = stations.table.horizontalHeader()
        for col, title in enumerate(stations.COLUMNS):
            assert header.sectionSize(col) >= header.sectionSizeHint(col), title
        assert [d.element_id for d in stations.selected_devices()] == ["LLRF01"]
        assert stations.apply_qualified.isChecked()
        assert not stations.extrapolate.isHidden()
        assert not stations.extrapolate.isChecked()
        assert window.start.isEnabled()
        stations.table.selectRow(stations.rows["LLRF03"])
        assert window.displayed_station == "LLRF03"
        assert [d.element_id for d in stations.selected_devices()] == ["LLRF01"]
        stations.extrapolate.setChecked(True)
        assert stations.extension_limit.isEnabled()
        stations.all_button.click()
        assert [d.element_id for d in stations.selected_devices()] == expected_stations
        assert stations.apply_qualified.isChecked()
        stations.clear_button.click()
        assert not window.start.isEnabled()
        assert not stations.apply_qualified.isEnabled()
        stations.select_stations(["LLRF01"])
        assert stations.apply_qualified.isChecked()
        stations.apply_qualified.setChecked(False)
        stations.all_button.click()
        assert not stations.apply_qualified.isChecked()
        assert stations.extrapolate.isHidden()
    finally:
        window.close()
        app.processEvents()


@pytest.mark.parametrize("apply", [False, True])
def test_crest_page_runs_selected_stations_and_reviews_each_result(monkeypatch, tmp_path, apply):
    from time import monotonic
    from PyQt5.QtWidgets import QApplication, QMessageBox
    from half_linac.src.apps.rf_phase_scan import batch, main

    monkeypatch.setenv("QT_QPA_PLATFORM", "offscreen")
    monkeypatch.setenv("HALF_LINAC_MACHINE_ID", "half")
    monkeypatch.setenv("HALF_LINAC_CONTROL_BACKEND", "real")
    monkeypatch.setattr(main, "PV", lambda *_: object())
    monkeypatch.setattr(main.RFPhaseScanWindow, "preview_current_diagnostic", lambda *_a, **_kw: True)
    monkeypatch.setattr(main.RFPhaseScanWindow, "_load_latest_background", lambda *_a, **_kw: None)
    monkeypatch.setattr(main, "resolve_app_runtime_paths", lambda *_: {"runs_dir": tmp_path, "latest_dir": tmp_path})
    monkeypatch.setattr(QMessageBox, "question", lambda *_: QMessageBox.Yes)
    seen = []
    writes = []
    state = {}

    class Executor:
        def __init__(self, request, **options):
            self.request = request
            self.directory = options["runs_dir"]

        def run(self):
            name = self.request.target.element_id
            seen.append(name)
            result = _scan_result(crest=len(seen), baseline=state[self.request.energy_pv])
            result["json_path"] = str(self.directory / "phase_energy_scan.json")
            for point in result["points"]:
                energy = point["matched_energy_mev"]
                point["frame_energies_mev"] = [energy - 0.1, energy, energy + 0.1]
            return result

        def set_phase(self, value):
            writes.append((self.request.target.element_id, "phase"))
            state[self.request.phase_pv] = state[self.request.phase_readback_pv] = value

        def set_energy(self, value):
            writes.append((self.request.target.element_id, "energy"))
            state[self.request.energy_pv] = value

    def runner(**kwargs):
        for dev in kwargs["devices"]:
            state[dev.phase_pv] = state[dev.phase_readback_pv] = 0.
        state[kwargs["tasks"][0].request.energy_pv] = 1000.
        return RFPhaseBatchRunner(**kwargs, executor_factory=Executor, read=state.get, lock_factory=lambda *_: _FakeLock())

    monkeypatch.setattr(batch, "RFPhaseBatchRunner", runner)
    app = QApplication.instance() or QApplication([])
    window = main.RFPhaseScanWindow()
    panel = window.crest_stations
    try:
        window.tuning_tabs.setCurrentWidget(window.crest_page)
        panel.select_stations(["LLRF03", "LLRF01"])
        panel.apply_qualified.setChecked(apply)
        if apply:
            with monkeypatch.context() as cancel:
                cancel.setattr(QMessageBox, "question", lambda *_: QMessageBox.Cancel)
                window.start.click()
                assert window.thread is None and not seen and not writes
        window.start.click()
        assert not window.start.isEnabled() and window.stop.isEnabled()
        assert not window.tuning_tabs.isTabEnabled(window.tuning_tabs.indexOf(window.recovery_page))
        deadline = monotonic() + 10
        while window.thread is not None and monotonic() < deadline:
            app.processEvents()
        assert window.thread is None
        assert len(list(tmp_path.glob("crest_gain_*/crest_gain.json"))) == 1
        assert seen == ["LLRF01", "LLRF03"]
        assert writes == ([(name, field) for name in seen for field in ("phase", "energy")] if apply else [])
        for crest, name in enumerate(seen, 1):
            row = panel.rows[name]
            panel.table.selectRow(row)
            assert panel.table.item(row, 6).text() == ("Applied" if apply else "Restored")
            assert window.displayed_station == name and window.review_button.isEnabled()
            assert window.last_fit["crest_phase_command_deg"] == crest
            assert name in window.last_result["json_path"]
            assert len(window.points_data) == 7
        panel.table.selectRow(panel.rows["LLRF01"])
        window.points_data[0]["frame_use"][0] = False
        window._recalculate_review()
        review_path = window.last_review_path
        assert review_path.is_file()
        panel.table.selectRow(panel.rows["LLRF02"])
        assert not window.review_button.isEnabled() and not window.points_data
        panel.table.selectRow(panel.rows["LLRF01"])
        assert window.last_review_path == review_path
        assert window.points_data[0]["frame_use"] == [False, True, True]
        assert [d.element_id for d in panel.selected_devices()] == seen
    finally:
        window.close()
        app.processEvents()


def test_single_scan_thread_keeps_executor_owned_lock_behavior(monkeypatch):
    import half_linac.src.apps.rf_phase_scan.main as main_module

    calls = []

    class FakeExecutor:
        def __init__(self, request, **options):
            calls.append((request, options))

        def run(self):
            return {
                "status": "DONE",
                "points": [],
                "fit": None,
                "phase_restored": True,
                "energy_restored": True,
            }

    monkeypatch.setattr(main_module, "RFPhaseScanExecutor", FakeExecutor)
    context = SimpleNamespace(
        machine=SimpleNamespace(id="half"),
        control_backend=SimpleNamespace(name="real"),
    )
    target = SimpleNamespace(element_id="LLRF01", pv_name="PHASE")
    thread = main_module.ScanThread(
        context=context,
        target=target,
        settings=PhaseScanSettings(
            low_offset_deg=-30.0,
            high_offset_deg=30.0,
            points=7,
            phase_settle_time_s=0.0,
            tracking_half_window_mev=50.0,
            energy_low_mev=0.0,
            energy_high_mev=2450.0,
        ),
        scan={"design_eta_m": -0.75},
        image_pv=object(),
        image_shape=(10, 10),
        pixel_width_mm=0.1,
        phase_pv="PHASE",
        phase_readback_pv="PHASE_RB",
        phase_verification={
            "tolerance_deg": 0.1,
            "timeout_s": 1.0,
            "poll_interval_s": 0.01,
        },
        energy_pv="ENERGY",
        remove_bg=False,
        bg_image=None,
        background_metadata={},
        point_measurement={
            "samples": 1,
            "interval_s": 0.0,
            "min_valid_samples": 1,
        },
    )
    emitted = []
    thread.done.connect(emitted.append)

    thread.run()

    assert calls[0][1]["manage_lock"] is True
    assert emitted[0]["status"] == "DONE"


class _FakeLock:
    def __init__(self):
        self.acquires = 0
        self.releases = 0

    def acquire(self):
        self.acquires += 1

    def release(self):
        self.releases += 1


def _batch_fixture(tmp_path: Path, count=2, *, phase_points=7):
    context = SimpleNamespace(
        machine=SimpleNamespace(id="half"),
        control_backend=SimpleNamespace(name="real"),
        profile=load_profile("half"),
    )
    state = {"ENERGY": 1000.0}
    devices = []
    tasks = []
    settings = PhaseScanSettings(
        low_offset_deg=-30.0,
        high_offset_deg=30.0,
        points=phase_points,
        phase_settle_time_s=0.0,
        tracking_half_window_mev=50.0,
        energy_low_mev=0.0,
        energy_high_mev=2450.0,
    )
    for index in range(1, count + 1):
        element_id = f"LLRF{index:02d}"
        target = SimpleNamespace(element_id=element_id, pv_name=f"P{index}")
        device = RFPhaseBatchDevice(
            element_id=element_id,
            display_name=element_id,
            order=index,
            target=target,
            phase_pv=f"P{index}",
            phase_readback_pv=f"R{index}",
        )
        state[f"P{index}"] = float(index)
        state[f"R{index}"] = float(index)
        request = RFPhaseScanRequest(
            context=context,
            target=target,
            settings=settings,
            scan={"design_eta_m": -0.75},
            image_pv=object(),
            image_shape=(10, 10),
            pixel_width_mm=0.1,
            phase_pv=f"P{index}",
            phase_readback_pv=f"R{index}",
            phase_verification={
                "tolerance_deg": 0.1,
                "timeout_s": 1.0,
                "poll_interval_s": 0.01,
            },
            energy_pv="ENERGY",
            remove_bg=False,
            bg_image=None,
            background_metadata={},
            point_measurement={
                "samples": 1,
                "interval_s": 0.0,
                "min_valid_samples": 1,
            },
        )
        devices.append(device)
        tasks.append(RFPhaseBatchTask(device, request))
    return context, state, tuple(devices), tuple(tasks), tmp_path / "batch"


def _runner(
    monkeypatch, tmp_path, results, *, count=2, on_apply=None, on_run=None,
    fail_energy_apply=False, max_extension_deg=None, phase_points=7, verify=None,
):
    import half_linac.src.apps.rf_phase_scan.batch as batch_module

    monkeypatch.setattr(
        batch_module, "require_workflow_write_allowed", lambda *_args: None
    )
    context, state, devices, tasks, directory = _batch_fixture(
        tmp_path, count, phase_points=phase_points
    )
    lock = _FakeLock()
    observations = {"manage_lock": [], "initial_energies": [], "extensions": []}
    result_map = dict(results)

    class FakeExecutor:
        def __init__(
            self, request, *, cancel_requested, callbacks, runs_dir, manage_lock,
        ):
            self.request = request
            self.cancel_requested = cancel_requested
            self.callbacks = callbacks
            self.runs_dir = Path(runs_dir)
            self.initial_energy = state["ENERGY"]
            self.energy_failure_used = False
            observations["manage_lock"].append(manage_lock)

        def run(self):
            assert (directory / "initial_snapshot.json").is_file()
            observations["initial_energies"].append(state["ENERGY"])
            if on_run is not None:
                on_run(self)
            if self.request.extension is None:
                result = deepcopy(result_map[self.request.target.element_id])
            else:
                observations["extensions"].append(self.request.extension)
                result = verify(self)
                result.update(
                    csv_path=str(self.runs_dir / "scan.csv"),
                    json_path=str(self.runs_dir / "scan.json"),
                )
            result["initial_phase_deg"] = state[self.request.phase_pv]
            result["initial_energy_mev"] = self.initial_energy
            return result

        def set_phase(self, value):
            state[self.request.phase_pv] = float(value)
            state[self.request.phase_readback_pv] = float(value)

        def set_energy(self, value):
            if (
                fail_energy_apply
                and not self.energy_failure_used
                and float(value) != self.initial_energy
            ):
                self.energy_failure_used = True
                raise RuntimeError("energy apply failed")
            state["ENERGY"] = float(value)
            if on_apply is not None and float(value) != self.initial_energy:
                on_apply(self)

    runner = RFPhaseBatchRunner(
        context=context,
        devices=devices,
        tasks=tasks,
        quality=CrestQualitySettings(),
        directory=directory,
        executor_factory=FakeExecutor,
        read=state.get,
        lock_factory=lambda *_args: lock,
        max_extension_deg=max_extension_deg,
    )
    return runner, state, lock, observations, directory


def test_batch_applies_each_crest_and_next_scan_uses_followed_energy(
    monkeypatch, tmp_path
):
    runner, state, lock, observations, directory = _runner(
        monkeypatch,
        tmp_path,
        {
            "LLRF01": _scan_result(crest=5.0, baseline=1000.0, amplitude=10.0),
            "LLRF02": _scan_result(crest=15.0, baseline=1010.0, amplitude=20.0),
        },
    )

    result = runner.run()

    assert result.status == "completed"
    assert [record["status"] for record in result.records] == ["applied", "applied"]
    assert state["P1"] == pytest.approx(5.0)
    assert state["P2"] == pytest.approx(15.0)
    assert state["ENERGY"] == pytest.approx(1030.0)
    assert observations["initial_energies"] == pytest.approx([1000.0, 1010.0])
    assert observations["manage_lock"] == [False, False]
    assert (lock.acquires, lock.releases) == (1, 1)
    saved = json.loads((directory / "crest_gain.json").read_text(encoding="utf-8"))
    assert saved["status"] == "completed"
    assert saved["configuration"]["selected_elements"] == ["LLRF01", "LLRF02"]
    assert saved["initial_snapshot"]["energy_setpoint_mev"] == pytest.approx(1000.0)


@pytest.mark.parametrize("count", [1, 2])
def test_scan_and_restore_keeps_initial_settings_and_records_fits(monkeypatch, tmp_path, count):
    results = {f"LLRF{i:02d}": _scan_result(crest=5.0) for i in range(1, count + 1)}
    runner, state, lock, observed, directory = _runner(
        monkeypatch, tmp_path, results, count=count, phase_points=3,
    )
    runner.apply_qualified = False
    initial = state.copy()
    result = runner.run()
    assert result.status == "completed"
    assert state == initial
    assert observed["initial_energies"] == [initial["ENERGY"]] * count
    assert [record["status"] for record in result.records] == ["restored"] * count
    assert all(record["quality"]["crest_phase_deg"] == 5 for record in result.records)
    assert (lock.acquires, lock.releases) == (1, 1)
    assert not json.loads((directory / "crest_gain.json").read_text())["configuration"]["apply_qualified"]


def test_batch_skips_rejected_fit_and_continues(monkeypatch, tmp_path):
    runner, state, _lock, observations, _directory = _runner(
        monkeypatch,
        tmp_path,
        {
            "LLRF01": _scan_result(r_squared=0.5),
            "LLRF02": _scan_result(crest=12.0, baseline=1000.0, amplitude=15.0),
        },
    )

    result = runner.run()

    assert result.status == "completed_with_skips"
    assert [record["status"] for record in result.records] == ["skipped", "applied"]
    assert state["P1"] == pytest.approx(1.0)
    assert state["P2"] == pytest.approx(12.0)
    assert observations["initial_energies"] == pytest.approx([1000.0, 1000.0])


def test_batch_stop_waits_for_current_restore_and_leaves_remaining_not_run(
    monkeypatch, tmp_path
):
    holder = {}

    def stop_during_scan(_executor):
        holder["runner"].stop()

    runner, state, lock, _observations, _directory = _runner(
        monkeypatch,
        tmp_path,
        {
            "LLRF01": _scan_result(status="CANCELLED", restored=True),
            "LLRF02": _scan_result(),
        },
        on_run=stop_during_scan,
    )
    holder["runner"] = runner

    result = runner.run()

    assert result.status == "stopped"
    assert [record["status"] for record in result.records] == ["stopped", "not_run"]
    assert state["P1"] == pytest.approx(1.0)
    assert state["ENERGY"] == pytest.approx(1000.0)
    assert (lock.acquires, lock.releases) == (1, 1)


def test_batch_external_phase_drift_stops_remaining_items(monkeypatch, tmp_path):
    def drift_after_first_apply(executor):
        if executor.request.target.element_id == "LLRF01":
            state["P2"] = 99.0
            state["R2"] = 99.0

    runner, state, _lock, _observations, _directory = _runner(
        monkeypatch,
        tmp_path,
        {
            "LLRF01": _scan_result(crest=5.0),
            "LLRF02": _scan_result(crest=15.0, baseline=1010.0),
            "LLRF03": _scan_result(crest=25.0, baseline=1020.0),
        },
        count=3,
        on_apply=drift_after_first_apply,
    )

    result = runner.run()

    assert result.status == "failed"
    assert "changed outside this batch" in result.error
    assert [record["status"] for record in result.records] == [
        "applied", "failed", "not_run",
    ]


def test_batch_energy_apply_failure_rolls_back_current_item(monkeypatch, tmp_path):
    runner, state, lock, _observations, _directory = _runner(
        monkeypatch,
        tmp_path,
        {"LLRF01": _scan_result(crest=5.0)},
        count=1,
        fail_energy_apply=True,
    )

    result = runner.run()

    assert result.status == "failed"
    assert result.records[0]["status"] == "failed"
    assert state["P1"] == pytest.approx(1.0)
    assert state["ENERGY"] == pytest.approx(1000.0)
    assert (lock.acquires, lock.releases) == (1, 1)


def test_batch_without_extrapolation_still_skips_outside_crest(monkeypatch, tmp_path):
    runner, state, _lock, observations, directory = _runner(
        monkeypatch, tmp_path, {"LLRF01": _scan_result(crest=45.0)}, count=1,
    )

    result = runner.run()

    assert result.status == "completed_with_skips"
    assert result.records[0]["status"] == "skipped"
    assert "interior" in result.records[0]["message"]
    assert observations["manage_lock"] == [False]
    assert observations["extensions"] == []
    assert state["P1"] == 1.0
    assert state["ENERGY"] == 1000.0
    saved = json.loads((directory / "crest_gain.json").read_text(encoding="utf-8"))
    assert "max_extension_deg" not in saved["configuration"]
    assert "extrapolation" not in saved["items"][0]


def test_batch_enforces_profile_extension_limit_at_preflight(monkeypatch, tmp_path):
    runner, state, lock, observations, _directory = _runner(
        monkeypatch, tmp_path, {}, count=1, max_extension_deg=31,
    )

    result = runner.run()

    assert result.status == "failed"
    assert "between 1 and 30 deg" in result.error
    assert lock.acquires == 0
    assert observations["manage_lock"] == []
    assert (state["P1"], state["ENERGY"]) == (1.0, 1000.0)


@pytest.mark.parametrize(("direction", "center", "invalid_endpoint"), [
    (1, 0, False), (-1, 0, False), (1, 140, False), (1, 0, True),
])
def test_batch_verifies_extrapolated_crest_and_applies_refit(
    monkeypatch, tmp_path, direction, center, invalid_endpoint,
):
    predicted = center + direction * 45.0
    measured = center + direction * 44.0
    boundary = center + direction * (25 if invalid_endpoint else 30)
    expected_phases = tuple(range(boundary, center + direction * 56, direction * 5))
    first = _scan_result(
        crest=predicted, measured_crest=measured, phases=range(center - 30, center + 31, 5),
        invalid_phases=(center + 30,) if invalid_endpoint else (),
    )
    runner, state, lock, observations, directory = _runner(
        monkeypatch, tmp_path,
        {"LLRF01": first, "LLRF02": _scan_result(crest=10.0, baseline=1010.0)},
        phase_points=13, max_extension_deg=30 if invalid_endpoint else 25,
        verify=lambda executor: _scan_result(crest=measured, phases=executor.request.extension.phases_deg),
    )

    result = runner.run()

    assert result.status == "completed"
    assert [record["status"] for record in result.records] == ["applied", "applied"]
    assert [extension.phases_deg for extension in observations["extensions"]] == [expected_phases]
    assert observations["initial_energies"] == pytest.approx([1000.0, 1000.0, 1010.0])
    assert observations["manage_lock"] == [False, False, False]
    assert state["P1"] == pytest.approx(wrap_phase_deg(measured))
    assert state["ENERGY"] == pytest.approx(1020.0)
    assert (lock.acquires, lock.releases) == (1, 1)

    saved_path = directory / "crest_gain.json"
    saved = json.loads(saved_path.read_text(encoding="utf-8"))
    assert saved["configuration"]["max_extension_deg"] == runner.max_extension_deg
    record = saved["items"][0]["extrapolation"]
    assert record["predicted_crest_unwrapped_deg"] == pytest.approx(predicted)
    assert record["final_fit"]["crest_phase_unwrapped_deg"] == pytest.approx(measured)
    assert record["final_fit"]["points_used"] == len(first["points"]) - 1 - invalid_endpoint + len(expected_phases)
    history = load_batch_history(saved_path)
    assert history.items[0].verified
    assert history.items[0].verification_json_path == directory / "001_LLRF01" / "verification" / "scan.json"
    assert not history.items[1].verified


@pytest.mark.parametrize(("crest", "score", "reason"), [
    (45.0, 0.98, "limit 24 deg"),
    (45.0, 0.50, "below"),
    (27.0, 0.98, "interior"),
])
def test_batch_only_extends_eligible_fits_with_room_for_post_crest_points(
    monkeypatch, tmp_path, crest, score, reason,
):
    runner, state, _lock, observations, _directory = _runner(
        monkeypatch, tmp_path,
        {"LLRF01": _scan_result(crest=crest, r_squared=score, phases=range(-30, 31, 5))},
        count=1, phase_points=13, max_extension_deg=24,
    )

    result = runner.run()

    assert result.status == "completed_with_skips"
    assert reason in result.records[0]["message"]
    assert observations["extensions"] == []
    assert (state["P1"], state["ENERGY"]) == (1.0, 1000.0)


@pytest.mark.parametrize(("failure", "reason"), [
    ("anchor", "boundary exceeds the energy tolerance"),
    ("signal", "did not measure every planned phase"),
    ("coverage", "did not measure both sides"),
])
def test_batch_skips_unverified_crest_and_continues(monkeypatch, tmp_path, failure, reason):
    true_crest = 58.0 if failure == "coverage" else 45.0

    def verify(executor):
        phases = executor.request.extension.phases_deg
        result = _scan_result(
            crest=true_crest, phases=phases, invalid_phases=(55.0,) if failure == "signal" else (),
        )
        if failure == "anchor":
            result["points"][0]["matched_energy_mev"] += 2.0
        return result

    runner, state, _lock, observations, _directory = _runner(
        monkeypatch, tmp_path,
        {
            "LLRF01": _scan_result(crest=45.0, measured_crest=true_crest, phases=range(-30, 31, 5)),
            "LLRF02": _scan_result(crest=10.0),
        },
        phase_points=13, max_extension_deg=30, verify=verify,
    )

    result = runner.run()

    assert result.status == "completed_with_skips"
    assert [record["status"] for record in result.records] == ["skipped", "applied"]
    assert reason in result.records[0]["message"]
    assert state["P1"] == 1.0
    assert observations["initial_energies"] == [1000.0, 1000.0, 1000.0]


@pytest.mark.parametrize(("scan_status", "restored", "batch_status", "item_status"), [
    ("CANCELLED", True, "stopped", "stopped"),
    ("FAILED", True, "failed", "failed"),
    ("RESTORE_FAILED", False, "failed", "failed"),
])
def test_batch_stops_after_verification_fault_or_operator_stop(
    monkeypatch, tmp_path, scan_status, restored, batch_status, item_status,
):
    def verify(_executor):
        if scan_status == "CANCELLED":
            runner.stop()
        return _scan_result(status=scan_status, restored=restored, phases=())

    runner, state, lock, observations, _directory = _runner(
        monkeypatch, tmp_path, {"LLRF01": _scan_result(crest=45.0, phases=range(-30, 31, 5))},
        phase_points=13, max_extension_deg=30, verify=verify,
    )

    result = runner.run()

    assert result.status == batch_status
    assert [record["status"] for record in result.records] == [item_status, "not_run"]
    assert result.records[0]["extrapolation"]["scan_status"] == scan_status
    assert (state["P1"], state["ENERGY"]) == (1.0, 1000.0)
    assert len(observations["initial_energies"]) == 2
    assert (lock.acquires, lock.releases) == (1, 1)


def test_batch_executor_archives_both_scans_and_follows_verified_crest(monkeypatch, tmp_path):
    from half_linac.src.apps.rf_phase_scan import batch, executor

    context, state, devices, tasks, directory = _batch_fixture(tmp_path, 1, phase_points=13)
    request = replace(tasks[0].request, scan={"settle_time_s": 0.0})
    tasks = (replace(tasks[0], request=request),)

    def write(pv, value, **_kwargs):
        state[pv] = value
        if pv == "P1":
            state["R1"] = value
        return True

    def match(_executor, _center, _low, _high, _attempt):
        energy = 1000.0 + 10.0 * math.cos(math.radians(state["P1"] - 46.0))
        return EnergyMatchResult(True, "DONE", energy_mev=energy)

    monkeypatch.setattr(batch, "require_workflow_write_allowed", lambda *_args: None)
    monkeypatch.setattr(executor, "require_workflow_write_allowed", lambda *_args: None)
    monkeypatch.setattr(executor, "caget", state.get)
    monkeypatch.setattr(executor, "caput", write)
    monkeypatch.setattr(executor.RFPhaseScanExecutor, "_match", match)

    runner = RFPhaseBatchRunner(
        context=context, devices=devices, tasks=tasks, quality=CrestQualitySettings(),
        directory=directory, read=state.get, lock_factory=lambda *_args: _FakeLock(),
        max_extension_deg=25,
    )

    result = runner.run()

    assert result.status == "completed", result.error
    item = result.records[0]
    verification = item["extrapolation"]
    assert item["applied_phase_deg"] == pytest.approx(46.0)
    assert (state["P1"], state["ENERGY"]) == pytest.approx((46.0, 1010.0))
    primary_path = Path(item["json_path"])
    verification_path = Path(verification["json_path"])
    assert primary_path.parent / "verification" == verification_path.parent
    assert Path(item["csv_path"]).is_file()
    assert Path(verification["csv_path"]).is_file()
    supplemental = json.loads(verification_path.read_text(encoding="utf-8"))
    assert supplemental["extension"]["phases_deg"] == list(range(31, 57, 5))
    assert len(supplemental["points"]) == 6
    assert supplemental["phase_restored"] and supplemental["energy_restored"]
