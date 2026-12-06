"""Offscreen operator checks; no PV connections or Elegant processes."""
import os
os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from dataclasses import replace
import importlib.util
import json
import subprocess
from pathlib import Path
import sys

import pytest
from PyQt5.QtGui import QPalette
from PyQt5.QtWidgets import QApplication, QFileDialog, QTreeView

from half_linac.src.apps.digital_shadow.forms import moments_to_twiss, twiss_to_moments
from half_linac.src.apps.digital_shadow.main import DigitalShadowWindow
from half_linac.src.shared.digital_shadow.example import write_example
from half_linac.src.shared.digital_shadow.impact_model import IMPACT_L01B_PROBE, IMPACT_NOMINAL, IMPACT_SNAPSHOT, IMPACT_SOLENOIDS
from half_linac.src.shared.digital_shadow.models import Diagnostic, ShadowRequest
from half_linac.src.shared.digital_shadow.particle_model import PARTICLE_REQUEST_SCHEMA, ParticleModelRequest
from half_linac.src.shared.digital_shadow.session import file_digest
from half_linac.src.shared.runtime_state import read_runtime_state, write_runtime_state


@pytest.fixture
def app():
    return QApplication.instance() or QApplication([])


@pytest.fixture
def window(tmp_path, monkeypatch, app):
    def forbidden(*args, **kwargs):
        raise AssertionError("Form edits and viewing must not access PVs")
    for name in ("PV", "caget", "caput", "caget_many", "caput_many"):
        monkeypatch.setattr("epics." + name, forbidden)
    monkeypatch.setenv("HALF_LINAC_CONTROL_BACKEND", "real")
    window = DigitalShadowWindow(output_root=tmp_path / "runs")
    yield window
    window.controller.shutdown_now()
    window.close()
    app.processEvents()


def test_startup_is_offline_even_when_launcher_is_real(window, tmp_path):
    assert window.mode.currentData() == "replay"
    assert window.context.control_backend.name == "vm"
    assert not window.controller.busy
    assert not window.stop_button.isEnabled()
    assert not (tmp_path / "runs").exists()
    assert window.results.rowCount() == 0
    assert not window.empty_result.isHidden()
    assert window.canvas.isHidden() and window.results.isHidden()


@pytest.mark.parametrize("theme", ["dark", "light"])
def test_file_picker_uses_workspace_colors(theme, app, tmp_path, monkeypatch):
    monkeypatch.setenv("HALF_LINAC_INITIAL_THEME", theme)
    window = DigitalShadowWindow(output_root=tmp_path)
    dialog = QFileDialog(window, "Open snapshot", str(tmp_path))
    try:
        dialog.setOption(QFileDialog.DontUseNativeDialog)
        dialog.setViewMode(QFileDialog.Detail)
        dialog.show()
        app.processEvents()
        colors = window.colors
        assert dialog.palette().color(QPalette.Window).name() == colors.window
        viewport = dialog.findChild(QTreeView, "treeView").viewport()
        for role, expected in ((QPalette.Base, colors.surface), (QPalette.Text, colors.text),
                               (QPalette.Highlight, colors.primary), (QPalette.HighlightedText, colors.on_primary)):
            assert viewport.palette().color(role).name() == expected
    finally:
        dialog.reject()
        window.close()


def test_geometric_units_and_twiss_round_trip():
    moments = twiss_to_moments(39, 0.73, 10)
    assert moments[0] == pytest.approx(39e-5)
    assert moments[1] == pytest.approx(-0.73e-5)
    assert moments[2] == pytest.approx(1e-5 * (1 + 0.73**2) / 39)
    assert moments_to_twiss(moments) == pytest.approx((39, 0.73, 10))


@pytest.mark.parametrize("values", [(0, 1, 1), (1, 1, 0), (1, float("inf"), 1), (1, 0, -1)])
def test_invalid_beam_rejected(values):
    with pytest.raises(ValueError):
        twiss_to_moments(*values)


def test_request_round_trip_preserves_precision_units_and_advanced_fields(window, tmp_path):
    directory = write_example(tmp_path / "example", vm=True)
    request = ShadowRequest.from_dict(read_runtime_state(directory / "request.json"))
    request = replace(request, x_moments=(4.123456789123457e-6, 1.654321987654321e-8, 2.456789123456789e-8),
        diagnostics=(Diagnostic("PRF06", "sigx", "m", "rms"), Diagnostic("PRF06", "sigy", "mm", "rms")),
        fitted_diagnostics=("PRF07/sigx", "PRF07/sigy"), max_capture_duration_s=3.125,
        diagnostic_max_age_s=1.75, model_timeout_s=9.5)
    window.form.load_request(request)
    assert window.form.request().as_metadata() == request.as_metadata()
    window.form.beam_fields["x"][0].setText("50")
    changed = window.form.request()
    assert changed.x_moments != request.x_moments
    assert changed.y_moments == request.y_moments
    assert changed.fitted_diagnostics == request.fitted_diagnostics


def test_example_is_synthetic_and_no_task_starts(window):
    window.example_button.click()
    request = window.form.request()
    assert request.beam_basis == "assumed"
    assert "SYNTHETIC" in request.beam_provenance
    assert "SYNTHETIC" in window.status_label.text()
    assert not window.controller.busy
    assert read_runtime_state(window.snapshot_edit.text())["machine"]["control_backend"] == "vm"


@pytest.mark.parametrize("blank", ["", "   "])
def test_missing_source_points_to_visible_field_and_example_action(window, app, blank):
    window.show()
    app.processEvents()
    window.example_button.click()
    window.form.provenance.setText(blank)
    window.setup_tabs.setCurrentIndex(1)
    window.run_button.click()
    app.processEvents()
    assert "Fill Source in Entrance beam" in window.status_label.text()
    assert "Load VM example" in window.status_label.text()
    assert window.form.provenance.hasFocus()
    assert window.setup_tabs.currentIndex() == 0
    assert not window.controller.busy
    assert not list(Path(window.output_edit.text()).glob("job_*"))
    window.example_button.click()
    assert window.form.request().beam_provenance.startswith("SYNTHETIC")


def test_real_snapshot_is_view_only_in_window_and_controller(window, tmp_path):
    directory = write_example(tmp_path / "real")
    window.load_example()
    window.snapshot_edit.setText(str(directory / "machine_snapshot.json"))
    window.run_task()
    assert "view-only" in window.status_label.text()
    assert not window.controller.busy
    with pytest.raises(ValueError, match="view-only"):
        window.controller.start(window.form.request(), tmp_path / "rejected", mode="replay",
                                snapshot_path=directory / "machine_snapshot.json")
    assert not (tmp_path / "rejected").exists()
    archive = window.show_archive(directory)
    assert archive["backend"] == "real"
    assert "view only" in window.result_banner.text()


def test_fitted_diagnostic_cannot_be_validation(window):
    window.load_example()
    window.form.fitted.setText("PRF06/sigx")
    window.run_task()
    assert "used to fit" in window.status_label.text()
    assert not window.controller.busy


def test_displayed_archive_identity_is_independent_of_draft(window, tmp_path):
    directory = write_example(tmp_path / 'saved', vm=True)
    archive = window.show_archive(directory)
    identity = window.archive_identity.text()
    assert archive['snapshot']['snapshot_id'] in identity
    assert window.load_result_inputs.isEnabled()
    window.mode.setCurrentIndex(window.mode.findData('run-model'))
    window.snapshot_edit.setText('different-draft.json')
    assert window.archive_identity.text() == identity
    window.load_result_inputs.click()
    assert window.mode.currentData() == 'replay'
    assert window.snapshot_edit.text() == archive['snapshot_path']
    assert window.archive_identity.text() == identity
    assert not window.controller.busy


def test_reference_and_diagnostics_come_from_model(window):
    window.load_example()
    assert [window.form.reference.itemText(i) for i in range(window.form.reference.count())] == ["QT02", "DMTC1", "PRF06"]
    assert [window.form.diagnostics.item(i, 1).text() for i in range(window.form.diagnostics.rowCount())] == ["PRF06/sigx", "PRF06/sigy"]
    window.form.reference.setCurrentText("PRF06")
    assert window.form.diagnostics.rowCount() == 2


def test_input_changes_do_not_start_task(window):
    window.load_example()
    window.mode.setCurrentIndex(1)
    assert window.run_button.text() == "Capture VM & predict"
    assert not window.controller.busy


def test_particle_controls_keep_legacy_replay_inputs(window, tmp_path):
    window.load_example()
    replay_path = window.snapshot_edit.text()
    request_file = tmp_path / "request.json"
    write_runtime_state(request_file, {
        "schema": PARTICLE_REQUEST_SCHEMA, "beam_source": "sdds", "beam_path": "input.bun",
        "parameter_source": "snapshot", "snapshot_path": "snapshot.json", "model_timeout_s": 18.5,
    })
    window.load_request_file(request_file)
    assert window.mode.currentData() == "run-model"
    assert window._current_request() == ParticleModelRequest(
        beam_source="sdds", beam_path=str(tmp_path / "input.bun"),
        parameter_source="snapshot", snapshot_path=str(tmp_path / "snapshot.json"), model_timeout_s=18.5,
    )
    assert not window.particle_path_row.isHidden()
    assert not window.particle_snapshot_row.isHidden()
    assert window.snapshot_edit.text() == replay_path
    assert window.run_button.isEnabled()
    assert not window.controller.busy


def test_coupled_request_uses_fresh_upstream_particles_and_saved_vm_inputs(window, tmp_path):
    request_path = tmp_path / "coupled.json"
    write_runtime_state(request_path, {
        "schema": PARTICLE_REQUEST_SCHEMA, "scope": "coupled", "parameter_source": "snapshot",
        "snapshot_path": "vm.json", "impact_benchmark_dir": "benchmark",
        "impact_library_dir": "lib", "model_timeout_s": 7300, "elegant_timeout_s": 210,
    })
    window.load_request_file(request_path)
    assert window.run_button.text() == "Run coupled model"
    assert "IMPACT-T → ELEGANT" in window.context_label.text()
    assert "0 mm nominal handoff" in window.particle_hint.text()
    assert not (window.impact_benchmark_row.isHidden() or window.impact_library_row.isHidden())
    assert not window.impact_variant.isHidden()
    assert window.impact_variant.currentData() == IMPACT_NOMINAL
    assert not window.particle_snapshot_row.isHidden()
    assert window.particle_path_row.isHidden() and window.particle_handoff_row.isHidden()
    assert window._current_request() == ParticleModelRequest(
        scope="coupled", parameter_source="snapshot", snapshot_path=str(tmp_path / "vm.json"),
        impact_benchmark_dir=str(tmp_path / "benchmark"), impact_library_dir=str(tmp_path / "lib"),
        model_timeout_s=7300, elegant_timeout_s=210,
    )
    window.impact_variant.setCurrentIndex(window.impact_variant.findData(IMPACT_L01B_PROBE))
    probe_request = window._current_request()
    assert probe_request.impact_variant == IMPACT_L01B_PROBE
    write_runtime_state(request_path, probe_request.as_metadata())
    window.impact_variant.setCurrentIndex(window.impact_variant.findData(IMPACT_NOMINAL))
    window.load_request_file(request_path)
    assert window._current_request() == probe_request
    currents = {"SS01": 4.8, "SS02": 5.3, "SM01": 42.8, "SL01-1": 49.7, "SL01-2": 50.8}
    write_runtime_state(request_path, {**probe_request.as_metadata(), "impact_variant": IMPACT_SOLENOIDS,
                                      "solenoid_currents_a": currents})
    window.load_request_file(request_path)
    assert not window.solenoid_row.isHidden()
    assert window._current_request().solenoid_currents_a == currents
    window.particle_scope.setCurrentIndex(window.particle_scope.findData("downstream"))
    assert window.impact_variant.isHidden()
    assert window.solenoid_row.isHidden()
    assert window._current_request().model_timeout_s == 120
    assert not window.controller.busy


def test_coupled_snapshot_actions_use_frozen_inputs_or_explicit_site_mapping(window, tmp_path, monkeypatch):
    from scripts.run_digital_shadow import main
    from half_linac.src.shared.digital_shadow.solenoid_map import COILS

    example = tmp_path / "example"
    monkeypatch.setattr("half_linac.src.apps.digital_shadow.main.site_field_mapping", lambda: {name: {} for name in COILS})
    assert main(["example", "--coupled", "--output-dir", str(example),
                 "--impact-benchmark-dir", str(tmp_path / "p0"), "--impact-library-dir", str(tmp_path / "lib")]) == 0
    window.show_archive(example)
    assert "SYNTHETIC" in window.result_title.text()
    window._use_archive_inputs()
    assert window.impact_variant.currentData() == IMPACT_SNAPSHOT
    assert window.gun_voltage_row.isHidden() and window.solenoid_row.isHidden()
    assert not window.coupled_actions.isHidden() and window.prepare_coupled.isEnabled()
    assert not window.capture_coupled.isEnabled() and "SS01" in window.capture_coupled.toolTip()
    calls = []
    monkeypatch.setattr(window.controller, "start_coupled_action", lambda output, **kw: calls.append(kw))
    window.prepare_coupled.click()
    request = ParticleModelRequest.from_file(example / "request.json")
    assert calls[-1]["request"] == window._current_request() == request
    mapping = {name: {"pv": f"TEST:{name}:B", "direction": "signed_z"} for name in COILS}
    monkeypatch.setattr("half_linac.src.apps.digital_shadow.main.site_field_mapping", lambda: mapping)
    window._particle_options_changed()
    assert window.capture_coupled.isEnabled()
    window.capture_coupled.click()
    assert len(calls) == 2 and calls[-1]["request"] is None
    assert calls[-1]["benchmark"] == request.impact_benchmark_dir and calls[-1]["library"] == request.impact_library_dir


def test_preinjector_import_keeps_its_paths_and_timeout_separate(window, tmp_path):
    request_path = tmp_path / "p0.json"
    write_runtime_state(request_path, {
        "schema": PARTICLE_REQUEST_SCHEMA, "scope": "preinjector",
        "impact_benchmark_dir": "final-benchmark", "impact_library_dir": "lib",
    })
    window.load_request_file(request_path)
    assert window.run_button.text() == "Run IMPACT-T"
    assert "IMPACT-T" in window.context_label.text()
    assert not window.impact_benchmark_row.isHidden() and not window.impact_library_row.isHidden()
    assert window.particle_path_row.isHidden() and window.particle_snapshot_row.isHidden()
    assert window._current_request() == ParticleModelRequest(
        scope="preinjector", impact_benchmark_dir=str(tmp_path / "final-benchmark"),
        impact_library_dir=str(tmp_path / "lib"), model_timeout_s=7200,
    )
    assert not window.gun_voltage_row.isHidden()
    window.gun_voltage.setText("0")
    assert window._current_request().as_metadata()["gun_voltage_kv"] == 0
    window.load_request_file(request_path)
    assert not window.gun_voltage.text() and window._current_request().gun_voltage_kv is None
    window.particle_scope.setCurrentIndex(window.particle_scope.findData("downstream"))
    assert window.gun_voltage_row.isHidden()
    assert window.run_button.text() == "Run particle model"
    assert "ELEGANT" in window.context_label.text()
    assert window.impact_benchmark_row.isHidden() and window.impact_library_row.isHidden()
    assert window._current_request() == ParticleModelRequest()


def test_gun_capture_returns_to_particle_form_and_freezes_readback(window, tmp_path, monkeypatch):
    from unittest.mock import Mock
    from half_linac.src.shared.digital_shadow.gun_voltage import GUN_CAPTURE, capture_gun_voltage
    from half_linac.src.shared.machine_state import save_snapshot, snapshot_to_dict

    window.mode.setCurrentIndex(window.mode.findData("run-model"))
    window.particle_scope.setCurrentIndex(window.particle_scope.findData("preinjector"))
    window.impact_benchmark.setText(str(tmp_path / "p0"))
    window.impact_library.setText(str(tmp_path / "lib"))
    start = Mock()
    monkeypatch.setattr(window.controller, "start_gun_capture", start)
    window.read_gun_button.click()
    start.assert_called_once_with(Path(window.output_edit.text()))
    pv = Mock(connected=True, count=1, units="kV")
    pv.get_with_metadata.return_value = {"value": -87.5, "severity": 0, "status": 0, "timestamp": 1700000000.0}
    snapshot = capture_gun_voltage(pv_factory=lambda _: pv, poll_function=lambda _: None)
    directory = Path(window.output_edit.text()) / "job_gun_test"
    run = directory / "gun_hv_test"
    run.mkdir(parents=True)
    save_snapshot(run / "machine_snapshot.json", snapshot)
    job = {"schema": "digital_shadow_gui_job_v1", "status": "complete", "mode": GUN_CAPTURE,
           "backend": "real", "run_dir": run.name}
    write_runtime_state(directory / "job.json", job)
    window._job_completed({**job, "job_dir": str(directory)})
    assert "Readback -87.5 kV" in window.result_banner.text()
    assert window._current_request().gun_voltage_snapshot == snapshot_to_dict(snapshot)
    archived_request = tmp_path / "request.json"
    write_runtime_state(archived_request, window._current_request().as_metadata())
    window.gun_voltage.setText("75")
    assert window._current_request().gun_voltage_kv == 75
    assert window._current_request().gun_voltage_snapshot is None
    window.load_request_file(archived_request)
    assert window._current_request().gun_voltage_snapshot == snapshot_to_dict(snapshot)
    assert window.gun_voltage.text() == "87.5"


def test_particle_archive_history_opens_predictions_and_loads_saved_inputs(window, tmp_path):
    directory = Path(window.output_edit.text()) / "shadow_particle"
    directory.mkdir(parents=True)
    beam = directory / "input.sdds"
    beam.write_text("offline fixture")
    write_runtime_state(directory / "request.json",
                        ParticleModelRequest(beam_source="sdds", beam_path=beam.name).as_metadata())
    write_runtime_state(directory / "manifest.json", {
        "schema": "digital_shadow_run_v1", "kind": "particle_model", "status": "complete", "input_hash": "fixture",
        "artifacts": {beam.name: file_digest(beam)},
    })
    write_runtime_state(directory / "result.json", {
        "kind": "particle_model", "input_hash": "fixture", "status": "complete", "comparisons": [],
        "predictions": [{"key": "PRF06/sigx", "predicted": 1.25, "unit": "mm", "status": "predicted"}],
    })
    window.refresh_history()
    window.history.setCurrentRow(0)
    assert window.results.item(0, 1).text() == "1.25"
    assert window.results.isColumnHidden(2) and window.results.isColumnHidden(3)
    assert window.use_inputs_button.isEnabled()
    window.use_inputs_button.click()
    assert window.mode.currentData() == "run-model"
    assert window._current_request().beam_path == str(beam)

    optical = write_example(tmp_path / "legacy", vm=True)
    window.show_archive(optical)
    assert not window.results.isColumnHidden(2) and not window.results.isColumnHidden(3)


def test_impact_handoff_survives_request_import_and_archive_replay(window):
    directory = write_example(Path(window.output_edit.text()) / "shadow_impact", vm=True)
    snapshot = directory / "machine_snapshot.json"
    snapshot_id = read_runtime_state(snapshot)["snapshot_id"]
    beam = directory / "entrance.json"
    handoff = directory / "impact-handoff.json"
    write_runtime_state(beam, {})
    write_runtime_state(handoff, {"extra_drift_m": 0})
    request_path = directory / "request.json"
    request = ParticleModelRequest(beam_source="archived", beam_path=beam.name, parameter_source="snapshot",
                                   snapshot_path=snapshot.name, handoff_path=handoff.name)
    write_runtime_state(request_path, request.as_metadata())
    expected = replace(request, beam_path=str(beam), snapshot_path=str(snapshot), handoff_path=str(handoff))

    window.load_request_file(request_path)
    assert not window.particle_handoff_row.isHidden()
    assert window._current_request() == expected
    window.particle_parameter_source.setCurrentIndex(window.particle_parameter_source.findData("design"))
    assert window.particle_handoff_row.isHidden()
    assert window._current_request().handoff_path is None

    write_runtime_state(directory / "manifest.json", {
        "schema": "digital_shadow_run_v1", "kind": "particle_model", "status": "complete",
        "input_hash": "fixture", "snapshot_id": snapshot_id, "impact_handoff": read_runtime_state(handoff),
        "artifacts": {path.name: file_digest(path) for path in (beam, handoff, snapshot, request_path)},
    })
    window.refresh_history()
    window.history.setCurrentRow(0)
    assert "0 mm nominal handoff" in window.result_banner.text()
    assert f"VM snapshot ID {snapshot_id}" in window.result_banner.text()
    assert window.use_inputs_button.isEnabled()
    window.use_inputs_button.click()
    assert window._current_request() == expected

    without_handoff = directory / "without-handoff.json"
    write_runtime_state(without_handoff, replace(request, handoff_path=None).as_metadata())
    window.load_request_file(without_handoff)
    assert window.particle_handoff.text() == ""
    assert window._current_request().handoff_path is None


def test_partial_comparison_leaves_residual_empty(window, tmp_path):
    directory = write_example(tmp_path / "example", vm=True)
    row = {"key": "PRF06/sigx", "predicted": 1.2, "measured": None, "residual": None,
           "unit": "mm", "status": "unavailable", "detail": "Diagnostic timestamp lies outside the capture age window"}
    write_runtime_state(directory / "manifest.json", {"schema": "digital_shadow_run_v1", "status": "partial", "input_hash": "fixture"})
    write_runtime_state(directory / "result.json", {"input_hash": "fixture", "status": "partial", "comparisons": [row]})
    window._open_saved(directory)
    assert window.tabs.currentIndex() == 0
    assert window.empty_result.isHidden() and not window.canvas.isHidden()
    assert window.results.item(0, 3).text() == ""
    assert "timestamp" in window.results.item(0, 6).text()
    assert "accuracy certificate" in window.result_banner.text()


def test_bad_archive_is_reported(window, tmp_path):
    bad = tmp_path / "bad"
    bad.mkdir()
    (bad / "manifest.json").write_text("{")
    window._open_saved(bad)
    assert window.current_archive is None
    assert "Error" in window.status_label.text()


def test_failed_job_without_snapshot_is_visible(window):
    root = Path(window.output_edit.text()) / "job_test"
    root.mkdir(parents=True)
    write_runtime_state(root / "job.json", {"schema": "digital_shadow_gui_job_v1", "status": "failed", "backend": "vm", "error": "VM is not Ready", "run_dir": None})
    window.refresh_history()
    assert window.history.count() == 1
    window.history.setCurrentRow(0)
    assert "VM is not Ready" in window.history_details.toPlainText()


@pytest.mark.parametrize("name,payload", [("job.json", []), ("manifest.json", []),
    ("manifest.json", {"schema": "digital_shadow_run_v1", "artifacts": []})])
def test_malformed_archive_objects_are_reported(window, tmp_path, name, payload):
    directory = tmp_path / "malformed"
    directory.mkdir()
    (directory / name).write_text(json.dumps(payload))
    window._open_saved(directory)
    assert "Error" in window.status_label.text()
    assert window.current_archive is None


def test_worker_refuses_real_before_cli_import(tmp_path):
    root = Path(__file__).resolve().parents[1]
    source = write_example(tmp_path / "real")
    job = tmp_path / "job"
    job.mkdir()
    completed = subprocess.run([sys.executable, "-B", str(root / "src/apps/digital_shadow/worker.py"), str(job),
        "replay", "--snapshot", str(source / "machine_snapshot.json")], capture_output=True, text=True, timeout=5)
    assert completed.returncode == 1 and "view-only" in completed.stderr
    assert not list(job.glob("shadow_*"))


def test_launcher_half_readonly_entry_and_environment(app, monkeypatch):
    root = Path(__file__).resolve().parents[1]
    monkeypatch.syspath_prepend(str(root / "src/apps/launcher"))
    monkeypatch.delitem(sys.modules, "gui", raising=False)
    monkeypatch.setenv("HALF_LINAC_MACHINE_ID", "half")
    monkeypatch.setenv("HALF_LINAC_CONTROL_BACKEND", "real")
    monkeypatch.setenv("HALF_MACHINE_ID", "half")
    monkeypatch.setenv("HALF_CONTROL_BACKEND", "real")
    monkeypatch.setattr("half_linac.src.shared.process_runtime.ManagedProcessGroup.install_signal_handlers", lambda self: None)
    spec = importlib.util.spec_from_file_location("shadow_test_launcher", root / "src/apps/launcher/main.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    window = module.myWindow()
    try:
        entry = module.APP_DEFINITIONS["digital_shadow"]
        assert entry["category"] == "simulation" and entry["access"] == "read"
        assert window.managed_buttons["digital_shadow"].isEnabled()
        calls = []
        monkeypatch.setattr(window.process_manager, "start_process", lambda **kwargs: calls.append(kwargs))
        window._launch_app("digital_shadow")
        assert calls[0]["cwd"] == str(root / "src/apps/digital_shadow")
        assert calls[0]["env"]["HALF_LINAC_CONTROL_BACKEND"] == "real"
        window._apply_runtime_selection("irfel", "vm")
        assert not window.managed_buttons["digital_shadow"].isEnabled()
    finally:
        window.close()
        app.processEvents()


def test_evolution_uses_displayed_archive_and_old_archives_stay_readable(window, app, tmp_path):
    from PyQt5.QtWidgets import QDialog
    from half_linac.src.shared.tracking.view import TrackingView
    directory = write_example(tmp_path / 'plots', vm=True)
    view = dict(schema='beam_tracking_result_v1', elements=[], stages=[dict(name='ELEGANT', status='complete')],
                curves={'Beam Size': dict(s=[0, 1], x=[1, 2], y=[2, 3], unit='mm')},
                screens={'0': dict(name='PRF04', s=1, image=[[1]], extent=[-1, 1, -1, 1],
                    projections={'X phase space': dict(image=[[2]], extent=[-1, 1, -2, 2],
                                                       axes=['x (mm)', 'x′ (mrad)'])})})
    view['screens']['0'].update(sx=1.5, sy=2.5, beam_profiles={
        'x': dict(status='fitted', sigma_mm=1.2, bin_edges_mm=[-2, -1, 0, 1, 2], counts=[2, 8, 8, 2],
                  fitted_counts=[2.1, 7.9, 7.9, 2.1], quality=dict(status='usable', usable=True, fit_residual=.01)),
        'y': dict(status='fit_failed', bin_edges_mm=[-2, 0, 2], counts=[0, 20], error='Too few bins'),
    })
    write_runtime_state(directory / 'tracking-view.json', view)
    manifest = dict(schema='digital_shadow_run_v1', status='prepared', artifacts={})
    manifest['artifacts']['tracking-view.json'] = file_digest(directory / 'tracking-view.json')
    write_runtime_state(directory / 'manifest.json', manifest)
    window.show_archive(directory)
    window.mode.setCurrentIndex(window.mode.findData('run-model'))
    assert window.evolution_button.isEnabled()
    window.evolution_button.click()
    app.processEvents()
    dialog = next(d for d in window.findChildren(QDialog) if d.findChildren(TrackingView))
    viewer = dialog.findChildren(TrackingView)[0]
    viewer.projection.setCurrentText('X phase space')
    assert viewer.screen_plot.ax.get_ylabel() == 'x′ (mrad)'
    assert len(viewer.curve_plot.ax.lines) == 2
    assert directory.name in dialog.windowTitle()
    viewer.projection.setCurrentText('X profile')
    assert viewer.screen_plot.ax.get_ylabel() == 'Particles / bin'
    assert viewer.screen_plot.ax.lines[0].get_label() == 'Gaussian fit'
    assert 'RMS (mm): X 1.5 · Y 2.5' in viewer.screen_metrics.text()
    assert 'Gaussian σ (mm): X 1.2 · Y unavailable' in viewer.screen_metrics.text()
    viewer.projection.setCurrentText('Y profile')
    assert 'Too few bins' in viewer.screen_plot.ax.get_title()
    assert not viewer.screen_plot.ax.lines
    dialog.close()
    window.show_archive(write_example(tmp_path / 'old', vm=True))
    assert not window.evolution_button.isEnabled()
