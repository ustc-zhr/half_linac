"""Offline BL01 wiring, units, commissioning gates and mode switching."""

from __future__ import annotations

import copy
import os
import sys
import unittest
from pathlib import Path
from unittest.mock import Mock, patch

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from half_linac.src.apps.energy_feedback.bpm_dispersion import (
    BpmDispersionProvider, FirFeedbackCoordinator, build_rf_hv_safety_checker,
    rf_hv_aggregate, safety_audit_fields,
)
from half_linac.src.apps.energy_feedback.models import PVReading
from half_linac.src.apps.energy_feedback.profile_runtime import (
    configure_session_calibration, feedback_modes, load_runtime_config, select_feedback_mode,
)
from half_linac.src.shared.machine_profile import (
    MachineProfileError, load_app_context, validate_energy_feedback_workflow,
    workflow_writes_allowed,
)


class FakeClient:
    def __init__(self, values):
        self.values = values

    def read_many(self, keys, *, fresh=False):
        return {key: self.values[key] for key in keys}


class HalfBl01Tests(unittest.TestCase):
    def setUp(self):
        self.base = load_app_context("energy_feedback", machine_id="half", control_backend="real")
        self.context = select_feedback_mode(self.base, "bl01")
        self.config = load_runtime_config(self.context)
        self.source = self.config["measurement_sources"]["bl01_bpm05"]

    def readings(self):
        return {
            key: PVReading(key, pv, 100.0, True, 100.0, monitor_received_at=100.0)
            for key, pv in self.config["pvs"].items()
        }

    def test_mode_binds_measurement_actuator_and_write_policy_together(self):
        self.assertEqual(tuple(feedback_modes(self.base)), ("default", "bl01"))
        self.assertTrue(workflow_writes_allowed(self.context, "energy_feedback"))
        self.assertTrue(self.config["write_enabled"])
        self.assertFalse(self.config["feedback_ready"])
        self.assertIn("Calibration pending", self.config["feedback_block_reason"])
        actuator = self.config["control_groups"][0].actuators[0]
        self.assertEqual(actuator.unit, "V")
        self.assertEqual(self.config["pvs"][actuator.setpoint_key], "IN:PP:KLY01:setVoltageHVDC:ao")
        self.assertFalse(any("LLRF18" in pv or "LLRF19" in pv for pv in self.config["pvs"].values()))
        self.assertEqual(self.config["runtime"]["sample_period_s"], 1.0)
        self.assertEqual(self.config["controller"]["control_period_s"], 10.0)
        self.assertEqual(self.config["controller"]["ki"], 0.01)
        self.assertEqual(self.config["controller"]["kp"], 0.0)
        self.assertEqual(self.config["pvs"][self.source["fct_key"]], "IN:BD:ICT1:C")
        self.assertEqual(self.config["logging"]["file_prefix"], "half_bl01_energy_feedback")
        original = load_runtime_config(select_feedback_mode(self.base, "default"))
        self.assertTrue(original["write_enabled"])
        self.assertEqual(original["measurement_source_id"], "energy_spectrum")
        self.assertEqual(len(original["control_groups"][0].actuators), 2)
        self.assertIn("feedback_modes", self.base.profile.workflows["energy_feedback"])

    def test_bpm05_uses_mm_and_auxiliary_bpms_do_not_change_q(self):
        values = self.readings()
        for bpm, value in (("BPM03", 8000.0), ("BPM04", -2000.0), ("BPM05", 1250.0)):
            key = self.source["bpm_keys"][bpm]["x"]
            values[key] = PVReading(key, key, value, True, 100.0, monitor_received_at=100.0)
        provider = BpmDispersionProvider(FakeClient(values), self.source)
        sample = provider.sample(100.0)
        self.assertTrue(sample.quality.valid)
        self.assertAlmostEqual(sample.control_value, 1.25)
        self.assertAlmostEqual(sample.diagnostics["bpm.BPM03.x"], 8.0)
        self.assertAlmostEqual(sample.diagnostics["bpm.BPM04.x"], -2.0)
        values["bpm.BPM03.x"] = PVReading("bpm.BPM03.x", "pv", -9000, True, 101.0, monitor_received_at=101.0)
        self.assertAlmostEqual(provider.sample(101.0).control_value, 1.25)

    def test_native_voltage_converts_only_at_kv_safety_boundary(self):
        source = copy.deepcopy(self.source)
        source["rf_safety"]["safety"]["hv_readback_tolerance_kv"] = 0.0002
        values = {key: 0.0 for key in source["guard_keys"].values()}
        values[source["guard_keys"]["hv_setpoint"]] = 800.0
        values[source["guard_keys"]["hv_readback"]] = 800.1
        aggregate = rf_hv_aggregate(values, source)
        self.assertAlmostEqual(aggregate["hv_readback"], 0.8001)
        checker = build_rf_hv_safety_checker(source, aggregate)
        self.assertTrue(checker.check_aggregate(aggregate).ok)
        aggregate["hv_readback"] = 0.8003
        self.assertFalse(checker.check_aggregate(aggregate).ok)

    def test_pending_audit_and_control_window_do_not_need_fake_calibration(self):
        values = {key: 1.0 for key in self.source["closed_loop_keys"]}
        diagnostics, _, _, issue = safety_audit_fields(self.source, values, "", None)
        self.assertEqual(diagnostics["safety.fct_minimum"], 0.35)
        self.assertIn("Calibration pending", issue)
        coordinator = FirFeedbackCoordinator(self.source, window_samples=1, ki=0.01, period_s=10)
        sample = BpmDispersionProvider(FakeClient(self.readings()), self.source).sample(100)
        self.assertIsNotNone(coordinator.accept(sample))
        coordinator.capture_latest()
        source = copy.deepcopy(self.source)
        source["calibration"]["response_q_mm_per_unit"] = -0.2
        coordinator = FirFeedbackCoordinator(source, window_samples=1, ki=0.01, period_s=10)
        coordinator.accept(sample)
        coordinator.capture_latest()
        from dataclasses import replace
        shifted = replace(sample, observable=replace(sample.observable, error=0.4))
        self.assertAlmostEqual(coordinator.proposal(shifted).knob_delta, 0.2)

    def test_pending_manual_writes_require_readback_tolerance(self):
        workflow = copy.deepcopy(self.context.profile.workflows["energy_feedback"])
        workflow["write_control"]["real"] = "allowed"
        workflow["real_status"] = "commissioning"
        validate_energy_feedback_workflow(self.context.profile, workflow)
        workflow["control_groups"][0]["actuators"][0]["verify_tolerance"] = 0
        with self.assertRaises(MachineProfileError):
            validate_energy_feedback_workflow(self.context.profile, workflow)
        with self.assertRaises(MachineProfileError):
            select_feedback_mode(self.base, "missing")
        # The root validator must also reject an invalid inactive mode.
        root = copy.deepcopy(self.base.profile.workflows["energy_feedback"])
        root["feedback_modes"]["bl01"]["measurement"]["geometry"]["dispersive_bpm"] = "BPM99"
        with self.assertRaises(MachineProfileError):
            validate_energy_feedback_workflow(self.base.profile, root)

    def test_manual_voltage_write_works_before_loop_calibration(self):
        from half_linac.src.apps.energy_feedback.writer import apply_manual_targets
        group = self.config["control_groups"][0]
        actuator = group.actuators[0]

        class Client:
            value = 800.0
            writes = []
            readbacks = [800.9, 800.4, 800.9, 800.9]
            samples_read = []

            def write(self, key, value, **kwargs):
                self.value = value
                self.writes.append((key, value))
                return True

            def read_many(self, keys, **kwargs):
                value = self.readbacks.pop(0) if self.readbacks else self.value
                self.samples_read.append(value)
                return {key: PVReading(key, key, value, True, 100) for key in keys}

        client = Client()
        readings = {actuator.id: PVReading(actuator.readback_key, "test", 800, True, 100)}
        result = apply_manual_targets(client, group, readings, {actuator.id: 801}, timeout_s=1, poll_interval_s=0.01)
        self.assertEqual(result.state, "APPLIED")
        self.assertTrue(result.write_verified)
        self.assertEqual(client.writes, [(actuator.setpoint_key, 801)])
        self.assertEqual(client.samples_read, [800.9, 800.4, 800.9, 800.9])
        result = apply_manual_targets(client, group, readings, {actuator.id: 1051}, timeout_s=1, poll_interval_s=0.01)
        self.assertEqual(result.state, "HOLD")
        self.assertEqual(len(client.writes), 1)
        self.assertFalse(self.config["feedback_ready"])

    def test_closed_loop_accumulates_to_one_volt_and_checks_session_limit(self):
        from types import SimpleNamespace
        from half_linac.src.apps.energy_feedback import main

        context, config = configure_session_calibration(self.context, self.config["workflow"], {
            "response_q_mm_per_unit": -0.02,
            "fct_min": 0.35,
            "q_action_range_mm": 0.5,
            "deadband": 0.08,
            "max_knob_step": 1.0,
            "max_session_delta": 1.0,
            "phase_limit_deg": 0.5,
            "hv_readback_tolerance": 0.12,
        })
        config["runtime"]["sample_period_s"] = 0.001
        source = config["measurement_sources"]["bl01_bpm05"]
        actuator = config["control_groups"][0].actuators[0]
        worker = main.AcquisitionThread(context, config)
        setpoint_keys = {source["guard_keys"]["hv_setpoint"], actuator.setpoint_key}
        readback_keys = {source["guard_keys"]["hv_readback"], actuator.readback_key}

        class Client:
            sample = 0
            voltage = 800.0
            writes = []

            def read_many(self, keys, *, fresh=False):
                values = {
                    **dict.fromkeys(setpoint_keys, self.voltage),
                    **dict.fromkeys(readback_keys, self.voltage - 0.1),
                    source["q_keys"][2]: (1000.0, 1120.0, 1120.0, 1400.0)[self.sample - 1],
                    source["fct_key"]: 0.4,
                }
                return {
                    k: PVReading(k, k, values.get(k, 0.0), True, self.sample, monitor_received_at=self.sample)
                    for k in keys
                }

            def write(self, key, value, **kwargs):
                self.voltage = value
                self.writes.append((self.sample, key, value))
                return True

        client = Client()
        provider = BpmDispersionProvider(client, source)
        decisions = []
        failures = []

        def next_sample():
            client.sample += 1
            return provider.sample()

        def collect(_measurement, decision, *_):
            decisions.append(decision)
            if len(decisions) == 4:
                worker.stop()

        worker.reference_captured.connect(lambda ref, _: worker.set_feedback_enabled(ref is not None))
        worker.sample_ready.connect(collect)
        worker.startup_failed.connect(failures.append)
        worker.request_capture_reference()
        timing = SimpleNamespace(window_samples=1, effective_control_period_s=10.0, sample_period_s=0.001)
        with (
            patch.object(main, "EpicsPVClient", return_value=client),
            patch.object(main, "build_measurement_provider", return_value=SimpleNamespace(sample=next_sample)),
            patch.object(main, "derive_control_timing", return_value=timing),
            patch.object(main.EnergyControlLock, "for_machine", return_value=Mock()),
        ):
            worker.run()

        self.assertEqual(failures, [])
        self.assertEqual(client.writes, [(3, actuator.setpoint_key, 801.0)])
        self.assertEqual(decisions[1].reason, "Accumulating to one command increment")
        self.assertAlmostEqual(decisions[1].control_parameters["quantization_residual"], 0.6)
        self.assertTrue(decisions[2].write_verified)
        self.assertAlmostEqual(decisions[2].control_parameters["quantization_residual"], 0.0)
        self.assertEqual(decisions[3].state, "HOLD")
        self.assertIn("session limit", decisions[3].reason)

    def test_completed_calibration_keeps_native_v_response_and_limits(self):
        from dataclasses import replace
        workflow = copy.deepcopy(self.context.profile.workflows["energy_feedback"])
        workflow["measurement"]["calibration"].update(
            ready=True, version="synthetic-test-only", response_q_mm_per_unit=-0.2,
            fct_min=1.0, q_action_range_mm=0.5,
        )
        actuator = workflow["control_groups"][0]["actuators"][0]
        actuator.update(max_step=1.0, max_session_delta=5.0, verify_tolerance=0.2, command_resolution=0.01)
        workflow["safety"]["phase_limit_deg"] = 3.0
        workflow["safety"]["limits"]["hv_readback_tolerance"] = 0.2
        workflow["real_status"] = "commissioning"
        workflow["write_control"]["real"] = "allowed"
        profile = replace(self.context.profile, workflows={"energy_feedback": workflow})
        config = load_runtime_config(replace(self.context, profile=profile))
        self.assertTrue(config["write_enabled"])
        self.assertTrue(config["feedback_ready"])
        group = config["control_groups"][0]
        self.assertEqual(group.response_mev_per_knob_unit, -0.2)
        self.assertEqual(group.max_knob_step, 1.0)
        self.assertEqual(group.actuators[0].verify_tolerance, 0.2)
        self.assertEqual(config["measurement_sources"]["bl01_bpm05"]["rf_safety"]["safety"]["hv_readback_tolerance_kv"], 0.0002)
        workflow["measurement"]["calibration"]["response_q_mm_per_kv"] = workflow["measurement"]["calibration"].pop("response_q_mm_per_unit")
        with self.assertRaisesRegex(MachineProfileError, "native actuator units"):
            validate_energy_feedback_workflow(profile, workflow)

    def test_pending_worker_records_without_automatic_writes(self):
        from half_linac.src.apps.energy_feedback import main
        config = copy.deepcopy(self.config)
        config["runtime"]["sample_period_s"] = 0.001
        config["controller"]["control_period_s"] = 0.01
        worker = main.AcquisitionThread(self.context, config)
        client = FakeClient(self.readings())
        provider = BpmDispersionProvider(client, self.source)
        samples, failures = [], []
        worker.sample_ready.connect(lambda *args: samples.append(args))
        worker.startup_failed.connect(failures.append)
        count = 0
        original_sample = provider.sample

        def sample():
            nonlocal count
            from dataclasses import replace
            count += 1
            for key in self.source["bpm_signal_keys"]:
                client.values[key] = replace(client.values[key], monitor_received_at=100.0 + count)
            if count == 10:
                worker.stop()
            return original_sample(100.0 + count)

        with (
            patch.object(main, "EpicsPVClient", return_value=client) as constructor,
            patch.object(main, "build_measurement_provider", return_value=provider),
            patch.object(provider, "sample", side_effect=sample),
        ):
            worker.run()
        self.assertEqual(failures, [])
        self.assertEqual(len(samples), 10)
        actuator = config["control_groups"][0].actuators[0]
        self.assertEqual(constructor.call_args.kwargs["writable_keys"], (actuator.setpoint_key,))
        final = samples[-1][0]
        self.assertAlmostEqual(final.control_value, 0.1)
        self.assertIn("record.bpm03_sum", final.diagnostics)
        self.assertIn("guard.hv_readback", final.diagnostics)
        self.assertEqual(final.diagnostics["safety.fct_minimum"], 0.35)


@unittest.skipUnless(os.environ.get("QT_QPA_PLATFORM") == "offscreen", "offscreen GUI only")
class HalfBl01GuiTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        from PyQt5.QtWidgets import QApplication
        cls.app = QApplication.instance() or QApplication([])

    def test_session_calibration_unlocks_feedback_with_valid_inputs_and_reference(self):
        from types import SimpleNamespace
        from PyQt5.QtTest import QTest
        from half_linac.src.apps.energy_feedback.bpm_dispersion import FirSessionReference
        from half_linac.src.apps.energy_feedback.main import EnergyFeedbackWindow

        context = load_app_context("energy_feedback", machine_id="half", control_backend="real")
        with patch.object(EnergyFeedbackWindow, "start_acquisition") as start_acquisition:
            window = EnergyFeedbackWindow(context)
            self.app.processEvents()
            start_acquisition.assert_not_called()
        try:
            self.assertEqual(window.feedback_mode_combo.currentData(), "bl01")
            window.feedback_settings_button.click()
            self.assertEqual(window.step_limit_spin.value(), 1.0)
            self.assertEqual(window.action_window_spin.value(), 3.0)
            self.assertEqual(window.session_limit_spin.value(), 3.0)
            response = window.session_calibration_fields["response_q_mm_per_unit"]
            self.assertTrue(response.isEnabled())
            self.assertEqual(response.text(), "")
            for key, value in {
                "deadband": "0.08",
                "fct_min": "0.35",
                "phase_limit_deg": "0.5",
                "hv_readback_tolerance": "0.12",
            }.items():
                self.assertEqual(window.session_calibration_fields[key].text(), value)
            window.session_calibration_apply.click()
            self.assertFalse(window.config["feedback_ready"])
            self.assertTrue(window.feedback_settings_dialog.isVisible())
            QTest.keyClicks(response, "-0.2")
            self.assertEqual(response.text(), "-0.2")

            window.step_limit_spin.setValue(2.0)
            window.action_window_spin.setValue(0.2)
            window.session_limit_spin.setValue(1.0)
            window.session_calibration_apply.click()
            self.assertFalse(window.config["feedback_ready"])
            self.assertIn("at least one step", window.session_calibration_note.text())

            window.session_limit_spin.setValue(2.0)
            window.session_calibration_apply.click()
            self.assertTrue(window.config["feedback_ready"])
            self.assertFalse(window.feedback_settings_dialog.isVisible())
            self.assertFalse(window.feedback_start_button.isEnabled())

            source = window.config["measurement_sources"]["bl01_bpm05"]
            actuator = window.config["control_groups"][0].actuators[0]
            self.assertEqual(source["calibration"]["response_q_mm_per_unit"], -0.2)
            self.assertEqual(source["rf_safety"]["safety"]["hv_readback_tolerance_kv"], 0.00012)
            self.assertEqual(actuator.max_session_delta, 2.0)
            self.assertFalse(context.profile.workflows["energy_feedback"]["feedback_modes"]["bl01"]["measurement"]["calibration"]["ready"])

            readings = {key: PVReading(key, key, 1, True, 100, monitor_received_at=100) for key in source["signal_keys"]}
            q = BpmDispersionProvider(FakeClient(readings), source).sample(100)
            window.worker = SimpleNamespace(isRunning=lambda: True)
            window._latest_measurement = q
            window._latest_readbacks = {actuator.id: PVReading("rb", "test", 800, True, 100)}
            window._latest_setpoints = {actuator.id: PVReading("sp", "test", 800, True, 100)}
            window._on_reference_captured(FirSessionReference(q.control_value, 1), "Captured")
            self.assertTrue(window.feedback_start_button.isEnabled())
        finally:
            window.worker = None
            self.app.processEvents()
            window.close()

    def test_switch_resets_targets_and_uses_bl01_units_without_starting_io(self):
        from half_linac.src.apps.energy_feedback.main import EnergyFeedbackWindow
        context = load_app_context("energy_feedback", machine_id="half", control_backend="real")
        with patch("half_linac.src.apps.energy_feedback.main.EpicsPVClient") as client:
            window = EnergyFeedbackWindow(context, auto_start=False)
            try:
                for mode in ("default", "bl01"):
                    window.feedback_mode_combo.setCurrentIndex(window.feedback_mode_combo.findData(mode))
                    self.app.processEvents()
                    self.assertEqual(window._mode_id, mode)
                    self.assertIsNone(window.worker)
                    self.assertFalse(window._target_initialized)
                self.assertEqual(window.observable_unit, "mm")
                self.assertEqual(window.step_limit_spin.suffix(), " V")
                self.assertFalse(window.feedback_start_button.isEnabled())
                self.assertFalse(window.restore_initial_button.isEnabled())
                self.assertFalse(window.capture_target_button.isEnabled())
                self.assertIn("Calibration pending", window.source_detail_value.text())
                self.assertEqual(window.plot_view_combo.currentText(), "Full Detail")
                source = window.config["measurement_sources"]["bl01_bpm05"]
                values = {
                    key: PVReading(key, key, 1250, True, 100, monitor_received_at=100)
                    for key in source["signal_keys"]
                }
                from half_linac.src.apps.energy_feedback.models import FeedbackDecision
                sample = BpmDispersionProvider(FakeClient(values), source).sample(100)
                window._on_sample(sample, FeedbackDecision("HOLD", "Calibration pending", None), {})
                window._draw_plot()
                self.assertEqual([line.get_label() for line in window.bpm_axis.lines], ["BPM03", "BPM04", "BPM05"])
                self.assertEqual(list(window._history["bpm.BPM05.x"]), [1.25])
                self.assertIn("Calibration pending", window.source_detail_value.text())
                from types import SimpleNamespace
                actuator = window.config["control_groups"][0].actuators[0]
                window.worker = SimpleNamespace(isRunning=lambda: True)
                window._latest_readbacks = {actuator.id: PVReading("rb", "test", 800, True, 100)}
                window._latest_setpoints = {actuator.id: PVReading("sp", "test", 800, True, 100)}
                window._refresh_write_control_state()
                self.assertTrue(window._phase_controls[actuator.id][2].isEnabled())
                self.assertFalse(window.feedback_start_button.isEnabled())
                window.worker = None
                window.feedback_settings_button.click()
                for spin, default, value in (
                    (window.step_limit_spin, 1.0, 2.0),
                    (window.action_window_spin, 3.0, 0.2),
                    (window.session_limit_spin, 3.0, 2.0),
                ):
                    self.assertEqual(spin.value(), default)
                    spin.setValue(value)
                window.feedback_settings_apply_button.click()
                params = window._operator_parameters()
                self.assertAlmostEqual(params["max_knob_step"], 2.0)
                self.assertAlmostEqual(params["action_window_mev"], 0.2)
                self.assertAlmostEqual(params["max_session_delta"], 2.0)
                self.assertFalse(window.feedback_start_button.isEnabled())
                client.assert_not_called()
            finally:
                window.worker = None
                self.app.processEvents()
                window.close()

    def test_mode_switch_is_rejected_while_acquiring(self):
        from half_linac.src.apps.energy_feedback.main import EnergyFeedbackWindow
        context = load_app_context("energy_feedback", machine_id="half", control_backend="real")
        window = EnergyFeedbackWindow(context, auto_start=False)
        try:
            window.worker = object()
            window.feedback_mode_combo.setCurrentIndex(window.feedback_mode_combo.findData("default"))
            self.assertEqual(window._mode_id, "bl01")
            self.assertEqual(window.feedback_mode_combo.currentData(), "bl01")
        finally:
            window.worker = None
            self.app.processEvents()
            window.close()

    def test_late_old_worker_events_do_not_contaminate_new_mode(self):
        from half_linac.src.apps.energy_feedback.main import AcquisitionThread, EnergyFeedbackWindow
        from half_linac.src.apps.energy_feedback.bpm_dispersion import FirSessionReference
        context = load_app_context("energy_feedback", machine_id="half", control_backend="real")
        window = EnergyFeedbackWindow(context, auto_start=False)
        window.feedback_mode_combo.setCurrentIndex(window.feedback_mode_combo.findData("default"))
        old_worker = AcquisitionThread(window.context, window.config)
        old_worker.reference_captured.connect(window._on_reference_captured)
        old_worker.feedback_state.connect(window._on_feedback_state)
        try:
            window.feedback_mode_combo.setCurrentIndex(window.feedback_mode_combo.findData("bl01"))
            old_worker.reference_captured.emit(FirSessionReference(2300, 1), "old reference")
            old_worker.feedback_state.emit(True, "old feedback enabled")
            self.assertFalse(window._target_initialized)
            self.assertFalse(window._feedback_active)
            self.assertEqual(window.target_energy_spin.value(), 0.0)
        finally:
            self.app.processEvents()
            window.close()


if __name__ == "__main__":
    unittest.main()
