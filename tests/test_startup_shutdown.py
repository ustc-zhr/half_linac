from dataclasses import replace
import time
import unittest
from unittest.mock import Mock, patch
from uuid import uuid4

from repo_bootstrap import ensure_repo_import_path

ensure_repo_import_path(__file__)

from half_linac.src.apps.magnet_cycle.model import Parameters, ZeroParameters
from half_linac.src.apps.magnet_cycle.runner import Stopped
from half_linac.src.apps.startup_shutdown.profile_runtime import (
    APP_NAME, SHUTDOWN, STARTUP, CycleGroup, load_runtime,
)
from half_linac.src.apps.startup_shutdown.workflow import RunControl, SimulatedMachineIO, Workflow, sample_fct
from half_linac.src.shared.machine_profile import MachineProfileError
from half_linac.src.shared.machine_profile.control_lock import ControlLockError, MachineControlLock


class WorkflowTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.runtime = load_runtime("half", "vm")

    def setUp(self):
        self.io = SimulatedMachineIO(self.runtime)
        self.control = RunControl()
        self.events = []

    def run_workflow(self, plan, update=None):
        def confirm(kind, key, payload):
            if kind == "confirm":
                self.assertFalse(self.control.confirm("wrong_step"))
                self.assertTrue(self.control.confirm(key))
                self.assertFalse(self.control.confirm(key))

        Workflow(self.runtime, plan, self.io, self.control, update or confirm, self.events.append).run()

    def test_full_startup_then_shutdown(self):
        startup = self.runtime.plan(STARTUP)
        demo = startup.cycle_groups[0].magnets[0]
        startup = replace(startup, cycle_groups=(
            CycleGroup((demo,), Parameters(1, 50, 0.02, 0.05, 0.02, 2, 0.02)),
        ))
        other_magnet = self.runtime.magnets[1]
        self.io.values[other_magnet.set_pv] = 0.4
        self.io.readbacks[other_magnet.set_pv] = 0.4
        self.run_workflow(startup)
        steps = [event["step"] for event in self.events if event["event"] == "step_completed"]
        self.assertEqual(steps, ["hv_on", "valve_open", "cycle", "timing_on"])
        self.assertEqual(self.io.values[demo.set_pv], 0)
        self.assertEqual(self.io.values[other_magnet.set_pv], 0.4)
        self.assertEqual(self.io.signals[self.runtime.timing], 1)

        self.events.clear()
        self.control = RunControl()
        shutdown = replace(
            self.runtime.plan(SHUTDOWN), zero=ZeroParameters(0.05, 0.02, 2, 0.02),
        )
        self.run_workflow(shutdown)
        steps = [event["step"] for event in self.events if event["event"] == "step_completed"]
        self.assertEqual(steps, ["timing_off", "hv_off", "zero", "valve_close"])
        self.assertTrue(all(value == 0 for value in self.io.values.values()))
        self.assertEqual(self.io.signals[self.runtime.timing], 0)
        self.assertEqual(self.io.signals[self.runtime.voltage_set], 50)
        allowed = {self.runtime.timing, *(switch.command for switch in shutdown.switches)}
        writes = {e["pv"] for e in self.events if e["event"] == "command_acknowledged"}
        self.assertEqual(writes, allowed)
        gates = [e["gate"] for e in self.events if e["event"] == "operator_confirmed"]
        self.assertEqual(gates, ["valve_close"])

    def test_startup_stops_on_partial_hv_readback(self):
        plan = replace(self.runtime.plan(STARTUP), hv_timeout=0.02)
        stalled = plan.switches[1]
        original = self.io.put

        def put(name, value):
            original(name, value)
            if name == stalled.command:
                self.io.signals[stalled.readback] = 0

        with patch.object(self.io, "put", side_effect=put) as puts:
            with self.assertRaisesRegex(TimeoutError, stalled.name):
                self.run_workflow(plan)
        self.assertTrue(all(call.args[0] != self.runtime.timing for call in puts.call_args_list))
        self.assertEqual(puts.call_count, 2)
        self.assertFalse(any(e["event"] == "confirmation_requested" for e in self.events))

    def test_fct_is_observation_only_and_does_not_gate_shutdown(self):
        plan = self.runtime.plan(SHUTDOWN)
        original = self.io.sample

        def sample(name):
            value = original(name)
            return replace(value, timestamp=time.time() - 100) if name == self.runtime.fct else value

        with patch.object(self.io, "sample", side_effect=sample):
            self.assertIn("stale", sample_fct(self.io, self.runtime.fct)["error"])
            self.run_workflow(plan)
        gates = [e["gate"] for e in self.events if e["event"] == "confirmation_requested"]
        self.assertEqual(gates, ["valve_close"])
        self.io.signals[self.runtime.fct] = 123
        self.assertEqual(sample_fct(self.io, self.runtime.fct)["value"], 123)
        with patch.object(self.io, "sample", side_effect=RuntimeError("Disconnected")):
            self.assertEqual(sample_fct(self.io, self.runtime.fct), {"error": "Disconnected"})

    def test_cancel_at_valve_prevents_cycle_and_timing_writes(self):
        def cancel(kind, key, payload):
            if kind == "confirm" and key == "valve_open":
                self.control.cancel()

        with self.assertRaises(Stopped):
            self.run_workflow(self.runtime.plan(STARTUP), cancel)
        self.assertFalse(any(e.get("step") in ("cycle", "timing_on") for e in self.events))
        self.assertEqual(self.io.signals[self.runtime.gun_hv.readback], 1)

    def test_startup_rechecks_hv_after_the_timing_confirmation(self):
        plan = self.runtime.plan(STARTUP)
        group = plan.cycle_groups[0]
        fast = Parameters(1, 50, 0.02, 0.05, 0.02, 2, 0.02)
        plan = replace(plan, cycle_groups=(replace(group, parameters=fast),))

        def confirm(kind, key, payload):
            if kind == "confirm":
                if key == "timing_on":
                    self.io.signals[self.runtime.gun_hv.readback] = 0
                self.control.confirm(key)

        with self.assertRaisesRegex(RuntimeError, "Electron gun: HV readback"):
            self.run_workflow(plan, confirm)
        self.assertEqual(self.io.signals[self.runtime.timing], 0)

    def test_zero_tracking_failure_keeps_valve_pending(self):
        plan = replace(
            self.runtime.plan(SHUTDOWN), zero=ZeroParameters(0.01, 0.01, 0.04, 0.02),
        )
        magnet = self.runtime.magnets[0]
        self.io.values[magnet.set_pv] = 0.5
        self.io.readbacks[magnet.set_pv] = 0.5
        original = self.io.read

        def read(target):
            if target == magnet:
                return self.io.values[magnet.set_pv], 0.5
            return original(target)

        with patch.object(self.io, "read", side_effect=read):
            with self.assertRaisesRegex(RuntimeError, "Zero readback timed out"):
                self.run_workflow(plan)
        self.assertFalse(any(e.get("step") == "valve_close" for e in self.events))

    def test_zero_checks_all_write_permissions_before_writing(self):
        first, last = self.runtime.magnets[0], self.runtime.magnets[-1]
        self.io.values[first.set_pv] = 0.5
        self.io.readbacks[first.set_pv] = 0.5
        original = self.io.check_write

        def check_write(name):
            if name == last.set_pv:
                raise RuntimeError("Write access denied.")
            original(name)

        with patch.object(self.io, "check_write", side_effect=check_write), patch.object(self.io, "write") as write:
            with self.assertRaisesRegex(RuntimeError, last.name):
                self.run_workflow(self.runtime.plan(SHUTDOWN))
        write.assert_not_called()
        self.assertEqual(self.io.values[first.set_pv], 0.5)

    def test_zero_writes_once_per_supply_before_waiting_for_readbacks(self):
        first = self.runtime.magnets[0]
        alias = replace(first, name="Shared supply alias")
        self.runtime = replace(self.runtime, magnets=(*self.runtime.magnets, alias))
        supplies = {m.set_pv for m in self.runtime.magnets}
        for magnet in self.runtime.magnets:
            self.io.values[magnet.set_pv] = min(magnet.high, 0.5)
            # Zeroing must also work while hardware is still approaching a prior target.
            self.io.readbacks[magnet.set_pv] = 0
        writes = []
        original_write, original_read = self.io.write, self.io.read

        def write(magnet, value):
            writes.append((magnet.set_pv, value))
            original_write(magnet, value)

        def read(magnet):
            if writes:
                self.assertEqual(len(writes), len(supplies))
            return original_read(magnet)

        with patch.object(self.io, "write", side_effect=write), patch.object(self.io, "read", side_effect=read):
            self.run_workflow(self.runtime.plan(SHUTDOWN))
        self.assertCountEqual(writes, [(pv, 0) for pv in supplies])

    def test_cancel_after_first_zero_stops_remaining_writes(self):
        original = self.io.write

        def write(magnet, value):
            original(magnet, value)
            self.control.cancel()

        with patch.object(self.io, "write", side_effect=write) as writes:
            with self.assertRaises(Stopped):
                self.run_workflow(self.runtime.plan(SHUTDOWN))
        self.assertEqual(writes.call_count, 1)
        self.assertEqual(writes.call_args.args[1], 0)
        self.assertFalse(any(e.get("step") == "valve_close" for e in self.events))

    def test_zero_write_failure_names_supply_and_prevents_valve_step(self):
        first = self.runtime.magnets[0]
        with patch.object(self.io, "write", side_effect=RuntimeError("Write failed")) as writes:
            with self.assertRaisesRegex(RuntimeError, first.name + ": Write failed"):
                self.run_workflow(self.runtime.plan(SHUTDOWN))
        self.assertEqual(writes.call_count, 1)
        self.assertFalse(any(e.get("step") == "valve_close" for e in self.events))

    def test_zero_detects_setpoint_changed_by_another_client(self):
        first = self.runtime.magnets[0]
        original = self.io.write

        def write(magnet, value):
            original(magnet, value)
            if magnet == first:
                self.io.values[magnet.set_pv] = 0.1

        with patch.object(self.io, "write", side_effect=write):
            with self.assertRaisesRegex(RuntimeError, first.name + ": Setpoint changed"):
                self.run_workflow(self.runtime.plan(SHUTDOWN))
        self.assertFalse(any(e.get("step") == "valve_close" for e in self.events))

    def test_only_half_real_shutdown_is_enabled(self):
        runtime = load_runtime("half", "real")
        with self.assertRaisesRegex(MachineProfileError, "disabled pending commissioning"):
            runtime.plan(STARTUP)
        plan = runtime.plan(SHUTDOWN)
        self.assertEqual(plan.hv_timeout, 120)
        self.assertEqual(plan.zero, ZeroParameters(0.08, 1, 30))
        self.assertEqual(plan.timing_on, "Enabled")
        self.assertEqual((plan.switches[-1].on_command, plan.switches[-1].on_readback), ("on", "on"))
        with self.assertRaises(MachineProfileError):
            load_runtime("irfel", "real")
        self.assertEqual(runtime.timing, "IN:TM:EGun:enable:bo")
        self.assertEqual(runtime.gun_hv.readback, "HALF:EG:HV:SW:bi")
        self.assertEqual(len(runtime.modulator_enables), 20)
        for switch in runtime.modulator_enables:
            self.assertEqual(switch.command, f"IN:PP:{switch.name}:switchM:bo")
            self.assertEqual(switch.readback, f"IN:PP:{switch.name}:stateM:bi")
        self.assertTrue(runtime.magnets)
        self.assertTrue(all(m.low <= 0 <= m.high for m in runtime.magnets))

    def test_shutdown_requires_complete_settings_and_write_control(self):
        runtime = load_runtime("half", "real")
        profile = runtime.context.profile
        settings = dict(profile.workflows[APP_NAME])
        settings["real"] = {
            **settings["real"],
            "zero": {**settings["real"]["zero"], "stable": None},
        }
        profile = replace(profile, workflows={**profile.workflows, APP_NAME: settings})
        runtime = replace(runtime, context=replace(runtime.context, profile=profile))
        with self.assertRaisesRegex(MachineProfileError, "stable must be a finite number"):
            runtime.plan(SHUTDOWN)
        settings["real"]["zero"]["stable"] = 1
        settings.pop("write_control")
        with self.assertRaisesRegex(MachineProfileError, "explicit real write"):
            runtime.plan(SHUTDOWN)

    def test_shutdown_sends_all_off_commands_before_waiting_and_uses_one_deadline(self):
        plan = self.runtime.plan(SHUTDOWN)
        for main in self.runtime.modulator_enables:
            self.io.signals[main.readback] = 1
        first, skipped, *others = plan.switches
        gun = others[-1]
        for switch in (first, *others):
            self.io.signals[switch.readback] = 1
        original = self.io.put
        progress = []
        clock = Mock()
        elapsed = 0
        clock.monotonic.side_effect = lambda: elapsed

        def put(name, value):
            original(name, value)
            if name in (first.command, gun.command):
                self.io.signals[self.io.switches[name].readback] = 1

        def advance(seconds):
            nonlocal elapsed
            elapsed += seconds
            if elapsed >= 0.4:
                self.io.signals[first.readback] = 0

        def observe(kind, key, payload):
            if kind == "detail" and key == "hv_off":
                progress.append(payload)

        with patch("half_linac.src.apps.startup_shutdown.workflow.time", clock), \
                patch.object(self.control.stop, "wait", side_effect=advance), \
                patch.object(self.io, "put", side_effect=put) as writes:
            with self.assertRaisesRegex(TimeoutError, "Electron gun"):
                self.run_workflow(plan, observe)
        self.assertEqual([c.args for c in writes.call_args_list],
                         [(self.runtime.timing, 0)] + [(s.command, 0) for s in plan.switches if s != skipped])
        self.assertAlmostEqual(elapsed, plan.hv_timeout)
        self.assertTrue(any(f"19/21 OFF · Waiting for {first.name}, Electron gun" in d for d in progress))
        self.assertIn("20/21 OFF · Waiting for Electron gun", progress[-1])
        self.assertFalse(any(e.get("step") == "zero" for e in self.events))

    def test_shutdown_waits_for_hv_then_verifies_modulator_main_switches(self):
        plan = replace(self.runtime.plan(SHUTDOWN), hv_timeout=0.6)
        mains = self.runtime.modulator_enables
        hv = plan.switches[0]
        for switch in (hv, *mains[1:]):
            self.io.signals[switch.readback] = 1
        original = self.io.put
        clock = Mock()
        elapsed = 0
        clock.monotonic.side_effect = lambda: elapsed

        def put(name, value):
            if name != self.runtime.timing and name != hv.command:
                self.assertEqual(self.io.signals[hv.readback], 0)
            original(name, value)
            if name in (hv.command, mains[1].command):
                self.io.signals[self.io.switches[name].readback] = 1

        def advance(seconds):
            nonlocal elapsed
            elapsed += seconds
            self.io.signals[hv.readback] = 0

        with patch("half_linac.src.apps.startup_shutdown.workflow.time", clock), \
                patch.object(self.control.stop, "wait", side_effect=advance), \
                patch.object(self.io, "put", side_effect=put) as writes:
            with self.assertRaisesRegex(TimeoutError, "Modulators.*19/20 OFF.*KLY02"):
                self.run_workflow(plan)
        self.assertAlmostEqual(elapsed, plan.hv_timeout)
        self.assertEqual([c.args for c in writes.call_args_list],
                         [(self.runtime.timing, 0), (hv.command, 0)] + [(s.command, 0) for s in mains[1:]])
        self.assertFalse(any(e.get("step") == "zero" for e in self.events))

    def test_shutdown_cancel_during_hv_dispatch_stops_subsequent_commands(self):
        plan = self.runtime.plan(SHUTDOWN)
        for switch in plan.switches:
            self.io.signals[switch.readback] = 1
        original = self.io.put

        def put(name, value):
            original(name, value)
            if name == plan.switches[0].command:
                self.control.cancel()

        with patch.object(self.io, "put", side_effect=put) as writes:
            with self.assertRaises(Stopped):
                self.run_workflow(plan)
        self.assertEqual(writes.call_count, 2)
        self.assertFalse(any(e.get("step") == "zero" for e in self.events))

    def test_shutdown_resolves_enum_order_before_any_write(self):
        plan = self.runtime.plan(SHUTDOWN)
        gun = replace(plan.switches[-1], on_command="on", on_readback="on")
        plan = replace(plan, switches=(gun,), timing_on="Enabled", hv_timeout=0.1)
        labels = {gun.command: ("ON", "off"), gun.readback: ("off", "on"),
                  self.runtime.timing: (" Enabled ", "Disabled")}

        def pv(name):
            channel = Mock(pvname=name)
            channel.get_ctrlvars.return_value = {"enum_strs": labels[name]}
            return channel

        original = self.io.put

        def put(name, value):
            original(name, value)
            if name == gun.command:
                self.io.signals[gun.readback] = 1 - value

        self.io.signals[gun.readback] = 1
        with patch.object(self.io, "pv", create=True, side_effect=pv), patch.object(
                self.io, "put", side_effect=put) as writes:
            for invalid in ((), ("Enabled", "Enabled"), ("Off", "On")):
                labels[self.runtime.timing] = invalid
                with self.assertRaisesRegex(RuntimeError, "expected enabled/disabled"):
                    self.run_workflow(plan)
                writes.assert_not_called()
            labels[self.runtime.timing] = (" Enabled ", "Disabled")
            self.run_workflow(plan)
            self.assertEqual([c.args for c in writes.call_args_list],
                             [(self.runtime.timing, 1), (gun.command, 1)])

    def test_startup_uses_the_commissioned_cycle_group_and_explicit_polarity(self):
        runtime = load_runtime("half", "real")
        profile = runtime.context.profile
        settings = dict(profile.workflows[APP_NAME])
        settings["write_control"] = {"real": "allowed"}
        settings["real"] = {
            "startup_enabled": True, "gun_hv_on_command": 0, "gun_hv_on_readback": 1,
            "timing_on_command": 0, "hv_timeout_s": 10,
            "cycle_groups": [{
                "kinds": ["solenoid"], "use_machine_limits": True,
                "parameters": {
                    "cycles": 2, "rate": 1, "hold": 2, "tolerance": 0.05, "stable": 1, "timeout": 30,
                },
            }],
        }
        profile = replace(profile, workflows={**profile.workflows, APP_NAME: settings})
        runtime = replace(runtime, context=replace(runtime.context, profile=profile))
        plan = runtime.plan(STARTUP)
        self.assertEqual(plan.timing_on, 0)
        self.assertEqual(plan.switches[-1].on_command, 0)
        self.assertEqual(plan.switches[-1].on_readback, 1)
        self.assertEqual(
            plan.cycle_groups[0].magnets, tuple(m for m in runtime.magnets if m.kind == "solenoid"),
        )
        self.assertEqual(plan.cycle_groups[0].parameters.cycles, 2)

    def test_magnet_and_workflow_locks_conflict_with_existing_local_owners(self):
        runtime = load_runtime("half", "real")
        machine_id = f"startup_shutdown_test_{uuid4().hex}"
        profile = replace(runtime.context.profile, machine=replace(runtime.context.machine, id=machine_id))
        runtime = replace(runtime, context=replace(runtime.context, profile=profile))
        workflow = Workflow(runtime, self.runtime.plan(SHUTDOWN), self.io,
                            self.control, None, self.events.append)
        for resource in ("real_magnet_cycle", f"real_{APP_NAME}"):
            owner = MachineControlLock.for_machine_resource(machine_id, resource, {"app": "test"})
            try:
                with owner, self.assertRaises(ControlLockError):
                    workflow._lock(resource).acquire()
            finally:
                owner.path.unlink(missing_ok=True)


if __name__ == "__main__":
    unittest.main()
