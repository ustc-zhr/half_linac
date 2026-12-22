"""Exercise the shared runner and worker using only isolated experiment devices."""
from contextlib import nullcontext
import json
from pathlib import Path
from unittest.mock import patch
from uuid import uuid4

import numpy as np

from experiments.movement_v17.half_vm import HalfVM, half_vm
from experiments.movement_v17.verify import task_config, verify_rows, visit_order
from gotacc.gui.services.task_service import TaskService
from gotacc.gui.workers.engine_worker import EngineWorker
from gotacc.interfaces import epics, factory
from gotacc.interfaces.movement import InitialPlanRejected, MovementSession, check_batch_support
from gotacc.interfaces.movement_planning import build_movement_policy
from gotacc.runners import task_runner


BATCHES = [8, 4, 4]
MODES = ("off", "monitor", "fixed_distance", "fixed_direction")
FIELDS = ("history_X", "history_Y", "history_C", "history_feasible", "history_status",
          "population_X", "population_Y", "population_C", "hypervolume_history")


class MemoryVM:
    """Three current setpoints with separate readback channels and deterministic outputs."""

    names = ["A:SP", "B:SP", "L:SP", "F", "G", "C", "D", "FROZEN"]
    initial = np.array([1., -2., .5])

    def __init__(self):
        self.values = dict(zip(self.names[:3], self.initial, strict=True))
        self.values["FROZEN"] = self.initial[2]
        self.reads, self.writes = [], []

    def position(self):
        return np.array([self.values[k] for k in self.names[:3]])

    def track(self, position):
        a, b, c = position - self.initial
        outputs = [1 + a + 2*b, 1 + a - b, 1 + a - b + c, 1 + a + b]
        self.values.update(zip(self.names[3:7], outputs, strict=True))
        return outputs

    def load(self):
        def unexpected(*args, **kwargs):
            raise AssertionError("Unexpected single-channel access")

        def write(names, values):
            np.testing.assert_equal(list(names), self.names[:3])
            self.values.update(zip(names, values, strict=True))
            self.writes.append(self.position())

        def read(names):
            self.reads.append(tuple(names))
            return [self.values[n.replace(":RB", ":SP")] for n in names]

        return unexpected, unexpected, write, read


def make_device(path, vm, limits, check, fault):
    """Only V1.7's local IOC or our memory transport may provide channels."""
    config = task_config(path, vm, limits, check=check, frozen=fault == "frozen")
    if isinstance(vm, MemoryVM):
        kwargs = config.backend.kwargs
        kwargs.update(set_interval=0, knob_readback_pvnames=["A:RB", "B:RB"])
        if fault != "frozen":
            kwargs["write_policy_kwargs"]["links"][0]["target_readback_pv"] = "L:RB"
        with patch.object(epics, "_load_epics", vm.load):
            return factory.build_backend(config)
    if not isinstance(vm, HalfVM):
        raise TypeError("Only the isolated HALF fixture is supported")
    return factory.build_backend(config)


class Trial:
    """Single-point test adapter. Batch planning belongs to the runner or worker."""

    def __init__(self, path, vm, limits, mode, check, fault):
        self.device = make_device(path, vm, limits, check, fault)
        self.vm, self.fault = vm, fault
        self.rows, self.live, self.restores = [], [], []
        self.movement = None
        self.evaluate = self.device.evaluate
        self.export_write_policy_state = self.device.export_write_policy_state
        self.sample = self.device._sample_outputs
        self.config = task_config(path, vm, limits, func=self.control)
        self.config.runtime.restore_initial_on_error = True
        if mode != "off":
            axes = {n: dict(scale=s, direction="up")
                    for n, s in zip(vm.names[:3], (.2, .2, .1), strict=True)}
            if fault == "reject":
                axes[vm.names[2]]["max_step"] = 1e-6
            self.config.backend.kwargs.update(movement_policy=dict(order=mode, axes=axes),
                                              movement_log=str(path / "movement.jsonl"))

    def build_fixture(self, cfg):
        if cfg.backend.type != "offline" or cfg.runtime.set_best:
            raise ValueError("Only offline dispatch with automatic writeback disabled is supported")
        policy = cfg.backend.kwargs.get("movement_policy")
        if policy is not None:
            check_batch_support(cfg.optimizer.name, policy)
            self.movement = MovementSession(
                build_movement_policy(self.vm.names[:3], policy), self.vm.position,
                self.project, cfg.backend.kwargs["movement_log"])
        return self

    def init_knob_value(self):
        x = self.device.init_knob_value()
        np.testing.assert_array_equal(x, self.vm.initial[:2])
        return x

    def project(self, x):
        return np.r_[x, self.device.preview_linked_setpoints(x)[0]["value"]]

    def restore_initial(self):
        self.restores.append(self.vm.position())
        self.device.restore_initial()
        np.testing.assert_array_equal(self.vm.position(), self.vm.initial)

    def publish(self):
        if self.fault == "timeout" and self.rows:
            raise TimeoutError("Simulated diagnostic timeout")
        position = self.vm.position()
        self.rows.append(np.r_[position, self.vm.track(position)])
        return self.sample()

    def control(self, x):
        # Off in run_task retains the V1.7 vectorized control callback.
        rows = [self.device.evaluate_with_constraints(row) for row in np.atleast_2d(x)]
        return tuple(np.vstack(column) for column in zip(*rows, strict=True))

    def evaluate_with_constraints(self, x):
        if self.movement is None:
            return self.control(x) if x.ndim == 2 else self.device.evaluate_with_constraints(x)
        np.testing.assert_equal(x.shape, (2,))
        with self.movement.move(x, "evaluate"):
            return self.device.evaluate_with_constraints(x)

    def run(self, entry):
        # Supply the fixture at construction only. Keep both real dispatch and
        # error recovery paths intact. Never create an EPICS task with movement.
        if entry == "script":
            with patch.object(task_runner, "build_backend", self.build_fixture):
                return task_runner.run_task(self.config).optimizer
        if entry != "gui":
            raise ValueError(entry)
        worker = EngineWorker(dict(mode="Offline", algorithm="ConsMGGPO"))
        errors, finished = [], []

        def observe(record):
            self.live.append(record)
            if self.fault == "stop":
                worker.request_stop()
            elif self.fault == "abort":
                worker.request_abort_restore()

        worker.sig_evaluation.connect(observe)
        worker.sig_error.connect(errors.append)
        worker.sig_finished.connect(finished.append)
        with patch.object(TaskService, "build_task_config", return_value=self.config), \
             patch.object(factory, "build_backend", self.build_fixture):
            worker.run()  # synchronous, no additional threads
        if errors:
            np.testing.assert_equal(len(finished), 0)
            raise RuntimeError(errors[0])
        expected = {"stop": "Stopped", "abort": "Aborted"}.get(self.fault, "Finished")
        np.testing.assert_equal([f["state"] for f in finished], [expected])
        if self.fault in ("stop", "abort"):
            np.testing.assert_equal(finished[0]["restore_state"],
                                    "restored" if self.fault == "abort" else "not_requested")
        return worker._optimizer


def audit(path, trial, opt, entry, mode, check, limits, checks):
    visits = visit_order(path, mode, BATCHES)
    data = np.asarray(trial.rows)
    np.testing.assert_equal(data.shape, (16, 7))
    np.testing.assert_equal(checks, 16 if check else 0)
    np.testing.assert_equal(len(trial.restores), 0)
    verify_rows(opt, visits, data, trial.vm.initial, limits)
    np.testing.assert_array_equal(trial.device.data, data[:, [0, 1, 3, 4]])
    np.testing.assert_array_equal(trial.device.constraint_data, data[:, 5:])
    np.testing.assert_allclose(np.loadtxt(path / "history.dat"),
                               np.column_stack((opt.history_X, -opt.history_Y, opt.history_C,
                                                opt.history_feasible)), rtol=0, atol=5.1e-7)
    result = dict(entry=entry, mode=mode, check=check, checks=checks,
                  feasible=int(opt.history_feasible.sum()),
                  reordered=int(np.count_nonzero(visits != np.arange(len(visits)))))
    if trial.movement:
        events = [json.loads(line) for line in trial.movement.log_path.read_text().splitlines()]
        arrived = [e for e in events if e["event"] == "arrived"]
        np.testing.assert_array_equal([e["after"] for e in arrived], data[:, :3])
        totals = trial.movement.summary()
        np.testing.assert_equal(totals["completed"], len(data))
        result.update(travel=totals["normalized_travel"],
                      reversals=sum(a["reversals"] for a in totals["axes"].values()))
    else:
        np.testing.assert_equal((path / "movement.jsonl").exists(), False)
    if entry == "gui":
        np.testing.assert_equal(len(trial.live), len(data))
        for i, event in enumerate(trial.live):
            np.testing.assert_equal(event["eval_id"], i + 1)
            np.testing.assert_array_equal(list(event["x_values"].values()), data[i, :2])
            np.testing.assert_array_equal(event["objective_values"], data[i, 3:5])
            np.testing.assert_array_equal(event["constraint_values"], data[i, 5:])
            np.testing.assert_equal(event["status"], opt.history_status[visits[i]])
            if trial.movement:
                for field in ("session", "move_id", "batch", "row", "visit"):
                    np.testing.assert_equal(event["movement"][field], arrived[i][field])
            else:
                np.testing.assert_equal("movement" in event, False)
    np.savetxt(path / "visits.dat", np.column_stack((visits, data)),
               header="row QL07 QL08 QL09 PRF04_x PRF04_y PRF06_x PRF06_y")
    return result


def exercise(path, vm, limits, entry, mode, check, fault=None):
    path.mkdir()
    np.testing.assert_array_equal(vm.position(), vm.initial)
    trial = Trial(path, vm, limits, mode, check, fault)
    device = trial.device
    try:
        with patch.object(device, "_sample_outputs", trial.publish), \
             patch.object(device, "_check_readback", wraps=device._check_readback) as checks:
            if fault:
                return verify_fault(trial, entry, fault, checks)
            opt = trial.run(entry)
            return opt, audit(path, trial, opt, entry, mode, check, limits, checks.call_count)
    finally:
        # This reset is separate from runtime recovery, which is checked above.
        if device.initial_knob_values is not None and not np.array_equal(vm.position(), vm.initial):
            device.restore_initial()
        np.testing.assert_array_equal(vm.position(), vm.initial)
        device.close()


def verify_fault(trial, entry, fault, checks):
    errors = {"reject": "max_step", "frozen": "Linked PV readback check failed",
              "timeout": "Simulated diagnostic timeout"}
    if fault in errors:
        kind = RuntimeError if entry == "gui" else dict(
            reject=InitialPlanRejected, frozen=RuntimeError, timeout=TimeoutError)[fault]
        with np.testing.assert_raises_regex(kind, errors[fault]):
            trial.run(entry)
    else:
        trial.run(entry)
    expected = dict(reject=(0, 0, 0), frozen=(1, 0, 1), timeout=(2, 1, 1),
                    stop=(1, 1, 0), abort=(1, 1, 1))[fault]
    session = trial.movement
    actual = session.attempts, session.completed, len(trial.restores)
    np.testing.assert_equal(actual, expected)
    np.testing.assert_equal(checks.call_count, expected[0] if trial.device.readback_check else 0)
    np.testing.assert_equal(len(trial.rows), expected[1])
    if entry == "gui":
        np.testing.assert_equal(len(trial.live), expected[1])
    events = [json.loads(line) for line in session.log_path.read_text().splitlines()]
    np.testing.assert_equal(events[-1]["event"], "batch_failed")
    position = trial.vm.position()
    if fault != "reject":
        target = [e["target"] for e in events if e["event"] == "request"][-1]
        np.testing.assert_array_equal(trial.restores[0] if trial.restores else position, target)
    if fault != "stop":
        np.testing.assert_array_equal(position, trial.vm.initial)
    return dict(entry=entry, fault=fault, attempts=actual[0], completed=actual[1], restores=actual[2])


def matrix(root, vm):
    limits = vm.track(vm.position())[2:] * np.array([1., 1.05])
    failures, results = [], []
    for entry in ("script", "gui"):
        cases = ["reject", "frozen", "timeout"]
        if entry == "gui":
            cases.extend(["stop", "abort"])
        for fault in cases:
            result = exercise(root / f"{entry}_{fault}", vm, limits, entry,
                              "fixed_direction", fault == "frozen", fault)
            failures.append(result)
            print(result, flush=True)
    reference = None
    for mode in MODES:
        for check in (False, True):
            for entry in ("script", "gui"):
                path = root / f"{entry}_{mode}_{int(check)}"
                opt, result = exercise(path, vm, limits, entry, mode, check)
                if reference is None:
                    reference = opt
                for field in FIELDS:
                    np.testing.assert_array_equal(getattr(opt, field), getattr(reference, field))
                results.append(result)
                print(result, flush=True)
    return dict(initial=vm.initial.tolist(), limits=limits.tolist(), runs=results, faults=failures)


def main():
    import argparse

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--half-vm", action="store_true", help="Start a temporary loopback-only HALF IOC")
    use_half = parser.parse_args().half_vm
    root = Path("runs/movement_v20b") / uuid4().hex[:10]
    root.mkdir(parents=True)
    print(root, flush=True)
    with half_vm() if use_half else nullcontext(MemoryVM()) as vm:
        report = matrix(root, vm)
    report["device"] = "half_vm" if use_half else "memory"
    (root / "report.json").write_text(json.dumps(report, indent=2) + "\n")
    print("All comparisons passed.", flush=True)


if __name__ == "__main__":
    main()
