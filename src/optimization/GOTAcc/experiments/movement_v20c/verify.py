"""Run native online tasks in a fresh process, exclusively on experiment devices."""
import argparse
from contextlib import contextmanager, nullcontext
import json
from pathlib import Path
import secrets
import tempfile
from unittest.mock import patch
from uuid import uuid4

import numpy as np

from experiments.movement_v17.half_vm import HALF, HalfVM, database, local_ioc
from experiments.movement_v17.verify import verify_rows, visit_order
from experiments.movement_v20b.verify import BATCHES, FIELDS, MODES, MemoryVM
from gotacc.gui.services.task_service import TaskService
from gotacc.gui.workers.engine_worker import EngineWorker
from gotacc.interfaces import epics
from gotacc.runners.task_runner import run_task


@contextmanager
def isolated_vm():
    """Mirror three K1 outputs to distinct, simulated readback records in the same IOC."""
    prefix = "V20" + secrets.token_hex(6) + ":"
    channels = json.loads((HALF / "configs/machines/half/control_backends/vm.json").read_text())["channels"]
    names, db = database(prefix, channels, HALF / "src/softIOC/halflinac/db")
    mirrors = [prefix + f"RB{i}" for i in range(3)]
    for i, mirror in enumerate(mirrors):
        header = f'record(ao, "{prefix}{i}") {{'
        if db.count(header) != 1:
            raise ValueError("Unexpected HALF quadrupole template")
        db = db.replace(header, header + f'\n  field(FLNK, "{mirror}")')
        db += f'\nrecord(ai, "{mirror}") {{ field(INP, "{prefix}{i} NPP") }}\n'
    with tempfile.TemporaryDirectory(prefix="gotacc-native-") as directory:
        work = Path(directory)
        (work / "vm.db").write_text(db)
        with local_ioc(work, names + mirrors) as pvs:
            vm = HalfVM(work, names, pvs[:len(names)])
            vm.readbacks = mirrors
            np.testing.assert_array_equal([pv.get(use_monitor=False) for pv in pvs[-3:]], vm.initial)
            yield vm


def studio_task(path, vm, limits, mode, check, *, single=False):
    names = vm.names
    objectives = "F" if single else "FG"
    reads = ["A:RB", "B:RB", "L:RB"] if isinstance(vm, MemoryVM) else vm.readbacks
    knobs = ["Q1", "Q2", "Q3"]
    mapping = [{"Role": "knob", "Name": k, "PV Name": p, "Readback": r}
               for k, p, r in zip(knobs, names[:3], reads, strict=True)]
    for role, labels, channels in (("objective", objectives, names[3:3 + len(objectives)]),
                                   ("constraint", "CD", names[5:7])):
        mapping.extend({"Role": role, "Name": label, "PV Name": pv}
                       for label, pv in zip(labels, channels, strict=True))
    machine = dict(mapping=mapping, readback_check=check, readback_tol=1e-8,
                   set_interval=0 if isinstance(vm, MemoryVM) else .02, sample_interval=0,
                   write_policy="delta_link", write_links=[
                       {"Enabled": "Y", "Source Knob": "Q1", "Target Knob": "Q3", "Scale": "-0.5"}])
    if mode != "off":
        axes = {n: dict(scale=s, direction="up") for n, s in zip(names[:3], (.2, .2, .1), strict=True)}
        machine["movement_policy"] = dict(order=mode, axes=axes)
    params = dict(pop_size=8, evals_per_gen=4, gp_restarts=1, m1=2, m2=2)
    return dict(
        workdir=str(path), run_archive_dir=str(path), task_name="native", mode="Online EPICS",
        algorithm="ConsMGGPO-SO" if single else "ConsMGGPO",
        objective_type="Single Objective" if single else "Multi Objective",
        seed=17, max_evaluations=16,
        machine=machine, algorithm_params=[dict(Parameter=k, Value=str(v)) for k, v in params.items()],
        variables=[dict(Name=n, Enable="Y", Lower=x-.1, Upper=x+.1, Initial=x)
                   for n, x in zip(knobs, vm.initial, strict=True)],
        objectives=[dict(Name=n, Enable="Y", Direction="minimize") for n in objectives],
        constraints=[dict(Name=n, Enable="Y", Upper=v) for n, v in zip("CD", limits, strict=True)],
    )


def task_config(task):
    return TaskService.make_backend_build_ready_config(TaskService.build_task_config(task))


def exercise(path, vm, limits, entry, mode, check):
    path.mkdir()
    if not isinstance(vm, (HalfVM, MemoryVM)):
        raise TypeError("Only isolated experiment fixtures are supported")
    np.testing.assert_array_equal(vm.position(), vm.initial)
    task = studio_task(path, vm, limits, mode, check)
    valid, errors = TaskService.validate_task_data(task)
    if not valid:
        raise ValueError(errors)
    rows, live, devices = [], [], []
    original = epics.EpicsObjective._sample_outputs

    def sample(device):
        # Advance the simulated diagnostics synchronously, then use the real sampling path.
        devices.append(device)
        position = vm.position()
        rows.append(np.r_[position, vm.track(position)])
        return original(device)

    transport = patch.object(epics, "_load_epics", vm.load) if isinstance(vm, MemoryVM) else nullcontext()
    try:
        with transport, patch.object(epics.EpicsObjective, "_sample_outputs", sample):
            if entry == "gui":
                worker = EngineWorker(task)
                finished, failures = [], []
                worker.sig_finished.connect(finished.append)
                worker.sig_error.connect(failures.append)
                worker.sig_evaluation.connect(live.append)
                worker.run()
                if failures:
                    raise RuntimeError(failures)
                np.testing.assert_equal([event["state"] for event in finished], ["Finished"])
                np.testing.assert_equal("movement" in finished[0], mode != "off")
                opt = worker._optimizer
            elif entry == "script" and mode != "off":
                opt = run_task(task_config(task)).optimizer
            else:
                raise ValueError("Use the GUI worker as the Off control")

        data = np.asarray(rows)
        np.testing.assert_equal(data.shape, (16, 7))
        order = visit_order(path, mode, BATCHES)
        verify_rows(opt, order, data, vm.initial, limits)
        # Studio expresses minimization by applying negative objective weights.
        np.testing.assert_allclose(np.loadtxt(path / "history.dat"), np.column_stack(
            (opt.history_X, opt.history_Y, opt.history_C, opt.history_feasible)), rtol=0, atol=5.1e-7)
        if entry == "gui":
            np.testing.assert_equal(len(live), len(data))
            for i, event in enumerate(live):
                np.testing.assert_array_equal(list(event["x_values"].values()), data[i, :2])
                np.testing.assert_array_equal(event["objective_values"], -data[i, 3:5])
                np.testing.assert_array_equal(event["constraint_values"], data[i, 5:])
                np.testing.assert_equal(event["status"], opt.history_status[order[i]])
        result = dict(entry=entry, mode=mode, check=check, feasible=int(opt.history_feasible.sum()),
                      reordered=int(np.count_nonzero(order != np.arange(len(order)))))
        if mode != "off":
            events = [json.loads(line) for line in (path / "movement.jsonl").read_text().splitlines()]
            arrived = [e for e in events if e["event"] == "arrived"]
            np.testing.assert_equal({e["source"] for e in events}, {"setpoint"})
            np.testing.assert_array_equal([e["after"] for e in arrived], data[:, :3])
            for i, event in enumerate(live):
                for field in ("session", "batch", "row", "visit", "move_id"):
                    np.testing.assert_equal(event["movement"][field], arrived[i][field])
            totals = arrived[-1]["totals"]
            result.update(travel=totals["normalized_travel"],
                          reversals=sum(a["reversals"] for a in totals["axes"].values()))
        np.savetxt(path / "visits.dat", np.column_stack((order, data)),
                   header="row QL07 QL08 QL09 PRF04_x PRF04_y PRF06_x PRF06_y")
        return opt, result
    finally:
        if devices and not np.array_equal(vm.position(), vm.initial):
            devices[0].restore_initial()
        np.testing.assert_array_equal(vm.position(), vm.initial)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--half-vm", action="store_true", help="Run a temporary loopback-only HALF IOC")
    use_half = parser.parse_args().half_vm
    root = Path("runs/movement_v20c") / uuid4().hex[:10]
    root.mkdir(parents=True)
    print(root, flush=True)
    with isolated_vm() if use_half else nullcontext(MemoryVM()) as vm:
        limits = vm.track(vm.position())[2:] * np.array([1., 1.05])
        reference, results = None, []
        for mode in MODES:
            for check in (False, True):
                for entry in (("gui",) if mode == "off" else ("script", "gui")):
                    path = root / f"{entry}_{mode}_{int(check)}"
                    opt, result = exercise(path, vm, limits, entry, mode, check)
                    if reference is None:
                        reference = opt
                    for field in FIELDS:
                        np.testing.assert_array_equal(getattr(opt, field), getattr(reference, field))
                    results.append(result)
                    print(result, flush=True)
    (root / "report.json").write_text(json.dumps(results, indent=2) + "\n")
    print("All native comparisons passed.", flush=True)


if __name__ == "__main__":
    main()
