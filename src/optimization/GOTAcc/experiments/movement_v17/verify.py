"""Run ConsMGGPO against an isolated HALF softIOC with synchronous Elegant tracking."""
from contextlib import contextmanager
import json
from pathlib import Path
from unittest.mock import patch
from uuid import uuid4

import numpy as np

from gotacc.configs.schema import BackendConfig, MetaConfig, OptimizerConfig, RuntimeConfig, TaskConfig
from gotacc.interfaces.factory import build_backend
from gotacc.interfaces.movement import MovementSession
from gotacc.interfaces.movement_planning import build_movement_policy
from gotacc.runners.task_runner import run_task
from .half_vm import half_vm


def task_config(path, vm, limits, *, func=None, check=False, frozen=False):
    bounds = [(None, float(limit)) for limit in limits]
    if func is None:
        names = vm.names
        kwargs = dict(
            knobs_pvnames=names[:2], readback_check=check, readback_tol=1e-8,
            write_policy="delta_link", write_policy_kwargs=dict(links=[dict(
                source_index=0, target_pv=names[2], scale=-0.5,
                target_readback_pv=names[-1] if frozen else names[2],
            )]),
            set_interval=0.02, sample_interval=0, obj_samples=1,
            obj_pvnames=names[3:5], obj_weights=[1, 1], obj_math=["mean"] * 2,
            constraint_pvnames=names[5:7], constraint_math=["mean"] * 2,
            constraint_bounds=bounds, combine_mode="vector", log_path=str(path / "sample.opt"),
        )
    else:
        kwargs = dict(func=func, x0=vm.initial[:2].tolist(), combine_mode="vector")
    return TaskConfig(
        meta=MetaConfig("movement_half_vm"),
        backend=BackendConfig("offline" if func else "epics",
                              [[x - .1, x + .1] for x in vm.initial[:2]], "absolute", kwargs),
        optimizer=OptimizerConfig("consmggpo", dict(
            n_objectives=2, constraint_bounds=bounds, maximize=False, device="cpu",
            random_state=17, pop_size=8, n_generations=2, evals_per_gen=4,
            m1=2, m2=2, gp_restarts=1, verbose=False,
        )),
        runtime=RuntimeConfig(
            save_history=True, history_path=str(path / "history.dat"),
            set_best=False, restore_initial_on_error=False, verbose=False,
        ),
    )


@contextmanager
def snapshot(path, vm, limits, check, frozen=False):
    path.mkdir()
    np.testing.assert_array_equal(vm.position(), vm.initial)
    device = build_backend(task_config(path, vm, limits, check=check, frozen=frozen))
    np.testing.assert_array_equal(device.init_knob_value(), vm.initial[:2])
    try:
        yield device
    finally:
        device.restore_initial()
        np.testing.assert_array_equal(vm.position(), vm.initial)


def movement(path, vm, device, mode):
    axes = {n: dict(scale=s, direction="up")
            for n, s in zip(vm.names[:3], (.2, .2, .1), strict=True)}
    policy = build_movement_policy(vm.names[:3], dict(order=mode, axes=axes))

    def project(x):
        return np.r_[x, device.preview_linked_setpoints(x)[0]["value"]]

    return MovementSession(policy, vm.position, project, path / "movement.jsonl")


def visit_order(path, mode, batches):
    if mode == "off":
        return np.arange(sum(batches))
    events = [json.loads(line) for line in (path / "movement.jsonl").read_text().splitlines()]
    orders = [e["order"] for e in events if e["event"] == "plan"]
    np.testing.assert_array_equal([len(order) for order in orders], batches)
    for order in orders:
        np.testing.assert_array_equal(sorted(order), np.arange(len(order)))
        np.testing.assert_equal(order[-1], len(order) - 1)
    indices = np.concatenate([np.array(o) + start for o, start in
                              zip(orders, np.cumsum([0] + batches[:-1]), strict=True)])
    np.testing.assert_equal(np.array_equal(indices, np.arange(len(indices))), mode == "monitor")
    return indices


def verify_rows(opt, visits, measurements, initial, limits):
    """Map optimizer rows into visit order, independently of the dispatcher's scatter."""
    x = opt.history_X[visits]
    follower = initial[2] - .5 * (x[:, 0] - initial[0])
    np.testing.assert_array_equal(measurements[:, :3], np.column_stack((x, follower)))
    np.testing.assert_array_equal(measurements[:, 3:5], -opt.history_Y[visits])
    np.testing.assert_array_equal(measurements[:, 5:], opt.history_C[visits])
    feasible = np.all(measurements[:, 5:] <= limits, axis=1)
    np.testing.assert_array_equal(opt.history_feasible[visits], feasible)
    np.testing.assert_array_equal(np.asarray(opt.history_status)[visits],
                                  np.where(feasible, "ok", "infeasible"))


def optimize(path, vm, limits, mode, check):
    rows, batches = [], []
    with snapshot(path, vm, limits, check) as device:
        session = None if mode == "off" else movement(path, vm, device, mode)
        sample = device._sample_outputs

        def publish_then_sample():
            # Advance the isolated VM only at the measurement boundary.
            actual = vm.position()
            rows.append(np.r_[actual, vm.track(actual)])
            return sample()

        def evaluate(x):
            with session.move(x, "evaluate"):
                return device.evaluate_with_constraints(x)

        def batch(x):
            candidates = np.atleast_2d(x)
            batches.append(len(candidates))
            if session:
                return session.evaluate_batch(candidates, evaluate)
            results = [device.evaluate_with_constraints(row) for row in candidates]
            return tuple(np.vstack(column) for column in zip(*results, strict=True))

        with patch.object(device, "_sample_outputs", publish_then_sample), \
             patch.object(device, "_check_readback", wraps=device._check_readback) as checks:
            opt = run_task(task_config(path, vm, limits, func=batch)).optimizer
        np.testing.assert_equal(checks.call_count, len(rows) if check else 0)

    np.testing.assert_array_equal(batches, [8, 4, 4])
    visits = visit_order(path, mode, batches)
    measured = np.array(rows)
    verify_rows(opt, visits, measured, vm.initial, limits)
    np.savetxt(path / "visits.dat", np.column_stack((visits, measured)),
               header="row QL07 QL08 QL09 PRF04_x PRF04_y PRF06_x PRF06_y")
    np.testing.assert_allclose(np.loadtxt(path / "history.dat"),
                               np.column_stack((opt.history_X, -opt.history_Y, opt.history_C,
                                                opt.history_feasible)), rtol=0, atol=5.1e-7)
    result = dict(mode=mode, check=check, checks=checks.call_count, feasible=int(opt.history_feasible.sum()),
                  reordered=int(np.count_nonzero(visits != np.arange(len(visits)))))
    if session:
        totals = session.summary()
        np.testing.assert_equal(totals["completed"], len(rows))
        result.update(travel=totals["normalized_travel"],
                      reversals=sum(a["reversals"] for a in totals["axes"].values()))
    print(result, flush=True)
    return opt, result


def verify_failure(path, vm, limits):
    with snapshot(path, vm, limits, True, frozen=True) as device:
        session = movement(path, vm, device, "fixed_direction")

        def evaluate(x):
            with session.move(x, "evaluate"):
                return device.evaluate_with_constraints(x)

        points = vm.initial[:2] + np.array([[.05, -.03], [.02, .04]])
        with patch.object(device, "_sample_outputs", side_effect=AssertionError("Unexpected sample")):
            with np.testing.assert_raises_regex(RuntimeError, "Linked PV readback check failed"):
                session.evaluate_batch(points, evaluate)
        linked = vm.initial[2] - .5 * (points[0, 0] - vm.initial[0])
        np.testing.assert_array_equal(vm.position(), np.r_[points[0], linked])
        np.testing.assert_equal((session.attempts, session.completed), (1, 0))
        last = json.loads(session.log_path.read_text().splitlines()[-1])
        np.testing.assert_equal(last["event"], "batch_failed")


def verify_sampling_failure(path, vm, limits):
    with snapshot(path, vm, limits, False) as device:
        session = movement(path, vm, device, "fixed_distance")
        points = vm.initial[:2] + np.array([[.01, .02], [.03, .04], [.05, .06]])
        sample = device._sample_outputs

        def evaluate(x):
            with session.move(x, "evaluate"):
                return device.evaluate_with_constraints(x)

        def sample_once():
            if session.completed:
                raise TimeoutError("Simulated diagnostic timeout")
            vm.track(vm.position())
            return sample()

        with patch.object(device, "_sample_outputs", sample_once):
            with np.testing.assert_raises_regex(TimeoutError, "Simulated diagnostic timeout"):
                session.evaluate_batch(points, evaluate)
        np.testing.assert_equal((session.attempts, session.completed), (2, 1))
        np.testing.assert_array_equal(vm.position()[:2], points[1])
        last = json.loads(session.log_path.read_text().splitlines()[-1])
        np.testing.assert_equal(last["event"], "batch_failed")


def main():
    root = Path("runs/movement_v17") / uuid4().hex[:10]
    root.mkdir(parents=True)
    print(root, flush=True)
    with half_vm() as vm:
        limits = vm.track(vm.position())[2:] * [1., 1.05]
        verify_failure(root / "frozen", vm, limits)
        verify_sampling_failure(root / "timeout", vm, limits)
        reference, results = None, []
        for mode in ("off", "monitor", "fixed_distance", "fixed_direction"):
            for check in (False, True):
                opt, result = optimize(root / f"{mode}_{int(check)}", vm, limits, mode, check)
                if reference is None:
                    reference = opt
                for field in ("history_X", "history_Y", "history_C", "history_feasible",
                              "population_X", "population_Y", "population_C", "hypervolume_history"):
                    np.testing.assert_array_equal(getattr(opt, field), getattr(reference, field))
                results.append(result)
    report = dict(initial=vm.initial.tolist(), limits=limits.tolist(), runs=results)
    (root / "report.json").write_text(json.dumps(report, indent=2))
    print("Verified eight runs and recovery from frozen readback and sampling timeout.", flush=True)


if __name__ == "__main__":
    main()
