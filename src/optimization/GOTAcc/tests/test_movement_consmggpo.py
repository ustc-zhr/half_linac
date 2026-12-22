"""Exercise the full ConsMGGPO loop with deterministic, memory-only measurements."""

import json

import numpy as np
import pytest

from gotacc.configs.schema import BackendConfig, MetaConfig, OptimizerConfig, RuntimeConfig, TaskConfig
from gotacc.interfaces import epics
from gotacc.interfaces.factory import build_backend
from gotacc.runners.task_runner import run_task


def measure(x):
    a, b = x
    return [a + 2 * b, 3 * a - b], [a - b, a + b]


class SimulatedEpics:
    """Only the EPICS transport is replaced. Samples come from the last actual write."""

    def __init__(self):
        self.position = [0., 0.]
        self.writes = []
        self.samples = []

    def write(self, names, values):
        assert list(names) == ["A:SP", "B:SP"]
        self.position = list(values)
        self.writes.append(self.position)

    def read(self, names):
        if names == ["A:RB", "B:RB"]:
            return self.position
        assert names == ["F", "G", "C", "D"]
        self.samples.append(self.position)
        y, c = measure(self.position)
        return y + c

    def load(self):
        def unexpected(*args, **kwargs):
            pytest.fail("Unexpected single-PV access")

        return unexpected, unexpected, self.write, self.read


def task_config(tmp_path, backend, order, func=measure):
    bounds = [(None, 0.2), (-0.6, None)]
    kwargs = {"combine_mode": "vector"}
    if backend == "epics":
        kwargs.update(
            knobs_pvnames=["A:SP", "B:SP"], knob_readback_pvnames=["A:RB", "B:RB"],
            readback_check=True, readback_tol=1e-6, set_interval=0, sample_interval=0,
            obj_pvnames=["F", "G"], obj_weights=[1, 1], obj_samples=1, obj_math=["mean"] * 2,
            constraint_pvnames=["C", "D"], constraint_math=["mean"] * 2,
            constraint_bounds=bounds, log_path=str(tmp_path / "sim.opt"),
        )
    else:
        kwargs.update(
            func=func, x0=[0., 0.], movement_log=str(tmp_path / f"{order}.jsonl"),
            movement_policy={
                "order": order,
                "axes": {"x0": {"direction": "down"}, "x1": {"direction": "down"}},
            },
        )
    return TaskConfig(
        meta=MetaConfig("movement_sim"),
        backend=BackendConfig(backend, [[-1, 1], [-1, 1]], "absolute", kwargs),
        optimizer=OptimizerConfig("consmggpo", dict(
            n_objectives=2, constraint_bounds=bounds, maximize=False, device="cpu",
            random_state=17, pop_size=8, n_generations=2, evals_per_gen=4,
            m1=2, m2=2, gp_restarts=1, verbose=False,
        )),
        runtime=RuntimeConfig(
            save_history=True, history_path=str(tmp_path / "history.dat"),
            set_best=False, restore_initial_on_error=False, verbose=False,
        ),
    )


def test_offline_default_log_conflicts_with_relative_history(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    cfg = task_config(tmp_path, "offline", "monitor")
    del cfg.backend.kwargs["movement_log"]
    cfg.runtime.history_path = str(tmp_path / "subdir" / ".." / "offline.movement.jsonl")
    with pytest.raises(ValueError, match="movement_log.*history_path"):
        run_task(cfg)
    assert not list(tmp_path.iterdir())


@pytest.mark.parametrize("log,history", [
    ("results", "results/history.dat"),
    ("results/movement.jsonl", "results"),
])
def test_movement_log_and_history_cannot_be_parent_directories(tmp_path, log, history):
    cfg = task_config(tmp_path, "offline", "monitor")
    cfg.backend.kwargs["movement_log"] = str(tmp_path / log)
    cfg.runtime.history_path = str(tmp_path / history)
    with pytest.raises(ValueError, match="movement_log.*history_path"):
        build_backend(cfg)
    assert not list(tmp_path.iterdir())


@pytest.mark.parametrize("optimizer", ["mopso", "nsga-ii"])
def test_display_only_plots_do_not_reserve_files(tmp_path, optimizer):
    cfg = task_config(tmp_path, "offline", "monitor")
    cfg.optimizer.name = optimizer
    cfg.runtime.plot_convergence = True
    cfg.runtime.plot_path = cfg.backend.kwargs["movement_log"]
    assert build_backend(cfg).movement is not None


@pytest.mark.parametrize("default", ["history", "plot"])
def test_generated_output_checked_before_optimization(tmp_path, monkeypatch, default):
    from gotacc.runners import task_runner

    cfg = task_config(tmp_path, "offline", "monitor")
    path = cfg.backend.kwargs["movement_log"]
    if default == "history":
        cfg.runtime.history_path = None
        monkeypatch.setattr(task_runner, "resolve_history_path", lambda task: path)
    else:
        cfg.runtime.plot_convergence = True
        monkeypatch.setattr(task_runner, "default_plot_path", lambda task: path)
    with pytest.raises(ValueError, match=f"movement_log.*{default}_path"):
        run_task(cfg)
    assert not list(tmp_path.iterdir())


def test_movement_log_skips_inactive_outputs(tmp_path):
    cfg = task_config(tmp_path, "offline", "monitor")
    cfg.runtime.save_history = False
    cfg.runtime.history_path = cfg.runtime.plot_path = cfg.backend.kwargs["movement_log"]
    assert build_backend(cfg).movement is not None
    cfg.runtime.save_history = cfg.runtime.plot_convergence = True
    del cfg.backend.kwargs["movement_policy"]
    assert build_backend(cfg).movement is None


def expected(x):
    a, b = x.T
    y = np.column_stack((a + 2 * b, 3 * a - b))
    c = np.column_stack((a - b, a + b))
    feasible = (c[:, 0] <= 0.2) & (c[:, 1] >= -0.6)
    return y, c, feasible


@pytest.fixture(scope="module")
def original_run(tmp_path_factory):
    # Independent vectorized control, without the routing or result-stacking code.
    batches = []

    def vectorized(x):
        batches.append(x.shape)
        return expected(x)[:2]

    cfg = task_config(tmp_path_factory.mktemp("control"), "offline", "original", func=vectorized)
    del cfg.backend.kwargs["movement_policy"]
    del cfg.backend.kwargs["movement_log"]
    run = run_task(cfg)
    assert run.backend.movement is None
    assert batches == [(8, 2), (4, 2), (4, 2)]
    return run.optimizer


@pytest.mark.parametrize("check", [False, True])
def test_gui_off_keeps_original_epics_calls(tmp_path, monkeypatch, check):
    pytest.importorskip("PyQt5")
    from gotacc.gui.services.task_service import TaskService
    from gotacc.gui.workers.engine_worker import EngineWorker

    machine = SimulatedEpics()
    reads = []
    original_read = machine.read

    def read(names):
        reads.append(tuple(names))
        return original_read(names)

    monkeypatch.setattr(machine, "read", read)
    monkeypatch.setattr(epics, "_load_epics", machine.load)
    cfg = task_config(tmp_path, "epics", "original")
    cfg.backend.kwargs["readback_check"] = check
    monkeypatch.setattr(TaskService, "build_task_config", lambda task: cfg)
    worker = EngineWorker(dict(mode="Online EPICS", algorithm="ConsMGGPO"))
    live, finished, errors = [], [], []
    worker.sig_evaluation.connect(live.append)
    worker.sig_finished.connect(finished.append)
    worker.sig_error.connect(errors.append)
    worker.run()
    assert not errors, errors
    assert len(finished) == 1 and finished[0]["state"] == "Finished"
    assert "movement" not in finished[0] and all("movement" not in row for row in live)
    assert len(live) == len(machine.writes) == len(machine.samples) == 16
    rb, sample = ("A:RB", "B:RB"), ("F", "G", "C", "D")
    assert reads == [rb] + ([rb, sample] if check else [sample]) * 16
    np.testing.assert_array_equal(machine.writes, worker._optimizer.history_X)
    np.testing.assert_array_equal(machine.samples, machine.writes)
    assert not list(tmp_path.glob("*.jsonl"))


@pytest.mark.parametrize("backend,order", [
    ("offline", "distance"), ("epics", "original"), ("epics", "distance"), ("epics", "direction"),
])
def test_full_consmggpo_reordered_measurements(tmp_path, monkeypatch, backend, order, original_run):
    from gotacc.algorithms.multi_objective.consmggpo import ConsMGGPOOptimizer

    machine = SimulatedEpics()
    monkeypatch.setattr(epics, "_load_epics", machine.load)
    # Order candidates outside EpicsObjective. Its normal single-point path runs
    # unchanged with in-memory PV transport and no EPICS movement configuration.
    sample = measure
    if backend == "epics":
        device = build_backend(task_config(tmp_path, "epics", order))
        np.testing.assert_array_equal(device.init_knob_value(), [0., 0.])
        sample = device.evaluate_with_constraints
    run = run_task(task_config(tmp_path, "offline", order, func=sample))
    opt = run.optimizer
    assert isinstance(opt, ConsMGGPOOptimizer)
    assert opt.model is not None and opt.constraint_model is not None
    assert len(opt.hypervolume_history) == 3
    # Deterministic measurements must lead to the same next generations.
    for field in ("history_X", "history_Y", "history_C", "hypervolume_history"):
        np.testing.assert_allclose(getattr(opt, field), getattr(original_run, field))
    log = run.backend.movement.log_path.read_text(encoding="utf-8").splitlines()
    events = [json.loads(line) for line in log]
    plans = [e for e in events if e["event"] == "plan"]
    assert [len(p["order"]) for p in plans] == [8, 4, 4]
    if order == "original":
        assert all(p["order"] == list(range(len(p["order"]))) for p in plans)
    else:
        assert plans[0]["order"] != list(range(8))
        assert any(p["order"] != list(range(4)) for p in plans[1:])
    visits = []
    for p in plans:
        indices = p["order"]
        assert sorted(indices) == list(range(len(indices)))
        arrived = [e for e in events if e["event"] == "arrived" and e["batch"] == p["batch"]]
        assert [e["row"] for e in arrived] == indices
        visits.extend(np.asarray(p["targets"])[indices])
    x = np.vstack([p["targets"] for p in plans])
    y, c, feasible = expected(x)
    assert feasible.any() and not feasible.all()
    np.testing.assert_array_equal(opt.history_X, x)
    np.testing.assert_allclose(opt.history_Y, -y)  # Internal maximization for a minimizing task.
    np.testing.assert_allclose(opt.history_C, c)
    np.testing.assert_array_equal(opt.history_feasible, feasible)
    np.testing.assert_array_equal(opt.history_status, np.where(feasible, "ok", "infeasible"))
    np.testing.assert_allclose(
        np.loadtxt(tmp_path / "history.dat"), np.column_stack((x, y, c, feasible)), atol=5.1e-7
    )
    pareto = np.loadtxt(tmp_path / "history_pareto.dat", ndmin=2)
    assert len(pareto)
    py, pc, pf = expected(pareto[:, :2])
    assert pf.all()
    np.testing.assert_allclose(pareto[:, 2:], np.column_stack((py, pc)), atol=3e-6)
    if backend == "epics":
        np.testing.assert_array_equal(machine.writes, visits)
        np.testing.assert_array_equal(machine.samples, visits)
        vy, vc, _ = expected(np.asarray(visits))
        np.testing.assert_allclose(device.data, np.column_stack((visits, vy)))
        np.testing.assert_allclose(device.constraint_data, vc)

    py, pc, pf = expected(opt.population_X)
    np.testing.assert_allclose(opt.population_Y, -py)
    np.testing.assert_allclose(opt.population_C, pc)
    np.testing.assert_array_equal(opt.population_feasible, pf)
    np.testing.assert_array_equal(opt.population_status, np.where(pf, "ok", "infeasible"))


def test_legacy_epics_movement_config_rejected_before_transport(tmp_path, monkeypatch):
    monkeypatch.setattr(epics, "_load_epics", lambda: pytest.fail("Unexpected EPICS import"))
    cfg = task_config(tmp_path, "epics", "distance")
    cfg.backend.kwargs["movement_policy"] = {"order": "distance", "axes": {"A:SP": {}, "B:SP": {}}}
    with pytest.raises(ValueError, match="Online movement supports"):
        run_task(cfg)


class LinkedMemory(SimulatedEpics):
    """Memory-only setpoints and independently biased readbacks for the V1.6 matrix."""

    def __init__(self, link="delta_link"):
        super().__init__()
        self.follower = 2. if link == "delta_link" else 0.
        self.readbacks = []
        self.bias = 1e-7
        self.sampled_follower = []

    def write(self, names, values):
        super().write(names[:2], values[:2])
        if len(names) == 3:
            self.write_one(names[2], values[2])

    def write_one(self, name, value):
        assert name == "L:SP"
        self.follower = float(value)

    def read(self, names):
        if names in (["A:RB", "B:RB"], ["L:RB"]):
            self.readbacks.append(tuple(names))
            values = self.position if len(names) == 2 else [self.follower]
            return [v + (self.bias if self.writes else 0.) for v in values]
        self.sampled_follower.append(self.follower)
        return super().read(names)

    def load(self):
        return super().load()[0], self.write_one, self.write, self.read


def memory_device(tmp_path, monkeypatch, check, link="delta_link"):
    memory = LinkedMemory(link)
    monkeypatch.setattr(epics, "_load_epics", memory.load)
    cfg = task_config(tmp_path, "epics", "original")
    links = (dict(links=[dict(source_index=0, target_pv="L:SP",
                             target_readback_pv="L:RB", scale=-2.)])
             if link == "delta_link" else dict(pvlinks=[(0, "L:SP")]))
    cfg.backend.kwargs.update(readback_check=check, write_policy=link, write_policy_kwargs=links)
    device = build_backend(cfg)
    np.testing.assert_array_equal(device.init_knob_value(), [0., 0.])
    assert len(memory.readbacks) == (2 if link == "delta_link" else 1)
    memory.readbacks.clear()
    return memory, device


@pytest.mark.parametrize("check", [False, True])
@pytest.mark.parametrize("mode", [None, "monitor", "fixed_distance", "fixed_direction"])
def test_v16_readback_matrix(tmp_path, monkeypatch, original_run, mode, check):
    memory, device = memory_device(tmp_path, monkeypatch, check)

    def vectorized(x):
        # Off has no movement dispatcher. Serialize only for the single-point device API.
        rows = [device.evaluate_with_constraints(row) for row in np.atleast_2d(x)]
        return tuple(np.vstack(column) for column in zip(*rows, strict=True))

    cfg = task_config(tmp_path, "offline", mode,
                      func=device.evaluate_with_constraints if mode else vectorized)
    if mode is None:
        del cfg.backend.kwargs["movement_policy"]
    run = run_task(cfg)
    opt = run.optimizer
    for field in ("history_X", "history_Y", "history_C", "hypervolume_history",
                  "population_X", "population_Y", "population_C"):
        np.testing.assert_allclose(getattr(opt, field), getattr(original_run, field))
    y, c, feasible = expected(opt.history_X)
    np.testing.assert_allclose(-opt.history_Y, y)
    np.testing.assert_allclose(opt.history_C, c)
    np.testing.assert_array_equal(opt.history_feasible, feasible)
    np.testing.assert_array_equal(opt.history_status, np.where(feasible, "ok", "infeasible"))
    np.testing.assert_allclose(np.loadtxt(tmp_path / "history.dat"),
                               np.column_stack((opt.history_X, y, c, feasible)), atol=5.1e-7)
    assert len(opt.history_X) == len(memory.samples) == 16
    assert memory.readbacks == ([("A:RB", "B:RB"), ("L:RB",)] * 16 if check else [])
    np.testing.assert_array_equal(memory.samples, memory.writes)
    np.testing.assert_allclose(memory.sampled_follower, 2 - 2 * np.asarray(memory.writes)[:, 0])
    if mode is None:
        assert run.backend.movement is None
        assert not (tmp_path / "None.jsonl").exists()
        np.testing.assert_array_equal(memory.writes, opt.history_X)
    else:
        session = run.backend.movement
        events = [json.loads(line) for line in session.log_path.read_text().splitlines()]
        plans = [e for e in events if e["event"] == "plan"]
        assert [len(e["order"]) for e in plans] == [8, 4, 4]
        assert all(e["mode"] == mode and e["order"][-1] == len(e["order"]) - 1 for e in plans)
        planned = np.vstack([np.array(e["targets"])[e["order"]] for e in plans])
        np.testing.assert_array_equal(planned, memory.writes)
        np.testing.assert_array_equal([e["after"] for e in events if e["event"] == "arrived"], planned)
        assert session.summary()["completed"] == 16
        assert (not np.array_equal(planned, opt.history_X)) == (mode != "monitor")
    device.restore_initial()
    assert memory.position == [0., 0.] and memory.follower == 2.


@pytest.mark.parametrize("link", ["delta_link", "equal"])
@pytest.mark.parametrize("check", [False, True])
def test_v16_linked_setpoint_planning_and_restore(tmp_path, monkeypatch, link, check):
    from gotacc.interfaces.movement import MovementSession, MovementError
    from gotacc.interfaces.movement_planning import build_movement_policy

    memory, device = memory_device(tmp_path, monkeypatch, check, link)
    names = ["A:SP", "B:SP", "L:SP"]
    axes = {n: dict(direction="up") for n in names}
    axes["L:SP"]["max_step"] = 1.5
    policy = build_movement_policy(names, dict(order="fixed_direction", axes=axes))

    def project(x):
        linked = device.preview_linked_setpoints(x)
        return np.r_[x, linked[0]["value"] if link == "delta_link" else x[0]]

    session = MovementSession(policy, lambda: [*memory.position, memory.follower],
                              project, tmp_path / "links.jsonl")

    def sample(x):
        with session.move(x, "evaluate"):
            return device.evaluate_with_constraints(x)

    with pytest.raises(MovementError, match="L:SP"):
        session.evaluate_batch([[2, 0]], sample)
    assert not memory.writes
    points = np.array([[.5, .5], [0, 0], [.5, .5], [.6, -.1]])
    y, c = session.evaluate_batch(points, sample)
    ey, ec, _ = expected(points)
    np.testing.assert_allclose(y, ey)
    np.testing.assert_allclose(c, ec)
    actual = np.column_stack((memory.writes, memory.sampled_follower))
    expected_stats = policy.statistics([0, 0, 2 if link == "delta_link" else 0], actual)
    assert session.summary()["axes"]["L:SP"] == expected_stats["axes"]["L:SP"]
    if check:
        memory.bias = .1
        with pytest.raises(RuntimeError, match="Readback check failed"):
            session.evaluate_batch([[.5, .5]], sample)
        assert len(memory.samples) == session.completed == 4
        assert json.loads(session.log_path.read_text().splitlines()[-1])["event"] == "batch_failed"
    device.restore_initial()
    assert memory.position == [0., 0.]
    assert memory.follower == (2. if link == "delta_link" else 0.)
