"""Native EPICS tasks. No CA sockets, hardware, or worker threads."""
import json
from pathlib import Path

import numpy as np
import pytest

pytest.importorskip("PyQt5")

from experiments.movement_v17.verify import verify_rows, visit_order
from experiments.movement_v20b.verify import BATCHES, FIELDS, MODES, MemoryVM
from experiments.movement_v20c.verify import exercise, studio_task, task_config
from gotacc.configs.loader import load_task_config
from gotacc.gui.services.task_service import TaskService
from gotacc.gui.workers.engine_worker import EngineWorker
from gotacc.interfaces import epics, factory
from gotacc.interfaces.movement import InitialPlanRejected
from gotacc.runners import task_runner


@pytest.fixture
def memory(monkeypatch):
    monkeypatch.setattr(epics, "_load_epics", lambda: pytest.fail("Unexpected EPICS import"))
    return MemoryVM()


@pytest.mark.parametrize("mode", MODES)
def test_online_project_export_and_archived_run(tmp_path, memory, monkeypatch, mode):
    pytest.importorskip("yaml")
    limits = [1., 1.05]
    task = studio_task(tmp_path, memory, limits, mode, True)
    task.pop("run_archive_dir")
    project = tmp_path / "project.json"
    TaskService.export_task_json(task, project)
    loaded = json.loads(project.read_text())
    assert loaded == task
    path = tmp_path / "export.yaml"
    TaskService.export_task_config(loaded, path)
    assert path.read_text() == TaskService.to_preview_text(loaded)
    cfg = load_task_config(path)
    kw = cfg.backend.kwargs
    assert "variable_names" not in kw
    assert ("movement_log" in kw) == (mode != "off")
    assert kw.get("movement_policy") == task["machine"].get("movement_policy")
    monkeypatch.setattr(epics, "_load_epics", memory.load)
    factory.build_backend(cfg)
    assert not memory.reads and not memory.writes
    if mode != "fixed_direction":
        return

    root = Path(TaskService.create_run_archive(loaded)["run_archive_dir"])
    first, second, write, read = memory.load()
    rows = []

    def publish(names, values):
        write(names, values)
        position = memory.position()
        rows.append(np.r_[position, memory.track(position)])

    monkeypatch.setattr(epics, "_load_epics", lambda: (first, second, publish, read))
    run = task_runner.run_task(load_task_config(root / "task_config.yaml"))
    visits = visit_order(root, mode, BATCHES)
    verify_rows(run.optimizer, visits, np.asarray(rows), memory.initial, limits)
    np.testing.assert_array_equal(memory.position(), rows[-1][:3])
    run.backend.restore_initial()
    np.testing.assert_array_equal(memory.position(), memory.initial)


@pytest.fixture(scope="module")
def control(tmp_path_factory):
    return exercise(tmp_path_factory.mktemp("off") / "gui", MemoryVM(), [1., 1.05], "gui", "off", False)[0]


@pytest.mark.parametrize("mode", MODES)
@pytest.mark.parametrize("check", [False, True])
def test_native_dispatch_and_pv_contract(tmp_path, memory, control, mode, check):
    saved = []
    for entry in (["gui"] if mode == "off" else ["gui", "script"]):
        memory.writes.clear()
        memory.reads.clear()
        path = tmp_path / entry
        opt, summary = exercise(path, memory, [1., 1.05], entry, mode, check)
        for field in FIELDS:
            np.testing.assert_array_equal(getattr(opt, field), getattr(control, field))
        visits = np.loadtxt(path / "visits.dat")
        np.testing.assert_array_equal(memory.writes[:-1], visits[:, 1:4])
        np.testing.assert_array_equal(memory.writes[-1], memory.initial)
        assert summary["reordered"] == (11 if mode.startswith("fixed_") else 0)
        saved.append(visits)
        # Readbacks are independent of the setpoint reads used for movement.
        rb = [("A:RB", "B:RB"), ("L:RB",)]
        sp = tuple(memory.names[:3])
        samples = [("F", "G", "C", "D")]
        assert [r for r in memory.reads if r != sp] == rb + ((rb if check else []) + samples) * 16
        assert memory.reads.count(sp) == (0 if mode == "off" else 3 + 2 * 16)
        assert (path / "movement.jsonl").exists() == (mode != "off")
    np.testing.assert_array_equal(saved[0], saved[-1])


@pytest.mark.parametrize("bad", [
    "equal", "set_best", "wrong_optimizer", "legacy", "missing_follower", "bad_link", "alias",
    "missing_readback", "reused_readback", "negative_tol", "vector_length", "nonfinite_tol", "same_log",
    "blank_readback", "padded_setpoint",
])
def test_native_rejects_incompatible_task_before_transport(tmp_path, memory, bad):
    cfg = task_config(studio_task(tmp_path, memory, [1., 1.05], "fixed_distance", True))
    kw = cfg.backend.kwargs
    link = kw["write_policy_kwargs"]["links"][0]
    if bad == "equal":
        kw.update(write_policy="equal", write_policy_kwargs=dict(pvlinks=[(0, "L:SP")]))
    elif bad == "set_best":
        cfg.runtime.set_best = True
    elif bad == "wrong_optimizer":
        cfg.optimizer.name = "mggpo"
    elif bad == "legacy":
        kw["movement_policy"]["order"] = "direction"
    elif bad == "missing_follower":
        del kw["movement_policy"]["axes"]["L:SP"]
    elif bad == "bad_link":
        link["source_index"] = 2
    elif bad == "alias":
        link["target_pv"] = "A:SP"
    elif bad == "missing_readback":
        kw.pop("knob_readback_pvnames")
    elif bad == "reused_readback":
        link["target_readback_pv"] = "A:RB"
    elif bad == "blank_readback":
        kw["knob_readback_pvnames"][0] = "  "
    elif bad == "padded_setpoint":
        kw["knobs_pvnames"][0] = " A:SP"
        axes = kw["movement_policy"]["axes"]
        axes[" A:SP"] = axes.pop("A:SP")
    elif bad == "same_log":
        kw["movement_log"] = kw["log_path"]
    else:
        kw["readback_tol"] = dict(negative_tol=-1, vector_length=[1.], nonfinite_tol=np.nan)[bad]
    with pytest.raises(ValueError):
        factory.build_backend(cfg)
    assert not memory.reads and not memory.writes


@pytest.mark.parametrize("single,filename", [
    (True, "history.dat"), (True, "history_best.dat"), (True, "history_meta.txt"),
    (False, "history.dat"), (False, "history_hypervolume.dat"), (False, "history_pareto.dat"),
])
def test_movement_log_cannot_overwrite_history_outputs(tmp_path, memory, single, filename):
    task = studio_task(tmp_path, memory, [1., 1.05], "fixed_direction", False, single=single)
    cfg = task_config(task)
    target = tmp_path / filename
    target.write_text("existing data")
    cfg.backend.kwargs["movement_log"] = str(target)
    with pytest.raises(ValueError, match=r"movement_log.*runtime.history_path") as error:
        task_runner.run_task(cfg)
    assert filename in str(error.value)
    assert target.read_text() == "existing data"
    assert not memory.reads and not memory.writes


@pytest.mark.parametrize("link", ["symlink", "hardlink"])
def test_worker_rejects_movement_log_alias_before_transport(tmp_path, memory, link):
    task = studio_task(tmp_path, memory, [1., 1.05], "monitor", False)
    history = tmp_path / "history.dat"
    history.write_text("existing data")
    log = tmp_path / "movement.jsonl"
    if link == "symlink":
        log.symlink_to(history)
    else:
        log.hardlink_to(history)
    worker = EngineWorker(task)
    errors = []
    worker.sig_error.connect(errors.append)
    worker.run()
    assert len(errors) == 1 and "movement_log conflicts with runtime.history_path" in errors[0]
    assert not memory.reads and not memory.writes
    assert history.read_text() == "existing data"


def test_default_online_movement_log_conflicts_with_plot(tmp_path, memory):
    cfg = task_config(studio_task(tmp_path, memory, [1., 1.05], "monitor", False))
    kw = cfg.backend.kwargs
    del kw["movement_log"]
    cfg.runtime.plot_convergence = True
    cfg.runtime.plot_path = str(Path(kw["log_path"]).with_suffix(".movement.jsonl"))
    with pytest.raises(ValueError, match=r"movement_log.*runtime.plot_path"):
        factory.build_backend(cfg)
    assert not memory.reads and not memory.writes


@pytest.mark.parametrize("entry", ["script", "gui"])
@pytest.mark.parametrize("case", ["reject", "missing_sp", "lost_sp", "frozen", "timeout"])
def test_native_failure_recovery(tmp_path, memory, monkeypatch, entry, case):
    task = studio_task(tmp_path, memory, [1., 1.05], "fixed_direction", case == "frozen")
    if case == "reject":
        task["machine"]["movement_policy"]["axes"]["L:SP"]["max_step"] = 1e-6
    first, second, write, read = memory.load()

    def read_device(names):
        if names == memory.names[:3]:
            if case == "missing_sp" or (case == "lost_sp" and memory.writes):
                raise RuntimeError("setpoint unavailable")
        elif names == ["L:RB"] and case == "frozen":
            return [memory.initial[-1]]
        elif names == memory.names[3:7]:
            if case == "timeout" and len(memory.writes) == 2:
                raise TimeoutError("diagnostic timeout")
            memory.track(memory.position())
        return read(names)

    monkeypatch.setattr(epics, "_load_epics", lambda: (first, second, write, read_device))
    expected = dict(reject="max_step", missing_sp="setpoint unavailable", lost_sp="setpoint unavailable",
                    frozen="Linked PV readback check failed", timeout="diagnostic timeout")[case]
    if entry == "script":
        kind = dict(reject=InitialPlanRejected, timeout=TimeoutError).get(case, RuntimeError)
        with pytest.raises(kind, match=expected):
            task_runner.run_task(task_config(task))
    else:
        worker = EngineWorker(task)
        errors, live = [], []
        worker.sig_error.connect(errors.append)
        worker.sig_evaluation.connect(live.append)
        worker.run()
        assert len(errors) == 1 and expected in errors[0]
        assert len(live) == int(case == "timeout")
    assert len(memory.writes) == dict(reject=0, missing_sp=0, lost_sp=2, frozen=2, timeout=3)[case]
    np.testing.assert_array_equal(memory.position(), memory.initial)
    events = [json.loads(line) for line in (tmp_path / "movement.jsonl").read_text().splitlines()]
    assert events[-1]["event"] == "batch_failed"
    assert sum(e["event"] == "arrived" for e in events) == int(case == "timeout")


@pytest.mark.parametrize("abort", [False, True])
def test_native_stop_or_abort_after_first_visit(tmp_path, memory, monkeypatch, abort):
    task = studio_task(tmp_path, memory, [1., 1.05], "fixed_direction", False)
    one, two, write, read = memory.load()

    def publish(names, values):
        write(names, values)
        memory.track(memory.position())

    monkeypatch.setattr(epics, "_load_epics", lambda: (one, two, publish, read))
    worker = EngineWorker(task)
    finished = []
    worker.sig_finished.connect(finished.append)
    worker.sig_evaluation.connect(lambda _: worker.request_abort_restore() if abort else worker.request_stop())
    worker.run()
    assert finished[0]["state"] == ("Aborted" if abort else "Stopped")
    assert finished[0]["eval_count"] == 1
    assert len(memory.writes) == 1 + int(abort)
    assert np.array_equal(memory.position(), memory.initial) == abort


def test_independent_knobs_monitor_without_readbacks(tmp_path, memory, monkeypatch):
    task = studio_task(tmp_path, memory, [1., 1.05], "monitor", False)
    task["machine"].update(write_policy="none", write_links=[])
    for row in task["machine"]["mapping"]:
        row["Readback"] = ""
    task["machine"]["movement_policy"]["axes"]["A:SP"]["max_step"] = .01
    task["algorithm"] = "BO"
    task["objective_type"] = "Single Objective"
    task["objectives"] = task["objectives"][:1]
    task["constraints"] = []
    monkeypatch.setattr(epics, "_load_epics", memory.load)
    memory.track(memory.position())
    device = factory.build_backend(task_config(task))
    device.init_knob_value()
    device.evaluate([1.1, -2., .5])
    assert device.movement.summary()["axes"]["A:SP"]["over_limit"] == 1
    assert all(":RB" not in n for group in memory.reads for n in group)
    assert len(memory.writes) == 1


def test_native_independent_distance_uses_live_start_and_preserves_snapshot(tmp_path, memory, monkeypatch):
    task = studio_task(tmp_path, memory, [1., 1.05], "fixed_distance", False)
    task["machine"].update(write_policy="none", write_links=[])
    first, second, write, read = memory.load()

    def publish(names, values):
        write(names, values)
        memory.track(memory.position())

    monkeypatch.setattr(epics, "_load_epics", lambda: (first, second, publish, read))
    cfg = task_config(task)
    device = factory.build_backend(cfg)
    session = task_runner.task_movement(cfg, device)
    callback = session.bind(task_runner.select_evaluator(cfg, device))
    snapshot = device.init_knob_value()
    memory.values["A:SP"] = 1.09
    start = memory.position()
    points = np.array([[.98, -2., .5], [1.08, -2., .5], [.95, -2., .5]])
    callback(points)
    plan = json.loads(session.log_path.read_text().splitlines()[0])
    np.testing.assert_array_equal(plan["start"], start)
    assert plan["order"] == [1, 0, 2]
    np.testing.assert_array_equal(memory.writes, points[plan["order"]])
    device.restore_initial()
    np.testing.assert_array_equal(memory.position(), snapshot)
    assert session.completed == 3


@pytest.mark.parametrize("after_write", [False, True])
def test_native_script_interrupt_respects_first_move_boundary(tmp_path, memory, monkeypatch, after_write):
    cfg = task_config(studio_task(tmp_path, memory, [1., 1.05], "fixed_direction", False))
    first, second, write, read = memory.load()

    def interrupt(names):
        if names == (memory.names[3:7] if after_write else memory.names[:3]):
            raise KeyboardInterrupt
        return read(names)

    monkeypatch.setattr(epics, "_load_epics", lambda: (first, second, write, interrupt))
    with pytest.raises(KeyboardInterrupt):
        task_runner.run_task(cfg)
    assert len(memory.writes) == (2 if after_write else 0)
    np.testing.assert_array_equal(memory.position(), memory.initial)
