"""Exercise both dispatch entry points without starting an IOC or loading pyepics."""
import json

import numpy as np
import pytest

pytest.importorskip("PyQt5")
from experiments.movement_v20b.verify import FIELDS, MODES, MemoryVM, Trial, exercise
from gotacc.interfaces import epics


@pytest.fixture
def memory(monkeypatch):
    def forbidden():
        pytest.fail("The test must not load the EPICS transport")

    monkeypatch.setattr(epics, "_load_epics", forbidden)
    return MemoryVM()


@pytest.mark.parametrize("check", [False, True])
@pytest.mark.parametrize("mode", MODES)
def test_worker_and_script_match_with_projected_link(tmp_path, memory, mode, check):
    limits = [1., 1.05]
    snapshots = []
    for entry in ("script", "gui"):
        memory.writes.clear()
        memory.reads.clear()
        path = tmp_path / entry
        opt, result = exercise(path, memory, limits, entry, mode, check)
        assert result["checks"] == (16 if check else 0)
        assert 0 < result["feasible"] < 16
        rb = [("A:RB", "B:RB"), ("L:RB",)]
        sample = [("F", "G", "C", "D")]
        assert memory.reads == rb + ((rb if check else []) + sample) * 16
        visits = np.loadtxt(path / "visits.dat")
        np.testing.assert_array_equal(memory.writes[:-1], visits[:, 1:4])
        np.testing.assert_array_equal(memory.writes[-1], memory.initial)
        order = visits[:, 0].astype(int)
        np.testing.assert_array_equal(order[[7, 11, 15]], [7, 11, 15])
        assert (order != np.arange(16)).any() == mode.startswith("fixed_")
        snapshots.append((opt, visits))
    for field in FIELDS:
        np.testing.assert_array_equal(getattr(snapshots[0][0], field), getattr(snapshots[1][0], field))
    np.testing.assert_array_equal(snapshots[0][1], snapshots[1][1])


@pytest.mark.parametrize("entry,fault", [
    (entry, fault) for entry in ("script", "gui") for fault in ("reject", "frozen", "timeout")
] + [("gui", "stop"), ("gui", "abort")])
def test_error_stop_and_abort_write_counts(tmp_path, memory, entry, fault):
    result = exercise(tmp_path / entry, memory, [1., 1.05], entry, "fixed_direction",
                      fault == "frozen", fault)
    # Only Stop needs a cleanup write after inspecting the final position.
    assert len(memory.writes) == result["attempts"] + result["restores"] + int(fault == "stop")
    np.testing.assert_array_equal(memory.position(), memory.initial)
    assert memory.reads.count(("F", "G", "C", "D")) == result["completed"]
    if fault == "reject":
        assert memory.writes == []
    elif fault == "frozen":
        assert memory.reads == [("A:RB", "B:RB"), ("FROZEN",)] * 2
    elif fault in ("stop", "abort"):
        assert result["restores"] == int(fault == "abort")


def test_active_setpoint_and_saved_baseline_are_separate(tmp_path, memory, monkeypatch):
    trial = Trial(tmp_path, memory, [1., 1.05], "fixed_distance", False, None)
    trial.build_fixture(trial.config)
    monkeypatch.setattr(trial.device, "_sample_outputs", trial.publish)
    trial.init_knob_value()
    baseline = trial.export_write_policy_state()
    memory.values.update({"A:SP": 1.09, "L:SP": .46})
    start = memory.position()
    callback = trial.movement.bind(trial.evaluate_with_constraints)
    points = np.array([[.98, -2.], [1.08, -2.], [.95, -2.]])
    callback(points)
    plan = json.loads(trial.movement.log_path.read_text().splitlines()[0])
    np.testing.assert_array_equal(plan["start"], start)
    assert plan["order"] == [1, 0, 2]
    np.testing.assert_array_equal(np.array(plan["targets"])[:, 2], .5 - .5 * (points[:, 0] - 1))
    assert trial.export_write_policy_state() == baseline
    trial.restore_initial()
    np.testing.assert_array_equal(memory.position(), memory.initial)


@pytest.mark.parametrize("mode", MODES[1:])
def test_experiment_does_not_enable_online_execution(tmp_path, memory, mode):
    trial = Trial(tmp_path, memory, [1., 1.05], mode, False, None)
    cfg = trial.config
    cfg.backend.type = "epics"
    with pytest.raises(ValueError, match="offline"):
        trial.build_fixture(cfg)
    assert memory.writes == []
