"""Tracking contracts, manual submission and versioned VM publication without EPICS."""
from dataclasses import replace
from types import SimpleNamespace
from unittest.mock import Mock
import time

import pytest

from half_linac.src.shared.digital_shadow.beam_state import (
    BeamBoundary, BeamParticles, BeamProvenance, BeamReference, BeamState6D, save_beam_state,
)
from half_linac.src.shared.elegant_backend import VmPublishPlan
from half_linac.src.shared.runtime_state import read_runtime_state, write_runtime_state
from half_linac.src.virtual_machine.common import start_VM
from half_linac.src.virtual_machine.tracking import chain, jobs
from half_linac.src.virtual_machine.tracking.diagnostics import Channel, publish_readings
from half_linac.src.virtual_machine.workbench_data import input_version


def port(name):
    return chain.Port(BeamBoundary(name, "test", "a" * 64, "MAIN", name, 1, "entrance"), "test clock", "particles")


class Adapter:
    def __init__(self, entrance=None, exit=None, diagnostics=()):
        self.ports = chain.Capabilities(entrance, exit, frozenset(diagnostics))
        self.calls = 0

    def describe(self, spec, config, runtime):
        return self.ports

    def fingerprint(self, stage, settings, context):
        return settings

    def run(self, stage, context, directory, settings, beam):
        self.calls += 1
        if self.ports.exit:
            if beam is None:
                state = BeamState6D(self.ports.exit.boundary, BeamReference(10, 0, "test clock", "bunch", "design"),
                                    BeamProvenance("synthetic", "VM fixture"), BeamParticles([[0] * 6], [1]), -1e-12)
            else:
                state = replace(self.ports.entrance.check(beam), boundary=self.ports.exit.boundary)
            return chain.Output(beam=save_beam_state(state, directory / "beam.json"))
        return chain.Output(readings={("BPM", "x", "m"): 0.001}, workbench={"screens": {}, "curves": {}, "elements": []})


def spec(kind, start, end):
    return {"kind": kind, "start": start, "end": end}


def test_handoff_summary_preserves_weighted_rms_and_units():
    particles = BeamParticles([[0, 0, -0.002, 0, 0, 0], [0.004, 0, 0.006, 0, 0, 0]], [1, 3])
    beam = BeamState6D(port("P").boundary, BeamReference(114, 0, "test clock", "bunch", "design"),
                       BeamProvenance("synthetic", "VM fixture"), particles, -2.5e-10)
    summary = chain.handoff_summary(beam)
    assert summary["boundary"] == "P"
    assert summary["p_ref_mev_c"] == 114 and summary["charge_magnitude_pc"] == pytest.approx(250)
    assert summary["sigma_x_mm"] == pytest.approx(3 ** 0.5)
    assert summary["sigma_y_mm"] == pytest.approx(2 * 3 ** 0.5)
    assert summary.pop("macroparticles") == 2
    assert chain.handoff_summary(beam.as_moments()) == summary


def test_configuration_replaces_both_engines_and_inserts_third_stage(tmp_path):
    first, second = port("EXIT_A"), port("EXIT_B")
    registry = {"original": Adapter(exit=first), "source": Adapter(exit=first),
                "middle": Adapter(first, second), "direct": Adapter(first, diagnostics=("bpm",)),
                "terminal": Adapter(second, diagnostics=("bpm",))}
    ctx = chain.Context(None, {})
    for index, stages in enumerate([
        [spec("original", "gun", "EXIT_A"), spec("direct", "EXIT_A", "end")],
        [spec("source", "gun", "EXIT_A"), spec("middle", "EXIT_A", "EXIT_B"), spec("terminal", "EXIT_B", "end")],
        [spec("standalone", "gun", "end")],
    ]):
        registry["standalone"] = Adapter(diagnostics=("bpm",))
        pipeline = chain.Chain({"stages": stages}, None, ["bpm"], loader=registry.__getitem__)
        out = pipeline.run(ctx, tmp_path / str(index), {})
        publisher = Mock()
        assert publish_readings(publisher, [Channel("BPM", "x", "m", 1.2, "bpm", "TEST:X")], out.readings)["bpm"]
        publisher.publish_value.assert_called_once_with("TEST:X", 0.001, label="BPM/x")
    assert all(adapter.calls == 1 for adapter in registry.values())


@pytest.mark.parametrize("change", ["plane", "clock", "representation", "units", "diagnostics"])
def test_incompatible_chain_rejected_before_engines_start(change):
    exit = port("P")
    entrance = {"plane": port("Q"), "clock": replace(exit, clock="other"),
                "representation": replace(exit, representation="moments"),
                "units": replace(exit, units=("mm",) * 6)}.get(change, exit)
    adapters = {"a": Adapter(exit=exit), "b": Adapter(entrance, diagnostics=("rms",))}
    required = ["bpm" if change == "diagnostics" else "rms"]
    with pytest.raises(ValueError, match="Incompatible|diagnostic"):
        chain.Chain({"stages": [spec("a", "gun", "P"), spec("b", "P", "end")]}, None, required, loader=adapters.__getitem__)
    assert not any(a.calls for a in adapters.values())


@pytest.fixture
def setup_jobs(tmp_path):
    stages = [spec("source", "gun", "P"), spec("terminal", "P", "end")]
    config = {"line": "MAIN", "stages": stages}
    runtime = SimpleNamespace(vm=SimpleNamespace(runtime_json=tmp_path / "live.json"),
                              profile=SimpleNamespace(workflows={"virtual_machine": {"tracking_chain": config}}))
    registry = {"source": Adapter(exit=port("P")), "terminal": Adapter(port("P"), diagnostics=("workbench",))}
    state = {"lattice": {"Q": {"NAME": "Q", "TYPE": "QUAD", "K1": "1"},
                         "MAIN": {"NAME": "MAIN", "TYPE": "LINE", "LINE": "Q"}}, "usedline": ["Q"]}
    write_runtime_state(runtime.vm.runtime_json, state)
    manager = jobs.TrackingJobs(runtime, VmPublishPlan(), loader=registry.__getitem__)
    yield manager, registry, state
    manager.close()


def prepare(manager, values):
    token = jobs.submit(manager.runtime, {"0": values})
    path = manager.runtime.vm.runtime_json
    manager.poll(read_runtime_state(path))
    manager.future.result(timeout=5)
    manager.poll(read_runtime_state(path))
    assert manager.candidate["id"] == token
    return manager.candidate


def test_cache_reuse_rebuild_and_concurrent_settings(setup_jobs):
    manager, registry, initial = setup_jobs
    live = manager.runtime.vm.runtime_json
    first = prepare(manager, {"gun": 1})
    stage, = first["stages"]
    assert stage["kind"] == "source" and stage["preparation"] == "computed"
    assert stage["handoff"]["macroparticles"] == 1
    version = input_version(initial)
    assert input_version(read_runtime_state(live)) == version
    with pytest.raises(ValueError, match="pending"):
        jobs.submit(manager.runtime, {})
    publish = Mock(return_value={"bpm": True})
    changed = read_runtime_state(live)
    changed["lattice"]["Q"]["K1"] = "2"
    write_runtime_state(live, changed)
    args = (live, version, first, publish, True, {}, {}, live.parent, time.monotonic())
    assert not start_VM._commit_frame(*args)
    publish.assert_not_called()
    current = input_version(changed)
    assert start_VM._commit_frame(live, current, first, publish, True,
                                  {"input_version": input_version(dict(changed, tracking_beam=first))},
                                  {}, live.parent, time.monotonic())
    assert read_runtime_state(live)[jobs.ACTIVE] == first
    manager.finish("Active", "")
    same = prepare(manager, {"gun": 1})
    assert same["beam"] == first["beam"] and registry["source"].calls == 1
    cached, = same["stages"]
    assert cached["preparation"] == "cached" and cached["handoff"] == stage["handoff"]
    assert read_runtime_state(live)[jobs.ACTIVE]["stages"][0]["preparation"] == "computed"
    manager.finish("Active", "")
    (manager.root / first["beam"]).write_text("{}")
    repaired = prepare(manager, {"gun": 1})
    assert registry["source"].calls == 2 and repaired["beam"] != first["beam"]
    assert repaired["stages"][0]["preparation"] == "computed"
    manager.finish("Active", "")
    assert prepare(manager, {"gun": 2})["key"] != first["key"]
    assert registry["source"].calls == 3


@pytest.mark.parametrize("stale", ["cancel", "reroute", "failure"])
def test_pending_job_never_replaces_last_beam_on_failure_or_cancel(setup_jobs, stale):
    manager, registry, state = setup_jobs
    live = manager.runtime.vm.runtime_json
    state[jobs.ACTIVE] = {"id": "previous"}
    write_runtime_state(live, state)
    candidate = prepare(manager, {})
    if stale == "cancel":
        jobs.clear_request(live, candidate["id"])
    elif stale == "reroute":
        changed = read_runtime_state(live)
        changed["usedline"] = []
        write_runtime_state(live, changed)
    publish = Mock(return_value={"rms": False})
    args = (live, input_version(state), candidate, publish, True, {}, {}, live.parent, time.monotonic())
    if stale == "failure":
        with pytest.raises(RuntimeError, match="incomplete"):
            start_VM._commit_frame(*args)
    else:
        assert not start_VM._commit_frame(*args)
        publish.assert_not_called()
        manager.poll(read_runtime_state(live))
        assert manager.candidate is None
    if stale == "reroute":
        assert jobs.ACTIVE not in read_runtime_state(live)
    else:
        assert read_runtime_state(live)[jobs.ACTIVE]["id"] == "previous"
    assert not (live.parent / "result.json").exists()


def test_cancel_running_job_and_submit_again(setup_jobs):
    from threading import Event

    manager, registry, _ = setup_jobs
    live = manager.runtime.vm.runtime_json
    started = Event()
    normal = registry["source"].run

    def slow(stage, context, directory, settings, beam):
        started.set()
        assert manager.cancel.wait(timeout=5)
        assert context.stopped()
        raise InterruptedError("cancelled")

    registry["source"].run = slow
    token = jobs.submit(manager.runtime, {})
    manager.poll(read_runtime_state(live))
    assert started.wait(timeout=3)
    jobs.clear_request(live, token)
    manager.poll(read_runtime_state(live))
    with pytest.raises(InterruptedError):
        manager.future.result(timeout=3)
    manager.poll(read_runtime_state(live))
    assert read_runtime_state(manager.root / "status.json")["phase"] == "Cancelled"
    assert jobs.ACTIVE not in read_runtime_state(live)
    registry["source"].run = normal
    manager.poll(read_runtime_state(live))
    assert prepare(manager, {})["id"] != token


def test_replacing_only_middle_stage_reuses_source(setup_jobs):
    manager, registry, initial = setup_jobs
    b = port("B")
    registry["middle"] = Adapter(port("P"), b)
    registry["terminal"] = Adapter(b, diagnostics=("workbench",))
    manager.config["stages"][1:] = [spec("middle", "P", "B"), spec("terminal", "B", "end")]
    prepare(manager, {"gun": 1})
    manager.finish("Active", "")
    jobs.submit(manager.runtime, {"0": {"gun": 1}, "1": {"quad": 2}})
    manager.poll(read_runtime_state(manager.runtime.vm.runtime_json))
    manager.future.result(timeout=3)
    manager.poll(read_runtime_state(manager.runtime.vm.runtime_json))
    assert registry["source"].calls == 1
    assert registry["middle"].calls == 2
    assert [stage["preparation"] for stage in manager.candidate["stages"]] == ["cached", "computed"]
    assert [stage["handoff"]["boundary"] for stage in manager.candidate["stages"]] == ["P", "B"]
    assert manager.verify(manager.chain(initial), manager.candidate).is_file()


def test_unconfirmed_ca_put_blocks_frame_activation(monkeypatch):
    from half_linac.src.shared.elegant_backend import publisher
    monkeypatch.setattr(publisher, "caput", lambda *args, **kwargs: -1)
    targets = [Channel("BPM", "x", "m", 0.25, "bpm", "TEST:X")]
    assert publish_readings(publisher.VmPublisher(), targets, {targets[0].key: 0.002}) == {"bpm": False}


def test_resource_defaults_frozen_on_submit(setup_jobs, tmp_path, monkeypatch):
    manager, _, _ = setup_jobs
    spec = manager.config["stages"][0]
    before = chain.chain_signature(manager.config)
    spec["resources"] = {"library": "$VM_FIXTURE_LIB",
                         "benchmark": {"env": "VM_FIXTURE_BENCHMARK", "default": "models/p0"}}
    monkeypatch.setattr(chain, "repo_root", lambda: tmp_path)
    monkeypatch.delenv("VM_FIXTURE_BENCHMARK", raising=False)
    assert chain.resolve_settings(spec)["benchmark"] == str(tmp_path / "models/p0")
    monkeypatch.setenv("VM_FIXTURE_BENCHMARK", str(tmp_path / "override"))
    assert chain.resolve_settings(spec)["benchmark"] == str(tmp_path / "override")
    monkeypatch.setenv("VM_FIXTURE_LIB", str(tmp_path / "first"))
    jobs.submit(manager.runtime, {"0": {"benchmark": str(tmp_path / "selected")}})
    monkeypatch.setenv("VM_FIXTURE_LIB", str(tmp_path / "second"))
    saved = read_runtime_state(manager.runtime.vm.runtime_json)[jobs.PENDING]["settings"]["0"]
    assert saved == {"benchmark": str(tmp_path / "selected"), "library": str(tmp_path / "first")}
    assert chain.chain_signature(manager.config) == before


def test_resource_overrides_resolve_before_worker_changes_directory(setup_jobs, tmp_path, monkeypatch):
    manager, _, _ = setup_jobs
    manager.config["stages"][0]["resources"] = {"library": "unused", "benchmark": "unused"}
    monkeypatch.setattr(chain, "repo_root", lambda: tmp_path)
    monkeypatch.setenv("TEST_BENCHMARK", str(tmp_path / "bench"))
    jobs.submit(manager.runtime, {"0": {"library": "resources/lib", "benchmark": "$TEST_BENCHMARK", "gun": 82.5}})
    monkeypatch.delenv("TEST_BENCHMARK")
    saved = read_runtime_state(manager.runtime.vm.runtime_json)[jobs.PENDING]["settings"]["0"]
    assert saved == {"library": str(tmp_path / "resources/lib"), "benchmark": str(tmp_path / "bench"), "gun": 82.5}


def test_unrepeatable_stage_never_uses_cached_result(setup_jobs):
    manager, registry, _ = setup_jobs
    registry["source"].fingerprint = lambda *args: None
    first = prepare(manager, {})
    manager.finish("Active", "")
    second = prepare(manager, {})
    assert first["beam"] != second["beam"] and registry["source"].calls == 2


def test_status_tracks_job_times_frozen_settings_and_both_stage_directories(setup_jobs):
    from datetime import datetime
    manager, _, state = setup_jobs
    first = prepare(manager, {'gun': 1})
    status = read_runtime_state(manager.root / 'status.json')
    assert status['id'] == first['id']
    assert status['settings'] == first['settings']
    assert status['chain'] == chain.chain_signature(manager.config)
    assert datetime.fromisoformat(status['started_at']) <= datetime.fromisoformat(status['updated_at'])
    assert (manager.root.parent / status['directories'][0]).is_dir()
    archive = manager.root.parent / 'runs/downstream'
    archive.mkdir(parents=True)
    manager.downstream_started(archive)
    manager.finish('Failed', 'Downstream error')
    ended = read_runtime_state(manager.root / 'status.json')
    assert ended['directories'][-1] == 'runs/downstream'
    assert ended['started_at'] == status['started_at']
    assert datetime.fromisoformat(ended['finished_at']) >= datetime.fromisoformat(ended['started_at'])
    assert jobs.ACTIVE not in read_runtime_state(manager.runtime.vm.runtime_json)
    cached = prepare(manager, {'gun': 1})
    reused = read_runtime_state(manager.root / 'status.json')
    assert reused['id'] == cached['id'] != first['id']
    assert 'runs/downstream' not in reused['directories']
    assert str((manager.root / first['stages'][0]['directory']).relative_to(manager.root.parent)) in reused['directories']
