"""Opt-in real P0 tracking through the production VM watcher and a loopback-only IOC."""
from contextlib import ExitStack
import csv
from copy import deepcopy
from dataclasses import replace
import json
import math
import os
from pathlib import Path
import shutil
import socket
import subprocess
import sys
import time
from types import SimpleNamespace

import pytest


def private_ca():
    with ExitStack() as stack:
        ports = []
        for _ in range(2):
            sock = stack.enter_context(socket.socket(socket.AF_INET, socket.SOCK_DGRAM))
            sock.bind(("127.0.0.1", 0))
            ports.append(str(sock.getsockname()[1]))
    os.environ.pop("EPICS_CA_NAME_SERVERS", None)
    os.environ.update(EPICS_CA_ADDR_LIST="127.0.0.1", EPICS_CA_AUTO_ADDR_LIST="NO",
                      EPICS_CAS_INTF_ADDR_LIST="127.0.0.1", EPICS_CAS_AUTO_BEACON_ADDR_LIST="NO",
                      EPICS_CAS_BEACON_ADDR_LIST="127.0.0.1", EPICS_CA_SERVER_PORT=ports[0],
                      EPICS_CAS_SERVER_PORT=ports[0], EPICS_CA_REPEATER_PORT=ports[1],
                      EPICS_CA_MAX_ARRAY_BYTES=str(64 * 1024 * 1024), HALF_LINAC_CONTROL_BACKEND="vm")


def private_runtime(directory):
    from half_linac.src.shared.machine_profile import resolve_machine_runtime
    runtime = resolve_machine_runtime("half")
    if os.environ.get("HALF_VM_ARCHIVE_FIXTURE") == "1":
        workflows = deepcopy(runtime.profile.workflows)
        workflows["virtual_machine"]["tracking_chain"]["stages"][0]["kind"] = "archive_fixture"
        runtime = replace(runtime, profile=replace(runtime.profile, workflows=workflows))
    return replace(runtime, vm=replace(runtime.vm, root=directory, runtime_json=directory / "runtime.json",
                                      bootstrap_lattice=directory / "lattice_ini.lte",
                                      bootstrap_ele=directory / "one_ini.ele"))


def install_archive_fixture():
    """Exercise the scheduler using a frozen P0 source and the real downstream adapter."""
    from half_linac.src.shared.digital_shadow.beam_state import load_beam_state_archive, save_beam_state
    from half_linac.src.virtual_machine.tracking import chain, impact_t

    def reference(settings):
        return Path(settings["benchmark"]) / "comparison/impact-elegant-offline/impact-native-entrance.json"

    def fingerprint(stage, settings, context):
        _, metadata = load_beam_state_archive(reference(settings))
        return {"particles": metadata["data"]["sha256"], "case": settings.get("case", "P0")}

    def run(stage, context, directory, settings, beam):
        gate = context.runtime.vm.root / "release-archive"
        context.progress("Waiting for archive release")
        while not gate.is_file():
            if context.stopped():
                raise InterruptedError("Archive source cancelled")
            time.sleep(0.05)
        state = stage.ports.exit.check(reference(settings))
        return chain.Output(beam=save_beam_state(state, directory / "out.json"))

    sys.modules[chain.__package__ + ".archive_fixture"] = SimpleNamespace(
        describe=impact_t.describe, fingerprint=fingerprint, run=run)


def stop(process):
    if process.poll() is None:
        process.terminate()
        try:
            process.wait(timeout=15)
        except subprocess.TimeoutExpired:
            process.kill()
            process.wait()


def check_screens(result, csv_path):
    screens = {v["name"]: v for v in result["screens"].values()}
    with csv_path.open(encoding="utf-8-sig") as source:
        rows = list(csv.DictReader(source))
    assert len(rows) == 13
    residuals = []
    for row in rows:
        screen = screens[row["screen"]]
        for axis in "xy":
            residuals.append(abs(screen["s" + axis] - float(row[f"vm_sigma_{axis}_mm"])))
    assert max(residuals) <= 1e-12, max(residuals)
    return max(residuals)


def acceptance(directory):
    private_ca()
    import epics
    from half_linac.src.shared.digital_shadow.beam_state import load_beam_state
    from half_linac.src.shared.digital_shadow.vm_capture import _ready_observation
    from half_linac.src.virtual_machine import lattice_usedline
    from half_linac.src.shared.elegant_backend import build_vm_publish_plan
    from half_linac.src.shared.machine_profile import resolve_machine_runtime
    from half_linac.src.shared.runtime_state import read_runtime_state, update_runtime_state, write_runtime_state
    from half_linac.src.virtual_machine.beam_source import bootstrap_runtime_state
    from half_linac.src.virtual_machine.tracking.diagnostics import channels
    from half_linac.src.virtual_machine.tracking.jobs import ACTIVE, submit
    from half_linac.src.virtual_machine.workbench_data import input_version, observation_dir

    reference = Path(os.environ["HALF_IMPACT_BENCHMARK"]) / "comparison/impact-elegant-offline/vm-same-working-point"
    original = resolve_machine_runtime("half").vm.bootstrap_lattice.parent
    runtime = private_runtime(directory)
    for name in ("lattice_ini.lte", "one_ini.ele", "one", "cleanUp", "Sz_5um_10mm.sdds", "Sx_5um_10mm.sdds"):
        shutil.copy2(original / name, directory / name)
    state = bootstrap_runtime_state(runtime)
    live = runtime.vm.runtime_json
    write_runtime_state(live, state)
    plan = build_vm_publish_plan(runtime.profile)
    targets = channels(plan, state)
    records = []
    esa = dict(state, usedline=lattice_usedline.expand_lattice_line(state["lattice"], "ALL_ESA"))
    both_lines = {ch.pv: ch for ch in [*targets, *channels(plan, esa)]}
    for ch in both_lines.values():
        if ch.size > 1:
            records.append(f'record(waveform,"{ch.pv}") {{field(FTVL,"DOUBLE") field(NELM,"{ch.size}")}}')
        else:
            records.append(f'record(ao,"{ch.pv}") {{}}')
    db = directory / "private.db"
    db.write_text("\n".join(records))
    workbench = observation_dir(live)
    width_pv = next(t.pv for t in targets if t.device == "PRF04" and t.name == "sigx")

    with ExitStack() as stack:
        log = stack.enter_context((directory / "services.txt").open("w"))
        def launch(cmd):
            proc = subprocess.Popen(cmd, stdin=subprocess.PIPE, stdout=log, stderr=subprocess.STDOUT)
            stack.callback(stop, proc)
            return proc
        launch(["caRepeater"])
        launch(["softIoc", "-d", str(db)])
        pv = epics.PV(width_pv, auto_monitor=False)
        assert pv.wait_for_connection(timeout=10)
        worker = launch([sys.executable, str(Path(__file__).resolve()), "--worker", str(directory)])

        def wait_ready(matches, timeout):
            deadline = time.monotonic() + timeout
            while time.monotonic() < deadline:
                assert worker.poll() is None, (directory / "services.txt").read_text()[-3000:]
                if (workbench / "tracking/status.json").exists():
                    job = read_runtime_state(workbench / "tracking/status.json")
                    assert job["phase"] != "Failed", job
                if (workbench / "status.json").exists():
                    status = read_runtime_state(workbench / "status.json")
                    assert status["phase"] != "Failed", status
                    if status["phase"] == "Ready" and status["result_version"] == input_version(read_runtime_state(live)):
                        result = read_runtime_state(workbench / "result.json")
                        if result["input_version"] == status["result_version"] and matches(result["input_state"]):
                            return result, status
                time.sleep(0.2)
            raise AssertionError(f"Timed out waiting for VM; see {directory}")

        wait_ready(lambda s: ACTIVE not in s, 90)
        settings = {"0": {"benchmark": os.environ["HALF_IMPACT_BENCHMARK"], "library": os.environ["HALF_IMPACT_LIB_DIR"]}}
        replay = os.getenv("HALF_VM_ARCHIVE_FIXTURE") == "1"
        if replay:
            from half_linac.src.virtual_machine.tracking.jobs import clear_request
            cancelled = submit(runtime, settings)
            progress = workbench / "tracking/status.json"
            deadline = time.monotonic() + 12
            while not progress.exists() or read_runtime_state(progress)["message"] != "Waiting for archive release":
                assert time.monotonic() < deadline
                time.sleep(0.1)
            clear_request(live, cancelled)
            while read_runtime_state(progress)["phase"] != "Cancelled":
                assert time.monotonic() < deadline
                time.sleep(0.1)
            assert ACTIVE not in read_runtime_state(live)
        job_id = submit(runtime, settings)
        nominal = state["lattice"]["QT02"]["K1"]
        def change_quad(value):
            def update(s):
                s["lattice"]["QT02"]["K1"] = value
                return True
            update_runtime_state(live, update)
        change_quad("1.552247")
        wait_ready(lambda s: ACTIVE not in s and s["lattice"]["QT02"]["K1"] == "1.552247", 90)
        if replay:
            (directory / "release-archive").touch()
        coupled, status = wait_ready(lambda s: s.get(ACTIVE, {}).get("id") == job_id, 90 if replay else 7350)
        assert all(status["publication"].values())
        assert coupled["input_state"]["lattice"]["QT02"]["K1"] == "1.552247"
        changed = next(s for s in coupled["screens"].values() if s["name"] == "PRF10")
        assert abs(changed["sx"] - 3.6221683998498317) <= 1e-12
        change_quad(nominal)
        coupled, status = wait_ready(lambda s: s.get(ACTIVE, {}).get("id") == job_id and s["lattice"]["QT02"]["K1"] == nominal, 90)
        residual = check_screens(coupled, reference / "screen-comparison.csv")
        # A displayed run survives outside the VM workdir with raw outputs and
        # upstream dependencies, not only the bounded observation JSON.
        import zipfile
        from half_linac.src.shared.tracking.archive import export_run, verify_package
        package = export_run(coupled["archive"], directory / "complete-run.zip")
        extracted = directory / "exported"
        with zipfile.ZipFile(package) as zipped:
            zipped.extractall(extracted)
        exported = verify_package(extracted)
        assert read_runtime_state(exported / "result.json")["input_version"] == coupled["input_version"]
        assert list(exported.rglob("one.sig"))
        assert list((extracted / "dependencies").rglob("*.npz"))
        for screen in coupled["screens"].values():
            if "error" in screen:
                continue
            assert set(screen["projections"]) == {"X phase space", "Y phase space", "Time–energy"}
            assert all("image" in projection for projection in screen["projections"].values())
        from half_linac.src.shared.digital_shadow.particle_model import ParticleModelRequest, run_particle_model
        from half_linac.src.shared.machine_profile.loader import load_model_context
        from half_linac.src.apps.digital_shadow.jobs import read_archive
        dt_result = run_particle_model(load_model_context("half"), ParticleModelRequest(
            beam_source="archived", beam_path=str(reference.parent / "impact-native-entrance.json"),
            handoff_path=str(reference.parent / "handoff.json"), parameter_source="snapshot",
            snapshot_path=str(reference / "vm-machine-snapshot.json")), directory / "dt-check")
        dt = read_archive(dt_result["run_dir"])
        check_screens(dt["tracking_view"], reference / "screen-comparison.csv")
        vm_screens = {s["name"]: s for s in coupled["screens"].values()}
        for screen in dt["tracking_view"]["screens"].values():
            if "error" in screen:
                continue
            assert screen["projections"] == vm_screens[screen["name"]]["projections"]
        evidence, captured, _ = _ready_observation(live)
        assert captured["input_version"] == evidence["result_version"] == status["input_version"]
        prf04 = next(s for s in coupled["screens"].values() if s["name"] == "PRF04")
        assert abs(pv.get(use_monitor=False) - prf04["sx"]) <= 1e-12
        record = coupled["input_state"][ACTIVE]
        entrance = load_beam_state(workbench / "tracking" / record["beam"])
        assert len(entrance.payload.coordinates) == 30908
        assert math.isclose(entrance.reference.p_ref_mev_c, 114.34711644088068, rel_tol=1e-12)
        assert math.isclose(abs(entrance.bunch_charge_c), 403.6383508403361e-12, rel_tol=1e-12)
        transmission = coupled["curves"]["Transmission"]["x"][-1]
        assert round(transmission / 100 * 30908) == 25263
        job_count = len(list((workbench / "tracking/jobs").iterdir()))
        assert job_count == (2 if replay else 1)
        stop(worker)
        worker = launch([sys.executable, str(Path(__file__).resolve()), "--worker", str(directory)])
        previous_session = status["session"]
        deadline = time.monotonic() + 90
        while read_runtime_state(workbench / "status.json")["session"] == previous_session:
            assert worker.poll() is None and time.monotonic() < deadline
            time.sleep(0.2)
        restored, _ = wait_ready(lambda s: s.get(ACTIVE) == record, 90)
        check_screens(restored, reference / "screen-comparison.csv")
        if replay:
            # Tamper with an archived particle file. Resubmission must rebuild it before activation.
            metadata = workbench / "tracking" / record["beam"]
            payload = metadata.parent / read_runtime_state(metadata)["data"]["path"]
            with payload.open("ab") as fp:
                fp.write(b"damaged fixture")
            repair_id = submit(runtime, settings)
            repaired, _ = wait_ready(lambda s: s.get(ACTIVE, {}).get("id") == repair_id, 90)
            assert repaired["input_state"][ACTIVE]["beam"] != record["beam"]
            assert len(list((workbench / "tracking/jobs").iterdir())) == job_count + 1
            check_screens(repaired, reference / "screen-comparison.csv")
            (directory / "release-archive").unlink()
            from unittest.mock import patch
            submit(runtime, {"0": dict(settings["0"], case="route switch")})
            deadline = time.monotonic() + 15
            while read_runtime_state(progress)["message"] != "Waiting for archive release":
                assert time.monotonic() < deadline
                time.sleep(0.1)
            with patch.object(lattice_usedline, "resolve_machine_runtime", return_value=runtime):
                lattice_usedline.apply_predefined_usedline("ALL_ESA")
            routed, _ = wait_ready(lambda s: ACTIVE not in s and s["usedline"] == esa["usedline"], 90)
            assert "tracking_request" not in routed["input_state"]
            deadline = time.monotonic() + 10
            while read_runtime_state(progress)["phase"] != "Cancelled":
                assert time.monotonic() < deadline
                time.sleep(0.1)
        (directory / "acceptance.json").write_text(json.dumps({"max_screen_residual_mm": residual,
            "qt02_prf10_x_mm": changed["sx"], "entrance_particles": 30908, "end_particles": 25263,
            "published": status["publication"], "restart": True}, indent=2))


@pytest.mark.skipif(os.getenv("HALF_VM_FULL_TRACKING") != "1", reason="Full P0 tracking and private IOC require opt-in")
def test_real_p0_vm_tracking(tmp_path):
    subprocess.run([sys.executable, __file__, str(tmp_path)], check=True, timeout=7800)


@pytest.mark.skipif(os.getenv("HALF_VM_TRACKING_REPLAY") != "1", reason="Requires archived P0 particles and private IOC")
def test_archived_beam_vm_tracking(tmp_path):
    env = dict(os.environ, HALF_VM_ARCHIVE_FIXTURE="1")
    subprocess.run([sys.executable, __file__, str(tmp_path)], env=env, check=True, timeout=240)


if __name__ == "__main__":
    root = Path(__file__).resolve().parents[1]
    sys.path.insert(0, str(root / "scripts/python_imports"))
    if sys.argv[1] == "--worker":
        from half_linac.src.virtual_machine.common import start_VM
        if os.getenv("HALF_VM_ARCHIVE_FIXTURE") == "1":
            install_archive_fixture()
        runtime = private_runtime(Path(sys.argv[2]))
        start_VM.resolve_machine_runtime = lambda: runtime
        raise SystemExit(start_VM.main())
    acceptance(Path(sys.argv[1]))
