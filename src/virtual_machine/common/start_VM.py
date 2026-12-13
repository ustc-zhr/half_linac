from __future__ import annotations

import copy
import fcntl
import os
import uuid
from datetime import datetime, timezone
from dataclasses import asdict, is_dataclass

import signal
import shutil
import subprocess
import sys
import time
from functools import partial
from pathlib import Path

_REPO_BOOTSTRAP_ROOT = next(
    parent for parent in Path(__file__).resolve().parents if (parent / "repo_bootstrap.py").is_file()
)
if str(_REPO_BOOTSTRAP_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_BOOTSTRAP_ROOT))

from repo_bootstrap import ensure_repo_import_path

ensure_repo_import_path(__file__)

from half_linac.src.shared.elegant_backend import (
    ElegantParser,
    VmPublisher,
    build_vm_publish_plan,
    reconcile_watch_scalar_sources,
)
from half_linac.src.shared.machine_profile import resolve_machine_runtime
from half_linac.src.shared.runtime_state import (
    ensure_runtime_state,
    read_runtime_state,
    update_runtime_state,
)
from half_linac.src.virtual_machine.tracking.chain import Context
from half_linac.src.virtual_machine.tracking.diagnostics import publish_readings, validate_readings
from half_linac.src.virtual_machine.tracking.jobs import ACTIVE, PENDING, TrackingJobs, on_line
from half_linac.src.virtual_machine.lattice_usedline import describe_runtime_usedline
from half_linac.src.virtual_machine.workbench_data import (
    input_version, observation_dir, collect_results, save_observation,
)
from half_linac.src.shared.tracking.archive import seal_run
from half_linac.src.shared.tracking.elegant import capture_legacy_workdir
from half_linac.src.shared.digital_shadow.session import file_digest


JSON_POLL_INTERVAL_S = 2.0
MISSING_LIBRARY_MARKER = "error while loading shared libraries:"

_stop_requested = False


def _handle_shutdown_signal(signum, frame):
    global _stop_requested
    _stop_requested = True


def _run_elegant(elegant_dir):
    try:
        result = subprocess.run(
            ["./one"],
            cwd=str(elegant_dir),
            check=False,
            text=True,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
        )
    except FileNotFoundError as exc:
        raise RuntimeError(f"VM elegant runner is missing: {elegant_dir / 'one'}") from exc

    if result.stdout:
        print(result.stdout, end="")
    if result.stderr:
        print(result.stderr, end="", file=sys.stderr)
    if result.returncode == 0:
        return

    elegant_path = shutil.which("elegant") or "elegant"
    message = f"elegant failed with exit code {result.returncode}."
    if MISSING_LIBRARY_MARKER in result.stderr:
        missing_detail = result.stderr.strip().split(MISSING_LIBRARY_MARKER, 1)[1].strip()
        message = (
            f"{message} Missing runtime library for {elegant_path}: {missing_detail}\n"
            "Install the matching GSL runtime library or rebuild elegant against the GSL "
            "version available in this environment."
        )
    raise RuntimeError(message)


def _format_device_count(count):
    return f"{count} device{'s' if count != 1 else ''}"


def _track_elegant(parser, elegant_dir, jsonpath):
    lattice_file = elegant_dir / "lattice.lte"
    ele_file = elegant_dir / "one.ele"

    parser.json_to_lte_ele(lattice_file, ele_file, jsonpath)

    print("Running Elegant simulation...")
    _run_elegant(elegant_dir)
    print("Elegant simulation completed.")


def _update_vm_outputs(parser, publisher, publish_plan, elegant_dir, jsonpath):
    _track_elegant(parser, elegant_dir, jsonpath)
    return _publish_elegant(parser, publisher, publish_plan, elegant_dir, read_runtime_state(jsonpath)["usedline"])


def _publish_elegant(parser, publisher, publish_plan, elegant_dir, usedline):
    publication = {}
    def publish(function, *args, **kwargs):
        try:
            return bool(function(*args, **kwargs))
        except Exception as exc:
            print(f"Diagnostic publication failed: {exc}", file=sys.stderr)
            return False

    bpm_count = len(publish_plan.bpm_specs)
    if bpm_count:
        publication["bpm"] = publish(publisher.publish_bpms, publish_plan, elegant_dir / "one.bpmcen")
        if publication["bpm"]:
            print(f"Published BPM positions ({_format_device_count(bpm_count)}).")
        else:
            print(
                "BPM position publishing skipped or incomplete "
                f"({_format_device_count(bpm_count)})."
            )

    image_count = len(publish_plan.watch_image_specs)
    if image_count:
        publication["screens"] = publish(publisher.publish_watch_images,
            publish_plan,
            lattice=parser.lattice,
            usedline=usedline,
            elegant_dir=elegant_dir,
        )
        if publication["screens"]:
            print(f"Published screen images ({_format_device_count(image_count)}).")
        else:
            print(
                "Screen image publishing skipped or incomplete "
                f"({_format_device_count(image_count)})."
            )

    if getattr(publish_plan, "watch_rms_specs", ()):
        publication["rms"] = publish(
            publisher.publish_watch_rms, publish_plan,
            lattice=parser.lattice, usedline=usedline, elegant_dir=elegant_dir,
        )

    scalar_count = len(publish_plan.watch_scalar_specs)
    if scalar_count:
        publication["charge"] = publish(publisher.publish_watch_scalars,
            publish_plan,
            lattice=parser.lattice,
            usedline=usedline,
            elegant_dir=elegant_dir,
        )
        if publication["charge"]:
            print(f"Published ICT bunch charge ({_format_device_count(scalar_count)}).")
        else:
            print(
                "ICT bunch charge publishing skipped or incomplete "
                f"({_format_device_count(scalar_count)})."
            )

    return publication

class SupersededFrame(Exception):
    """The selected route, beam source or submitted job changed during tracking."""


def _prepare_frame(runtime, jobs, state, record, parser, publisher, plan, directory):
    archive = directory / "runs" / uuid.uuid4().hex
    archive.mkdir(parents=True)
    if jobs.candidate and record and jobs.candidate['id'] == record['id']:
        jobs.downstream_started(archive)
    save_observation(archive / "input-state.json", state)
    if is_dataclass(plan):
        save_observation(archive / "diagnostic-plan.json", asdict(plan))
    try:
        return _prepare_archived_frame(runtime, jobs, state, record, parser, publisher, plan, directory, archive)
    except (SupersededFrame, InterruptedError, KeyboardInterrupt):
        seal_run(archive, status="interrupted", run_id=archive.name)
        raise
    except Exception as error:
        seal_run(archive, status="failed", run_id=archive.name, error=str(error))
        raise


def _prepare_archived_frame(runtime, jobs, state, record, parser, publisher, plan, directory, archive):
    if record is None:
        frozen_state = copy.deepcopy(state)
        frozen_state["control"]["run_setup"]["sigma"] = "%s.sig"
        frozen = directory / "input.json"
        save_observation(frozen, frozen_state)
        parser.lattice = frozen_state["lattice"]
        started = time.time()
        elegant_dir = runtime.vm.bootstrap_lattice.parent
        _track_elegant(parser, elegant_dir, frozen)
        result = collect_results(frozen_state, elegant_dir, newer_than=started)
        # Preserve the legacy runner and its working-directory contract.
        capture_legacy_workdir(frozen_state, elegant_dir, archive, newer_than=started)
        save_observation(archive / "evaluated_state.json", frozen_state)
        result.update(archive=str(archive), stages=[dict(name="ELEGANT", status="complete")])
        save_observation(archive / "tracking-view.json", result)
        seal_run(archive, status="computed", route="legacy-elegant",
                 original_workdir=str(elegant_dir), run_id=archive.name)
        return (result,
                partial(_publish_elegant, parser, publisher, plan, elegant_dir, state["usedline"]))

    chain = jobs.chain(state)
    beam = jobs.verify(chain, record)
    def stopped():
        if _stop_requested:
            return True
        live = read_runtime_state(runtime.vm.runtime_json)
        source = live.get(PENDING if jobs.candidate else ACTIVE) or {}
        return source.get("id") != record["id"] or not on_line(jobs.config, live)

    context = Context(runtime, state, plan, stopped=stopped)
    targets = context.targets
    save_observation(archive / "chain.json", jobs.config)
    save_observation(archive / "upstream.json", record)
    try:
        output = chain.run(context, archive, record["settings"], start=len(chain.stages) - 1, beam=beam)
    except (InterruptedError, KeyboardInterrupt):
        if stopped():
            raise SupersededFrame from None
        raise
    except Exception:
        for log in archive.rglob("*.log"):
            shutil.copyfile(log, directory / "tracking-failure.log")
        raise
    validate_readings(targets, output.readings)
    if not isinstance(output.workbench, dict) or not {"screens", "curves", "elements"} <= output.workbench.keys():
        raise ValueError("Terminal stage returned an incomplete VM workbench result")
    # Large waveforms are published to their existing PVs. Keep the readback identity
    # and bounded scalar data alongside the workbench's existing screen histograms.
    output.workbench["diagnostics"] = [
        {"element": t.device, "channel": t.name, "unit": t.unit, "s_m": t.s,
         **({"value": float(output.readings[t.key])} if t.size == 1 else {"samples": t.size})}
        for t in targets
    ]
    dependencies = []
    for entry in record.get("stages", [record]):
        if entry.get("directory"):
            source = jobs.root / entry["directory"]
            sha = entry["manifest_sha256"]
        else:
            # Compatibility with previously cached IMPACT runs, whose manifest
            # lives above the exported beam directory.
            source = (jobs.root / entry["beam"]).parent
            while source != jobs.root and not (source / "manifest.json").is_file():
                source = source.parent
            if source == jobs.root:
                raise ValueError("Cached upstream has no complete archive; resubmit the source")
            sha = file_digest(source / "manifest.json")
        dependencies.append(dict(directory=str(source), manifest_sha256=sha))
    from half_linac.src.shared.tracking.stages import upstream_results
    output.workbench['stage_results'] = upstream_results(archive, record, dependencies)
    output.workbench.update(archive=str(archive), stages=[
        dict(name=stage.spec["kind"], status="complete") for stage in chain.stages])
    save_observation(archive / "tracking-view.json", output.workbench)
    seal_run(archive, status="computed", run_id=archive.name, upstream_runs=dependencies)
    return output.workbench, partial(publish_readings, publisher, targets, output.readings)


def _commit_frame(jsonpath, expected, candidate, publish, coupled, result, status, directory, started):
    committed = False

    def commit(live):
        nonlocal committed
        if (coupled and _stop_requested) or input_version(live) != expected:
            return False
        if candidate and live.get(PENDING, {}).get("id") != candidate["id"]:
            return False
        publication = publish()
        status["publication"] = publication
        if coupled and not all(publication.values()):
            raise RuntimeError(f"VM diagnostic publication incomplete: {publication}")
        if candidate:
            live[ACTIVE] = candidate
            del live[PENDING]
        if result.get("archive"):
            archive = Path(result["archive"])
            save_observation(archive / "result.json", result)
            manifest = read_runtime_state(archive / "manifest.json")
            manifest.update(status="complete", publication=publication,
                            input_version=result["input_version"], finished_at=datetime.now(timezone.utc).isoformat())
            manifest["artifacts"]["result.json"] = file_digest(archive / "result.json")
            save_observation(archive / "manifest.json", manifest)
        save_observation(directory / "result.json", result)
        status.update(phase="Ready", result="result.json", result_version=result["input_version"],
                      completed_at=datetime.now(timezone.utc).isoformat(), elapsed=time.monotonic() - started)
        committed = True
        return candidate is not None

    # Serialize the version check and diagnostic batch with concurrent VM settings writers.
    update_runtime_state(jsonpath, commit)
    return committed


def main():
    signal.signal(signal.SIGTERM, _handle_shutdown_signal)
    signal.signal(signal.SIGINT, _handle_shutdown_signal)

    runtime = resolve_machine_runtime()
    directory = observation_dir(runtime.vm.runtime_json)
    directory.mkdir(parents=True, exist_ok=True)
    with (directory / "worker.lock").open("a") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            print(f"A VM worker already owns {directory}", file=sys.stderr)
            return 1
        return _watch(runtime, directory)


def _watch(runtime, directory):
    elegant_dir = runtime.vm.bootstrap_lattice.parent
    lattice_file = runtime.vm.bootstrap_lattice
    ele_file = runtime.vm.bootstrap_ele
    jsonpath = runtime.vm.runtime_json

    def build_initial_state():
        return ElegantParser(
            lattice_file,
            ele_file,
            runtime.vm.line_name,
            runtime_json_path=jsonpath,
            elegant_dir=elegant_dir,
        ).build_runtime_state()

    if ensure_runtime_state(jsonpath, build_initial_state):
        print("Initialized runtime lattice JSON.")
    else:
        print("Using existing runtime lattice JSON.")
    print(f"Current VM usedline: {describe_runtime_usedline(runtime)}")

    parser = ElegantParser(
        lattice_file,
        ele_file,
        runtime.vm.line_name,
        runtime_json_path=jsonpath,
        elegant_dir=elegant_dir,
    )
    try:
        publish_plan = build_vm_publish_plan(runtime.profile)
        publisher = VmPublisher()
    except Exception as exc:
        print(f"failed to build VM publish plan: {exc}")
        return 1
    if publish_plan.watch_scalar_specs:
        _, diagnostics_changed = update_runtime_state(
            jsonpath,
            lambda state: reconcile_watch_scalar_sources(
                state,
                parser.lattice,
                publish_plan.watch_scalar_specs,
            ),
        )
        if diagnostics_changed:
            print("Synchronized scalar diagnostic WATCH elements into VM runtime state.")
    session = os.environ.get("HALF_VM_SESSION") or uuid.uuid4().hex
    status = dict(session=session, pid=os.getpid(), calculation=0, phase="Starting",
                  result=None, error=None, publication={})
    jobs = TrackingJobs(runtime, publish_plan, session=session)
    last_version = None
    save_observation(directory / "status.json", status)
    try:
        while not _stop_requested:
            try:
                state = read_runtime_state(jsonpath)
                jobs.poll(state)
            except (KeyError, ValueError, OSError) as exc:
                status.update(phase="Failed", error=str(exc))
                save_observation(directory / "status.json", status)
                time.sleep(JSON_POLL_INTERVAL_S)
                continue
            candidate = jobs.candidate
            if candidate and state.get(PENDING, {}).get("id") != candidate["id"]:
                continue
            if state.get(PENDING) and candidate is None and not status.get("result") and not state.get(ACTIVE):
                status.update(phase="Waiting for entrance beam", input_version=input_version(state))
                save_observation(directory / "status.json", status)
                time.sleep(JSON_POLL_INTERVAL_S)
                continue
            current = input_version(state)
            if current == last_version and candidate is None:
                time.sleep(JSON_POLL_INTERVAL_S)
                continue
            last_version = current
            proposed = dict(state)
            proposed.pop(PENDING, None)
            if candidate:
                proposed[ACTIVE] = candidate
            version = input_version(proposed)
            status.update(calculation=status["calculation"] + 1, phase="Calculating",
                          input_version=version, error=None, publication={})
            save_observation(directory / "status.json", status)
            started = time.monotonic()
            try:
                record = proposed.get(ACTIVE)
                coupled = record is not None and on_line(jobs.config, proposed)
                result, publish = _prepare_frame(runtime, jobs, proposed, record if coupled else None,
                                                 parser, publisher, publish_plan, directory)
                result.update(input_state=proposed, session=session, calculation=status["calculation"], input_version=version)
                if not _commit_frame(jsonpath, current, candidate, publish, coupled, result, status, directory, started):
                    last_version = None
                    continue
                last_version = version
                if candidate:
                    jobs.finish("Active", "Downstream diagnostics published")
                print("VM ready; waiting for lattice changes...", flush=True)
            except SupersededFrame:
                last_version = None
                continue
            except Exception as exc:
                if candidate:
                    jobs.finish("Failed", str(exc))
                    # Refresh the previous beam, including any partially written diagnostics.
                    last_version = None
                status.update(phase="Failed", error=str(exc))
                print(f"VM calculation failed: {exc}", file=sys.stderr, flush=True)
            save_observation(directory / "status.json", status)
    except KeyboardInterrupt:
        pass
    finally:
        jobs.close()
    status["phase"] = "Stopped"
    save_observation(directory / "status.json", status)

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
