"""Manual upstream submissions; only a successful downstream commit activates a beam."""
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict
from datetime import datetime, timezone
from threading import Event
from uuid import uuid4

from half_linac.src.shared.digital_shadow.session import digest, file_digest
from half_linac.src.shared.runtime_state import read_runtime_state, update_runtime_state, write_runtime_state
from half_linac.src.virtual_machine.lattice_usedline import LatticeUsedlineError, expand_lattice_line
from half_linac.src.virtual_machine.workbench_data import observation_dir
from .chain import Chain, Context, chain_signature, handoff_summary, resolve_settings
from .diagnostics import channels
from half_linac.src.shared.tracking.archive import seal_run


PENDING = "tracking_request"
ACTIVE = "tracking_beam"


def configuration(runtime):
    return runtime.profile.workflows.get("virtual_machine", {}).get("tracking_chain")


def on_line(config, state):
    if not config or not state.get("usedline"):
        return False
    try:
        return state["usedline"] == expand_lattice_line(state["lattice"], config["line"])
    except LatticeUsedlineError:
        return False


def submit(runtime, settings):
    config = configuration(runtime)
    if config is None:
        raise ValueError("This machine has no tracking chain")
    frozen = {str(index): resolve_settings(spec, settings.get(str(index)))
              for index, spec in enumerate(config["stages"])}
    token = uuid4().hex

    def change(state):
        if not on_line(config, state):
            raise ValueError(f"Select the full {config['line']} line before submitting")
        if state.get(PENDING):
            raise ValueError("Cancel the pending tracking job before submitting again")
        state[PENDING] = {"id": token, "settings": frozen}
        return True
    update_runtime_state(runtime.vm.runtime_json, change)
    return token


def clear_request(path, token):
    def change(state):
        if (state.get(PENDING) or {}).get("id") != token:
            return False
        del state[PENDING]
        return True
    return update_runtime_state(path, change)[1]


class TrackingJobs:
    def __init__(self, runtime, plan, *, loader=None, session=None):
        self.runtime = runtime
        self.plan = plan
        self.config = configuration(runtime)
        self.root = observation_dir(runtime.vm.runtime_json) / "tracking"
        self.loader = loader
        self.session = session or uuid4().hex
        self.executor = ThreadPoolExecutor(max_workers=1, thread_name_prefix="upstream")
        self.future = None
        self.request = None
        self.cancel = Event()
        self.candidate = None
        self.started_at = None
        self.directories = []

    def chain(self, state):
        required = {item.group for item in channels(self.plan, state)} | {"workbench"}
        options = {"loader": self.loader} if self.loader else {}
        chain = Chain(self.config, self.runtime, required, **options)
        for stage in chain.stages:
            if hasattr(stage.adapter, "validate_line"):
                stage.adapter.validate_line(stage, state)
        return chain

    def report(self, phase, message):
        now = datetime.now(timezone.utc).isoformat()
        status = dict(self.request, chain=chain_signature(self.config), phase=phase, message=message,
                      worker_session=self.session, started_at=self.started_at,
                      updated_at=now, directories=list(self.directories))
        if phase in ('Active', 'Failed', 'Cancelled'):
            status['finished_at'] = now
        write_runtime_state(self.root / "status.json", status)

    def downstream_started(self, archive):
        self.directories.append(str(archive.relative_to(self.root.parent)))
        kind = self.config['stages'][-1]['kind'].upper().replace('_', '-')
        self.report('Prepared', f'{kind} · Tracking latest downstream settings')

    def verify(self, chain, record):
        if record["chain"] != chain_signature(self.config):
            raise ValueError("Active beam was generated for a different tracking configuration")
        if len(chain.stages) == 1:
            return None
        path, _ = self._checked_beam(record, chain.stages[-1].ports.entrance)
        return path

    def _checked_beam(self, record, port):
        path = (self.root / record["beam"]).resolve()
        if not path.is_relative_to((self.root / "jobs").resolve()) or file_digest(path) != record["sha256"]:
            raise ValueError("Cached beam metadata checksum mismatch")
        return path, port.check(path)

    def prepare(self, state):
        chain = self.chain(state)
        settings = self.request["settings"]
        def stopped():
            if self.cancel.is_set():
                return True
            live = read_runtime_state(self.runtime.vm.runtime_json)
            return live.get(PENDING) != self.request or not on_line(self.config, live)

        context = Context(self.runtime, state, self.plan, lambda msg: self.report("Running", msg), stopped)
        workdir = self.workdir
        previous = None
        stages = []
        inlet = None
        for index, stage in enumerate(chain.stages[:-1]):
            if context.stopped():
                raise InterruptedError("Upstream cancelled")
            parameters = settings.get(str(index), {})
            context.progress = lambda msg, i=index, kind=stage.spec['kind']: self.report(
                'Running', f"Stage {i + 1} · {kind.upper().replace('_', '-')} · {msg}")
            context.progress('Checking inputs and cache')
            inputs = stage.adapter.fingerprint(stage, parameters, context)
            key = digest({"stage": stage.spec, "dependencies": inputs, "entrance": previous["sha256"] if previous else None,
                          "exit": asdict(stage.ports.exit)})
            cache = self.root / "cache" / f"{key}.json"
            if inputs is not None:
                try:
                    entry = read_runtime_state(cache)
                    if entry["key"] != key:
                        raise ValueError("Cached stage input key mismatch")
                    inlet, beam = self._checked_beam(entry, stage.ports.exit)
                    previous = entry
                    stages.append(dict(entry, kind=stage.spec["kind"], preparation="cached",
                                       handoff=handoff_summary(beam)))
                    if entry.get('directory'):
                        self.directories.append(str((self.root / entry['directory']).relative_to(self.root.parent)))
                    context.progress('Using validated cached beam')
                    continue
                except (ValueError, OSError, KeyError, TypeError):
                    pass
            write_runtime_state(workdir / f"request-{index + 1}.json",
                                dict(self.request, stage=stage.spec, resolved_inputs=inputs))
            output = chain.run(context, workdir, settings, start=index, stop=index + 1, beam=inlet)
            inlet = output.beam
            stage_dir = workdir / f"{index + 1}-{stage.spec['kind']}"
            if output.workbench is not None:
                write_runtime_state(stage_dir / 'tracking-view.json', output.workbench)
            seal_run(stage_dir, status="complete", stage=stage.spec, parameters=parameters, fingerprint=inputs,
                     finished_at=datetime.now(timezone.utc).isoformat())
            entry = {"key": key, "beam": str(inlet.relative_to(self.root)), "sha256": file_digest(inlet),
                     "directory": str(stage_dir.relative_to(self.root)),
                     "manifest_sha256": file_digest(stage_dir / "manifest.json")}
            if context.stopped():
                raise InterruptedError("Upstream cancelled")
            if inputs is not None:
                if stage.adapter.fingerprint(stage, parameters, context) != inputs:
                    raise ValueError(f"Stage {index + 1} ({stage.spec['kind']}) resources changed during tracking")
                write_runtime_state(cache, entry)
            previous = entry
            stages.append(dict(entry, kind=stage.spec["kind"], preparation="computed", handoff=output.handoff))
        return {**(previous or {}), "stages": stages, "chain": chain_signature(self.config),
                "settings": settings, "id": self.request["id"]}

    def poll(self, state):
        wanted = state.get(PENDING)
        if state.get(ACTIVE) and not on_line(self.config, state):
            def detach(live):
                if not live.get(ACTIVE) or on_line(self.config, live):
                    return False
                live.pop(ACTIVE)
                live.pop(PENDING, None)
                return True
            update_runtime_state(self.runtime.vm.runtime_json, detach)
        if self.request and (wanted != self.request or not on_line(self.config, state)):
            self.cancel.set()
        if self.future is not None and self.future.done():
            try:
                self.candidate = self.future.result()
                if not self.cancel.is_set():
                    self.report("Prepared", "Tracking latest downstream settings")
            except (KeyboardInterrupt, Exception) as error:
                self.finish("Cancelled" if self.cancel.is_set() else "Failed", str(error))
                return
            finally:
                self.future = None
        if self.request and self.cancel.is_set() and self.future is None:
            self.finish("Cancelled", "Upstream cancelled")
        if wanted and self.request is None and not self.cancel.is_set():
            if not on_line(self.config, state):
                clear_request(self.runtime.vm.runtime_json, wanted["id"])
                return
            self.request = wanted
            self.started_at = datetime.now(timezone.utc).isoformat()
            self.workdir = self.root / 'jobs' / uuid4().hex
            self.directories = [str(self.workdir.relative_to(self.root.parent))]
            self.report("Preparing", "Checking tracking inputs")
            self.future = self.executor.submit(self.prepare, state)
        if self.request is None:
            self.cancel.clear()

    def finish(self, phase, message):
        if self.request:
            self.report(phase, message)
            clear_request(self.runtime.vm.runtime_json, self.request["id"])
        self.candidate = None
        self.request = None

    def close(self):
        self.cancel.set()
        self.executor.shutdown(wait=True, cancel_futures=True)
        if self.request:
            self.finish("Cancelled", "VM stopped")
