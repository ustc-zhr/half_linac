"""Read committed InfoBAX observations and run a read-only numerical shadow."""
from __future__ import annotations

from contextlib import suppress
import hashlib
import json
import math
import os
from pathlib import Path
import signal
import subprocess
import sys
from tempfile import NamedTemporaryFile, TemporaryDirectory
from time import monotonic


RESEARCH_COMMIT = "e59dc4844a141c934af112092ee0294bf0190bbf"
PROFILE_SCHEMA = "half_emit_decision_loss_profile_v1"
SHADOW_DIRECTORY = "decision_loss_shadow"
BUDGETS = range(28, 33)
K_COUNT = 15
CANDIDATE_COUNT = 7
STEP_TIMEOUT = 300
WORKER = Path(__file__).resolve().parents[3] / "scripts" / "run_emit_decision_loss_shadow.py"


def canonical(value):
    return json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()


def digest(value):
    return hashlib.sha256(canonical(value)).hexdigest()


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def write_json(path, value):
    data = canonical(value) + b"\n"
    with NamedTemporaryFile(dir=path.parent, prefix=f".{path.name}.", delete=False) as stream:
        temporary = Path(stream.name)
        try:
            stream.write(data)
            stream.flush()
            os.fsync(stream.fileno())
            temporary.replace(path)
        finally:
            temporary.unlink(missing_ok=True)


def finite(value):
    return type(value) in (float, int) and math.isfinite(value)


def same_optics(left, right):
    return len(left) == len(right) and all(
        math.isclose(a, b, rel_tol=1e-10, abs_tol=1e-12) for a, b in zip(left, right, strict=True)
    )


def validate_profile(profile):
    if profile["schema"] != PROFILE_SCHEMA or profile["research_commit"] != RESEARCH_COMMIT:
        raise ValueError("Unsupported decision-loss calibration or research version")
    if not Path(profile["research_checkout"]).is_absolute() or type(profile["master_seed"]) is not int:
        raise ValueError("Calibration requires a local research checkout and a fixed integer seed")
    backend = profile["backend"]
    if backend not in {"real", "fake"}:
        raise ValueError("Unsupported decision-loss calibration backend")
    contract = profile["measurement_contract"]
    if (contract["quad"], contract["screen"], contract["energy_mev"]) != ("QL13", "PRF04", 225.0):
        raise ValueError("Calibration must be for 225 MeV QL13 → PRF04")
    if profile["plane"] != "x" or profile["variable"] != "SS01" or profile["machine"] != "half":
        raise ValueError("Calibration must use the HALF horizontal plane and SS01")
    low, high = profile["current_bounds_a"]
    if not finite(low) or not finite(high) or low >= high:
        raise ValueError("Invalid calibrated current bounds")
    k1, projections, noise = (profile[k] for k in ("k1", "projections", "noise_std_mm2"))
    if (len(k1) != K_COUNT or not all(map(finite, k1)) or len(set(k1)) != K_COUNT
            or len(projections) != K_COUNT or any(len(r) != 2 or not all(map(finite, r)) for r in projections)
            or len(noise) != K_COUNT or any(not finite(x) or x <= 0 for x in noise)):
        raise ValueError("Invalid ordered K1, optics or calibrated variance noise")
    location = profile["prior_location"]
    if len(location) != 3 or not all(map(finite, location)):
        raise ValueError("Invalid calibrated log-Cholesky location")
    source = profile["calibration"]
    if backend == "real" and (source["kind"] != "independent_scan" or contract["measurement"]["samples"] != 4
                              or not finite(source["current_a"]) or not low <= source["current_a"] <= high
                              or len(source["scan_sha256"]) != 64 or not source["source_id"].strip()):
        raise ValueError("Real shadow requires an independent four-frame calibration scan")
    if backend == "fake" and source["kind"] != "offline":
        raise ValueError("Fake runs require an offline profile")


def bind_workflow(profile, state, machine, backend):
    config = state["config"]
    settings = json.loads(config["settings_json"])
    variables = settings.get("variables", [settings.get("variable")])
    if (machine != profile["machine"] or backend != profile["backend"]
            or variables != [profile["variable"]] or config["plane"] != profile["plane"]
            or config["energy_mev"] != 225.0 or config.get("current_candidate_count") != CANDIDATE_COUNT
            or settings.get("ict1") is not None
            or settings.get("measurement_contract") != profile["measurement_contract"]
            or [config["current_low"], config["current_high"]] != profile["current_bounds_a"]
            or not same_optics(config["scan_values"], profile["k1"])
            or len(config["projections"]) != K_COUNT
            or not all(same_optics(a, b) for a, b in zip(config["projections"], profile["projections"], strict=True))):
        raise ValueError("InfoBAX settings do not match the decision-loss calibration")
    candidates = state["candidates"]
    low, high = profile["current_bounds_a"]
    if (len(candidates) != CANDIDATE_COUNT
            or any(not finite(value) or not low <= value <= high for value in candidates)
            or sorted(set(candidates)) != candidates):
        raise ValueError("Invalid ordered SS01 candidate currents")
    if backend == "real" and any(math.isclose(value, profile["calibration"]["current_a"], abs_tol=1e-8)
                                 for value in candidates):
        raise ValueError("Calibration current coincides with an InfoBAX candidate")
    core = state["core"]
    if core is not None and len(core.get("initial_queries", ())) + config["active_queries"] < 32:
        raise ValueError("InfoBAX active query limit cannot reach B32")


def observations_from(state):
    core = state["core"]
    if core is None:
        return []
    observations = []
    seen = set()
    for row in core["observations"][:BUDGETS.stop - 1]:
        query, variance, noise = (row[k] for k in ("query_index", "variance_mm2", "noise_std_mm2"))
        if (type(query) is not int or not 0 <= query < CANDIDATE_COUNT * K_COUNT or query in seen
                or not finite(variance) or variance <= 0 or not finite(noise) or noise <= 0):
            raise ValueError("Invalid or duplicate committed decision-loss observation")
        seen.add(query)
        observations.append(dict(query_index=query, variance_mm2=variance, noise_std_mm2=noise))
    return observations


class DecisionLossShadow:
    """A GUI-owned, nonblocking supervisor. Every numerical job has its own process group."""

    def __init__(self, workflow_path, *, profile_path, machine, backend, resume=False,
                 worker=WORKER, timeout=STEP_TIMEOUT):
        if sys.platform != "linux":
            raise ValueError("Decision-loss shadow requires Linux")
        import fcntl
        self.workflow_path = Path(workflow_path)
        self.directory = self.workflow_path.parent / SHADOW_DIRECTORY
        self.directory.mkdir(parents=True, exist_ok=True)
        self.machine, self.backend = machine, backend
        self.worker, self.timeout = worker, timeout
        self.process = self.scratch = self.request = None
        self.last_snapshot = None
        self.state = None
        self.recorded = {}
        self.done = False
        self.lock = (self.directory / "supervisor.lock").open("a")
        try:
            fcntl.flock(self.lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            profile_file = self.directory / "profile.json"
            self.profile = read_json(profile_file if resume else Path(profile_path))
            validate_profile(self.profile)
            self.profile_digest = digest(self.profile)
            if resume:
                last_status = read_json(self.directory / "status.json")
                if last_status["profile_sha256"] != self.profile_digest:
                    raise ValueError("The archived decision-loss calibration has changed")
            else:
                write_json(profile_file, self.profile)
            self.report("waiting", "Waiting for committed InfoBAX observations")
        except Exception:
            self.lock.close()
            raise

    def report(self, status, message):
        self.message = message
        write_json(self.directory / "status.json", dict(status=status, message=message,
                                                       profile_sha256=self.profile_digest))

    def tick(self, *, host_finished=False):
        if self.done:
            return
        try:
            self._tick(host_finished)
        except Exception as exc:
            self.stop("rejected", str(exc))

    def _tick(self, host_finished):
        try:
            stat = self.workflow_path.stat()
        except FileNotFoundError:
            if host_finished:
                self.stop("stopped", "InfoBAX ended before committing a checkpoint")
            return
        version = (stat.st_ino, stat.st_mtime_ns)
        if self.last_snapshot != version:
            self.state = read_json(self.workflow_path)
            if self.state["candidates"] or self.state["core"] is not None:
                bind_workflow(self.profile, self.state, self.machine, self.backend)
            if self.state["core"] is not None:
                self.history = observations_from(self.state)
                self.identity = digest([self.workflow_path.parent.name, self.state["config_fingerprint"],
                                        self.state["machine_fingerprint"], self.profile_digest, self.state["candidates"]])
            self.last_snapshot = version
        state = self.state
        if host_finished and state["status"] != "completed":
            self.stop("stopped", f"InfoBAX ended with {state['status']}")
            return
        if state["core"] is None:
            if self.process is not None or self.recorded:
                raise ValueError("Committed decision-loss history disappeared")
            if host_finished:
                self.stop("insufficient_observations", "InfoBAX finished without a committed observation history")
            return
        observations = self.history
        identity = self.identity
        if self.process is not None:
            budget = len(self.request["observations"])
            if self.request["identity"] != identity or self.request["observations"] != observations[:budget]:
                raise ValueError("The running decision-loss request no longer matches the committed history")
            code = self.process.poll()
            elapsed = monotonic() - self.started
            if code is None and elapsed < self.timeout:
                return
            if elapsed >= self.timeout:
                self._kill()
                self._finish("timeout", detail=f"Step exceeded {self.timeout:g} seconds")
            elif code == 0:
                result = read_json(Path(self.scratch.name) / "result.json")
                if result["request_sha256"] != digest(self.request):
                    raise ValueError("Decision-loss worker returned a mismatched request digest")
                self._finish(result["status"], result=result)
            else:
                self._kill()
                with (Path(self.scratch.name) / "stderr").open("rb") as stream:
                    stream.seek(max(0, os.fstat(stream.fileno()).st_size - 1800))
                    detail = stream.read().decode(errors="replace").strip()
                self._finish("worker_error", detail=detail or f"Worker exited with code {code}")
        for budget in BUDGETS:
            request = dict(identity=identity, profile_sha256=self.profile_digest,
                           candidates_a=state["candidates"], observations=observations[:budget])
            path = self.directory / f"B{budget}.json"
            if budget not in self.recorded and path.exists():
                self.recorded[budget] = read_json(path)["request_sha256"]
            if budget in self.recorded:
                if len(observations) < budget or self.recorded[budget] != digest(request):
                    raise ValueError(f"Saved B{budget} belongs to a different decision-loss history")
            elif len(observations) >= budget:
                self._start(request, budget)
                return
            elif host_finished:
                self.stop("insufficient_observations", f"InfoBAX finished with {len(observations)} observations")
                return
            else:
                return
        self.stop("finished", "B28–B32 recorded")

    def _start(self, request, budget):
        self.request = request
        self.scratch = TemporaryDirectory(prefix=f".B{budget}.", dir=self.directory)
        root = Path(self.scratch.name)
        write_json(root / "request.json", request)
        self.report("running", f"Computing B{budget}")
        self.started = monotonic()
        environment = dict(os.environ, OPENBLAS_NUM_THREADS="1", OMP_NUM_THREADS="1",
                           MKL_NUM_THREADS="1", PYTHONDONTWRITEBYTECODE="1")
        with (root / "stderr").open("wb") as stream:
            self.process = subprocess.Popen(
                [sys.executable, "-I", "-B", str(self.worker), "forecast", str(self.directory / "profile.json"),
                 str(root / "request.json"), str(root / "result.json")],
                stdin=subprocess.DEVNULL, stdout=stream, stderr=stream, cwd=root,
                start_new_session=True, env=environment,
            )

    def _kill(self):
        if self.process is not None:
            with suppress(ProcessLookupError):
                os.killpg(self.process.pid, signal.SIGKILL)
            with suppress(subprocess.TimeoutExpired):
                self.process.wait(timeout=0.1)

    def _clean(self):
        self.process = self.request = None
        if self.scratch is not None:
            self.scratch.cleanup()
            self.scratch = None

    def _finish(self, status, *, result=None, detail=None):
        budget = len(self.request["observations"])
        request_sha256 = digest(self.request)
        write_json(self.directory / f"B{budget}.json", dict(
            budget=budget, status=status, request_sha256=request_sha256, request=self.request,
            elapsed_seconds=monotonic() - self.started, result=result, detail=detail,
        ))
        self.recorded[budget] = request_sha256
        self._clean()
        self.report("waiting", f"B{budget} recorded · {status}")

    def stop(self, status="stopped", message="Decision-loss shadow stopped"):
        if self.done:
            return
        self.done = True
        try:
            self._kill()
            self._clean()
            self.report(status, message)
        except OSError as exc:
            self.message = f"{message} · {exc}"
        finally:
            self.lock.close()
