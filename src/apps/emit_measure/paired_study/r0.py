"""R0 repeatability study. No optimizer, live backend, or implicit machine construction."""
from contextlib import nullcontext
from copy import deepcopy
from dataclasses import asdict, dataclass
import time

from .archive import Journal
from .evaluate import FRAMES, MONITORS, POSITIONS, ScanSpec, finite, score_window
from .measurement import capture

ORDER = "OPQOQPO"
VARIABLES = ("SS01", "SS02", "SM01")


@dataclass(frozen=True)
class Plan:
    scan: ScanSpec
    points_a: tuple  # O, P, Q, each in VARIABLES order
    bounds_a: tuple  # one (low, high) pair per variable
    timing_indices: tuple
    tolerance_a: float
    timeout_s: float
    retries: int = 0

    def __post_init__(self):
        if not self.scan.projections:
            raise ValueError("R0 requires archived horizontal transport rows")
        for key in ("points_a", "bounds_a"):
            object.__setattr__(self, key, tuple(tuple(p) for p in getattr(self, key)))
        object.__setattr__(self, "timing_indices", tuple(self.timing_indices))
        if (len(self.timing_indices) != 3 or len(set(self.timing_indices)) != 3
                or not all(type(i) is int and 0 <= i < POSITIONS for i in self.timing_indices)):
            raise ValueError("Choose three distinct grid indices")
        if len(self.bounds_a) != 3 or not all(finite(a) and finite(b) and a < b
                                              for a, b in self.bounds_a):
            raise ValueError("Invalid tuning range")
        if (len(self.points_a) != 3 or len(set(self.points_a)) != 3
                or not all(len(point) == 3 and all(finite(v) and lo <= v <= hi
                            for v, (lo, hi) in zip(point, self.bounds_a)) for point in self.points_a)):
            raise ValueError("O, P and Q must be distinct and inside the tuning range")
        if not all(finite(v) and v > 0 for v in (self.timeout_s, self.tolerance_a)):
            raise ValueError("A positive time limit and readback tolerance are required")
        if type(self.retries) is not int or self.retries < 0:
            raise ValueError("Invalid retry count")

    def schedule(self):
        for cycle in range(4):
            for i in self.timing_indices:
                for repeat in range(5):
                    yield dict(phase="timing", cycle=cycle, repeat=repeat, setting="O",
                               current_a=list(self.points_a[0]), position=i,
                               k1=self.scan.grid_k1[i], scan_id=None)
        for j, name in enumerate(ORDER):
            for i, k in enumerate(self.scan.grid_k1):
                yield dict(phase="repeat", setting=name, scan_id=f"s{j+1}-{name}",
                           current_a=list(self.points_a["OPQ".index(name)]), position=i, k1=k)


def _binding(machine, plan, *, coordinates=None):
    """Validate VM identity before acquiring the normal emittance control lease."""
    if machine.backend == "fake" and not hasattr(machine, "context"):
        return nullcontext(), dict(backend="fake"), ()
    if (machine.backend != "vm" or machine.context.control_backend.name != "vm"
            or machine.context.profile.machine.id != "half"):
        raise ValueError("Study is restricted to an injected HALF VM or a test double")
    from ..control import emittance_lease
    from ..multipoint_workflow import MeasurementRejected

    if getattr(machine, "recovery_only", False) or getattr(machine, "operating_conditions_required", False):
        raise ValueError("Restore-only or legacy measurement handle")
    m = machine.measurement
    if (machine.scan_quad != "QT02" or m.screen != "PRF09" or m.samples != FRAMES
            or m.method != "Gaussian fit" or machine.domain.target != "x"
            or machine.domain.energy_mev != plan.scan.energy_mev):
        raise ValueError("Study measurement configuration mismatch")
    if tuple(v.element_id for v in machine.device.config.variables) != VARIABLES:
        raise ValueError("Tuning variable order mismatch")
    if tuple(zip(machine.domain.current_low, machine.domain.current_high)) != plan.bounds_a:
        raise ValueError("Tuning range mismatch")
    if set(machine.samplers) != set(MONITORS):
        raise ValueError("Both charge monitors are required")
    for key, element in zip(MONITORS, ("ICT01", "ICT02")):
        settings = machine.samplers[key].settings
        if (settings["sample_count"] != FRAMES or settings["unit"] != "nC"
                or settings["element_id"] != element or settings["channel"] != "charge"):
            raise ValueError("Expected three charge samples in nC from " + element)
    if coordinates is None:
        coordinates = ((row["current_a"], row["k1"]) for row in plan.schedule())
    for current, k1 in coordinates:
        machine.domain.normalize(current, k1)
    contract = dict(backend="vm", fingerprint=machine.fingerprint, measurement=m.metadata(),
                    scan_quad=machine.scan_quad, variables=VARIABLES,
                    monitor_settings=machine.config.charge_settings)
    return emittance_lease(machine.context), contract, (MeasurementRejected,)


class StopStudy(RuntimeError):
    pass


def _check_setting(snapshot, expected, tolerance):
    for key in ("current_a", "current_readback_a"):
        values = snapshot.get(key, [])
        if len(values) != len(expected) or any(not finite(v) or abs(v-target) > tolerance
                                                for v, target in zip(values, expected)):
            raise RuntimeError("Tuning readback mismatch")


def _point(machine, plan, journal, check, slot, target, rejected, seen_frames, *,
           exposure=None, before_attempt=None):
    for attempt in range(1, plan.retries + 2):
        check()
        req = dict(target, slot=slot, attempt=attempt, window_id=f"w{slot:03}-{attempt}")
        journal.record("request", **req)
        sample = None
        try:
            if before_attempt:
                before_attempt(attempt)
            sample = capture(machine, req, check, journal.root)
            state = sample["readback"]
            _check_setting(state, req["current_a"], plan.tolerance_a)
            if not finite(state.get("scan_k1")) or abs(state["scan_k1"]-req["k1"]) > 1e-6:
                raise RuntimeError("Scan K1 readback mismatch")
            check()
        except BaseException as exc:
            # The image adapter can wrap a stop request as a measurement rejection.
            stopped = exc.__cause__ if isinstance(exc.__cause__, StopStudy) else None
            retry = not stopped and isinstance(exc, rejected) and attempt <= plan.retries
            partial = sample or getattr(exc, "measurement", None)
            if exposure and (sample or isinstance(exc, rejected)):
                exposure(req["window_id"], partial, False)
            journal.record("failure", window_id=req["window_id"], error=str(exc), retry=retry,
                           partial=partial,
                           artifacts=sample["artifacts"] if sample else [])
            if stopped:
                raise stopped
            if retry:
                continue
            raise
        score = score_window(sample, plan.scan)
        ids = {f["frame_id"] for f in sample["frames"] if f.get("frame_id") is not None}
        reasons = []
        if any(f.get("freshness") == "stale" for f in sample["frames"]) or sample["freshness"] == "stale":
            reasons.append("stale_image")
        if ids & seen_frames:
            reasons.append("frame_reused_across_windows")
        seen_frames.update(ids)
        if not score["image_valid"] or not score["charge_valid"]:
            reasons.append("invalid_samples")
        if any(f.endswith("_time_repeated_or_reversed") for f in score["flags"]):
            reasons.append("timestamp_order")
        if len({a["path"] for a in sample["artifacts"]}) != FRAMES:
            reasons.append("missing_raw_frames")
        # Below-threshold charge is a measurement, never a reason to resample.
        if exposure:
            exposure(req["window_id"], sample, not reasons)
        if not reasons:
            journal.record("window", **sample)
            return sample
        retry = attempt <= plan.retries
        journal.record("failure", window_id=req["window_id"], error=",".join(reasons),
                       partial=sample, artifacts=sample["artifacts"], retry=retry)
        if not retry:
            raise RuntimeError("Window rejected: " + ",".join(reasons))


def run_r0(machine, plan, directory, *, cancelled=lambda: False, clock=time.monotonic):
    """Execute under the machine lease and restore the original snapshot even on I/O errors."""
    lease, contract, rejected = _binding(machine, plan)
    with lease:
        start = clock()

        def check():
            if cancelled():
                raise StopStudy("cancelled")
            if clock() - start >= plan.timeout_s:
                raise StopStudy("timeout")

        journal = Journal(directory, dict(plan=asdict(plan), contract=contract))
        outcome = dict(status="completed", restoration="not_needed")
        armed = False
        try:
            check()
            initial = deepcopy(machine.snapshot())
            if hasattr(machine, "device"):
                initial["current_readback_a"] = list(machine.device.readback())
            journal.record("initial", snapshot=initial)
            _check_setting(initial, plan.points_a[0], plan.tolerance_a)
            if not finite(initial.get("scan_k1")):
                raise ValueError("Missing original K1")
            machine.verify_snapshot(initial)
            machine.prepare(initial, journal.root)
            armed = True
            seen_frames = set()
            for slot, target in enumerate(plan.schedule()):
                _point(machine, plan, journal, check, slot, target, rejected, seen_frames)
        except StopStudy as exc:
            outcome.update(status=str(exc))
        except Exception as exc:
            outcome.update(status="failed", error=f"{type(exc).__name__}: {exc}")
        finally:
            if armed:
                # Never let a failed log write, stop flag or expired clock skip recovery.
                try:
                    machine.restore(initial)
                    state = machine.verify_restored(initial)
                    if hasattr(machine, "device"):
                        state["current_readback_a"] = list(machine.device.readback())
                    outcome["restored"] = state
                    _check_setting(state, initial["current_a"], plan.tolerance_a)
                    if (not finite(state.get("scan_k1"))
                            or abs(state["scan_k1"]-initial["scan_k1"]) > 1e-6):
                        raise RuntimeError("Scan quadrupole was not restored")
                    outcome["restoration"] = "verified"
                except Exception as exc:
                    outcome.update(status="restore_failed", restoration="failed", restore_error=str(exc))
        outcome["elapsed_s"] = clock()-start
        if journal.failed:
            raise OSError(f"Journal write failed ({outcome.get('error')}). "
                          f"Restoration: {outcome['restoration']}")
        journal.seal(outcome)
    return outcome
