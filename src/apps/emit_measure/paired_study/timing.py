"""Offline R1 clock and recommendation lifecycle. No hardware or optimizer imports.

All intervals are integer nanoseconds. One owner submits measurement events in
order. Snapshot workers may deliver evaluated proposals in any order. The
underlying journal and immutable selection are serialized by the same lock.
"""
from dataclasses import asdict, dataclass
from functools import wraps
import math
from numbers import Real
from threading import RLock
import time

from .archive import encode

SCAN_WINDOWS = 21


def _ns(value, *, positive=False):
    if type(value) is not int or value < int(positive):
        raise ValueError("An integer monotonic time in nanoseconds is required")
    return value


@dataclass(frozen=True)
class Budget:
    search_ns: int
    preparation_ns: int
    scan_ns: int
    restore_ns: int
    buffer_ns: int

    def __post_init__(self):
        for field, value in asdict(self).items():
            _ns(value, positive=field not in ("preparation_ns", "buffer_ns"))

    @property
    def recovery_ns(self):
        return self.restore_ns + self.buffer_ns

    @property
    def total_ns(self):
        return self.preparation_ns + 4 * self.scan_ns + self.search_ns + self.recovery_ns


@dataclass(frozen=True)
class ActionCost:
    """For C this covers a complete scan. For E it covers a single window."""
    decide_ns: int
    acquire_ns: int
    update_ns: int
    publish_ns: int

    def __post_init__(self):
        for field, value in asdict(self).items():
            _ns(value, positive=field == "acquire_ns")

    @property
    def total_ns(self):
        return self.decide_ns + self.acquire_ns + self.update_ns + self.publish_ns


@dataclass(frozen=True)
class Snapshot:
    proposal_id: str
    version: int
    current_a: tuple
    completed_ns: int
    input_windows: int
    evidence_json: str


class PhaseError(RuntimeError):
    """The caller must stop dispatching work and return to its restore path."""


def _serialized(method):
    @wraps(method)
    def guarded(self, *args, **kwargs):
        with self._mutex:
            return method(self, *args, **kwargs)
    return guarded


def _id(value):
    if not isinstance(value, str) or not value.strip():
        raise ValueError("Nonempty event ID required")
    return value


def _vector(values):
    values = tuple(values)
    if not values or any(isinstance(v, bool) or not isinstance(v, Real)
                         or not math.isfinite(v) for v in values):
        raise ValueError("Expected finite currents")
    return tuple(map(float, values))


class TimedArm:
    """Own one method's timing state, never its devices, model or restoration.

    Callers must restore in a finally block independent of this object. Pass
    Journal.record as the synchronous sink. It must return after the data is
    durable. A failed sink or clock permanently cancels search and verification.
    """

    def __init__(self, method, budget, cost, initial_a, bounds_a, *, stop_at_ns,
                 record, tolerance_a, clock=time.monotonic_ns):
        if method not in ("E", "C"):
            raise ValueError("Expected E or C")
        self._mutex = RLock()
        self._clock, self._sink = clock, record
        self._last = 0
        self.phase = "baseline"
        self.method, self.budget, self.cost = method, budget, cost
        self.batch = SCAN_WINDOWS if method == "C" else 1
        self.bounds = tuple(_vector(b) for b in bounds_a)
        if not all(lo < hi for lo, hi in self.bounds):
            raise ValueError("Invalid current bounds")
        self.initial = self._point(initial_a)
        if type(tolerance_a) not in (int, float) or not math.isfinite(tolerance_a) or tolerance_a < 0:
            raise ValueError("Invalid current tolerance")
        self.tolerance = tolerance_a
        self.stop_at = _ns(stop_at_ns)
        self.opened = self._now()
        self.t0 = self.deadline = None
        self._baselines, self._checks = [], []
        self._windows, self._ids = [], set()
        self._pending = None
        self._history = {}
        self._latest = self._locked = None
        self._frozen = None
        self._restored = self._finished = None
        self._reason = None
        self._write("arm", method=method, opened_ns=self.opened, stop_at_ns=self.stop_at,
                    budget=asdict(budget), cost=asdict(cost), initial_a=self.initial,
                    bounds_a=self.bounds, tolerance_a=tolerance_a)
        if self._now() + budget.total_ns > self.stop_at:
            self.abort("insufficient_total_time")

    def _now(self):
        try:
            now = _ns(self._clock())
            if now < self._last:
                raise PhaseError("Monotonic clock moved backwards")
            self._last = now
            return now
        except BaseException:
            self.phase = "restore"
            self._reason = "clock_failure"
            raise

    def _write(self, kind, **payload):
        try:
            self._sink(kind, **payload)
        except BaseException:
            self.phase = "restore"
            self._reason = "journal_failure"
            raise

    def _require(self, phase):
        if self.phase != phase:
            raise PhaseError(f"Expected {phase}, found {self.phase}")

    def _point(self, values):
        values = _vector(values)
        if len(values) != len(self.bounds) or any(
                not lo <= x <= hi for x, (lo, hi) in zip(values, self.bounds)):
            raise ValueError("Current outside the frozen domain")
        return values

    def _matches(self, values, target):
        try:
            return all(abs(a - b) <= self.tolerance for a, b in zip(self._point(values), target))
        except (TypeError, ValueError):
            return False

    def _unique(self, key):
        if _id(key) in self._ids:
            raise ValueError("Duplicate event ID")
        self._ids.add(key)

    @_serialized
    def abort(self, reason):
        if self.phase in ("restore", "done"):
            return
        self.phase, self._reason = "restore", _id(reason)
        self._write("abort", reason=reason, at_ns=self._now(),
                    pending_action=self._pending[0] if self._pending else None)

    @_serialized
    def can_continue(self):
        """Poll around in-flight work. Never consume the global recovery reserve."""
        if self.phase not in ("baseline", "search", "verification"):
            return False
        if self._now() + self.budget.recovery_ns >= self.stop_at:
            self.abort("global_limit")
            return False
        return True

    @_serialized
    def can_scan(self):
        """Check the global reserve before dispatching either type of held-out scan."""
        if self.phase == "baseline":
            reserve = ((4 - len(self._baselines)) * self.budget.scan_ns +
                       self.budget.search_ns + self.budget.recovery_ns)
        elif self.phase == "verification":
            reserve = (2 - len(self._checks)) * self.budget.scan_ns + self.budget.recovery_ns
        else:
            return False
        if self._now() + reserve > self.stop_at:
            self.abort("insufficient_scan_reserve")
            return False
        return True

    @_serialized
    def baseline(self, scan_id, current_a, *, passed):
        """Accept an independently scored complete scan. Start before optimizer construction."""
        self._require("baseline")
        self._unique(scan_id)
        if type(passed) is not bool or not self._matches(current_a, self.initial):
            self.abort("invalid_baseline")
            return False
        self._write("baseline_score", scan_id=scan_id, current_a=tuple(current_a), passed=passed)
        self._baselines.append(scan_id)
        if not passed:
            self.abort("baseline_rejected")
            return False
        if len(self._baselines) < 2:
            return False
        now = self._now()
        end = now + self.budget.search_ns
        if end + 2 * self.budget.scan_ns + self.budget.recovery_ns > self.stop_at:
            self.abort("insufficient_search_time")
            return False
        self.t0, self.deadline, self.phase = now, end, "search"
        self._write("search_start", start_ns=now, deadline_ns=end)
        return True

    @_serialized
    def remaining_ns(self):
        self._require("search")
        return self.deadline - self._now()

    @_serialized
    def admit(self, action_id):
        """Reserve a complete E window or C scan, including computation and publication."""
        self._require("search")
        if self._pending is not None:
            raise PhaseError("Finish the current action before admitting another")
        self._unique(action_id)
        now = self._now()
        self._write("admission_request", action_id=action_id, at_ns=now,
                    required_ns=self.cost.total_ns)
        now = self._now()
        if now + self.cost.total_ns > self.deadline:
            self._write("admission_denied", action_id=action_id, at_ns=now,
                        remaining_ns=self.deadline - now, reason="insufficient_search_time")
            return False
        self._pending = (action_id, len(self._windows))
        return True

    @_serialized
    def can_acquire(self):
        """Recheck after a variable-duration decision, before the first device request."""
        self._require("search")
        if self._pending is None or self._pending[1] != len(self._windows):
            raise PhaseError("Expected an admitted action before its first window")
        now = self._now()
        required = self.cost.total_ns - self.cost.decide_ns
        if now + required <= self.deadline:
            return True
        action_id, _ = self._pending
        self._pending = None
        self._write("admission_denied", action_id=action_id, at_ns=now,
                    remaining_ns=self.deadline - now, required_ns=required,
                    reason="decision_overrun")
        return False

    @_serialized
    def window(self, window_id, *, charge_pass, accepted=True):
        """Count every exposure. Rejected attempts do not occupy a model slot."""
        self._require("search")
        if type(accepted) is not bool:
            raise ValueError("Expected explicit acceptance")
        if self._pending is None or sum(w[3] for w in self._windows[self._pending[1]:]) >= self.batch:
            raise PhaseError("No open window slot")
        if charge_pass is not None and type(charge_pass) is not bool:
            raise ValueError("Expected True, False or None")
        self._unique(window_id)
        now = self._now()
        self._windows.append((window_id, now, charge_pass, accepted))
        self._write("search_exposure", window_id=window_id, action_id=self._pending[0],
                    completed_ns=now, charge_pass=charge_pass, accepted=accepted, late=now > self.deadline)
        return now <= self.deadline

    @_serialized
    def commit_action(self, *, valid=True):
        """Release one complete, durable batch to the optimizer. Return its version or None."""
        self._require("search")
        if self._pending is None:
            raise PhaseError("No open action")
        aid, offset = self._pending
        windows = self._windows[offset:]
        self._pending = None
        ids = [w[0] for w in windows if w[3]]
        if valid is not True or len(ids) != self.batch or self._now() > self.deadline:
            self._write("action_excluded", action_id=aid, window_ids=ids,
                        reason="invalid" if valid is not True else
                        ("partial" if len(ids) != self.batch else "late"))
            return None
        version = len(self._history) + 1
        self._write("batch_data", version=version, action_id=aid, window_ids=ids)
        now = self._now()
        if now > self.deadline:
            self._write("action_excluded", action_id=aid, window_ids=ids, reason="late_commit")
            return None
        self._history[version] = now
        self._write("batch_committed", action_id=aid, version=version, completed_ns=now)
        return version

    @_serialized
    def publish(self, proposal_id, version, current_a, *, eligible, evidence):
        """Serialize the input-validated candidate first, then timestamp its publication.

        Only this step can replace the latest eligible snapshot. An older
        version or delayed worker can never rewrite the frozen selection.
        """
        if self.phase != "search":
            return False
        self._unique(proposal_id)
        if type(version) is not int or version not in self._history:
            raise ValueError("Proposal must refer to committed search data")
        now = self._now()
        if now > self.deadline:
            reason = "late"
        elif eligible is not True:
            reason = "ineligible"
        elif self._latest and version <= self._latest.version:
            reason = "superseded"
        else:
            reason = None
        if reason:
            self._write("proposal_rejected", proposal_id=proposal_id, version=version,
                        reason=reason, completed_ns=now)
            return False
        point = self._point(current_a)
        payload = encode(evidence).decode("utf-8")
        self._write("candidate_data", proposal_id=proposal_id, version=version,
                    current_a=point, input_ns=self._history[version], submitted_ns=now,
                    evidence_json=payload)
        completed = self._now()
        if completed > self.deadline:
            self._write("proposal_rejected", proposal_id=proposal_id, version=version,
                        reason="late_commit", completed_ns=completed)
            return False
        # The data is already durable. This receipt records the observed return
        # time of that write and cannot advance the publication timestamp.
        self._latest = Snapshot(proposal_id, version, point, completed, version * self.batch, payload)
        self._write("published", proposal_id=proposal_id, version=version, completed_ns=completed)
        return True

    @_serialized
    def freeze(self, *, early_reason=None):
        """Select once. Never refit or solicit another proposal at the deadline."""
        if self._frozen is not None:
            return self._locked
        self._require("search")
        now = self._now()
        if now < self.deadline and early_reason not in ("no_room", "algorithm_stopped"):
            raise PhaseError("Early closure requires an explicit stop reason")
        if early_reason == "no_room" and now + self.cost.total_ns <= self.deadline:
            raise PhaseError("There is still room for another complete action")
        if self._pending is not None:
            self.commit_action(valid=False)
            now = self._now()
        self._frozen, self._locked = now, self._latest
        self._reason = "deadline" if now >= self.deadline else early_reason
        self.phase = "verification" if self._locked else "restore"
        self._write("lock", at_ns=now, reason=self._reason,
                    snapshot=asdict(self._locked) if self._locked else None)
        return self._locked

    @_serialized
    def verification(self, scan_id, current_a, *, passed):
        """A normal negative result still requires the second independent scan."""
        self._require("verification")
        self._unique(scan_id)
        if type(passed) is not bool or not self._matches(current_a, self._locked.current_a):
            self.abort("verification_mismatch")
            raise PhaseError("Verification must use the frozen setting")
        now = self._now()
        self._checks.append(passed)
        self._write("verification_score", scan_id=scan_id, current_a=tuple(current_a),
                    passed=passed, completed_ns=now, proposal_id=self._locked.proposal_id)
        if self._now() + self.budget.recovery_ns > self.stop_at:
            self.abort("verification_overrun")
        elif len(self._checks) == 2:
            self.phase = "restore"

    @_serialized
    def restoration(self, *, verified):
        """Record a separately verified restore. Never use the clock to block it."""
        self._require("restore")
        if type(verified) is not bool:
            raise ValueError("Restoration must be verified explicitly")
        self._finished = self._now()
        self._restored = verified
        self._write("recovery", verified=verified, completed_ns=self._finished)
        self.phase = "done"

    @_serialized
    def summary(self):
        on_time = [w for w in self._windows if w[1] <= self.deadline]
        valid = [w for w in on_time if w[2] is not None]
        hits = sum(w[2] for w in valid)
        count = len(self._history) * self.batch
        used = self._locked.input_windows if self._locked else 0
        return dict(phase=self.phase, reason=self._reason, method=self.method,
                    start_ns=self.t0, deadline_ns=self.deadline, frozen_ns=self._frozen,
                    total_ns=self._finished - self.opened if self._finished is not None else None,
                    overrun_ns=max(0, self._finished - self.stop_at) if self._finished is not None else None,
                    unused_ns=max(0, self.deadline - self._frozen) if self._frozen is not None else None,
                    snapshot_age_ns=self.deadline - self._locked.completed_ns if self._locked else None,
                    no_recommendation=self._frozen is not None and self._locked is None,
                    attempts=len(self._windows), on_time=len(on_time), late=len(self._windows) - len(on_time),
                    valid=len(valid), hits=hits, H=hits / len(valid) if valid else None,
                    model_windows=count, locked_windows=used, unused_model_windows=count - used,
                    proposal_id=self._locked.proposal_id if self._locked else None,
                    at_start=self._matches(self._locked.current_a, self.initial) if self._locked else None,
                    verification=list(self._checks), restored=self._restored)
