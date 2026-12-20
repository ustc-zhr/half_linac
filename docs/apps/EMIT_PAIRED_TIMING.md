# Paired emittance study · R1 timing and recommendation lock

`paired_study.timing.TimedArm` is an opt-in, offline state machine for one
method in one attempt. It has no device or optimizer imports. The ordinary
emittance tools and the R0 runner do not start this state machine. PR4 will
supply algorithm adapters and the owner of the measurement and restore loop.

## Time and stage ownership

All times are integer nanoseconds in the domain of `time.monotonic_ns`. UTC in
the journal is for inspection only. The owner passes one absolute
`stop_at_ns` for the session. Configure a common fixed search duration T for
E and C. Obtain conservative timings from a separate trial. There is no
built-in 55-minute default, point quota, extension or transfer of spare time.

| Stage | Owner action | Rule |
| --- | --- | --- |
| Entry | Create a new journal, then an arm before preparation | Require preparation, four complete scans, T, recovery and buffer. An insufficient budget goes directly to restore. |
| Baselines | Call `can_scan()` before each scan, persist the complete scan and submit its independent score with `baseline()` | Both scans must pass at the same initial setting within the frozen tolerance. Check the phase after a false return. The second durable score starts T before model construction. |
| Search | Call `admit(id)` before deciding, then `can_acquire()` just before dispatch | Cost includes decision, acquisition and settling, model update and publication. Recheck after a slow decision. One E action is one window. One C action is an entire 21-position scan. |
| Completion | Report each `window()` on completion with the paired charge result. Finish with `commit_action(valid=...)` | Only a returned version authorizes delivery to the optimizer. A partial, invalid or late batch has no version. Invalid images can still carry measured charge. |
| Publication | Compute on a detached history and submit via `publish()` | The adapter owns model validity, frozen settings, source, seed and diagnostic evidence. The clock checks the committed version, bounds, ordering and durable completion. |
| Lock | Call `freeze()` at or after D, or supply `no_room` or `algorithm_stopped` for early closure | Idempotent. Keep the last eligible snapshot. Do not call the optimizer at the deadline. No snapshot leads to restore. |
| Verification | Check `can_scan()` and collect two independent scans at the locked setting | A failed charge check still permits the second scan. Neither scan can enter search. A mismatch, interlock or exhausted global reserve stops verification. |
| Recovery | Restore under the existing lease in an unconditional `finally`, check readbacks and call `restoration(verified=...)` | This records a result only. A failed restore prohibits starting the next arm. No automatic apply or restart. |

Poll `can_continue()` during in-flight work as well as checking external stop
and interlock signals. The caller must enforce device timeouts. This object
cannot preempt blocking I/O. A search deadline permits safe wind-down of a
started scan. The global reserve takes priority. On interruption call
`abort(reason)`. The external restoration path must still run if the clock,
model or journal raises. Preserve a failed journal for inspection. Do not
reuse its directory or resume an elapsed clock.

## Evidence and deadline rules

Use a single owner for measurement calls. Send detached worker results through
the owner or the serialized publication call. Give actions, windows, scans and
proposals distinct IDs within the attempt. Use the same monotonic clock for
all events. Keep the raw PR1 windows and scored scans in the journal. Pass
`score_window(window, spec)["passed"]` as the charge result. Unknown charge
is `None`. The adapter must validate membership and order with `score_scan`
before committing a C batch. Rejected attempts keep their exposure and cost.

- D = t0 + T. An input batch or candidate counts when its data append has
  returned from synchronous storage at or before D. The following
  `batch_committed` or `published` receipt records that return time.
  A data event alone is insufficient. A failed receipt cancels the attempt.
- A version covers the committed search prefix. Ineligible or older results
  cannot displace a newer valid snapshot. The lock copies immutable currents,
  the version, input count, completion time and canonical JSON evidence.
  Proposals received after closure cannot trigger further work.
- H uses on-time windows with valid charge pairs, including those in a
  straddling C scan. A zero denominator stays unknown. The summary keeps
  attempts, late arrivals, committed and locked counts, unused model inputs,
  unused time, snapshot age, verification and recovery separate. A return to
  the starting point and absence of a recommendation are explicit. Scoring
  the improvement G requires the baseline and verification arrays in PR4.

## Offline checks

From the repository root run `python -m unittest discover -s tests -p "test_emit_paired_timing.py" -v`.
The suite uses a fake monotonic clock, simulated write delays and faults, and
a temporary sealed journal. It needs no IOC, GUI, wall-clock sleeps or PVs.
