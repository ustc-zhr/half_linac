# Paired emittance study · R1 single-arm execution

This opt-in entry point runs one method per new directory. It accepts an
injected test double or a compatible HALF VM adapter only. The CLI cannot
construct an EPICS device. It offers synthetic runs and read-only verification.

```bash
python scripts/run_emit_r1.py --demo E /tmp/r1-e
python scripts/run_emit_r1.py --demo C /tmp/r1-c
python scripts/run_emit_r1.py --replay /tmp/r1-e
python scripts/run_emit_r1.py --replay /tmp/r1-c
```

The fixtures deliberately use small numerical models, synthetic images, a
narrow current range and artificial ticks. They exercise 10 + 2 E queries and
6 + 2 C scans. Their gains, rates and time budgets have no experimental meaning.
They do not validate an IOC. See [R0](EMIT_PAIRED_R0.md) for VM prerequisites.

## Protocol

Call `run_arm(machine, plan, method, directory, stop_at_ns=..., cancelled=...)`.
Use the same immutable `R1Plan` for both methods. Pass an absolute stop time
from the same monotonic clock. Freeze the window noise floors, calibration,
current domain, readback tolerance, two explicit pC thresholds, random seeds,
retry count, E refresh interval, EI exploration and conservative timing costs
from a separate trial. There is no default operating time limit. No pair is
automatically started or resumed. Recheck configuration and restoration before
any separate attempt.

- Both methods begin at O with two independent 21-position scans. Each
  requires a physical horizontal fit and both trimmed ICT means above or at
  their respective limits. The ordered grid can run either way. Its 21 values
  must match the evenly spaced fixed virtual scan. The archived transfer rows
  follow physical scan order. Measurement scoring uses the per-frame fit.
- The clock starts after both baselines are persisted. See
  [timing rules](EMIT_PAIRED_TIMING.md). Published recommendations alone may
  be locked. A failed frame can contribute valid charge exposure. Retried
  samples occupy a model slot only once. A low charge never triggers a retry.
- **E** trains ordinary width GPs on search windows only. Each ICT receives
  one starting-current observation from the mean of the two independently
  trimmed scans. Its uncertainty uses the existing block-mean estimator across
  42 windows. The resolved noise floor includes the median baseline window
  error. E takes 10 initial queries and retains continuous K1, the 0.01 query
  weight floor, repeat penalty, 0.95 joint charge probability and 0.75 valid
  fraction. The numerical count cap is set to the platform maximum. A detached
  checkpoint supplies the recommendation at initialization, at the configured
  interval and when another full action no longer fits with a publication.
- **C** seeds the existing constrained EI implementation with objective 0.5
  and the averaged pair of trimmed charges. Six Latin hypercube scans complete
  the seven-point design. Each finite search fit contributes
  `emit / (emit + mean_baseline_emit)` and both measured charges, including
  infeasible observations. Only eligible search scans compete for the lock.
  Equal minima keep the earliest scan. The old callback API and the time-gated
  query stream share the same numerical implementation.
- A lock receives two new independent verification scans, even when the first
  charge check fails, subject to operational stops. Verification cannot update
  a model. Recovery runs under the same lease in a finally block. There is no
  operation to leave the machine at the recommendation. A failed restore
  overrides the operational status and retains the measurement outcome.

## Results and evidence

`timing.H` is the fraction of valid, on-time search charge pairs passing both
thresholds. It is null with no valid pair. The exposure block also gives
per-channel counts, conservative H, longest low-charge streak and joint hits
per minute of allocated T. A missing pair breaks a streak. Late windows and
model counts are reported separately. Both initialization and active search
contribute to H.

`metrics.G` is a percentage. Use the positive part of the signed reduction
from the mean of the baselines to the mean of the verifications. No eligible
lock, return to O, failed verification or non-improvement gives zero. An
interrupted or failed measurement gives null. Keep the signed result when both
pairs have valid fits, including a failed charge check.

The sealed event stream contains raw-file checksums, request and attempt IDs,
each scan score, the optimizer seed, query and observation history, snapshots,
terminal scores, timing and recovery. Replay verifies the files and recomputes
the scans and scores. It independently reselects C's best eligible scan or
evaluates E's locked checkpoint at the recorded version. Use the original
numerical environment for the latter. A replay mismatch is an audit error and
never changes the recorded lock. Pair order, comparison UI and cross-arm
configuration checks belong to the next integration step.
