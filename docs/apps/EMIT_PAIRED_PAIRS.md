# R1 paired emittance console

The standalone console runs synthetic pairs and reviews sealed studies. It
does not start an IOC, read live PVs or change the daily optimization panels.
Run from the repository root in the configured Python environment.

```bash
python scripts/run_emit_pair.py --gui
```

Choose the order and shared ICT thresholds. The console starts with synthetic
400/390 pC limits and a 5% drift alert. Use a new directory for every attempt.
**Run demo pair** starts a worker. **Stop & restore** requests cancellation.
Allow the worker to finish recovery before closing. There is no pause, resume,
automatic retry of an arm or action that leaves a recommendation applied.

The top row shows the active arm, phase, remaining synthetic ticks, search
windows and candidate version. Time advances with the fixture, independently
of event processing in Qt. The left panel shows measured wall times separately
for baseline, search, verification and recovery. **View evidence** shows
locked currents, both terminal charge pairs, drift and failure information.
**Open pair** reads a sealed pair directory. **Export CSV** rechecks evidence
before creating a new file.

## Batch use

```bash
python scripts/run_emit_pair.py --demo EC runs/emit_pairs/ec
python scripts/run_emit_pair.py --demo CE runs/emit_pairs/ce
python scripts/run_emit_pair.py --replay runs/emit_pairs/ce
python scripts/run_emit_pair.py --export runs/emit_pairs/compare.csv runs/emit_pairs/ec runs/emit_pairs/ce
```

EC means InfoBAX first and consBO second. CE reverses only execution order.
Both arms use the same [R1 plan](EMIT_PAIRED_R1.md). The demo clock counts
one tick per window and additional synthetic decision ticks for E. Its
169-tick search exercises 12 E windows and eight complete C scans. Neither
the tick rates nor the synthetic beam signals represent measured performance.

## Checks before the second arm

The Python entry point `paired_study.pair.run_pair` accepts a test double or
an injected compatible HALF VM. Pass an absolute stop time in the same domain
as the monotonic clock. It reserves a complete allocation for each arm.
A proposed second plan must match every field of the first. The manifest
records differing field names and preserves a rejected plan.

Each arm independently verifies the starting point under the normal lease.
The second arm also checks the first arm's measurement contract, exposure,
tuning settings and initial QT02 K1 before preparation. A cancellation, failed
restore, invalid baseline, clock overrun or remaining-time shortfall blocks
further work. Missing recommendations and a negative charge verification are
recorded algorithm outcomes. A completed arm with either outcome can still
be paired after verified recovery.

The actual VM current channels and compatible control adapter described in
[the R0 guide](EMIT_PAIRED_R0.md) remain prerequisites for an IOC trial. Finish
R0 and an independent timing run before freezing experimental thresholds,
repeatability tolerances, scan order, settling policy, action costs and T.

## How to interpret an export

- The pair directory contains the immutable plan in `pair.json`, the outer
  journal and seal, one child directory per attempted method, and
  `summary.json`. Keep them together with all raw frames. A missing seal
  indicates an interrupted archive. Inspect it and check restoration before
  starting a fresh attempt. Do not combine parts of separate attempts.
- Replay checks file digests, arm membership and request order, recalculates
  both sets of scores and reproduces each recommendation. Shuffled journal
  lines are accepted only when sorting by sequence restores the exact sealed
  bytes. Missing, duplicated or changed evidence blocks export.
- H is a fraction. G and signed changes are percentages. Both differences
  use **E minus C** in percentage points. The CSV keeps the original order,
  thresholds, baseline and final emittances, terminal ICT values in pC,
  search and verification counts, times and restoration status. A blank
  comparison denotes an incomplete pair or a missing denominator.
- Within-arm drift and the gap between baseline means use
  `200 × abs(a - b) / (a + b)` percent. Exceeding the frozen tolerance flags
  a pair without dropping it. Readback differences are signed E minus C.
- The batch summary counts supplied plans, started and complete pairs,
  flagged pairs and valid H comparisons. It reports unweighted paired means
  and a separate sensitivity mean with zero difference for each missing pair.
  Interpret these as descriptive checks. Inspect the per-pair data and
  configuration digests before pooling different conditions.
