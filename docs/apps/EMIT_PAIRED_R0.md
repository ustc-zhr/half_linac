# R0 timing and repeatability study

This is an opt-in offline study. The VM-profile integration test supplies its own
in-memory devices. There is no live backend, optimization, automatic application
of candidates or resume mode.
The command-line interface only accepts a synthetic run or an existing journal.
The synthetic coordinates, charge limits, images and timestamps are examples.
They are not hardware settings or measured machine performance.

## Run and verify locally

Run from the repository root with Python, NumPy and Pillow available. Choose
a new output directory outside source control for each attempt.

```sh
python scripts/run_emit_r0.py --demo /tmp/half-r0-demo
python scripts/run_emit_r0.py --replay /tmp/half-r0-demo
python -m unittest tests.test_emit_paired_study tests.test_emit_paired_r0
```

The first command acquires three frames and three samples per ICT at each
scheduled window. It writes the raw arrays, a checksummed event journal,
`summary.json` and a review sheet in `preview.png`. The sheet displays the middle
frame at the first, central and last settings of each scan. Panel intensity is
scaled independently for visual inspection. Use the raw arrays for analysis.

Replay reads the original journal, verifies the referenced image bytes and
schedule, recomputes the report, and checks any saved summary for equality.
It never issues another measurement. A failed, timed-out or stopped study
returns nonzero even when its journal is intact. If writing the journal fails,
the runner still attempts restoration before returning the error. Do not
treat unsealed directories as complete attempts.

## Sequence and outputs

1. Hold O for four cycles of three specified K1 positions with five windows
   per position. This gives 60 timing windows, 20 at each setting.
2. Acquire independent 21-position scans at O, P, Q, O, Q, P, O in order.
   The 147 scan windows bring the nominal total to 207 windows and 621 frames.
3. Restore and verify the original snapshot even after interruption, without
   extending acquisition past the study time limit. A retry adds a unique
   attempt ID at the same scheduled slot. Valid low charge is never retried.

The report separates accepted acquisitions from rejected or interrupted attempts.
It includes timing by position, ICT charge and image-width scatter, discrepancies
between setpoints and readbacks, available source and host clock offsets,
common-event ID coverage, and the accepted and rejected attempts. The first,
middle and last scan all use O. The report compares the per-frame least-squares
fit to the mean-width fit and shows the first-to-last relative drift and sample
coefficient of variation within each setting. Charge failures remain visible
in the independent per-scan scores. Drift is descriptive, not a calibrated
uncertainty. See [the shared measurement contract](EMIT_PAIRED_MEASUREMENTS.md).

Frame receipt timestamps are taken on the host before fitting or compression.
They are not camera timestamps. A source without frame IDs or event tags yields
unknown coverage and a null event match fraction. No pulse matching is inferred
from file names, receipt order or timestamp proximity. Missing raw frames,
repeated frame identifiers, or reversed within-window timestamps are rejected.

## VM integration

The current HALF VM maps the QT02 K1 value, PRF09 image and two ICTs. It lacks
current setpoints and readbacks for SS01, SS02, SM01 and QT02. The standard
`FrameworkMultipointMachine` constructs a real-only `EpicsVariableGroup`. It
cannot drive these supplies through the current VM. Do not substitute real
channels. Run the following in the Linux repository environment.

```sh
python scripts/check_emit_r0_vm.py
python -m unittest tests.test_emit_paired_vm
```

The first command only checks VM mapping and exits 1 for any missing channel.
The second exercises the VM profile, control lease, shared acquisition path,
charge monitors, Gaussian image fits, both reconstructions, archive replay and
restore verification using injected supplies and image arrays. It does not
test an IOC, Elegant or beam response. The synthetic frames have receipt times
but no camera source clock or event ID.

The following API requires an explicitly supplied, VM-compatible adapter.
No machine is opened on import. The caller must supply the measurement contract,
horizontal transfer rows on the exact scan grid, study bounds, and independently
chosen O/P/Q points.
The host must supply any camera or pulse metadata it can actually observe.
Do not reuse the demonstration settings. Values for thresholds and timing are
deliberately not defaulted.

```python
from half_linac.src.apps.emit_measure.paired_study.evaluate import ScanSpec
from half_linac.src.apps.emit_measure.paired_study.r0 import Plan, run_r0
from half_linac.src.apps.emit_measure.paired_study.r0_report import save_report, save_preview

scan = ScanSpec(limits_pc, contract["scan_k1"], contract["domain"]["energy_mev"],
                contract["projections"]["x"])
plan = Plan(scan, points_a, bounds_a, timing_indices, tolerance_a, timeout_s, retries=0)
outcome = run_r0(machine, plan, new_directory, cancelled=stop_event.is_set)
report = save_report(new_directory)
if outcome["status"] == "completed":
    save_preview(new_directory, machine.measurement.pixel_shape)
```

The three current vectors and bounds follow SS01, SS02, SM01 order. Timing
indices are distinct zero-based indices on the 21-point QT02 grid. The injected
adapter must provide PRF09 horizontal Gaussian fits, two three-sample nC monitors
in ICT01/ICT02 order, a finite original K1 and verified readbacks. Existing
motion limits, operating-condition checks, write policy and restoration helpers
remain in that adapter. The study acquires its own lease, so invoke it outside
an already held lease. Run the VM path in the configured Linux repository
environment. The demo exercises the runner and archive without a control system.
