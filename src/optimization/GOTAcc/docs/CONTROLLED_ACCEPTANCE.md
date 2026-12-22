# GOTAcc 1.5.0 Controlled Acceptance

On 2026-12-22, the V2.1 review on `research/quadrupole-movement-v1`
used Python 3.11, PyTorch 2.12.0, BoTorch 0.17.2, GPyTorch 1.15.2 and
PyQt5 5.15.10 on CPU with Qt offscreen. EPICS tests used in-memory devices.

## Results

- All 467 tests passed with no skips. The suite emitted 45 GPyTorch
  small-noise warnings and two PyTorch deprecation warnings.
- Across 1,584 compatibility checks against `b76491f`, 20 decisions changed.
  Only online Distance and Direction for ConsMGGPO-SO and its four aliases
  became available, tested in lower and upper case.
- The original multi-objective ConsMGGPO ran 14 paired cases with 224
  evaluations per version. All 84 pairs of result files and comparison
  records matched byte for byte.
- ConsMGGPO-SO completed 14 cases covering Studio Worker, the YAML runner,
  both readback settings and a Delta Link follower. Candidate rows,
  objectives, constraints, feasibility, population and best point matched
  the Studio Off control. Separate tests covered independent knobs without
  readbacks, cancellation, stop, abort, step rejection and simulated failures.
- Offscreen Studio ran a real worker thread and reopened both single-objective
  archives. Tied feasible scores retained the first candidate in proposal
  order. With no feasible point, Set Best stayed disabled after reload.
- An isolated process ran the unpacked `gotacc-1.5.0-py3-none-any.whl`.
  CLI help passed. Off, Distance and Direction each evaluated 16 candidates
  with 10 feasible points and the same best solution.

## Scope

The [movement guide](movement_policy.md) describes the supported modes.
The script runner still passes batches directly to the EPICS backend in Off
mode. The Off control used Studio. No IOC or accelerator was connected.
These checks do not establish physical settling, magnetic response or live
recovery.

---

# GOTAcc 1.4.0 Controlled Acceptance

On 2026-12-21, the local branch `research/quadrupole-movement-v1` was
tested on CPU with Python 3.11, PyTorch 2.12.0, BoTorch 0.17.2, GPyTorch
1.15.2 and Qt offscreen. This review used in-memory EPICS devices only.
No IOC or accelerator was connected.

## Results

- The complete suite passed all 415 tests with no skips. It emitted 45
  GPyTorch small-noise warnings and two PyTorch deprecation warnings.
- All seven built-in benchmarks were exported, reloaded and evaluated with
  movement off and enabled. Online exports for all four modes loaded and
  built a backend without PV access.
- A Studio archive ran through the script runner using ConsMGGPO and
  Direction. In three batches of 8, 4 and 4 candidates, 11 visits changed
  position. All 16 rows matched the independently recorded setpoints,
  Delta Link follower, two objectives, two constraints, feasibility and
  status. The run ended at the final candidate. An explicit restore then
  returned the simulated device to its initial settings.
- A locally built `gotacc-1.4.0-py3-none-any.whl` was unpacked in a temporary
  directory. A separate process loaded its modules and ran an exported
  three-objective DTLZ2 task with NSGA-II and Direction for 12 evaluations.
  CLI help and package version checks passed.

## Scope

See the [movement guide](movement_policy.md) for current settings and limits.
Off preserves the previous evaluation path. In particular, the script runner
does not split an EPICS batch into single-point evaluations in Off mode.
Reordering tests verify the association of returned data with candidate
indices. They do not establish settling, magnetic response or live recovery.

---

# GOTAcc 1.3.0 Controlled Acceptance

Date: 2026-08-27  
Branch: `policy-runtime-polish-phase14`  
Scope: GUI redesign, Machine Profile/PV Mapping workflow, online write guards,
and objective/constraint Policy workflow.

## Environment

- Python: `/home/zhanghaoran/anaconda3/envs/half_linac/bin/python`
- GUI platform: Qt offscreen
- EPICS: test doubles only; no IOC connection and no real `caput`

## Results

- Full repository suite: 89 passed.
- Controlled online-safety and Policy suite: 43 passed.
- Python source compilation: passed.
- CLI `--help` and package import/version check: passed (`1.3.0`).
- Local wheel build with pip/setuptools, without dependencies or build
  isolation: passed (`gotacc-1.3.0-py3-none-any.whl`).
- Offscreen `MainWindow` construction and final Policies/Templates navigation:
  passed.
- Bundled Python/YAML TaskConfig and PV-library loading: passed.

The controlled suite covers explicit Online Start/write authorization, frozen
run-task identity checks, cancellation without backend creation, restore paths,
Machine Profile version validation, named Policy target validation before any
write, FEL/BPM compatibility, Policy ordering controls, and Policy trigger event
routing.

## Observations

- Four full-suite warnings come from Matplotlib `tight_layout` in the reduced
  offscreen test window. They do not fail rendering or application tests.
- Matplotlib may use a temporary cache under `/tmp` when the user configuration
  directory is not writable in the controlled environment.

## Exclusions

- No real accelerator or production IOC was connected.
- No live PV read/write timing, network failure, or hardware interlock behavior
  was validated.
- Online safety is therefore not claimed from this acceptance alone.

## Conclusion

The branch is ready for operator review in a dedicated dry-run or virtual IOC
environment. A real-machine release still requires site-controlled acceptance
under the facility's authorization and restoration procedures.
