# VM Workbench

The HALF and IRFEL VM GUIs share an English observation workbench. Launch the
Virtual Accelerator from Control Room as before. Start softIOC, then the VM.
`Process Running` describes the IOC supervisor process; it is not a PV readiness
claim. `Ready` identifies a completed calculation from this GUI session.

Before startup, **Configured source** and **Lattice preview** show the setup for
the next run. If a previous result is available, both plots show that run with
its own source, calculation number and completion time in Beijing time.
An empty workbench shows **Waiting for first simulation**.

Configuration stays in the left sidebar while the beamline and diagnostics
occupy the right workspace. **Both plots**, **Beam parameters** and **Screen**
choose the diagnostic layout. Returning to both plots restores their previous
widths and selected screen. The screen readouts show finite population RMS X/Y
in mm from the displayed result. Missing screen data clears these readouts.
The result identity and export action sit above the plots.
The compact header separates IOC/VM process state from result identity. Completion
time appears with the displayed result. Pending and failed calculations explicitly
identify the retained previous result; a stopped VM's saved result is neutral unless
publication was incomplete. Plot selectors and toolbars share an aligned top edge,
with screen readouts and emittance options below their plots.
Result state has its own heading; the metadata line identifies the displayed run,
completion time and beam. An upstream request is explicitly marked as pending and
not active in the displayed result, even when that result is current for the active beam.
In profile, phase-space and time–energy views, a caption identifies the readouts as
X–Y screen statistics from the same run. Missing or non-finite RMS values show a dash
and a specific explanation; available values remain visible. X/Y particle profiles
use the same plane colors as the beam-parameter curves.
Manual plot zoom and pan survive result refreshes, theme changes and baseline
overlays for the same metric and diagnostic location. **Home** fits the latest
data, including a visible baseline. Changing metric, projection, diagnostic
location or plotted route resets the view. Plots left at Home continue to autoscale.
Readouts use six significant digits, scientific notation for small/large values,
and `0` for signed zero; unavailable values remain a dash. Hover over numeric
readouts or restore-table cells for full precision. PV and model values are
aligned with explicit units. Editable targets keep their complete input text;
display rounding does not change submitted values or validation.

Hover over a beam-parameter curve to read the nearest recorded sample, with units
and the displayed curve's plane or scalar labels. ELEGANT uses `s`; IMPACT-T uses
native mean `⟨z⟩` from the cathode. Values are not interpolated. At duplicate
positions, the sample nearest the pointer vertically is used for both planes.
Readouts follow the displayed result, excluding baseline overlays. A dashed
vertical guide locates the selected sample, with matching-color dots for its
visible plane values. The readout box avoids covering these dots when space
allows. Both the readout and markers hide during pan/zoom, on leaving the plot,
and when the result or view changes; exported plot images exclude them.

The device list opens on **Adjustable** magnets. Choose **Diagnostics** to find
configured diagnostic devices, or **All elements** to inspect the whole line.
Search applies within the chosen filter. Click a symbol on the beamline to
reveal that occurrence in the list. Scroll to zoom, drag to pan, or use **Fit
Line** to see the full route. **Expand** gives the schematic more room;
**Compact** restores the previous split. Model parameters are
read-only. Select a writable magnet to open its VM editor. Beam source,
usedline, segment and error controls are in separate tabs.
The injector schematic reserves space for both label rows and the wrapped detail
below. In narrow views, selected elements and major structures take label priority;
hover still provides full details for every element. The window respects the
content's minimum height so the diagram and diagnostic footers remain visible.
The device list and inspector have a draggable divider. The first editable magnet
opens enough inspector space for its controls; a manually adjusted split is retained.
Magnet drafts show **Not applied** and a change from the original setting in display
units. Model details follow the editor and remain expandable. Beam-source actions
stay at the bottom of their tab, with a short explanation when calculation is disabled.
Device rows mark unapplied drafts with a dot and conflicting drafts with a diamond;
hover for the state. Repeated occurrences of the same magnet share the marker.
Discarding or successfully applying a draft clears its marker. An empty search
explains how to recover; the search field's clear button restores the current filter.

On close, the workbench saves display preferences in each machine runtime directory's
`.vm-workbench/view.ini`: window geometry, splitter sizes, plot mode, theme, curve and
screen choices (including emittance options). Screen identity uses name and occurrence,
so reordered elements retain the selection. Missing screens fall back to an available
image; unavailable saved projections fall back to X–Y. Preferences do not restore
magnet drafts, baselines or machine inputs. Curve legends sit above the data area,
including baseline traces; exported plot images retain these legends.

On HALF, choose **BEAMLINE → IMPACT-T** to inspect the nominal P0 injector
before starting either engine. Distances are measured from the cathode. The
gun, RF structures and solenoids share the beam axis. SS01 and SS02 are about
4 cm long. SM01, SL01-1 and SL01-2 are about 40 cm long and drawn taller
behind the RF structures. Vertical sizes are schematic. Click the RF strip or
the exposed coil above or below it to select either at an overlap. Hover or click a body
to see its center, length and longitudinal range. Plane 264 at 9.2994809 m is
the handoff to the ELEGANT `ALL_MAIN / C#1` entrance at s = 0 m. Use the **ELEGANT** tab to return to
the downstream layout. Each view remembers its zoom and selection.

On HALF, the beamline stage tabs also select the diagnostic stage. **IMPACT-T**
opens Beam Source and shows **Exit statistics**, the plane-264 image, X/Y profiles,
X/Y phase spaces and time–energy. These use the phase-gated handoff particles
actually supplied to ELEGANT. Exit statistics include particle count, charge,
reference momentum, mean kinetic energy, RMS energy spread, transverse RMS sizes,
RMS bunch duration and normalized emittances, with explicit units. Phase-space
angles use transverse momentum divided by longitudinal momentum. The stage identity
shows its upstream job, completion time and whether preparation reused a cache.

IMPACT-T also offers **Orbit** (mm), **Beam Size** (mm), **Normalized Emittance**
(mm·mrad) and **Kinetic Energy** (MeV) from its native statistical ensemble,
before the exit phase gate. The caption distinguishes this population from the
phase-gated exit views. The horizontal axis is native mean longitudinal position
⟨z⟩ from the cathode; samples beyond plane 264 are excluded, and the last native
sample is retained without inventing an endpoint. ELEGANT keeps its own s = 0 at
the entrance; the two stages are not spliced into one curve.

The supported P0 new-output layout is defined by
[IMPACT-T Output.f90](https://github.com/impact-lbl/IMPACT-T/blob/master/src/Contrl/Output.f90):
`fort.18` column 4 supplies mean kinetic energy; `fort.24/25` columns 3, 4 and 8
supply X/Y centroids, RMS sizes and normalized emittances. Column 2 is mean z in
metres. Transverse positions convert m → mm, and normalized emittances convert
m·rad → mm·mrad. X/Y time and position samples must agree. Other layouts,
nonfinite values and mismatched samples are explicitly unavailable. Missing or
corrupt native files affect only their dependent curves; the stage identity
reports unavailable metrics and its tooltip explains why. No Twiss, dispersion,
geometric emittance or intermediate particle screens are synthesized for IMPACT-T.

Both stages follow the displayed successful calculation. A pending or failed
upstream request retains the previous matching chain. Missing or damaged IMPACT-T
data shows an unavailable message while ELEGANT results remain usable. Selecting
**Devices** returns to ELEGANT; magnet drafts remain intact. Magnet baselines and
restore controls belong to ELEGANT. Each stage remembers its metric, screen,
projection and manual plot view; stage and selector preferences persist per machine.

New upstream archives include a bounded diagnostic record. Old archives are
converted read-only in the background after checking the active beam and source
checksums; no solver runs and no original artifacts are changed. Export includes
both stages and their dependencies, which remain resolvable after moving the ZIP.

The screen selector also offers X/Y phase space and time–energy projections for
new runs. **Export run…** saves the displayed calculation, raw outputs, logs,
inputs and upstream dependencies to a checksummed ZIP in the background. Runs
are retained in `.vm-workbench/runs/`; automatic retention is not yet enabled.
Old plot-only observations require a new calculation to obtain raw artifacts.
See [shared tracking and portable archives](DT/SHARED_TRACKING_RUNTIME.md) for
the result contract, DT viewer, export layout and offline verification commands.

For ELEGANT, the center **Beam Parameters** plot offers Orbit (mm), beta functions (m),
dispersion (m), tracked RMS Beam Size (mm), Orbit Angle and RMS Divergence (mrad),
and the following parameters:

- Emittance (mm·mrad): normalized or geometric projected RMS X/Y emittance,
  with an optional removal of dispersion contributions. Defaults to normalized,
  with dispersion included.
- Kinetic Energy (MeV): electron kinetic energy evaluated at the mean momentum
  `pCentral * (1 + Cdelta)`, approximating mean kinetic energy for narrow spreads.
- RMS Bunch Length (ps): RMS bunch duration `St`.
- Relative Momentum Spread (%): `100 * Sdelta / (1 + Cdelta)`, normalized to
  local mean momentum; this is not an exact relative energy spread.
- Transmission (%): surviving macroparticles relative to the first recorded
  position, reflecting only losses represented by the simulation model.

ELEGANT curves support baseline overlays. Existing `.cen`, `.sig`, and `.twi` files
are each loaded once per collection, with no extra tracking or particle analysis.
Changing the plot selection uses the stored snapshot. New parameters become
available after restarting the updated VM runtime and completing a calculation.

The independent WATCH selector keeps the chosen screen and projection across
magnet adjustments. For example, selecting QT02 displays Twiss while PRF08
continues to show its X–Y image. The screen follows its name and occurrence
when lattice indices change. If it leaves the route, the selector prefers the
first screen with an image. The image view shows population RMS and centroids
in mm. Missing, disabled, ambiguous repeated WATCH,
and stale output files have explicit unavailable messages. Twiss is never used
as a substitute for tracked RMS size.

Input changes mark the previous result out of date. A failed run retains the last
successful result, and a diagnostic publication failure is shown separately from
simulation success. Expand Show Log for subprocess output and failure details.
Closing the window stops only processes started by that window, asynchronously.

## Observation contract

`common/start_VM.py` hashes the effective runtime input. The default ELEGANT path freezes each new
input into `.vm-workbench/input.json` next to the live runtime JSON. The frozen input enables
`run_setup.sigma = %s.sig`; the live configuration and PV mappings are unchanged.
Changes arriving during a calculation are coalesced into the next latest version.
A failed version is retried after a new input change or VM restart.

`.vm-workbench/status.json` is atomically replaced and includes session UUID,
process ID, calculation number, phase, input/result versions, last success UTC
time, elapsed seconds, error, and per-category publication success. The GUI
passes `HALF_VM_SESSION` to its child and never interprets another session as ready.

`.vm-workbench/result.json` contains a complete bounded plotting snapshot:
occurrence-indexed elements, named curves with units, and WATCH histograms and
statistics. Each snapshot includes the session, calculation and input version.
The GUI verifies the plotting snapshot against the completed run manifest in a
worker thread. It can recover the last intact completed frame when the latest
snapshot is missing or damaged. Older snapshots without a manifest require a
matching worker status. Only a matching current-session result can appear as
**Latest Result**.
These runtime artifacts and generated `.sig` outputs are ignored by Git.

## Interface references

The workspace styling follows the Digital Shadow GUI reviewed in
`feature/digital-shadow-poc`, including the light/dark colors, left configuration
pane, compact readouts and expandable details. Two public implementations
informed the layout and interaction review.

- LUME Visualizations keeps screen selection, input controls and beam frames
  together, and rejects superseded evaluation responses. The VM retains its
  existing result-version checks and independent screen selection.
  [InteractiveTab source](https://github.com/slaclab/lume-visualizations/blob/main/webapp/frontend/src/tabs/InteractiveTab.tsx)
- Sirepo/elegant places simulation status and controls alongside result reports,
  showing reports when frames are available. The VM provides a waiting state,
  a visible result identity and selectable plot layouts.
  [Visualization source](https://github.com/radiasoft/sirepo/blob/master/sirepo/package_data/static/html/elegant-visualization.html)

## Verification

Run `python3 -m unittest discover -s tests -p 'test_vm_workbench*.py'` with the
repository's `half_linac` Python environment to include offscreen GUI checks.
Also run `python3 -m compileall src/virtual_machine`, `bash scripts/check.sh`, and
`python3 scripts/smoke_gui_layouts.py virtual_machine virtual_machine_irfel`.
The workbench unit tests run offline. For an interactive check, adjust a beam setting,
verify the pending/ready transition and refreshed curves/screens, and check the
consumer apps receive their diagnostic PVs. Beam Size becomes available after a new successful
run produces sigma output.

**Set Baseline** captures the latest successful result and verified magnet settings
in memory for this session. The bar identifies its Run and capture time in Beijing
time; hover for the result completion time and session. **Replace Baseline** captures
a new reference. Screen comparison aligns current, baseline and signed difference
in mm; zero is a real zero and a dash means unavailable. Curves and screen comparisons
require a compatible displayed result, so an unrelated saved frame is never overlaid.
Incompatible baselines explain the changed route, source, model or configuration and
point to a new capture after a successful run.

**Restore Magnets** previews each changed magnet, field, current value, target,
signed change and unit before confirmation. Its delta is target minus current;
screen comparison uses current minus baseline. Restoration keeps the existing
per-write checks. Cancellation stops subsequent writes without undoing confirmed
ones. Export stays disabled while a ZIP is being prepared, including during GUI refresh.

## HALF staged tracking

Start the virtual IOC and VM, select the full `ALL_MAIN` line, then choose **Beam Source → IMPACT-T → ELEGANT**. The default P0 benchmark is `src/virtual_machine/half_impact_t/p0/` in this checkout. For a new checkout, copy the P0 `impact-t/input/`, `impact-t/inputs.sha256`, `impact-t/engine/`, and `comparison/impact-elegant-offline/` handoff JSON, entrance JSON and its referenced particle NPZ into that directory, preserving the relative paths. These local files are ignored by Git. `HALF_IMPACT_BENCHMARK` can select a different copy. Set **IMPACT-T library directory** in the panel or use `HALF_IMPACT_LIB_DIR`.

Click **Compute upstream** for the P0 nominal case. For an altered case, enable **Custom working point** and enter the gun voltage magnitude in kV, all five coil currents in A, or both. The five currents use the HALF measured excitation curves. Editing saves a local draft. Submission freezes the inputs and starts one cancellable job. The current beam continues to drive the VM during the calculation. Once the new beam is ready, the VM tracks the latest downstream settings and switches the active beam after successful diagnostic publication. Select **Generated Bunch** or **SDDS Beam** and apply to leave staged tracking.

**Numerical settings → Macroparticles** controls simulation sampling independently of **Custom working point**. The default is 40,000; integers from 2 to 40,000 are accepted. Smaller counts retain the first reference particle and sample the remaining P0 particles without replacement using a fixed seed. The source current and total initial charge are preserved, and the macrocharge and diagnostic count use the selected count. The original 40,000-particle case keeps its inputs byte-for-byte. The job summary shows the input count, while the handoff tooltip reports surviving particles. Requests, manifests, selected source particle IDs and cache keys record the numerical choice. Lower counts increase sampling noise; the existing 72×72×64 PIC mesh and 1 ps time step still contribute to runtime, so speedup must be measured. Changing the count requires a new **Compute upstream** submission.

**Emitted charge [pC]** sets the positive source charge magnitude independently
of **Custom working point** and the macroparticle count. Leave it empty to retain
the exact P0 input (approximately 522.374 pC). A manual value changes the staged
IMPACT-T current using `I = Q × f_RF`, preserving the source particle distribution
and RF frequency. The surviving, phase-gated exit charge is calculated from the
same source macrocharge and may be smaller. This is not a target exit charge.
Changing emitted charge requires **Compute upstream**; requests, cache identities
and run archives record it. The current beam remains active until the new result
is successfully published.

When a compatible staged beam is active, settings that differ from it are marked
**Not applied**. Hover over a marked field for its current and draft values.
**Load current parameters** replaces only the editing draft with the active beam's
recorded settings; it does not submit a job or change the current beam. A pending
calculation does not replace this comparison reference. Legacy records use the
existing numerical defaults and leave unrecorded local resource paths unchanged.

The nominal handoff sends particles from IMPACT-T plane 264 at 9.2994809 m to `ALL_MAIN / C#1 entrance`. IMPACT-T includes the last 100 mm of drift. ELEGANT applies zero additional drift and uses the exported charge, reference momentum and absolute clock. The mechanical reference remains provisional. [Physics and regression reference](DT/IMPACT_ELEGANT_DIGITAL_SHADOW_HANDOFF_20261119.md)

The job row shows its phase, stage progress and elapsed worker time. **Prepared**
means the upstream beam is ready and downstream tracking is pending or running;
**Completed** follows successful diagnostic publication. **Beam active** appears
only when the displayed current frame identifies that job. Completed, failed and
cancelled jobs retain a compact **Last job** receipt, including after reopening
the GUI. Cancelling a running job waits for worker acknowledgement; withdrawing
a request before the worker reports progress does not leave the controls busy.
An unfinished record from a previous VM session is marked unconfirmed and does
not prevent a new submission.

**Job details…** shows the frozen submitted parameters, full status and available
logs for that job, including cached upstream stages and the downstream attempt.
Select a log and use **Refresh** to read its latest tail (up to 64 KiB). A details
window stays attached to its original job when a new job starts. Validation
failures before engine startup may have no log. After a failure or cancellation,
the editing draft is retained; correct it as needed and use **Compute upstream**
again. Older status records may lack elapsed times or log locations.

Stage archives, cached beam references and job status live under `.vm-workbench/tracking/`. The effective VM input version includes the active beam. Pending jobs and drafts have a separate identity. Repeated submissions verify each stage's input dependencies and cached beam. Changing a downstream magnet tracks with the active beam immediately. After restart the worker checks the active beam metadata and particle checksum before tracking.

After a staged beam becomes active, **Active beam** shows the model chain, working point and job ID. The handoff line gives the exit plane, reference momentum, charge magnitude and weighted horizontal/vertical population RMS sizes. Hover over it for the macroparticle count (particle beams) and how each upstream stage was prepared for that submission. A cached handoff has passed the same beam checks as a newly computed one. Later downstream adjustments continue to use the active handoff. Older active records display their identity and settings until a new submission supplies the physical summary.

### Adding an engine

Add an adapter module under `src/virtual_machine/tracking/` and use its module name as the stage `kind` in the machine's `virtual_machine.json`. List the stages in beam order with their start and end boundary IDs. A stage's optional `resources` map accepts repository-relative paths, absolute paths or a single `$ENV_NAME` per resource. An object with `env` and `default` keys allows an environment variable to override a default path. The panel uses the same path rules for overrides. Submission stores the resolved paths for the worker. The HALF entry is a two-stage example. Each adapter provides the following interfaces.

| Interface | Responsibility |
| --- | --- |
| `describe(spec, config, runtime)` | Declare the entrance and exit beam contracts and supported terminal diagnostics. A source can generate its own beam. Each physical handoff has a machine, versioned lattice, line, element occurrence, edge, clock and particle or moment representation. |
| `fingerprint(stage, settings, context)` | For stages producing a reusable beam, identify every effective setting, resource, executable/model and calibration version used. Return `None` when deterministic reuse is unavailable. |
| `run(stage, context, directory, settings, beam)` | Run in the supplied private directory, observe cancellation, and return an `Output`. Intermediate stages save a validated `BeamState6D` archive. A terminal stage supplies workbench data and readings keyed by device, channel and unit for `context.targets`. The VM handles PV publication. |

Adapters may expose parameter fields, validation and working-point summaries to the existing panel. Test a new engine with its physical reference case and validate every adjacent interface. Fast contract and job tests are in `tests/test_vm_tracking_chain.py`. The faster replay test uses `HALF_VM_TRACKING_REPLAY=1` to check cancellation, damaged archives and replacement of the injector stage. Full HALF acceptance uses private loopback CA ports, the external P0 resources and both real executables. Run it with `HALF_VM_FULL_TRACKING=1 python scripts/repo_python.py -m pytest -q tests/test_vm_tracking_acceptance.py` in the configured HALF environment.

For the sampled source and stage diagnostics, set `HALF_IMPACT_BENCHMARK` and
`HALF_IMPACT_LIB_DIR`, then run the following in the HALF Python environment:

```bash
python scripts/repo_python.py tests/test_vm_tracking_sampling_acceptance.py /tmp/vm-chain-acceptance --particles 5000
```

The destination must not already contain a `vm/` directory. This opt-in test runs
both real solvers and a private IOC on loopback-only CA ports. It checks downstream
changes during upstream tracking, activation, stage identity, published RMS,
cancellation of a running solver, cache reuse, upstream and downstream failure
retention, worker restart, and export relocation/re-export. Deliberately invalid
settings are confined to its private runtime. Logs, raw artifacts and a progressive
`acceptance.json` remain in the destination; successful completion sets `status`
to `passed`. Normal pytest discovery skips this expensive check unless
`HALF_VM_SAMPLING_ACCEPTANCE=1` is set. It verifies the operating workflow, not
sampling convergence or agreement with the 40,000-particle reference.

The 2026-12-13 isolated run passed all eight workflow checks with 5,000 input
macroparticles and 3,766 phase-gated handoff particles (393.4520588 pC). The full
first chain took 3,380.23 s; repeating the request reused the upstream archive
and completed in 9.35 s. These wall times were measured on a host with concurrent
CPU load and are not a controlled comparison of particle-count performance.
