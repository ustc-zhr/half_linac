# Machine Profiles

This directory contains the machine distributions used by Accelerator HLA Platform. HALF,
IRFEL, and future accelerators are peer machine profiles; the historical repository name
`half_linac` does not limit the platform to HALF.

Each machine has one directory:

```text
configs/machines/<machine_id>/
  machine.json
  control_backends/
    vm.json
    real.json
  apps/
    orbit_correct.json
    orbit_display.json
    beam_monitor.json
    bba.json
    emit_measure.json
    energy_spectrum.json
    virtual_machine.json
  model_backends/
    simulation.elegant.json
  calibrations/
    solenoids.json
  references/
    README.md
    control_system/
    epics_examples/
```

`_template/` is the recommended starting point for a new machine. It is intentionally
hidden from the runtime selector by the leading underscore.

## File Responsibilities

`machine.json` defines the machine itself:

- machine id, family, display name, and default control backend
- `machine.bpm_position_scale_to_mm`: BPM PV-to-mm conversion by backend, shared by all
  apps (e.g. HALF: `{"vm": 1000, "real": 0.001}`, IRFEL: `{"vm": 1000, "real": 1}`).
  Values must be finite and positive. Configure every backend used for BPM reads;
  missing values raise an error. App workflow files must not override this conversion.
- VM and softIOC runtime paths when the machine supports VM workflows
- machine-native element inventory
- each element's `kind`, order, optional `plane`, tags, limits, and logical channels

Keep PV names out of `machine.json`. Elements should describe logical device structure,
such as `BPM03.x`, `Q01.K1`, or `PRF01.image`.

`control_backends/*.json` maps logical channels to backend-specific PV names:

- `control_backends/vm.json` maps channels to VM or softIOC PVs
- `control_backends/real.json` maps the same logical channels to real-machine PVs

Backends may expose different channel subsets. For example, a real quadrupole may expose
current setpoint, current readback, writable `K1`/`K1_adj` physics channels, and a read-only
computed `K1_total`, while the VM may only expose `K1`. Application code should resolve
logical channels through the machine-profile loader instead of hardcoding PV names.
For correctors, keep backend units explicit. A real-machine backend may expose
`current_set` and `current_readback` in amperes, while a VM backend may expose `kick`
in radians when it writes the elegant `KICK` field. The resolver still treats legacy
`setpoint` as an alias for `current_set` when loading older profiles.

For bends, keep the same distinction. A real-machine backend may expose bend power-supply
`current_set` and `current_readback` in amperes, while a VM backend may expose `angle`
in radians when it writes the elegant `ANGLE` field. Do not treat VM bend angle as a
magnet current unless a separate current-to-angle calibration is defined.

Common logical channel meanings:

| Logical channel | Unit | Write policy | Typical backend | Meaning |
| --- | --- | --- | --- | --- |
| `x`, `y` | machine display unit, usually mm | read-only | `vm`, `real` | BPM transverse position |
| `image`, `esa_image` | waveform pixels | read-only | `vm`, `real` | profile-monitor image data |
| `sigx`, `sigy` | image-analysis size unit | read-only | `vm`, `real` | measured horizontal/vertical beam size |
| `exposure_time` | seconds | writable when supported | `vm`, `real` | profile-monitor camera exposure |
| `K1` | 1/m^2 | writable when mapped to a writable PV | `vm`, `real` | quadrupole normalized strength |
| `K1_adj` | 1/m^2 | writable | `real` | adjustable quadrupole strength trim |
| `K1_total` | 1/m^2 | read-only | `real` | computed total quadrupole strength |
| `current_set` | A | writable | `real` | power-supply current setpoint |
| `current_readback` | A | read-only | `real` | power-supply current readback |
| `voltage_set` | kV | writable | `vm`, `real` | modulator high-voltage setpoint |
| `voltage_readback` | kV | read-only | `vm`, `real` | modulator high-voltage readback |
| `{hv,llrf,ssa,kly}_delay_set` | us | writable | `real` | power-source trigger delay setpoint |
| `{hv,llrf,ssa,kly}_delay_readback` | us | read-only | `real` | power-source trigger delay readback |
| `{hv,llrf,ssa,kly}_width_set` | us | writable | `real` | power-source trigger pulse-width setpoint |
| `{hv,llrf,ssa,kly}_width_readback` | us | read-only | `real` | power-source trigger pulse-width readback |
| `{hv,llrf,ssa,kly}_enable` | boolean | writable | `real` | power-source trigger enable state |
| `kly_forward_power` | backend-specific | read-only | `real` | scalar klystron forward RF power |
| `current` | A | read-only | `real` | beam current measured by an ICT in macro-pulse/micro-pulse operation |
| `kick` | rad | writable | `vm` | corrector kick used by elegant `KICK` |
| `angle` | rad | writable | `vm` | bend angle used by elegant `ANGLE` |
| `charge` | backend-specific; CT apps normalize to nC | read-only | `vm`, `real` | integrated beam charge measured by an ICT |
| `peak_current` | A unless the PV supplies another EGU | read-only | `real` | peak beam current measured by an FCT |
| `setpoint` | backend-specific | legacy writable alias | legacy profiles | compatibility alias for `current_set` |
| `readback` | backend-specific | legacy read-only alias | legacy profiles | compatibility alias for `current_readback` |

When a physical quantity is not implemented by a backend, omit that backend mapping instead of
reusing another logical channel with a different unit. For example, do not put a real-machine
current PV under VM `kick`, and do not put a VM bend angle under real `current_set`.

Writable magnet endpoints are resolved strictly by the shared machine-profile resolver. Corrector,
bend, and solenoid channels are derived when the element kind and backend make the physical quantity
unambiguous. Quadrupole applications must select `current` or `K1`; the resolver then returns the PV
and the limit for the same logical channel. Missing channels fail validation and never fall back to a
channel with a different unit.

`real.json` is the source of truth for real-machine PV names. Keep it accurate because real
machine operation has no softIOC fallback.

`vm.json` is the interface between apps and the VM/softIOC backend. It does not need to mirror
the elegant lattice or the full real-machine PV set. It only needs to map the logical channels
that VM-mode apps use, and every PV named in `vm.json` should be provided by the softIOC or VM
runtime.

The elegant lattice may contain extra model-only elements such as drifts, markers, or internal
WATCH elements. Those do not need entries in `machine.json` or `vm.json` unless apps need to
select them or resolve PVs for them.

`apps/*.json` contains app workflow facts that cannot be inferred cleanly from the
machine element inventory:

- selected subsets when the full element list is not appropriate
- scan defaults, response wait times, limits, image geometry, and default flags
- write-control policy and real-machine commissioning status
- recommended presets for BBA, emittance, or solenoid-centering workflows

Do not duplicate broad selectable element lists in app configs when they can be
derived from element `kind`, `plane`, or minimal tags.
Prefer element ids plus logical channels over direct PV strings. Keep direct PVs in
app configs only for external controls that are not yet represented as machine elements.
See [`docs/platform/APP_WORKFLOW_CONFIG_PRINCIPLES.md`](../../docs/platform/APP_WORKFLOW_CONFIG_PRINCIPLES.md)
for the shared layout, scan, limit, derivation, and compatibility conventions used by
these workflow files.

RF Tuning uses the existing `rf_phase_scan` workflow. The optional `amp_scan`
section sets the starting values for AMP half-range, point count, settle
time, samples per point, minimum sample interval, and `execution_mode`.
Operators can choose Serial or Parallel in Power Scan. Parallel scans run the
selected stations concurrently, with one distinct AMP setpoint PV per
station. The profile also sets the time budget for
fresh samples beyond the requested spacing, the AMP readback tolerance, and
the relative forward power tolerance. The optional `power_unit` labels the
native power readings. The app discovers RF stations from the active
backend's AMP setpoint, AMP readback, and forward power channels. Add each
accepted station to `amp_scan.approved_stations` by element ID. An empty
station entry uses its `amplitude_set` limits from `machine.json`. Use
optional `low` and `high` values to narrow the scan window. A
`default_selection` of `"all"` preselects all eligible stations on opening
the scan page. Power Scan and Transmission Recovery use the
`rf_phase_scan` workflow's `write_control` policy for the active backend.

The **Use Accel / Decel** checkbox in Transmission Recovery defaults to off.
The separate **All downstream BPMs** checkbox covers BPM08–11 for LLRF02 and
BPM20–22 for LLRF19 and LLRF20. Other HALF stages use their single target BPM.
`downstream_bpm_ends` gives the last BPM for a target. Machine BPM order
supplies the intermediate stations. Both checkboxes can be used independently.

For a multi-BPM section, each phase records fresh, timestamped SUM samples
from every BPM before stepping the corrector. Each BPM must supply enough valid
samples. Starting at the target, consecutive BPMs must clear
`minimum_transmission_sum` in their median and in at least `min_valid_samples`
samples. BPMs that saw beam at the initial phase must still clear that floor
and stay within `maximum_relative_sum_change` on the low side. Selection
prioritizes the furthest BPM reached, then its SUM. In SUM-only mode, the
initial phase takes priority at equal reach if the gain over it is within the
combined median absolute deviations of the two measurements. In joint mode,
the existing high-SUM rule applies among confirmed accelerating phases of equal
maximal reach. Each applied multi-BPM choice is remeasured and the initial
phase is restored if the transmission check fails.

The HALF profile supports independent response measurements for `LLRF02`–`LLRF20`.
In the default single-BPM mode, `LLRF02` uses `BPM08` SUM for transmission
and measures `BPM10` X/SUM with `XC10` and `QL16`
defocusing. The default corrector step is ±0.2 A, with LLRF AMP held fixed.
**Start Selected** lets operators edit the corrector step for each selected station.
The default scan covers ±180° in 30° steps. The scan checks quadrupole current
and forward power and repeats one usable response to account for drift.
The response BPM's nominal SUM is screened for low outliers using the median
and measured variation in the scan. The remaining responses must place a
candidate at least 10° inside the accelerating half-cycle after accounting
for phase readback tolerance. Among confirmed accelerating points at or
above 95% of that region's peak transmission SUM, the initial phase takes
priority, followed by the point with the highest transmission. If no point
qualifies, the scan restores the initial phase. A scan with multiple selected
stations then pauses for an operator decision. The initial phase can be kept
if its transmission meets the configured minimum. The SUM peak is also
available when it meets the minimum and its classification is accelerating
or undetermined. **End Sequence** is the default. Before continuing, the scan
checks RF readbacks and resamples the selected phase's transmission SUM. The
median must still meet the minimum and agree with the scan within
`maximum_relative_sum_change`. A failed SUM recheck restores the initial phase
and ends the sequence. `run.json` records the decision and verification samples
alongside the original acceleration analysis.

Each `LLRF03`–`LLRF20` stage selects a zero-based `phase_response.candidate`
in `transmission_recovery.phase_response_candidates` under its `target_bpm`.
All start with candidate 0. Set overrides alongside `candidate` to tune the
shared `phase_response_defaults` for an individual station. The scan checks
the phase and AMP readbacks of RF stations between the corrector and response
BPM, and of later stations that share the transmission BPM. For `LLRF19`,
this includes `LLRF20` upstream of both candidate correctors.

The offline response-path check runs from the repository root.

```bash
python3 scripts/repo_python.py scripts/check_rf_phase_response_paths.py
```

The check resolves the profile channels and compares the horizontal response
on the nominal `ALL_MAIN` lattice at three station voltages. It holds the
magnet fields fixed and reports other RF stations to monitor during calibration.
At ±10 MV about the nominal voltage, the response magnitude decreases with
increasing voltage for all listed paths. The model represents the incremental
response near the reference point. LLRF20 uses the lattice's zero-voltage
reference, so its result is a sensitivity estimate.

| Stations | Response path | Initial optics and calibration priority |
| --- | --- | --- |
| LLRF03–04 | XC13 → BPM13 | First pair. QL21 is defocusing and the model predicts the largest response change. |
| LLRF07–08, LLRF11–12, LLRF15–18 | XC15 → BPM15, XC17 → BPM17, XC19 → BPM19, XC20 → BPM20 | Defocusing paths with smaller changes. Check the downstream RF listed by the script. |
| LLRF05–06, LLRF09–10, LLRF13–14 | XC14 → BPM14, XC16 → BPM16, XC18 → BPM18 | The focusing QL22, QL24, and QL26 use initial K1 windows around their model values. |
| LLRF19–20 | XC21 → BPM21 | The selected mixed-polarity path uses K1 windows for QT02–QT04. XC22 → BPM22 is the second candidate. |

The signed `quadrupole_windows` in 1/m² are initial settings, about ±20% around
the nominal lattice values. A quadrupole without a window must be horizontally
defocusing. Use measured BPM SUM, RF readbacks, and response reproducibility
to refine the K1 windows and per-station thresholds during commissioning.

Transmission Recovery can also check the gain direction at an applied phase.
Set `acceleration_check` on an individual stage after validating that increasing
momentum decreases the magnitude of the orbit response on that path. The HALF
profile enables **Capture Test Data** for `LLRF02` on the `XC10 → BPM10` path.
Select the station and enter the LLRF AMP drop and corrector step to
capture at the current phase. Both dialogs remember the station's last selected
corrector step while the page is open. The capture uses machine limits and records X
and SUM separately with source timestamps so the pulse alignment can be
checked from the data. Where the RF station maps `kly_forward_power`, capture
records fresh power samples during each AMP group. The summary reports whether
the lower-AMP power samples sit below, above, or overlap the two original-AMP
groups. It also reports insufficient power samples and shows the path to
`run.json`. Capture restores LLRF AMP and corrector current. Gain direction
remains undetermined during test captures. The classified check and the
`BPM08` SUM recovery use their respective settings.

An enabled check uses these calibration values:

| Field | Meaning |
| --- | --- |
| `bpm`, `corrector` | Profile element IDs for the position BPM and horizontal corrector. |
| `amplitude`, `current` | Each contains a calibrated `window` of two limits, a positive `step`, and a readback `tolerance`. Amplitude values are LLRF AMP in percent. Current values are in amperes. |
| `conditions` | List of readbacks, each with an `element`, logical `channel`, and two-value `window`. The window is optional for `K1_total`. The HALF candidate records `QL16.K1_total` in 1/m². Add any relevant downstream RF conditions with their validated windows. |
| `samples_per_state`, `settle_time_s`, `sample_timeout_s` | Sample count, settling time, and sampling deadline per setting. |
| `pair_tolerance_s` | Maximum source timestamp difference for X and SUM from the same pulse. Validate timestamp alignment at the BPM's operating pulse rate. |
| `minimum_sum`, `maximum_relative_sum_change` | Beam presence floor and maximum fractional change in SUM from the preflight median. |
| `minimum_response_difference`, `maximum_baseline_drift` | Measured slope difference required for a decision and allowed difference between nominal repeats, in native BPM position units per ampere. |

Set `enabled` to true once the station's calibration and perturbations have
been verified. Verify that a higher LLRF AMP increases the magnitude of the
effective RF voltage and that the RF phase remains stable at the beam time.
The capture log's `amplitude` fields record LLRF AMP settings and readbacks in
percent. Each check writes a separate `acceleration_check_*.json`
next to the recovery run's `run.json`.

`calibrations/*.json` contains tracked runtime calibration data that converts a physical
quantity into a machine-native setpoint. Keep original measurements in `references/`; do not
duplicate machine current limits in calibration files, because `machine.json` remains the
source of truth for those limits.

`model_backends/*.json` describes simulation or analysis model inputs used by
model-driven apps. App workflow files may select one of these backends by name.
For elegant backends, keep source assets and generated working files separate:

- `source_lattice` points to the tracked machine design lattice.
- `*_ini_ele` points to tracked, model-backend-owned elegant input templates.
- `optics_working_dir` and `energy_working_dir` point to ignored runtime workspaces
  under `runtime/model_backend/<machine>/<backend>/`.
- Generated files such as `optics.json`, `optics.lte`, `esa.json`, and `esa.lte`
  are runtime artifacts and should not be tracked.

Model snapshots may define field-level rules in `snapshot_mapping.defaults` when
the logical channel, units, and conversion are genuinely identical for every
element using that model field. Element-specific entries in
`snapshot_mapping.fields` take precedence. Current-based magnets or any channel
requiring calibration must keep an explicit element mapping and conversion.

`references/` is for machine-specific source references and migration material, not runtime
profile data. Use `references/control_system/` for raw PV lists or interface documents supplied
by a control-system group, and `references/epics_examples/` for IOC templates or substitutions
kept only as implementation examples. Add a small `references/README.md` that records provenance,
date, intended use, publication status, and which profile files were derived from each source.

Raw control-system files may expose a complete PV topology, writable controls, engineering
limits, or document metadata. Keep them ignored or in an access-controlled store unless their
owner has approved publication. Do not make applications read Word, Excel, substitutions, or
other reference files at runtime. The maintained runtime sources of truth remain `machine.json`,
`control_backends/*.json`, `apps/*.json`, and `model_backends/*.json`.

`apps/orbit_display.json` owns the ordered BPM subset shown by Orbit Display and its
default refresh interval. Keep orbit-correction BPM/corrector choices in
`apps/orbit_correct.json`; the two applications do not share workflow configuration. Older
profiles without `orbit_display.json` retain the inferred all-BPM, 1-second defaults.

## Legacy `profile.json`

Do not add or maintain `profile.json` for active machines.

`profile.json` is the old single-file profile shape. The loader still has a fallback
for legacy tests and old machine directories, but active machine profiles should use
the directory layout above. When `machine.json` exists, it is the runtime entrypoint;
`profile.json` in the same directory would only create confusion.

## Smallest Useful Shapes

1. Orbit-only machine

- Keep `machine.json`
- Add at least one `control_backends/<backend>.json`
- Add `apps/orbit_correct.json` only when the inferred BPM/XCOR/YCOR lists or runtime
  defaults are not enough
- Add `apps/orbit_display.json` to select an explicit display BPM order/subset or refresh interval

2. Add VM support

- Add a `vm` control backend
- Fill `machine.json.runtime`
- Add `apps/virtual_machine.json` only when the VM GUI needs machine-specific usedline
  or segment choices

3. Add beam monitor

- Add flag elements with `image` channels
- Add `apps/beam_monitor.json`
- Set flag image geometry for each backend that should publish or read images

4. Add BBA or emit_measure

- Add the needed quad, corrector, BPM, or flag elements
- Add `apps/bba.json` or `apps/emit_measure.json`
- Add `model_backends/*.json` when analysis depends on elegant or another model

5. Add energy_spectrum

- Add the spectrum flag and bend elements
- Add any ESA quads or start-element tags required by the workflow
- Add `apps/energy_spectrum.json`
- Add or select a model backend when the workflow needs model files

## Design Direction

- Prefer dynamic selection by element `kind`
- Use `plane` only when physically needed, such as for correctors
- Use minimal tags for facts that cannot be represented by `kind` or `plane`
- Treat presets as defaults, not as the main definition of selectable elements
- Let machine configs grow app-by-app instead of requiring every app config up front
