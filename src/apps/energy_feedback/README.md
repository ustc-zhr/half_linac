# Energy Feedback

Profile-driven energy monitoring and feedback with a generic scalar-knob control
engine. The application contains no HALF-specific PV names; machine wiring and
hard limits come from the selected machine profile.

For HALF, the current profile uses the independent phase setpoint/readback pairs
of LLRF18 and LLRF19. The target remains on the main panel; the operator edits
`ki`, `alpha`, step limit, action window, and session limit together in Feedback
Settings while feedback is off. Enabling feedback
locks a parameter snapshot for that run. Writes are serialized by the shared
energy-control lock. `write_verification.verify_readback` controls the post-put
policy. When enabled, each put is confirmed from an independent physical
readback using an active Channel Access get. When disabled, Channel Access put
completion marks the command APPLIED while `write_verified` remains false. Put
failures still stop feedback and attempt rollback.

Readback supervision is deliberately split into three layers:

- Measurement and plotting use monitor-backed reads for efficient continuous
  display.
- Before every control action, closed-loop safety inputs use active reads. The
  machine HV limit (when configured), HV setpoint-to-readback mismatch, RF phase
  drift, beam presence, step limits, and session limits remain fail-closed.
- After a put, physical arrival is polled only when `verify_readback` is enabled.
  The value must then enter the configured tolerance before timeout; source
  timestamps and monitor receipt times are not additional gates. Rollback uses
  the same policy.

This policy is specific to continuous energy feedback. Ordered motion and scan
workflows elsewhere in the repository keep strict arrival checks because their
next step physically depends on the previous move completing.

The detailed audit, design alternatives, safety boundary, and follow-up topics
are recorded in
[`READBACK_SUPERVISION_REVIEW_20261106.md`](../../../docs/apps/energy_feedback/READBACK_SUPERVISION_REVIEW_20261106.md).

The IRFEL commissioning profile is self-contained and does not read
`hv_feedback.json`. HV setpoint/readback wiring is derived from the configured
Energy Feedback actuator; the profile directly names the two monitored RF phase
elements and the HV tracking tolerance. The application does not define an HV
operating range. Its only absolute HV limit is the
`MODULATOR_HV1.voltage_set` limit in `machine.json`; if that limit is absent,
there is no software absolute bound. Energy Feedback keeps only its intentional
RF phase-drift override. ACC1 amplitude and inter-channel amplitude-ratio
checks remain owned by HV Feedback and are not Energy Feedback write gates.

IRFEL FIR samples are identified by new BPM monitor events so a cached sample is
not counted twice. EPICS source timestamps are retained in diagnostics and logs
but do not gate BPM samples, closed-loop safety reads, or writes.

Automatic feedback retains the configured per-step and per-session limits
(`0.02 kV` and `±0.2 kV` in the current IRFEL profile). Manual targets do not use
those automatic-control limits; they require operator confirmation, obey the
machine limit when present, and use the configured post-write verification policy.

The raw IRFEL profile uses the compact single-actuator fields
`actuator.element` and `feedback`. The machine-profile normalizer expands them
into the existing `control_groups[] / actuators[]` runtime schema, including
the machine-native channels and unit. HALF and other canonical profiles continue
to use the generic multi-actuator schema directly.

For IRFEL, `feedback.ki` is the only gain source and
`feedback.max_step_kv` is the only default step-limit source. Fixed policy
values such as reference capture, valid-PV enforcement, HOLD-on-fault, operator
ranges, readback polling interval, command precision, and display metadata are
code defaults rather than operator choices. The explicit write timeout remains in the profile for commissioning review.
IRFEL currently sets `verify_readback` to false for comparison with the
independent HV Feedback behavior; HALF keeps it enabled.

The HALF workflow currently selects the `energy_spectrum_target` provider as a
commissioning source. It supplies the feedback input `energy` from `H:E` in
MeV. A future three-BPM provider will derive the same `energy` value by a
different measurement method; provider selection does not change the feedback
algorithm, controls, plots, or operator workflow.

The machine profile continues to define `H:E0`, `H:DeltaE`, and `H:DE` for ENY
and PRF02 because they are valid machine diagnostics, but the current feedback
provider does not read or expose them.

The default Feedback plot shows measured-minus-target error with
deadband/action-window limits and state markers, plus LLRF phase corrections
relative to the acquisition-start readbacks. Error Focus hides the phase panel;
Full Detail additionally shows measured and target energy history. Operators can
select 10-minute, 30-minute, 1-hour, or all in-memory history; rendering is
downsampled to at most 1600 points while CSV logging remains complete.

Every sample is written to the app runtime directory with source timestamps,
quality, resolved signal names, control parameters, commands, verification, and
rollback status.

The HALF target is local to this application. At acquisition start it is
initialized from the first valid measured energy and can then be edited while
feedback is off; the loop does not depend on `LINAC_ENERGY.setpoint`. LLRF phase
actuators are configured as 360-degree cyclic coordinates, so control,
verification, session displacement, and plots remain continuous across the
-180/180-degree boundary.

Run through the Control Room launcher or, after sourcing scripts/setup.sh,
run python3 src/apps/energy_feedback/main.py.

## HALF BL01 commissioning

HALF opens in **BL01 · BPM05 → KLY01**. When calibration is pending, acquisition
starts only when you press Start, so **Session Calibration** can be edited
immediately. Select **Linac exit · LLRF18/19** in the header for exit feedback.
Switching modes replaces the complete measurement, actuator, safety and write
policy, clears references and history, and leaves acquisition stopped.

BL01 uses BPM05 X with `a=b=0`; BPM03/04 are displayed and recorded as
diagnostics. All three BPMs must provide valid readings. These BPMs are between
BL01A and BL01B, so this mode does **not** separate incoming orbit from energy
changes. HALF BPM PV values are converted to mm using the machine profile.
KLY01 commands, readbacks and response calibration use native **V**, not kV.
Only the shared RF/HV safety checker and its explicitly named kV audit fields
receive converted kV values.

The configured initial timing is 1 s sampling, 10 s non-overlapping median
windows, pure I control with `ki=0.01 s^-1` (`kp=0`). BL01 real write access is
enabled for manual KLY01 commissioning. Calibration is still pending, so
automatic feedback remains disabled. Manual writes retain operator confirmation,
the machine's absolute voltage limits and physical readback verification.
KLY01 uses whole-volt commands, following HALF's dispersion-correction
configuration. Automatic feedback accumulates fractional corrections until it
can issue a full step within the configured limits. The controller drops the
part clipped by the step limit and clears pending corrections in the deadband
or on a protection hold. Writes and rollbacks require two consecutive active
readbacks within 0.12 V. The feedback readback timeout is 8 s pending a hardware
settling-time measurement.

Full Detail shows BPM05 and all three BPM traces without requiring a feedback
reference. The operating limits start at 1 V per step, a 3 mm action window
and a 3 V session limit. Session Calibration pre-fills a 0.08 mm deadband, an ICT01
minimum of 0.35 in native PV units, a 0.5° RF phase drift limit, and a 0.12 V
HV tracking tolerance. Check these starting values against the current machine
conditions and enter the measured signed response before applying calibration.

For a machine trial, stop acquisition and open **Feedback Settings**. Enter
the measured values under **Session Calibration** and **Operating Limits**,
then select **Apply Calibration**. Start acquisition, wait for a complete
window, capture the current target, and start feedback. Applying calibration
does not issue a control command. The calibration is cleared when switching
modes or closing the application, and is recorded in the run metadata.

Use the following measurements for the trial. For permanent defaults,
record them in `feedback_modes.bl01` in the machine profile:

- Measure the signed KLY01 response and enter
  `measurement.calibration.response_q_mm_per_unit` in mm/V.
- Measure window noise and set `control_groups[0].deadband` (mm), then
  `measurement.calibration.q_action_range_mm` within the validated range.
- Set actuator `max_step`, `max_session_delta`, `verify_tolerance`, and the
  measured `command_resolution` in V; update the corresponding operator ranges.
- Set the ICT01 `fct_min` threshold in the PV's native charge units (the profile
  currently labels these `PV units` until the engineering unit is verified),
  RF `phase_limit_deg`, and `safety.limits.hv_readback_tolerance` in V.
  Verify the selected LLRF01/LLRFPB phase readbacks represent the intended RF
  signals. BPM sums and RF amplitudes are recorded as additional diagnostics.
- For permanent defaults, record a calibration `version` and mark `ready=true`
  after validating the response, settling time and guards. Restart the
  application to load the profile.

The Linac exit mode and IRFEL have separate calibration and write policies.
