# Machine Start/Stop

Open **Machine Start/Stop**, the first card in **All Apps** and **Machine & Tools**
in the HALF Control Room. Select **Startup** or **Shutdown** to preview the steps.
Use the execution button at the bottom to begin. The VM backend rehearses both
workflows in memory. The real backend shows its commissioning status.

Both tabs continuously display the electron gun HV setpoint, voltage readback
and raw timing command (0 or 1), even when execution is disabled. The command
is not an independent timing status. Unavailable signals retry independently.

**Copy Log Path** copies the path to the run's command, readback and confirmation
record under `runtime/half/<backend>/runs/<run>/events.jsonl`.

## Shutdown SOP

1. Send the electron gun timing OFF command. FCT1 current is displayed live in
   the same step row for observation only, without a threshold or confirmation
   gate. Missing or older-than-five-second data is shown as unavailable. The
   command has no independent timing readback and does not prove absence of beam.
2. Switch off the modulators' HV enables and electron gun HV directly, and verify
   their switch readbacks. Modulator main enables and voltage setpoints are unchanged.
3. Write **0 A directly** to every magnet current setpoint derived from the machine
   profile, once per shared supply. The power supplies control the slew rate;
   there are no software ramp steps or speed settings. Wait for zero setpoints
   and stable current readbacks within the configured tolerance.
4. Close valve 1 in the existing vacuum controls, then confirm it is fully closed.

The HV and magnet steps provide links to their existing applications for details
and troubleshooting when the workflow is idle. Failures identify the affected
device. Cancel stops further commands and leaves already applied settings in place;
power supplies may continue towards their last commanded current.

## Real commissioning

The HALF `apps/startup_shutdown.json` profile allows real shutdown and keeps
startup disabled. Null settings prevent execution until the corresponding
site values have been verified and filled in.

- Set `gun_hv_on_command`, `gun_hv_on_readback` and `timing_on_command` in
  the `real` object to the verified binary values. The electron gun timing
  command uses a maintained enable value. Set `hv_timeout_s` to the accepted HV
  switch readback deadline in seconds.
- For startup, populate `real.cycle_groups` in execution order. Each group
  selects machine-native `kinds` and can also name individual `elements`
  where needed. Assign each supply to one group. Use `endpoints_a` with
  `low` and `high`, or explicitly select `use_machine_limits` after
  verifying those endpoints. Set `parameters` with `cycles`, `rate`, `hold`,
  `tolerance`, `stable` and `timeout`. Units are A/s, A and seconds.
- For shutdown, populate `real.zero` with `tolerance` (A), `stable` (seconds) and
  `timeout` (seconds), approved for the full magnet set. No `rate` is required.
  The app derives targets from the machine profile and verifies the setpoints
  and current readbacks at zero.

The machine configuration controls activation through `write_control.real` and
the corresponding `real.startup_enabled` or `real.shutdown_enabled` flag.
Restart the Control Room after updating the profile. The process locks
coordinate local Machine Start/Stop and Magnet Cycle operations. Coordinate
other control clients through the site's existing procedures.
