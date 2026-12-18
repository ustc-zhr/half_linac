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
2. Check HV readbacks and write access, then send OFF to each active modulator
   HV enable and the electron gun HV without waiting for individual state changes.
   Poll all switches together and show the OFF count, pending devices and time
   remaining. Once all HV readbacks are OFF, switch off the modulator main
   enables and verify their independent status readbacks before zeroing magnets.
   Voltage setpoints are unchanged.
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
startup disabled. The operator must confirm before execution.

- The gun HV command and readback use `on` / `off` and the maintained gun
  timing command uses `Enabled` / `Disabled`. Before any write the workflow
  checks each PV's enum labels independently, ignoring case and whitespace.
  Missing or unexpected labels stop the run. Shutdown uses one 120 s deadline
  for both HV and modulator shutdown, including checks and readbacks. Startup waits per switch.
- For startup, populate `real.cycle_groups` in execution order. Each group
  selects machine-native `kinds` and can also name individual `elements`
  where needed. Assign each supply to one group. Use `endpoints_a` with
  `low` and `high`, or explicitly select `use_machine_limits` after
  verifying those endpoints. Set `parameters` with `cycles`, `rate`, `hold`,
  `tolerance`, `stable` and `timeout`. Units are A/s, A and seconds.
- During shutdown, each supply must reach a zero setpoint and maintain a
  current readback within ±0.08 A for 1 s, with a 30 s timeout per supply.

The machine configuration controls activation through `write_control.real` and
the corresponding `real.startup_enabled` or `real.shutdown_enabled` flag.
Restart the Control Room after updating the profile. The process locks
coordinate local Machine Start/Stop and Magnet Cycle operations. Coordinate
other control clients through the site's existing procedures.
