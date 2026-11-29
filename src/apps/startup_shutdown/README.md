# Machine Start/Stop

Open **Machine Start/Stop**, the first card in **All Apps** and **Machine & Tools**
in the HALF Control Room. Select **Startup** or **Shutdown** to preview the steps.
Use the execution button at the bottom to begin. The VM backend rehearses both
workflows in memory. The real backend shows its commissioning status.

**Copy Log Path** copies the path to the run's command, readback and confirmation
record under `runtime/half/<backend>/runs/<run>/events.jsonl`.

Operate valve 1 in the existing vacuum controls and confirm its position in the
workflow. During shutdown, use FCT1 or the original FCT display to confirm no beam.
The window shows the electron gun timing command separately from this observation.
FCT1 data older than five seconds is shown as unknown.
Cancel stops further commands and leaves already applied settings in place.

## Real commissioning

The HALF `apps/startup_shutdown.json` profile ships with real writes and both
directions disabled. Confirm the following through the site's single-step
acceptance procedure before enabling either direction.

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
- For shutdown, populate `real.zero` with `rate`, `tolerance`, `stable` and
  `timeout`, approved for the full magnet set. The app derives targets from
  the machine profile and verifies the setpoints and current readbacks at zero.

The machine configuration controls activation through `write_control.real` and
the corresponding `real.startup_enabled` or `real.shutdown_enabled` flag.
Restart the Control Room after updating the profile. The process locks
coordinate local Machine Start/Stop and Magnet Cycle operations. Coordinate
other control clients through the site's existing procedures.
