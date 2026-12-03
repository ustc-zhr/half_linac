"""Read the HALF DC gun voltage once and interpret a frozen readback for IMPACT-T."""

from dataclasses import replace
from datetime import datetime, timezone
from math import isfinite
import socket
import uuid

from half_linac.src.shared.machine_profile.loader import load_profile, machine_root
from half_linac.src.shared.machine_state import (
    CAPTURE_GROUP_HIGH_VOLTAGE, MachineStateSnapshot, SampleQuality, StateClass,
    build_capture_plan, build_profile_signature,
)
from half_linac.src.shared.pv_sampling import sample_capture_points
from half_linac.src.shared.runtime_state import read_runtime_state

from .models import positive, timestamp


GUN_CAPTURE = "capture-gun-voltage"
GUN_KEY = "EGUN_HV/voltage_readback"


def gun_readback_kv(snapshot):
    if snapshot.machine_id != "half" or snapshot.backend != "real" or snapshot.capture_status not in {"complete", "partial"}:
        raise ValueError("DC gun voltage requires a saved HALF real readback")
    entry = next((item for item in snapshot.entries if item.key == GUN_KEY), None)
    profile = load_profile("half")
    if snapshot.profile_signature != build_profile_signature(profile, "real"):
        raise ValueError("DC gun snapshot profile signature mismatch")
    element = profile.get_element("EGUN_HV")
    pv = element.channels["voltage_readback"]["real"]
    if entry is None or entry.pv_name != pv or entry.state_class != StateClass.READBACK:
        raise ValueError(f"Missing mapped DC gun readback {pv}")
    if entry.quality != SampleQuality.OK or entry.native_count != 1 or entry.alarm_severity != 0:
        raise ValueError(f"Unusable DC gun readback {pv}: {entry.detail or entry.quality.value}")
    if not isinstance(entry.value, (int, float)) or isinstance(entry.value, bool) or not isfinite(entry.value):
        raise ValueError("DC gun readback must be a finite scalar")
    finished = timestamp(snapshot.capture_finished_at)
    if (entry.source_timestamp is None or not isfinite(entry.source_timestamp) or not 0 < entry.source_timestamp <= finished
            or not entry.received_at or not timestamp(snapshot.capture_started_at) <= timestamp(entry.received_at)
            <= finished):
        raise ValueError("Missing or invalid DC gun capture timestamps")
    unit = (entry.unit or "").strip()
    configured = read_runtime_state(machine_root("half") / "apps/digital_shadow.json")["dc_gun_voltage"]["unit"]
    if configured != "kV" or unit not in ("", configured) or entry.detail:
        raise ValueError(f"DC gun readback unit conflicts with the HALF kV mapping: {entry.detail or unit!r}")
    return abs(entry.value)


def capture_gun_voltage(*, allow_live=False, timeout_s=5.0, pv_factory=None, poll_function=None):
    if pv_factory is None and not allow_live:
        raise ValueError("Real DC gun readout requires explicit --connect-real")
    profile = load_profile("half")
    points = [replace(point, unit=None) for point in build_capture_plan(profile, "real", (CAPTURE_GROUP_HIGH_VOLTAGE,))
              if point.key == GUN_KEY]
    if len(points) != 1:
        raise ValueError(f"Expected one real mapping for {GUN_KEY}")
    started = datetime.now(timezone.utc).isoformat()
    sampled = sample_capture_points(points, positive(timeout_s, "Capture timeout"), pv_factory=pv_factory,
                                    poll_function=poll_function, batch_reads=pv_factory is None)
    snapshot = MachineStateSnapshot(
        snapshot_id=("gun_hv_" if pv_factory is None else "synthetic_gun_hv_") + uuid.uuid4().hex,
        name="Digital Shadow DC gun voltage", operator_note="HALF engineering unit: kV. Entry unit is the IOC EGU.",
        machine_id="half",
        machine_display_name=profile.machine.display_name, backend="real", profile_schema_version=profile.schema_version,
        profile_signature=build_profile_signature(profile, "real"), capture_started_at=started,
        capture_finished_at=datetime.now(timezone.utc).isoformat(), capture_status=sampled.status,
        hostname=socket.gethostname(), consistency="single_read", requested_count=1, entries=sampled.entries,
    )
    if sampled.status != "complete":
        raise ValueError(f"DC gun capture failed: {sampled.entries[0].detail or sampled.entries[0].quality.value}")
    gun_readback_kv(snapshot)
    return snapshot
