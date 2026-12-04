"""One read-only capture of the inputs shared by both HALF particle trackers."""
from dataclasses import replace
from datetime import datetime, timezone
import math
import socket
import uuid

from half_linac.src.shared.machine_profile.loader import machine_root
from half_linac.src.shared.machine_profile.models import ControlBackendConfig
from half_linac.src.shared.machine_state import (
    CapturePoint, MachineStateSnapshot, SampleQuality, StateClass, build_profile_signature, snapshot_to_dict,
)
from half_linac.src.shared.pv_connection import PvEndpoint
from half_linac.src.shared.pv_sampling import sample_capture_points
from half_linac.src.shared.runtime_state import read_runtime_state

from .gun_voltage import gun_readback_kv
from .models import positive, timestamp
from .particle_capture import _real_points, _real_values
from .particle_model import downstream_sources, downstream_state, quadrupole_fields
from .real_demo import SimulatedRealReader
from .session import digest
from .solenoid_map import COILS


COUPLED_SCHEMA = "digital_shadow_coupled_capture_v1"
FIELD_CHANNEL = "peak_field_set"
RUN_REAL = "run-coupled-real"


def site_field_mapping():
    return read_runtime_state(machine_root("half") / "apps/digital_shadow.json")["solenoid_field_setpoints"]


def field_points(profile, mapping, *, synthetic=False):
    if not isinstance(mapping, dict) or set(mapping) != set(COILS):
        raise ValueError("Configure B setpoint PV and direction for all five HALF solenoids")
    points = []
    used = {pv for element in profile.elements for channels in element.channels.values() for pv in channels.values()}
    for name in COILS:
        spec = mapping[name]
        pv = spec.get("pv") if isinstance(spec, dict) else None
        sign = spec.get("direction") if isinstance(spec, dict) else None
        if not isinstance(pv, str) or not pv.strip() or pv != pv.strip():
            raise ValueError(f"{name}: configure the B setpoint PV (Gauss)")
        if not synthetic and pv.startswith("SIM:SHADOW:"):
            raise ValueError(f"{name}: synthetic solenoid PV {pv} cannot be used for site capture")
        if sign != "signed_z" and (type(sign) is not int or sign not in (-1, 1)):
            raise ValueError(f"{name}: configure B direction (signed_z, +1 or -1)")
        if pv in used:
            raise ValueError(f"{name}: duplicate or conflicting B setpoint PV {pv}")
        used.add(pv)
        element = profile.get_element(name)
        points.append(CapturePoint(PvEndpoint("real", name, element.kind, FIELD_CHANNEL, pv),
                                   element.order, element.display_name, StateClass.SETTING, "magnets", None))
    return points


def capture_coupled(context, *, allow_live=False, synthetic=False, timeout_s=5.0, pv_factory=None,
                    poll_function=None):
    if context.machine.id != "half" or (not synthetic and not allow_live):
        raise ValueError("Real coupled capture requires HALF and explicit --connect-real")
    if synthetic and allow_live:
        raise ValueError("Choose one capture source")
    context = replace(context, control_backend=ControlBackendConfig("real"))
    mapping = ({name: {"pv": f"SIM:SHADOW:{name}:B", "direction": "signed_z"} for name in COILS}
               if synthetic else site_field_mapping())
    coils = field_points(context.profile, mapping, synthetic=synthetic)
    _, state, _ = downstream_state(*downstream_sources(context))
    quads = _real_points(context, quadrupole_fields(state))
    gun = context.profile.get_element("EGUN_HV")
    gun_pv = gun.channels["voltage_readback"]["real"]
    points = [CapturePoint(PvEndpoint("real", gun.id, gun.kind, "voltage_readback", gun_pv),
                           gun.order, gun.display_name, StateClass.READBACK, "high_voltage", None), *coils, *quads]
    if synthetic and pv_factory is None:
        pv_factory = SimulatedRealReader(context, points=points, state=state)
        pv_factory.values[gun_pv] = (-100.0, "kV")
        for point, peak in zip(coils, (390, 430, 680, 790, 790)):
            pv_factory.values[point.endpoint.pv_name] = (float(peak), "G")
        poll_function = lambda _: None
    source = "synthetic" if synthetic or pv_factory is not None else "real"
    start = datetime.now(timezone.utc).isoformat()
    sampled = sample_capture_points(points, positive(timeout_s, "Capture timeout"), pv_factory=pv_factory,
                                    poll_function=poll_function, batch_reads=pv_factory is None)
    snapshot = MachineStateSnapshot(
        snapshot_id=f"{source}_coupled_{uuid.uuid4().hex}", name=f"HALF coupled capture ({source})",
        operator_note="Gun HV and K1_total readbacks; axial solenoid B setpoints in Gauss.",
        machine_id="half", machine_display_name=context.machine.display_name, backend="real",
        profile_schema_version=context.profile.schema_version, profile_signature=build_profile_signature(context.profile, "real"),
        capture_started_at=start, capture_finished_at=datetime.now(timezone.utc).isoformat(),
        capture_status=sampled.status, hostname=socket.gethostname(), consistency="single_read_window",
        requested_count=len(points), entries=sampled.entries)
    evidence = {"schema": COUPLED_SCHEMA, "source": source, "snapshot_hash": digest(snapshot_to_dict(snapshot)),
                "field_mapping": mapping}
    return snapshot, evidence


def coupled_inputs(context, state, snapshot, evidence):
    if not isinstance(evidence, dict):
        raise ValueError("Expected coupled capture evidence")
    source = evidence.get("source")
    if (evidence.get("schema") != COUPLED_SCHEMA or source not in ("synthetic", "real")
            or not snapshot.snapshot_id.startswith(f"{source}_coupled_")
            or evidence.get("snapshot_hash") != digest(snapshot_to_dict(snapshot))):
        raise ValueError("Coupled capture evidence does not match the frozen snapshot")
    entries = {entry.key: entry for entry in snapshot.entries}
    if len(entries) != len(snapshot.entries):
        raise ValueError("Duplicate channels in coupled capture")
    for entry in snapshot.entries:
        if entry.quality != SampleQuality.OK or entry.alarm_severity != 0:
            raise ValueError(f"{entry.key} ({entry.pv_name}): {entry.detail or entry.quality.value}, severity {entry.alarm_severity}")
    try:
        gun_kv = gun_readback_kv(snapshot)
    except ValueError as error:
        pv = context.profile.get_element("EGUN_HV").channels["voltage_readback"]["real"]
        raise ValueError(f"EGUN_HV/voltage_readback ({pv}): {error}") from error
    quads = _real_points(context, quadrupole_fields(state))
    coils = field_points(context.profile, evidence.get("field_mapping"), synthetic=source == "synthetic")
    required = {p.key for p in [*quads, *coils]} | {"EGUN_HV/voltage_readback"}
    if entries.keys() != required or snapshot.requested_count != len(required):
        raise ValueError(f"Wrong coupled capture inventory; missing {sorted(required - entries.keys())}, "
                         f"unexpected {sorted(entries.keys() - required)}")
    start, end = timestamp(snapshot.capture_started_at), timestamp(snapshot.capture_finished_at)
    for p in [*quads, *coils]:
        entry = entries[p.key]
        if (entry.state_class != p.state_class or entry.pv_name != p.endpoint.pv_name
                or entry.native_count != 1 or type(entry.value) not in (int, float) or not math.isfinite(entry.value)
                or entry.source_timestamp is None or not 0 < entry.source_timestamp <= end
                or not entry.received_at or not start <= timestamp(entry.received_at) <= end):
            raise ValueError(f"Invalid {p.key} ({p.endpoint.pv_name}) or capture timestamp")
    strengths = _real_values([entries[p.key] for p in quads], quads,
                             snapshot.capture_started_at, snapshot.capture_finished_at)
    settings = {}
    for p in coils:
        entry = entries[p.key]
        name = entry.element_id
        direction = evidence["field_mapping"][name]["direction"]
        if (entry.unit or "").strip().lower() not in ("g", "gauss"):
            raise ValueError(f"{p.key} ({entry.pv_name}): expected Gauss, received {entry.unit!r}")
        if direction != "signed_z" and entry.value < 0:
            raise ValueError(f"{p.key}: expected a non-negative B magnitude for configured direction {direction}")
        peak = entry.value * 1e-4 * (1 if direction == "signed_z" else direction)
        template, center = COILS[name]
        settings[name] = {"pv": entry.pv_name, "setpoint_g": entry.value, "direction": direction,
                          "peak_t": peak, "template": template, "center_cm": center}
    return {"snapshot_id": snapshot.snapshot_id, "snapshot_hash": evidence["snapshot_hash"],
            "evidence_hash": digest(evidence), "source": source, "captured_at": snapshot.capture_finished_at,
            "gun_voltage_kv": gun_kv, "solenoids": settings, "quadrupoles_m2": strengths,
            "fixed_inputs": {"rf": "P0", "emission_distribution": "P0"}}
