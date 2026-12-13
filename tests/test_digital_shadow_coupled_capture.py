from dataclasses import replace
from pathlib import Path
import os
import shutil
import socket
import subprocess
import sys

import pytest

from half_linac.src.shared.digital_shadow import coupled_capture as capture
from half_linac.src.shared.digital_shadow import coupled_model
from half_linac.src.shared.digital_shadow.impact_model import IMPACT_SNAPSHOT
from half_linac.src.shared.digital_shadow.particle_capture import EVIDENCE_FILE, archive_particle_capture
from half_linac.src.shared.digital_shadow.particle_model import ParticleModelRequest, downstream_sources, downstream_state, run_downstream
from half_linac.src.shared.digital_shadow.session import digest
from half_linac.src.shared.machine_profile.loader import load_model_context
from half_linac.src.shared.machine_state import SampleQuality, snapshot_to_dict
from half_linac.src.shared.runtime_state import read_runtime_state, write_runtime_state


@pytest.fixture
def full_line():
    context = load_model_context("half")
    _, state, _ = downstream_state(*downstream_sources(context))
    snapshot, evidence = capture.capture_coupled(context, synthetic=True)
    return context, state, snapshot, evidence


def edited(snapshot, evidence, key, **kwargs):
    entries = tuple(replace(entry, **kwargs) if entry.key == key else entry for entry in snapshot.entries)
    updated = replace(snapshot, entries=entries)
    return updated, {**evidence, "snapshot_hash": digest(snapshot_to_dict(updated))}


def test_half_injector_capture_uses_solenoid_setpoints_and_gun_readback():
    mapping = capture.site_field_mapping()
    assert {name: spec["pv"] for name, spec in mapping.items()} == {
        name: f"IN:MG:L002:{name}:B:ao" for name in ("SS01", "SS02", "SM01", "SL01-1", "SL01-2")
    }
    gun = load_model_context("half").profile.get_element("EGUN_HV")
    assert gun.channels["voltage_readback"]["real"] == "HALF:EG:HV:voltage:ai"


def test_capture_is_one_synthetic_window_and_direction_applies_once(full_line, monkeypatch):
    context, state, snapshot, evidence = full_line
    monkeypatch.setattr("epics.PV", lambda *args, **kwargs: pytest.fail("offline replay read a PV"))
    binding = capture.coupled_inputs(*full_line)
    assert len(snapshot.entries) == snapshot.requested_count == 69
    assert len(binding["quadrupoles_m2"]) == 63
    assert binding["gun_voltage_kv"] == 100
    updated, proof = edited(snapshot, evidence, "SL01-2/peak_field_set", value=-790.0, unit="Gauss")
    assert capture.coupled_inputs(context, state, updated, proof)["solenoids"]["SL01-2"]["peak_t"] == pytest.approx(-0.079)
    mapping = {**evidence["field_mapping"], "SL01-2": {**evidence["field_mapping"]["SL01-2"], "direction": -1}}
    proof = {**evidence, "field_mapping": mapping}
    assert capture.coupled_inputs(context, state, snapshot, proof)["solenoids"]["SL01-2"]["peak_t"] == pytest.approx(-0.079)
    with pytest.raises(ValueError, match="non-negative"):
        capture.coupled_inputs(context, state, updated, {**proof, "snapshot_hash": digest(snapshot_to_dict(updated))})
    with pytest.raises(ValueError, match="evidence"):
        capture.coupled_inputs(context, state, updated, evidence)


@pytest.mark.parametrize(("key", "changes", "message"), [
    ("SS02/peak_field_set", {"unit": "A"}, "SS02"),
    ("SS01/peak_field_set", {"source_timestamp": 1e13}, "SS01"),
    ("SM01/peak_field_set", {"quality": SampleQuality.DISCONNECTED}, "SM01"),
    ("SL01-1/peak_field_set", {"alarm_severity": 1}, "SL01-1"),
    ("QT02/K1_total", {"unit": "A"}, "QT02"),
    ("EGUN_HV/voltage_readback", {"unit": "V"}, "unit"),
])
def test_invalid_required_channel(full_line, key, changes, message):
    context, state, snapshot, evidence = full_line
    with pytest.raises(ValueError, match=message):
        capture.coupled_inputs(context, state, *edited(snapshot, evidence, key, **changes))


def test_missing_mapping_and_missing_entry_are_identified(full_line, monkeypatch):
    context, state, snapshot, evidence = full_line
    monkeypatch.setattr("epics.PV", lambda *args, **kwargs: pytest.fail("unexpected real PV"))
    monkeypatch.setattr(capture, "site_field_mapping", lambda: {name: {} for name in capture.COILS})
    with pytest.raises(ValueError, match="connect-real"):
        capture.capture_coupled(context)
    with pytest.raises(ValueError, match="SS01"):
        capture.capture_coupled(context, allow_live=True)
    monkeypatch.setattr(capture, "site_field_mapping", lambda: evidence["field_mapping"])
    with pytest.raises(ValueError, match="synthetic solenoid PV"):
        capture.capture_coupled(context, allow_live=True)
    smaller = replace(snapshot, entries=tuple(e for e in snapshot.entries if e.key != "SS01/peak_field_set"))
    with pytest.raises(ValueError, match="SS01"):
        capture.coupled_inputs(context, state, smaller, {**evidence, "snapshot_hash": digest(snapshot_to_dict(smaller))})


def test_invalid_capture_keeps_evidence_and_stops_both_stages(full_line, tmp_path, monkeypatch):
    context, _, snapshot, evidence = full_line
    snapshot, evidence = edited(snapshot, evidence, "SS02/peak_field_set", unit="A")
    request = ParticleModelRequest(scope="coupled", parameter_source="snapshot", impact_variant=IMPACT_SNAPSHOT,
        snapshot_path="machine_snapshot.json", capture_evidence_path=EVIDENCE_FILE,
        impact_benchmark_dir=str(tmp_path / "p0"), impact_library_dir=str(tmp_path / "lib"))
    monkeypatch.setattr(coupled_model, "run_preinjector", lambda *a, **kw: pytest.fail("Invalid input tracked"))
    with pytest.raises(RuntimeError, match="SS02/peak_field_set.*expected Gauss"):
        coupled_model.run_coupled(context, request, tmp_path, capture=lambda: (snapshot, evidence))
    run, = tmp_path.iterdir()
    manifest = read_runtime_state(run / "manifest.json")
    assert manifest["status"] == manifest["capture_status"] == "failed"
    assert manifest["capture_source"] == "synthetic" and manifest["snapshot_id"] == snapshot.snapshot_id
    assert all(stage["status"] == "pending" for stage in manifest["stages"].values())
    assert read_runtime_state(run / EVIDENCE_FILE) == evidence
    assert read_runtime_state(run / "machine_snapshot.json") == snapshot_to_dict(snapshot)
    assert not (run / "result.json").exists()


def test_downstream_rejects_handoff_from_another_capture(full_line, tmp_path):
    context, _, snapshot, evidence = full_line
    snapshot_path, proof_path = archive_particle_capture(tmp_path / "capture", snapshot, evidence)
    handoff = tmp_path / "handoff.json"
    write_runtime_state(handoff, {"upstream": {"snapshot_id": snapshot.snapshot_id,
                        "snapshot_hash": evidence["snapshot_hash"], "evidence_hash": "different capture"}})
    request = ParticleModelRequest(beam_source="archived", beam_path=str(tmp_path / "entrance.json"),
        parameter_source="snapshot", snapshot_path=str(snapshot_path), handoff_path=str(handoff),
        capture_evidence_path=str(proof_path))
    with pytest.raises(RuntimeError, match="do not share the same snapshot"):
        run_downstream(context, request, tmp_path / "downstream")
    assert read_runtime_state(tmp_path / "downstream/manifest.json")["status"] == "failed"


@pytest.mark.skipif(os.environ.get("HALF_SHADOW_TEST_LOCAL_IOC") != "1", reason="opt-in private softIOC")
def test_coupled_capture_over_loopback(tmp_path):
    subprocess.run([sys.executable, __file__, str(tmp_path)], check=True, timeout=35)


def loopback(tmp):
    # A fresh process sets loopback discovery before libca opens its first context.
    from contextlib import ExitStack
    from unittest.mock import patch
    with ExitStack() as sockets:
        ports = []
        for _ in range(2):
            udp = sockets.enter_context(socket.socket(socket.AF_INET, socket.SOCK_DGRAM))
            udp.bind(("127.0.0.1", 0))
            ports.append(str(udp.getsockname()[1]))
    os.environ.update(EPICS_CA_AUTO_ADDR_LIST="NO", EPICS_CA_ADDR_LIST="127.0.0.1",
                      EPICS_CA_SERVER_PORT=ports[0], EPICS_CAS_SERVER_PORT=ports[0],
                      EPICS_CA_REPEATER_PORT=ports[1], EPICS_CAS_INTF_ADDR_LIST="127.0.0.1",
                      EPICS_CAS_AUTO_BEACON_ADDR_LIST="NO", EPICS_CAS_BEACON_ADDR_LIST="127.0.0.1")
    context = load_model_context("half")
    _, state, _ = downstream_state(*downstream_sources(context))
    demo, _ = capture.capture_coupled(context, synthetic=True)
    mapping = {name: {"pv": f"LOOPBACK:{name}:B", "direction": "signed_z"} for name in capture.COILS}
    rows = []
    for entry in demo.entries:
        pv = mapping[entry.element_id]["pv"] if entry.logical_channel == capture.FIELD_CHANNEL else entry.pv_name
        rows.append(f'record(ai,"{pv}") {{ field(INP,"{entry.value}") field(EGU,"{entry.unit}") field(PINI,"YES") }}')
    db = tmp / "private.db"
    db.write_text("\n".join(rows))
    with (tmp / "ioc.log").open("wb") as log, ExitStack() as cleanup:
        for args in ([shutil.which("caRepeater")], [shutil.which("softIoc"), "-d", str(db)]):
            service = cleanup.enter_context(subprocess.Popen(args, cwd=tmp, stdin=subprocess.PIPE, stdout=log, stderr=log))
            cleanup.callback(service.terminate)
        with patch.object(capture, "site_field_mapping", return_value=mapping):
            snap, proof = capture.capture_coupled(context, allow_live=True, timeout_s=8)
        binding = capture.coupled_inputs(context, state, snap, proof)
        assert binding["source"] == "real" and binding["gun_voltage_kv"] == 100
        assert len(binding["solenoids"]) == 5 and len(binding["quadrupoles_m2"]) == 63
        archive_particle_capture(tmp / "captured", snap, proof)


if __name__ == "__main__":
    loopback(Path(sys.argv[1]))
