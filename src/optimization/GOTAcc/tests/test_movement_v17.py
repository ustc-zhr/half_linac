"""Check the VM experiment's isolation and row audit without opening any sockets."""
import json
from types import SimpleNamespace

import numpy as np
import pytest

from experiments.movement_v17.half_vm import ca_environment, database, local_endpoint
from experiments.movement_v17.verify import task_config, verify_rows, visit_order


def test_ca_uses_a_private_loopback_endpoint(monkeypatch):
    monkeypatch.setenv("EPICS_CA_NAME_SERVERS", "external")
    monkeypatch.setenv("EPICS_CA_ADDR_LIST", "external")
    monkeypatch.setenv("EPICS_CAS_INTF_ADDR_LIST", "0.0.0.0")
    env = ca_environment(32441, 32442)
    assert "EPICS_CA_NAME_SERVERS" not in env
    assert env["EPICS_CA_AUTO_ADDR_LIST"] == env["EPICS_CAS_AUTO_BEACON_ADDR_LIST"] == "NO"
    assert env["EPICS_CA_ADDR_LIST"] == "127.0.0.1:32441"
    assert env["EPICS_CAS_INTF_ADDR_LIST"] == "127.0.0.1"
    assert env["EPICS_CAS_BEACON_ADDR_LIST"] == "127.0.0.1:32442"
    assert local_endpoint("127.0.0.1:32441", 32441)
    assert not local_endpoint("127.0.0.1:5064", 32441)
    assert not local_endpoint("192.0.2.1:32441", 32441)
    monkeypatch.setattr("socket.gethostbyname", lambda _: "192.0.2.1")
    assert not local_endpoint("localhost:32441", 32441)


def test_unexpected_vm_channel_is_rejected_before_startup(tmp_path):
    with pytest.raises(ValueError, match="QL07.K1"):
        database("test:", {"QL07": {"K1": "unexpected"}}, tmp_path)


@pytest.mark.parametrize("check", [True, False])
def test_planning_stays_outside_epics_task(tmp_path, check):
    vm = SimpleNamespace(names=list("ABCDEFGH"), initial=np.zeros(3))
    device = task_config(tmp_path, vm, [1, 2], check=check).backend.kwargs
    offline = task_config(tmp_path, vm, [1, 2], func=lambda x: x).backend.kwargs
    assert device["combine_mode"] == offline["combine_mode"] == "vector"
    assert "movement_policy" not in device
    assert device["readback_check"] is check
    assert device["write_policy_kwargs"]["links"][0]["target_readback_pv"] == "C"


def test_visit_order_restarts_row_numbers_for_each_batch(tmp_path):
    log = tmp_path / "movement.jsonl"
    log.write_text("\n".join(json.dumps(dict(event="plan", order=o)) for o in ([1, 0, 2], [0, 1])))
    np.testing.assert_array_equal(visit_order(tmp_path, "fixed_distance", [3, 2]), [1, 0, 2, 3, 4])
    log.write_text(json.dumps(dict(event="plan", order=[1, 1, 2])))
    with pytest.raises(AssertionError):
        visit_order(tmp_path, "fixed_distance", [3])


@pytest.mark.parametrize("column", range(7))
def test_row_audit_detects_permuted_knobs_link_objectives_or_constraints(column):
    rows = np.array([[1, 2, 2.5, 10, 11, 12, 13], [2, 3, 2, 20, 21, 22, 23]], dtype=float)
    opt = SimpleNamespace(history_X=rows[:, :2], history_Y=-rows[:, 3:5], history_C=rows[:, 5:],
                          history_feasible=np.array([True, False]), history_status=["ok", "infeasible"])
    visits = np.array([1, 0])
    measured = rows[visits]
    verify_rows(opt, visits, measured, [0, 0, 3], [15, 16])
    measured[:, column] = rows[:, column]
    with pytest.raises(AssertionError):
        verify_rows(opt, visits, measured, [0, 0, 3], [15, 16])
