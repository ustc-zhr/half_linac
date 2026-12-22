"""Compatibility at both movement entry points, without creating EPICS channels."""

import pytest

from gotacc.gui.services.task_service import SUPPORTED_GUI_OPTIMIZERS
from gotacc.interfaces.epics_movement import online_policy
from gotacc.interfaces.movement import check_batch_support
from gotacc.interfaces.optimizer_capabilities import OPTIMIZER_CAPABILITIES


# Keep expected support independent of the capability table.
ONLINE_BATCH = (
    "consmggpo", "constrained_mggpo", "constrained_mg-gpo",
    "consmggpo_so", "constrained_mggpo_so", "single_objective_consmggpo",
    "single_objective_constrained_mggpo", "single_objective_constrained_mg-gpo",
)
OFFLINE_BATCH = ONLINE_BATCH + ("mggpo", "mopso", "nsga2", "nsga-ii")
SINGLE = (
    "bo", "bayesopt", "bayesian_optimization", "consbo", "constrained_bo",
    "constrained_bayesian_optimization", "turbo", "trust_region_bo", "rcds",
    "mggpo_so", "smggpo", "single_objective_mggpo", "single_objective_mg-gpo",
    "mobo", "consmobo", "constrained_mobo", "constrained_multi_objective_bo",
)


def test_capabilities_cover_all_optimizers_without_alias_collisions():
    assert set(OPTIMIZER_CAPABILITIES) == SUPPORTED_GUI_OPTIMIZERS
    names = [
        name for canonical, capability in OPTIMIZER_CAPABILITIES.items()
        for name in (canonical, *capability.aliases)
    ]
    assert sorted(names) == sorted(OFFLINE_BATCH + SINGLE)


def _online(optimizer, order):
    return online_policy(
        optimizer, {"order": order, "axes": {"Q": {"direction": "up"}}},
        write_policy=None, setpoints=["Q"], readbacks=[], knob_count=1,
        readback_check=False, readback_tol=None,
    )


@pytest.mark.parametrize("name", OFFLINE_BATCH + SINGLE + ("unknown", " consmggpo", "consmggpo "))
def test_movement_compatibility_by_optimizer(name):
    for optimizer in (name, name.upper()):
        check_batch_support(optimizer, {})
        check_batch_support(optimizer, {"order": "monitor"})
        assert _online(optimizer, "monitor").mode == "monitor"
        for order in ("distance", "direction", "fixed_distance", "fixed_direction"):
            if name in OFFLINE_BATCH:
                check_batch_support(optimizer, {"order": order})
            else:
                with pytest.raises(ValueError, match="does not submit exchangeable batches"):
                    check_batch_support(optimizer, {"order": order})

            if order in ("distance", "direction"):
                with pytest.raises(ValueError, match="Online movement supports"):
                    _online(optimizer, order)
            elif name in ONLINE_BATCH:
                assert _online(optimizer, order).mode == order
            else:
                with pytest.raises(ValueError, match="require ConsMGGPO"):
                    _online(optimizer, order)
