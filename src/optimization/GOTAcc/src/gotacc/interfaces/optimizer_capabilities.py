"""How optimizers submit candidates to the movement evaluator."""

from dataclasses import dataclass
from typing import Literal


@dataclass(frozen=True)
class OptimizerCapabilities:
    evaluation: Literal["single", "batch"]
    aliases: tuple[str, ...] = ()
    online_reorder: bool = False


# Batch refers to exchangeable rows passed together to the evaluator. Some
# optimizers generate several candidates but still evaluate them one at a time.
OPTIMIZER_CAPABILITIES = {
    "bo": OptimizerCapabilities("single", ("bayesopt", "bayesian_optimization")),
    "consbo": OptimizerCapabilities("single", ("constrained_bo", "constrained_bayesian_optimization")),
    "turbo": OptimizerCapabilities("single", ("trust_region_bo",)),
    "rcds": OptimizerCapabilities("single"),
    "mggpo_so": OptimizerCapabilities(
        "single", ("smggpo", "single_objective_mggpo", "single_objective_mg-gpo")
    ),
    "consmggpo_so": OptimizerCapabilities(
        "batch",
        (
            "constrained_mggpo_so",
            "single_objective_consmggpo",
            "single_objective_constrained_mggpo",
            "single_objective_constrained_mg-gpo",
        ),
        online_reorder=True,
    ),
    "mobo": OptimizerCapabilities("single"),
    "consmobo": OptimizerCapabilities("single", ("constrained_mobo", "constrained_multi_objective_bo")),
    "consmggpo": OptimizerCapabilities(
        "batch", ("constrained_mggpo", "constrained_mg-gpo"), online_reorder=True
    ),
    "mggpo": OptimizerCapabilities("batch"),
    "mopso": OptimizerCapabilities("batch"),
    "nsga2": OptimizerCapabilities("batch", ("nsga-ii",)),
}

_BY_NAME = {
    name: capability
    for canonical, capability in OPTIMIZER_CAPABILITIES.items()
    for name in (canonical, *capability.aliases)
}

ONLINE_REORDER_REQUIREMENT = "Online Distance and Direction require ConsMGGPO or ConsMGGPO-SO."


def supports_batch_reordering(optimizer: str, *, online: bool) -> bool:
    """Online use requires explicit support in addition to batch evaluation."""
    capability = _BY_NAME.get(str(optimizer).lower())
    return (
        capability is not None
        and capability.evaluation == "batch"
        and (not online or capability.online_reorder)
    )
