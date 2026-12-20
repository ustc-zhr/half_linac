"""Synthetic smoke fixture. Its ticks and signals have no machine interpretation."""
from ..algorithms.multipoint_bax import Config
from .evaluate import POSITIONS
from .r0_demo import DemoMachine, demo_plan
from .r1 import run_arm
from .r1_plan import R1Plan
from .timing import ActionCost, Budget


def smoke_plan():
    r0 = demo_plan()
    config = Config(seed=8, posterior_samples=4, features=64, search_points=16,
                    path_support=8, output_neighbors=2, gp_restarts=1, gp_iterations=30,
                    information_qmc_samples=64, entropy_quadrature_order=8,
                    feasibility_weight_floor=.01, penalize_repeats=True)
    return R1Plan(r0.scan, r0.points_a[0], ((-.25, .25),) * 3, .001,
                  Budget(search_ns=169, preparation_ns=1, scan_ns=21, restore_ns=5, buffer_ns=5),
                  ActionCost(13, 1, 0, 0), ActionCost(0, 21, 0, 0),
                  config, refresh_every=2, c_seed=5, c_exploration=.01,
                  charge_floor_nc=(.001, .001))


def synthetic_clock(machine, plan, method):
    # One tick per acquired window. Include a synthetic 13 ticks of E computation
    # per query to keep this fixture small. Never use this clock to compare methods.
    def now():
        if method == "C":
            return machine.calls
        searches = max(0, machine.calls - 2 * POSITIONS)
        queries = min(searches, plan.budget.search_ns // plan.e_cost.total_ns)
        return machine.calls + queries * plan.e_cost.decide_ns
    return now


def demo(method, directory):
    plan, machine = smoke_plan(), DemoMachine()
    return run_arm(machine, plan, method, directory, stop_at_ns=plan.budget.total_ns,
                   clock=synthetic_clock(machine, plan, method))
