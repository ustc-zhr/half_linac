"""Offline-only pair fixture. One shared synthetic clock and one in-memory device."""
from .evaluate import POSITIONS
from .pair import run_pair
from .r0_demo import DemoMachine
from .r1_demo import smoke_plan


class PairBench(DemoMachine):
    def __init__(self, plan, order):
        super().__init__()
        self.plan, self.order = plan, order
        self.extra_ticks = self.prepared = 0

    def clock(self):
        return self.calls + self.extra_ticks

    def prepare(self, initial, directory):
        super().prepare(initial, directory)
        self.method = self.order[self.prepared]
        self.prepared += 1
        self.first_call = self.calls

    def acquire(self, *args, **kwargs):
        value = super().acquire(*args, **kwargs)
        query = self.calls - self.first_call - 2 * POSITIONS
        if self.method == "E" and 0 < query <= self.plan.budget.search_ns // self.plan.e_cost.total_ns:
            self.extra_ticks += self.plan.e_cost.decide_ns
        return value


def demo_pair(order, directory, *, plan=None, drift_limit_pct=5., **kwargs):
    plan = plan or smoke_plan()
    machine = PairBench(plan, order)
    return run_pair(machine, plan, directory, order=order, drift_limit_pct=drift_limit_pct,
                    clock=machine.clock, stop_at_ns=2 * plan.budget.total_ns, synthetic=True, **kwargs)
