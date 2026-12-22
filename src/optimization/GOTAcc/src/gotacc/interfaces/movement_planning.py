"""Fixed-endpoint movement planners for exchangeable batches of setpoints."""
from __future__ import annotations

from collections.abc import Mapping
from functools import lru_cache
from itertools import islice

import numpy as np

from .movement import MovementPolicy


def build_movement_policy(names, config):
    """Create a fresh planner for a single session, preserving V1 orders."""
    if not isinstance(config, Mapping):
        raise ValueError("movement_policy must be a mapping")
    mode = config.get("order", "original")
    if mode not in ("fixed_distance", "fixed_direction"):
        return MovementPolicy(names, config)
    # Both modes start with the same distance-only fixed-endpoint reference.
    base = {**config, "order": "distance"}
    if mode == "fixed_distance":
        policy = LocalSearch(names, base, keep_fixed_peaks=True)
    else:
        policy = JointSearch(names, base, travel_budget=0.05, per_axis=True)
        if not policy.direction.any():
            raise ValueError("Direction requires an up or down preference on at least one axis")
    policy.mode = mode
    return policy


class FixedEnd(MovementPolicy):
    """Keep the original batch endpoint and check the final edge."""

    def plan(self, start, points):
        base = self._deltas(start, points)
        self.check_step(np.zeros_like(self.limit), abs(base).max(axis=0))
        original = np.arange(len(points))
        if len(points) <= 2:
            return original
        order = np.r_[super().plan(start, points[:-1]), len(points) - 1]
        trial = self._deltas(start, points[order])
        if (np.any(abs(trial).max(axis=0) > abs(base).max(axis=0))
                or np.abs(trial / self.scale).sum() > np.abs(base / self.scale).sum()
                or (self.order == "direction" and
                    (trial * self.direction < -self.deadband).sum()
                    > (base * self.direction < -self.deadband).sum())):
            return original
        return order


def edge_costs(start, points, scale, peak):
    """Vertex zero is the start, vertex N is the mandatory final row."""
    nodes = np.vstack((start, points))
    with np.errstate(over="raise", invalid="raise", divide="raise"):
        step = np.abs(nodes[:, None, :] - nodes[None, :, :])
        costs = (step / scale).sum(axis=2)
    costs[(step > peak).any(axis=2)] = np.inf
    return costs


def improve(costs, route):
    """Best-improvement 2-opt and single-row relocation, keeping both ends fixed."""
    route = route.copy()
    n = len(route) - 1
    # Reverse vertices i+1 through j, or move vertex k after edge origin t.
    i, j = np.triu_indices(n, 2)
    vertex = np.arange(1, n)[:, None]
    origin = np.arange(n)
    k, t = np.nonzero((origin != vertex) & (origin != vertex - 1))
    k += 1
    for _ in range(2 * n):
        left, right = route[:-1], route[1:]
        edge = costs[left, right]
        reverse = (costs[left[i], left[j]] + costs[right[i], right[j]]
                   - edge[i] - edge[j])
        move = (costs[route[k - 1], route[k + 1]] + costs[left[t], route[k]]
                + costs[route[k], right[t]] - edge[k - 1] - edge[k] - edge[t])
        r, m = reverse.argmin(), move.argmin()
        if min(reverse[r], move[m]) >= 0:
            break
        if reverse[r] <= move[m]:
            section = slice(i[r] + 1, j[r] + 1)
            candidate = route.copy()
            candidate[section] = route[section][::-1]
        else:
            pos = t[m] + int(t[m] < k[m])
            candidate = np.insert(np.delete(route, k[m]), pos, route[k[m]])
        # Ignore cancellation-scale gains and prevent cycles on tied distances.
        if costs[candidate[:-1], candidate[1:]].sum() >= edge.sum():
            break
        route = candidate
    return route


class LocalSearch(FixedEnd):
    """Keep the V1.2 result as incumbent, even if a search finds no improvement."""

    def __init__(self, names, config, *, keep_fixed_peaks=False):
        super().__init__(names, config)
        self.keep_fixed_peaks = keep_fixed_peaks

    def plan(self, start, points):
        if self.order != "distance":
            raise ValueError("Fixed-endpoint search only supports distance")
        points = np.asarray(points, dtype=float)
        best = super().plan(start, points)
        if len(points) <= 2:
            return best
        fixed = abs(self._deltas(start, points[best]))
        cap = (fixed if self.keep_fixed_peaks else abs(self._deltas(start, points))).max(axis=0)
        costs = edge_costs(start, points, self.scale, cap)
        length = (fixed / self.scale).sum()
        original = np.arange(len(points) + 1)
        seeds = []
        if np.isfinite(costs[original[:-1], original[1:]]).all():
            seeds.append(original)
        if not seeds or not np.array_equal(best + 1, original[1:]):
            seeds.append(np.r_[0, best + 1])
        for seed in seeds:
            order = improve(costs, seed)[1:] - 1
            delta = abs(self._deltas(start, points[order]))
            trial = (delta / self.scale).sum()
            if trial < length and np.all(delta.max(axis=0) <= cap):
                best, length = order, trial
        return best


def _moves(n):
    original = tuple(range(n))
    for i in range(n - 1):
        for j in range(i + 1, n - 1):
            yield original[:i] + original[i:j + 1][::-1] + original[j + 1:]
        for j in range(n - 1):
            # Adjacent insertions duplicate the two-row reversals above.
            if abs(i - j) > 1:
                order = list(original)
                order.insert(j, order.pop(i))
                yield tuple(order)


@lru_cache(maxsize=8)
def neighbors(n):
    """Permutations of N row indices. The final row is pinned."""
    result = np.array(list(_moves(n)), dtype=int).reshape(-1, n)
    result.flags.writeable = False
    return result


def _candidate_chunks(best, cost, ceiling):
    # Avoid retaining a cubic-size array of permutations for large populations.
    n = len(best)
    if n <= 64:
        chunks = (neighbors(n),)
    else:
        moves = _moves(n)
        chunks = iter(lambda: list(islice(moves, 1024)), [])
    for chunk in chunks:
        candidates = best[chunk]
        previous = np.column_stack((np.zeros(len(candidates), int), candidates[:, :-1] + 1))
        distance = cost[previous, candidates + 1].sum(axis=1)
        # The edge sum may round differently. Enforce the exact ceiling in refine.
        candidates = candidates[distance <= ceiling * (1 + 1e-12)]
        for first in range(0, len(candidates), 128):
            yield candidates[first:first + 128]


def direction_counts(delta, incoming, direction, deadband):
    """Count turns across zero/deadband steps per route and axis."""
    signs = np.where(np.abs(delta) > deadband, np.sign(delta), 0).astype(np.int8)
    opposite = (signs * direction < 0).sum(axis=1)
    if np.all(signs):
        reversals = (np.diff(signs, axis=1) != 0).sum(axis=1)
        reversals += signs[:, 0] * incoming < 0
        return reversals, opposite, signs[:, -1]
    last = np.broadcast_to(incoming, signs[:, 0].shape).copy()
    reversals = np.zeros(last.shape, dtype=int)
    for step in signs.transpose(1, 0, 2):
        reversals += last * step < 0
        np.copyto(last, step, where=step != 0)
    return reversals, opposite, last


class JointSearch(LocalSearch):
    """One instance per trajectory. Carry only the reference direction across batches."""

    def __init__(self, names, config, *, travel_budget, per_axis=False):
        super().__init__(names, config, keep_fixed_peaks=True)
        if not np.isfinite(travel_budget) or travel_budget < 0:
            raise ValueError("Expected a finite nonnegative travel budget")
        self.travel_budget = travel_budget
        self.per_axis = per_axis
        self.incoming = np.zeros(len(names), dtype=np.int8)
        self._endpoint = None

    def reset_history(self):
        self.incoming.fill(0)
        self._endpoint = None

    def plan(self, start, points):
        points = np.asarray(points, dtype=float)
        reference = super().plan(start, points)
        if self._endpoint is not None:
            self.incoming[np.abs(self._endpoint - start) > self.deadband] = 0
        result = self.refine(start, points, reference)
        self._endpoint = points[-1].copy()
        return result

    def refine(self, start, points, reference):
        """Refine a V1.3 strict reference shared by one or more offline comparisons."""
        delta = self._deltas(start, points[reference])
        rev, opp, end = direction_counts(delta[None], self.incoming, self.direction, self.deadband)
        length = np.abs(delta / self.scale).sum()
        ceiling = min(length * (1 + self.travel_budget),
                      np.abs(self._deltas(start, points) / self.scale).sum())
        cost = edge_costs(start, points, self.scale, abs(delta).max(axis=0))
        best = reference
        score = (rev.sum() + opp.sum(), rev.sum(), length)
        for _ in range(min(12, len(points))):
            winner = best
            for orders in _candidate_chunks(best, cost, ceiling):
                paths = points[orders]
                steps = np.diff(paths, axis=1, prepend=np.broadcast_to(start, paths[:, :1].shape))
                lengths = np.abs(steps / self.scale).sum(axis=(1, 2))
                turns, contrary, final = direction_counts(
                    steps, self.incoming, self.direction, self.deadband)
                # Each differing final sign can add one future reversal on that axis.
                guarded = turns + (final != end)
                allowed = lengths <= ceiling
                if self.per_axis:
                    allowed &= ((guarded <= rev) & (contrary <= opp)).all(axis=1)
                guarded = guarded.sum(axis=1)
                contrary = contrary.sum(axis=1)
                valid = np.flatnonzero(allowed & (guarded <= rev.sum()) & (contrary <= opp.sum()))
                if not len(valid):
                    continue
                total = guarded + contrary
                j = valid[np.lexsort((lengths[valid], guarded[valid], total[valid]))[0]]
                trial = (total[j], guarded[j], lengths[j])
                if trial < score:
                    winner, score = orders[j], trial
            if winner is best:
                break
            best = winner
        self.incoming = end[0].copy()
        return best.copy()
