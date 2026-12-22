"""Choose one fixed-endpoint plan that passes every specified direction deadband."""
from __future__ import annotations

import numpy as np

from gotacc.interfaces.movement_planning import JointSearch, LocalSearch, direction_counts


class MultiBandSearch(LocalSearch):
    """Reference plus one V1.4 proposal per band. Each band has its own reference history."""

    def __init__(self, names, axes, bands_ma):
        if not bands_ma or 0 not in bands_ma or len(set(bands_ma)) != len(bands_ma):
            raise ValueError("Require distinct bands including zero")
        super().__init__(names, dict(order="distance", axes=axes), keep_fixed_peaks=True)
        self.searches = []
        for band in bands_ma:
            settings = {n: dict(row, deadband=band / 1000) for n, row in axes.items()}
            self.searches.append(JointSearch(names, dict(order="distance", axes=settings),
                                             travel_budget=.05, per_axis=True))

    def plan(self, start, points):
        points = np.asarray(points, dtype=float)
        reference = super().plan(start, points)
        incoming = [p.incoming.copy() for p in self.searches]
        proposals = [reference] + [p.refine(start, points, reference) for p in self.searches]
        steps = np.stack([self._deltas(start, points[order]) for order in proposals])
        allowed = np.ones(len(proposals), dtype=bool)
        score = np.zeros(len(proposals), dtype=int)
        for p, previous in zip(self.searches, incoming, strict=True):
            rev, opp, end = direction_counts(steps, previous, p.direction, p.deadband)
            guarded = rev + (end != end[0])
            allowed &= ((guarded <= rev[0]) & (opp <= opp[0])).all(axis=1)
            score += (guarded + opp).sum(axis=1)
        lengths = np.abs(steps / self.scale).sum(axis=(1, 2))
        # The unmodified reference is always feasible and wins exact ties.
        winner = min(np.flatnonzero(allowed), key=lambda i: (score[i], lengths[i]))
        return proposals[winner].copy()
