"""Bounded symmetry/convexity recovery for virtual scans, with complete traces.

Based on PyEmittance's scan controls (see PYEMITTANCE_LICENSE). Recovery limits,
coordinate-aware curvature and midpoint replenishment are local adaptations;
this does not assert the original paper enabled these exact virtual settings.
"""
from contextlib import contextmanager

import numpy as np

from .adaptive_scan import AdaptiveScanObjective, FINE_POINTS, ScanFit, weighted_fit
from .types import fingerprint


EXTRA_POINTS = 12  # Per plane, excluding reused coordinates.
RECOVERY_ROUNDS = 2
TOLERANCE = 1e-12


def symmetry_points(x, widths):
    """Author's sample-count balancing rule, bounded and deduplicated."""
    x, widths = np.asarray(x), np.asarray(widths)
    minimum = int(np.argmin(widths))
    left, right = minimum, len(x)-minimum-1
    step = np.ptp(x)/len(x)
    if left == right:
        return np.empty(0)
    count = abs(left-right)
    if left > right:
        candidates = np.linspace(x[-1]+step, x[-1]+(count+1)*step, count)
    else:
        candidates = np.linspace(x[0]-count*step, x[0]-step, count)
    candidates = np.unique(np.clip(candidates,0.,1.))
    return candidates[~np.any(np.abs(candidates[:,None]-x[None,:]) <= TOLERANCE,axis=1)]


def convex_indices(x, widths):
    """Connected convex region containing the sampled waist; use actual spacing.

    Unlike the author's index-based gradient, this handles nonuniform spacing
    after boundary clipping/deduplication. Never fall back to all data on failure.
    """
    x, widths = np.asarray(x), np.asarray(widths)
    if len(x) < 3:
        return np.empty(0,dtype=int)
    curvature = np.gradient(np.gradient(widths**2,x),x)
    convex = curvature > np.max(np.abs(curvature))*1e-10
    minimum = int(np.argmin(widths))
    if not convex[minimum]:
        return np.empty(0,dtype=int)
    low = high = minimum
    while low > 0 and convex[low-1]: low -= 1
    while high+1 < len(x) and convex[high+1]: high += 1
    return np.arange(low,high+1)


class ControlledScanObjective(AdaptiveScanObjective):
    backend = "adaptive_controlled"

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.fingerprint = fingerprint(dict(base=self.fingerprint,controls_version=1,
            extra_points=EXTRA_POINTS,recovery_rounds=RECOVERY_ROUNDS,tolerance=TOLERANCE))
        self._execution_cache = None
        self._execution_paths = None

    @contextmanager
    def execution_session(self, paths):
        if self._execution_cache is not None:
            raise RuntimeError("Nested scan execution sessions are not supported")
        self._execution_cache, self._execution_paths = {}, paths
        try:
            yield
        finally:
            self._execution_cache = self._execution_paths = None

    def _scan(self, paths, current):
        cache, queried = {}, []
        def measure(points):
            keys = [float(round(float(v),12)) for v in points]
            new = list(dict.fromkeys(k for k in keys if k not in cache))
            if new:
                coordinates = np.column_stack((np.repeat(current[None,:],len(new),axis=0),new))
                values = {p: paths[p](coordinates) for p in self.domain.planes}
                for i,k in enumerate(new):cache[k] = {p: values[p][i] for p in values}
                queried.extend(coordinates.tolist())
            return {p: np.array([cache[k][p] for k in keys]) for p in self.domain.planes}

        from .adaptive_scan import COARSE_POINTS, adapted_range
        coarse = np.linspace(0.,1.,COARSE_POINTS)
        coarse_values = measure(coarse)
        result = {"coarse_coordinates": self._coordinates(current[None,:],coarse[None,:])[0],"planes":{}}
        for plane in self.domain.planes:
            fine,status = adapted_range(coarse,coarse_values[plane])
            fine = np.round(fine,12)
            x = fine.copy()
            dropped = 0
            extras = 0
            fit = ScanFit(status)
            if status == "ok":
                y = measure(x)[plane]
                if not np.all(np.isfinite(y) & (y > 0)):
                    fit = ScanFit("invalid_width")
                else:
                    additions = symmetry_points(x,y)
                    for round_index in range(RECOVERY_ROUNDS+1):
                        # Count novel coordinates only. Other planes and coarse
                        # queries may already have supplied a requested width.
                        novel = sum(float(round(v,12)) not in cache for v in additions)
                        if extras+novel > EXTRA_POINTS:
                            fit = ScanFit("recovery_budget_exhausted")
                            break
                        extras += novel
                        x = np.unique(np.round(np.r_[x,additions],12))
                        y = measure(x)[plane]
                        if not np.all(np.isfinite(y) & (y > 0)):
                            fit = ScanFit("invalid_width")
                            break
                        keep = convex_indices(x,y)
                        dropped += len(x)-len(keep)
                        if len(keep) < 3:
                            fit = ScanFit("no_convex_region")
                            break
                        x,y = x[keep],y[keep]
                        if len(x) >= FINE_POINTS:
                            low,high = self.domain.k1_bounds
                            rows = self._transport(low+x*(high-low),plane)
                            fit = weighted_fit(rows,y,self.beta_gamma,
                                               max_relative_error=self.max_relative_emittance_error)
                            break
                        if round_index == RECOVERY_ROUNDS:
                            fit = ScanFit("insufficient_convex_points")
                            break
                        # Deterministic midpoint bisection stays inside the
                        # retained region, including on an irregular grid.
                        filled = x.copy()
                        while len(filled) < FINE_POINTS:
                            gap = int(np.argmax(np.diff(filled)))
                            midpoint = round(float((filled[gap]+filled[gap+1])/2),12)
                            if midpoint <= filled[gap] or midpoint >= filled[gap+1]:break
                            filled = np.insert(filled,gap+1,midpoint)
                        additions = filled[~np.isin(filled,x)]
                        if not len(additions):
                            fit = ScanFit("collapsed_range")
                            break
            result["planes"][plane] = dict(fit=fit,
                fine_coordinates=self._coordinates(current[None,:],fine[None,:])[0],
                fit_coordinates=self._coordinates(current[None,:],x[None,:])[0],
                discarded_points=dropped,extra_queries=extras,
                boundary_limited=bool(len(x) and (x[0] <= TOLERANCE or x[-1] >= 1-TOLERANCE)))
        result["execution_coordinates"] = np.asarray(queried)
        return result

    def scans(self, paths, currents):
        rows = []
        for current in np.atleast_2d(currents):
            key = tuple(current)
            cache = self._execution_cache if paths is self._execution_paths else None
            if cache is not None and key in cache:
                row = cache[key]
            else:
                row = self._scan(paths,current)
                if cache is not None:cache[key] = row
            rows.append(row)
        return rows

    def execution_coordinates(self, paths, currents):
        return np.concatenate([row["execution_coordinates"] for row in self.scans(paths,currents)])
