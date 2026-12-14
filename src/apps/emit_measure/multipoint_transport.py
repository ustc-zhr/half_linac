"""Frozen, checked scan transport for continuous virtual quadrupole scans.

Model calls occur only while building the archive. Runtime interpolation never
consults a device or mutable lattice. Finite off-grid checks are evidence of
interpolation accuracy, not a rigorous global error bound or machine validation.
"""
from dataclasses import dataclass

import numpy as np
from scipy.interpolate import CubicSpline


@dataclass(frozen=True)
class TransportTolerance:
    relative: float = 1e-5
    absolute: float = 1e-8
    max_model_calls: int = 1025

    def __post_init__(self):
        if (not np.isfinite(self.relative+self.absolute) or self.relative <= 0 or self.absolute <= 0
                or type(self.max_model_calls) is not int or self.max_model_calls < 33):
            raise ValueError('Invalid frozen transport tolerances or model-call budget')


class FrozenScanTransport:
    schema = 'half_frozen_scan_transport_v1'

    def __init__(self, data):
        if data.get('schema') != self.schema:
            raise ValueError('Unsupported frozen scan transport')
        self.k1 = np.array(data['k1'], dtype=float)
        self.rows = {p: np.array(r, dtype=float) for p, r in data['rows'].items()}
        if (self.k1.ndim != 1 or len(self.k1) < 4 or not np.all(np.isfinite(self.k1))
                or np.any(np.diff(self.k1) <= 0) or not set(self.rows).issubset({'x', 'y'}) or not self.rows
                or any(r.shape != (len(self.k1), 2) or not np.all(np.isfinite(r)) for r in self.rows.values())):
            raise ValueError('Invalid frozen transport grid or rows')
        self.splines = {p: CubicSpline(self.k1, r, axis=0, extrapolate=False) for p, r in self.rows.items()}

    def __call__(self, k1, plane):
        values = np.asarray(k1, dtype=float)
        if not np.all(np.isfinite(values)) or np.any(values < self.k1[0]) or np.any(values > self.k1[-1]):
            raise ValueError('Transport query is outside the frozen K1 domain')
        result = self.splines[plane](values)
        if not np.all(np.isfinite(result)):
            raise ValueError('Nonfinite frozen transport interpolation')
        return result


def freeze_scan_transport(evaluate, scan_grid, planes, *, tolerance=None, check=lambda: None):
    """evaluate(k1) returns each plane's (r11,r12); retain exact validation knots."""
    tolerance = tolerance or TransportTolerance()
    grid = np.asarray(scan_grid, dtype=float)
    if grid.ndim != 1 or len(grid) < 3 or not np.all(np.isfinite(grid)) or np.any(np.diff(grid) <= 0):
        raise ValueError('An increasing scan grid is required')
    resolution = 32*np.finfo(float).eps*max(1., float(np.max(np.abs(grid))))
    if np.min(np.diff(grid)) <= resolution:
        raise ValueError('K1 grid spacing is below reliable interpolation resolution')
    # Keep the exact measured validation knots. np.unique alone can retain two
    # almost equal numbers produced by different linspace step sizes.
    knots = list(grid)
    for value in np.linspace(grid[0], grid[-1], 9):
        if min(abs(value-k) for k in knots) > resolution:
            knots.append(value)
    knots = np.sort(knots)
    cache = {}
    def sample(value):
        key = float(value)
        check()
        if key not in cache:
            if len(cache) >= tolerance.max_model_calls:
                raise ValueError('Frozen transport did not meet tolerance within its model-call budget')
            rows = evaluate(key)
            if set(rows) != set(planes) or any(np.shape(rows[p]) != (2,) or not np.all(np.isfinite(rows[p])) for p in planes):
                raise ValueError('Model returned invalid scan transport rows')
            cache[key] = {p: list(map(float, rows[p])) for p in planes}
        return cache[key]
    while True:
        data = dict(schema=FrozenScanTransport.schema, k1=knots.tolist(),
                    rows={p: [sample(k)[p] for k in knots] for p in planes})
        transport = FrozenScanTransport(data)
        probes = (knots[:-1, None]+np.diff(knots)[:, None]*np.array([.25, .5, .75])).ravel()
        actual = {p: np.array([sample(k)[p] for k in probes]) for p in planes}
        errors = {p: np.abs(transport(probes, p)-actual[p])/
                  (tolerance.absolute+tolerance.relative*np.abs(actual[p])) for p in planes}
        maximum = max(float(np.max(e)) for e in errors.values())
        if maximum <= 1:
            data['validation'] = dict(k1=probes.tolist(), rows={p: r.tolist() for p, r in actual.items()},
                max_scaled_error=maximum, absolute_tolerance=tolerance.absolute,
                relative_tolerance=tolerance.relative, model_calls=len(cache),
                method='not-a-knot cubic spline; quarter/midpoint checks in every interval')
            return data
        knots = np.unique(np.r_[knots, probes])
