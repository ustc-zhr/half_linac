"""Two-stage virtual scans and PyEmittance-style weighted reconstruction.

Numerical procedures adapted from SLAC PyEmittance (MIT; see
PYEMITTANCE_LICENSE), commit fcfdfd87ca31561855bdadedd49afdfe3c0d019a.
This is a bounded, two-stage adapter, not the full hardware scan controller.
See docs/apps/EMIT_MULTIPOINT_BAX_SCAN_ALIGNMENT.md for deliberate differences.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .objective import ScanObjective
from .types import fingerprint


REFERENCE_COMMIT = "fcfdfd87ca31561855bdadedd49afdfe3c0d019a"
COARSE_POINTS = 10
FINE_POINTS = 10
RELATIVE_WIDTH_ERROR = .015


def adapted_range(coordinates, widths, points=FINE_POINTS):
    """Choose the fine range in normalized K1, using a quadratic in width².

Return (coordinates, status); failures never fabricate widths or emittance.
The full allowed interval is [0, 1], independent of machine current units.
"""
    x, y = np.asarray(coordinates, float), np.asarray(widths, float)
    if x.ndim != 1 or y.shape != x.shape or len(x) < 3:
        raise ValueError("Range adaptation needs at least three paired values")
    if not np.all(np.isfinite(y) & (y > 0)):
        return np.empty(0), "invalid_width"
    if not np.all(np.isfinite(x)) or np.any((x < 0) | (x > 1)) or np.any(np.diff(x) <= 0):
        raise ValueError("Scan coordinates must increase inside [0, 1]")
    spread = np.ptp(y)
    if spread/y.min() > 1:
        keep = y < y.min()+.3*spread
        if keep.sum() >= 3:
            x, y = x[keep], y[keep]
    c0, c1, c2 = np.polynomial.polynomial.polyfit(x, y*y, 2)
    minimum = int(np.argmin(y))
    if abs(c2) <= 1e-12*max(np.max(y*y), abs(c1)):
        return np.empty(0), "flat_or_linear_scan"
    if c2 < 0:
        # Author's concave-fit recovery: scan from the smallest observed width
        # toward the nearer minimum direction; respect the declared bounds.
        edge = 0. if x[minimum]-x[abs(minimum-2)] < 0 else 1.
        low, high = sorted((x[minimum], edge))
    else:
        level = 2*y.min()**2
        sampled_min = np.polynomial.polynomial.polyval(np.linspace(x.min(), x.max(), 25), (c0,c1,c2)).min()
        if level < sampled_min:
            level = 2*sampled_min
        if level < 0:
            level = np.mean(y*y)/5
        discriminant = c1*c1-4*c2*(c0-level)
        if not np.isfinite(discriminant) or discriminant < 0:
            return np.empty(0), "complex_roots"
        roots = np.sort((-c1+np.array([-1.,1.])*np.sqrt(discriminant))/(2*c2))
        low, high = np.clip(roots, 0., 1.)
    if high-low <= 1e-10:
        return np.empty(0), "collapsed_range"
    return np.linspace(low, high, points), "ok"


@dataclass(frozen=True)
class ScanFit:
    status: str
    emittance_mm_mrad: float = np.inf
    relative_error: float = np.inf


def weighted_fit(rows, widths_mm, beta_gamma, *, errors_mm=None, max_relative_error=None):
    """Author's weight 1/sigma + 1/(2*sigma*delta_sigma), evaluated in metres.

    Errors default to 1.5% of each latent width, as in EmitCalc. They are a
    fitting convention, not GP noise or a calibrated model-uncertainty estimate.
    Covariance is pinv(B) @ pinv(B).T; no residual variance multiplier.
    """
    sizes = np.asarray(widths_mm, float)*1e-3
    rows = np.asarray(rows, float)
    if sizes.ndim != 1 or rows.shape != (len(sizes), 2):
        raise ValueError("Transport rows must match scan widths")
    if len(sizes) < 3:
        return ScanFit("insufficient_points")
    if not np.all(np.isfinite(sizes) & (sizes > 0)):
        return ScanFit("invalid_width")
    errors = sizes*RELATIVE_WIDTH_ERROR if errors_mm is None else np.asarray(errors_mm, float)*1e-3
    if errors.shape != sizes.shape or not np.all(np.isfinite(errors) & (errors > 0)):
        return ScanFit("invalid_width_error")
    if not np.all(np.isfinite(rows)):
        return ScanFit("invalid_transport")
    weights = 1/sizes+1/(2*sizes*errors)
    design = np.column_stack((rows[:,0]**2, 2*rows[:,0]*rows[:,1], rows[:,1]**2))
    matrix = design*weights[:,None]
    scales = np.linalg.norm(matrix, axis=0)
    if np.any(scales == 0) or np.linalg.cond(matrix/scales) > 1e12:
        return ScanFit("singular_transport")
    inverse = np.linalg.pinv(matrix/scales)/scales[:,None]
    a,b,c = inverse@(weights*sizes**2)
    determinant = a*c-b*b
    if not np.isfinite(determinant) or a <= 0 or c <= 0 or determinant <= 0:
        return ScanFit("nonphysical_moments")
    emit = np.sqrt(determinant)
    gradient = np.array([c,-2*b,a])/(2*emit)
    error = np.linalg.norm(gradient@inverse)
    relative = float(error/emit)
    if not np.isfinite(relative):
        return ScanFit("invalid_uncertainty")
    if max_relative_error is not None and relative > max_relative_error:
        return ScanFit("fit_error_limit", relative_error=relative)
    return ScanFit("ok", float(emit*beta_gamma*1e6), relative)


class AdaptiveScanObjective(ScanObjective):
    """10 coarse points shared by planes, then 10 fine points per plane.

    ``k1``, ``coordinates``, ``from_widths`` and ``reconstruct`` retain the
    independent fixed validation scan. Only virtual path evaluation changes.
    Execution supports include coarse queries even though the fit uses fine
    points only. No scan coordinates or fits are cached across GP paths.
    """
    backend = "adaptive_pyemittance"
    value_gradient = None  # The selected range changes with the function path.

    def __init__(self, domain, transport, **kwargs):
        super().__init__(domain, transport, **kwargs)
        self._transport = transport
        # A transport_id must identify the entire frozen function, including
        # intermediate K1 values; fingerprint extra probes as a sanity check.
        probe = np.linspace(*domain.k1_bounds, 2*len(self.k1))
        self.fingerprint = fingerprint(dict(fixed_fingerprint=self.fingerprint,
            backend=self.backend, version=1, reference=REFERENCE_COMMIT,
            coarse_points=COARSE_POINTS, fine_points=FINE_POINTS,
            relative_width_error=RELATIVE_WIDTH_ERROR,
            transport_probes={p: np.asarray(transport(probe,p)).tolist() for p in domain.planes}))

    def _coordinates(self, currents, scans):
        return np.concatenate((np.broadcast_to(currents[:,None,:], (*scans.shape,self.domain.dimension)),
                               scans[:,:,None]), axis=2)

    def fit_plane(self, plane, k1, widths_mm):
        """Common fine-scan fit for virtual paths and independent measurements."""
        if plane not in self.domain.planes:
            raise ValueError("Plane is outside the scan target")
        return self._fit_rows(self._transport(np.asarray(k1), plane), widths_mm)

    def _fit_rows(self, rows, widths_mm):
        return weighted_fit(rows, widths_mm, self.beta_gamma,
                            max_relative_error=self.max_relative_emittance_error)

    def measurement_scan(self, current):
        """Create a pure, replayable scan; ``current`` uses normalized coordinates.

        This does not change the legacy fixed ``reconstruct`` contract or start I/O.
        """
        from .measurement_scan import AdaptiveMeasurementScan
        return AdaptiveMeasurementScan(self, current)

    def _ranges(self, paths, currents):
        currents = np.atleast_2d(currents)
        coarse = self._coordinates(currents, np.broadcast_to(np.linspace(0,1,COARSE_POINTS), (len(currents),COARSE_POINTS)))
        ranges, statuses = {}, {}
        for plane in self.domain.planes:
            widths = paths[plane](coarse.reshape(-1,self.domain.dimension+1)).reshape(len(currents),COARSE_POINTS)
            adapted = [adapted_range(coarse[i,:,-1], w) for i,w in enumerate(widths)]
            ranges[plane] = [r for r,_ in adapted]
            statuses[plane] = [s for _,s in adapted]
        return currents, coarse, ranges, statuses

    def execution_coordinates(self, paths, currents):
        currents, coarse, ranges, _ = self._ranges(paths, currents)
        points = [coarse.reshape(-1,self.domain.dimension+1)]
        for plane in self.domain.planes:
            for current, scan in zip(currents, ranges[plane]):
                if len(scan):
                    points.append(self._coordinates(current[None,:],scan[None,:])[0])
        return np.concatenate(points)

    def scans(self, paths, currents):
        """Inspect per-plane fit status, query ranges, value and uncertainty."""
        currents, coarse, ranges, statuses = self._ranges(paths, currents)
        result = [{"coarse_coordinates": c, "planes": {}} for c in coarse]
        batches, indices = {}, {}
        for plane in self.domain.planes:
            indices[plane] = [i for i,r in enumerate(ranges[plane]) if len(r)]
            if indices[plane]:
                batches[plane] = self._coordinates(currents[indices[plane]],
                    np.asarray([ranges[plane][i] for i in indices[plane]]))
        # A virtual query, like a real screen observation, returns every required
        # plane. Keep this consistent with the common execution support in MI.
        queries = (np.concatenate([b.reshape(-1,self.domain.dimension+1) for b in batches.values()])
                   if batches else np.empty((0,self.domain.dimension+1)))
        sampled = {p: paths[p](queries) for p in self.domain.planes} if len(queries) else {}
        offset = 0
        for plane in self.domain.planes:
            valid = indices[plane]
            fits = {i: ScanFit(statuses[plane][i]) for i in range(len(currents))}
            if valid:
                coordinates = batches[plane]
                count = len(valid)*FINE_POINTS
                widths = sampled[plane][offset:offset+count].reshape(len(valid),FINE_POINTS)
                offset += count
                low, high = self.domain.k1_bounds
                k1 = low+coordinates[:,:,-1]*(high-low)
                rows = np.asarray(self._transport(k1.ravel(),plane)).reshape(len(valid),FINE_POINTS,2)
                for j,i in enumerate(valid):
                    fits[i] = self._fit_rows(rows[j], widths[j])
            for i in range(len(currents)):
                result[i]["planes"][plane] = {"fit": fits[i], "fine_coordinates":
                    self._coordinates(currents[i:i+1],ranges[plane][i][None,:])[0]}
        return result

    def evaluate(self, paths, currents):
        scans = self.scans(paths,currents)
        values = []
        for scan in scans:
            fits = [scan["planes"][p]["fit"] for p in self.domain.planes]
            if any(f.status != "ok" for f in fits):
                values.append(np.inf)
            else:
                values.append(fits[0].emittance_mm_mrad if len(fits)==1 else
                              np.sqrt(fits[0].emittance_mm_mrad*fits[1].emittance_mm_mrad))
        return np.asarray(values)
