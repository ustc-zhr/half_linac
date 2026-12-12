"""Virtual scans. Transport is used for reconstruction, never as a GP prior."""
from __future__ import annotations

from contextlib import nullcontext

import numpy as np

from half_linac.src.shared.beam_matrix import ELECTRON_REST_ENERGY_MEV, reconstruct_beam_matrix
from .types import fingerprint


class ScanObjective:
    """transport(k1_array, plane) returns rows (r11, r12[m]). Widths are mm.

    A transport_id must describe a frozen lattice/transfer function. Only the
    sampled reconstruction matrices are needed by the current fixed virtual scan.
    """
    backend = "fixed"
    def __init__(self, domain, transport, *, transport_id, scan_points=21, max_relative_emittance_error=None):
        self.domain = domain
        if max_relative_emittance_error is not None and (
                not np.isfinite(max_relative_emittance_error) or max_relative_emittance_error <= 0 or scan_points <= 3):
            raise ValueError("Fit-error screening needs a positive finite limit and more than three scan points")
        self.max_relative_emittance_error = max_relative_emittance_error
        self.k1 = np.linspace(*domain.k1_bounds, scan_points)
        self.scan_coordinates = np.linspace(0, 1, scan_points)
        self.projections, self.inverses = {}, {}
        self.designs, self.fit_covariances = {}, {}
        for plane in domain.planes:
            rows = np.asarray(transport(self.k1, plane), dtype=float)
            if rows.shape != (scan_points, 2) or not np.all(np.isfinite(rows)):
                raise ValueError("Transport must supply finite r11/r12 for every virtual scan point")
            design = np.column_stack((rows[:, 0]**2, 2*rows[:, 0]*rows[:, 1], rows[:, 1]**2))
            scales = np.linalg.norm(design, axis=0)
            if np.any(scales == 0) or np.linalg.cond(design/scales) > 1e12:
                raise ValueError("Virtual scan cannot reconstruct three beam moments")
            self.projections[plane] = rows
            self.inverses[plane] = np.linalg.pinv(design/scales)/scales[:, None]
            self.designs[plane] = design
            self.fit_covariances[plane] = self.inverses[plane]@self.inverses[plane].T
        gamma = 1+domain.energy_mev/ELECTRON_REST_ENERGY_MEV
        self.beta_gamma = float(np.sqrt(gamma**2-1))
        description = {"transport_id": transport_id, "k1": self.k1.tolist(),
                       "projections": {p: a.tolist() for p, a in self.projections.items()}}
        if max_relative_emittance_error is not None:
            description['max_relative_emittance_error'] = max_relative_emittance_error
        self.fingerprint = fingerprint(description)

    def relative_fit_error(self, plane, sizes, moments):
        """Residual-based least-squares error, matching the shared unweighted solver.

        This is a reconstruction quality estimate, not a calibrated posterior
        interval: latent GP scan errors are correlated and can be non-parabolic.
        """
        sizes, moments = np.atleast_2d(sizes), np.atleast_2d(moments)
        if len(self.k1) <= 3:
            return np.full(len(sizes),np.inf)
        residual = sizes**2-moments@self.designs[plane].T
        residual_variance = np.sum(residual**2,axis=1)/(len(self.k1)-3)
        a,b,c = moments.T
        determinant = a*c-b*b
        gradient = np.column_stack((c,-2*b,a))
        numerator = residual_variance*np.einsum('ni,ij,nj->n',gradient,self.fit_covariances[plane],gradient)
        result = np.full(len(sizes),np.inf)
        valid = determinant > 0
        result[valid] = np.sqrt(np.maximum(numerator[valid],0.))/(2*determinant[valid])
        return result

    def coordinates(self, currents):
        currents = np.atleast_2d(currents)
        return np.concatenate((np.repeat(currents[:, None, :], len(self.k1), axis=1),
                               np.broadcast_to(self.scan_coordinates[None, :, None], (len(currents), len(self.k1), 1))), axis=2)

    def from_widths(self, widths):
        """Vectorized unweighted least squares, algebraically matching the shared solver.

        Invalid samples stay infinite; in particular negative widths are not squared
        into plausible measurements and negative determinants are not clipped.
        """
        results = []
        for plane in self.domain.planes:
            sizes = np.atleast_2d(widths[plane])
            moments = sizes**2@self.inverses[plane].T
            a, b, c = moments.T
            det = a*c-b*b
            valid = np.all(np.isfinite(sizes) & (sizes > 0), axis=1) & (a > 0) & (c > 0) & (det > 0)
            if self.max_relative_emittance_error is not None:
                valid &= self.relative_fit_error(plane,sizes,moments) <= self.max_relative_emittance_error
            value = np.full(len(sizes), np.inf)
            value[valid] = self.beta_gamma*np.sqrt(det[valid])
            results.append(value)
        return results[0] if len(results) == 1 else np.sqrt(results[0]*results[1])

    def evaluate(self, paths, currents):
        coordinates = self.coordinates(currents)
        widths = {p: paths[p](coordinates.reshape(-1, coordinates.shape[-1])).reshape(coordinates.shape[:2])
                  for p in self.domain.planes}
        return self.from_widths(widths)

    def execution_coordinates(self, paths, currents):
        """All virtual queries used to evaluate these current settings."""
        return self.coordinates(currents).reshape(-1, self.domain.dimension+1)

    def execution_session(self, paths):
        """Scope optional trace reuse to a single immutable posterior function."""
        return nullcontext()

    def value_gradient(self, paths, current):
        coordinates = self.coordinates(current)[0]
        values, gradients = [], []
        for plane in self.domain.planes:
            widths = paths[plane](coordinates)
            if np.any(widths <= 0) or not np.all(np.isfinite(widths)):
                return np.inf, np.zeros(self.domain.dimension)
            a, b, c = self.inverses[plane]@widths**2
            determinant = a*c-b*b
            if a <= 0 or c <= 0 or determinant <= 0:
                return np.inf, np.zeros(self.domain.dimension)
            if self.max_relative_emittance_error is not None:
                relative_error = self.relative_fit_error(plane,widths,np.array([a,b,c]))[0]
                if not np.isfinite(relative_error) or relative_error > self.max_relative_emittance_error:
                    return np.inf, np.zeros(self.domain.dimension)
            moment_gradient = self.inverses[plane]@(2*widths[:, None]*paths[plane].gradient(coordinates)[:, :-1])
            derivative = np.array([c,-2*b,a])@moment_gradient
            values.append(self.beta_gamma*np.sqrt(determinant))
            gradients.append(self.beta_gamma/(2*np.sqrt(determinant))*derivative)
        if len(values) == 1:
            return values[0], gradients[0]
        value = np.sqrt(values[0]*values[1])
        return value, .5*value*(gradients[0]/values[0]+gradients[1]/values[1])

    def reconstruct(self, widths):
        """Independent shared-solver result for actual scans and validation."""
        values = []
        for plane in self.domain.planes:
            result = reconstruct_beam_matrix(self.projections[plane], np.asarray(widths[plane])*1e-3)
            if not result.valid:
                return None
            if self.max_relative_emittance_error is not None:
                uncertainty = result.geometric_emittance_standard_deviation_m_rad
                if (uncertainty is None or not np.isfinite(uncertainty)
                        or uncertainty/result.geometric_emittance_m_rad > self.max_relative_emittance_error):
                    return None
            values.append(result.geometric_emittance_m_rad*1e6*self.beta_gamma)
        return float(values[0] if len(values) == 1 else np.sqrt(np.prod(values)))


def make_scan_objective(domain, transport, *, transport_id, config):
    """Build a checkpoint-compatible virtual objective with common validation scans."""
    cls = ScanObjective
    if config.scan_backend == "adaptive_pyemittance":
        from .adaptive_scan import AdaptiveScanObjective
        cls = AdaptiveScanObjective
    elif config.scan_backend == "adaptive_controlled":
        from .scan_control import ControlledScanObjective
        cls = ControlledScanObjective
    return cls(domain, transport, transport_id=transport_id, scan_points=config.virtual_scan_points,
               max_relative_emittance_error=config.max_relative_emittance_error)
