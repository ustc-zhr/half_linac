"""Virtual scans. Transport is used for reconstruction, never as a GP prior."""
from __future__ import annotations

import numpy as np

from half_linac.src.shared.beam_matrix import ELECTRON_REST_ENERGY_MEV, reconstruct_beam_matrix
from .types import fingerprint


class ScanObjective:
    """transport(k1_array, plane) returns rows (r11, r12[m]). Widths are mm.

    A transport_id must describe a frozen lattice/transfer function. Only the
    sampled reconstruction matrices are needed by the current fixed virtual scan.
    """
    def __init__(self, domain, transport, *, transport_id, scan_points=21):
        self.domain = domain
        self.k1 = np.linspace(*domain.k1_bounds, scan_points)
        self.scan_coordinates = np.linspace(0, 1, scan_points)
        self.projections, self.inverses = {}, {}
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
        gamma = 1+domain.energy_mev/ELECTRON_REST_ENERGY_MEV
        self.beta_gamma = float(np.sqrt(gamma**2-1))
        self.fingerprint = fingerprint({"transport_id": transport_id, "k1": self.k1.tolist(),
                                        "projections": {p: a.tolist() for p, a in self.projections.items()}})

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
            value = np.full(len(sizes), np.inf)
            value[valid] = self.beta_gamma*np.sqrt(det[valid])
            results.append(value)
        return results[0] if len(results) == 1 else np.sqrt(results[0]*results[1])

    def evaluate(self, paths, currents):
        coordinates = self.coordinates(currents)
        widths = {p: paths[p](coordinates.reshape(-1, coordinates.shape[-1])).reshape(coordinates.shape[:2])
                  for p in self.domain.planes}
        return self.from_widths(widths)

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
            values.append(result.geometric_emittance_m_rad*1e6*self.beta_gamma)
        return float(values[0] if len(values) == 1 else np.sqrt(np.prod(values)))
