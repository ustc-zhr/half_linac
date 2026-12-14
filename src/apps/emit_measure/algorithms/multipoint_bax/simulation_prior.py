"""Frozen simulator widths on a continuous domain, with no simulator or I/O dependency."""
from dataclasses import asdict
import itertools
import json
import math

import numpy as np

from .types import Domain, fingerprint


class FrozenSimulationPrior:
    """Multilinear width interpolation in mm; derivatives use normalized coordinates.

    Positive node widths give positive interpolated widths. Gradients are
    piecewise continuous; at an internal knot the right cell is used. The grid
    describes the mean only and does not restrict measurement candidate points.
    """
    kind = 'frozen_simulation_width_mean_v1'

    def __init__(self, domain, axes, widths_mm, *, model_id, provenance, width_definition):
        if not isinstance(domain, Domain) or not 1 <= domain.dimension <= 5:
            raise ValueError('A physical domain with 1–5 tuning currents is required')
        if not isinstance(model_id, str) or not model_id.strip() or not isinstance(provenance, dict) or not provenance:
            raise ValueError('Simulator model identity and provenance are required')
        if (not isinstance(width_definition, dict)
                or set(width_definition) != {'method', 'processing'}
                or width_definition['method'] not in ('Gaussian fit', 'RMS moments')
                or not isinstance(width_definition['processing'], str) or not width_definition['processing'].strip()):
            raise ValueError('Declare the simulated width method and processing definition')
        if len(axes) != domain.dimension + 1 or math.prod(len(a) for a in axes) > 200000:
            raise ValueError('Simulation grid dimensions or node budget exceeded')
        self.domain = domain
        self._axes = tuple(np.array(a, dtype=float, copy=True) for a in axes)
        if any(a.ndim != 1 or len(a) < 2 or not np.isfinite(a).all()
               or a[0] != 0 or a[-1] != 1 or np.any(np.diff(a) <= 0) for a in self._axes):
            raise ValueError('Every normalized coordinate axis must increase from 0 to 1')
        shape = tuple(len(a) for a in self._axes)
        if set(widths_mm) != set(domain.planes):
            raise ValueError('Simulation widths must match all target planes')
        self._widths = {p: np.array(v, dtype=float, copy=True) for p, v in widths_mm.items()}
        if any(v.shape != shape or not np.isfinite(v).all() or np.any(v <= 0) for v in self._widths.values()):
            raise ValueError('Simulation width grids must be finite, positive and complete')
        for array in (*self._axes, *self._widths.values()):
            array.setflags(write=False)
        description = dict(kind=self.kind, domain=asdict(domain), axes=[a.tolist() for a in self._axes],
            widths_mm={p: v.tolist() for p, v in self._widths.items()}, model_id=model_id,
            provenance=provenance, width_definition=width_definition, unit='mm')
        self._json = json.dumps(description, sort_keys=True, allow_nan=False)
        self.fingerprint = fingerprint(description)

    def to_dict(self):
        return json.loads(self._json)

    @classmethod
    def from_dict(cls, data):
        if data.get('kind') != cls.kind or data.get('unit') != 'mm':
            raise ValueError('Unknown simulation prior artifact or width units')
        return cls(Domain(**data['domain']), data['axes'], data['widths_mm'], model_id=data['model_id'],
                   provenance=data['provenance'], width_definition=data['width_definition'])

    def plane(self, name):
        if name not in self._widths:
            raise ValueError('Missing simulation prior plane')
        return SimulationPlaneMean(self, name)


class SimulationPlaneMean:
    def __init__(self, prior, plane):
        self.prior, self.plane = prior, plane

    def value_gradient(self, coordinates):
        points = np.atleast_2d(np.asarray(coordinates, dtype=float))
        axes = self.prior._axes
        if (points.ndim != 2 or points.shape[1] != len(axes) or not np.isfinite(points).all()
                or np.any((points < 0) | (points > 1))):
            raise ValueError('Prior coordinates must lie in its normalized domain')
        indices, fractions, spans = [], [], []
        for j, axis in enumerate(axes):
            index = np.clip(np.searchsorted(axis, points[:, j], side='right') - 1, 0, len(axis) - 2)
            span = axis[index + 1] - axis[index]
            indices.append(index)
            fractions.append((points[:, j] - axis[index]) / span)
            spans.append(span)
        values = np.zeros(len(points))
        gradient = np.zeros(points.shape)
        for corner in itertools.product((0, 1), repeat=len(axes)):
            factors = np.array([fractions[j] if bit else 1 - fractions[j] for j, bit in enumerate(corner)])
            width = self.prior._widths[self.plane][tuple(indices[j] + bit for j, bit in enumerate(corner))]
            values += np.prod(factors, axis=0) * width
            for j, bit in enumerate(corner):
                gradient[:, j] += (1 if bit else -1) * np.prod(np.delete(factors, j, axis=0), axis=0) * width / spans[j]
        if not np.isfinite(values).all() or not np.isfinite(gradient).all():
            raise FloatingPointError('Simulation prior interpolation overflow')
        return values, gradient

    def __call__(self, coordinates):
        return self.value_gradient(coordinates)[0]

    def gradient(self, coordinates):
        return self.value_gradient(coordinates)[1]
