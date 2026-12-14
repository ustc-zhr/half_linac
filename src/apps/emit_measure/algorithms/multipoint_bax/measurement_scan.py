"""Replayable two-stage measurement plans, without devices, Qt or GP updates.

The caller journals an intent before executing each request and records every
attempt. A failure is terminal for this scan; a new scan is an explicit new cost.
Equal coordinates are separate measurements, including across fine-scan planes.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass
import copy
import math

import numpy as np

from .adaptive_scan import COARSE_POINTS, FINE_POINTS, ScanFit, adapted_range
from .types import fingerprint


@dataclass(frozen=True)
class ScanRequest:
    index: int
    stage: str
    plane: str | None
    coordinate: tuple[float, ...]
    current: tuple[float, ...]
    k1: float


class AdaptiveMeasurementScan:
    """Ask/tell measurement counterpart of ``AdaptiveScanObjective.scans``.

    Both use ten shared coarse points, ten fine points per valid plane, the
    same range adaptation and the same weighted fit/uncertainty convention.
    Supplied width errors do not override that convention. Measurement metadata
    and charge windows belong in the caller's journal, keyed by request index.
    This class alone does not provide crash-safe device transactions.
    """
    schema = 'adaptive_measurement_scan_v1'

    def __init__(self, objective, current):
        if objective.backend != 'adaptive_pyemittance':
            raise ValueError('Measurement scan requires the two-stage adaptive objective')
        current = np.asarray(current, dtype=float)
        if (current.shape != (objective.domain.dimension,) or not np.isfinite(current).all()
                or np.any((current < 0) | (current > 1))):
            raise ValueError('Expected one normalized control vector inside the domain')
        self.objective = objective
        self.current = tuple(map(float, current))
        self._records = []
        self.fingerprint = fingerprint(dict(schema=self.schema, objective=objective.fingerprint,
            domain=asdict(objective.domain),
            current=self.current, repeated_coordinates='new_measurements'))

    @property
    def maximum_attempts(self):
        return COARSE_POINTS+FINE_POINTS*len(self.objective.domain.planes)

    @property
    def attempts(self):
        return len(self._records)

    @property
    def records(self):
        return copy.deepcopy(self._records)

    def _ranges(self):
        coarse = np.linspace(0., 1., COARSE_POINTS)
        return {p: adapted_range(coarse, [r['widths_mm'][p] for r in self._records[:COARSE_POINTS]])
                for p in self.objective.domain.planes}

    def _plan(self):
        points = [('coarse', None, float(k)) for k in np.linspace(0., 1., COARSE_POINTS)]
        if len(self._records) >= COARSE_POINTS:
            for plane, (coordinates, _) in self._ranges().items():
                points.extend(('fine', plane, float(k)) for k in coordinates)
        return points

    def next_request(self):
        """Return the same request until recorded; asking is not a measurement."""
        if any(r['error'] is not None for r in self._records):
            return None
        plan = self._plan()
        if len(self._records) == len(plan):
            return None
        stage, plane, coordinate = plan[len(self._records)]
        normalized = (*self.current, coordinate)
        current, k1 = self.objective.domain.physical(normalized)
        return ScanRequest(len(self._records), stage, plane, normalized, current, k1)

    def observe(self, request, widths_mm=None, *, error=None):
        """Record one executed request, including an unusable or failed attempt.

        Invalid widths consume the attempt and terminate the scan. A stale or
        forged request is a caller error and cannot change this record stream.
        """
        expected = self.next_request()
        if expected is None or request != expected:
            raise ValueError('Observation does not match the pending scan request')
        if error is not None and (not isinstance(error, str) or not error.strip()):
            raise ValueError('A measurement failure needs a nonempty error message')
        accepted = None
        if error is None:
            try:
                accepted = {p: float(widths_mm[p]) for p in self.objective.domain.planes}
                if any(not math.isfinite(v) or v <= 0 for v in accepted.values()):
                    raise ValueError('Invalid width')
            except (TypeError, KeyError, ValueError, OverflowError):
                accepted, error = None, 'invalid_widths'
        self._records.append(dict(request=asdict(request), widths_mm=accepted, error=error))

    def fits(self):
        """Return final per-plane fits, or no fits while pending/failed."""
        if self.next_request() is not None or any(r['error'] is not None for r in self._records):
            return {}
        fits = {}
        for plane, (_, status) in self._ranges().items():
            if status != 'ok':
                fits[plane] = ScanFit(status)
                continue
            rows = [r for r in self._records if r['request']['plane'] == plane]
            fits[plane] = self.objective.fit_plane(plane, [r['request']['k1'] for r in rows],
                                                 [r['widths_mm'][plane] for r in rows])
        return fits

    def summary(self):
        fits = self.fits()
        failed = any(r['error'] is not None for r in self._records)
        status = ('measurement_failed' if failed else 'pending' if not fits else
                  'complete' if all(f.status == 'ok' for f in fits.values()) else 'fit_failed')
        values = [f.emittance_mm_mrad for f in fits.values()]
        value = (values[0] if len(values) == 1 else float(np.sqrt(np.prod(values)))) if status == 'complete' else None
        return dict(status=status, attempts=self.attempts, maximum_attempts=self.maximum_attempts,
                    emittance_mm_mrad=value, planes={p: dict(status=f.status,
                        emittance_mm_mrad=f.emittance_mm_mrad if math.isfinite(f.emittance_mm_mrad) else None,
                        relative_error=f.relative_error if math.isfinite(f.relative_error) else None)
                        for p, f in fits.items()})

    def to_checkpoint(self):
        return dict(schema=self.schema, objective_fingerprint=self.objective.fingerprint,
                    current=list(self.current), fingerprint=self.fingerprint, records=self.records)

    @classmethod
    def from_checkpoint(cls, objective, payload):
        if (not isinstance(payload, dict) or set(payload) != {'schema', 'objective_fingerprint', 'current', 'fingerprint', 'records'}
                or payload['schema'] != cls.schema or payload['objective_fingerprint'] != objective.fingerprint):
            raise ValueError('Measurement scan checkpoint differs from the frozen protocol')
        scan = cls(objective, payload['current'])
        if payload['fingerprint'] != scan.fingerprint or not isinstance(payload['records'], list):
            raise ValueError('Invalid measurement scan checkpoint')
        for record in payload['records']:
            request = scan.next_request()
            if (request is None or not isinstance(record, dict) or set(record) != {'request', 'widths_mm', 'error'}
                    or fingerprint(record['request']) != fingerprint(asdict(request))):
                raise ValueError('Archived measurement does not follow the scan plan')
            scan.observe(request, record['widths_mm'], error=record['error'])
            if fingerprint(scan._records[-1]) != fingerprint(record):
                raise ValueError('Archived measurement has malformed widths or failure state')
        return scan
