"""Read-only model contract for offline emittance comparisons.

Callbacks evaluate an already frozen test model. They must not start tracking,
collect measurements, or access machine I/O. Constructing this object does not
validate a simulator or certify a prior; those checks belong to its data loader.
"""
from dataclasses import dataclass, field
import json
import math
from typing import Callable

import numpy as np


@dataclass(frozen=True)
class OfflineBenchmarkModel:
    domain: object
    widths: Callable
    charges: Callable
    transport: Callable
    transport_id: str
    initial_current: tuple
    noise_std_mm: float
    charge_limits: dict
    provenance: dict
    prior_factory: Callable | None = None
    # Optional analytically justified global-optimum candidates. Leave unset
    # for an actual model whose optimum is unknown; no regret is then reported.
    optimum_candidates: tuple | None = None
    native_emittance: Callable | None = None
    source_costs: dict = field(default_factory=dict)

    def __post_init__(self):
        if (not self.transport_id.strip() or not math.isfinite(self.noise_std_mm)
                or self.noise_std_mm <= 0):
            raise ValueError('Declare transport identity and positive width noise')
        self.domain.normalize(self.initial_current, self.domain.k1_bounds[0])
        if (set(self.charge_limits)-{'ict1','ict2'}
                or ('ict2' in self.charge_limits and 'ict1' not in self.charge_limits)):
            raise ValueError('Use ICT1 with optional ICT2')
        if self.provenance.get('usage') != 'algorithm_test_only' or not self.provenance.get('model_id'):
            raise ValueError('An explicitly identified offline algorithm-test model is required')
        json.dumps(self.metadata(),allow_nan=False)
        if self.optimum_candidates is not None:
            if not self.optimum_candidates:
                raise ValueError('Optimum candidates must be nonempty or unspecified')
            for current in self.optimum_candidates:
                self.domain.normalize(current,self.domain.k1_bounds[0])

    def metadata(self):
        # A detached JSON snapshot is archived before any optimization queries.
        return json.loads(json.dumps(dict(provenance=self.provenance,source_costs=self.source_costs,
            reference_optimum_known=self.optimum_candidates is not None),allow_nan=False))

    def width_values(self,current,k1,planes):
        points=np.atleast_1d(np.asarray(k1,dtype=float))
        if points.ndim != 1 or not len(points):
            raise ValueError('Expected a nonempty K1 vector')
        for value in points:
            self.domain.normalize(current,value)
        result=self.widths(tuple(current),points,planes)
        if set(result)!=set(planes):
            raise ValueError('Model output must contain exactly the requested planes')
        result={p:np.asarray(v,dtype=float) for p,v in result.items()}
        if any(v.shape!=points.shape for v in result.values()):
            raise ValueError('Model widths must match the requested K1 vector')
        # Invalid width observations are returned to the benchmark and billed.
        return result

    def charge_values(self,current,channels):
        if not channels:
            return {}
        self.domain.normalize(current,self.domain.k1_bounds[0])
        result=self.charges(tuple(current))
        if any(ch not in result or not np.isfinite(result[ch]) or result[ch]<0 for ch in channels):
            raise ValueError('Model must supply finite nonnegative requested charges in nC')
        return {ch:float(result[ch]) for ch in channels}
