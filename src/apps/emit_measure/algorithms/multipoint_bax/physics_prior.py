"""Frozen linear-optics width mean on a continuous coordinate domain.

Rows map reference (x[m], x'[rad], y[m], y'[rad]) to screen position in m.
Multilinear interpolation of rows preserves nonnegative transported variance;
it approximates the lattice response between the archived grid nodes. No model
callback, device read, truth evaluator or measurement takes place at prediction.
"""
from dataclasses import asdict
import itertools

import numpy as np

from .model import GaussianProcess
from .simulation_prior import FrozenSimulationPrior
from .types import Domain, fingerprint


def load_physics_prior(data):
    """Dispatch archived prior kinds without changing legacy transport artifacts."""
    if data.get('kind') == FrozenSimulationPrior.kind:
        return FrozenSimulationPrior.from_dict(data)
    return FrozenTransportPrior.from_dict(data)


def require_offline_prior(prior, backend):
    """Simulator predictions are authorized for algorithm tests, not real operation."""
    if backend == 'real' and (isinstance(prior, FrozenSimulationPrior)
            or (prior is not None and prior.to_dict()['provenance'].get('usage') == 'algorithm_test_only')):
        raise ValueError('Simulation prior is for offline algorithm tests only; real-machine use is disabled')


class FrozenTransportPrior:
    kind = 'frozen_transport_width_mean_v1'

    def __init__(self, domain, axes, rows, covariance_mks, *, model_id, provenance):
        if not isinstance(domain, Domain) or not 1 <= domain.dimension <= 5:
            raise ValueError('A physical domain with 1–5 tuning currents is required')
        if not isinstance(model_id, str) or not model_id.strip() or not isinstance(provenance, dict) or not provenance:
            raise ValueError('Prior model identity and reference-beam provenance are required')
        self.domain = domain
        self._axes = tuple(np.array(a, dtype=float, copy=True) for a in axes)
        if len(self._axes) != domain.dimension+1 or any(
                a.ndim != 1 or len(a) < 2 or not np.all(np.isfinite(a))
                or a[0] != 0 or a[-1] != 1 or np.any(np.diff(a) <= 0) for a in self._axes):
            raise ValueError('Every normalized coordinate axis must increase from 0 to 1')
        covariance = np.array(covariance_mks, dtype=float, copy=True)
        if (covariance.shape != (4,4) or not np.all(np.isfinite(covariance))
                or not np.allclose(covariance,covariance.T,rtol=1e-12,atol=0)):
            raise ValueError('Reference beam covariance must be a symmetric finite 4×4 SI matrix')
        try:
            np.linalg.cholesky(covariance)
        except np.linalg.LinAlgError as error:
            raise ValueError('Reference beam covariance must be positive definite') from error
        self._covariance = covariance
        shape = tuple(len(a) for a in self._axes)+(4,)
        if set(rows) != set(domain.planes):
            raise ValueError('Transport rows must match all target planes')
        self._rows = {p: np.array(r,dtype=float,copy=True) for p,r in rows.items()}
        if any(r.shape != shape or not np.all(np.isfinite(r))
               or np.any(np.linalg.norm(r,axis=-1)==0) for r in self._rows.values()):
            raise ValueError('Transport row grid has invalid dimensions or zero/nonfinite rows')
        for array in (*self._axes,*self._rows.values(),self._covariance):
            array.setflags(write=False)
        # JSON normalization also rejects unsupported/nonfinite provenance values.
        import json
        description = dict(kind=self.kind,domain=asdict(domain),axes=[a.tolist() for a in self._axes],
            rows={p:r.tolist() for p,r in self._rows.items()},covariance_mks=covariance.tolist(),
            model_id=model_id,provenance=provenance)
        self._json = json.dumps(description,sort_keys=True,allow_nan=False)
        self.fingerprint = fingerprint(description)

    def to_dict(self):
        import json
        return json.loads(self._json)

    @classmethod
    def from_dict(cls, data):
        if data.get('kind') != cls.kind:
            raise ValueError('Unknown physics prior artifact')
        return cls(Domain(**data['domain']),data['axes'],data['rows'],data['covariance_mks'],
                   model_id=data['model_id'],provenance=data['provenance'])

    def plane(self, name):
        if name not in self._rows:
            raise ValueError('Missing physics prior plane')
        return TransportPlaneMean(self,name)

    def _interpolate(self, plane, coordinates, *, derivatives_required=True):
        points = np.atleast_2d(np.asarray(coordinates,dtype=float))
        dimension = len(self._axes)
        if (points.shape[1] != dimension or not np.all(np.isfinite(points))
                or np.any((points < 0) | (points > 1))):
            raise ValueError('Prior coordinates must lie in its normalized domain')
        indices, fractions, widths = [], [], []
        for j,axis in enumerate(self._axes):
            index = np.clip(np.searchsorted(axis,points[:,j],side='right')-1,0,len(axis)-2)
            width = axis[index+1]-axis[index]
            indices.append(index);fractions.append((points[:,j]-axis[index])/width);widths.append(width)
        values = np.zeros((len(points),4))
        derivatives = np.zeros((len(points),dimension,4)) if derivatives_required else None
        for corner in itertools.product((0,1),repeat=dimension):
            factors = np.array([fractions[j] if bit else 1-fractions[j] for j,bit in enumerate(corner)])
            row = self._rows[plane][tuple(indices[j]+bit for j,bit in enumerate(corner))]
            values += np.prod(factors,axis=0)[:,None]*row
            if derivatives is not None:
                for j,bit in enumerate(corner):
                    weight = (1 if bit else -1)*np.prod(np.delete(factors,j,axis=0),axis=0)/widths[j]
                    derivatives[:,j] += weight[:,None]*row
        return values,derivatives


class TransportPlaneMean:
    def __init__(self, prior, plane):
        self.prior,self.plane = prior,plane

    def _evaluate(self, coordinates, *, derivatives_required):
        rows,derivatives = self.prior._interpolate(self.plane,coordinates,derivatives_required=derivatives_required)
        covariance_row = rows@self.prior._covariance
        variance = np.sum(covariance_row*rows,axis=1)
        if not np.all(np.isfinite(variance)) or np.any(variance <= 0):
            raise FloatingPointError('Interpolated physics prior has invalid screen variance')
        width_m = np.sqrt(variance)
        if derivatives is None:
            return width_m*1e3,None
        gradient = 1e3*np.einsum('ni,ndi->nd',covariance_row,derivatives)/width_m[:,None]
        return width_m*1e3,gradient

    def value_gradient(self, coordinates):
        return self._evaluate(coordinates,derivatives_required=True)

    def __call__(self, coordinates):
        return self._evaluate(coordinates,derivatives_required=False)[0]

    def gradient(self, coordinates):
        return self.value_gradient(coordinates)[1]


class PhysicsMeanGaussianProcess(GaussianProcess):
    """Ordinary RBF residual GP around a frozen physical width mean (mm).

    The mean is not a hard transport constraint: residual paths can be invalid
    and retain the same explicit validity checks as the ordinary baseline.
    """
    def __init__(self, x, y, noise, *, prior_mean, **kwargs):
        self.prior_mean = prior_mean
        super().__init__(x,np.asarray(y)-prior_mean(x),noise,**kwargs)

    def predict(self, x, *, full_cov=False):
        mean,covariance = super().predict(x,full_cov=full_cov)
        return mean+self.prior_mean(x),covariance

    def sample_paths(self, count, features, seed):
        return [PhysicsMeanPath(p,self.prior_mean) for p in super().sample_paths(count,features,seed)]


class PhysicsMeanPath:
    def __init__(self, residual, prior_mean):
        self.residual,self.prior_mean = residual,prior_mean

    def __call__(self, x):
        return self.residual(x)+self.prior_mean(x)

    def gradient(self, x):
        return self.residual.gradient(x)+self.prior_mean.gradient(x)
