"""Validate frozen simulator width exports without starting an engine or reading PVs."""
from dataclasses import asdict
import math

import numpy as np

from .algorithms.multipoint_bax import Domain, FrozenSimulationPrior
from .algorithms.multipoint_bax.types import fingerprint
from .multipoint_conditions import validate_conditions
from .multipoint_prior_builder import PriorBuildLimits


EXPORT_SCHEMA = 'half_multipoint_simulation_export_v1'
UNITS = dict(current='A', k1='1/m^2', screen_width='mm')


def build_simulation_prior_from_export(export, *, limits=None):
    """Freeze widths only after independent model evaluations pass cell checks.

    This checks approximation to the supplied simulation, not physical accuracy,
    statistical independence of simulation errors, or agreement with real images.
    """
    limits = limits or PriorBuildLimits()
    if export.get('schema') != EXPORT_SCHEMA or export.get('units') != UNITS:
        raise ValueError('Unsupported simulation export schema or units')
    domain = Domain(**export['domain'])
    identity = export['identity']
    for name in ('machine_id', 'quad', 'screen', 'model_id', 'source'):
        if not isinstance(identity.get(name), str) or not identity[name].strip():
            raise ValueError(f'Simulation identity requires {name}')
    variables = identity.get('variables')
    if (not isinstance(variables, list) or len(variables) != domain.dimension
            or any(not isinstance(v, str) or not v.strip() for v in variables) or len(set(variables)) != len(variables)):
        raise ValueError('Simulation requires distinct ordered tuning variable names')
    simulation = export.get('simulation', {})
    if (simulation.get('purpose') != 'pre_optimization_simulation'
            or not isinstance(simulation.get('source'), str) or not simulation['source'].strip()):
        raise ValueError('Declare an independent pre-optimization simulation source')
    axes = export['axes_normalized']
    if len(axes) != domain.dimension + 1 or math.prod(len(a) for a in axes) > limits.max_grid_nodes:
        raise ValueError('Simulation grid dimensions or node budget exceeded')
    provenance = dict(identity, simulation=simulation, builder=EXPORT_SCHEMA, export_fingerprint=fingerprint(export),
                      usage='algorithm_test_only')
    if 'measurement' in export:
        provenance['measurement'] = export['measurement']
    if 'operating_conditions' in export:
        provenance['operating_conditions'] = validate_conditions(export['operating_conditions'])

    def freeze():
        return FrozenSimulationPrior(domain, axes, export['widths_mm'], model_id=identity['model_id'],
                                     provenance=provenance, width_definition=export['width_definition'])

    prior = freeze()
    validation = export['validation']
    if not limits.minimum_validation_points <= len(validation) <= limits.max_validation_points:
        raise ValueError('Insufficient or excessive independent validation points')
    arrays = [np.asarray(a) for a in axes]
    points, cells, seen = [], set(), set()
    actual = {p: [] for p in domain.planes}
    for sample in validation:
        point = domain.normalize(sample['current_a'], sample['k1'])
        if tuple(point) in seen:
            raise ValueError('Duplicate interpolation validation coordinates')
        seen.add(tuple(point))
        if all(np.any(np.isclose(a, x, rtol=0, atol=1e-12)) for a, x in zip(arrays, point)):
            raise ValueError('Validation must use held-out points, not grid nodes')
        cells.add(tuple(int(np.clip(np.searchsorted(a, x, side='right') - 1, 0, len(a) - 2))
                        for a, x in zip(arrays, point)))
        if set(sample['widths_mm']) != set(domain.planes):
            raise ValueError('Validation widths must match target planes')
        for plane in actual:
            width = sample['widths_mm'][plane]
            if isinstance(width, bool) or not isinstance(width, (int, float)) or not np.isfinite(width) or width <= 0:
                raise ValueError('Validation widths must be finite positive scalars in mm')
            actual[plane].append(width)
        points.append(point)
    points = np.asarray(points)
    if np.any(np.min(points, axis=0) > .25) or np.any(np.max(points, axis=0) < .75):
        raise ValueError('Validation must cover the lower and upper quarters of every coordinate')
    if len(cells) != math.prod(len(a) - 1 for a in arrays):
        raise ValueError('Validation must cover every interpolation cell')
    report = dict(points=len(points), covered_cells=len(cells), planes={},
                  max_relative_width_error=limits.max_relative_width_error,
                  validation_fingerprint=fingerprint(validation), scope='interpolation against supplied simulation, not machine validation')
    for plane in actual:
        errors = np.abs(prior.plane(plane)(points) / np.asarray(actual[plane]) - 1)
        report['planes'][plane] = dict(max_relative_width_error=float(errors.max()),
            rms_relative_width_error=float(np.sqrt(np.mean(errors**2))), worst_width_point=validation[int(errors.argmax())])
        if errors.max() > limits.max_relative_width_error:
            raise ValueError(f'{plane}: simulation width interpolation exceeds tolerance; refine/export the model grid')
    provenance['interpolation_validation'] = report
    prior = freeze()
    return prior, dict(schema='half_multipoint_simulation_prior_build_report_v1',
        usage='algorithm_test_only',
        prior_fingerprint=prior.fingerprint, export_fingerprint=fingerprint(export), domain=asdict(domain),
        identity=identity, interpolation_validation=report, limits=asdict(limits),
        limitations=['Finite validation points do not prove a global interpolation error bound.',
                     'Simulation fidelity and image-processing agreement require independent validation.',
                     'Model and interpolation uncertainty are not marginalized by the residual GP.',
                     'Simulation and calibration costs must be reported separately from optimization queries.'])
