"""Offline reference-beam fitting and validation of exported transport grids.

The exporter owns the actual injector/field model. This module does not infer
transport from peak-field calibration, query a device, or fit future optimization
or verification data. All coordinates are (x[m], x'[rad], y[m], y'[rad]).
"""
from dataclasses import asdict, dataclass
import itertools

import numpy as np

from .algorithms.multipoint_bax import Domain, FrozenTransportPrior
from .algorithms.multipoint_bax.types import fingerprint
from .multipoint_conditions import SCHEMA as CONDITIONS_SCHEMA, validate_conditions

EXPORT_SCHEMA = 'half_multipoint_transport_export_v1'
UNITS = dict(reference_coordinates=['x_m', 'xp_rad', 'y_m', 'yp_rad'],
             current='A', k1='1/m^2', screen_width='mm')


@dataclass(frozen=True)
class PriorBuildLimits:
    max_grid_nodes: int = 200000
    max_validation_points: int = 200000
    minimum_validation_points: int = 16
    max_relative_width_error: float = .005
    max_relative_row_error: float = .01
    max_fit_condition: float = 1e8
    max_reduced_chi_squared: float = 5.

    def __post_init__(self):
        for name in ('max_grid_nodes', 'max_validation_points', 'minimum_validation_points'):
            if type(getattr(self, name)) is not int or getattr(self, name) < 1:
                raise ValueError(f'Invalid {name}')
        for name in ('max_relative_width_error', 'max_relative_row_error',
                     'max_fit_condition', 'max_reduced_chi_squared'):
            if not np.isfinite(getattr(self, name)) or getattr(self, name) <= 0:
                raise ValueError(f'Invalid {name}')


def _covariance(value):
    covariance = np.asarray(value, dtype=float)
    if (covariance.shape != (4, 4) or not np.all(np.isfinite(covariance))
            or not np.allclose(covariance, covariance.T, rtol=1e-12, atol=0)):
        raise ValueError('Reference covariance must be a finite symmetric 4x4 SI matrix')
    try:
        np.linalg.cholesky(covariance)
    except np.linalg.LinAlgError as error:
        raise ValueError('Reference covariance is not positive definite; no clipping is applied') from error
    return covariance


def fit_reference_covariance(measurements, *, structure='full', limits=None):
    """Weighted linear fit of independent width-squared measurements.

    Rows must come from the same reference plane as the exported model. Width
    SEM is propagated as 2*sigma*SEM (a first-order, small-noise approximation).
    A block-diagonal fit is an explicit zero-coupling assumption, never an
    automatic repair for an unidentifiable full fit. Nonphysical fits are rejected.
    """
    limits = limits or PriorBuildLimits()
    if structure not in ('full', 'block_diagonal'):
        raise ValueError('Covariance structure must be full or block_diagonal')
    pairs = [(i, j) for i in range(4) for j in range(i, 4)
             if structure == 'full' or i//2 == j//2]
    if len(measurements) < len(pairs)+3:
        raise ValueError('At least three fit degrees of freedom are required')
    ids, design, values, errors = set(), [], [], []
    for measurement in measurements:
        identifier = measurement.get('measurement_id')
        if not isinstance(identifier, str) or not identifier or identifier in ids:
            raise ValueError('Reference measurements need unique nonempty identifiers')
        ids.add(identifier)
        row = np.asarray(measurement['row'], dtype=float)
        width, error = float(measurement['width_mm']), float(measurement['error_mm'])
        if row.shape != (4,) or not np.all(np.isfinite(row)) or not np.any(row):
            raise ValueError('Every reference measurement needs a finite nonzero four-coordinate row')
        if not np.isfinite(width+error) or width <= 0 or error <= 0:
            raise ValueError('Reference widths and standard errors must be finite and positive')
        design.append([row[i]*row[j]*(1 if i == j else 2) for i, j in pairs])
        values.append(width**2*1e-6)
        errors.append(2*width*error*1e-6)
    matrix = np.asarray(design)/np.asarray(errors)[:, None]
    target = np.asarray(values)/errors
    scales = np.linalg.norm(matrix, axis=0)
    if np.any(scales == 0):
        raise ValueError('Reference measurements cannot identify all requested beam moments')
    scaled = matrix/scales
    solution, _, rank, singular = np.linalg.lstsq(scaled, target, rcond=None)
    condition = float(singular[0]/singular[-1]) if singular[-1] > 0 else float('inf')
    if rank != len(pairs) or condition > limits.max_fit_condition:
        raise ValueError('Reference measurements are rank deficient or ill-conditioned for the requested covariance')
    moments = solution/scales
    covariance = np.zeros((4, 4))
    for value, (i, j) in zip(moments, pairs):
        covariance[i, j] = covariance[j, i] = value
    covariance = _covariance(covariance)
    residuals = matrix@moments-target
    dof = len(measurements)-len(pairs)
    chi_squared = float(residuals@residuals)
    if chi_squared/dof > limits.max_reduced_chi_squared:
        raise ValueError('Reference fit is inconsistent with the supplied measurement errors/model')
    # Known observation SEM; this is not inflated/deflated by residual chi square.
    inverse = np.linalg.pinv(scaled)
    parameter_covariance = (inverse@inverse.T)/scales[:, None]/scales[None, :]
    return covariance, dict(method='weighted_linear_width_squared', structure=structure,
        parameter_order=[list(p) for p in pairs], parameters_mks=moments.tolist(),
        parameter_standard_errors_mks=np.sqrt(np.diag(parameter_covariance)).tolist(),
        parameter_covariance_mks=parameter_covariance.tolist(), rank=int(rank), scaled_condition=condition,
        measurement_count=len(measurements), degrees_of_freedom=dof, reduced_chi_squared=chi_squared/dof,
        max_absolute_standardized_residual=float(np.max(np.abs(residuals))),
        dataset_fingerprint=fingerprint(measurements), measurement_ids=sorted(ids),
        assumptions=['first-order propagation of width SEM to variance error',
                     'independent measurement errors; exact supplied transport rows'] +
                    (['zero inter-plane covariance imposed explicitly'] if structure == 'block_diagonal' else []))


def validate_interpolation(prior, validation, *, limits=None):
    """Check held-out exported model rows in every grid cell, including coverage.

    This measures interpolation error against the exporter, not error of the
    underlying physics model against the real machine. No covariance refitting.
    """
    limits = limits or PriorBuildLimits()
    if not limits.minimum_validation_points <= len(validation) <= limits.max_validation_points:
        raise ValueError('Insufficient or excessive independent validation points')
    description = prior.to_dict()
    axes = [np.asarray(a) for a in description['axes']]
    points, rows = [], {p: [] for p in prior.domain.planes}
    cells, seen = set(), set()
    for sample in validation:
        point = prior.domain.normalize(sample['current_a'], sample['k1'])
        key = tuple(point)
        if key in seen:
            raise ValueError('Duplicate interpolation validation coordinates')
        seen.add(key)
        if all(np.any(np.isclose(a, x, atol=1e-12, rtol=0)) for a, x in zip(axes, point)):
            raise ValueError('Interpolation validation must use held-out points, not grid nodes')
        cells.add(tuple(int(np.clip(np.searchsorted(a, x, side='right')-1, 0, len(a)-2))
                        for a, x in zip(axes, point)))
        if set(sample['rows']) != set(rows):
            raise ValueError('Validation rows do not match target planes')
        for plane in rows:
            row = np.asarray(sample['rows'][plane], dtype=float)
            if row.shape != (4,) or not np.all(np.isfinite(row)) or not np.any(row):
                raise ValueError('Invalid independent transport row')
            rows[plane].append(row)
        points.append(point)
    points = np.asarray(points)
    if np.any(np.min(points, axis=0) > .25) or np.any(np.max(points, axis=0) < .75):
        raise ValueError('Validation must cover the lower and upper quarters of every coordinate')
    expected_cells = int(np.prod([len(a)-1 for a in axes]))
    if len(cells) != expected_cells:
        raise ValueError(f'Validation must cover every interpolation cell ({len(cells)}/{expected_cells})')
    covariance = _covariance(description['covariance_mks'])
    factor = np.linalg.cholesky(covariance)
    report = dict(points=len(points), covered_cells=len(cells), limits=asdict(limits), planes={},
                  validation_fingerprint=fingerprint(validation), scope='interpolation against supplied model, not machine validation')
    for plane in rows:
        actual = np.asarray(rows[plane])
        predicted, _ = prior._interpolate(plane, points)
        actual_width = np.linalg.norm(actual@factor, axis=1)
        predicted_width = np.linalg.norm(predicted@factor, axis=1)
        width_error = np.abs(predicted_width/actual_width-1)
        # Covariance-weighted row norm is dimensionless despite mixed m/rad rows.
        row_error = np.linalg.norm((predicted-actual)@factor, axis=1)/actual_width
        worst = int(np.argmax(width_error))
        report['planes'][plane] = dict(max_relative_width_error=float(np.max(width_error)),
            rms_relative_width_error=float(np.sqrt(np.mean(width_error**2))),
            max_relative_row_error=float(np.max(row_error)), worst_width_point=validation[worst])
        if np.max(width_error) > limits.max_relative_width_error or np.max(row_error) > limits.max_relative_row_error:
            raise ValueError(f'{plane}: transport grid interpolation exceeds tolerance '
                f'(width={np.max(width_error):.5g}, row={np.max(row_error):.5g}); refine/export the model grid')
    return report


def build_prior_from_export(export, *, limits=None):
    """Build a loadable FrozenTransportPrior plus its self-contained audit report."""
    limits = limits or PriorBuildLimits()
    if export.get('schema') != EXPORT_SCHEMA or export.get('units') != UNITS:
        raise ValueError('Unsupported transport export schema or units/conventions')
    domain = Domain(**export['domain'])
    identity = export['identity']
    for name in ('machine_id', 'quad', 'screen', 'reference_point', 'model_id', 'source'):
        if not isinstance(identity.get(name), str) or not identity[name].strip():
            raise ValueError(f'Transport identity requires {name}')
    variables = identity.get('variables')
    if (not isinstance(variables, list) or len(variables) != domain.dimension
            or any(not isinstance(v, str) or not v for v in variables) or len(set(variables)) != len(variables)):
        raise ValueError('Transport identity requires distinct ordered tuning variable names')
    axes = export['axes_normalized']
    if len(axes) != domain.dimension+1 or np.prod([len(a) for a in axes]) > limits.max_grid_nodes:
        raise ValueError('Transport grid dimensions or node budget exceeded')
    reference = export['reference_beam']
    if (reference.get('reference_point') != identity['reference_point']
            or reference.get('purpose') != 'pre_optimization_calibration'
            or not isinstance(reference.get('source'), str) or not reference['source'].strip()):
        raise ValueError('Declare an independent pre-optimization reference source at the model reference point')
    if ('covariance_mks' in reference) == ('measurements' in reference):
        raise ValueError('Supply either reference covariance or independent calibration measurements')
    if 'measurements' in reference:
        covariance, fit_report = fit_reference_covariance(reference['measurements'],
            structure=reference.get('structure', 'full'), limits=limits)
    else:
        covariance = _covariance(reference['covariance_mks'])
        fit_report = dict(method='supplied_reference_covariance', source=reference['source'])
    provenance = dict(identity, reference_source=reference['source'], reference_fit=fit_report,
                      export_fingerprint=fingerprint(export), builder=EXPORT_SCHEMA)
    if 'operating_conditions' in export:
        provenance['operating_conditions'] = validate_conditions(export['operating_conditions'])
    prior = FrozenTransportPrior(domain, axes, export['rows'], covariance,
                                 model_id=identity['model_id'], provenance=provenance)
    interpolation = validate_interpolation(prior, export['validation'], limits=limits)
    provenance['interpolation_validation'] = interpolation
    prior = FrozenTransportPrior(domain, axes, export['rows'], covariance,
                                 model_id=identity['model_id'], provenance=provenance)
    report = dict(schema='half_multipoint_prior_build_report_v1', export_fingerprint=fingerprint(export),
        prior_fingerprint=prior.fingerprint, domain=asdict(domain), identity=identity,
        operating_conditions=provenance.get('operating_conditions'),
        reference_fit=fit_report, interpolation_validation=interpolation,
        limitations=['Transport model fidelity is not established by interpolation checks.',
                     'Reference and model uncertainty are not marginalized by the mean-prior GP.',
                     'Calibration data are a separate experimental cost; include them in comparative accounting.'])
    return prior, report


def synthetic_export():
    """Runnable format example; explicitly not a HALF transport model."""
    domain = Domain((0.,), (1.,), (-1., 1.), 50., 'xy')
    axes = [np.linspace(0, 1, 17), np.linspace(0, 1, 3)]
    covariance = np.diag([2e-8, 3e-8, 8e-8, 12e-8])
    def rows(u, z):
        c, s = np.cos(np.pi*u), np.sin(np.pi*u)
        k = -1+2*z
        return dict(x=[(1-k)*c, c, (1-k)*s, s], y=[-(1+k)*s, -s, (1+k)*c, c])
    grid = {p: [[rows(u, z)[p] for z in axes[1]] for u in axes[0]] for p in domain.planes}
    validation = [dict(current_a=[u], k1=-1+2*z, rows=rows(u, z))
                  for u, z in itertools.product((axes[0][:-1]+axes[0][1:])/2, (.25, .75))]
    return dict(schema=EXPORT_SCHEMA, units=UNITS, domain=asdict(domain),
        operating_conditions=dict(schema=CONDITIONS_SCHEMA, source='Analytic example has no additional machine channels', checks=[]),
        identity=dict(machine_id='synthetic_example', variables=['SOL_EXAMPLE'], quad='QUAD_EXAMPLE',
                      screen='SCREEN_EXAMPLE', reference_point='synthetic entrance',
                      model_id='synthetic-rotation-thin-lens-v1', source='declared analytic example; no machine data'),
        axes_normalized=[a.tolist() for a in axes], rows=grid, validation=validation,
        reference_beam=dict(reference_point='synthetic entrance', purpose='pre_optimization_calibration',
                            source='declared synthetic covariance', covariance_mks=covariance.tolist()))
