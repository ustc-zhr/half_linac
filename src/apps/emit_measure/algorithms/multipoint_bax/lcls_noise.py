"""Repeated synthetic width measurements; never a machine calibration artifact.

The estimator sees only repeated measured widths. The simulated measurement
source knows its noise law, but does not pass its latent widths to the estimator.
"""
from __future__ import annotations

import math
import numpy as np
from scipy.stats import qmc

from .types import fingerprint, seed_for

SCHEMA = 'half_lcls_repeat_noise_v1'


def draw_width_noise(rng, widths, relative_noise, absolute_noise_mm=0.):
    """Independent Gaussian terms combined in quadrature; preserve old draws."""
    normal = rng.normal(size=np.shape(widths))
    if absolute_noise_mm == 0:
        # Preserve the original arithmetic order for archived relative-noise runs.
        return normal*relative_noise*np.abs(widths)
    if relative_noise == 0:
        return normal*absolute_noise_mm
    return normal*np.hypot(relative_noise*np.abs(widths), absolute_noise_mm)


def estimate_noise(groups):
    """Largest group/plane sample SD; not SEM and not a confidence bound."""
    if not groups:
        raise ValueError('Repeated width groups are required')
    seen, coordinates, reports = set(), set(), []
    for group in groups:
        point = np.asarray(group['coordinate'], float)
        if point.shape != (4,) or not np.isfinite(point).all() or np.any((point < 0) | (point > 1)):
            raise ValueError('Calibration coordinates must be inside the normalized joint domain')
        if tuple(point) in coordinates:
            raise ValueError('Merge duplicate calibration coordinates')
        coordinates.add(tuple(point))
        records = group['measurements']
        if len(records) < 10:
            raise ValueError('At least ten independent repeats per setting are required')
        values = []
        for record in records:
            identifier = record['measurement_id']
            if not isinstance(identifier, str) or not identifier or identifier in seen:
                raise ValueError('Calibration measurement IDs must be unique')
            seen.add(identifier)
            values.append([record['widths_mm'][p] for p in ('x', 'y')])
        values = np.asarray(values, float)
        if not np.isfinite(values).all() or np.any(values <= 0):
            raise ValueError('Invalid calibration widths; do not discard failed repeats')
        sigma = np.std(values, axis=0, ddof=1)
        if not np.isfinite(sigma).all() or np.any(sigma <= 0):
            raise ValueError('Repeated observations must establish positive variation')
        reports.append(dict(coordinate=point.tolist(), repeats=len(records),
            mean_widths_mm=dict(zip(('x', 'y'), map(float, values.mean(axis=0)))),
            std_mm=dict(zip(('x', 'y'), map(float, sigma)))))
    return dict(estimator='maximum_group_plane_sample_std', measurements=len(seen), groups=reports,
        noise_std_mm=max(g['std_mm'][p] for g in reports for p in ('x', 'y')),
        limitation='Largest observed SD, not an upper confidence bound or a guarantee throughout the domain.')


def capture_noise(source, *, relative_noise, seed, groups=8, repeats=20, absolute_noise_mm=0.):
    if source.usage != 'algorithm_test_only' or source.domain.target != 'xy':
        raise ValueError('This capture is restricted to offline xy sources')
    if (any(not math.isfinite(v) or v < 0 for v in (relative_noise, absolute_noise_mm))
            or relative_noise+absolute_noise_mm <= 0):
        raise ValueError('Finite nonnegative simulation noise with a positive component is required')
    if type(seed) is not int or seed < 0 or type(groups) is not int or groups < 1 or type(repeats) is not int or repeats < 10:
        raise ValueError('Invalid calibration seed, groups or repeats')
    design_seed = seed_for(seed, 'calibration-design')
    noise_seed = seed_for(seed, 'calibration-noise')
    design = qmc.Sobol(4, scramble=True, seed=design_seed).random_base2(int(np.ceil(np.log2(groups))))[:groups]
    rng = np.random.default_rng(noise_seed)
    captured = []
    for i, coordinate in enumerate(design):
        records = []
        for j in range(repeats):
            widths = source.widths(coordinate[None, :])[0].astype(float)
            measured = widths+draw_width_noise(rng, widths, relative_noise, absolute_noise_mm)
            records.append(dict(measurement_id=f'calibration:{i}:{j}', widths_mm={
                p: float(v) if np.isfinite(v) else None for p, v in zip(('x', 'y'), measured)}))
        captured.append(dict(coordinate=coordinate.tolist(), measurements=records))
    export = dict(schema=SCHEMA, usage='algorithm_test_only', source_fingerprint=fingerprint(source.provenance),
        relative_noise=relative_noise, absolute_noise_mm=absolute_noise_mm,
        seed=seed, design_seed=design_seed, noise_seed=noise_seed,
        groups=captured, measurements=groups*repeats)
    try:
        export.update(status='complete', report=estimate_noise(captured))
    except ValueError as error:
        export.update(status='failed', error=str(error))
    return export


def validate_calibration(calibration, source, relative_noise, absolute_noise_mm=0.):
    if source.usage != 'algorithm_test_only':
        raise ValueError('Simulation calibration is restricted to offline algorithm tests')
    if (calibration.get('schema') != SCHEMA or calibration.get('usage') != 'algorithm_test_only'
            or calibration.get('status') != 'complete'):
        raise ValueError('A completed offline repeated-width calibration is required')
    if (calibration['source_fingerprint'] != fingerprint(source.provenance)
            or calibration['relative_noise'] != relative_noise
            or calibration.get('absolute_noise_mm', 0.) != absolute_noise_mm):
        raise ValueError('Calibration source or simulated noise law differs from this experiment')
    expected = estimate_noise(calibration['groups'])
    if (fingerprint(expected) != fingerprint(calibration['report'])
            or expected['measurements'] != calibration['measurements']):
        raise ValueError('Calibration report or measurement count differs from raw repeats')
    return expected['noise_std_mm']
