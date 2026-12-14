#!/usr/bin/env python3
"""Compare an offline RMS quadrupole scan with its native entrance emittance.

Small fit residuals alone do not establish agreement with the particle model.
This reads completed archives only and never imports the external model or PVs.
"""
import argparse
import hashlib
import json
import math
from pathlib import Path
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from repo_bootstrap import ensure_repo_import_path
ensure_repo_import_path(__file__)
from half_linac.src.shared.beam_matrix import normalized_emittance, reconstruct_beam_matrix


def analyze_scan(data, *, relative_tolerance=0.05):
    if not math.isfinite(relative_tolerance) or not 0 < relative_tolerance < 1:
        raise ValueError('Agreement tolerance must be between zero and one')
    if (data.get('schema') != 'half_multipoint_model_samples_v1'
            or data.get('usage') != 'algorithm_test_only' or data.get('status') != 'complete'
            or data.get('width_method') != 'RMS moments'):
        raise ValueError('Expected a completed offline RMS scan')
    samples = sorted(data['samples'], key=lambda row: row['k1'])
    points = np.asarray([s['k1'] for s in samples], dtype=float)
    if len(points) < 5 or not np.isfinite(points).all() or len(set(points)) != len(points):
        raise ValueError('At least five distinct finite K1 points are required')
    if any(s['status'] != 'complete' for s in samples):
        raise ValueError('All scan points must be complete')
    entrance = samples[0]['scan_entrance']
    energy = float(entrance['energy_mev'])
    if not math.isfinite(energy) or energy <= 0:
        raise ValueError('Invalid scan entrance energy')
    for sample in samples:
        optics = sample['scan_optics']
        if optics['sequence'] != 'ent2exit' or not math.isclose(optics['energy_mev'], energy, rel_tol=1e-9):
            raise ValueError('Scan optics must use the same entrance and energy')
        for key in ('energy_mev', 's_m', 'native_normalized_mm_mrad', 'native_geometric_mm_mrad'):
            expected = entrance[key]
            actual = sample['scan_entrance'][key]
            if isinstance(expected, dict):
                expected, actual = [expected[p] for p in ('x', 'y')], [actual[p] for p in ('x', 'y')]
            if not np.allclose(actual, expected, rtol=1e-9, atol=0):
                raise ValueError('Upstream beam moments/energy changed within the scan')
    planes = {}
    for plane in ('x', 'y'):
        widths = np.asarray([s['widths_mm'][plane] for s in samples], dtype=float)
        rows = [s['scan_optics']['rows'][plane] for s in samples]
        fit = reconstruct_beam_matrix(rows, widths*1e-3)
        native = float(entrance['native_normalized_mm_mrad'][plane])
        native_geometric = float(entrance['native_geometric_mm_mrad'][plane])
        if not all(math.isfinite(v) and v > 0 for v in (native, native_geometric)):
            raise ValueError('Native emittance must be finite and positive')
        record = dict(status=fit.status, message=fit.message, rank=fit.rank,
                      condition_number=fit.condition_number if math.isfinite(fit.condition_number) else None,
                      native_normalized_mm_mrad=native,
                      native_geometric_mm_mrad=native_geometric,
                      native_geometric_times_beta_gamma_mm_mrad=normalized_emittance(native_geometric, energy),
                      sampled_minimum_inside_range=0 < int(np.argmin(widths)) < len(widths)-1,
                      minimum_width_k1=float(points[np.argmin(widths)]),
                      agreement_within_tolerance=False)
        if fit.valid:
            reconstructed = normalized_emittance(fit.geometric_emittance_m_rad, energy)*1e6
            residual = np.sqrt(fit.fitted_variances_m2)*1e3-widths
            relative_error = reconstructed/native-1
            record.update(reconstructed_normalized_mm_mrad=reconstructed,
                          reconstructed_geometric_mm_mrad=fit.geometric_emittance_m_rad*1e6,
                          relative_error=relative_error,
                          max_abs_width_residual_mm=float(np.max(np.abs(residual))),
                          max_relative_width_residual=float(np.max(np.abs(residual)/widths)),
                          agreement_within_tolerance=abs(relative_error) <= relative_tolerance)
        planes[plane] = record
    charge = {}
    for name in ('ict1', 'ict2'):
        values = np.asarray([s['charge_proxies_nc'][name] for s in samples], dtype=float)
        if not np.isfinite(values).all() or np.any(values < 0):
            raise ValueError('Invalid charge proxy')
        charge[name] = dict(min_nc=float(values.min()), max_nc=float(values.max()), span_nc=float(np.ptp(values)))
    return dict(schema='half_multipoint_scan_analysis_v1', usage='algorithm_test_only',
                status='complete', quad=data['quad'], screen=data['screen'], width_method=data['width_method'],
                k1=points.tolist(), energy_mev=energy, relative_tolerance=relative_tolerance,
                agreement_within_tolerance=all(p['agreement_within_tolerance'] for p in planes.values()),
                planes=planes, charge_proxies=charge,
                limitations=['RMS particle moments, not Gaussian image-fit widths.',
                             'Agreement tolerance is a diagnostic criterion, not a particle-convergence test.',
                             'Small width residuals do not rule out biased emittance.',
                             'Constant charge at sampled K1 points does not establish global independence.'])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--samples', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--relative-tolerance', type=float, default=0.05)
    args = parser.parse_args()
    source = args.samples.read_bytes()
    report = analyze_scan(json.loads(source), relative_tolerance=args.relative_tolerance)
    report['source'] = dict(path=str(args.samples.resolve()), sha256=hashlib.sha256(source).hexdigest())
    report['implementation_sha256'] = hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
    with args.output.open('x') as stream:
        stream.write(json.dumps(report, indent=2, sort_keys=True, allow_nan=False)+'\n')
    print(json.dumps(dict(output=str(args.output), agreement_within_tolerance=report['agreement_within_tolerance'])))


if __name__ == '__main__':
    main()
