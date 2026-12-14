#!/usr/bin/env python3
"""Run isolated IMPACT-T/ELEGANT samples for algorithm tests only; no PV access.

The model checkout is imported only inside this standalone process. All generated
files go to a new output directory, never into the supplied model repository.
"""
import argparse
import copy
from dataclasses import replace
import gzip
import hashlib
import json
import math
from pathlib import Path
import shutil
import sys


USAGE = 'algorithm_test_only'


def digest(path):
    with Path(path).open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def save(path, value):
    Path(path).write_text(json.dumps(value, indent=2, sort_keys=True, allow_nan=False)+'\n')


def compress_tracking_view(work):
    """Losslessly archive only this point's newly generated, large JSON view."""
    source = work/'tracking-view.json'
    target = work/'tracking-view.json.gz'
    original_hash = digest(source)
    with source.open('rb') as src, target.open('xb') as dst:
        with gzip.GzipFile(filename='', fileobj=dst, mode='wb', mtime=0) as archive:
            shutil.copyfileobj(src, archive)
    with gzip.open(target, 'rb') as stream:
        if hashlib.file_digest(stream, 'sha256').hexdigest() != original_hash:
            raise ValueError('Compressed tracking view did not preserve the original bytes')
    source.unlink()
    return dict(path=target.name, sha256=digest(target), uncompressed_sha256=original_hash)


def screen_widths(view, name, method):
    matches = [s for s in view['screens'].values() if s['name'] == name]
    if len(matches) != 1 or 'error' in matches[0]:
        raise ValueError(f'Missing, ambiguous or invalid model screen: {name}')
    screen = matches[0]
    if method == 'RMS moments':
        values = {p: screen['s'+p] for p in ('x', 'y')}
    elif method == 'Gaussian fit':
        profiles = screen['beam_profiles']
        if any(profiles[p]['status'] != 'fitted' or not profiles[p].get('quality', {}).get('usable', False)
               for p in ('x', 'y')):
            raise ValueError('Simulator Gaussian projection failed quality checks')
        values = {p: profiles[p]['sigma_mm'] for p in ('x', 'y')}
    else:
        raise ValueError('Unsupported width method')
    if any(isinstance(v, bool) or not isinstance(v, (int, float)) or not math.isfinite(v) or v <= 0
           for v in values.values()):
        raise ValueError('Simulator widths must be finite positive mm values')
    return values


def scan_entrance_statistics(view, quad):
    """Read native upstream moments/energy at the scan entrance, not an assumed GUI energy."""
    elements = [row for row in view['elements'] if row['name'] == quad]
    if len(elements) != 1:
        raise ValueError('Scan quadrupole must have one model occurrence')
    position = elements[0]['s']
    result = dict(s_m=position)
    for label, key, unit, planes in (
        ('Kinetic Energy', 'energy_mev', 'MeV', ('x',)),
        ('Normalized Emittance', 'native_normalized_mm_mrad', 'mm·mrad', ('x', 'y')),
        ('Geometric Emittance', 'native_geometric_mm_mrad', 'mm·mrad', ('x', 'y')),
    ):
        curve = view['curves'][label]
        if curve.get('unit') != unit or 'error' in curve:
            raise ValueError(f'Missing native {label}')
        indices = [i for i, s in enumerate(curve['s']) if math.isclose(s, position, rel_tol=0, abs_tol=1e-10)]
        if not indices:
            raise ValueError(f'No native {label} at the scan entrance')
        values = {}
        for plane in planes:
            selected = [float(curve[plane][i]) for i in indices]
            if (not all(math.isfinite(v) and v > 0 for v in selected)
                    or not all(math.isclose(v, selected[0], rel_tol=1e-10, abs_tol=1e-12) for v in selected)):
                raise ValueError(f'Ambiguous native {label} at the scan entrance')
            values[plane] = selected[0]
        result[key] = values['x'] if key == 'energy_mev' else values
    return result


def scan_optics(context, baseline, work, quad, screen, k1, energy_mev, timeout):
    """Reuse the model's ELEGANT optics backend in a job-local workspace."""
    import numpy as np
    from half_linac.src.shared.machine_profile.model_backend import ElegantModelBackend
    directory = work/'optics'
    config = dict(context.model_backend.config, optics_working_dir=str(directory), timeout_s=timeout)
    for extension in ('lte', 'ele', 'json', 'mat'):
        config['optics_'+extension] = str(directory/('optics.'+extension))
    config['optics_log'] = 'optics.log'
    backend = ElegantModelBackend(replace(context.model_backend, config=config), energy_mev=energy_mev)
    overrides = {name: {'K1': float(spec['K1'])} for name, spec in baseline['lattice'].items()
                 if spec['TYPE'].upper() == 'QUAD' and 'K1' in spec}
    matrix = np.asarray(backend.get_map(quad, screen, k1=k1, lattice_overrides=overrides,
                                      seq='ent2exit', twiss_only=True))
    if (matrix.ndim != 2 or matrix.shape[0] < 4 or matrix.shape[1] < 4 or not np.isfinite(matrix).all()
            or np.any(np.abs(matrix[np.ix_([0, 1], [2, 3])]) > 1e-10)
            or np.any(np.abs(matrix[np.ix_([2, 3], [0, 1])]) > 1e-10)):
        raise ValueError('Invalid or transversely coupled scan optics')
    return dict(sequence='ent2exit', energy_mev=energy_mev,
                rows={'x': matrix[0, :2].tolist(), 'y': matrix[2, 2:4].tolist()},
                matrix=matrix.tolist(), implementation_sha256=digest(Path(sys.modules[ElegantModelBackend.__module__].__file__)))


def import_model(repository):
    root = Path(repository).expanduser().resolve()
    if not (root/'src/shared/digital_shadow/impact_model.py').is_file():
        raise ValueError('Expected the supplied HALF IMPACT-T model checkout')
    if 'half_linac' in sys.modules:
        raise RuntimeError('Run this adapter in its own Python process to isolate the model checkout')
    sys.path.insert(0, str(root))
    from repo_bootstrap import ensure_repo_import_path
    ensure_repo_import_path(root/'scripts/repo_python.py')
    from half_linac.src.shared.digital_shadow import impact_model
    if Path(impact_model.__file__).resolve() != root/'src/shared/digital_shadow/impact_model.py':
        raise RuntimeError('Model package resolved to a different checkout')
    return root, impact_model


def model_charges(directory, beam):
    """Survivor-count proxies at named model markers, not calibrated ICT signals."""
    from half_linac.src.shared.elegant_backend.parser import _new_legacy_sdds_dataset
    dataset = _new_legacy_sdds_dataset()
    dataset.load(str(directory/'elegant/tracking.cen'))
    table = dict(zip(dataset.columnName, dataset.columnData))
    names, particles = table['ElementName'][-1], table['Particles'][-1]
    names = [v.decode() if isinstance(v, bytes) else str(v) for v in names]
    if len(names) != len(particles):
        raise ValueError('Mismatched model centroid columns')
    count = len(beam.payload.coordinates)
    # Equal weights are checked by the caller; charge has already been phase-gated.
    charge = abs(beam.bunch_charge_c)*1e9/count
    values = {}
    for key, name in (('ict1', 'ICT01'), ('ict2', 'ICT02')):
        indices = [i for i, value in enumerate(names) if value == name]
        if len(indices) != 1:
            raise ValueError(f'Model marker must occur once for the charge proxy: {name}')
        n = float(particles[indices[0]])
        if not math.isfinite(n) or not 0 <= n <= count or not n.is_integer():
            raise ValueError('Invalid model survivor count')
        values[key] = n*charge
    return values


def downstream(args, directory):
    import numpy as np
    from half_linac.src.shared.digital_shadow.beam_state import load_beam_state_archive
    from half_linac.src.shared.digital_shadow.particle_model import (
        downstream_sources, downstream_state, _apply_saved_quadrupoles,
    )
    from half_linac.src.shared.machine_profile.loader import load_model_context
    from half_linac.src.shared.machine_state import load_snapshot
    from half_linac.src.shared.tracking.elegant import BeamInput, prepare_tracking, execute_tracking, read_impact_handoff
    context = load_model_context('half')
    source, template = downstream_sources(context)
    parser, baseline, boundary = downstream_state(source, template)
    beam, metadata = load_beam_state_archive(args.beam)
    read_impact_handoff(args.handoff, beam)
    if beam.boundary != boundary or not np.all(beam.payload.weights == beam.payload.weights[0]):
        raise ValueError('Expected equal-weight particles at the model entrance')
    if (baseline['usedline'].count(args.quad) != 1 or baseline['usedline'].count(args.screen) != 1
            or baseline['usedline'].index(args.quad) >= baseline['usedline'].index(args.screen)
            or baseline['lattice'][args.quad]['TYPE'].upper() != 'QUAD'):
        raise ValueError('Select a unique model quadrupole and a downstream screen')
    snapshot = load_snapshot(args.snapshot)
    if snapshot.backend != 'vm':
        raise ValueError('Algorithm tests require an archived VM snapshot, not a real-machine capture')
    _apply_saved_quadrupoles(context, baseline, snapshot, directory)
    report = dict(schema='half_multipoint_model_samples_v1', usage=USAGE, status='running', samples=[],
        quad=args.quad, screen=args.screen, width_method=args.width_method,
        upstream_beam=dict(path=str(args.beam), sha256=digest(args.beam), payload_sha256=metadata['data']['sha256'],
                           source_kind=beam.provenance.source_kind),
        source_snapshot=dict(path=str(args.snapshot), sha256=digest(args.snapshot)),
        handoff_sha256=digest(args.handoff), lattice_sha256=digest(source),
        interpretation='Fixed archived upstream bunch; no new current response was computed.',
        charge_definition='Equal-macrocharge survivor counts at model ICT01/ICT02 after the IMPACT-T phase gate; not real ICT signals')
    save(directory/'samples.json', report)
    for index, k1 in enumerate(args.k1):
        row = dict(k1=k1, status='running', directory=f'point-{index:03d}')
        report['samples'].append(row)
        save(directory/'samples.json', report)
        work = directory/row['directory']
        work.mkdir()
        state = copy.deepcopy(baseline)
        state['lattice'][args.quad]['K1'] = str(k1)
        state['control']['run_control']['n_steps'] = '1'
        try:
            _, environment, _ = prepare_tracking(state, source, template, boundary,
                BeamInput('archived', str(args.beam), str(args.handoff)), work, parser=parser)
            view = execute_tracking(state, work, timeout_s=args.timeout, environment=environment)
            row.update(widths_mm=screen_widths(view, args.screen, args.width_method),
                       charge_proxies_nc=model_charges(work, beam),
                       particle_rms_mm=screen_widths(view, args.screen, 'RMS moments'),
                       profile_method=view['profile_method'], status='complete')
            if args.with_optics:
                row['scan_entrance'] = scan_entrance_statistics(view, args.quad)
                row['scan_optics'] = scan_optics(context, baseline, work, args.quad, args.screen, k1,
                    row['scan_entrance']['energy_mev'], args.timeout)
            if args.compress_views:
                row['tracking_view_archive'] = compress_tracking_view(work)
        except BaseException as error:
            row.update(status='interrupted' if isinstance(error, KeyboardInterrupt) else 'failed', error=str(error))
            report['status'] = row['status']
            save(directory/'samples.json', report)
            raise
        save(directory/'samples.json', report)
        print(json.dumps(row, allow_nan=False), flush=True)
    report['status'] = 'complete'
    save(directory/'samples.json', report)
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--model-repo', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    commands = parser.add_subparsers(dest='command', required=True)
    up = commands.add_parser('upstream', help='Generate an upstream bunch from five offline currents')
    up.add_argument('--currents', type=Path, required=True, help='JSON mapping all five coil names to A')
    up.add_argument('--benchmark', type=Path)
    up.add_argument('--library', type=Path, required=True)
    up.add_argument('--macroparticles', type=int, default=40000)
    up.add_argument('--timeout', type=float, default=7200.)
    up.add_argument('--prepare-only', action='store_true', help='Build isolated inputs without running IMPACT-T')
    down = commands.add_parser('downstream', help='Sample K1 with one frozen IMPACT-T bunch')
    for name in ('beam', 'handoff', 'snapshot'):
        down.add_argument('--'+name, type=Path, required=True)
    down.add_argument('--quad', required=True)
    down.add_argument('--screen', required=True)
    down.add_argument('--k1', type=float, nargs='+', required=True)
    down.add_argument('--width-method', choices=('Gaussian fit', 'RMS moments'), default='Gaussian fit')
    down.add_argument('--timeout', type=float, default=120.)
    down.add_argument('--with-optics', action='store_true', help='Archive scan-entrance energy/moments and ELEGANT transfer rows')
    down.add_argument('--compress-views', action='store_true', help='Losslessly gzip each generated tracking-view.json after extraction')
    args = parser.parse_args()
    if not math.isfinite(args.timeout) or args.timeout <= 0:
        parser.error('Timeout must be finite and positive')
    if args.command == 'downstream' and (not 1 <= len(args.k1) <= 128
            or not all(math.isfinite(k) for k in args.k1) or len(set(args.k1)) != len(args.k1)):
        parser.error('Supply 1–128 distinct finite K1 settings')
    repository, impact = import_model(args.model_repo)
    directory = args.output.expanduser().resolve()
    if directory.is_relative_to(repository):
        parser.error('Write test outputs outside the model checkout')
    directory.mkdir(parents=True, exist_ok=False)
    manifest = dict(schema='half_multipoint_model_test_v1', usage=USAGE, status='running',
        model_repository=str(repository), adapter_sha256=digest(__file__), command=args.command,
        model_code_sha256={p: digest(repository/p) for p in (
            'src/shared/digital_shadow/impact_model.py', 'src/shared/digital_shadow/solenoid_map.py',
            'src/shared/tracking/elegant.py', 'src/shared/tracking/results.py')})
    save(directory/'algorithm_test.json', manifest)
    try:
        if args.command == 'upstream':
            from half_linac.src.shared.digital_shadow.particle_model import ParticleModelRequest
            benchmark = args.benchmark or repository/'src/virtual_machine/half_impact_t/p0'
            currents = json.loads(args.currents.read_text())
            request = ParticleModelRequest(scope='preinjector', impact_variant=impact.IMPACT_SOLENOIDS,
                impact_benchmark_dir=str(benchmark.resolve()), impact_library_dir=str(args.library.resolve()),
                solenoid_currents_a=currents, impact_macroparticles=args.macroparticles, model_timeout_s=args.timeout)
            save(directory/'currents.json', currents)
            result = impact.run_preinjector(request, directory, directory=directory/'upstream',
                prepare_only=args.prepare_only, progress=lambda message: print(message, flush=True))
        else:
            for name in ('beam', 'handoff', 'snapshot'):
                setattr(args, name, getattr(args, name).expanduser().resolve())
            result = downstream(args, directory)
        manifest.update(status=result['status'])
        print(json.dumps(dict(usage=USAGE, status=result['status'], output=str(directory))), flush=True)
    except BaseException as error:
        manifest.update(status='interrupted' if isinstance(error, KeyboardInterrupt) else 'failed', error=str(error))
        raise
    finally:
        save(directory/'algorithm_test.json', manifest)


if __name__ == '__main__':
    main()
