"""Bounded IMPACT-T plot records from the exact archived handoff bunch."""
from pathlib import Path
from io import StringIO

import numpy as np

from half_linac.src.shared.digital_shadow.beam_state import C_M_S, BeamParticles, load_beam_state_archive
from half_linac.src.shared.digital_shadow.impact_model import beam_stats
from half_linac.src.shared.beam_matrix import ELECTRON_REST_ENERGY_MEV
from half_linac.src.shared.runtime_state import read_runtime_state
from half_linac.src.shared.tracking.elegant import read_impact_handoff
from half_linac.src.shared.tracking.results import screen_profiles


VIEW_VERSION = 2
EXIT_CHOICE = 'Exit statistics'


def _histogram(x, y, bins, axes):
    hist, xe, ye = np.histogram2d(x, y, bins=bins)
    return dict(image=hist.T.tolist(), extent=[xe[0], xe[-1], ye[0], ye[-1]], axes=list(axes))


def collect_exit(beam_path, handoff_path):
    beam, _ = load_beam_state_archive(beam_path)
    if not isinstance(beam.payload, BeamParticles):
        raise ValueError('IMPACT-T exit diagnostics require particles')
    handoff = read_impact_handoff(handoff_path, beam)
    if not np.all(beam.payload.weights == beam.payload.weights[0]):
        raise ValueError('P0 exit diagnostics require equal macrocharge')
    x, ux, y, uy, tau, delta = beam.payload.coordinates.T
    x, y = x * 1e3, y * 1e3
    longitudinal = np.sqrt((1 + delta)**2 - ux**2 - uy**2)
    energy = np.hypot(beam.reference.p_ref_mev_c * (1 + delta), ELECTRON_REST_ENERGY_MEV) - ELECTRON_REST_ENERGY_MEV
    time_ps = (tau - tau.mean()) / C_M_S * 1e12
    plane = handoff['physical_screen_id']
    key = f'plane-{plane}'
    screen = dict(name=f'Plane {plane}', s=handoff['native_z_m'],
                  **_histogram(x, y, 100, ('x (mm)', 'y (mm)')),
                  cx=float(x.mean()), cy=float(y.mean()), sx=float(x.std()), sy=float(y.std()),
                  beam_profiles=screen_profiles(x, y), projections={})
    for name, a, b, axes in (
        ('X phase space', x, ux / longitudinal * 1e3, ('x (mm)', 'x′ (mrad)')),
        ('Y phase space', y, uy / longitudinal * 1e3, ('y (mm)', 'y′ (mrad)')),
        ('Time–energy', time_ps, energy, ('t − mean(t) (ps)', 'Kinetic energy (MeV)')),
    ):
        screen['projections'][name] = _histogram(a, b, 64, axes)
    return dict(schema='beam_tracking_result_v1', view_version=VIEW_VERSION,
                elements=[], curves={}, screens={key: screen}, summary=beam_stats(beam),
                population='Phase-gated handoff bunch',
                handoff={k: handoff[k] for k in ('physical_screen_id', 'native_z_m', 'gate_phase_deg',
                                               'frequency_Hz', 'gate_clock_s')})


def collect_archive(directory):
    """Support both stage archives and legacy injector-only archives."""
    root = Path(directory)
    injector = root / 'injector' if (root / 'injector').is_dir() else root
    view = collect_exit(injector / 'entrance.json', injector / 'handoff.json')
    return add_native(view, directory)


def native_files(directory):
    root = Path(directory)
    injector = root / 'injector' if (root / 'injector').is_dir() else root
    return {name: injector / 'impact' / name for name in ('fort.18', 'fort.24', 'fort.25')}


def _native_table(path, columns, end):
    # The P0 engine uses the new Output.f90 format, with mean z in column 2.
    # Reject other layouts instead of guessing which coordinate a column holds.
    raw = path.read_text().replace('D', 'E').replace('d', 'e')
    if not raw.strip():
        raise ValueError('Empty native output')
    rows = np.loadtxt(StringIO(raw), ndmin=2)
    if rows.shape[1] != columns or not len(rows) or not np.isfinite(rows).all():
        raise ValueError(f'Expected {columns} finite columns')
    if np.any(np.diff(rows[:, 0]) < 0):
        raise ValueError('Native time samples are out of order')
    rows = rows[rows[:, 1] <= end]
    if not len(rows):
        raise ValueError('No samples at or before the handoff plane')
    return rows


def add_native(view, directory, source_errors=None):
    """Native ensemble diagnostics; never infer them from gated exit particles.

    IMPACT-T Contrl/Output.f90 (new output): fort.18 col 4 = kinetic energy;
    fort.24/25 cols 3,4,8 = centroid, RMS size, normalized emittance.
    The position and emittance outputs use metres and metre-radians respectively.
    """
    paths, errors, tables = native_files(directory), dict(source_errors or {}), {}
    for name, path in paths.items():
        if name in errors:
            continue
        try:
            tables[name] = _native_table(path, 7 if name == 'fort.18' else 8,
                                         view['handoff']['native_z_m'])
        except (OSError, ValueError) as exc:
            errors[name] = 'Missing native output' if isinstance(exc, FileNotFoundError) else str(exc)
    curves, unavailable = {}, {}
    population = 'Native statistical ensemble'
    transverse = ('Orbit', 'Beam Size', 'Normalized Emittance')
    if 'fort.24' in tables and 'fort.25' in tables:
        x, y = tables['fort.24'], tables['fort.25']
        aligned = x.shape == y.shape and np.allclose(x[:, :2], y[:, :2], rtol=1e-10, atol=1e-15)
        for name, column, scale, unit in zip(transverse, (2, 3, 7), (1e3, 1e3, 1e6), ('mm', 'mm', 'mm·mrad')):
            if not aligned:
                unavailable[name] = 'fort.24/25 time and position samples do not match'
            elif column != 2 and (np.any(x[:, column] < 0) or np.any(y[:, column] < 0)):
                unavailable[name] = 'Negative native size or emittance'
            else:
                curves[name] = dict(s=x[:, 1].tolist(), x=(x[:, column] * scale).tolist(),
                    y=(y[:, column] * scale).tolist(), unit=unit, population=population)
    else:
        reason = '; '.join(f'{name}: {errors[name]}' for name in ('fort.24', 'fort.25') if name in errors)
        unavailable.update({name: reason for name in transverse})
    if 'fort.18' in tables:
        energy = tables['fort.18']
        if np.any(energy[:, 3] < 0):
            unavailable['Kinetic Energy'] = 'Negative native kinetic energy'
        else:
            curves['Kinetic Energy'] = dict(s=energy[:, 1].tolist(), x=energy[:, 3].tolist(),
                labels=['Mean kinetic energy'], unit='MeV', population=population)
    else:
        unavailable['Kinetic Energy'] = 'fort.18: ' + errors['fort.18']
    return dict(view, view_version=VIEW_VERSION, curves=curves, curve_errors=unavailable,
                axis_label='⟨z⟩ from cathode (m)')


def source_files(directory):
    root = Path(directory)
    injector = root / 'injector' if (root / 'injector').is_dir() else root
    beam = injector / 'entrance.json'
    metadata = read_runtime_state(beam)
    return [beam, injector / 'handoff.json', injector / metadata['data']['path']]
