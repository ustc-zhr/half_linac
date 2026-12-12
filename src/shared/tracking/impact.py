"""Bounded IMPACT-T plot records from the exact archived handoff bunch."""
from pathlib import Path

import numpy as np

from half_linac.src.shared.digital_shadow.beam_state import C_M_S, BeamParticles, load_beam_state_archive
from half_linac.src.shared.digital_shadow.impact_model import beam_stats
from half_linac.src.shared.beam_matrix import ELECTRON_REST_ENERGY_MEV
from half_linac.src.shared.runtime_state import read_runtime_state
from half_linac.src.shared.tracking.elegant import read_impact_handoff
from half_linac.src.shared.tracking.results import screen_profiles


VIEW_VERSION = 1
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
    return collect_exit(injector / 'entrance.json', injector / 'handoff.json')


def source_files(directory):
    root = Path(directory)
    injector = root / 'injector' if (root / 'injector').is_dir() else root
    beam = injector / 'entrance.json'
    metadata = read_runtime_state(beam)
    return [beam, injector / 'handoff.json', injector / metadata['data']['path']]
