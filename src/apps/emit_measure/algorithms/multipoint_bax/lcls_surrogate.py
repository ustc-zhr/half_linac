"""Pinned public LCLS OTR2 surrogate for offline algorithm tests only.

Reads verified numerical data, never executes archived Python or unpickles
scalers. Controls are BDES values (not amperes); this has no ICT or machine I/O.
The exact model/configuration used in the BAX paper remains unconfirmed.
"""
from __future__ import annotations

import hashlib
import io
import json
from pathlib import Path

import numpy as np

from .types import Domain


REVISION = 'e2987abc9e9e38a9edff078a9ff0eac202824450'
WEIGHTS = 'models/model_OTR2_NA_rms_emit_elu_2021-07-27T19_54_57-07_00.h5'
PINNED_FILES = {
    WEIGHTS: '142f2cac884ad3d64a71ea948f0c8f57ca7246f7887b3a199af57c2224563710',
    'prediction_verification.json': '4df71fa2be37c557ccb0d0a1cbeea4a02d84145c87803cd0845209c43cad8c33',
    'upstream/configs/model_info.json': 'eb7bb94bd75be95048f81caacfbf67871e094533d6a55059eac19f91304221ab',
    'upstream/configs/pvinfo.json': '881d3de6a2324ad9653984ea08a38b6d523d78a897f8713b0f8f1d25df32ee66',
}
CONTROL_NAMES = ('SOL1:solenoid_field_scale', 'SQ01:b1_gradient', 'CQ01:b1_gradient')
CONTROL_UNITS = ('kG*m', 'kG', 'kG')
CONTROL_BOUNDS = ((.46, .485), (-.02, .02), (-.02, .02))
K1_PER_BDES = .2998*(.1/.108)/np.sqrt(.135**2-.000511**2)


def _verified_bytes(archive, name):
    data = (archive/name).read_bytes()
    if hashlib.sha256(data).hexdigest() != PINNED_FILES[name]:
        raise ValueError(f'Pinned LCLS source hash mismatch: {name}')
    return data


class LCLSSurrogate:
    usage = 'algorithm_test_only'

    def __init__(self, archive, reference_simulation):
        import h5py

        archive = Path(archive)
        data = {name: _verified_bytes(archive, name) for name in PINNED_FILES}
        info = json.loads(data['upstream/configs/model_info.json'])
        pv = json.loads(data['upstream/configs/pvinfo.json'])
        scaling = json.loads(data['prediction_verification.json'])['exact_scaling']
        self.reference = np.array(reference_simulation, dtype=float, copy=True)
        if self.reference.shape != (16,) or not np.isfinite(self.reference).all():
            raise ValueError('LCLS requires an explicit finite 16-input reference')
        self.reference.setflags(write=False)
        self.names = tuple(info['model_in_list'])
        self.indices = [self.names.index(n) for n in CONTROL_NAMES]
        self.scan_index = self.names.index('QE04:b1_gradient')
        self.factors = np.array([pv['pv_to_sim_factor'][pv['sim_name_to_pv_name'][n]] for n in self.names])
        self.scaling = {k: np.array(v) for k, v in scaling.items()}
        low, high = np.array(info['train_input_mins']), np.array(info['train_input_maxs'])
        bdes = np.sort(np.array([low[self.scan_index], high[self.scan_index]])/self.factors[self.scan_index])
        bounds = np.array(CONTROL_BOUNDS)
        self.domain = Domain(tuple(bounds[:, 0]), tuple(bounds[:, 1]), tuple(bdes*K1_PER_BDES),
                             135.-.51099895, 'xy')
        self.layers = []
        with h5py.File(io.BytesIO(data[WEIGHTS]), 'r') as stream:
            for layer in json.loads(stream.attrs['model_config'])['config']['layers']:
                if layer['class_name'] != 'Dense':
                    continue  # Pinned network: only Input, Dense and inference-time Dropout.
                group = stream['model_weights'][layer['name']]
                names = [n.decode() if isinstance(n, bytes) else str(n) for n in group.attrs['weight_names']]
                kernel, bias = (np.array(group[n]) for n in names)
                self.layers.append((kernel, bias, layer['config']['activation']))
        self.provenance = dict(usage=self.usage, revision=REVISION, source_sha256=dict(PINNED_FILES),
            reference_simulation=self.reference.tolist(), control_names=CONTROL_NAMES, control_units=CONTROL_UNITS,
            reference_outside_marginal_bounds=[self.names[i] for i in np.flatnonzero((self.reference < low) | (self.reference > high))],
            paper_environment_reproduced=False, ict_outputs=False, drift_m=2.26, quadrupole_length_m=.108,
            energy_total_mev=135., scan_bdes_bounds=bdes.tolist(), control_bounds=CONTROL_BOUNDS)

    @staticmethod
    def transport(k1, plane):
        if plane not in ('x', 'y'):
            raise ValueError('Unknown transverse plane')
        k1 = np.atleast_1d(np.asarray(k1, float))
        sign = 1 if plane == 'x' else -1
        return np.column_stack((1-sign*k1*2.26*.108, np.full(len(k1), 2.26)))

    def widths(self, coordinates):
        """Return (N, 2) widths in mm for normalized SOL1/SQ1/CQ1/QE04.

        Invalid predictions remain invalid: no clipping, replacement or ICT
        values. The caller records and bills every failed measurement.
        """
        coordinates = np.asarray(coordinates, float)
        if (coordinates.ndim != 2 or coordinates.shape[1] != 4
                or not np.isfinite(coordinates).all() or np.any((coordinates < 0) | (coordinates > 1))):
            raise ValueError('LCLS query must be an N x 4 array inside [0, 1]')
        inputs = np.broadcast_to(self.reference, (len(coordinates), 16)).copy()
        bounds = np.array(CONTROL_BOUNDS)
        inputs[:, self.indices] = (bounds[:, 0]+coordinates[:, :3]*np.ptp(bounds, axis=1))*self.factors[self.indices]
        inputs[:, self.scan_index] = (self.domain.k1_bounds[0]+coordinates[:, -1]*np.ptp(self.domain.k1_bounds))/K1_PER_BDES*self.factors[self.scan_index]
        value = np.asarray(inputs*self.scaling['x_scale']+self.scaling['x_min'], dtype=np.float32)
        for kernel, bias, activation in self.layers:
            value = value@kernel+bias
            if activation == 'elu':
                value = np.maximum(value, 0)+np.expm1(np.minimum(value, 0))
        # Preserve the historical sklearn inverse-transform float32 rounding.
        value -= self.scaling['y_min']
        value /= self.scaling['y_scale']
        return value[:, :2]*1000
