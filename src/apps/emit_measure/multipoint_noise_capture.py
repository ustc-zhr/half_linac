"""Operator-started repeat windows at the current machine setting, with no motion."""
from copy import deepcopy
import json
import math
import os
from pathlib import Path
from threading import Event
import time

import numpy as np

from .control import emittance_lease
from .infobax_ict1 import scan_charge_summary
from .measurement_service import PointAcquirer
from .multipoint_noise import MIN_WINDOWS, calibrate_noise, export_template
from .multipoint_workflow import point_widths


class CaptureInterrupted(RuntimeError):
    pass


def _atomic_json(path, value):
    temporary = path.with_suffix('.tmp')
    with temporary.open('w') as stream:
        json.dump(value, stream, indent=2, sort_keys=True, allow_nan=False)
        stream.write('\n'); stream.flush(); os.fsync(stream.fileno())
    temporary.replace(path)


class NoiseCapture:
    """Read-only acquisition. A stopped/failed capture never yields a calibration.

    The shared point acquirer receives a verification callback in place of its
    move callback. No machine prepare/acquire/apply/restore methods are called.
    """
    def __init__(self, machine, contract, directory, *, windows=20, interval_s=1.,
                 max_minutes=10., progress=None, frame_progress=None, lease=None):
        if type(windows) is not int or not MIN_WINDOWS <= windows <= 1000:
            raise ValueError(f'Noise capture needs {MIN_WINDOWS}–1000 complete windows')
        if (not math.isfinite(interval_s) or interval_s < 0
                or not math.isfinite(max_minutes) or max_minutes <= 0):
            raise ValueError('Invalid noise sampling interval or time limit')
        self.machine, self.contract, self.directory = machine, deepcopy(contract), Path(directory)
        self.charge_settings = self.machine.config.charge_settings
        self.windows, self.interval_s, self.max_seconds = windows, interval_s, 60*max_minutes
        self.progress, self.frame_progress, self.lease = progress, frame_progress, lease
        self.cancelled = Event()
        self.started = None
        self.calibration = None
        self.state = dict(schema='half_multipoint_noise_capture_v1', status='ready', error=None,
                          initial=None, records=[], requested_windows=windows, interval_s=interval_s,
                          max_seconds=self.max_seconds, context=deepcopy(contract), device_motion=False)
        self.export = None

    def request_cancel(self):
        self.cancelled.set()

    def check(self):
        if self.cancelled.is_set():
            raise CaptureInterrupted('cancelled')
        if self.started is not None and time.monotonic()-self.started >= self.max_seconds:
            raise CaptureInterrupted('time_limit')

    def verify(self):
        self.check()
        actual = self.machine.verify_snapshot(self.state['initial'])
        self.check()
        return actual

    def read_image(self, pv):
        self.verify()
        # The shared acquirer archives this raw array before the next state check.
        # A subsequent drift rejection must retain the image that was actually read.
        return self.machine.device.get(pv, timeout=2., use_monitor=False)

    def hold_position(self, k1, check):
        check()
        if k1 != self.state['initial']['scan_k1']:
            raise ValueError('Noise sampling cannot change the scan quadrupole')
        self.verify()

    def save(self):
        _atomic_json(self.directory/'noise_capture.json', self.state)
        if self.export is not None:
            self.export['capture_status'] = self.state['status']
            _atomic_json(self.directory/'repeat_windows.json', self.export)
        if self.progress:
            self.progress(deepcopy(self.state))

    def capture_charge(self, record):
        self.verify()
        windows = record['charge_windows'] = {}
        self.machine.capture_charge_windows(windows, self.check)
        self.verify()
        record['charge'] = {name: scan_charge_summary(settings, [windows[name]])
                            for name, settings in self.charge_settings.items()}
        for name, summary in record['charge'].items():
            if summary['status'] != 'valid':
                raise ValueError(f'{name.upper()} noise window failed. {summary["error"]}')

    def run(self):
        with emittance_lease(self.machine.context, self.lease):
            # A fresh directory also prevents accidental resume/reuse of windows.
            self.directory.mkdir(parents=True, exist_ok=False)
            self.started = time.monotonic()
            self.state['status'] = 'sampling'
            try:
                self.check()
                self.state['initial'] = self.machine.snapshot()
                initial = self.state['initial']
                self.machine.domain.normalize(initial['current_a'], initial['scan_k1'])
                self.export = export_template(self.contract, initial['exposure'])
                if self.charge_settings:
                    self.export['charge_settings'] = self.charge_settings
                self.export['source'] = str((self.directory/'noise_capture.json').resolve())
                self.export['groups'] = [dict(current_a=initial['current_a'], k1=initial['scan_k1'], windows=[])]
                if self.machine.measurement.background is not None:
                    np.save(self.directory/'background.npy', self.machine.measurement.background, allow_pickle=False)
                self.save()
                for i in range(self.windows):
                    self.verify()
                    if i:
                        end = time.monotonic()+self.interval_s
                        while time.monotonic() < end:
                            self.check()
                            self.cancelled.wait(min(.05, max(0., end-time.monotonic())))
                        self.verify()
                    record = dict(id=f'window-{i+1}', started_at=time.time(), state='pending',
                                  readback_start=self.verify())
                    self.state['records'].append(record)
                    self.save()
                    try:
                        def before_images(k1):
                            self.capture_charge(record)
                            return record['id']

                        acquirer = PointAcquirer(self.machine.measurement, move=self.hold_position,
                            check=self.check, get=self.read_image, progress=self.frame_progress,
                            archive_dir=self.directory/'frames'/record['id'],
                            before_images=before_images if self.charge_settings else None)
                        result = acquirer.acquire_point(initial['scan_k1'])
                        readback_end = self.verify()
                        measurement = point_widths(result, self.machine.domain.planes, 0.)
                        record.update(finished_at=time.time(), point=result.to_dict(),
                                      widths_mm=measurement['widths_mm'], state='observed',
                                      readback_end=readback_end)
                        keys = ('id', 'started_at', 'finished_at', 'point', 'readback_start', 'readback_end')
                        if self.charge_settings:
                            keys += ('charge_windows',)
                        self.export['groups'][0]['windows'].append({k: deepcopy(record[k]) for k in keys})
                        self.save()
                    except Exception as error:
                        record.update(state='interrupted' if isinstance(error, CaptureInterrupted) else 'failed',
                                      error=str(error), finished_at=time.time())
                        raise
                self.verify()
                self.export['capture_status'] = 'completed'
                self.calibration = calibrate_noise(self.export)
                self.check()
                _atomic_json(self.directory/'noise_calibration.json', self.calibration)
                self.state['status'] = 'completed'
            except CaptureInterrupted as error:
                self.state.update(status=str(error), error=str(error))
            except Exception as error:
                self.state.update(status='failed', error=str(error))
            finally:
                if self.state['status'] != 'completed':
                    self.calibration = None
                self.state['elapsed_seconds'] = time.monotonic()-self.started
                self.save()
            return deepcopy(self.state)
