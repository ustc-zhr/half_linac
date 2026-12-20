"""Deterministic test double with synthetic coordinates, widths, frames and clocks."""
from copy import deepcopy

import numpy as np

from .evaluate import FRAMES, MONITORS, ScanSpec
from .r0 import Plan


def demo_plan():
    grid = tuple(i/10-1. for i in range(21))
    scan = ScanSpec((400., 390.), grid, 50., tuple((1., k) for k in grid))
    return Plan(scan, ((0., 0., 0.), (.1, .2, .3), (-.2, -.3, .1)),
                ((-1., 1.),)*3, (0, 10, 20), .001, 600.)


class DemoMachine:
    """Matches the injected snapshot/acquire/restore contract. No PV implementation."""
    backend = "fake"
    shape = (48, 64)

    def __init__(self):
        self.calls = self.restores = 0
        self.state = dict(current_a=[0., 0., 0.], current_readback_a=[0., 0., 0.],
                          scan_k1=0., quad_current_a=0., quad_readback_a=0., exposure=1.)
        self.y, self.x = np.indices(self.shape)

    def snapshot(self):
        return deepcopy(self.state)

    def verify_snapshot(self, expected):
        if self.state != expected:
            raise RuntimeError("Snapshot mismatch")
        return self.snapshot()

    def prepare(self, initial, directory):
        self.verify_snapshot(initial)
        (directory / "frames").mkdir()

    def acquire(self, current, k1, measurement_id, check, directory):
        check()
        self.calls += 1
        self.state.update(current_a=list(current), current_readback_a=list(current), scan_k1=k1,
                          quad_current_a=k1, quad_readback_a=k1)
        frames, windows = [], {k: dict(samples=[], completed=True) for k in MONITORS}
        for j in range(FRAMES):
            check()
            event = self.calls*FRAMES + j
            stamp = float(event)
            for i, key in enumerate(MONITORS):
                windows[key]["samples"].append(dict(
                    value=.420-i*.01, status="valid", event_id=event,
                    source_timestamp=stamp+i*.002, received_at=stamp+.03+i*.002))
            width = ((1+k1*k1)**.5*(1+current[0])*(1+j*.003)*(1+self.calls*1e-5))
            image = 1000*np.exp(-.5*(((self.x-32)/(width*4))**2+((self.y-24)/4)**2))
            path = directory / "frames" / f"{measurement_id}-{j}.npz"
            np.savez_compressed(path, raw=image.astype("uint16"))
            frames.append(dict(sigx=width, frame_id=event, event_id=event, raw_path=str(path),
                               source_timestamp=stamp+.01, received_at=stamp+.05,
                               quality=dict(x=dict(usable=True))))
        return dict(metadata=dict(ict1_window_id=measurement_id, frames=frames,
                                  k1=k1, freshness="synthetic"), charge_windows=windows)

    def restore(self, initial):
        self.restores += 1
        self.state = deepcopy(initial)

    def verify_restored(self, initial):
        return self.verify_snapshot(initial)
