"""Single point boundary used by study callers. No device construction or PV access."""
from copy import deepcopy
import time

from .archive import artifact
from .evaluate import window_record


def capture(machine, request, check, directory):
    """Use the existing acquire(current, k1, id, check, directory) interface.

    Callers own preflight, the journal, retry limits and verified restoration.
    Do not manufacture camera source IDs from local receipt times or file names.
    """
    check()
    start = time.time()
    before = time.monotonic_ns()
    receipts = []

    def on_image_received():
        receipts.append((time.time(), time.monotonic_ns()))

    # The callback is only supported by the shared framework adapter.
    options = {"on_image_received": on_image_received} if getattr(machine, "backend", None) == "vm" else {}
    raw = machine.acquire(request["current_a"], request["k1"], request["window_id"],
                          check, directory, **options)
    interval = [start, time.time()]
    elapsed = time.monotonic_ns() - before
    snapshot = machine.snapshot()
    if hasattr(machine, "device") and hasattr(machine.device, "readback"):
        snapshot = dict(snapshot, current_readback_a=list(machine.device.readback()))
    meta = deepcopy(raw.get("metadata", {}))
    if options:
        if len(receipts) != len(meta.get("frames", [])):
            raise ValueError("Ambiguous image receipt association")
        for frame, (utc, mono) in zip(meta["frames"], receipts):
            frame["received_at"] = utc
            frame["received_monotonic_ns"] = mono
    refs = []
    for frame in meta.get("frames", []):
        if frame.get("raw_path"):
            ref = artifact(directory, frame["raw_path"])
            frame["raw_path"] = ref["path"]
            refs.append(ref)
    return window_record(**request, measurement=dict(raw, metadata=meta),
                         acquisition_interval_s=interval, elapsed_ns=elapsed,
                         readback=snapshot, artifacts=refs)
