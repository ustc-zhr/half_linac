"""Batch Channel Access operations for scalar AO snapshots."""
from __future__ import annotations

import math
import time
from collections.abc import Callable, Sequence
from threading import Event

from epics import ca


_CONNECTION_TIMEOUT = 3.0
_READ_TIMEOUT = 3.0
_WRITE_TIMEOUT = 5.0
_WRITE_BATCH_SIZE = 16


def transfer_snapshot(
    entries: Sequence[tuple[str, str]],
    *,
    values: Sequence[float] | None = None,
    rel_tol: float = 0.0,
    abs_tol: float = 0.0,
    progress: Callable[[str], None],
    interrupted: Callable[[], bool],
) -> list[float]:
    """Read all entries, or restore verified batches from validated values."""
    labels = [f"{label} ({pv_name})" for label, pv_name in entries]
    total = len(entries)
    if values is not None and len(values) != total:
        raise ValueError("Incomplete AO restore")

    def check_interruption() -> None:
        if interrupted():
            raise RuntimeError("Operation interrupted")

    check_interruption()
    ca.use_initial_context()
    progress(f"Connecting to {total} AO parameters…")
    # CA caches these channels in the initial context. Keep them available
    # for the next snapshot and for the app's monitors.
    channels = [ca.create_channel(pv_name, connect=False) for _, pv_name in entries]
    ca.flush_io()
    deadline = time.monotonic() + _CONNECTION_TIMEOUT
    while not all(ca.isConnected(channel) for channel in channels):
        check_interruption()
        remaining = deadline - time.monotonic()
        if remaining <= 0:
            break
        ca.poll(evt=min(0.01, remaining), iot=0.001)

    errors = {}
    for index, channel in enumerate(channels):
        if not ca.isConnected(channel):
            errors[index] = "AO connection timed out"
        elif not ca.read_access(channel):
            errors[index] = "AO read access denied"
        elif values is not None and not ca.write_access(channel):
            errors[index] = "AO write access denied"
    if errors:
        suffix = "\nNo writes were started." if values is not None else ""
        raise RuntimeError(
            f"AO connection/access check failed.{suffix}\n\n{_format_errors(labels, errors)}"
        )

    check_interruption()
    if values is None:
        progress(f"Reading {total} AO parameters…")
        actual, errors = _read_batch(dict(enumerate(channels)))
        check_interruption()
        if errors:
            raise RuntimeError(f"AO snapshot read failed.\n\n{_format_errors(labels, errors)}")
        return [actual[index] for index in range(total)]

    completed = []
    for start in range(0, total, _WRITE_BATCH_SIZE):
        end = min(start + _WRITE_BATCH_SIZE, total)
        if interrupted():
            raise RuntimeError(
                f"Operation interrupted.\n\n{_restore_details(labels, completed, {}, start)}"
            )
        progress(f"Restoring AO parameters {start + 1}–{end} of {total}…")
        errors = _write_batch(channels, values, start, end)
        progress(f"Verifying AO parameters {start + 1}–{end} of {total}…")
        actual, read_errors = _read_batch(
            {index: channels[index] for index in range(start, end) if index not in errors}
        )
        errors.update(read_errors)
        for index, value in actual.items():
            if math.isclose(value, values[index], rel_tol=rel_tol, abs_tol=abs_tol):
                completed.append(index)
            else:
                errors[index] = (
                    f"AO verification failed: expected {values[index]:.12g}, got {value:.12g}"
                )
        if errors:
            raise RuntimeError(
                "AO restore failed. Some writes in this batch may have taken effect "
                f"but are not confirmed.\n\n{_restore_details(labels, completed, errors, end)}"
            )
    return []


def _read_batch(channels):
    actual, errors = {}, {}
    for index, channel in channels.items():
        try:
            if not ca.isConnected(channel):
                raise RuntimeError("AO disconnected")
            ca.get(channel, wait=False, timeout=0)
        except Exception as exc:
            errors[index] = str(exc)
    if len(errors) != len(channels):
        ca.flush_io()
    deadline = time.monotonic() + _READ_TIMEOUT
    for index, channel in channels.items():
        if index in errors:
            continue
        try:
            if not ca.isConnected(channel):
                raise RuntimeError("AO disconnected")
            raw_value = ca.get_complete(
                channel, timeout=max(0.0, deadline - time.monotonic())
            )
            if raw_value is None:
                raise RuntimeError("AO read did not complete")
            value = float(raw_value)
            if not math.isfinite(value):
                raise RuntimeError("AO read returned a non-finite value")
            actual[index] = value
        except Exception as exc:
            errors[index] = str(exc)
    return actual, errors


def _write_batch(channels, values, start, end):
    pending, errors = {}, {}
    for index in range(start, end):
        event = Event()
        try:
            status = ca.put(
                channels[index], values[index], wait=False, timeout=0,
                callback=lambda event=event, **_kwargs: event.set(),
            )
            if status != 1:
                raise RuntimeError("AO write did not complete")
            pending[index] = event
        except Exception as exc:
            errors[index] = str(exc)
    ca.flush_io()
    deadline = time.monotonic() + _WRITE_TIMEOUT
    for index, event in pending.items():
        if not event.wait(max(0.0, deadline - time.monotonic())):
            errors[index] = "AO write completion timed out"
    return errors


def _format_errors(labels, errors):
    return "\n".join(f"{labels[index]}: {errors[index]}" for index in sorted(errors))


def _restore_details(labels, completed, errors, next_index):
    verified = "\n".join(labels[index] for index in completed)
    unexecuted = "\n".join(labels[next_index:])
    return (
        f"Completed ({len(completed)}):\n{verified or 'None'}\n\n"
        f"Unconfirmed ({len(errors)}):\n{_format_errors(labels, errors) or 'None'}\n\n"
        f"Not executed:\n{unexecuted or 'None'}"
    )
