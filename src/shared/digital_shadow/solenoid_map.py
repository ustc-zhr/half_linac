"""Generate the HALF type-3 IMPACT-T field from five coil currents or signed axial peaks."""

from math import isfinite
from pathlib import Path
from tempfile import NamedTemporaryFile

import numpy as np

from half_linac.src.shared.machine_profile import load_profile
from half_linac.src.shared.machine_profile.loader import machine_root
from half_linac.src.shared.machine_profile.resolver import resolve_channel
from half_linac.src.shared.machine_state import SampleQuality, StateClass, matches_replay_profile
from half_linac.src.shared.solenoid_calibration import default_calibration_path, load_calibrations

from .models import timestamp
from .session import file_digest


MAP_NAME = "1T2.T7"
FIELD_DIR = machine_root("half") / "field_maps" / "solenoid"
# Nominal centers in beamline coordinates (cm), as in CombineSolenoid.m.
COILS = {
    "SS01": ("SHORT3.T7", 40), "SS02": ("SHORT3.T7", 92), "SM01": ("MIDDLE3.T7", 131),
    "SL01-1": ("MIDDLE3.T7", 324), "SL01-2": ("MIDDLE3.T7", 365),
}
HALF_LENGTH_CM = {"SHORT3.T7": 20, "MIDDLE3.T7": 100}


def snapshot_currents(snapshot):
    """Extract only the five named real-profile readbacks from an offline snapshot."""
    profile = load_profile("half")
    if (snapshot.machine_id != "half" or snapshot.backend != "real"
            or snapshot.capture_status not in ("complete", "partial")
            or not matches_replay_profile(profile, snapshot)):
        raise ValueError("Expected a saved HALF real-profile snapshot with matching channel definitions")
    started, finished = timestamp(snapshot.capture_started_at), timestamp(snapshot.capture_finished_at)
    entries = {entry.key: entry for entry in snapshot.entries}
    currents = {}
    for name in COILS:
        key = f"{name}/current_readback"
        entry = entries.get(key)
        if (entry is None or entry.pv_name != resolve_channel(profile, name, "current_readback", "real")
                or entry.state_class != StateClass.READBACK or entry.quality != SampleQuality.OK
                or entry.native_count != 1 or entry.value_type not in ("number", "integer")
                or (entry.alarm_severity or 0) != 0 or (entry.unit or "").strip() != "A"
                or entry.source_timestamp is None or not isfinite(entry.source_timestamp)
                or entry.source_timestamp > finished or not entry.received_at
                or not started <= timestamp(entry.received_at) <= finished):
            raise ValueError(f"{key}: expected a valid timestamped scalar readback in A")
        currents[name] = entry.value
    return currents


def validate_currents(currents_a):
    if not isinstance(currents_a, dict) or set(currents_a) != COILS.keys():
        raise ValueError(f"Supply one offline current in A for each coil: {', '.join(COILS)}")
    for name, current in currents_a.items():
        if isinstance(current, bool) or not isinstance(current, (int, float)) or not isfinite(current):
            raise ValueError(f"{name}: expected a finite current in A")


def coil_settings(currents_a):
    validate_currents(currents_a)
    calibration = load_calibrations()
    settings = {}
    for name, (template, center) in COILS.items():
        current = currents_a[name]
        curve = calibration.calibrations[name]
        low, high = curve.current_range
        if not low <= current <= high:
            raise ValueError(f"{name}: {current:g} A is outside the measured range [{low:g}, {high:g}] A")
        settings[name] = {"current_a": current, "peak_t": curve.peak_from_current(current),
                          "template": template, "center_cm": center}
    return settings


def _load_shapes():
    shapes, hashes = {}, {}
    for name, half_length in HALF_LENGTH_CM.items():
        path = FIELD_DIR / name
        hashes[name] = file_digest(path)
        with path.open("rb") as stream:
            radial = tuple(map(float, stream.readline().split()))
            axial = tuple(map(float, stream.readline().split()))
            if radial != (0, 1.5, 150) or axial != (-half_length, half_length, 200 * half_length):
                raise ValueError(f"{name}: unexpected HALF field grid")
            data = np.loadtxt(stream)
        nz = 200 * half_length + 1
        if data.shape != (nz * 151, 2) or not np.isfinite(data).all():
            raise ValueError(f"{name}: invalid Br/Bz samples")
        field = data.reshape(nz, 151, 2)
        peak = field[:, 0, 1].max()
        if peak <= 0:
            raise ValueError(f"{name}: expected a positive on-axis Bz peak")
        # Normalize on the original grid before selecting every other z plane.
        shapes[name] = field[::2] / peak
    return shapes, hashes


def field_blocks(settings, shapes):
    """Yield z-major Br/Bz in tesla, with the P0 radial edge extension."""
    radius_index = np.minimum(np.arange(311), 150)
    for start in range(0, 25501, 256):
        stop = min(start + 256, 25501)
        block = np.zeros((stop - start, 151, 2))
        for coil in settings.values():
            name = coil["template"]
            shape = shapes[name]
            # The type-3 card starts at -10 cm; local dz is 0.02 cm.
            first = (coil["center_cm"] - HALF_LENGTH_CM[name] + 10) * 50
            lo, hi = max(start, first), min(stop, first + len(shape))
            if lo < hi:
                block[lo - start:hi - start] += coil["peak_t"] * shape[lo - first:hi - first]
        yield block[:, radius_index, :]


def write_solenoid_map(path, currents_a):
    """Replace only the requested job-local map after a complete write."""
    calibration_hash = file_digest(default_calibration_path())
    settings = coil_settings(currents_a)
    if calibration_hash != file_digest(default_calibration_path()):
        raise ValueError("Solenoid calibration changed while mapping currents")
    return {**_write_field_map(path, settings), "source": "offline supplied currents",
            "polarity": "P0 positive field convention", "calibration_sha256": calibration_hash}


def write_peak_field_map(path, settings):
    """Apply the five signed axial peaks directly, using the same normalized Br/Bz grids."""
    return {**_write_field_map(path, settings), "source": "snapshot B setpoints",
            "polarity": "signed along beam +z"}


def _write_field_map(path, settings):
    shapes, hashes = _load_shapes()
    path = Path(path)
    stream = NamedTemporaryFile(dir=path.parent, prefix=".solenoid-", delete=False)
    temporary = Path(stream.name)
    try:
        with stream:
            stream.write(b"0 3.1 310\n0 510 25500\n")
            for block in field_blocks(settings, shapes):
                np.savetxt(stream, block.reshape(-1, 2), fmt="%.8e")
        map_hash = file_digest(temporary)
        temporary.replace(path)
    finally:
        temporary.unlink(missing_ok=True)
    return {"map": path.name, "map_sha256": map_hash, "coils": settings, "template_sha256": hashes}
