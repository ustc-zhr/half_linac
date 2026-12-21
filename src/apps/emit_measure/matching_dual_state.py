"""Offline checks and round files for HALF QT02/PRF09 dual-state matching."""
from dataclasses import asdict
import json
import math
from pathlib import Path
import uuid

from .matching import Point, check_new_measurement
from .matching_combine import differences, k1_close


COMMON = Point("QL27")
SOURCE = Point("QT02")
SCREEN = "PRF09"
START = Point("QT01")
TARGET = Point("QT06", "exit")
RECONSTRUCTION = "Reconstruction"
SCAN_MAGNET = "Scan magnet"
SCAN_OPTICS = "Scan optics"
MATCHING_ONLY = "Matching only"


def quad_roles(model):
    screen = Point(SCREEN)
    roles = {q: RECONSTRUCTION for q in model.required_quads([COMMON, SOURCE])}
    roles.update({q: SCAN_OPTICS for q in model.required_quads([SOURCE, screen])})
    roles[SOURCE.element] = SCAN_MAGNET
    roles.update({q: MATCHING_ONLY for q in model.required_quads([screen, TARGET])})
    return roles


def supported(model):
    return all(model.names.count(n) == 1 for n in ("QL27", "QT01", "QT02", SCREEN, "QT06")) and (
        model.position(COMMON) < model.position(START) < model.position(SOURCE)
        < model.position(Point(SCREEN)) < model.position(TARGET))


def scan_plane(metadata):
    """Use the operator's selection and require a usable QL27 snapshot for auto-capture."""
    plane = metadata.get("dual_scan_plane")
    if plane not in ("x", "y"):
        raise ValueError("Missing or invalid dual-state scan plane.")
    fields = (metadata.get("model_snapshot") or {}).get("fields", [])
    values = [f.get("value") for f in fields
              if f.get("element_id") == COMMON.element and f.get("field_name") == "K1"]
    if len(values) != 1 or values[0] is None:
        raise ValueError("Expected one QL27 K1 in the scan snapshot.")
    k1 = float(values[0])
    if not math.isfinite(k1):
        raise ValueError("Invalid QL27 K1")
    return plane


def check_source(measurement, plane, previous):
    archive = measurement.provenance.get("archive", {})
    if measurement.point != SOURCE or archive.get("flag") != SCREEN:
        raise ValueError("Load an original QT02 / PRF09 scan.")
    if "dual_scan_plane" in archive and archive["dual_scan_plane"] != plane:
        raise ValueError("Scan plane does not match the selected A/X or B/Y input.")
    restore = archive.get("restore") or {}
    if restore.get("write_completed") is False:
        raise ValueError("QT02 restoration failed. Check the working point and repeat the scan.")
    original = restore.get("requested_k1")
    frozen = measurement.overrides.get(SOURCE.element, {}).get("K1")
    if original is not None and frozen is not None and not k1_close(original, frozen):
        raise ValueError("QT02 restoration target differs from this scan's pre-scan K1.")
    if previous:
        check_new_measurement(measurement, previous.sources)
    k1 = measurement.overrides.get(COMMON.element, {}).get("K1")
    if k1 is not None and previous and plane == "x" and COMMON.element in previous.snapshot_k1:
        if not k1_close(k1, previous.snapshot_k1[COMMON.element]):
            raise ValueError("Reference QL27 changed since the previous round. Check optics or start a new match.")


def check_pair(model, inputs, previous):
    tags = {m.provenance["archive"].get("dual_state_id") for m in inputs.values()}
    if len(tags - {None}) > 1:
        raise ValueError("The two scans belong to different dual-state rounds.")
    roles = quad_roles(model)
    for p, m in inputs.items():
        check_source(m, p, previous)
        missing = [q for q, role in roles.items() if role != MATCHING_ONLY
                   and not (p == "y" and role == SCAN_MAGNET) and "K1" not in m.overrides.get(q, {})]
        if missing:
            raise ValueError(f"{p.upper()} missing K1 · " + ", ".join(missing))
    changed = [n for n in differences(model, inputs)
               if n != COMMON.element and roles.get(n) in (RECONSTRUCTION, SCAN_OPTICS)]
    if changed:
        raise ValueError("A and B must have the same K1 for " + ", ".join(changed))


class DualRound:
    """Use fresh directories even if an archived round is resumed on another branch."""
    def __init__(self, runs, previous=None, parent=None):
        self.number = previous.round_number + 1 if previous else 1
        self.session = parent.session if parent and previous else uuid.uuid4().hex
        self.id = uuid.uuid4().hex
        self.folder = Path(runs)/("dual_state_"+self.session)/f"round_{self.number:02d}_{self.id[:8]}"

    def save(self, name, data):
        self.folder.mkdir(parents=True, exist_ok=True)
        path = self.folder/name
        tmp = path.with_suffix(".tmp")
        tmp.write_text(json.dumps(data, indent=2, allow_nan=False), encoding="utf-8")
        tmp.replace(path)

    def save_input(self, plane, m):
        self.save("A_X.json" if plane == "x" else "B_Y.json", asdict(m))

    def save_combined(self, measurement):
        measurement.provenance["dual_state"] = dict(session=self.session, round=self.number, id=self.id)
        for p, m in measurement.provenance["combination"]["inputs"].items():
            self.save("A_X.json" if p == "x" else "B_Y.json", m)
        self.save("combined.json", asdict(measurement))
