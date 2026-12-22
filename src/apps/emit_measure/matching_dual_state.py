"""Offline checks and round files for HALF QT02/PRF09 dual-state matching."""
from copy import deepcopy
from dataclasses import asdict
import logging
import math
import uuid

from .matching_archive import round_folder, session_folder, summarize_dual
from .matching_execution import save_execution
from .matching import Point, check_new_measurement, compare_measurement
from .matching_combine import differences, k1_close, manual_k1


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


def applied_point(model, result, record):
    """Accept only the complete, verified execution of this particular suggestion."""
    if not record or record.get("status") != "applied" or record.get("record_id") != result.record_id:
        return None
    m = result.request["measurement"]
    names = model.required_quads([START, TARGET])
    if (record.get("machine") != m["machine"] or record.get("backend") != m["backend"]
            or result.start != asdict(START) or result.request["target"] != asdict(TARGET)
            or record.get("model_fingerprint") != model.fingerprint
            or result.model["fingerprint"] != model.fingerprint
            or m["line"] != model.backend.line_name or record.get("restored") or record.get("errors")
            or record.get("attempted") != names or record.get("verified") != names
            or set(result.magnets) != set(names) or set(record.get("targets", {})) != set(names)):
        return None
    values = {COMMON.element: m["overrides"].get(COMMON.element, {}).get("K1")}
    for q in names:
        value = record.get("verified_k1", {}).get(q)
        if (value is None or not math.isfinite(value)
                or not k1_close(value, result.magnets[q]["suggested"])
                or not k1_close(value, record["targets"][q]["suggested"])):
            return None
        values[q] = float(value)
    if any(v is None or not math.isfinite(v) for v in values.values()):
        return None
    return dict(source="applied", k1=values, record_id=result.record_id,
                execution_id=record["execution_id"], round=result.round_number,
                captured_at=record.get("updated_at"))


def check_working_point(model, scan, point):
    """QT02 is downstream of the reconstructed entrance. Other known settings must agree."""
    for q, role in quad_roles(model).items():
        frozen = scan.overrides.get(q, {}).get("K1")
        if role == SCAN_MAGNET or (role == MATCHING_ONLY and frozen is None):
            continue
        actual = point["k1"].get(q)
        if actual is None or frozen is None or not k1_close(actual, frozen):
            raise ValueError(f"{q} differs from the A snapshot. Check the working point and scans.")


def matching_input(model, scan, point):
    """Keep both scan inputs intact, including the original A pre-scan QT02."""
    result = deepcopy(scan)
    if point:
        check_working_point(model, scan, point)
        manual = manual_k1(scan)
        for q, value in point["k1"].items():
            result.overrides.setdefault(q, {})["K1"] = value
            manual.pop(q, None)
        result.provenance["manual_k1"] = manual
        result.provenance["working_point"] = deepcopy(point)
    return result


def compare_optics(model, previous, measurement, applied, tolerance):
    """Compare at verified K1 even when a different QT02 is being tried for optimization."""
    scan = measurement.provenance["combination"]["inputs"]["x"]["overrides"]
    scan_k1 = scan[SOURCE.element]["K1"]
    reference = deepcopy(measurement)
    if applied:
        if applied["record_id"] != previous.record_id:
            raise ValueError("Execution belongs to another suggestion")
        for q, value in applied["k1"].items():
            if q != SOURCE.element and not k1_close(reference.overrides[q]["K1"], value):
                raise ValueError(f"{q} differs from the previous execution. Check the working point.")
            reference.overrides[q]["K1"] = value
        reference.provenance["working_point"] = deepcopy(applied)
        reference.provenance.get("manual_k1", {}).pop(SOURCE.element, None)
    comparison = compare_measurement(model, previous, reference, tolerance)
    comparison["basis"] = "applied" if applied else "working"
    comparison["record_id"] = previous.record_id
    comparison["reference_k1"] = comparison["executed_k1"]
    if not applied:
        # A manually supplied or captured reference is not proof of execution.
        comparison["executed_k1"] = {}
        comparison["executed_minus_suggested"] = {}
    diagnostic = comparison
    if reference.overrides[SOURCE.element]["K1"] != scan_k1:
        reference.overrides[SOURCE.element]["K1"] = scan_k1
        diagnostic = compare_measurement(model, previous, reference, tolerance)
    comparison["scan_optics"] = dict(qt02=scan_k1, planes=diagnostic["planes"])
    return comparison


class DualRound:
    """Use fresh directories even if an archived round is resumed on another branch."""
    def __init__(self, runs, previous=None, parent=None):
        self.number = previous.round_number + 1 if previous else 1
        self.session = parent.session if parent and previous else uuid.uuid4().hex
        self.id = uuid.uuid4().hex
        session = parent.folder.parent if parent and previous else session_folder(
            runs, START.element, TARGET.element, "DualXY", self.session)
        self.folder = round_folder(session, self.number, self.id)
        self.applied = None
        self.captured = None

    @property
    def working_point(self):
        return self.captured or self.applied

    def save(self, name, data):
        save_execution(self.folder / name, data)
        try:
            summarize_dual(self, name, data, START, TARGET)
        except (OSError, ValueError, KeyError, TypeError, AttributeError) as exc:
            # The derived index must never prevent using a successfully saved scan.
            logging.getLogger(__name__).warning("Cannot update %s/summary.json: %s", self.folder, exc)

    def save_input(self, plane, m):
        self.save("A_X.json" if plane == "x" else "B_Y.json", asdict(m))

    def save_point(self, point):
        self.save("working_point.json", dict(point, round_id=self.id,
                                            captured=self.captured, applied=self.applied))

    def save_combined(self, measurement):
        measurement.provenance["dual_state"] = dict(session=self.session, round=self.number, id=self.id)
        for p, m in measurement.provenance["combination"]["inputs"].items():
            self.save("A_X.json" if p == "x" else "B_Y.json", m)
        self.save("combined.json", asdict(measurement))
