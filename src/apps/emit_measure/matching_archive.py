"""Readable matching run names and derived round summaries. No control access."""
from dataclasses import asdict
from datetime import datetime
import json
from pathlib import Path
from uuid import UUID, uuid4

from .matching_execution import save_execution


def session_folder(runs, start, target, mode, identifier):
    segment = "".join(ch if ch.isalnum() or ch in "_-" else "_" for ch in f"{start}-{target}")
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    return Path(runs) / "matching" / f"{stamp}_{segment}_{mode}_{identifier[:8]}"


def round_folder(session, number, identifier):
    return session / f"round_{number:02d}_{datetime.now():%H%M%S}_{identifier[:8]}"


class StandardRounds:
    """Keep an in-memory chain only. A new branch never writes into the loaded archive."""
    def __init__(self):
        self.folder = self.segment = self.previous = self.record_id = self.measurement = None

    def for_result(self, runs, result):
        request = result.request
        measurement = request["measurement"]
        segment = (runs, measurement["line"], result.start["element"], request["target"]["element"])
        previous = (request.get("previous") or {}).get("record_id")
        if self.segment != segment or not (
            result.record_id == self.record_id or
            (previous == self.previous and self.measurement == measurement)
        ):
            if self.segment == segment and previous and previous == self.record_id:
                session = self.folder.parent
            else:
                session = session_folder(runs, *segment[2:], "Standard", uuid4().hex)
            self.folder = round_folder(session, result.round_number, uuid4().hex)
        self.segment, self.previous = segment, previous
        self.record_id, self.measurement = result.record_id, measurement
        return self.folder


def suggestion_path(folder):
    name = f"matching_{datetime.now():%H%M%S_%f}"
    path = folder / (name + ".json")
    while path.exists():
        path = folder / f"{name}_{uuid4().hex[:8]}.json"
    return path


def journal_path(runs, identifier, *, reading=False):
    identifier = UUID(hex=identifier).hex
    path = Path(runs) / "matching" / "executions" / identifier / "execution.json"
    if reading and not path.exists():
        return Path(runs) / ("matching_execution_" + identifier) / "execution.json"
    return path


def _summary(folder):
    path = folder / "summary.json"
    if path.is_file():
        info = json.loads(path.read_text(encoding="utf-8"))
        if (not isinstance(info, dict) or info.get("schema") != "matching_round_v1"
                or not isinstance(info.get("suggestions"), dict)):
            raise ValueError(f"Invalid matching round summary in {folder}")
        return info
    return {"schema": "matching_round_v1", "status": "collecting", "suggestions": {}}


def scan_reference(measurement):
    scan = measurement.get("provenance", {}).get("archive") or {}
    return {key: scan[key] for key in ("scan_archive", "dual_scan_id", "created_at", "quad", "flag")
            if scan.get(key)}


def summarize_dual(round_, name, data, start, target):
    folder = round_.folder
    info = _summary(folder)
    info.update(mode="DualXY", session=round_.session, round=round_.number, round_id=round_.id,
                start=start.element, target=f"{target.element} {target.edge}")
    if name in ("A_X.json", "B_Y.json"):
        info.setdefault("scans", {})[name[0]] = scan_reference(data)
    elif name == "combined.json" and not info["suggestions"]:
        info["status"] = "reconstructed"
    elif name == "comparison.json":
        info["comparison"] = dict(record_id=data.get("record_id"), basis=data.get("basis"),
                                  bmag={p: v.get("bmag") for p, v in data["planes"].items()})
    save_execution(folder / "summary.json", info)


def summarize_result(path, result, comparison):
    info = _summary(path.parent)
    req = result.request
    measurement = req["measurement"]
    target = req["target"]
    info.update(round=result.round_number, line=measurement["line"], machine=measurement["machine"],
                backend=measurement["backend"], start=result.start["element"],
                target=f"{target['element']} {target['edge']}", latest_matching=path.name,
                previous_record_id=(req.get("previous") or {}).get("record_id"))
    info.setdefault("mode", "Standard")
    if info["status"] in ("collecting", "reconstructed"):
        info["status"] = "calculated"
    entry = dict(record_id=result.record_id, created_at=result.created_at, status=result.status,
                 step_fraction=req.get("step_fraction", 1.),
                 target_mode="Custom" if req.get("target_twiss") is not None else "Design",
                 target_twiss={p: asdict(t) for p, t in result.target_twiss.items()},
                 before_bmag=result.diagnostics.get("before_bmag"),
                 predicted_bmag=result.diagnostics["after_bmag"])
    if comparison:
        entry["recheck_bmag"] = {p: v.get("bmag") for p, v in comparison["planes"].items()}
    info["suggestions"][path.name] = entry
    save_execution(path.parent / "summary.json", info)


def record_execution(runs, record, current=None):
    """Mirror a completed operation, including a later restore, into its original round."""
    path = current
    if record.get("matching_file"):
        root = (Path(runs) / "matching").resolve()
        path = (root / record["matching_file"]).resolve()
        if not path.is_relative_to(root) or not path.name.startswith("matching_"):
            raise ValueError("Invalid matching archive reference")
    if not path or not path.is_file():
        return
    folder = path.parent
    info = _summary(folder)
    if info["suggestions"].get(path.name, {}).get("record_id") != record["record_id"]:
        raise ValueError("Execution does not match the saved suggestion")
    # A preflight with no attempted writes must not displace an actual application.
    if not record.get("attempted") and info.get("executed_matching"):
        return
    save_execution(folder / "execution.json", record)
    info.update(status=record["status"], execution_id=record["execution_id"])
    if record.get("attempted"):
        info["executed_matching"] = path.name
    info["applied_matching"] = path.name if record["status"] == "applied" else None
    save_execution(folder / "summary.json", info)


def resolve_suggestion(path):
    """A summary is a file selector only. Always load and validate the original result."""
    path = Path(path)
    if path.name != "summary.json":
        return path
    info = json.loads(path.read_text(encoding="utf-8"))
    if info.get("schema") != "matching_round_v1":
        return path  # A manually exported matching result can also be named summary.json.
    name = info.get("applied_matching") or info.get("latest_matching")
    if (not name or Path(name).name != name or not name.startswith("matching_")
            or not name.endswith(".json")):
        raise ValueError("This round has no saved matching suggestion")
    suggestion = path.with_name(name)
    expected = info["suggestions"][name]["record_id"]
    saved = json.loads(suggestion.read_text(encoding="utf-8"))
    if saved["result"]["record_id"] != expected:
        raise ValueError("Round summary and suggestion disagree")
    if info.get("applied_matching"):
        execution = json.loads(path.with_name("execution.json").read_text(encoding="utf-8"))
        if (execution.get("record_id") != expected or execution.get("status") != "applied"
                or execution.get("execution_id") != info.get("execution_id")):
            raise ValueError("Round summary and execution disagree. Open the matching file directly.")
    return suggestion
