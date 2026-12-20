"""One append-only journal per attempt. No device imports or automatic recovery."""
from datetime import datetime, timezone
import hashlib
import json
import math
import os
from pathlib import Path
import time


def encode(data):
    return json.dumps(data, allow_nan=False, ensure_ascii=False, sort_keys=True,
                      separators=(",", ":")).encode("utf-8")


def _raw_json(value):
    """Keep anomalous numeric samples visible without emitting non-standard JSON."""
    if isinstance(value, dict):
        return {k: _raw_json(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_raw_json(v) for v in value]
    if isinstance(value, float) and not math.isfinite(value):
        return str(value)
    return value


def digest(path):
    with path.open("rb") as stream:
        h = hashlib.sha256()
        for block in iter(lambda: stream.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def artifact(directory, path):
    root = Path(directory).resolve()
    path = Path(path).resolve()
    relative = path.relative_to(root)
    return dict(path=relative.as_posix(), sha256=digest(path))


class Journal:
    """Persist intent before motion. A failed or torn append cannot publish a complete run."""
    def __init__(self, directory, config):
        self.root = Path(directory).resolve()
        self.root.mkdir(parents=True, exist_ok=False)
        self.path = self.root / "events.jsonl"
        self.seq = 0
        self.sealed = False
        self.failed = False
        self.record("start", schema="half_paired_study_v1", config=config)

    def record(self, kind, **data):
        if self.sealed or self.failed:
            raise ValueError("Journal closed after completion or a failed write")
        event = dict(seq=self.seq, kind=kind, utc=datetime.now(timezone.utc).isoformat(),
                     monotonic_ns=time.monotonic_ns(), data=data)
        try:
            line = encode(_raw_json(event)) + b"\n"
            with self.path.open("ab") as f:
                f.write(line)
                f.flush()
                os.fsync(f.fileno())
        except Exception:
            self.failed = True  # Do not publish a checksum after a missing append.
            raise
        self.seq += 1

    def seal(self, result):
        self.record("finish", **result)
        self.sealed = True
        with (self.root / "events.sha256").open("x", encoding="ascii") as f:
            f.write(digest(self.path) + "\n")


def replay(directory):
    """Verify ordering, intent/result association and referenced frame bytes."""
    root = Path(directory).resolve()
    path = root / "events.jsonl"
    if not (root / "events.sha256").is_file():
        raise ValueError("Unsealed attempt: inspect original journal before recovery")
    if digest(path) != (root / "events.sha256").read_text(encoding="ascii").strip():
        raise ValueError("Journal checksum mismatch")
    events, seen = [], set()
    pending = None
    with path.open("rb") as stream:
        for index, line in enumerate(stream):
            if not line.endswith(b"\n"):
                raise ValueError("Incomplete journal line")
            e = json.loads(line)
            kind, data = e["kind"], e["data"]
            if (e["seq"] != index or (kind == "start") != (index == 0)
                    or events and (events[-1]["kind"] == "finish"
                                   or e["monotonic_ns"] < events[-1]["monotonic_ns"])):
                raise ValueError("Invalid event sequence")
            if kind == "request":
                if pending or data["window_id"] in seen:
                    raise ValueError("Duplicate or unfinished request")
                pending = data["window_id"]
                seen.add(pending)
            elif kind in ("window", "failure"):
                if not pending or pending != data["window_id"]:
                    raise ValueError("Window does not match request")
                pending = None
            for ref in data.get("artifacts", []):
                target = (root / ref["path"]).resolve()
                if not target.is_relative_to(root) or not target.is_file() or digest(target) != ref["sha256"]:
                    raise ValueError("Missing or changed artifact: " + ref["path"])
            events.append(e)
    if (not events or events[0]["data"]["schema"] != "half_paired_study_v1"
            or events[-1]["kind"] != "finish" or pending):
        raise ValueError("Incomplete or unknown study")
    return events
