from __future__ import annotations

import sys
from importlib import import_module
from pathlib import Path
from typing import Callable, Optional, Protocol

from PyQt5.QtCore import QThread

try:
    from ..workers.engine_worker import EngineWorker
except ImportError:  # pragma: no cover - local script fallback
    CURRENT_DIR = Path(__file__).resolve().parent
    GUI_ROOT = CURRENT_DIR.parent
    for path in (GUI_ROOT, GUI_ROOT / "workers"):
        if str(path) not in sys.path:
            sys.path.insert(0, str(path))
    from engine_worker import EngineWorker


class RunSessionEvents(Protocol):
    def on_session_log(self, message: str) -> None: ...

    def on_session_warning(self, message: str) -> None: ...

    def on_session_status(self, payload: dict) -> None: ...

    def on_session_evaluation(self, payload: dict) -> None: ...

    def on_session_finished(self, payload: dict) -> None: ...

    def on_session_error(self, message: str) -> None: ...


class RunSession:
    def __init__(self, parent, *, on_idle: Callable[[], None] | None = None) -> None:
        self.parent = parent
        self._on_idle = on_idle
        self._thread: Optional[QThread] = None
        self._worker: Optional[EngineWorker] = None

    @property
    def worker(self) -> Optional[EngineWorker]:
        return self._worker

    @property
    def thread(self) -> Optional[QThread]:
        return self._thread

    def is_running(self) -> bool:
        return self._thread is not None and self._thread.isRunning()

    def has_worker(self) -> bool:
        return self._worker is not None

    def cleanup_if_idle(self) -> None:
        if self.is_running():
            return
        self._worker = None
        self._thread = None

    def request_pause(self) -> None:
        if self._worker is not None:
            self._worker.request_pause()

    def request_resume(self) -> None:
        if self._worker is not None:
            self._worker.request_resume()

    def request_stop(self) -> None:
        if self._worker is not None:
            self._worker.request_stop()

    def request_abort_restore(self) -> None:
        if self._worker is not None:
            self._worker.request_abort_restore()

    def start(self, task: dict, *, events: RunSessionEvents) -> None:
        self.cleanup_if_idle()
        if self.is_running():
            raise RuntimeError("Run session is already active.")

        # With PyTorch 2.12, first importing torch in a transient QThread can
        # abort the process during thread-local cleanup after GP fitting.
        if str(task.get("algorithm", "")).strip().lower() != "rcds":
            try:
                import_module("torch")
            except Exception as exc:
                events.on_session_error(f"PyTorch initialization failed: {exc}")
                if self._on_idle is not None:
                    self._on_idle()
                return

        thread = QThread(self.parent)
        worker = EngineWorker(task)
        worker.moveToThread(thread)

        self._connect_worker_signals(worker, thread, events)

        self._thread = thread
        self._worker = worker
        thread.start()

    def _connect_worker_signals(
        self,
        worker: EngineWorker,
        thread: QThread,
        events: RunSessionEvents,
    ) -> None:
        thread.started.connect(worker.run)
        worker.sig_log.connect(events.on_session_log)
        worker.sig_warning.connect(events.on_session_warning)
        worker.sig_status.connect(events.on_session_status)
        worker.sig_evaluation.connect(events.on_session_evaluation)
        worker.sig_finished.connect(events.on_session_finished)
        worker.sig_error.connect(events.on_session_error)

        worker.sig_finished.connect(thread.quit)
        worker.sig_error.connect(lambda _msg: thread.quit())
        thread.finished.connect(worker.deleteLater)
        thread.finished.connect(thread.deleteLater)
        thread.finished.connect(self._clear_finished_session)
        if self._on_idle is not None:
            thread.finished.connect(self._on_idle)

    def _clear_finished_session(self) -> None:
        self._worker = None
        self._thread = None
