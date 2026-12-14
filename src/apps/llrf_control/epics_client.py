from __future__ import annotations

from contextlib import nullcontext

import epics
from PyQt5.QtCore import QObject, QThread, pyqtSignal

from half_linac.src.shared.ao_snapshot_io import transfer_snapshot
from half_linac.src.shared.machine_profile import EnergyControlLock

from .profile_runtime import LlrfGroup


class LlrfMonitor(QObject):
    value_changed = pyqtSignal(str, object)
    connection_changed = pyqtSignal(str, bool)

    def __init__(self, parent: QObject | None = None) -> None:
        super().__init__(parent)
        self._pvs: dict[str, epics.PV] = {}
        self._generation = 0

    def bind(self, group: LlrfGroup) -> None:
        self.close()
        generation = self._generation
        for quantity in group.quantities.values():
            for field, pv_name in (
                (quantity.set_channel, quantity.setpoint_pv),
                (quantity.readback_channel, quantity.readback_pv),
            ):
                self._pvs[field] = epics.PV(
                    pv_name,
                    auto_monitor=True,
                    callback=self._value_callback(field, generation),
                    connection_callback=self._connection_callback(field, generation),
                )

    def close(self) -> None:
        self._generation += 1
        for pv in self._pvs.values():
            try:
                pv.clear_callbacks()
                pv.disconnect()
            except Exception:
                pass
        self._pvs.clear()

    def _value_callback(self, field: str, generation: int):
        def callback(value=None, **_kwargs) -> None:
            if generation == self._generation:
                self.value_changed.emit(field, value)

        return callback

    def _connection_callback(self, field: str, generation: int):
        def callback(conn=None, **kwargs) -> None:
            if generation != self._generation:
                return
            connected = conn if conn is not None else kwargs.get("connected", False)
            self.connection_changed.emit(field, bool(connected))

        return callback


class WriteWorker(QThread):
    completed = pyqtSignal(str, float, bool, str)

    def __init__(
        self,
        quantity: str,
        pv_name: str,
        value: float,
        parent: QObject | None = None,
        *,
        machine_id: str | None = None,
    ) -> None:
        super().__init__(parent)
        self.quantity = quantity
        self.pv_name = pv_name
        self.value = float(value)
        self.machine_id = machine_id

    def run(self) -> None:
        try:
            lock = nullcontext()
            if self.machine_id is not None and self.quantity == "amplitude":
                lock = EnergyControlLock.for_machine(
                    self.machine_id, {"operation": "Manual LLRF AMP write"}
                )
            with lock:
                success = bool(epics.caput(self.pv_name, self.value, wait=True, timeout=5))
            error = "" if success else "EPICS write did not complete."
        except Exception as exc:
            success = False
            error = str(exc)
        self.completed.emit(self.quantity, self.value, success, error)


class SnapshotWorker(QThread):
    progress = pyqtSignal(str)

    def __init__(self, runtime, path=None, data=None, parent=None):
        super().__init__(parent)
        self.runtime, self.path, self.data = runtime, path, data
        self.success = False
        self.message = ""

    def run(self) -> None:
        from .snapshot import make_snapshot, save_snapshot, targets, validate_snapshot

        try:
            entries = [
                (f"{device} {name}", spec.setpoint_pv)
                for device, name, spec in targets(self.runtime)
            ]
            options = dict(
                progress=self.progress.emit,
                interrupted=self.isInterruptionRequested,
            )
            if self.data is None:
                values = transfer_snapshot(entries, **options)
                self.progress.emit("Saving snapshot file…")
                save_snapshot(self.path, make_snapshot(self.runtime, values))
                self.message = f"Saved {len(entries)} AO parameters to {self.path}"
            else:
                values = validate_snapshot(self.runtime, self.data)
                with EnergyControlLock.for_machine(
                    self.runtime.context.machine.id, {"operation": "Restore LLRF snapshot"}
                ):
                    transfer_snapshot(
                        entries, values=values, rel_tol=1e-7, abs_tol=1e-6, **options
                    )
                self.message = f"Restored {len(entries)} AO parameters"
            self.success = True
        except Exception as exc:
            self.message = str(exc)
