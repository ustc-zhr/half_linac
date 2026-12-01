from __future__ import annotations

import math
from pathlib import Path
from typing import Any

from PyQt5.QtCore import QSignalBlocker, Qt
from PyQt5.QtWidgets import (
    QAbstractItemView,
    QComboBox,
    QDialog,
    QFileDialog,
    QHBoxLayout,
    QHeaderView,
    QLabel,
    QPushButton,
    QSplitter,
    QTableWidget,
    QTableWidgetItem,
    QVBoxLayout,
    QWidget,
)

from .mplwidget import MplWidget
from .scan_log import TimingEnergyScanHistory, load_scan_history, saved_scan_files


def format_number(value: Any, decimals: int) -> str:
    try:
        number = float(value)
    except (TypeError, ValueError):
        return "—"
    return f"{number:.{decimals}f}" if math.isfinite(number) else "—"


def append_point_row(table: QTableWidget, point: dict[str, Any]) -> None:
    row = table.rowCount()
    table.insertRow(row)
    readbacks = dict(point.get("readbacks_us") or {})
    values = [
        str(row + 1),
        f"{float(point['offset_us']):+.3f}",
        format_number(readbacks.get("hv"), 6),
        format_number(readbacks.get("llrf"), 6),
        format_number(readbacks.get("ssa"), 6),
        format_number(readbacks.get("kly"), 6),
        format_number(point.get("matched_energy_mev"), 3),
        format_number(point.get("energy_standard_error_mev"), 4),
        format_number(point.get("energy_setpoint_mev"), 3),
        format_number(point.get("brightness"), 1),
        str(point.get("status", "")),
        str(point.get("message") or ""),
    ]
    for column, value in enumerate(values):
        item = QTableWidgetItem(value)
        item.setToolTip(str(point.get("message") or ""))
        table.setItem(row, column, item)


def create_points_table(parent: QWidget) -> QTableWidget:
    table = QTableWidget(0, 12, parent)
    table.setHorizontalHeaderLabels(
        [
            "#",
            "Offset μs",
            "HV RB",
            "LLRF RB",
            "SSA RB",
            "KLY RB",
            "Energy MeV",
            "SEM",
            "Energy Set",
            "Brightness",
            "Status",
            "Error",
        ]
    )
    table.setEditTriggers(QAbstractItemView.NoEditTriggers)
    table.setSelectionBehavior(QAbstractItemView.SelectRows)
    table.verticalHeader().hide()
    table.horizontalHeader().setSectionResizeMode(QHeaderView.ResizeToContents)
    table.horizontalHeader().setStretchLastSection(True)
    return table


def draw_energy_curve(
    plot: MplWidget,
    points: list[dict[str, Any]],
    best: dict[str, Any] | None = None,
    *,
    live: bool = True,
) -> None:
    axes = plot.axes
    axes.clear()
    points_by_offset = sorted(
        points, key=lambda point: float(point["offset_us"])
    )
    offsets = []
    energies = []
    errors = []
    for point in points_by_offset:
        offsets.append(float(point["offset_us"]))
        energy = point.get("matched_energy_mev")
        if point.get("status") == "ok" and energy is not None:
            energies.append(float(energy))
            errors.append(float(point.get("energy_standard_error_mev") or 0.0))
        else:
            energies.append(math.nan)
            errors.append(math.nan)
    has_valid_points = any(math.isfinite(energy) for energy in energies)
    if has_valid_points:
        axes.errorbar(
            offsets,
            energies,
            yerr=errors,
            marker="o",
            color="#45d0bc",
            ecolor="#90a1ad",
            capsize=3,
            label="Valid points",
        )
    excluded = [
        point
        for point in points
        if point.get("status") != "ok"
        and point.get("matched_energy_mev") is not None
    ]
    if excluded:
        axes.scatter(
            [float(point["offset_us"]) for point in excluded],
            [float(point["matched_energy_mev"]) for point in excluded],
            marker="x",
            color="#e4b86f",
            label="Excluded",
        )
    current = (
        points[-1]
        if live and points
        and points[-1].get("matched_energy_mev") is not None
        else None
    )
    if current is not None:
        axes.scatter(
            [float(current["offset_us"])],
            [float(current["matched_energy_mev"])],
            marker="s",
            facecolors="none",
            edgecolors="#f4f7f9",
            label="Current",
            zorder=4,
        )
    if best is not None and best.get("matched_energy_mev") is not None:
        axes.scatter(
            [float(best["offset_us"])],
            [float(best["matched_energy_mev"])],
            marker="*",
            s=180,
            color="#ff5f6d",
            label="Best",
            zorder=5,
        )
    axes.set_xlabel("Linked timing offset (μs)")
    axes.set_ylabel("Measured beam energy (MeV)")
    axes.ticklabel_format(axis="y", style="plain", useOffset=False)
    axes.grid(True, alpha=0.25)
    if has_valid_points or excluded or current or best:
        axes.legend(loc="best")
    plot.canvas.draw_idle()


def set_plot_theme(widget: MplWidget, theme: str) -> None:
    dark = theme != "light"
    background = "#11181e" if dark else "#fffdf8"
    text = "#90a1ad" if dark else "#746c62"
    widget.fig.patch.set_facecolor(background)
    widget.axes.set_facecolor(background)
    widget.axes.tick_params(colors=text)
    for spine in widget.axes.spines.values():
        spine.set_color(text)
    widget.axes.xaxis.label.set_color(text)
    widget.axes.yaxis.label.set_color(text)
    widget.canvas.draw_idle()


class ScanHistoryDialog(QDialog):
    def __init__(self, runs_dir: Path, theme: str, parent: QWidget | None) -> None:
        super().__init__(parent)
        self.setWindowTitle("Linked Timing Scan History")
        self.resize(1100, 700)
        self.theme = theme
        local_exports = Path(__file__).resolve().parents[3] / "runs"
        self.browse_dir = runs_dir if runs_dir.is_dir() else local_exports
        self.records: list[TimingEnergyScanHistory] = []
        self.load_errors = ""

        root = QVBoxLayout(self)
        controls = QHBoxLayout()
        self.runs = QComboBox(self)
        self.runs.setPlaceholderText("No saved scans")
        self.groups = QComboBox(self)
        browse = QPushButton("Browse…", self)
        controls.addWidget(QLabel("Run", self))
        controls.addWidget(self.runs, 1)
        controls.addWidget(QLabel("Group", self))
        controls.addWidget(self.groups)
        controls.addWidget(browse)
        root.addLayout(controls)

        splitter = QSplitter(Qt.Vertical, self)
        splitter.setChildrenCollapsible(False)
        splitter.setHandleWidth(8)
        self.plot = MplWidget(splitter)
        self.plot.setMinimumHeight(150)
        self.table = create_points_table(splitter)
        splitter.addWidget(self.plot)
        splitter.addWidget(self.table)
        splitter.setSizes([420, 220])
        root.addWidget(splitter, 1)
        self.summary = QLabel(self)
        self.summary.setWordWrap(True)
        self.summary.setTextFormat(Qt.PlainText)
        self.summary.setTextInteractionFlags(Qt.TextSelectableByMouse)
        root.addWidget(self.summary)

        self.runs.currentIndexChanged.connect(self._load_run)
        self.groups.currentIndexChanged.connect(self._show_group)
        browse.clicked.connect(self._browse)
        paths = saved_scan_files(runs_dir) + [
            path for path in runs_dir.glob("linked_timing_batch_*")
            if path.is_dir() and saved_scan_files(path)
        ]
        with QSignalBlocker(self.runs):
            for path in sorted(paths, key=self._run_name, reverse=True):
                self.runs.addItem(path.name, str(path))
            if paths:
                self.runs.setCurrentIndex(0)
        self._load_run()

    @staticmethod
    def _run_name(path: Path) -> str:
        return path.stem.removeprefix("linked_timing_energy_scan_").removeprefix(
            "linked_timing_batch_"
        )

    def _browse(self) -> None:
        filename, _ = QFileDialog.getOpenFileName(
            self, "Open Linked Timing Scan", str(self.browse_dir), "Timing scans (*.json *.csv)"
        )
        if not filename:
            return
        path = Path(filename)
        self.browse_dir = path.parent
        if (
            path.parent.name.startswith("linked_timing_batch_")
            and path.stem.startswith("linked_timing_energy_scan_")
        ):
            path = path.parent
        index = self.runs.findData(str(path))
        if index < 0:
            with QSignalBlocker(self.runs):
                self.runs.addItem(path.name, str(path))
            index = self.runs.count() - 1
        if self.runs.currentIndex() == index:
            self._load_run()
        else:
            self.runs.setCurrentIndex(index)

    def _load_run(self) -> None:
        selected = self.runs.currentData()
        self.records.clear()
        errors = []
        paths = []
        if selected is not None:
            path = Path(selected)
            paths = saved_scan_files(path) if path.is_dir() else [path]
        for source in paths:
            try:
                self.records.append(load_scan_history(source))
            except (OSError, ValueError, TypeError) as exc:
                errors.append(f"{source.name} · {exc}")
        self.load_errors = "\n".join(errors)
        with QSignalBlocker(self.groups):
            self.groups.clear()
            self.groups.addItems([record.group for record in self.records])
        self._show_group()

    def _show_group(self) -> None:
        self.table.setRowCount(0)
        index = self.groups.currentIndex()
        if index < 0:
            draw_energy_curve(self.plot, [])
            set_plot_theme(self.plot, self.theme)
            self.summary.setToolTip("")
            self.summary.setText(self.load_errors or "Use Browse to open a saved timing scan.")
            return
        record = self.records[index]
        points = [point.to_mapping() for point in record.points]
        for point in points:
            append_point_row(self.table, point)
        best = record.best_point
        draw_energy_curve(self.plot, points, best.to_mapping() if best else None, live=False)
        set_plot_theme(self.plot, self.theme)
        best_label = "Best" if record.status == "DONE" else "Best recorded"
        result = (
            f"{best_label} {best.offset_us:+.3f} μs · {format_number(best.matched_energy_mev, 3)} MeV"
            if best else "No valid point"
        )
        if record.status == "DONE" and best and points:
            offsets = [point.offset_us for point in record.points]
            if best.offset_us in (min(offsets), max(offsets)):
                result += " · at scan boundary"
        context = " / ".join(filter(None, (record.machine_id, record.backend)))
        timestamp = record.created_at[:19].replace("T", " ")
        status = record.status.replace("_", " ").capitalize()
        self.summary.setText(" · ".join(filter(None, (
            context, timestamp, status, result, record.message, self.load_errors,
        ))))
        self.summary.setToolTip(str(record.path))
