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
from .scan import has_valid_jitter
from .scan_log import TimingEnergyScanHistory, load_scan_history, saved_scan_files


def format_number(value: Any, decimals: int) -> str:
    try:
        number = float(value)
    except (TypeError, ValueError):
        return "—"
    return f"{number:.{decimals}f}" if math.isfinite(number) else "—"


def _jitter(point: dict[str, Any]) -> float:
    sigma = point.get("energy_standard_deviation_mev")
    if point.get("status") == "ok" and has_valid_jitter(sigma, point.get("valid_frames"), point.get("total_frames")):
        return sigma
    return math.nan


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
        str(point.get("stage") or "scan").capitalize(),
        format_number(_jitter(point), 4),
        f"{point.get('valid_frames') or 0}/{point.get('total_frames') or '—'}",
    ]
    for column, value in enumerate(values):
        item = QTableWidgetItem(value)
        item.setToolTip(str(point.get("message") or ""))
        table.setItem(row, column, item)


def create_points_table(parent: QWidget) -> QTableWidget:
    table = QTableWidget(0, 15, parent)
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
            "Error", "Stage", "σE (MeV)", "Valid frames",
        ]
    )
    table.setEditTriggers(QAbstractItemView.NoEditTriggers)
    table.setSelectionBehavior(QAbstractItemView.SelectRows)
    table.verticalHeader().hide()
    table.horizontalHeader().setSectionResizeMode(QHeaderView.ResizeToContents)
    table.horizontalHeader().setStretchLastSection(True)
    show_stability_columns(table, False)
    return table


def show_stability_columns(table, enabled):
    if table.property("showsStability") == enabled:
        return
    table.setProperty("showsStability", enabled)
    for column in range(12, 15):
        table.setColumnHidden(column, not enabled)
    header = table.horizontalHeader()
    order = [1, 6, 13, 14, 12, 7, 0, 2, 3, 4, 5, 8, 9, 10, 11] if enabled else range(15)
    for position, column in enumerate(order):
        header.moveSection(header.visualIndex(column), position)


def stability_summary(peak, best):
    if peak is None or best is None:
        return ""
    loss = peak.matched_energy_mev - best.matched_energy_mev
    return (f"Recommended {best.offset_us:+.3f} μs · {loss:.3f} MeV below peak · "
            f"σE {best.energy_standard_deviation_mev:.4f} MeV")


def draw_energy_curve(
    plot: MplWidget,
    points: list[dict[str, Any]],
    best: dict[str, Any] | None = None,
    *,
    live: bool = True,
    max_energy_drop_mev: float | None = None,
    peak: dict[str, Any] | None = None,
) -> None:
    figure = plot.axes.figure
    stability = max_energy_drop_mev is not None
    if len(figure.axes) != (2 if stability else 1):
        figure.clear()
        plot.axes = figure.add_subplot(211 if stability else 111)
        if stability:
            figure.add_subplot(212, sharex=plot.axes)
    axes = plot.axes
    axes.clear()
    jitter = figure.axes[1] if stability else None
    if stability:
        jitter.clear()
        axes.tick_params(labelbottom=False)
    for stage, marker, color in (("scan", "o", "#45bca8"), ("retest", "D", "#c880d2")):
        series = sorted((p for p in points if p.get("stage", "scan") == stage),
                        key=lambda p: p["offset_us"])
        if not series:
            continue
        offsets = [p["offset_us"] for p in series]
        energies = [p["matched_energy_mev"] if p.get("status") == "ok"
                    and p.get("matched_energy_mev") is not None else math.nan for p in series]
        errors = [float(p.get("energy_standard_error_mev") or 0.0) for p in series]
        label = ("Scan" if stability else "Valid points") if stage == "scan" else "Retest"
        if any(math.isfinite(e) for e in energies):
            axes.errorbar(offsets, energies, yerr=errors, marker=marker, color=color,
                          ecolor="#90a1ad", capsize=3, label=label)
        if stability:
            jitter.plot(offsets, [_jitter(p) for p in series], marker=marker, color=color)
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
    if stability:
        if peak is None and live:
            valid = [p for p in points if p.get("stage", "scan") == "scan"
                     and p.get("status") == "ok" and p.get("matched_energy_mev") is not None]
            peak = max(valid, key=lambda p: p["matched_energy_mev"], default=None)
        if peak is not None:
            axes.axhline(peak["matched_energy_mev"] - max_energy_drop_mev, ls="--",
                         color="#b08949", label="Allowed minimum")
        marks = [(peak, "Peak", "^", "#ce9540"), (best, "Recommended", "*", "#ef6070")]
        if peak is not None and best is not None and peak["offset_us"] == best["offset_us"]:
            marks = [(best, "Peak / recommended", "*", "#ef6070")]
        for point, label, marker, color in marks:
            if point is None:
                continue
            offset = point["offset_us"]
            axes.scatter(offset, point["matched_energy_mev"], marker=marker, color=color,
                         s=90, zorder=5, label=label)
            jitter.axvline(offset, color=color, ls=":", alpha=0.7)
            sigma = _jitter(point)
            if math.isfinite(sigma):
                jitter.scatter(offset, sigma, marker=marker,
                               color=color, s=90, zorder=5)
        jitter.set_ylabel("Jitter σE (MeV)")
        jitter.grid(True, alpha=0.25)
    elif best is not None and best.get("matched_energy_mev") is not None:
        axes.scatter(best["offset_us"], best["matched_energy_mev"], marker="*",
                     s=180, color="#ff5f6d", label="Best", zorder=5)
    (jitter if stability else axes).set_xlabel("Linked timing offset (μs)")
    axes.set_ylabel("Mean energy (MeV)" if stability else "Measured beam energy (MeV)")
    axes.ticklabel_format(axis="y", style="plain", useOffset=False)
    axes.grid(True, alpha=0.25)
    if axes.get_legend_handles_labels()[1]:
        axes.legend(loc="best", fontsize="small", ncol=2 if stability else 1)
    if hasattr(plot, "plot_theme"):
        set_plot_theme(plot, plot.plot_theme)
    else:
        plot.canvas.draw_idle()


def set_plot_theme(widget: MplWidget, theme: str) -> None:
    widget.plot_theme = theme
    dark = theme != "light"
    background = "#11181e" if dark else "#fffdf8"
    text = "#90a1ad" if dark else "#746c62"
    widget.fig.patch.set_facecolor(background)
    for axes in widget.fig.axes:
        axes.set_facecolor(background)
        axes.tick_params(colors=text)
        for spine in axes.spines.values():
            spine.set_color(text)
        axes.xaxis.label.set_color(text)
        axes.yaxis.label.set_color(text)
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
            show_stability_columns(self.table, False)
            draw_energy_curve(self.plot, [])
            set_plot_theme(self.plot, self.theme)
            self.summary.setToolTip("")
            self.summary.setText(self.load_errors or "Use Browse to open a saved timing scan.")
            return
        record = self.records[index]
        show_stability_columns(self.table, record.max_energy_drop_mev is not None)
        points = [point.to_mapping() for point in record.points]
        for point in points:
            append_point_row(self.table, point)
        best = record.best_point
        draw_energy_curve(self.plot, points, best.to_mapping() if best else None, live=False,
                          max_energy_drop_mev=record.max_energy_drop_mev,
                          peak=record.peak_point.to_mapping() if record.peak_point else None)
        set_plot_theme(self.plot, self.theme)
        best_label = "Best" if record.status == "DONE" else "Best recorded"
        result = (
            f"{best_label} {best.offset_us:+.3f} μs · {format_number(best.matched_energy_mev, 3)} MeV"
            if best else "No valid point"
        )
        if record.max_energy_drop_mev is not None:
            result = stability_summary(record.peak_point, best) or "No stable point recommended"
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
