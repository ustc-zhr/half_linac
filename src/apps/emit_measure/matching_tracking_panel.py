"""Read-only Matching diagnostics from paired VM particle runs."""
from PyQt5.QtCore import Qt
from PyQt5.QtWidgets import (QAbstractItemView, QComboBox, QFileDialog, QFrame, QHBoxLayout,
                             QHeaderView, QLabel, QPushButton, QSizePolicy,
                             QTableWidget, QTableWidgetItem, QVBoxLayout)
from matplotlib.backends.backend_qt5agg import FigureCanvasQTAgg
from matplotlib.figure import Figure

from .matching import load_result
from .matching_archive import resolve_suggestion
from .matching_tracking_quality import comparison_notes, history_rows, target_rows


class TrackingPanel(QFrame):
    METRICS = (("β [m]", "beta"), ("α", "alpha"), ("Bmag", "bmag"),
               ("RMS [mm]", "rms_mm"), ("εₙ [µm]", "norm_um"), ("Δεₙ vs entry [%]", "growth_pct"),
               ("Peak RMS [mm]", "peak_mm"), ("Peak s [m]", "peak_m"))

    def __init__(self):
        super().__init__()
        self.setObjectName("plotCard")
        layout = QVBoxLayout(self)
        layout.setContentsMargins(12, 10, 12, 12)
        layout.setSpacing(8)
        layout.setAlignment(Qt.AlignTop)
        self.summary = QLabel()
        self.summary.setObjectName("panelTitle")
        self.source = QLabel()
        self.source.setProperty("role", "field")
        self.notes = QLabel()
        for label in (self.summary, self.source, self.notes):
            label.setWordWrap(True)
            label.setTextFormat(Qt.PlainText)
            layout.addWidget(label)
        controls = QHBoxLayout()
        self.view = QComboBox()
        self.view.addItems(["Tracking profiles", "Target comparison"])
        self.view.currentIndexChanged.connect(self.change_view)
        controls.addWidget(self.view)
        controls.addStretch()
        self.compare = QPushButton("Compare archive…")
        self.compare.setProperty("compact", "true")
        self.compare.clicked.connect(self.compare_archive)
        controls.addWidget(self.compare)
        layout.addLayout(controls)
        self.detail = QLabel()
        self.detail.setWordWrap(True)
        self.detail.setTextFormat(Qt.PlainText)
        layout.addWidget(self.detail)
        self.figure = Figure(figsize=(7, 3), tight_layout={"pad": .7, "rect": (0, 0, 1, .87)})
        self.canvas = FigureCanvasQTAgg(self.figure)
        self.canvas.setSizePolicy(QSizePolicy.Ignored, QSizePolicy.Expanding)
        self.canvas.setMinimumHeight(155)
        layout.addWidget(self.canvas, 1)
        self.table = QTableWidget(len(self.METRICS), 5)
        self.table.horizontalHeader().setSectionResizeMode(QHeaderView.Stretch)
        self.table.horizontalHeader().setSectionResizeMode(0, QHeaderView.ResizeToContents)
        self.table.verticalHeader().hide()
        self.table.verticalHeader().setMinimumSectionSize(21)
        self.table.verticalHeader().setDefaultSectionSize(23)
        self.table.setEditTriggers(QAbstractItemView.NoEditTriggers)
        self.table.setAlternatingRowColors(True)
        self.table.setMinimumHeight(220)
        self.table.setMaximumHeight(240)
        layout.addWidget(self.table)
        self.clear()

    def clear(self, message="Calculate a new suggestion, then select Verify Tracking."):
        self.result = self.comparison = self.history = None
        self.view.hide()
        self.compare.hide()
        self.detail.hide()
        self.view.setCurrentIndex(0)
        if self.view.count() > 2:
            self.view.removeItem(2)
        self.summary.setText(message)
        self.source.setText("Offline HALF VM particles · Matching snapshot → suggested K1 · No PV access")
        self.source.setToolTip("")
        self.notes.clear()
        self.table.hide()
        self.table.clearContents()
        self.canvas.hide()
        self.figure.clear()

    def display(self, result, comparison=None, *, historical=False):
        self.clear()
        self.result, self.comparison = result, comparison
        report = result.tracking
        self.view.show()
        self.compare.show()
        before, after = report["before"], report["after"]
        start, target = result.start, result.request["target"]
        limit = 1 + result.request["tolerance"]
        verdicts, notes = [], []
        for p in "xy":
            value = after[p]["bmag"]
            if any(stage[p]["dispersion"] is not None for stage in (before, after)):
                notes.append(f"{p.upper()} dispersion affects projected Twiss and εₙ. Affected Bmag omitted.")
            if value is not None:
                within = value - 1 <= result.request["tolerance"]
                verdicts.append(f"{p.upper()} {value:.5g} " + ("within" if within else "above"))
            else:
                verdicts.append(f"{p.upper()} —")
            bound = result.request["envelope_m"].get(p)
            if bound and after[p]["peak_mm"] > 1000*bound:
                notes.append(f"{p.upper()} exceeds the {1000*bound:.4g} mm RMS limit.")
        if any(stage[p]["beta"] is None for stage in (before, after) for p in "xy"):
            notes.append("Invalid target moments are omitted.")
        prefix = "Historical tracking" if historical else "Tracking after"
        self.summary.setText(f"{prefix} · Bmag limit {limit:.5g} · {' / '.join(verdicts)}")
        entrance = report["entrance"]
        self.source.setText(
            f"VM #{report['vm_run']['calculation']} · {start['element']} {start['edge']} → "
            f"{target['element']} {target['edge']} · Snapshot → suggested K1 · No PV access\n"
            f"Entrance vs solver · Bmag X/Y {entrance['x']['bmag']:.5g} / {entrance['y']['bmag']:.5g} · "
            f"Δεₙ {entrance['x']['emit_delta_pct']:+.2f}% / {entrance['y']['emit_delta_pct']:+.2f}% · "
            f"Energy {entrance['vm_mev']:.6g} vs {entrance['solver_mev']:.6g} MeV")
        self.source.setToolTip("All curves use the same VM entrance beam. Only segment K1 uses the matching snapshot."
                               + "\nVerified " + report["created_at"] + " · VM " + str(report["vm_run"]["session"]))
        self.notes.setText(
            f"{before['particles']:,} entering · Lost {before['lost']:,} → {after['lost']:,} · "
            f"Transmission {before['transmission']:.3f}% → {after['transmission']:.3f}%"
            + ("\n" + " ".join(notes) if notes else ""))
        axes = self.figure.subplots(1, 2)
        for ax, p in zip(axes, "xy"):
            ax.plot(before["s_m"], before[p]["tracking"], color="#8999a8", label="Tracking before")
            ax.plot(after["s_m"], after[p]["tracking"], color="#12ac99", lw=2, label="Tracking after")
            ax.plot(after["s_m"], after[p]["linear2"], "--", color="#de8e32", label="Linear 2D after")
            ax.plot(after["s_m"], after[p]["linear6"], ":", color="#8982eb", lw=2, label="Linear 6D after")
            ax.set_ylabel(f"{p.upper()} RMS [mm]", fontsize=8)
            ax.set_xlabel("s from entrance [m]", fontsize=8)
            ax.set_ylim(bottom=0)
            ax.grid(alpha=.2)
        self.figure.legend(*axes[0].get_legend_handles_labels(), loc="upper center",
                           frameon=False, ncol=4, columnspacing=1, fontsize=8)
        self.apply_theme(self.palette_colors)
        self.table.show()
        self.view.setCurrentIndex(int(comparison is not None))
        if not comparison:
            self.change_view(0)

    def compare_archive(self):
        path, _ = QFileDialog.getOpenFileName(self, "Compare VM tracking", "", "Matching JSON (*.json)")
        if not path:
            return
        try:
            other, _ = load_result(resolve_suggestion(path))
            rows, changed = history_rows(self.result, other)
            self.history = (rows, other.tracking, changed)
            if self.view.count() == 2:
                self.view.addItem("Tracking history")
            if self.view.currentIndex() == 2:
                self.change_view(2)
            else:
                self.view.setCurrentIndex(2)
        except Exception as exc:
            if self.view.currentIndex() == 2:
                self.view.setCurrentIndex(0)
                self.view.removeItem(2)
                self.history = None
            self.detail.setText("Cannot compare archive. " + str(exc))
            self.detail.show()

    def change_view(self, index):
        if self.result is None:
            return
        try:
            self._render_view(index)
        except (KeyError, TypeError, IndexError, ValueError) as exc:
            self.table.clearContents()
            self.detail.setText("Incomplete tracking data. " + str(exc))
            self.detail.show()

    def _render_view(self, index):
        self.canvas.setVisible(index == 0)
        self.detail.setVisible(index != 0)
        self.table.setMaximumHeight(240 if index == 0 else 16777215)
        self.table.clearContents()
        self.table.scrollToTop()
        if index == 0:
            self.show_profiles()
            return
        if index == 1:
            rows = target_rows(self.result, self.comparison)
            label = "Custom" if self.result.request.get("target_twiss") else "Design"
            headers = ["Target", label, "Linear", "Tracking", "Remeasured"]
            notes = comparison_notes(self.result, self.comparison)
        else:
            rows, previous, changed = self.history
            headers = ["After", "X archive", "X shown", "Y archive", "Y shown"]
            old, new = previous["after"], self.result.tracking["after"]
            notes = [f"Archive {previous['created_at'][:19]} → shown {self.result.tracking['created_at'][:19]} UTC",
                     f"Lost {old['lost']} → {new['lost']} · Transmission {old['transmission']:.3f}% → {new['transmission']:.3f}%",
                     "Changed · " + (", ".join(changed) or "No differences in checked inputs")]
        self.detail.setText("\n".join(notes))
        self.table.setHorizontalHeaderLabels(headers)
        self.table.setRowCount(len(rows))
        for r, row in enumerate(rows):
            for col, value in enumerate(row):
                text = value if col == 0 else ("—" if value is None else f"{value:.6g}")
                item = QTableWidgetItem(text)
                if col:
                    item.setTextAlignment(Qt.AlignCenter)
                self.table.setItem(r, col, item)

    def show_profiles(self):
        report = self.result.tracking
        before, after = report["before"], report["after"]
        self.table.setHorizontalHeaderLabels(["Tracking", "X before", "X after", "Y before", "Y after"])
        self.table.setRowCount(len(self.METRICS))
        for r, (label, key) in enumerate(self.METRICS):
            self.table.setItem(r, 0, QTableWidgetItem(label))
            for col, data in enumerate((before["x"], after["x"], before["y"], after["y"]), 1):
                value = data[key]
                item = QTableWidgetItem("—" if value is None else f"{value:.6g}")
                item.setTextAlignment(Qt.AlignCenter)
                if key.startswith("peak"):
                    item.setToolTip(data["peak_at"]+" · Element boundaries only, s from matching entrance")
                elif key == "bmag" and data["dispersion"] is not None:
                    pos, angle = data["dispersion"]
                    item.setToolTip(f"Momentum response of position {pos:.5g} m and slope {angle:.5g}")
                else:
                    item.setToolTip("Projected moments of survivors at target. Δεₙ is relative to the entrance.")
                self.table.setItem(r, col, item)

    def apply_theme(self, palette):
        self.palette_colors = palette
        self.figure.patch.set_facecolor(palette["plot_card_bg"])
        for ax in self.figure.axes:
            ax.set_facecolor(palette["plot_bg"])
            ax.tick_params(colors=palette["plot_text"], labelsize=8)
            for label in (ax.xaxis.label, ax.yaxis.label):
                label.set_color(palette["plot_text"])
            for spine in ax.spines.values():
                spine.set_color(palette["plot_grid"])
        for legend in self.figure.legends:
            for text in legend.get_texts():
                text.set_color(palette["plot_text"])
        self.canvas.draw_idle()
