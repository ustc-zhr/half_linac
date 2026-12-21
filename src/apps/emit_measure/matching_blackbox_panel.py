"""HALF VM search controls and read-only replay of local tracking trials."""
from PyQt5.QtCore import Qt, pyqtSignal
from PyQt5.QtWidgets import (QAbstractItemView, QComboBox, QDoubleSpinBox, QFrame, QGridLayout,
                             QHeaderView, QHBoxLayout, QLabel, QPushButton, QSizePolicy, QSpinBox,
                             QTableWidget, QTableWidgetItem, QVBoxLayout)
from matplotlib.backends.backend_qt5agg import FigureCanvasQTAgg
from matplotlib.figure import Figure

from .algorithms.matching_blackbox import SearchOptions


class BlackBoxPanel(QFrame):
    progress = pyqtSignal(object)

    def __init__(self):
        super().__init__()
        self.setObjectName("plotCard")
        layout = QVBoxLayout(self)
        layout.setContentsMargins(12, 10, 12, 12)
        layout.setSpacing(8)
        self.controls = QFrame()
        self.controls.setObjectName("searchControls")
        form = QGridLayout(self.controls)
        form.setContentsMargins(0, 0, 0, 0)
        defaults = SearchOptions()
        self.feedback = QComboBox()
        self.feedback.addItems(["Tracking", "PRFD · VM"])
        self.method = QComboBox()
        self.method.addItems(["BO", "RCDS"])
        self.tracking_method = 0
        self.budget = QSpinBox()
        self.budget.setRange(4, 500)
        self.budget.setValue(defaults.budget)
        self.budget.setToolTip("Additional trials after the current snapshot and linear seed")
        self.radius = QDoubleSpinBox()
        self.radius.setDecimals(4)
        self.radius.setRange(.0001, 100.)
        self.radius.setSingleStep(.005)
        self.radius.setValue(defaults.radius)
        self.radius.setToolTip("Local ±K1 around each suggested value, clipped to the matching bounds")
        self.margin = QDoubleSpinBox()
        self.margin.setRange(0, 100)
        self.margin.setValue(defaults.margin*100)
        self.margin.setToolTip("Allowed increase in each plane's peak RMS and final εₙ relative to current tracking")
        for spin in (self.budget, self.radius, self.margin):
            spin.setButtonSymbols(QSpinBox.NoButtons)
        self.budget_label = QLabel("Trials")
        for i, (title, widget) in enumerate(((QLabel("Feedback"), self.feedback), (QLabel("Method"), self.method),
                                             (self.budget_label, self.budget), (QLabel("±K₁ [m⁻²]"), self.radius),
                                             (QLabel("Margin [%]"), self.margin))):
            form.addWidget(title, 0, i)
            form.addWidget(widget, 1, i)
            form.setColumnStretch(i, 1)
        self.run = QPushButton("Optimize tracking")
        self.run.setProperty("compact", "true")
        form.addWidget(self.run, 1, 5)
        layout.addWidget(self.controls)
        self.controls.setSizePolicy(QSizePolicy.Preferred, QSizePolicy.Fixed)
        self.actions = QFrame()
        actions = QHBoxLayout(self.actions)
        actions.setContentsMargins(0, 0, 0, 0)
        self.load_vm = QPushButton("Load VM QT")
        self.pause = QPushButton("Pause")
        self.stop = QPushButton("Stop")
        self.apply_best = QPushButton("Apply best")
        self.restore = QPushButton("Restore")
        for button in (self.load_vm, self.pause, self.stop, self.apply_best, self.restore):
            button.setProperty("compact", "true")
            actions.addWidget(button)
        layout.addWidget(self.actions)
        self.actions.hide()
        self.tracking_note = ("HALF VM only · No PV access · Apply and CSV keep the linear suggestion.\n"
                              "No extra losses. Margin covers final εₙ and boundary peak RMS. Envelope limits still apply.")
        self.note = QLabel(self.tracking_note)
        self.note.setWordWrap(True)
        layout.addWidget(self.note)
        self.summary = QLabel()
        self.summary.setObjectName("panelTitle")
        self.detail = QLabel()
        for label in (self.summary, self.detail):
            label.setWordWrap(True)
            label.setTextFormat(Qt.PlainText)
            layout.addWidget(label)
        self.figure = Figure(figsize=(6, 2), tight_layout={"pad": .6})
        self.canvas = FigureCanvasQTAgg(self.figure)
        self.canvas.setSizePolicy(QSizePolicy.Ignored, QSizePolicy.Expanding)
        self.canvas.setMinimumHeight(140)
        layout.addWidget(self.canvas, 1)
        self.view = QComboBox()
        self.view.addItems(["K₁ comparison [m⁻²]", "Tracking quality", "Trial history"])
        self.view.currentIndexChanged.connect(self.render_table)
        layout.addWidget(self.view)
        self.table = QTableWidget()
        self.table.setMinimumHeight(175)
        self.table.setEditTriggers(QAbstractItemView.NoEditTriggers)
        self.table.setAlternatingRowColors(True)
        self.table.verticalHeader().hide()
        self.table.verticalHeader().setMinimumSectionSize(21)
        self.table.verticalHeader().setDefaultSectionSize(23)
        self.table.horizontalHeader().setSectionResizeMode(QHeaderView.Stretch)
        layout.addWidget(self.table, 1)
        self.space = QFrame()
        self.space.setStyleSheet("background: transparent;")
        layout.addWidget(self.space, 1)
        self.progress.connect(self.advance)
        self.clear()

    @property
    def prfd(self):
        return self.feedback.currentIndex() == 1

    def switch_feedback(self):
        self.actions.setVisible(self.prfd)
        if self.prfd:
            self.tracking_method = self.method.currentIndex()
            self.method.setCurrentText("BO")
        else:
            self.method.setCurrentIndex(self.tracking_method)
        self.method.setEnabled(not self.prfd)
        self.budget_label.setText("Scans" if self.prfd else "Trials")
        self.budget.setMinimum(6 if self.prfd else 4)
        self.budget.setToolTip("Includes baseline and two fresh confirmation scans. Three images per scan."
                               if self.prfd else "Additional trials after the current snapshot and linear seed")
        self.radius.setToolTip("Local ±K1 around VM values, clipped to entered bounds" if self.prfd
                               else "Local ±K1 around each suggested value, clipped to the matching bounds")
        self.run.setText("Start" if self.prfd else "Optimize tracking")
        self.note.setText("QT06 exit · QDU01 + QDU02 · 3 images per scan · 2 scans reserved for confirmation.\n"
                          "Apply best and Restore affect the isolated VM copy only. No PV access."
                          if self.prfd else self.tracking_note)
        self.view.setItemText(1, "QT06 comparison" if self.prfd else "Tracking quality")
        self.clear()

    def options(self):
        return SearchOptions(self.method.currentText(), self.budget.value(), self.radius.value(),
                             self.margin.value()/100)

    def clear(self, message=None):
        self.report = None
        self.samples = []
        if message is None:
            message = ("Load VM QT, then check magnets, limits and target." if self.prfd
                       else "Calculate a usable linear suggestion to start.")
        self.summary.setText(message)
        self.detail.clear()
        self.detail.setToolTip("")
        self.space.show()
        self.table.clearContents()
        self.figure.clear()
        for widget in (self.canvas, self.view, self.table):
            widget.hide()

    def advance(self, row):
        if self.controls.isEnabled():
            return
        if "paused" in row:
            if self.pause.text() == "Resume":
                self.detail.setText("Paused · Resume or stop to discard this VM copy.")
            return
        if "review" in row:
            self.summary.setText(f"Repeat {row['review']}/2 · Candidate #{row['selected']}")
            return
        if "measured" in row:
            self.summary.setText(f"Search {row['index']+1}/{self.budget.value()-2} · PRFD max Bmag {row['score']:.6f}")
            self.samples.append(row)
            self.space.hide()
            self.canvas.show()
            self.plot_prfd(self.samples)
            return
        index = row["index"]
        label = ("Current", "Linear seed")[index] if index < 2 else f"Trial {index-1}/{self.budget.value()}"
        verdict = ", ".join(row["violations"]) or "within quality limits"
        self.summary.setText(f"{label} · Max Bmag {row['worst']:.6g} · {verdict}")

    def display(self, report, historical=False):
        self.space.hide()
        self.report = report
        rows, best = report["history"], report["best"]
        options = report["options"]
        prefix = "Historical · " if historical else ""
        label = "No feasible point"
        if best is not None:
            winner = rows[best]
            label = "Keep current" if best == 0 else "Keep linear seed" if best == 1 else f"Trial {best-1}"
            label += " · " + ("target met" if winner["worst"] <= 1+report["tolerance"] else "above target")
            label += f" · Bmag X/Y {winner['x']['bmag']:.6g} / {winner['y']['bmag']:.6g}"
            for p in "xy":
                if rows[0][p]["bmag"] <= 1+report["tolerance"] < winner[p]["bmag"]:
                    label += f"\n{p.upper()} moved outside tolerance from {rows[0][p]['bmag']:.6g}."
        self.summary.setText(prefix+label)
        target = report["target"]
        self.detail.setText(
            f"VM #{report['inputs']['vm_run']['calculation']} · {target['element']} {target['edge']} · "
            f"{options['method']} · {len(rows)-2} trials · ±{options['radius']:g} m⁻² · "
            f"{options['margin']:.2%} margin · {sum(bool(r['violations']) for r in rows)} rejected\n"
            f"Max Bmag · Current {rows[0]['worst']:.6g} → linear seed {rows[1]['worst']:.6g}"
            f" · Limit {1+report['tolerance']:.6g}")
        self.figure.clear()
        ax = self.figure.subplots()
        for invalid, marker, color, name in ((False, "o", "#19bfa3", "Feasible"), (True, "x", "#ea8955", "Rejected")):
            points = [r for r in rows if bool(r["violations"]) == invalid]
            ax.scatter([r["index"]-1 for r in points], [r["worst"] for r in points],
                       s=22, marker=marker, color=color, label=name)
        ax.step(range(-1, len(rows)-1), [rows[r["best"]]["worst"] if r["best"] is not None else float("nan")
                                  for r in rows], where="post", color="#5299df", label="Best")
        ax.axhline(1+report["tolerance"], color="#929fa9", ls="--", lw=1)
        ax.set_ylabel("Max Bmag", fontsize=8)
        ax.set_xlabel("Trial   (−1 current · 0 linear seed)", fontsize=8)
        ax.legend(frameon=False, fontsize=8, ncol=3)
        ax.grid(alpha=.16)
        self.apply_theme(self.colors)
        for widget in (self.canvas, self.view, self.table):
            widget.show()
        self.render_table()

    def display_prfd(self, report):
        self.space.hide()
        self.report = report
        history = report["history"]
        best = history[report["selected"]]
        label = {"hold": "Keep original", "improved": "Improved · above tolerance",
                 "target_met": "Target met"}[report["outcome"]]
        self.summary.setText(f"{label} · Candidate #{best['index']} · VM copy restored")
        measured = max(p["bmag"] for p in report["pooled"].values())
        tracked = max(best["tracking"][p]["bmag"] for p in "xy")
        original = max(history[0]["tracking"][p]["bmag"] for p in "xy")
        self.detail.setText(f"Max Bmag · PRFD {history[0]['score']:.5f} → repeat {measured:.5f} · "
                            f"Tracking {original:.5f} → {tracked:.5f} · Limit {1+report['tolerance']:.5f}\n"
                            f"VM #{report['inputs']['vm_run']['calculation']} · {report['frames']} images · "
                            f"{len(report['blocked'])} rejected steps")
        for widget in (self.canvas, self.view, self.table):
            widget.show()
        self.plot_prfd(history, (best["index"], measured), 1+report["tolerance"])
        self.render_table()

    def plot_prfd(self, history, repeat=None, limit=None):
        self.figure.clear()
        ax = self.figure.subplots()
        for key, color, name in (("measured", "#19bfa3", "PRFD estimate"), ("tracking", "#5299df", "Tracking")):
            ax.plot([max(r[key][p]["bmag"] for p in "xy") for r in history], ".-", color=color, label=name)
        if repeat:
            ax.scatter(*repeat, marker="D", color="#ea8955", label="Repeat")
            ax.axhline(limit, color="#929fa9", ls="--", lw=1)
        ax.set_ylabel("Max Bmag", fontsize=8)
        ax.set_xlabel("Scan   (0 original)", fontsize=8)
        ax.legend(frameon=False, fontsize=8, ncol=3)
        ax.grid(alpha=.16)
        self.apply_theme(self.colors)

    def prfd_rows(self, mode):
        report = self.report
        history = report["history"]
        best = history[report["selected"]]
        if mode == 0:
            return ["Quad", "Original", "Candidate", "ΔK₁"], [
                [q, v, best["k1"][q], best["k1"][q]-v] for q, v in history[0]["k1"].items()]
        if mode == 1:
            return ["QT06 exit", "Target", "PRFD start", "PRFD repeat", "Track start", "Track final"], [
                [p.upper()+" "+title, report["target"][p].get(k, 1.), history[0]["measured"][p][k],
                 report["pooled"][p][k], history[0]["tracking"][p][k], best["tracking"][p][k]]
                for p in "xy" for k, title in (("beta", "β [m]"), ("alpha", "α"), ("bmag", "Bmag"))]
        return ["Scan", "PRFD X", "PRFD Y", "Tracking X", "Tracking Y"], [
            [r["index"]]+[r[key][p]["bmag"] for key in ("measured", "tracking") for p in "xy"] for r in history]

    def render_table(self):
        if self.report is None:
            return
        history, best = self.report["history"], self.report.get("best")
        selected = [history[0], history[1], history[best] if best is not None else None]
        mode = self.view.currentIndex()
        if "pooled" in self.report:
            headers, rows = self.prfd_rows(mode)
        elif mode == 0:
            headers = ["Magnet", "Current", "Linear seed", "Best"]
            rows = [[n]+[r["k1"][n] if r else None for r in selected] for n in history[0]["k1"]]
        elif mode == 1:
            headers = ["Metric", "Current", "Linear seed", "Best"]
            rows = [["Lost"]+[r["lost"] if r else None for r in selected]]
            for p in "xy":
                for key, label in (("bmag", "Bmag"), ("beta", "β [m]"), ("alpha", "α"),
                                   ("norm_um", "εₙ [µm]"), ("peak_mm", "Peak [mm]")):
                    rows.append([p.upper()+" "+label]+[r[p][key] if r else None for r in selected])
        else:
            headers = ["Point", "Bmag X", "Bmag Y", "Lost", "Rejected by"]
            rows = [[r["kind"] if i < 2 else str(i-1), r["x"]["bmag"], r["y"]["bmag"], r["lost"],
                     ", ".join(r["violations"]) or "—"] for i, r in enumerate(history)]
        self.table.setColumnCount(len(headers))
        self.table.setHorizontalHeaderLabels(headers)
        self.table.setRowCount(len(rows))
        for i, row in enumerate(rows):
            for j, value in enumerate(row):
                text = "—" if value is None else value if isinstance(value, str) else f"{value:.8g}"
                item = QTableWidgetItem(text)
                item.setTextAlignment(Qt.AlignCenter)
                item.setToolTip(text)
                self.table.setItem(i, j, item)
        self.table.scrollToTop()

    def apply_theme(self, palette):
        self.colors = palette
        if "input_bg" in palette:
            self.controls.setStyleSheet(
                "QFrame#searchControls, QLabel {{ background: transparent; }}"
                "QSpinBox, QDoubleSpinBox {{ background: {input_bg}; color: {input_fg}; "
                "border: 1px solid {input_border}; border-radius: 8px; padding: 5px 8px; "
                "min-height: 16px; }}".format(**palette))
        self.figure.patch.set_facecolor(palette["plot_card_bg"])
        for ax in self.figure.axes:
            ax.set_facecolor(palette["plot_bg"])
            ax.tick_params(colors=palette["plot_text"], labelsize=8)
            for label in (ax.xaxis.label, ax.yaxis.label, *ax.get_legend().get_texts()):
                label.set_color(palette["plot_text"])
            for spine in ax.spines.values():
                spine.set_color(palette["plot_grid"])
        if self.figure.axes:
            self.canvas.draw()
