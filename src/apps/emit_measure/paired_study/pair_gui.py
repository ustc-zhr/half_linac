"""HALF paired-study console. Synthetic runs and sealed-archive review only."""
from dataclasses import replace
from datetime import datetime
from pathlib import Path
from threading import Event

from PyQt5.QtCore import Qt, QThread, pyqtSignal
from PyQt5.QtWidgets import (
    QAbstractItemView, QAbstractSpinBox, QApplication, QComboBox, QDoubleSpinBox, QFileDialog, QFrame,
    QGridLayout, QHBoxLayout, QHeaderView, QLabel, QLineEdit, QPlainTextEdit, QProgressBar,
    QPushButton, QSplitter, QStackedWidget, QTableWidget, QTableWidgetItem, QVBoxLayout, QWidget,
)

from half_linac.src.shared.app_theme import resolve_initial_theme
from .pair_demo import demo_pair
from .pair_report import export_pairs, replay_pair
from .pair_style import apply_theme
from .r1_demo import smoke_plan

LABELS = ("Verified gain G", "Charge pass rate H", "Signed change", "Passing / valid",
          "On-time / late windows", "Full scans", "Baseline 1 / 2", "Verification 1 / 2",
          "Final charge + fit", "Total wall time", "Restoration")
METHODS = {"E": "InfoBAX", "C": "consBO"}


def _label(text, role=None):
    label = QLabel(text)
    label.setTextFormat(Qt.PlainText)
    label.setProperty("role", role)
    return label


def _button(text, slot, role="subtle"):
    button = QPushButton(text)
    button.setProperty("role", role)
    button.clicked.connect(slot)
    return button


def _card():
    panel = QFrame()
    panel.setProperty("card", True)
    return panel


def _number(value, unit="", factor=1):
    return "—" if value is None else f"{value * factor:.2f}{unit}"


def _pair(values):
    return " / ".join(_number(x) for x in values) or "—"


class Worker(QThread):
    progress = pyqtSignal(str, str, object)

    def __init__(self, task):
        super().__init__()
        self.task = task
        self.stop = Event()
        self.result = self.error = None

    def run(self):
        try:
            self.result = self.task(self)
        except Exception as exc:
            self.error = f"{type(exc).__name__}: {exc}"


class PairConsole(QWidget):
    def __init__(self, parent=None):
        super().__init__(parent)
        self.setObjectName("pairConsole")
        self.setWindowTitle("Paired emittance study · HALF")
        self.setMinimumSize(990, 690)
        self.resize(1150, 755)
        self.dark = resolve_initial_theme() == "dark"
        self.worker = self.report = self.root = None
        layout = QVBoxLayout(self)
        layout.setContentsMargins(18, 16, 18, 12)
        layout.setSpacing(12)
        header = QHBoxLayout()
        title = _label("Paired emittance study")
        title.setObjectName("appTitle")
        header.addWidget(title)
        header.addSpacing(9)
        header.addWidget(_label("HALF   /   PRF09   /   Horizontal", "muted"))
        header.addStretch()
        self.new = _button("New demo", self.reset)
        self.open = _button("Open pair…", self.open_pair)
        self.export = _button("Export CSV…", self.export_csv)
        self.theme = _button("", self.toggle_theme)
        for button in (self.new, self.open, self.export, self.theme):
            header.addWidget(button)
        layout.addLayout(header)
        strip = _card()
        status = QHBoxLayout(strip)
        status.setContentsMargins(15, 12, 12, 12)
        self.values = []
        for caption in ("ACTIVE ARM", "PHASE", "SEARCH LEFT", "SEARCH WINDOWS", "CANDIDATE"):
            marker = QFrame()
            marker.setObjectName("signal")
            marker.setFixedWidth(4)
            status.addWidget(marker)
            stack = QVBoxLayout()
            stack.setSpacing(3)
            stack.addWidget(_label(caption, "caption"))
            self.values.append(_label("—", "value"))
            stack.addWidget(self.values[-1])
            status.addLayout(stack, 1)
        layout.addWidget(strip)
        self.bar = QProgressBar()
        self.bar.setRange(0, 1000)
        self.bar.setFixedHeight(6)
        self.bar.setTextVisible(False)
        layout.addWidget(self.bar)
        split = QSplitter()
        split.setChildrenCollapsible(False)
        split.setHandleWidth(12)
        split.addWidget(self._setup())
        split.addWidget(self._results())
        split.setSizes([344, 756])
        split.setStretchFactor(1, 1)
        layout.addWidget(split, 1)
        self.notice = _label("")
        self.notice.setWordWrap(True)
        self.notice.setTextInteractionFlags(Qt.TextSelectableByMouse)
        self.notice.setMinimumHeight(32)
        layout.addWidget(self.notice)
        self._theme()
        self.reset()

    def _setup(self):
        panel = _card()
        panel.setMinimumWidth(310)
        layout = QVBoxLayout(panel)
        layout.setContentsMargins(16, 14, 16, 14)
        layout.setSpacing(9)
        heading = QHBoxLayout()
        self.section = _label("Pair setup", "heading")
        heading.addWidget(self.section)
        heading.addStretch()
        heading.addWidget(_label("OFFLINE", "warn"))
        layout.addLayout(heading)
        layout.addWidget(_label("RUN ORDER", "caption"))
        self.order = QComboBox()
        self.order.addItem("1   InfoBAX     →     2   consBO", "EC")
        self.order.addItem("1   consBO     →     2   InfoBAX", "CE")
        layout.addWidget(self.order)
        self.limits = []
        grid = QGridLayout()
        for i, key in enumerate(("ICT1 minimum", "ICT2 minimum", "Drift alert")):
            editor = QDoubleSpinBox()
            editor.setDecimals(2)
            editor.setButtonSymbols(QAbstractSpinBox.NoButtons)
            editor.setRange(.01 if i < 2 else 0., 10000.)
            editor.setSuffix(" pC" if i < 2 else " %")
            editor.setKeyboardTracking(False)
            editor.setFocusPolicy(Qt.StrongFocus)
            grid.addWidget(_label(key), i, 0)
            grid.addWidget(editor, i, 1)
            self.limits.append(editor)
        layout.addLayout(grid)
        self.protocol = _label("", "muted")
        self.protocol.setWordWrap(True)
        layout.addWidget(self.protocol)
        layout.addStretch()
        phases = QGridLayout()
        phases.setVerticalSpacing(4)
        self.times = {}
        for j, title in enumerate(("WALL TIME (s)", "E", "C")):
            phases.addWidget(_label(title, "caption"), 0, j)
        for i, name in enumerate(("baseline", "search", "verification", "restore"), start=1):
            phases.addWidget(_label(name.capitalize(), "muted"), i, 0)
            for j, method in enumerate("EC", start=1):
                cell = _label("—")
                phases.addWidget(cell, i, j)
                self.times[method, name] = cell
        layout.addLayout(phases)
        layout.addStretch()
        layout.addWidget(_label("PAIR DIRECTORY", "caption"))
        self.path = QLineEdit()
        self.path.textChanged.connect(self.path.setToolTip)
        layout.addWidget(self.path)
        actions = QHBoxLayout()
        self.start = _button("Run demo pair", self.start_pair, "control")
        self.stop = _button("Stop && restore", self.stop_pair, "danger")
        actions.addWidget(self.start, 1)
        actions.addWidget(self.stop)
        layout.addLayout(actions)
        self.inputs = [self.order, *self.limits, self.path]
        return panel

    def _results(self):
        panel = _card()
        layout = QVBoxLayout(panel)
        layout.setContentsMargins(14, 12, 14, 12)
        heading = QHBoxLayout()
        self.heading = _label("Pair comparison", "heading")
        heading.addWidget(self.heading)
        heading.addStretch()
        self.details = _button("View evidence", self.toggle_details)
        heading.addWidget(self.details)
        layout.addLayout(heading)
        self.pages = QStackedWidget()
        self.table = QTableWidget(len(LABELS), 4)
        self.table.setHorizontalHeaderLabels(["Measure", "InfoBAX · E", "consBO · C", "E − C"])
        self.table.verticalHeader().hide()
        self.table.setShowGrid(False)
        self.table.setSelectionMode(QAbstractItemView.NoSelection)
        self.table.setEditTriggers(QAbstractItemView.NoEditTriggers)
        self.table.horizontalHeader().setSectionResizeMode(QHeaderView.Stretch)
        self.table.horizontalHeader().setSectionResizeMode(0, QHeaderView.ResizeToContents)
        self.table.verticalHeader().setSectionResizeMode(QHeaderView.Stretch)
        self.table.setFocusPolicy(Qt.NoFocus)
        for i, label in enumerate(LABELS):
            for j in range(4):
                item = QTableWidgetItem(label if j == 0 else "—")
                item.setTextAlignment((Qt.AlignLeft if j == 0 else Qt.AlignCenter) | Qt.AlignVCenter)
                if i < 2:
                    font = item.font()
                    font.setBold(True)
                    item.setFont(font)
                self.table.setItem(i, j, item)
        self.pages.addWidget(self.table)
        self.log = QPlainTextEdit()
        self.log.setReadOnly(True)
        self.pages.addWidget(self.log)
        layout.addWidget(self.pages, 1)
        layout.addWidget(_label("Emittance in mm·mrad    /    Rate differences in percentage points (pp)", "muted"))
        return panel

    def _theme(self):
        self.theme.setText("Light theme" if self.dark else "Dark theme")
        apply_theme(self, self.dark)

    def toggle_theme(self):
        self.dark = not self.dark
        self._theme()

    def toggle_details(self):
        self.pages.setCurrentIndex(1 - self.pages.currentIndex())
        shown = self.pages.currentIndex() == 1
        self.details.setText("Comparison" if shown else "View evidence")
        self.heading.setText("Run evidence" if shown else "Pair comparison")

    def _message(self, text, role="muted"):
        self.notice.setText(text)
        self.notice.setToolTip(text)
        self.notice.setProperty("role", role)
        self.notice.style().unpolish(self.notice)
        self.notice.style().polish(self.notice)

    def _buttons(self):
        idle = self.worker is None
        for item in self.inputs + [self.start]:
            item.setEnabled(idle and self.report is None)
        self.new.setEnabled(idle)
        self.open.setEnabled(idle)
        self.stop.setEnabled(not idle and self.operation == "run")
        self.export.setEnabled(idle and self.report is not None)

    def _clear(self):
        self.report = None
        self.bar.setValue(0)
        self.log.clear()
        if self.pages.currentIndex():
            self.toggle_details()
        for i in range(len(LABELS)):
            for j in (1, 2, 3):
                self.table.item(i, j).setText("—")
        for item in (*self.values, *self.times.values()):
            item.setText("—")
        self.values[1].setText("Ready")

    def reset(self):
        self._clear()
        self.operation = None
        self.section.setText("Pair setup")
        self.order.setCurrentIndex(0)
        for box, value in zip(self.limits, (400, 390, 5)):
            box.setValue(value)
        folder = Path(__file__).resolve().parents[4] / "runs" / "emit_pairs"
        self.path.setText(str(folder / datetime.now().strftime("demo_%Y%m%d_%H%M%S_%f")))
        self.protocol.setText("Synthetic signals   ·   169 ticks per arm\n"
                              "QT02   ·   21 settings   ·   3 frames each\n"
                              "Two baselines and two verification scans\n"
                              "E starts with 10 queries. C adds 6 full scans.")
        self._message("Synthetic signals and clock. This demo cannot compare physical performance or control devices.", "warn")
        self._buttons()

    def _begin(self, operation, task):
        self.operation = operation
        self.worker = Worker(task)
        self.worker.progress.connect(self._progress)
        self.worker.finished.connect(self._finished)
        self._buttons()
        self.worker.start()

    def start_pair(self):
        if not self.path.text().strip():
            self._message("Enter a new output directory.", "error")
            return
        self.root = Path(self.path.text()).expanduser().resolve()
        if self.root.exists():
            self._message("This directory already exists. Choose a new one or open the existing pair.", "error")
            return
        self._clear()
        plan = smoke_plan()
        limits = tuple(box.value() for box in self.limits[:2])
        plan = replace(plan, scan=replace(plan.scan, limits_pc=limits))
        order, drift = self.order.currentData(), self.limits[2].value()
        root = self.root
        self.values[1].setText("Preflight")
        self._message("Demo in progress. Each arm must restore its starting point before the next arm can start.")
        self._begin("run", lambda job: demo_pair(
            order, root, plan=plan, drift_limit_pct=drift,
            progress=job.progress.emit, cancelled=job.stop.is_set))

    def stop_pair(self):
        if self.worker is not None and self.operation == "run":
            self.worker.stop.set()
            self.stop.setEnabled(False)
            self._message("Stop requested. Waiting for the active operation and restoration checks.", "warn")

    def open_pair(self):
        name = QFileDialog.getExistingDirectory(self, "Open a sealed pair", str(Path(self.path.text()).parent))
        if name:
            self.load_pair(Path(name))

    def load_pair(self, directory):
        self._clear()
        self.root = directory
        self.path.setText(str(directory))
        self._message("Checking the pair, raw frames, both arm journals and locked recommendations…")
        self.values[1].setText("Verifying")
        self._begin("open", lambda job: replay_pair(directory))

    def export_csv(self):
        root = self.root
        name, _ = QFileDialog.getSaveFileName(self, "Save comparison", str(root / "comparison.csv"),
                                              "CSV files (*.csv)", options=QFileDialog.DontConfirmOverwrite)
        if name:
            self.destination = Path(name)
            if self.destination.exists():
                self._message("The export already exists. Choose a new filename.", "error")
                return
            self._message("Checking sealed records before export…")
            self._begin("export", lambda job: export_pairs([root], name))

    def _progress(self, method, kind, data):
        active, phase, remaining, count, candidate = self.values
        if kind == "arm":
            index = self.order.currentData().index(method) + 1
            active.setText(f"{index} / 2   {METHODS[method]}")
            phase.setText("Baseline")
            self.windows = 0
            self.bar.setValue(0)
            remaining.setText("—")
            count.setText("0")
            candidate.setText("Pending")
            self.log.appendPlainText(f"Arm {index} · {METHODS[method]}")
        elif kind == "search_start":
            phase.setText("Search")
            self.duration = data["deadline_ns"] - data["start_ns"]
            self.deadline = data["deadline_ns"]
            self._tick(data["start_ns"])
        elif kind == "search_exposure":
            self.windows += 1
            count.setText(str(self.windows))
            self._tick(data["completed_ns"])
        elif kind == "published":
            candidate.setText(f"Eligible v{data['version']}")
        elif kind == "lock":
            self._tick(data["at_ns"])
            snap = data["snapshot"]
            candidate.setText(f"Locked v{snap['version']}" if snap else "None")
            phase.setText("Verification" if snap else "Restore")
            self.log.appendPlainText("  " + candidate.text())
        elif kind == "scan_score":
            if data["phase"] != "search":
                status = "pass" if data["passed"] else "fail"
                self.log.appendPlainText(f"  {data['phase']}  {data['scan_id']}  {status}")
        elif kind == "recovery":
            phase.setText("Restored" if data["verified"] else "Restore failed")
        elif kind == "arm_end":
            self._column(method, data)
            self.log.appendPlainText("  Recovery · " + data["result"]["restoration"])

    def _tick(self, now):
        left = max(0, self.deadline - now)
        self.values[2].setText(f"{left} ticks")
        self.bar.setValue(min(1000, round(1000 * (1 - left / self.duration))))

    def _column(self, method, arm):
        result = arm["result"]
        m, t = result["metrics"], result["timing"]
        checks = " / ".join("Pass" if v else "Fail" for v in m["verification_pass"])
        cells = [_number(m["G"], "%"), _number(m["H"], "%", 100), _number(m["signed_percent"], "%"),
                 f"{t['hits']} / {t['valid']}", f"{t['on_time']} / {t['late']}",
                 str(arm["full_scans"]), _pair(m["baseline_mm_mrad"]), _pair(m["verification_mm_mrad"]),
                 checks or "—", _number(arm["elapsed_s"]["total"], " s"),
                 result["restoration"].replace("_", " ").capitalize()]
        for (which, name), cell in self.times.items():
            if which == method:
                cell.setText(_number(arm["elapsed_s"][name]))
        for i, value in enumerate(cells):
            self.table.item(i, 1 if method == "E" else 2).setText(value)

    def _display(self, report):
        self.report = report
        self.section.setText("Archived settings")
        self.path.setText(str(self.root))
        self.order.setCurrentIndex(self.order.findData(report["order"]))
        for box, value in zip(self.limits, (*report["limits_pc"], report["drift_limit_pct"])):
            box.setMaximum(max(box.maximum(), value))
            box.setValue(value)
        synthetic = report["clock"] != "monotonic_ns"
        duration = report["search_ns"]
        budget = f"{duration} ticks" if synthetic else f"{duration/1e9:.2f} s"
        self.protocol.setText(f"{report['backend'].upper()}   ·   {budget} per arm\n"
                              f"Between-arm drift   ·   {_number(report['baseline_gap_pct'], '%')}\n"
                              f"Config   ·   {report['config_sha256'][:16]}")
        self.log.setPlainText(f"Pair  {report['pair_id']}\nOrder  {report['order']}\n"
                              f"Protocol SHA-256  {report['config_sha256']}\n")
        for name in report["order"]:
            if name not in report["arms"]:
                continue
            arm = report["arms"][name]
            self._column(name, arm)
            r = arm["result"]
            self.log.appendPlainText(
                f"{METHODS[name]}   ·   {r['metrics']['result']}\n"
                f"  Locked currents (A)    {r['locked_current_a']}\n"
                f"  Verification ICT1 / ICT2 (pC)    {arm['verification_pc']}\n"
                f"  Search scans    {arm['search_scans']}\n"
                f"  Within-arm baseline drift    {_number(arm['baseline_gap_pct'], '%')}\n"
                f"  Computation and logging (s)    {_number(arm['elapsed_s']['compute_and_log'])}\n"
                f"  Recovery    {r['restoration']}\n")
        for i, field in enumerate(("delta_G_pp", "delta_H_pp")):
            self.table.item(i, 3).setText(_number(report[field], " pp"))
        self.values[0].setText(" → ".join(report["order"]))
        self.values[1].setText("Complete" if report["complete"] else "Incomplete")
        self.values[2].setText("Closed")
        self.values[3].setText(str(sum(a["result"]["timing"]["attempts"] for a in report["arms"].values())))
        locks = sum(a["result"]["locked_current_a"] is not None for a in report["arms"].values())
        self.values[4].setText(f"{locks} / 2 locked")
        self.bar.setValue(1000 if report["complete"] else 0)
        if report["reason"]:
            self._message(report["reason"], "error")
        elif report["flags"]:
            self._message("Drift alert · " + ", ".join(report["flags"]) + ". Pair retained.", "warn")
        elif synthetic:
            self._message("Both arms restored. Synthetic values check the workflow only.", "ok")
        else:
            self._message("Both arm archives verified. Read-only review.", "ok")

    def _finished(self):
        job = self.worker
        self.worker = None
        job.deleteLater()
        if job.error:
            self._message(job.error, "error")
            if self.operation != "export":
                self.values[1].setText("Check failed")
        elif self.operation == "export":
            self._message(f"Verified CSV saved to {self.destination}", "ok")
        else:
            self._display(job.result)
        self._buttons()

    def closeEvent(self, event):
        if self.worker is not None:
            self.stop_pair()
            event.ignore()
            return
        super().closeEvent(event)


def launch():
    app = QApplication.instance() or QApplication([])
    app.setStyle("Fusion")
    console = PairConsole()
    console.show()
    return app.exec_()
