"""Read-only, plane-aware progress for the current matching chain."""
import math

from PyQt5.QtCore import Qt
from PyQt5.QtWidgets import (QAbstractItemView, QFrame, QHeaderView, QLabel, QTableWidget,
                             QTableWidgetItem, QVBoxLayout)

from .matching import progress_rows


def compact_result_table(table):
    table.setStyleSheet("QTableWidget { font-size: 13px; } QTableWidget::item { padding: 1px 3px; }")
    table.verticalHeader().hide()
    table.verticalHeader().setMinimumSectionSize(22)
    table.verticalHeader().setDefaultSectionSize(22)
    table.horizontalHeader().setFixedHeight(24)
    table.horizontalHeader().setSectionResizeMode(QHeaderView.Stretch)
    table.setEditTriggers(QAbstractItemView.NoEditTriggers)
    table.setSelectionBehavior(QAbstractItemView.SelectRows)
    table.setAlternatingRowColors(True)


class TargetOpticsTable(QTableWidget):
    """Compare both planes at one boundary, using the target frozen in the result."""

    def __init__(self):
        super().__init__(0, 7)
        self.setHorizontalHeaderLabels(["Target", "X β [m]", "X α", "X Bmag", "Y β [m]", "Y α", "Y Bmag"])
        compact_result_table(self)
        self.horizontalHeader().setSectionResizeMode(0, QHeaderView.ResizeToContents)

    def _display(self, heading, rows):
        self.horizontalHeaderItem(0).setText(heading)
        self.setRowCount(len(rows))
        for row, (label, values) in enumerate(rows):
            for col, value in enumerate([label, *values]):
                text = label if col == 0 else "—" if value is None else f"{value:.6g}"
                item = QTableWidgetItem(text)
                item.setTextAlignment(Qt.AlignCenter)
                item.setToolTip("" if value is None else str(value))
                if row == 0:
                    font = item.font()
                    font.setBold(True)
                    item.setFont(font)
                self.setItem(row, col, item)
        self.setFixedHeight(self.verticalHeader().length() + self.horizontalHeader().height() + 4)

    def preview(self, mode, values):
        cells = []
        for p in "xy":
            beta, alpha = values[p, "beta"], values[p, "alpha"]
            cells.extend([beta, alpha, 1. if beta is not None and alpha is not None else None])
        self._display("Target", [(mode, cells)])

    def display(self, result, row, comparison):
        mode = "Custom" if result.request.get("target_twiss") is not None else "Design"
        rows = []
        for label, planes, bmag in (
            (mode, row["goal"], dict.fromkeys("xy", 1.)),
            ("Before", {p: result.current[p][-1] for p in "xy"}, row["before"]),
            (f"Step {row['fraction']:.0%}", {p: result.candidate[p][-1] for p in "xy"}, row["after"]),
        ):
            rows.append((label, [v for p in "xy" for v in (planes[p]["beta"], planes[p]["alpha"], bmag[p])]))
        if comparison:
            label = {"measured": "Measured", "combined_transport": "Reconstructed"}.get(
                comparison["kind"], "Transported")
            values = []
            for p in "xy":
                measured = comparison["planes"][p]["measured"] or {}
                values.extend([measured.get("beta"), measured.get("alpha"), row["recheck"].get(p)])
            rows.append((label, values))
        self._display(f"Round {row['round']}", rows)


def source_label(source):
    if source["source"] == "previous":
        return f"From R{source['round_number']}"
    return source["source"].capitalize()


def trend(rows, p):
    last = rows[-1]
    if last["sources"][p]["source"] != "measured":
        return None
    for row in reversed(rows[:-1]):
        if row["sources"][p]["source"] == "measured":
            return row["round"], last["before"][p] - row["before"][p]
    return None


def guidance(rows, tolerance):
    last = rows[-1]
    if last["status"] == "no_usable_suggestion":
        return "Pause · No usable step. Review the solver diagnostics."
    if any(s["source"] != "measured" for s in last["sources"].values()):
        return "Review · Single-plane or reconstructed input. Verify both planes before accepting."
    if max(last["before"].values()) <= 1 + tolerance:
        return "Pause · Current estimate within tolerance. Recheck before adjusting."
    if any((change := trend(rows, p)) and change[1] > 1e-9 for p in "xy"):
        return "Pause · A plane has worsened. Review the beam and K1 snapshot."
    if any(last["after"][p] > last["before"][p] + 1e-9 for p in "xy"):
        return "Review · The proposed step increases Bmag in one plane."
    return "Remeasure after any change before deciding on another step."


class MatchingProgress(QFrame):
    def __init__(self):
        super().__init__()
        self.setObjectName("plotCard")
        layout = QVBoxLayout(self)
        self.hint = QLabel("Calculate a suggestion or open a matching archive.")
        self.hint.setWordWrap(True)
        layout.addWidget(self.hint)
        self.table = QTableWidget(0, 6)
        self.table.setHorizontalHeaderLabels(
            ["Round", "Step", "X input", "X Bmag", "Y input", "Y Bmag"])
        self.table.verticalHeader().hide()
        self.table.setEditTriggers(QAbstractItemView.NoEditTriggers)
        self.table.setSelectionBehavior(QAbstractItemView.SelectRows)
        self.table.setAlternatingRowColors(True)
        self.table.setStyleSheet("QTableWidget { font-size: 13px; }")
        self.table.horizontalHeader().setSectionResizeMode(QHeaderView.ResizeToContents)
        self.table.horizontalHeader().setStretchLastSection(True)
        layout.addWidget(self.table)
        self.change = QLabel()
        self.change.setWordWrap(True)
        layout.addWidget(self.change)
        self.recheck = QLabel()
        self.recheck.setWordWrap(True)
        layout.addWidget(self.recheck)
        self.settings = QTableWidget(0, 4)
        self.settings.setHorizontalHeaderLabels(["Quad", "Working K1", "Suggested K1", "Recheck K1"])
        self.settings.horizontalHeader().setSectionResizeMode(QHeaderView.Stretch)
        self.settings.verticalHeader().hide()
        self.settings.setStyleSheet("QTableWidget { font-size: 13px; }")
        self.settings.setEditTriggers(QAbstractItemView.NoEditTriggers)
        self.settings.setAlternatingRowColors(True)
        layout.addWidget(self.settings)
        self.table.currentCellChanged.connect(self.show_round)
        note = QLabel("Bmag at the target · Current estimate → step prediction. "
                      "Each round uses its own K1 snapshot. See Apply & verify for remeasurement.")
        note.setWordWrap(True)
        layout.addWidget(note)

    def show_round(self, index, *_):
        if index < 0 or index >= len(self.rows):
            return
        row = self.rows[index]
        kind = {"combined_transport": "Combined estimate", "measured": "Measured",
                "remeasurement_transport": "Transported estimate"}.get(row.get("recheck_kind"))
        text = kind or "No remeasurement"
        if row.get("recheck_basis") == "applied":
            text = "Reconstructed at verified K1"
        elif row.get("recheck_basis") == "working":
            text = "Working point · Execution unverified"
        if kind:
            for p in "xy":
                value = row["recheck"].get(p)
                text += f"   {p.upper()} " + ("—" if value is None else f"{value:.6f}")
        self.recheck.setText(f"Round {row['round']} · {text}")
        magnets = row.get("magnets", {})
        self.settings.setRowCount(len(magnets))
        for i, (q, k) in enumerate(magnets.items()):
            reference = row.get("reference_k1") or row["executed"]
            for col, value in enumerate((q, k["current"], k["suggested"], reference.get(q))):
                item = QTableWidgetItem(str(value) if col == 0 else "—" if value is None else f"{float(value):.8g}")
                item.setTextAlignment(Qt.AlignCenter)
                item.setToolTip("" if value is None else str(value))
                self.settings.setItem(i, col, item)

    def display(self, result, comparison=None):
        rows = progress_rows(result, comparison)
        target = rows[-1]["target"]
        # Do not present earlier rounds for a different boundary or Twiss as a common series.
        for index in range(len(rows) - 2, -1, -1):
            # A replay on another platform can shift design optics in the last few digits.
            if rows[index]["target"] != target or any(
                    not math.isclose(rows[index]["goal"][p][key], rows[-1]["goal"][p][key],
                                     rel_tol=1e-12, abs_tol=1e-12)
                    for p in "xy" for key in ("alpha", "beta")):
                rows = rows[index + 1:]
                break
        advice = guidance(rows, result.request["tolerance"])
        self.rows = rows
        self.hint.setText(f"{target['element']} {target['edge']} · {advice}")
        self.table.setRowCount(len(rows))
        for i, row in enumerate(rows):
            point = row["target"]
            labels = [str(row["round"]), f"{row['fraction']:.0%}"]
            for p in "xy":
                labels.extend([source_label(row["sources"][p]),
                               f"{row['before'][p]:.5f} → {row['after'][p]:.5f}"])
            for col, text in enumerate(labels):
                item = QTableWidgetItem(text)
                item.setTextAlignment(Qt.AlignCenter)
                item.setToolTip(f"{point['element']} {point['edge']} · {row['status']}\n{text}")
                self.table.setItem(i, col, item)
        self.table.setCurrentCell(len(rows)-1, 0)
        self.show_round(len(rows)-1)
        self.table.scrollToBottom()
        changes = []
        for p in "xy":
            delta = trend(rows, p)
            text = f"{delta[1]:+.6f} vs R{delta[0]}" if delta else "—"
            changes.append(f"{p.upper()} {text}")
        self.change.setText("Δ current Bmag · Measured inputs only    " + "    ".join(changes))
        return advice
