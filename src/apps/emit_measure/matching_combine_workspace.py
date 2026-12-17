"""Independent A/X and B/Y inputs for the matching workspace."""
from copy import deepcopy
from dataclasses import asdict
import json
import math
from pathlib import Path

from PyQt5.QtCore import Qt
from PyQt5.QtWidgets import (QCheckBox, QComboBox, QFileDialog, QFrame, QHeaderView,
    QHBoxLayout, QLabel, QMenu, QPushButton, QScrollArea, QTableWidget, QTableWidgetItem,
    QVBoxLayout, QWidget)

from .matching import Point, measurement_time
from .matching_combine import (combination_label, combine_measurements, differences, k1_close,
                               import_plane, supplement_snapshot)


class CombineWorkspace(QScrollArea):
    def __init__(self, workspace):
        super().__init__(workspace)
        self.workspace = workspace
        self.setWidgetResizable(True)
        self.setFrameShape(QFrame.NoFrame)
        panel = QWidget()
        self.setWidget(panel)
        layout = QVBoxLayout(panel)
        layout.setContentsMargins(0, 0, 6, 0)
        sources = workspace._card(layout, "Independent measurements")
        self.labels = {}
        self.supplement = {}
        for p, state in (("x", "A"), ("y", "B")):
            row = QHBoxLayout()
            sources.addLayout(row)
            load = QPushButton(f"{state} · Load {p.upper()}")
            menu = QMenu(load)
            for label, method in (("Measurement JSON…", "file"), ("Quad-Scan Result", "scan"),
                                  ("Multi-Screen Result", "multi"), ("From Measurement form", "form")):
                action = menu.addAction(label)
                action.triggered.connect(lambda _, p=p, method=method: self.load(p, method))
                action.setEnabled(method in ("file", "form") or workspace.owner is not None)
            load.setMenu(menu)
            row.addWidget(load)
            self.labels[p] = QLabel()
            self.labels[p].setWordWrap(True)
            row.addWidget(self.labels[p], 1)
            extra = QPushButton(f"K1 {state}…")
            extra.setToolTip("Supplement missing K1 from this measurement's snapshot JSON")
            extra.clicked.connect(lambda _, p=p: self.load(p, "snapshot"))
            row.addWidget(extra)
            self.supplement[p] = extra
        card = workspace._card(layout, "Common entrance", "Choose the first changed quad or earlier. "
                               "Fill blank K1 cells from the corresponding measurement [m⁻²].")
        row = QHBoxLayout()
        card.addLayout(row)
        self.common = QComboBox()
        self.output = QComboBox()
        self.output.addItem("A · X optics", "x")
        self.output.addItem("B · Y optics", "y")
        row.addWidget(self.common, 1)
        row.addWidget(QLabel("Output"))
        row.addWidget(self.output, 1)
        self.table = QTableWidget(0, 4)
        self.table.setHorizontalHeaderLabels(["Quad", "A · K1", "B · K1", "Status"])
        self.table.horizontalHeader().setSectionResizeMode(QHeaderView.Stretch)
        self.table.verticalHeader().hide()
        self.table.setMinimumHeight(112)
        self.table.setMaximumHeight(180)
        card.addWidget(self.table)
        self.confirm = QCheckBox("Same incoming beam and RF, each snapshot verified")
        card.addWidget(self.confirm)
        self.calculate = QPushButton("Reconstruct X/Y")
        self.calculate.setProperty("role", "primary")
        self.calculate.clicked.connect(self.reconstruct)
        card.addWidget(self.calculate)
        self.preview = QLabel()
        self.preview.setWordWrap(True)
        card.addWidget(self.preview)
        actions = QHBoxLayout()
        card.addLayout(actions)
        self.use = QPushButton("Use for Matching")
        self.use.clicked.connect(lambda: self.use_result())
        self.save = QPushButton("Save JSON…")
        self.save.clicked.connect(self.save_result)
        self.twiss = QPushButton("Use for Twiss")
        self.twiss.setVisible(hasattr(workspace.owner, "use_combined_twiss"))
        menu = QMenu(self.twiss)
        for p in "xy":
            menu.addAction(p.upper() + " plane").triggered.connect(lambda _, p=p: self.use_result(p))
        self.twiss.setMenu(menu)
        for button in (self.use, self.twiss, self.save):
            actions.addWidget(button)
        for button in panel.findChildren(QPushButton):
            button.setProperty("compact", "true")
        layout.addStretch()
        self.common.currentIndexChanged.connect(self.refresh)
        self.table.itemChanged.connect(self.edit_k1)
        self.output.currentIndexChanged.connect(self.invalidate)
        self.confirm.toggled.connect(lambda: self.invalidate(reset=False))
        self.reset()

    def reset(self):
        self.inputs = {}
        self.manual = {"x": {}, "y": {}}
        self.output.blockSignals(True)
        self.output.setCurrentIndex(0)
        self.output.blockSignals(False)
        self.update_sources()

    def invalidate(self, *_, reset=True):
        self.result = None
        if reset:
            self.confirm.setChecked(False)
        self.preview.clear()
        self.calculate.setEnabled(self.confirm.isChecked() and len(self.inputs) == 2
                                  and bool(self.common.currentData()))
        for button in (self.use, self.twiss, self.save):
            button.setEnabled(False)

    def load(self, p, method):
        try:
            w = self.workspace
            if method in ("file", "snapshot"):
                path, _ = QFileDialog.getOpenFileName(self, f"{p.upper()} measurement / K1", "", "JSON (*.json)")
                if not path:
                    return
                payload = json.loads(Path(path).read_text())
            elif method == "form":
                payload = asdict(w.measurement(plane=p))
            else:
                payload = w.scan_payload() if method == "scan" else w.multi_payload()
            self.set_source(p, payload, supplement=method == "snapshot")
        except Exception as exc:
            if method != "snapshot":
                self.inputs.pop(p, None)
                self.manual[p].clear()
            self.update_sources()
            self.workspace.error(exc)

    def set_source(self, p, payload, supplement=False):
        w = self.workspace
        if supplement:
            source = supplement_snapshot(w.model, self.inputs[p], payload)
            for q, text in self.manual[p].items():
                if text and "K1" in source.overrides.get(q, {}) and not k1_close(text, source.overrides[q]["K1"]):
                    raise ValueError(f"{q}: supplemental K1 conflicts with manual input")
            self.manual[p] = {q: v for q, v in self.manual[p].items()
                              if "K1" not in source.overrides.get(q, {})}
        else:
            source = import_plane(w.model, payload, p, w.context.profile.machine.id, w.context.control_backend.name)
            self.manual[p] = {}
        self.inputs[p] = source
        self.update_sources()

    def update_sources(self):
        model = self.workspace.model
        for p in "xy":
            m = self.inputs.get(p)
            self.supplement[p].setEnabled(bool(m))
            text = "No measurement"
            if m:
                t = m.planes[p]
                text = (f"{m.point.element} {m.point.edge} · {m.energy_mev:g} MeV\n"
                        f"β {t.beta:.6g} m · α {t.alpha:.6g}\n"
                        f"{measurement_time(m.provenance, p) or 'Time unknown'}")
            self.labels[p].setText(text)
        current = self.common.currentData()
        self.common.blockSignals(True)
        self.common.clear()
        self.common.addItem("Select entrance…", None)
        if self.inputs:
            end = min(model.position(m.point) for m in self.inputs.values())
            for q in reversed(model.names[:end + 1]):
                if model.elements[q]["TYPE"].upper() == "QUAD" and model.names.count(q) == 1:
                    self.common.addItem(q, q)
            changed = differences(model, self.inputs)
            # A changed scan magnet alone tells us nothing about upstream optics.
            choice = current
            if not choice and changed and model.names.index(changed[0]) < end:
                choice = changed[0]
            self.common.setCurrentIndex(max(0, self.common.findData(choice)))
        self.common.blockSignals(False)
        self.refresh()

    def refresh(self):
        self.invalidate()
        model = self.workspace.model
        common = self.common.currentData()
        self.confirm.setText(f"Same beam at {common or 'common'} entrance and RF, snapshots verified")
        required = {p: model.required_quads([Point(common), m.point]) if common else []
                    for p, m in self.inputs.items()}
        names = set(differences(model, self.inputs)) if self.inputs else set()
        for path in required.values():
            names.update(path)
        for values in self.manual.values():
            names.update(q for q, text in values.items() if text)
        self.table.blockSignals(True)
        self.table.setRowCount(0)
        for q in model.names if model else ():
            if q not in names:
                continue
            row = self.table.rowCount()
            self.table.insertRow(row)
            for col, p in enumerate((None, "x", "y", None)):
                m = self.inputs.get(p)
                value = m.overrides.get(q, {}).get("K1") if m else None
                editable = value is None and m is not None and (q in required[p] or q in self.manual[p])
                text = str(value) if value is not None else "—"
                if editable:
                    text = self.manual[p].get(q, "")
                item = QTableWidgetItem(q if col == 0 else text)
                if not editable:
                    item.setFlags(item.flags() & ~Qt.ItemIsEditable)
                self.table.setItem(row, col, item)
            self.row_status(row)
        self.table.blockSignals(False)

    def row_status(self, row):
        a, b = (self.table.item(row, col).text().strip() for col in (1, 2))
        if not a or not b:
            text = "Missing"
        elif "—" in (a, b):
            text = "—"
        else:
            try:
                x, y = float(a), float(b)
                if not math.isfinite(x) or not math.isfinite(y):
                    raise ValueError
                text = "Same" if k1_close(x, y) else "Different"
            except ValueError:
                text = "Invalid"
        self.table.item(row, 3).setText(text)

    def edit_k1(self, item):
        if item.column() in (1, 2):
            p = "xy"[item.column() - 1]
            self.manual[p][self.table.item(item.row(), 0).text()] = item.text().strip()
            self.row_status(item.row())
            self.invalidate()

    def reconstruct(self):
        self.invalidate(reset=False)
        model = self.workspace.model
        common = Point(self.common.currentData())
        output = self.output.currentData()
        confirmed = self.confirm.isChecked()
        inputs = deepcopy(self.inputs)
        for p, m in inputs.items():
            manual = {}
            for q, text in self.manual[p].items():
                if not text:
                    continue
                try:
                    value = float(text)
                    if not math.isfinite(value):
                        raise ValueError
                except ValueError:
                    self.preview.setText(f"Invalid K1 · {p.upper()} · {q}")
                    return
                m.overrides.setdefault(q, {})["K1"] = manual[q] = value
            m.provenance["manual_k1"] = manual
        self.preview.setText("Reconstructing…")
        self.workspace.run_task(
            lambda cancel: combine_measurements(model, inputs, common, output, confirmed=confirmed, cancelled=cancel),
            self.show_result, lambda failure: self.preview.setText(failure["message"]))

    def show_result(self, result):
        self.result = result
        lines = [combination_label(result.provenance["combination"]),
                 f"{result.point.element} {result.point.edge} · {result.energy_mev:.9g} MeV"]
        for p in "xy":
            t = result.planes[p]
            lines.append(f"{p.upper()} · β {t.beta:.7g} m · α {t.alpha:.7g} · ε {t.emittance*1e6:.6g} mm mrad")
        self.preview.setText("\n".join(lines))
        for button in (self.use, self.twiss, self.save):
            button.setEnabled(True)

    def use_result(self, plane=None):
        try:
            w = self.workspace
            w.model.assert_unchanged(self.result.provenance["combination"]["fingerprint"])
            if plane:
                w.owner.use_combined_twiss(self.result, plane)
            else:
                w.populate(self.result)
                w.input_tabs.setCurrentIndex(0)
        except Exception as exc:
            self.workspace.error(exc)

    def save_result(self):
        path, _ = QFileDialog.getSaveFileName(self, "Save combined measurement", "combined.json", "JSON (*.json)")
        if path:
            try:
                Path(path).write_text(json.dumps(asdict(self.result), indent=2, allow_nan=False))
            except Exception as exc:
                self.workspace.error(exc)
