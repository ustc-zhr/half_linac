"""Independent A/X and B/Y inputs for the matching workspace."""
from copy import deepcopy
from dataclasses import asdict
import json
import math
from pathlib import Path
from uuid import uuid4

from PyQt5.QtCore import Qt
from PyQt5.QtWidgets import (QButtonGroup, QCheckBox, QComboBox, QFileDialog, QFrame, QGridLayout, QHeaderView,
    QHBoxLayout, QLabel, QLayout, QMenu, QPushButton, QScrollArea, QTableWidget, QTableWidgetItem,
    QVBoxLayout, QWidget)

from .matching import Point, measurement_time
from .matching_import import measurement_from_dict
from . import matching_dual_state as dual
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
        layout.setContentsMargins(0, 6, 6, 0)
        layout.setSizeConstraint(QLayout.SetMinimumSize)
        self.round = None
        self.dual = QCheckBox("Dual-state · QT02 / PRF09")
        self.dual.setToolTip("Capture K1 through PRF09 for both scans. A also records QT05–06 when available. "
                             "Select the plane and start each scan manually.")
        self.round_label = QLabel()
        self.round_label.setWordWrap(True)
        self.next = QPushButton("Next round")
        self.next.clicked.connect(workspace.start_next_round)
        header = QHBoxLayout()
        header.addWidget(self.dual, 1)
        header.addWidget(self.next)
        layout.addLayout(header)
        layout.addWidget(self.round_label)
        target = QGridLayout()
        target.setVerticalSpacing(2)
        self.target_label = QLabel("Target Twiss")
        self.target_label.setWordWrap(True)
        target.addWidget(self.target_label, 0, 0, 2, 1)
        self.target_values = {}
        for row, plane in enumerate("xy"):
            for column, key in enumerate(("beta", "alpha"), 1):
                label = QLabel()
                self.target_values[plane, key] = label
                target.addWidget(label, row, column)
        self.edit_target = QPushButton("Edit…")
        self.edit_target.setToolTip("Edit the matching target in Measurement.")
        self.edit_target.clicked.connect(workspace.open_target_settings)
        target.addWidget(self.edit_target, 0, 3, 2, 1)
        target.setColumnStretch(0, 4)
        target.setColumnStretch(1, 3)
        target.setColumnStretch(2, 2)
        layout.addLayout(target)
        working = QHBoxLayout()
        self.working_label = QLabel()
        self.working_label.setWordWrap(True)
        self.capture_working = QPushButton("Capture current K1")
        self.capture_working.setToolTip("Read QL27 and QT01–06 before changing the scan settings. No writes.")
        self.capture_working.clicked.connect(self.capture_point)
        working.addWidget(self.working_label, 1)
        working.addWidget(self.capture_working)
        layout.addLayout(working)
        self.capture = QWidget()
        row = QHBoxLayout(self.capture)
        row.setContentsMargins(0, 0, 0, 0)
        row.addWidget(QLabel("Next scan"))
        self.capture_group = QButtonGroup(self.capture)
        self.capture_buttons = {}
        for p, state in (("x", "A"), ("y", "B")):
            button = QPushButton(f"{state} · Measure {p.upper()}")
            button.setCheckable(True)
            button.setProperty("twissMetric", True)
            button.setToolTip("Select the plane for the next QT02 / PRF09 scan. "
                              "Start it manually in Quad-Scan. QL27 is not changed.")
            self.capture_group.addButton(button)
            self.capture_buttons[p] = button
            row.addWidget(button, 1)
        layout.addWidget(self.capture)
        sources = workspace._card(layout, "Independent measurements")
        self.source_card = sources.parentWidget()
        self.labels = {}
        self.supplement = {}
        self.generic_actions = []
        for p, state in (("x", "A"), ("y", "B")):
            row = QHBoxLayout()
            sources.addLayout(row)
            load = QPushButton(f"{state} · Load {p.upper()}")
            menu = QMenu(load)
            for label, method in (("Measurement JSON…", "file"), ("Quad-Scan Result", "scan"),
                                  ("Multi-Screen Result", "multi"), ("From Measurement form", "form")):
                action = menu.addAction(label)
                if method in ("form", "multi"):
                    self.generic_actions.append(action)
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
        card = workspace._card(layout, "Optics & K1 [m⁻²]")
        card.setSpacing(6)
        self.path_options = QWidget()
        options = QVBoxLayout(self.path_options)
        options.setContentsMargins(0, 0, 0, 0)
        hint = QLabel("Common entrance · Choose the first changed quad or earlier. "
                      "Fill blank K1 cells from the corresponding snapshot.")
        hint.setWordWrap(True)
        options.addWidget(hint)
        row = QHBoxLayout()
        options.addLayout(row)
        card.addWidget(self.path_options)
        self.common = QComboBox()
        self.output = QComboBox()
        self.output.addItem("A · X optics", "x")
        self.output.addItem("B · Y optics", "y")
        row.addWidget(self.common, 1)
        row.addWidget(QLabel("Output"))
        row.addWidget(self.output, 1)
        self.table = QTableWidget(0, 6)
        self.table.setHorizontalHeaderLabels(["Quad", "A · K1", "B · K1", "Status", "Role", "Match · K1"])
        self.table.setWordWrap(False)
        self.table.horizontalHeader().setMinimumSectionSize(42)
        self.table.horizontalHeader().setSectionResizeMode(QHeaderView.Stretch)
        self.table.horizontalHeader().moveSection(5, 3)
        for col in (0, 3, 4):
            self.table.horizontalHeader().setSectionResizeMode(col, QHeaderView.ResizeToContents)
        self.table.verticalHeader().hide()
        self.table.verticalHeader().setMinimumSectionSize(23)
        self.table.verticalHeader().setDefaultSectionSize(23)
        self.table.horizontalHeader().setFixedHeight(24)
        self.table.setStyleSheet("QTableWidget { font-size: 12px; } QTableWidget::item { padding: 1px 2px; } "
                                 "QHeaderView::section { padding: 1px 2px; }")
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
        self.compare = QPushButton("Compare previous")
        self.compare.clicked.connect(self.compare_previous)
        header.addWidget(self.compare)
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
        self.dual.toggled.connect(self.toggle_dual)
        self.reset()

    def reset(self):
        self.dual.blockSignals(True)
        self.dual.setChecked(False)
        self.dual.blockSignals(False)
        self.round = None
        w = self.workspace
        self.dual.setVisible(bool(w.model and w.context.machine.id == "half" and dual.supported(w.model)))
        self.clear_pair()

    def clear_pair(self):
        self.clear_capture()
        for action in self.generic_actions:
            action.setVisible(not self.round)
        self.use.setVisible(not self.round)
        self.path_options.setVisible(not self.round)
        self.table.setColumnHidden(4, not self.round)
        self.table.setColumnHidden(5, not self.round)
        self.inputs = {}
        self.manual = {"x": {}, "y": {}}
        self.output.blockSignals(True)
        self.output.setCurrentIndex(0)
        self.output.blockSignals(False)
        self.update_sources()

    def invalidate(self, *_, reset=True):
        if self.round and self.result:
            self.workspace.invalidate()
            self.workspace.clear_dual_comparison()
        self.result = None
        if reset:
            self.confirm.setChecked(False)
        self.preview.clear()
        self.preview.setMinimumHeight(0)
        self.calculate.setEnabled(self.confirm.isChecked() and len(self.inputs) == 2
                                  and bool(self.common.currentData()))
        for button in (self.use, self.twiss, self.save):
            button.setEnabled(False)
        self.update_round()

    def toggle_dual(self, checked):
        w = self.workspace
        if not checked:
            self.reset()
            return
        if w.iterative and (not w.previous or w.previous.start != dual.START
                            or w.result.request["target"] != asdict(dual.TARGET)):
            self.dual.setChecked(False)
            w.status.setText("Use New match or load a previous QT01 → QT06 exit match.")
            return
        self.begin_round()

    def begin_round(self):
        w = self.workspace
        self.round = dual.DualRound(w.execution_runs, w.previous, self.round)
        if w.previous:
            self.round.applied = w.applied_point()
            w.clear_dual_comparison()
        self.clear_pair()
        w.new_manual_input()
        names = w.model.required_quads([dual.START, dual.TARGET])
        for i in range(w.presets.count()):
            if list(w.presets.itemData(i)) == names:
                w.presets.setCurrentIndex(i)
                w.select_group()
                break
        w.source.setCurrentText(dual.SOURCE.element)
        w.source_edge.setCurrentText("entrance")
        if not w.previous:
            w.target_mode.setCurrentText("Design")
        w.status.setText("Dual-state · Select A/X or B/Y before each scan, or load both archives. "
                         "No automatic QL27 changes.")

    def capture_point(self):
        w = self.workspace
        if not self.round or self.solved():
            return
        names = list(dual.quad_roles(w.model))
        try:
            w.check_other_operations()
            w.read_snapshot(names, self.set_captured_point)
        except Exception as exc:
            w.error(exc)

    def set_captured_point(self, snapshot):
        w = self.workspace
        try:
            values = {f["element_id"]: float(f["value"]) for f in snapshot["fields"]}
            if set(values) != set(dual.quad_roles(w.model)) or not all(map(math.isfinite, values.values())):
                raise ValueError("Incomplete working point. Read QL27 and QT01–06 again.")
            point = dict(source="captured", k1=values, captured_at=snapshot["created_at"])
            if self.result:
                dual.check_working_point(w.model, self.result, point)
            self.round.save("working_point.json", dict(point, round_id=self.round.id, applied=self.round.applied))
            self.round.captured = point
            if self.result:
                w.populate(dual.matching_input(w.model, self.result, point), same_round=True)
                self.update_working()
            else:
                self.refresh()
            w.status.setText("Working point captured · QL27 and QT01–06. No writes.")
        except Exception as exc:
            w.error(exc)

    def current_point(self):
        """The editable optimization baseline is independent of the verified comparison."""
        w = self.workspace
        point = deepcopy(self.round.working_point or {"source": "scan_a"})
        if not self.result:
            if "k1" not in point:
                a = self.inputs.get("x")
                point["k1"] = {q: a.overrides[q]["K1"] for q in dual.quad_roles(w.model)
                               if a and "K1" in a.overrides.get(q, {}) and not (w.previous and q == "QT02")}
            return point
        values = {}
        roles = dual.quad_roles(w.model)
        for i in range(w.table.rowCount()):
            q = w.table.item(i, 1).text()
            if q in roles:
                try:
                    value = float(w.table.item(i, 2).text())
                    if math.isfinite(value):
                        values[q] = value
                except ValueError:
                    pass
        if w.manual_quads.intersection(roles):
            point = dict(source="manual")
        elif "supplemental_snapshot" in w.provenance:
            point = dict(source="snapshot")
        elif w.provenance.get("k1_readbacks"):
            point = dict(source="readback")
        point["k1"] = values
        return point

    def update_target(self, values):
        w = self.workspace
        self.target_label.setText(f"Target Twiss · {w.target_mode.currentText()}\n"
                                  f"{w.target.currentText()} {w.target_edge.currentText()}")
        for (plane, key), label in self.target_values.items():
            value = values[plane, key]
            text = "—" if value is None else f"{value:.7g}" + (" m" if key == "beta" else "")
            label.setText(f"{plane.upper()}   β {text}" if key == "beta" else f"α {text}")
            label.setToolTip("Target unavailable or invalid" if value is None else str(value))

    def update_working(self):
        if not self.round:
            return
        point = self.current_point()
        values = point["k1"]
        label = {"applied": f"Round {point.get('round')} execution", "captured": "Captured",
                 "manual": "Manual edits", "snapshot": "Current snapshot", "readback": "Preflight readbacks",
                 "scan_a": "A pre-scan fallback" if not self.workspace.previous else "No verified execution"}[point["source"]]
        qt02 = values.get(dual.SOURCE.element)
        strength = "—" if qt02 is None else f"{qt02:.8g} m⁻²"
        self.working_label.setText(f"Working point · {label}\nQT02 K1   {strength}")
        self.working_label.setToolTip("\n".join(f"{q}   {v}" for q, v in values.items()))
        if self.result:
            scan = self.result.overrides["QT02"]["K1"]
            self.workspace.scan_k1_hint.setText(
                f"Working point · {label}\nQT02 · A pre-scan K1 {scan} · Working K1 {values.get('QT02', '—')}")
        self.table.blockSignals(True)
        for i in range(self.table.rowCount()):
            q = self.table.item(i, 0).text()
            value = values.get(q)
            item = QTableWidgetItem("—" if value is None else f"{value:.8g}")
            item.setToolTip("" if value is None else str(value))
            item.setFlags(item.flags() & ~Qt.ItemIsEditable)
            self.table.setItem(i, 5, item)
        self.table.blockSignals(False)

    def update_round(self):
        w = self.workspace
        active = self.round is not None
        locked = self.solved()
        self.source_card.setEnabled(not locked)
        self.table.setEnabled(not locked)
        self.confirm.setEnabled(not locked)
        if locked:
            self.calculate.setEnabled(False)
        self.round_label.setVisible(active)
        self.working_label.setVisible(active)
        self.capture_working.setVisible(active and not locked)
        self.capture.setVisible(active and not locked)
        self.next.setVisible(locked)
        self.compare.setVisible(bool(active and w.previous and not locked))
        self.compare.setEnabled(bool(self.result and w.previous and not locked))
        if hasattr(w, "result_tabs"):
            title = f"Round {w.result.round_number} result" if active and w.result else "Matching result"
            w.result_tabs.setTabText(0, title)
        if active:
            self.round_label.setText(
                f"Round {self.round.number} · QT01 → QT06 exit · Output · A\n"
                "A/X · Reference optics     B/Y · Alternative optics")
            self.round_label.setToolTip(str(self.round.folder))

    def solved(self):
        r = self.workspace.result
        return bool(self.round and r and r.request["measurement"].get("provenance", {})
                    .get("dual_state", {}).get("id") == self.round.id)

    def clear_capture(self):
        button = self.capture_group.checkedButton()
        if button:
            self.capture_group.setExclusive(False)
            button.setChecked(False)
            self.capture_group.setExclusive(True)

    def scan_started(self, paras):
        """Called only by the normal user-initiated Quad-Scan action."""
        if not self.round or (paras.quad_name, paras.flag_name) != (dual.SOURCE.element, dual.SCREEN):
            return
        if self.solved():
            raise ValueError("Choose Next round before collecting new dual-state scans.")
        w = self.workspace
        if w.worker and w.worker.isRunning():
            raise ValueError("Wait for the matching operation to finish before scanning.")
        plane = next((p for p, button in self.capture_buttons.items() if button.isChecked()), None)
        if not plane:
            raise ValueError("Select A · Measure X or B · Measure Y in Matching → Combine X/Y before scanning.")
        w.model.assert_unchanged(w.model.fingerprint)
        paras.model_line = w.model.backend.line_name
        paras.dual_state_id = self.round.id
        paras.dual_scan_id = uuid4().hex
        paras.dual_scan_plane = plane
        roles = dual.quad_roles(w.model)
        paras.dual_state_quads = [q for q, role in roles.items() if role != dual.MATCHING_ONLY]
        paras.dual_optional_quads = [q for q, role in roles.items()
                                     if plane == "x" and role == dual.MATCHING_ONLY]

    def prepare_capture(self, metadata):
        """A failed or interrupted rescan must not leave the old fit selected."""
        p = dual.scan_plane(metadata)
        self.clear_capture()
        self.inputs.pop(p, None)
        self.manual[p].clear()
        self.update_sources()
        self.preview.setText(f"Waiting for a valid {p.upper()} scan and QT02 restoration.")

    def scan_finished(self, metadata):
        if not self.round or metadata.get("dual_state_id") != self.round.id:
            return
        w = self.workspace
        if self.solved() or (w.worker and w.worker.isRunning()):
            w.status.setText("Scan not imported. Load the archive after the matching operation.")
            return
        p = None
        try:
            p = dual.scan_plane(metadata)
            self.set_source(p, metadata)
            self.workspace.status.setText(f"Round {self.round.number} · {p.upper()} captured. Check both snapshots.")
        except Exception as exc:
            if p and not self.solved():
                self.inputs.pop(p, None)
                self.manual[p].clear()
            self.update_sources()
            self.preview.setText(f"Scan not imported · {exc}")
            self.workspace.status.setText(self.preview.text())

    def check_ready(self, *, comparison=False):
        w = self.workspace
        if not self.result or w.provenance.get("dual_state", {}).get("id") != self.round.id:
            raise ValueError("Reconstruct this round in Combine X/Y first.")
        names = w.model.required_quads([dual.START, dual.TARGET])
        if (w.target.currentText() != dual.TARGET.element or w.target_edge.currentText() != "exit"
                or [w.table.item(i, 1).text() for i in range(w.table.rowCount())
                    if w.table.item(i, 0).checkState() == Qt.Checked] != names):
            raise ValueError("Dual-state requires QT01–06 and the QT06 exit target.")
        if comparison and (not w.previous or w.previous.record_id != w.result.record_id):
            raise ValueError("Start the next round and reconstruct a fresh pair before comparing.")
        actual = w.overrides()
        missing = [q for q in names if not math.isfinite(actual.get(q, {}).get("K1", math.nan))]
        if missing:
            w.input_tabs.setCurrentIndex(1)
            row = next(i for i in range(w.table.rowCount()) if w.table.item(i, 1).text() == missing[0])
            w.table.setCurrentCell(row, 2)
            w.table.scrollToItem(w.table.item(row, 2))
            w.table.setFocus()
            raise ValueError("Enter the working point in Magnets & limits → Working K1 for "
                             + ", ".join(missing) + ".")
        dual.check_working_point(w.model, self.result, self.current_point())

    def compare_previous(self):
        w = self.workspace
        if w.previous and w.result and w.previous.record_id == w.result.record_id and self.result:
            w.result_tabs.setCurrentIndex(1)
            w.compare_inputs()

    def load(self, p, method):
        if self.solved():
            self.preview.setText("Choose Next round before replacing measurements.")
            return
        try:
            w = self.workspace
            if method in ("file", "snapshot"):
                path, _ = QFileDialog.getOpenFileName(self, f"{p.upper()} measurement / K1", str(self.workspace.execution_runs), "JSON (*.json)")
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
        if self.solved():
            raise ValueError("Choose Next round before replacing measurements.")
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
        if self.round:
            dual.check_source(source, p, w.previous)
            self.round.save_input(p, source)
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
            choice = dual.COMMON.element if self.round else current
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
        roles = dual.quad_roles(model) if self.round else {}
        if roles:
            names = set(roles)
            required = {"x": names, "y": {q for q, role in roles.items()
                                          if role in (dual.RECONSTRUCTION, dual.SCAN_OPTICS)}}
        else:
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
            role = roles.get(q)
            for col, label in ((0, q), (3, ""), (4, role or "")):
                item = QTableWidgetItem(label)
                item.setFlags(item.flags() & ~Qt.ItemIsEditable)
                self.table.setItem(row, col, item)
            for col, p in enumerate(("x", "y"), 1):
                m = self.inputs.get(p)
                value = m.overrides.get(q, {}).get("K1") if m else None
                editable = value is None and m is not None and (q in required[p] or q in self.manual[p])
                text = f"{float(value):.8g}" if value is not None else "—"
                if editable:
                    text = self.manual[p].get(q, "")
                item = QTableWidgetItem(text)
                if p == "y" and role == dual.MATCHING_ONLY:
                    item.setText("—")
                    item.setToolTip("Downstream of PRF09. Only A is used for matching.")
                elif p == "y" and role == dual.SCAN_MAGNET and m:
                    item.setToolTip(f"B pre-scan K1 · {text}. Each scan restores its own working point.")
                elif value is not None:
                    item.setToolTip(str(value))
                    item.setData(Qt.UserRole, str(value))
                elif editable and role == dual.MATCHING_ONLY:
                    item.setToolTip("Optional for reconstruction. Supply A K1 here or later in Magnets & limits.")
                if not editable:
                    item.setFlags(item.flags() & ~Qt.ItemIsEditable)
                self.table.setItem(row, col, item)
            self.row_status(row)
        self.table.blockSignals(False)
        self.update_working()
        if self.round and names:
            self.table.setFixedHeight(self.table.verticalHeader().length() + self.table.horizontalHeader().height() + 4)
        else:
            self.table.setMinimumHeight(112)
            self.table.setMaximumHeight(180)

    def row_status(self, row):
        cells = [self.table.item(row, col) for col in (1, 2)]
        a, b = (cell.data(Qt.UserRole) or cell.text().strip() for cell in cells)
        role = self.table.item(row, 4).text()
        if role == dual.MATCHING_ONLY and not a:
            text = "Optional"
        elif role == dual.SCAN_MAGNET and a:
            text = "Per scan"
        elif not a or not b:
            text = "Missing"
        elif a == "—" or (b == "—" and role != dual.MATCHING_ONLY):
            text = "—"
        else:
            try:
                if not math.isfinite(float(a)):
                    raise ValueError
                if role == dual.MATCHING_ONLY:
                    text = "A only"
                elif not math.isfinite(float(b)):
                    raise ValueError
                else:
                    text = "Same" if k1_close(a, b) else "Different"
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
            manual = dict(m.provenance.get("manual_k1", {}))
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
        if self.round:
            try:
                dual.check_pair(model, inputs, self.workspace.previous)
            except ValueError as exc:
                self.preview.setText(str(exc))
                return
        w = self.workspace
        applied = self.round.applied if self.round else None
        previous = w.result
        tolerance = w.acceptance.text()
        self.preview.setText("Reconstructing…")

        def reconstruct(cancel):
            result = combine_measurements(model, inputs, common, output, confirmed=confirmed, cancelled=cancel)
            comparison = None
            if applied and not cancel():
                reference = dual.matching_input(model, result, applied)
                comparison = dual.compare_optics(model, previous, reference, applied, float(tolerance))
            return result, comparison

        w.run_task(reconstruct, lambda pair: self.show_result(*pair),
                   lambda failure: self.preview.setText(failure["message"]))

    def show_result(self, result, comparison=None):
        if self.round:
            try:
                self.round.save_combined(result)
                w = self.workspace
                baseline = dual.matching_input(w.model, result, self.round.working_point)
                if w.previous and not self.round.working_point:
                    baseline.overrides.pop(dual.SOURCE.element, None)
                w.populate(baseline)
                if comparison:
                    comparison["measurement"]["provenance"]["dual_state"] = result.provenance["dual_state"]
                    w.show_comparison(comparison)
                    w.result_tabs.setCurrentIndex(1)
            except Exception as exc:
                self.invalidate()
                self.preview.setText(str(exc))
                return
        self.display_result(result)

    def display_readbacks(self, measurement):
        """Show the refined reconstruction without replacing the original scan files."""
        info = measurement.provenance["combination"]
        self.inputs = {p: measurement_from_dict(data) for p, data in info["inputs"].items()}
        self.manual = {"x": {}, "y": {}}
        self.update_sources()
        self.confirm.setChecked(True)
        result = deepcopy(measurement)
        result.overrides = deepcopy(self.inputs[info["output"]].overrides)
        self.display_result(result)

    def display_result(self, result):
        self.result = result
        lines = [combination_label(result.provenance["combination"]),
                 f"{result.point.element} {result.point.edge} · {result.energy_mev:.9g} MeV"]
        for p in "xy":
            t = result.planes[p]
            lines.append(f"{p.upper()} · β {t.beta:.7g} m · α {t.alpha:.7g} · ε {t.emittance*1e6:.6g} mm mrad")
        if self.round:
            self.update_working()
            point = self.current_point()
            try:
                self.round.save_point(point)
            except OSError as exc:
                self.workspace.status.setText(f"Could not save working point · {exc}")
            missing = [q for q in dual.quad_roles(self.workspace.model) if q not in point["k1"]]
            if missing:
                lines.append("Enter Working K1 in Magnets & limits for " + ", ".join(missing) + ".")
        self.preview.setText("\n".join(lines))
        self.preview.setMinimumHeight(self.preview.heightForWidth(max(280, self.preview.width())))
        for button in (self.use, self.twiss, self.save):
            button.setEnabled(True)
        self.update_round()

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
