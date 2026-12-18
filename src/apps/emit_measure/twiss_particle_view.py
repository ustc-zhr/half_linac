"""Particle-mode presentation on the existing Twiss workspace."""
from copy import deepcopy

from PyQt5.QtCore import QSignalBlocker
from PyQt5.QtWidgets import QTextEdit

from half_linac.src.shared.machine_profile import build_model_backend
from . import twiss_particle_tracking as particles
from .twiss_tracking import read_observation


def _set(combo, index):
    with QSignalBlocker(combo):
        combo.setCurrentIndex(index)


def _numbers(fields, values):
    for edit, value in zip(fields, values):
        with QSignalBlocker(edit):
            edit.setText("" if value is None else f"{value:.7g}")


class ParticleView:
    """Keep the ordinary single-plane measurement intact while browsing both planes."""

    def __init__(self, window):
        self.w = window
        self.saved = None
        self.archive = None
        self.fields = (window.lineEdit, window.lineEdit_3, window.lineEdit_6,
                       window.twiss_energy, window.twiss_emit)

    @property
    def active(self):
        return self.saved is not None

    def clear_reference(self):
        _numbers(self.fields, [None]*5)

    def enter(self):
        w = self.w
        self.saved = dict(values=[edit.text() for edit in self.fields], plane=w.twiss_plane_combo.currentIndex(),
                          line=w.twiss_line_combo.currentData(), source=w.comboBox_2.currentText(),
                          choices=[w.comboBox_2.itemText(i) for i in range(w.comboBox_2.count())],
                          edge=w.twiss_edge.currentIndex(), occurrence=w.twiss_occurrence.currentIndex(),
                          snapshot=w.twiss_source.currentIndex(), fill=w.twiss_fill.currentIndex(),
                          snapshots=deepcopy(w.twiss_snapshots))
        for edit in self.fields:
            edit.setReadOnly(True)
        self.clear_reference()
        w.twiss_initial_title.setText("Reference")
        w.pushButton_4.setText("Run Tracking")
        w.pushButton_4.setToolTip("Run an isolated Elegant calculation with VM particles and the selected K₁.")
        w.twiss_map_edit.setFixedHeight(164)
        w.twiss_map_edit.setLineWrapMode(QTextEdit.WidgetWidth)
        w.twiss_map_edit.setToolTip("Projected second moments at the cursor. Errors are relative to tracking.")
        w.twiss_map_label.setToolTip(w.twiss_map_edit.toolTip())
        w.twiss_status_edit.setText("VM original particles · VM RF")
        w.twiss_map_label.setText("Comparison at cursor")
        try:
            # Measurement imports can restrict the line menu to one branch.
            lines = build_model_backend(w.app_context).get_model_lines()
            with QSignalBlocker(w.twiss_line_combo):
                w.twiss_line_combo.clear()
                for line in lines:
                    w.twiss_line_combo.addItem(line.name, line.name)
                w.twiss_line_combo.setCurrentIndex(max(0, w.twiss_line_combo.findData(self.saved["line"])))
            names = read_observation(w.app_context)["input_state"]["usedline"]
            for i in range(w.twiss_line_combo.count()):
                backend = build_model_backend(w.app_context, line_name=w.twiss_line_combo.itemData(i))
                if backend._new_parser().build_runtime_state()["usedline"] == names:
                    _set(w.twiss_line_combo, i)
                    break
            else:
                raise ValueError("VM route differs from available model lines")
        except Exception as exc:
            w.twiss_status_edit.setText(str(exc))
        self.references()

    def references(self):
        w = self.w
        try:
            model = w._twiss_model()
        except Exception as exc:
            w.twiss_status_edit.setText(str(exc))
            return
        source = w.comboBox_2.currentText()
        w._set_combo_items(w.comboBox_2, list(dict.fromkeys(model.names)))
        _set(w.comboBox_2, max(0, w.comboBox_2.findText(source)))
        w._twiss_occurrences()
        w.comboBox_2.setToolTip(f"Choose {model.names[0]} entrance for the full line.")
        self.coverage(model)

    def coverage(self, model=None):
        w = self.w
        try:
            w._twiss_selection(model or w._twiss_model())
        except Exception as exc:
            w.twiss_snapshot_label.setText(str(exc))

    def leave(self):
        w, saved = self.w, self.saved
        self.saved = self.archive = None
        w._set_combo_items(w.comboBox_2, saved["choices"])
        _set(w.comboBox_2, w.comboBox_2.findText(saved["source"]))
        w.comboBox_2.setToolTip("Select the measurement reference element.")
        _set(w.twiss_plane_combo, saved["plane"])
        _set(w.twiss_edge, saved["edge"])
        w._configure_twiss_line_choices(saved["source"])
        _set(w.twiss_line_combo, w.twiss_line_combo.findData(saved["line"]))
        w._twiss_occurrences()
        _set(w.twiss_occurrence, saved["occurrence"])
        _set(w.twiss_source, saved["snapshot"])
        _set(w.twiss_fill, saved["fill"])
        w.twiss_snapshots = saved["snapshots"]
        w.twiss_fill.setEnabled(w.twiss_source.currentText() in ("Measurement", "Load"))
        w._twiss_fill_changed()
        for edit, text in zip(self.fields, saved["values"]):
            with QSignalBlocker(edit):
                edit.setReadOnly(edit is w.lineEdit_6)
                edit.setText(text)
        w.twiss_initial_title.setText("Measurement")
        w.twiss_map_label.setText("Transfer Map")
        w.pushButton_4.setText("Calculate Twiss")
        w.pushButton_4.setToolTip(w._twiss_transport_tooltip())
        w.twiss_map_edit.setFixedHeight(64)
        w.twiss_map_edit.setLineWrapMode(QTextEdit.NoWrap)
        w.twiss_map_edit.setToolTip("2x2 transfer matrix block used by the latest Twiss calculation.")
        w.twiss_map_label.setToolTip(w.twiss_map_edit.toolTip())

    def restore(self, record):
        w, req = self.w, record["request"]
        w._invalidate_twiss()
        _set(w.twiss_line_combo, w.twiss_line_combo.findData(req["line"]))
        if w.twiss_line_combo.currentIndex() >= 0:
            self.references()
        if w.comboBox_2.findText(req["source"]) < 0:
            w.comboBox_2.addItem(req["source"])
        w.comboBox_2.setCurrentText(req["source"])
        w.twiss_edge.setCurrentText(req["edge"].title())
        if req["occurrence"]:
            w.twiss_occurrence.setCurrentIndex(w.twiss_occurrence.findData(req["occurrence"]))
        _set(w.twiss_plane_combo, w.twiss_plane_combo.findData(req["plane"]))
        w.twiss_source.setCurrentText("Load")
        w.twiss_fill.setCurrentIndex(0)
        w.twiss_snapshots["Load"] = deepcopy(req["snapshot"])
        w.twiss_snapshot_label.setText("K₁ · archived selection")
        self.archive = record["inputs"]
        w.showTwiss(record, historical=True)

    def show(self, result, historical=False, switch=False):
        w = self.w
        req = result["request"]
        plane = w._selected_twiss_plane()
        profile = result["profiles"][plane]
        rows = profile["curves"]["tracking"]
        ref = result["reference_index"]
        anchor = rows[ref]
        inputs = result["inputs"]
        if not switch:
            self.historical = historical
            if not historical:
                try:
                    w._append_twiss_result_log(result)
                except (TypeError, ValueError, OSError) as exc:
                    result["warnings"].append(f"Could not save: {exc}")
            for key, check in w.twiss_visible.items():
                with QSignalBlocker(check):
                    check.setEnabled(key in profile["curves"])
                    check.setChecked(key in ("linear6", "tracking"))
            for button in w.twiss_metric_buttons.values():
                button.setEnabled(True)
        w.twiss_result = dict(result, **profile, start=0)
        w.latest_twiss_profile = rows
        w.latest_twiss_summary = dict(status="valid", plane=plane, line_name=req["line"],
                                      source_element=req["source"], from_element=req["source"],
                                      to_element=result["end_element"])
        _numbers(self.fields, [anchor["beta"], anchor["alpha"], anchor["gamma"], anchor["energy_mev"],
                               anchor["norm_um"]/inputs["reference_pc"]])
        _numbers((w.lineEdit_17, w.lineEdit_21, w.lineEdit_22),
                 [rows[-1][k] for k in ("beta", "alpha", "gamma")])
        w.twiss_result_title.setText(result["end_element"]+" exit")
        w.twiss_status_edit.setText(f"VM particles {inputs['particles']:,} · VM RF · {result['elapsed_s']:.2f} s")
        label = (f"{req['line']} · {req['snapshot_source']} K₁ · {req['source']} {req['edge']} · "
                 f"{inputs['reference_particles']:,} particles at reference · projected RMS")
        if self.historical:
            label = f"History · {result['timestamp']} · " + label
        if result["warnings"]:
            label += "\n" + " · ".join(result["warnings"])
        w.twiss_diagnostics.setText(label)
        w.twiss_diagnostics.setToolTip(label)
        w._draw_twiss_profile()
        w._refresh_status()

    def cursor(self, row):
        w, i = self.w, row["index"]
        result = w.twiss_result
        ref = result["reference_index"]
        w.twiss_map_label.setText(f"Comparison · {row['distance_m']:.3f} m")
        records = [result["curves"][key][i-ref] if i >= ref else {} for key in particles.LINEAR]
        records.append(row)
        delta = [next((d for d in result["differences"][key] if d["index"] == i), {})
                 for key in particles.LINEAR] + [{}]
        lines = ['<tr><td width="31%"></td>' + "".join(
            f'<th align="right" width="23%">{k}</th>' for k in ("Linear 2D", "Linear 6D", "Tracking")) + "</tr>"]
        for name, field, values, fmt in (
                ("β (m)", "beta", records, ".5g"), ("α", "alpha", records, ".5g"),
                ("RMS (mm)", "rms_mm", records, ".5g"), ("εₙ (mm·mrad)", "norm_um", records, ".5g"),
                ("RMS error", "rms_relative", delta, "+.2%"),
                ("εₙ error", "emit_relative", delta, "+.2%"), ("Bmag−1", "bmag", delta, ".3g")):
            cells = [format(r[field], fmt) if r.get(field) is not None else "—" for r in values]
            lines.append("<tr><td>"+name+"</td>"+"".join(f'<td align="right">{v}</td>' for v in cells)+"</tr>")
        w.twiss_map_edit.setHtml('<table style="font-size:13px;" width="100%" cellspacing="0">'
                                 + "".join(lines) + "</table>")
