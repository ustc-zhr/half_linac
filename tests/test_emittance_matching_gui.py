"""Offscreen workspace regression tests. All control access is forbidden."""
import os
os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
os.environ.setdefault("MPLCONFIGDIR", "/tmp/emittance_matching_test_mpl")
from copy import deepcopy
from dataclasses import asdict, replace
from pathlib import Path
from shutil import copytree
import json
import tempfile
import unittest
from unittest.mock import patch

from repo_bootstrap import ensure_repo_import_path
ensure_repo_import_path(__file__)
from PyQt5.QtCore import Qt
from PyQt5.QtWidgets import QApplication
from half_linac.src.shared.machine_profile import build_model_backend, load_app_context, resolve_write_target
from half_linac.src.apps.emit_measure.matching import (
    Point, Twiss, TwissTarget, MeasurementBaseline, MagnetLimit, MatchingRequest, MatchingResult,
    save_result, load_result, compare_measurement,
)
from half_linac.src.apps.emit_measure.matching_workspace import MatchingWorkspace
from half_linac.src.apps.emit_measure import matching_archive
from half_linac.src.apps.emit_measure.matching_model import ElegantMatchingModel
from half_linac.src.apps.emit_measure.matching_import import import_measurement
from half_linac.src.apps.emit_measure.matching_combine import combine_measurements


class WorkspaceTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.app = QApplication.instance() or QApplication([])

    def setUp(self):
        self.context = load_app_context("emit_measure", machine_id="half", control_backend="vm")
        self.writes = patch("epics.caput", side_effect=AssertionError("PV write forbidden"))
        self.reads = patch("epics.caget", side_effect=AssertionError("Automatic PV read forbidden"))
        self.writes.start(); self.reads.start()
        self.workspace = MatchingWorkspace(self.context)

    def tearDown(self):
        self.workspace.timer.stop()
        # Drain Matplotlib's queued draw_idle callbacks while the canvases still exist.
        self.app.processEvents()
        self.workspace.close()
        self.writes.stop(); self.reads.stop()

    def first_match(self):
        w = self.workspace
        names = w.presets.currentData()
        baseline = MeasurementBaseline(Point("QL13"), 234, {p: Twiss(3, 0, 1e-8) for p in "xy"},
            "half", "vm", "ALL_MAIN", {q: {"K1": .5} for q in names}, same_state_declared=True)
        targets = {"x": TwissTarget(20, 0.4), "y": TwissTarget(11, -0.25)}
        request = MatchingRequest(baseline, Point("QL12", "exit"),
            {q: MagnetLimit(-5, 5, 2) for q in names}, target_twiss=targets)
        profiles = {p: [dict(s_m=1, beta=3, alpha=0, emittance=1e-8, sigma_m=1e-4)] for p in "xy"}
        initial = {"energy_mev": 114, "planes": {p: asdict(Twiss(6, -1, 2e-8)) for p in "xy"}}
        return MatchingResult(asdict(request), w.model.snapshot, asdict(Point("QL07")), initial,
            profiles, profiles, profiles, {q: {"current": .5, "suggested": .8, "change": .3} for q in names},
            "model_target_met", {"after_bmag": {"x": 1., "y": 1.}, "before_bmag": {"x": 2., "y": 2.},
                                 "rank": 4, "evaluations": 1, "solver_message": "OK"})

    def test_round_summary_selects_applied_suggestion_even_after_recalculation(self):
        w = self.workspace
        with tempfile.TemporaryDirectory() as directory, patch(
            "half_linac.src.apps.emit_measure.matching_workspace.resolve_app_runtime_paths",
            return_value={"runs_dir": Path(directory)},
        ):
            w.execution_runs = Path(directory)
            first = self.first_match()
            w.show_result(first)
            original = w.archive_path
            info_path = original.parent / "summary.json"
            record = dict(status="applied", record_id=first.record_id, execution_id="a"*32,
                          matching_file=original.relative_to(Path(directory)/"matching").as_posix(),
                          attempted=list(first.magnets))
            w.execution_finished(record)
            w.show_result(self.first_match())
            self.assertEqual(w.archive_path.parent, original.parent)
            self.assertNotEqual(w.archive_path, original)
            info = json.loads(info_path.read_text())
            self.assertEqual(len(info["suggestions"]), 2)
            self.assertEqual(info["latest_matching"], w.archive_path.name)
            self.assertEqual(info["applied_matching"], original.name)
            self.assertEqual(matching_archive.resolve_suggestion(info_path), original)
            self.assertEqual(load_result(original)[0].record_id, first.record_id)
            # A failed preflight cannot erase the evidence of an actual operation.
            w.execution_finished(dict(record, record_id=w.result.record_id, status="apply_failed",
                                      attempted=[], matching_file=w.archive_path.relative_to(
                                          Path(directory)/"matching").as_posix()))
            self.assertEqual(matching_archive.resolve_suggestion(info_path), original)
            w.execution_finished(dict(record, status="restored"))
            self.assertEqual(matching_archive.resolve_suggestion(info_path), w.archive_path)
            self.assertEqual(json.loads(info_path.read_text())["status"], "restored")

    def test_standard_next_round_and_branch_use_distinct_directories(self):
        with tempfile.TemporaryDirectory() as directory:
            runs = Path(directory)
            chain = matching_archive.StandardRounds()
            result = self.first_match()
            first = chain.for_result(runs, result)
            second = self.first_match()
            second.request["previous"] = {"record_id": result.record_id, "round_number": 1}
            following = chain.for_result(runs, second)
            self.assertEqual(first.parent, following.parent)
            self.assertTrue(following.name.startswith("round_02_"))
            branch = matching_archive.StandardRounds().for_result(runs, second)
            self.assertNotEqual(branch.parent, first.parent)
            self.assertEqual(branch.parent.parent, runs / "matching")

    def test_tracking_is_separate_from_solver_and_cleared_on_edit(self):
        w = self.workspace
        self.assertFalse(w.verify_button.isEnabled())
        result = self.first_match()
        root = tempfile.TemporaryDirectory()
        self.addCleanup(root.cleanup)
        paths = patch("half_linac.src.apps.emit_measure.matching_workspace.resolve_app_runtime_paths",
                      return_value={"runs_dir": Path(root.name)})
        paths.start()
        self.addCleanup(paths.stop)
        w.show_result(result)
        path = w.archive_path
        self.assertIsNone(load_result(path)[0].tracking)
        status = w.status.text()
        row = dict(beta=1., alpha=0., rms_mm=.5, norm_um=10., growth_pct=5.,
                   peak_m=1., peak_mm=.5, peak_at="QL12 exit", dispersion=None, bmag=1.,
                   tracking=[.4, .5], linear2=[.4, .45], linear6=[.4, .5])
        stage = dict(particles=100, lost=2, transmission=98., s_m=[0., 1.],
                     x=dict(row, bmag=None, dispersion=[.5, 0.]), y=row)
        entrance = dict(bmag=1., emit_delta_pct=0.)
        inputs = dict(segment_k1={n: .5 for n in result.magnets}, suggested_k1={n: .8 for n in result.magnets},
                      files={}, beam={}, rf={}, charge={}, upstream_k1={})
        stage["pc"] = 200.
        report = dict(before=stage, after=stage, vm_run=dict(calculation=3, session="test"),
                      schema="matching_tracking_v1", created_at=result.created_at, inputs=inputs,
                      record_id=result.record_id, fingerprint=result.model["fingerprint"], entrance_covariance=[],
                      entrance=dict(x=entrance, y=entrance, vm_mev=114., solver_mev=114.))
        with patch("half_linac.src.apps.emit_measure.matching_workspace.verify_tracking",
                   return_value=report) as verify:
            w.verify_button.click()
            self.assertFalse(w.apply_button.isEnabled())
            self.assertFalse(w.verify_button.isEnabled())
            self.assertTrue(w.worker.wait(3000))
            self.app.processEvents()
            verify.assert_called_once()
        self.assertIs(w.result_tabs.currentWidget(), w.tracking_panel)
        self.assertIn("X dispersion", w.tracking_panel.notes.text())
        self.assertEqual(w.tracking_panel.table.item(2, 2).text(), "—")
        self.assertEqual(w.tracking_panel.table.item(2, 4).text(), "1")
        self.assertEqual(len(w.tracking_panel.figure.axes), 2)
        self.assertEqual(w.status.text(), status)
        self.assertIs(w.result, result)
        self.assertIsNone(w.comparison)
        self.assertTrue(w.verify_button.isEnabled())
        self.assertEqual(w.archive_path, path)
        self.assertEqual(load_result(path)[0].tracking, report)
        w.tracking_panel.view.setCurrentIndex(1)
        self.assertEqual(w.tracking_panel.table.horizontalHeaderItem(1).text(), "Custom")
        self.assertEqual(w.tracking_panel.table.item(2, 3).text(), "—")
        self.assertIn("No remeasurement", w.tracking_panel.detail.text())
        w.energy.setText("120")
        self.assertFalse(w.verify_button.isEnabled())
        self.assertFalse(w.tracking_panel.figure.axes)
        self.assertIsNone(w.tracking_panel.table.item(2, 2))
        measured = MeasurementBaseline(Point("QL12", "exit"), 114., {"y": Twiss(11, -.25, 1e-8)},
            "half", "vm", "ALL_MAIN", {n: {"K1": .8} for n in result.magnets}, same_state_declared=True)
        with patch.object(w.model, "transport", return_value=(measured.planes, 114.)):
            comparison = compare_measurement(w.model, result, measured)
        w.show_comparison(comparison)
        self.assertEqual(w.archive_path, path)
        saved, check = load_result(path)
        self.assertEqual(saved.tracking, report)
        self.assertEqual(check, comparison)
        self.assertEqual(w.tracking_panel.table.item(0, 4).text(), "—")
        self.assertEqual(w.tracking_panel.table.item(5, 4).text(), "11")
        with patch("PyQt5.QtWidgets.QFileDialog.getOpenFileName", return_value=(str(path), "")), \
             patch.object(w, "error", side_effect=AssertionError):
            w.open_archive()
            self.assertTrue(w.stale)
            self.assertFalse(w.apply_button.isEnabled())
            self.assertFalse(w.verify_button.isEnabled())
            self.assertIn("Historical", w.tracking_panel.summary.text())
            self.assertIn("Segment K1 agrees", w.tracking_panel.detail.text())
            w.tracking_panel.compare_archive()
            self.assertEqual(w.tracking_panel.view.currentIndex(), 2)
            self.assertEqual(w.tracking_panel.table.item(2, 4).text(), "1")
        w.show_comparison(comparison)
        self.assertNotEqual(w.archive_path, path)
        w.show_result(self.first_match())
        self.assertEqual(len(list(Path(root.name).glob("matching/*_Standard_*/round_01_*/matching_*.json"))), 3)
        self.assertIsNone(load_result(w.archive_path)[0].tracking)

    def test_blackbox_runs_offline_replays_and_keeps_apply_values(self):
        from half_linac.src.apps.emit_measure import matching_tracking
        import numpy as np

        w = self.workspace
        panel = w.blackbox_panel
        self.assertFalse(panel.run.isEnabled())
        result = self.first_match()
        expected = deepcopy(result.magnets)
        root = tempfile.TemporaryDirectory()
        self.addCleanup(root.cleanup)
        state = dict(usedline=[], lattice={n: {} for n in result.magnets})
        inputs = dict(vm_run=dict(calculation=1), segment_k1={n: .5 for n in expected})
        plane = dict(bmag=1.01, beta=1., alpha=0., norm_um=10., peak_mm=.5)
        stage = dict(x=plane, y=plane, lost=0, particles=100, pc=220.)
        with patch("half_linac.src.apps.emit_measure.matching_workspace.resolve_app_runtime_paths",
                   return_value={"runs_dir": Path(root.name)}), \
                patch.object(matching_tracking, "_prepare", return_value=(state, 0, inputs)), \
                patch.object(matching_tracking, "_stage", return_value=(stage, np.eye(6))):
            w.show_result(result)
            w.result_tabs.setCurrentWidget(panel)
            panel.budget.setValue(4)
            panel.run.click()
            self.assertFalse(w.apply_button.isEnabled())
            self.assertFalse(w.verify_button.isEnabled())
            self.assertTrue(w.worker.wait(10000))
            self.app.processEvents()
        self.assertTrue(panel.run.isEnabled())
        self.assertEqual(result.magnets, expected)
        self.assertEqual(panel.report["best"], 0)
        self.assertEqual(panel.table.rowCount(), len(result.magnets))
        panel.view.setCurrentIndex(2)
        self.assertEqual(panel.table.rowCount(), 6)
        path = w.archive_path
        self.assertEqual(load_result(path)[0].blackbox, result.blackbox)
        with patch("half_linac.src.apps.emit_measure.matching_workspace.optimize_tracking",
                   side_effect=ValueError("Missing particles")):
            panel.run.click()
            self.assertTrue(w.worker.wait(3000))
            self.app.processEvents()
        self.assertIn("Missing particles", panel.summary.text())
        self.assertIs(panel.report, result.blackbox)
        w.invalidate()
        self.assertIsNone(panel.report)
        self.assertFalse(panel.run.isEnabled())
        with patch("PyQt5.QtWidgets.QFileDialog.getOpenFileName", return_value=(str(path), "")):
            w.open_archive()
        self.assertIn("Historical", panel.summary.text())
        self.assertFalse(panel.run.isEnabled())
        self.assertFalse(w.apply_button.isEnabled())

    def test_prfd_direct_vm_search_without_linear_suggestion_and_restore(self):
        from tests.test_emittance_matching_prfd import FakeVM, TARGET
        from half_linac.src.apps.emit_measure import matching_prfd

        w = self.workspace
        panel = w.blackbox_panel
        w.result_tabs.setCurrentWidget(panel)
        panel.feedback.setCurrentIndex(1)
        self.assertFalse(panel.run.isEnabled())
        vm = FakeVM()
        run = dict(calculation=42, input_version="v1")
        with tempfile.TemporaryDirectory() as root, \
                patch.object(matching_prfd, "snapshot", return_value=(run, vm.original)), \
                patch.object(matching_prfd, "DumpVM", return_value=vm), \
                patch("half_linac.src.apps.emit_measure.matching_workspace.resolve_app_runtime_paths",
                      return_value={"runs_dir": Path(root)}):
            panel.load_vm.click()
            self.assertTrue(panel.run.isEnabled())
            self.assertEqual(w.target.currentText(), "QT06")
            w.target_mode.setCurrentText("Custom")
            w.fill_target(TARGET)
            panel.budget.setValue(6)
            panel.radius.setValue(.006)
            panel.run.click()
            self.assertTrue(panel.stop.isEnabled())
            self.assertFalse(panel.apply_best.isEnabled())
            self.assertTrue(w.worker.wait(5000))
            self.app.processEvents()
            self.assertIsNone(w.result)
            self.assertFalse(w.apply_button.isEnabled())
            self.assertEqual(panel.report["frames"], 18)
            self.assertEqual(panel.report, json.loads(next(Path(root).glob("matching/prfd/*/prfd.json")).read_text()))
            self.assertTrue(panel.apply_best.isEnabled())
            for button in (panel.apply_best, panel.restore):
                button.click()
                self.assertTrue(w.worker.wait(5000))
                self.app.processEvents()
                self.assertEqual(vm.settings() == vm.original, button is panel.restore)
            w.tolerance.setText("0.02")
            self.assertIsNone(panel.report)
            self.assertIsNone(w.vm_folder)
            self.assertFalse(panel.apply_best.isEnabled())
            panel.feedback.setCurrentIndex(0)
            self.assertFalse(panel.run.isEnabled())

    def test_tracking_failure_or_cancel_keeps_suggestion(self):
        w = self.workspace
        with patch.object(w, "archive"):
            w.show_result(self.first_match())
        status = w.status.text()
        with patch("half_linac.src.apps.emit_measure.matching_workspace.verify_tracking",
                   side_effect=ValueError("Missing particles")):
            w.verify_button.click()
            self.assertTrue(w.worker.wait(3000))
            self.app.processEvents()
        self.assertIn("Missing particles", w.tracking_panel.summary.text())
        from time import sleep

        def wait_for_stop(context, model, result, cancelled):
            for _ in range(200):
                if cancelled():
                    return
                sleep(.005)
            raise AssertionError("No cancellation")

        with patch("half_linac.src.apps.emit_measure.matching_workspace.verify_tracking", wait_for_stop):
            w.verify_button.click()
            w.cancel.click()
            self.assertTrue(w.worker.wait(3000))
            self.app.processEvents()
        self.assertIn("cancelled", w.tracking_panel.summary.text())
        self.assertEqual(w.status.text(), status)
        self.assertFalse(w.stale)
        self.assertTrue(w.verify_button.isEnabled())

    def test_combine_old_scan_manual_k1_and_reload(self):
        w = self.workspace
        c = w.combine
        w.input_tabs.setCurrentWidget(c)
        for p in "xy":
            c.set_source(p, dict(machine_id="half", backend="vm", quad="QT02", flag="PRF09", energy_mev=2200,
                fit_summary={p+"plane": dict(status="valid", beta=3, alpha=1, emittance=.01)}))
        c.common.setCurrentText("QL27")
        self.assertEqual([c.table.item(i, 0).text() for i in range(c.table.rowCount())], ["QL27", "QT01"])
        self.assertFalse(c.calculate.isEnabled())
        self.assertEqual(c.table.item(0, 3).text(), "Missing")
        for col, k in ((1, "-.58"), (2, "0")):
            c.table.item(0, col).setText(k)
            c.table.item(1, col).setText("-1.315")
        self.assertEqual(c.table.item(0, 3).text(), "Different")
        self.assertEqual(c.table.item(1, 3).text(), "Same")
        c.confirm.setChecked(True)
        with patch.object(w.model, "transport", side_effect=lambda m, target: (m.planes, m.energy_mev)), \
             patch.object(w, "run_task", side_effect=lambda op, done, fail: done(op(lambda: False))):
            c.calculate.click()
        self.assertTrue(c.use.isEnabled())
        self.assertIn("Y reconstructed", c.preview.text())
        c.use.click()
        self.assertEqual(w.input_tabs.currentIndex(), 0)
        self.assertIn("Optics A", w.reference_label.text())
        baseline = w.measurement()
        self.assertEqual(baseline.overrides["QL27"]["K1"], -.58)
        self.assertEqual(baseline.provenance["combination"]["inputs"]["y"]["provenance"]["manual_k1"]["QL27"], 0)
        w.import_inputs(json.loads(json.dumps(asdict(baseline))))
        self.assertEqual(w.measurement(), baseline)
        c.output.setCurrentIndex(1)
        self.assertFalse(c.use.isEnabled())
        self.assertFalse(c.confirm.isChecked())
        w.edits["y", "alpha"].setText("2")
        with self.assertRaisesRegex(ValueError, "Recalculate"):
            w.measurement()

    def dual_scan(self, plane, stamp, current=.5, ql27=None):
        w = self.workspace
        values = {q: current for q in w.presets.currentData()}
        values["QL27"] = ql27 if ql27 is not None else {"x": -.58, "y": -.21}[plane]
        return dict(machine_id="half", backend="vm", quad="QT02", flag="PRF09", energy_mev=2200,
                    created_at=stamp, dual_state_id=w.combine.round.id, dual_scan_plane=plane,
                    fit_summary={plane+"plane": dict(status="valid", beta=3, alpha=1, emittance=.01)},
                    model_snapshot={"fields": [dict(element_id=q, field_name="K1", value=v)
                                               for q, v in values.items()]})

    def test_damaged_summary_does_not_block_dual_measurements(self):
        w = self.workspace
        with tempfile.TemporaryDirectory() as runs:
            w.execution_runs = Path(runs)
            c = w.combine
            c.dual.click()
            folder = c.round.folder
            c.scan_finished(self.dual_scan("x", "first-x"))
            (folder / "summary.json").write_text("{")
            with self.assertLogs(level="WARNING"):
                c.scan_finished(self.dual_scan("y", "first-y"))
            self.assertIn("y", c.inputs)
            self.assertTrue((folder / "B_Y.json").is_file())
            self.assertEqual((folder / "summary.json").read_text(), "{")

    def test_dual_state_next_round_and_recheck(self):
        w = self.workspace
        c = w.combine
        with tempfile.TemporaryDirectory() as runs, \
             patch.object(w.model, "transport", side_effect=lambda m, target: (m.planes, m.energy_mev)), \
             patch.object(w, "run_task", side_effect=lambda op, done, fail=None: done(op(lambda: False))):
            w.execution_runs = Path(runs)
            c.dual.click()
            first = c.round
            stale = self.dual_scan("x", "first-x")
            for p in "xy":
                c.scan_finished(dict(self.dual_scan(p, "first-"+p),
                                     scan_archive=f"quad_scan/run_{p}", dual_scan_id=f"id_{p}"))
            self.assertTrue((first.folder/"A_X.json").exists())
            self.assertTrue((first.folder/"B_Y.json").exists())
            c.confirm.click()
            c.calculate.click()
            c.check_ready()
            self.assertEqual(w.measurement().overrides["QL27"]["K1"], -.58)
            self.assertTrue((first.folder/"combined.json").exists())
            result = self.first_match()
            result.start = asdict(Point("QT01"))
            result.request.update(measurement=asdict(w.measurement()), target=asdict(Point("QT06", "exit")))
            result.initial["energy_mev"] = 2200
            w.show_result(result)
            self.assertEqual(w.archive_path.parent, first.folder)
            scans = json.loads((first.folder / "summary.json").read_text())["scans"]
            for key, plane in (("A", "x"), ("B", "y")):
                self.assertEqual(scans[key]["scan_archive"], f"quad_scan/run_{plane}")
                self.assertEqual(scans[key]["dual_scan_id"], f"id_{plane}")
            self.assertTrue(w.archive_path.name.startswith("matching_"))
            self.assertEqual(first.folder.parent.parent, Path(runs)/"matching")
            self.assertFalse(c.confirm.isEnabled())
            names = list(result.magnets)
            record = dict(status="applied", record_id=result.record_id, execution_id="a"*32,
                          machine="half", backend="vm", model_fingerprint=w.model.fingerprint,
                          targets={q: dict(pv=resolve_write_target(w.context, q, quantity="K1").pv_name,
                                           **result.magnets[q]) for q in names},
                          verified_k1=dict.fromkeys(names, .8), attempted=names, verified=names)
            w.execution = record
            for invalid in (dict(status="restored"), dict(record_id="other"), dict(verified=names[:-1]),
                            dict(verified_k1={"QT01": .8}), dict(model_fingerprint="different"),
                            dict(backend="real"), dict(verified_k1=dict.fromkeys(names, .81))):
                w.execution = dict(record, **invalid)
                self.assertIsNone(w.applied_point())
            w.execution = record
            w.execution_finished(record)
            self.assertEqual(json.loads((first.folder/"execution.json").read_text()), record)
            c.next.click()
            self.assertEqual(c.round.number, 2)
            self.assertIn("Round 1 execution", c.working_label.text())
            self.assertIn("0.8 m⁻²", c.working_label.text())
            self.assertIn("Custom", c.target_label.text())
            self.assertIn("QT06 exit", c.target_label.text())
            self.assertIn("20 m", c.target_values["x", "beta"].text())
            self.assertEqual(c.round.session, first.session)
            self.assertFalse(c.confirm.isChecked())
            c.scan_finished(stale)
            self.assertFalse(c.inputs)
            with self.assertRaisesRegex(ValueError, "previous measurement"):
                c.set_source("x", stale)
            with self.assertRaisesRegex(ValueError, "Reference QL27 changed"):
                c.set_source("x", self.dual_scan("x", "changed", current=.8, ql27=0.))
            for p in "xy":
                scan = self.dual_scan(p, "second-"+p, current=.8)
                for f in scan["model_snapshot"]["fields"]:
                    if f["element_id"] == "QT02":
                        f["value"] = 1.58 if p == "x" else .85
                c.scan_finished(scan)
            c.confirm.click()
            c.calculate.click()
            qt02 = next(w.table.item(i, 2) for i in range(w.table.rowCount())
                        if w.table.item(i, 1).text() == "QT02")
            self.assertEqual(float(qt02.text()), .8)
            self.assertIn("0.8 m⁻²", c.working_label.text())
            self.assertEqual(w.comparison["basis"], "applied")
            self.assertEqual(w.comparison["scan_optics"]["qt02"], 1.58)
            self.assertEqual(c.result.overrides["QT02"]["K1"], 1.58)
            self.assertEqual(json.loads((c.round.folder/"working_point.json").read_text())["k1"]["QT02"], .8)
            self.assertEqual(json.loads((c.round.folder/"comparison.json").read_text())["reference_k1"]["QT02"], .8)
            self.assertEqual(w.previous.progress[-1]["recheck_basis"], "applied")
            self.assertFalse(w.optics_comparison.isHidden())
            for table in (w.optics_comparison, w.target_table):
                self.assertEqual(table.item(3, 0).text(), "Reconstructed")
                self.assertEqual(float(table.item(3, 3).text()),
                                 float(f"{w.comparison['planes']['x']['bmag']:.6g}"))
            self.assertIn("1.58", w.scan_comparison.text())
            qt02.setText(".9")
            self.assertIn("Manual edits", c.working_label.text())
            self.assertIn("0.9 m⁻²", c.working_label.text())
            c.compare.click()
            self.assertEqual(w.comparison["executed_k1"]["QT02"], .8)
            self.assertEqual(w.measurement().overrides["QT02"]["K1"], .9)
            self.assertEqual(w.measurement().provenance["working_point"]["source"], "manual")
            self.assertEqual(w.comparison["executed_minus_suggested"]["QT02"], 0)
            self.assertFalse(w.comparison["both_within_tolerance"])
            self.assertEqual(w.previous.progress[-1]["recheck_kind"], "combined_transport")
            self.assertEqual(w.progress.settings.item(0, 3).text(), "0.8")
            self.assertEqual(load_result(w.archive_path)[1]["executed_k1"]["QT01"], .8)
            # A portable copy made before Restore has only the original execution evidence.
            portable = copytree(first.folder, Path(runs) / "portable")
            w.execution_finished(dict(record, status="restored"))
            summary = json.loads((first.folder / "summary.json").read_text())
            self.assertEqual(summary["status"], "restored")
            self.assertIsNone(summary["applied_matching"])
            self.assertIsNone(c.round.applied)
            self.assertIsNone(c.result)
            self.assertIsNone(w.comparison)
            self.assertEqual(w.target_table.rowCount(), 3)
            self.assertFalse(w.previous.progress[-1]["recheck"])
            c.confirm.click()
            c.calculate.click()
            self.assertEqual(qt02.text(), "")
            self.assertIn("No verified execution", c.working_label.text())
            self.assertIn("—", c.working_label.text())
            with self.assertRaisesRegex(ValueError, "QT02"):
                c.check_ready()
            qt02.setText(".78")
            c.compare.click()
            self.assertEqual(w.comparison["basis"], "working")
            self.assertEqual(w.comparison["reference_k1"]["QT02"], .78)
            self.assertFalse(w.comparison["executed_k1"])
            self.assertIn("unverified", w.progress.recheck.text())
            self.assertIn("Execution unverified", w.target_heading.text())

            # Reopen the original match with its sibling execution file. It must
            # not become the live Restore target, even if it can seed a comparison.
            w.execution = None
            with patch("PyQt5.QtWidgets.QFileDialog.getOpenFileName",
                       return_value=(str(portable/"summary.json"), "")):
                w.open_archive(as_previous=True)
            c.dual.click()
            self.assertEqual(c.round.applied["record_id"], result.record_id)
            self.assertIsNone(w.execution)
            self.assertFalse(w.restore_button.isEnabled())
            journal = Path(runs)/("matching_execution_" + record["execution_id"])
            journal.mkdir()
            (journal/"execution.json").write_text(json.dumps(dict(record, status="restored")))
            self.assertIsNone(w.applied_point())

    def test_dual_capture_is_read_only_and_preserves_scan_and_optimization_baselines(self):
        w = self.workspace
        c = w.combine
        with tempfile.TemporaryDirectory() as runs, \
             patch.object(w.model, "transport", side_effect=lambda m, target: (m.planes, m.energy_mev)), \
             patch.object(w, "run_task", side_effect=lambda op, done, fail=None: done(op(lambda: False))), \
             patch.object(w, "error") as error:
            w.execution_runs = Path(runs)
            c.dual.click()
            pvs = {resolve_write_target(w.context, q, quantity="K1").pv_name: k
                   for q, k in dict(dict.fromkeys(w.presets.currentData(), .5), QL27=-.58, QT02=1.402247).items()}
            with patch("epics.caget", side_effect=lambda pv, **kw: pvs[pv]) as read, patch("epics.caput") as write:
                c.capture_working.click()
                error.assert_not_called()
                self.assertEqual(read.call_count, 7)
                write.assert_not_called()
            self.assertIn("Captured", c.working_label.text())
            self.assertIn("1.402247 m⁻²", c.working_label.text())
            for p in "xy":
                c.scan_finished(self.dual_scan(p, "scan-"+p))
            c.confirm.click()
            c.calculate.click()
            self.assertEqual(w.measurement().overrides["QT02"]["K1"], 1.402247)
            self.assertEqual(c.result.overrides["QT02"]["K1"], .5)
            self.assertEqual(json.loads((c.round.folder/"combined.json").read_text())["overrides"]["QT02"]["K1"], .5)
            self.assertEqual(w.measurement().provenance["working_point"]["source"], "captured")
            self.assertNotIn("QT02", w.manual_quads)
            row = next(i for i in range(c.table.rowCount()) if c.table.item(i, 0).text() == "QT02")
            self.assertEqual(c.table.item(row, 5).text(), "1.402247")
            self.assertFalse(c.table.item(row, 5).flags() & Qt.ItemIsEditable)

    def test_dual_state_legacy_archives_use_selected_side_regardless_of_ql27(self):
        w = self.workspace
        c = w.combine
        with tempfile.TemporaryDirectory() as runs:
            w.execution_runs = Path(runs)
            c.dual.click()
            for x, y in ((0., -.21), (-.58, 0.), (-.58, -.58)):
                for p, k in (("x", x), ("y", y)):
                    scan = self.dual_scan(p, p, ql27=k)
                    del scan["dual_scan_plane"]
                    c.set_source(p, scan)
                    self.assertEqual(c.inputs[p].overrides["QL27"]["K1"], k)
                self.assertEqual(c.table.item(0, 3).text(), "Same" if x == y else "Different")

    def test_dual_state_distinct_scan_settings_and_deferred_matching_k1(self):
        w = self.workspace
        c = w.combine
        with tempfile.TemporaryDirectory() as runs, \
             patch.object(w.model, "transport", side_effect=lambda m, target: (m.planes, m.energy_mev)), \
             patch.object(w, "run_task", side_effect=lambda op, done, fail=None: done(op(lambda: False))):
            w.execution_runs = Path(runs)
            c.dual.click()
            a = dict(self.dual_scan("x", "a"), k1_from=1.15, restore=dict(requested_k1=.5))
            b = dict(self.dual_scan("y", "b"), k1_from=.60, restore=dict(requested_k1=.75))
            a["model_snapshot"]["fields"] = [f for f in a["model_snapshot"]["fields"]
                                            if f["element_id"] not in ("QT05", "QT06")]
            for f in b["model_snapshot"]["fields"]:
                if f["element_id"] == "QT02":
                    f["value"] = .75
            c.scan_finished(a)
            c.scan_finished(b)
            rows = {c.table.item(i, 0).text(): i for i in range(c.table.rowCount())}
            self.assertFalse(c.table.isColumnHidden(4))
            self.assertEqual(c.table.item(rows["QT02"], 2).text(), "0.75")
            self.assertEqual(c.table.item(rows["QT02"], 3).text(), "Per scan")
            self.assertEqual(c.table.item(rows["QT05"], 3).text(), "Optional")
            for q in ("QT05", "QT06"):
                self.assertEqual(c.table.item(rows[q], 4).text(), "Matching only")
                self.assertEqual(c.table.item(rows[q], 2).text(), "—")
                self.assertFalse(c.table.item(rows[q], 2).flags() & Qt.ItemIsEditable)
            c.confirm.click()
            c.calculate.click()
            self.assertIsNotNone(c.result, c.preview.text())
            self.assertIn("QT05, QT06", c.preview.text())
            self.assertNotIn("QT05", w.measurement().overrides)
            with self.assertRaisesRegex(ValueError, "QT05, QT06"):
                c.check_ready()
            self.assertEqual(w.input_tabs.currentIndex(), 1)
            self.assertEqual(w.table.item(w.table.currentRow(), 1).text(), "QT05")
            current = {w.table.item(i, 1).text(): w.table.item(i, 2) for i in range(w.table.rowCount())}
            current["QT05"].setText("1.1")
            current["QT06"].setText("-1.2")
            c.check_ready()
            self.assertEqual(w.measurement().overrides["QT05"]["K1"], 1.1)
            self.assertEqual(w.measurement().overrides["QT02"]["K1"], .5)
            current["QT02"].setText(".65")
            c.check_ready()
            self.assertEqual(w.measurement().overrides["QT02"]["K1"], .65)
            self.assertEqual(c.result.overrides["QT02"]["K1"], .5)
            self.assertIn("A pre-scan K1 0.5", w.scan_k1_hint.text())
            # Legacy B without a pre-scan QT02 still works. Its QT05–06 may differ.
            b["model_snapshot"]["fields"] = [f for f in b["model_snapshot"]["fields"]
                                            if f["element_id"] != "QT02"]
            c.set_source("y", b)
            c.table.item(rows["QT05"], 1).setText("1.1")
            c.table.item(rows["QT06"], 1).setText("-1.2")
            c.confirm.click()
            c.calculate.click()
            c.check_ready()
            current["QT06"].setText("1")
            with self.assertRaisesRegex(ValueError, "QT06 differs"):
                c.check_ready()
            c.dual.click()
            self.assertTrue(c.table.isColumnHidden(4))

    def test_dual_state_optimizes_qt02_around_the_entered_working_point(self):
        w = self.workspace
        c = w.combine
        with tempfile.TemporaryDirectory() as runs, \
             patch.object(w.model, "transport", side_effect=lambda m, target: (m.planes, m.energy_mev)), \
             patch.object(w, "run_task", side_effect=lambda op, done, fail=None: done(op(lambda: False))):
            w.execution_runs = Path(runs)
            c.dual.click()
            for p in "xy":
                c.scan_finished(dict(self.dual_scan(p, p), k1_from=-1., k1_end=2.))
            c.confirm.click()
            c.calculate.click()
            rows = {w.table.item(i, 1).text(): i for i in range(w.table.rowCount())}
            for q in w.presets.currentData():
                for col, value in enumerate(("-2", "1.42", ".05"), 3):
                    w.table.item(rows[q], col).setText(value)
            qt02 = w.table.item(rows["QT02"], 2)
            for invalid in ("", "nan"):
                qt02.setText(invalid)
                self.assertIn("—", c.working_label.text())
                with self.assertRaisesRegex(ValueError, "QT02"):
                    c.check_ready()
            qt02.setText("1.4")
            with patch.object(w, "error") as error, patch.object(w, "run_task") as run:
                w.calculate_match()
                error.assert_not_called()
                run.assert_called_once()
            request = w.active_matching_request
            current = request.measurement.overrides["QT02"]["K1"]
            self.assertEqual(current, 1.4)
            low, high = request.magnets["QT02"].bounds(current)
            self.assertAlmostEqual(low, 1.35)
            self.assertAlmostEqual(high, 1.42)
            original = request.measurement.provenance["combination"]["inputs"]["x"]
            self.assertEqual(original["overrides"]["QT02"]["K1"], .5)
            self.assertEqual(request.measurement.planes, c.result.planes)
            for q in ("QT01", "QT03", "QT04", "QT05", "QT06"):
                item = w.table.item(rows[q], 2)
                item.setText(".7")
                with self.assertRaisesRegex(ValueError, q + " differs"):
                    c.check_ready()
                item.setText(".5")

    def test_snapshot_replaces_manual_origin_and_expires_pending_readbacks(self):
        w = self.workspace
        w.populate(MeasurementBaseline(Point("QL13"), 234, {p: Twiss(3, 0, 1e-8) for p in "xy"},
            "half", "vm", "ALL_MAIN", {"QL07": {"K1": .5}}))
        self.assertNotIn("manual_k1", w.measurement().provenance)
        row = next(i for i in range(w.table.rowCount()) if w.table.item(i, 1).text() == "QL07")
        w.table.item(row, 2).setText("-0.5812")
        self.assertEqual(w.measurement().provenance["manual_k1"], {"QL07": -.5812})
        w.result = self.first_match()
        w.execution_finished(dict(status="recalculate", record_id=w.result.record_id,
            precision_updates={"QL07": dict(entered=-.5812, readback=-.5812314, difference=.0000314)}))
        self.assertFalse(w.precision_button.isHidden())
        w.apply_snapshot({"machine_id": "half", "control_backend": "vm", "fields": [
            {"element_id": "QL07", "field_name": "K1", "value": -.5812}]})
        self.assertFalse(w.measurement().provenance.get("manual_k1"))
        self.assertIsNone(w.precision_record)
        self.assertTrue(w.precision_button.isHidden())

    def test_manual_ql27_readback_reconstructs_before_a_second_apply(self):
        w = self.workspace
        c = w.combine

        def transport(m, target):
            shift = m.overrides["QL27"]["K1"] * (1 if target.element == "QT02" else -1)
            return {p: replace(t, alpha=t.alpha + shift) for p, t in m.planes.items()}, m.energy_mev

        def solve(model, request, cancel):
            result = self.first_match()
            result.request = asdict(request)
            result.start = asdict(Point("QT01"))
            current = request.measurement.overrides["QT02"]["K1"]
            result.magnets["QT02"].update(current=current, change=.8-current)
            return result

        with tempfile.TemporaryDirectory() as runs, \
             patch.object(w.model, "transport", side_effect=transport), \
             patch.object(w, "run_task", side_effect=lambda op, done, fail=None: done(op(lambda: False))), \
             patch("half_linac.src.apps.emit_measure.matching_workspace.solve_matching", side_effect=solve), \
             patch.object(w, "error") as error:
            w.execution_runs = Path(runs)
            w.execution_latest = Path(runs)/"latest.json"
            w.execution = None
            c.dual.click()
            a = self.dual_scan("x", "a")
            a["model_snapshot"]["fields"] = [f for f in a["model_snapshot"]["fields"]
                                             if f["element_id"] != "QL27"]
            c.set_source("x", a)
            c.set_source("y", self.dual_scan("y", "b"))
            c.table.item(0, 1).setText("-.5812")
            c.confirm.click()
            c.reconstruct()
            for i in range(w.table.rowCount()):
                if w.table.item(i, 1).text() in w.presets.currentData():
                    for col, text in enumerate(("-5", "5", "2"), 3):
                        w.table.item(i, col).setText(text)
            scan_k1 = c.inputs["x"].overrides["QT02"]["K1"]
            row = next(i for i in range(w.table.rowCount()) if w.table.item(i, 1).text() == "QT02")
            w.table.item(row, 2).setText(".61")
            w.calculate_match()
            old = w.result
            original = (c.round.folder/"combined.json").read_bytes()
            self.assertEqual(old.request["measurement"]["provenance"]["manual_k1"],
                             {"QL27": -.5812, "QT02": .61})
            pvs = {resolve_write_target(w.context, q, quantity="K1").pv_name: .5
                   for q in w.presets.currentData()}
            pv = resolve_write_target(w.context, "QL27", quantity="K1").pv_name
            pvs[pv] = -.5812314
            pvs[resolve_write_target(w.context, "QT02", quantity="K1").pv_name] = .610032
            with patch("epics.caget", side_effect=lambda pv, **kw: pvs[pv]), \
                 patch("epics.caput", side_effect=lambda pv, value, **kw: pvs.update({pv: value}) or 1) as write:
                w.apply_button.click()
                self.assertIn("QL27", w.execution_label.text())
                self.assertIn("-0.5812314", w.execution_label.text())
                self.assertFalse(w.apply_button.isEnabled())
                self.assertFalse(w.precision_button.isHidden())
                w.precision_button.click()
                error.assert_not_called()
                write.assert_not_called()
                self.assertTrue(w.precision_button.isHidden())
                self.assertTrue(w.apply_button.isEnabled())
                self.assertNotEqual(w.result.record_id, old.record_id)
                self.assertEqual(old.request["measurement"]["overrides"]["QL27"]["K1"], -.5812)
                self.assertEqual(w.measurement().overrides["QL27"]["K1"], -.5812314)
                self.assertEqual(w.measurement().overrides["QT02"]["K1"], .610032)
                self.assertEqual(w.result.request["measurement"]["provenance"]["working_point"]["k1"]["QT02"],
                                 .610032)
                self.assertEqual(c.inputs["x"].overrides["QT02"]["K1"], scan_k1)
                self.assertFalse(w.measurement().provenance["manual_k1"])
                self.assertEqual((c.round.folder/"combined.json").read_bytes(), original)
                self.assertEqual(c.result.planes["x"].alpha, 1.)
                self.assertAlmostEqual(c.result.planes["y"].alpha, 1. + .21 - .5812314)
                self.assertEqual(c.inputs["y"].overrides["QL27"]["K1"], -.21)
                c.check_ready()
                w.apply_button.click()
                self.assertEqual(w.execution["status"], "applied")
                self.assertEqual(write.call_count, 6)
                self.assertEqual(pvs[pv], -.5812314)

    def test_dual_state_rejects_wrong_plane_failed_restore_and_inconsistent_k1(self):
        w = self.workspace
        c = w.combine
        with tempfile.TemporaryDirectory() as runs, patch.object(w, "run_task") as run:
            w.execution_runs = Path(runs)
            c.dual.click()
            a = self.dual_scan("x", "a")
            with self.assertRaisesRegex(ValueError, "Scan plane"):
                c.set_source("x", dict(a, dual_scan_plane="y"))
            with self.assertRaisesRegex(ValueError, "QT02 / PRF09"):
                c.set_source("x", dict(a, flag="PRF08"))
            with self.assertRaisesRegex(ValueError, "QT02 restoration target"):
                c.set_source("x", dict(a, restore={"requested_k1": .7}))
            with self.assertRaisesRegex(ValueError, "QT02 restoration target"):
                c.set_source("y", dict(self.dual_scan("y", "b"), restore={"requested_k1": .8}))
            c.scan_finished(a)
            c.scan_finished(dict(a, restore={"write_completed": False}))
            self.assertNotIn("x", c.inputs)
            c.scan_finished(a)
            c.scan_finished(self.dual_scan("y", "b", current=.51))
            c.confirm.click()
            c.calculate.click()
            self.assertIn("same K1 for QT01, QT03, QT04", c.preview.text())
            c.set_source("y", dict(self.dual_scan("y", "b"), dual_state_id="older"))
            c.confirm.click()
            c.calculate.click()
            self.assertIn("different dual-state rounds", c.preview.text())
            run.assert_not_called()

    def test_combination_manual_source_can_use_one_plane(self):
        w = self.workspace
        w.source.setCurrentText("QT02")
        w.energy.setText("2200")
        for field, value in (("beta", "4"), ("alpha", "-2"), ("emittance", ".01")):
            w.edits["x", field].setText(value)
        w.combine.load("x", "form")
        self.assertEqual(w.combine.inputs["x"].planes, {"x": Twiss(4, -2, 1e-8)})
        w.edits["x", "beta"].setText("7")
        self.assertEqual(w.combine.inputs["x"].planes["x"].beta, 4)

    def test_apply_checks_combined_path_before_first_matching_magnet(self):
        w = self.workspace
        inputs = {p: MeasurementBaseline(Point("QT02"), 2200, {p: Twiss(4, 1, 1e-8)},
                  "half", "vm", "ALL_MAIN", {"QL27": {"K1": k}, "QT01": {"K1": -1.3}})
                  for p, k in (("x", -.58), ("y", 0))}
        with patch.object(w.model, "transport", side_effect=lambda m, target: (m.planes, m.energy_mev)):
            result = combine_measurements(w.model, inputs, Point("QL27"), "x", confirmed=True)
        start = Point("QT01")
        request = MatchingRequest(result, Point("QT02"), {"QT01": MagnetLimit(-5, 5, 1)})
        w.result = MatchingResult(asdict(request), w.model.snapshot, asdict(start), {}, {}, {}, {},
            {"QT01": dict(current=-1.3, suggested=-1.2, change=.1)}, "model_target_met", {})
        w.stale = False
        with patch.object(w, "execution_io") as io, patch.object(w, "error") as error, \
             patch.object(w, "run_task", side_effect=lambda operation, done: operation(lambda: False)):
            w.apply_suggestion()
            error.assert_not_called()
            _, targets, expected = io.return_value.apply.call_args.args
            self.assertEqual(set(targets), {"QT01"})
            self.assertEqual(expected[resolve_write_target(w.context, "QL27", quantity="K1").pv_name], -.58)

    def test_iteration_sources_confirmation_and_partial_comparison(self):
        w = self.workspace
        w.result = self.first_match()
        w.populate(MeasurementBaseline(Point("QL13"), 234, {p: Twiss(3, 0, 1e-8) for p in "xy"},
            "half", "vm", "ALL_MAIN", {"QL07": {"K1": .5}}))
        w.match_mode.setCurrentText("Iterative match")
        self.assertEqual(w.previous.record_id, w.result.record_id)
        self.assertEqual(w.custom_target(), w.result.target_twiss)
        self.assertFalse(w.overrides())
        self.assertTrue(all(not edit.text() for edit in w.edits.values()))
        self.assertEqual(w.target.currentText(), "QL12")
        w.import_inputs({"machine_id": "half", "backend": "vm", "quad": "QL13", "energy_mev": 234,
            "fit_summary": {"xplane": {"status": "valid", "beta": 20.000000123, "alpha": .4,
                                       "emittance": .01}, "yplane": {"status": "fit_failed"}}})
        self.assertEqual(w.plane_sources["y"].currentText(), "Previous")
        self.assertIn("QL07 entrance", w.reference_label.text())
        self.assertTrue(w.edits["y", "beta"].isReadOnly())
        self.assertEqual(w.edits["y", "beta"].text(), "6")
        self.assertEqual(w.measurement().planes, {"x": Twiss(20.000000123, .4, 1e-8)})
        w.apply_snapshot({"machine_id": "half", "control_backend": "vm", "fields": [
            {"element_id": q, "field_name": "K1", "value": .65} for q in w.presets.currentData()]})
        with patch.object(w, "error") as error, patch.object(w, "run_task") as run:
            w.calculate_match()
            self.assertIn("upstream", str(error.call_args.args[0]))
            run.assert_not_called()
            w.upstream_confirmed.setChecked(True)
            w.step_fraction.setCurrentText("25%")
            w.calculate_match()
            run.assert_called_once()
        request = w.active_matching_request
        self.assertEqual(request.step_fraction, .25)
        self.assertTrue(request.upstream_confirmed)
        self.assertEqual(request.previous, w.previous)
        self.assertEqual(len(request.magnets), 6)
        self.assertEqual(request.measurement.overrides["QL07"]["K1"], .65)
        self.assertEqual(set(request.measurement.planes), {"x"})
        with patch.object(w.model, "transport", return_value=(request.measurement.planes, 114)):
            comparison = compare_measurement(w.model, w.result, request.measurement)
        w.show_comparison(comparison, persist=False)
        self.assertIn("Y: Not measured", w.comparison_label.text())
        self.assertIn("incomplete", w.comparison_label.text())
        self.assertEqual(w.target_table.item(3, 0).text(), "Transported")
        self.assertEqual(w.target_table.item(3, 1).text(), "20")
        self.assertEqual([w.target_table.item(3, i).text() for i in (4, 5, 6)], ["—"] * 3)
        w.stale = False
        w.plane_sources["y"].setCurrentText("Measured")
        self.assertTrue(w.stale)
        self.assertFalse(w.upstream_confirmed.isChecked())
        self.assertEqual(w.edits["y", "beta"].text(), "")
        w.edits["y", "beta"].setText("4")
        w.plane_sources["y"].setCurrentText("Previous")
        w.plane_sources["x"].setCurrentText("Previous")
        with self.assertRaisesRegex(ValueError, "At least one"):
            w.measurement()
        w.match_mode.setCurrentText("New match")
        self.assertEqual(w.edits["y", "beta"].text(), "4")
        self.assertTrue(w.plane_sources["x"].isHidden())
        self.assertFalse(w.edits["y", "beta"].isReadOnly())

    def test_target_summary_uses_step_prediction_and_direct_remeasurement(self):
        w = self.workspace
        result = self.first_match()
        result.request["step_fraction"] = .5
        result.candidate = deepcopy(result.current)
        result.candidate["x"][-1]["beta"] = 19.
        with patch.object(w, "archive"):
            w.show_result(result)
        table = w.target_table
        self.assertEqual(table.rowCount(), 3)
        self.assertEqual(table.item(2, 0).text(), "Step 50%")
        self.assertEqual([table.item(i, 1).text() for i in range(3)], ["20", "3", "19"])
        self.assertEqual([table.item(i, 3).text() for i in range(3)], ["1", "2", "1"])
        measured = MeasurementBaseline(Point("QL12", "exit"), 234,
            {p: Twiss(18, .3, 1e-8) for p in "xy"}, "half", "vm", "ALL_MAIN",
            {q: {"K1": .8} for q in result.magnets}, same_state_declared=True)
        with patch.object(w.model, "transport", return_value=(measured.planes, measured.energy_mev)):
            w.show_comparison(compare_measurement(w.model, result, measured), persist=False)
        self.assertEqual(table.item(3, 0).text(), "Measured")
        self.assertEqual(table.item(3, 1).text(), "18")
        self.assertEqual(table.item(3, 5).text(), "0.3")

    def test_iteration_archive_reload_and_next_round(self):
        w = self.workspace
        first = self.first_match()
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "matching.json"
            save_result(path, first)
            with patch("PyQt5.QtWidgets.QFileDialog.getOpenFileName", return_value=(str(path), "")):
                w.load_previous.click()
            self.assertEqual(w.previous.record_id, first.record_id)
            second = deepcopy(first)
            second.record_id = "second"
            second.request["previous"] = asdict(w.previous)
            second.request["measurement"]["planes"].pop("y")
            second.initial["sources"] = deepcopy(first.plane_sources)
            second.initial["sources"]["x"].update(record_id="second", round_number=2)
            second.initial["sources"]["y"].update(source="previous", inherited_rounds=1)
            second.diagnostics["entrance_bmag"] = {"x": 1.05, "y": None}
            with patch.object(w, "archive"):
                w.show_result(second)
            self.assertIn("Y inherited from round 1", w.input_summary.text())
            self.assertEqual(w.progress.table.rowCount(), 2)
            self.assertEqual(w.progress.table.item(1, 4).text(), "From R1")
            self.assertIn("Y —", w.progress.change.text())
            self.assertIn("Verify both", w.progress.hint.text())
            self.assertIn("Bmag 1.05", w.consistency_label.text())
            self.assertTrue(w.apply_button.isEnabled())
            w.next_round.click()
            self.assertEqual(w.previous.record_id, "second")
            self.assertFalse(w.apply_button.isEnabled())
            save_result(path, second)
            with patch("PyQt5.QtWidgets.QFileDialog.getOpenFileName", return_value=(str(path), "")):
                w.open_archive()
            self.assertEqual(w.previous.round_number, 2)
            self.assertEqual(w.progress.table.rowCount(), 2)
            self.assertEqual(w.previous.sources["y"]["record_id"], first.record_id)
            self.assertFalse(w.overrides())
            self.assertTrue(w.stale)
            self.assertEqual(w.custom_target(), first.target_twiss)

    def test_step_selection_and_next_round_from_new_match(self):
        w = self.workspace
        result = self.first_match()
        self.assertEqual(w.step_fraction.currentData(), 1.)
        result.request["step_fraction"] = .5
        w.step_fraction.setCurrentText("50%")
        with patch.object(w, "archive"):
            w.show_result(result)
        self.assertFalse(w.next_round.isHidden())
        self.assertIn("50%", w.apply_button.text())
        self.assertEqual(w.progress.table.item(0, 1).text(), "50%")
        w.step_fraction.setCurrentText("25%")
        self.assertTrue(w.stale)
        self.assertFalse(w.verify_button.isEnabled())
        self.assertFalse(w.apply_button.isEnabled())
        w.next_round.click()
        self.assertTrue(w.iterative)
        self.assertEqual(w.step_fraction.currentData(), .5)
        self.assertFalse(w.overrides())
        self.assertEqual(w.previous.record_id, result.record_id)
        self.assertTrue(w.next_round.isHidden())

    def test_progress_pause_and_new_target(self):
        first = self.first_match()
        panel = self.workspace.progress
        from half_linac.src.apps.emit_measure.matching import IterationReference
        second = deepcopy(first)
        second.request["previous"] = asdict(IterationReference.from_result(first))
        second.request["target_twiss"]["x"]["beta"] += 1e-13  # Cross-platform replay rounding.
        second.diagnostics["before_bmag"] = dict(x=1.2, y=2.1)
        panel.display(second)
        self.assertIn("worsened", panel.hint.text())
        self.assertIn("X -0.800000 vs R1", panel.change.text())
        second.request["target_twiss"]["x"]["beta"] += 2.
        panel.display(second)
        self.assertEqual(panel.table.rowCount(), 1)
        self.assertNotIn("vs R1", panel.change.text())
        second.diagnostics["before_bmag"] = dict(x=1.001, y=1.002)
        panel.display(second)
        self.assertIn("within tolerance", panel.hint.text())

    def test_failed_scan_cannot_reuse_the_outgoing_round(self):
        w = self.workspace
        w.result = self.first_match()
        w.match_mode.setCurrentIndex(1)
        valid = {"status": "valid", "beta": 2, "alpha": -1, "emittance": .05}
        payload = {"machine_id": "half", "backend": "vm", "quad": "QL13", "energy_mev": 234,
                   "fit_summary": {"yplane": valid}}
        w.import_inputs(payload)
        self.assertEqual(set(w.measurement().planes), {"y"})
        w.upstream_confirmed.setChecked(True)
        w.stale = False
        payload["fit_summary"] = {"xplane": {"status": "failed"}, "yplane": {"status": "failed"}}
        with self.assertRaisesRegex(ValueError, "Neither"):
            w.import_inputs(payload)
        self.assertTrue(w.stale)
        self.assertFalse(w.upstream_confirmed.isChecked())
        with self.assertRaisesRegex(ValueError, "Enter valid"):
            w.measurement()
        payload["fit_summary"] = {"xplane": valid, "yplane": valid}
        w.import_inputs(payload)
        self.assertEqual(set(w.measurement().planes), {"x", "y"})
        self.assertTrue(w.upstream_confirmed.isHidden())

    def test_custom_target_preview_validation_and_boundary_reset(self):
        w = self.workspace
        values = {"x": TwissTarget(18.6, 0.6), "y": TwissTarget(12, -0.14)}
        rows = [{"x": TwissTarget(1, 0), "y": TwissTarget(2, 0)}] * (len(w.model.names) + 1)
        rows[w.model.position(Point("QL12", "exit"))] = values
        with patch.object(w.model, "design_boundaries", return_value=rows), \
             patch.object(w, "run_task", side_effect=lambda op, done, fail: done(op(None))):
            w.show()
        w.select_group()
        self.assertTrue(all(edit.isReadOnly() for edit in w.target_edits.values()))
        self.assertIsNone(w.custom_target())
        self.assertEqual(w.target_edits["x", "beta"].text(), "18.6")
        self.assertIn("QL12 exit · ALL_MAIN", w.target_heading.text())
        self.assertEqual(w.target_table.rowCount(), 1)
        self.assertEqual(w.target_table.item(0, 1).text(), "18.6")
        self.assertIn("Design", w.combine.target_label.text())
        self.assertIn("QL12 exit", w.combine.target_label.text())
        self.assertIn("18.6 m", w.combine.target_values["x", "beta"].text())
        self.assertIn("-0.14", w.combine.target_values["y", "alpha"].text())
        self.assertTrue(w.combine.working_label.isHidden())
        w.input_tabs.setCurrentWidget(w.combine)
        w.combine.edit_target.click()
        self.assertIs(w.input_tabs.currentWidget(), w.measurement_scroll)
        w.input_tabs.setCurrentWidget(w.combine)
        w.target_settings.click()
        self.assertIs(w.input_tabs.currentWidget(), w.measurement_scroll)
        w.target_mode.setCurrentText("Custom")
        self.assertEqual(w.target_table.item(0, 0).text(), "Custom")
        self.assertEqual(w.custom_target(), values)
        self.assertTrue(all(not edit.isReadOnly() for edit in w.target_edits.values()))
        for key, bad in (("beta", "0"), ("beta", "-1"), ("alpha", "nan"), ("alpha", "")):
            edit = w.target_edits["y", key]
            old = edit.text()
            edit.setText(bad)
            self.assertEqual(w.target_table.item(0, 6).text(), "—")
            self.assertIn("—", w.combine.target_values["y", key].text())
            with patch.object(w, "error") as error, patch.object(w, "run_task") as run:
                w.calculate_match()
                self.assertIn("Target Y", str(error.call_args.args[0]))
                run.assert_not_called()
            edit.setText(old)
        w.stale = False
        w.target_edits["x", "alpha"].setText("-1.2")
        self.assertEqual(w.target_table.item(0, 2).text(), "-1.2")
        self.assertTrue(w.stale)
        w.populate(MeasurementBaseline(Point("QL07"), 114,
            {p: Twiss(3, 0, 1e-8) for p in "xy"}, "half", "vm", "ALL_MAIN",
            {q: {"K1": 0} for q in w.presets.currentData()}))
        with patch.object(w, "run_task") as run, patch.object(w, "error") as error:
            w.calculate_match()
            error.assert_not_called()
            run.assert_called_once()
        self.assertEqual(w.active_matching_request.target_twiss["x"], TwissTarget(18.6, -1.2))
        self.assertEqual(w.active_matching_request.target_twiss["y"], values["y"])
        w.target_edge.setCurrentText("entrance")
        self.assertEqual(w.target_mode.currentText(), "Design")
        self.assertIn("QL12 entrance", w.target_heading.text())
        self.assertIn("QL12 entrance", w.combine.target_label.text())
        self.assertIn("Design", w.combine.target_label.text())
        self.assertEqual(w.target_table.item(0, 1).text(), "1")
        self.assertEqual(w.target_edits["x", "beta"].text(), "1")
        self.assertTrue(w.target_edits["x", "alpha"].isReadOnly())

    def test_open_custom_then_legacy_archive_and_invalidate(self):
        w = self.workspace
        baseline = MeasurementBaseline(Point("QL07"), 114, {p: Twiss(3, 0, 1e-8) for p in "xy"},
            "half", "vm", "ALL_MAIN", {"QL07": {"K1": 0}}, same_state_declared=True)
        targets = {"x": TwissTarget(20, 0.4), "y": TwissTarget(11, -0.25)}
        request = MatchingRequest(baseline, Point("QL12", "exit"),
            {"QL07": MagnetLimit(-5, 5, 2)}, target_twiss=targets)
        profiles = {p: [dict(s_m=1, beta=3, alpha=0, emittance=1e-8, sigma_m=1e-4)] for p in "xy"}
        result = MatchingResult(asdict(request), w.model.snapshot, asdict(baseline.point), {},
            profiles, profiles, profiles, {}, "model_target_met",
            {"after_bmag": {"x": 1., "y": 1.}, "rank": 4, "evaluations": 1, "solver_message": "OK"})
        with tempfile.TemporaryDirectory() as d, patch.object(w, "error") as error:
            path = Path(d) / "result.json"
            with patch("PyQt5.QtWidgets.QFileDialog.getOpenFileName", return_value=(str(path), "")):
                save_result(path, result)
                w.open_archive()
                error.assert_not_called()
                self.assertTrue(w.stale)
                self.assertEqual(w.custom_target(), targets)
                self.assertEqual(w.figure.axes[0].lines[-1].get_label(), "Custom target")
                w.stale = False
                w.update_execution_buttons()
                self.assertTrue(w.apply_button.isEnabled())
                w.target_edits["x", "beta"].setText("22")
                self.assertIn("Custom", w.combine.target_label.text())
                self.assertIn("22 m", w.combine.target_values["x", "beta"].text())
                self.assertFalse(w.apply_button.isEnabled())
                self.assertEqual(w.result.target_twiss, targets)
                self.assertIn("Previous result", w.target_heading.text())
                self.assertEqual(w.target_table.item(0, 0).text(), "Custom")
                self.assertEqual(w.target_table.item(0, 1).text(), "20")
                self.assertEqual(w.target_table.item(0, 5).text(), "-0.25")
                result.request.pop("target_twiss")
                save_result(path, result)
                w.open_archive()
                error.assert_not_called()
                self.assertIsNone(w.custom_target())
                self.assertEqual(w.target_edits["x", "beta"].text(), "3")
                self.assertEqual(w.target_table.item(0, 0).text(), "Design")
                self.assertEqual(w.target_table.item(0, 1).text(), "3")

    def test_construct_groups_and_manual_si_input(self):
        w = self.workspace
        self.assertIsNotNone(w.model)
        self.assertEqual(w.line.currentData(), "ALL_MAIN")
        self.assertEqual(w.presets.count(), 2)
        self.assertEqual(w.tolerance.text(), "0.01")
        self.assertEqual(w.acceptance.text(), "0.01")
        self.assertTrue(all(not edit.text() for edit in w.envelopes.values()))
        self.assertEqual(
            tuple(w.presets.itemData(0)),
            tuple(f"QL{i:02d}" for i in range(7, 13)),
        )
        baseline = MeasurementBaseline(Point("QL09"), 114.15,
            {p: Twiss(3, 0.2, 2e-8) for p in ("x", "y")}, "half", "vm", "ALL_MAIN", {},
            {"kind": "manual"}, True)
        w.populate(baseline)
        self.assertTrue(w.measurement().same_state_declared)
        self.assertEqual(w.measurement().provenance["state_assumption"],
                         "matching_immediately_after_measurement")
        self.assertNotIn("declaration_at", w.measurement().provenance)
        self.assertAlmostEqual(w.measurement().planes["x"].emittance, 2e-8)
        w.select_group()
        self.assertEqual(w.context.emit_measure_workflow.matching_initial_evaluations, 100)
        self.assertEqual(w.context.emit_measure_workflow.matching_max_evaluations, 300)
        self.assertEqual(w.target.currentText(), "QL12")
        selected_rows = [r for r in range(w.table.rowCount())
                         if w.table.item(r, 0).checkState() == Qt.Checked]
        selected = [w.table.item(row, 1).text() for row in selected_rows]
        self.assertEqual(selected, [f"QL{i:02d}" for i in range(7, 13)])
        self.assertTrue(all(
            (w.table.item(row, 3).text(), w.table.item(row, 4).text(),
             w.table.item(row, 5).text()) == ("-5", "5", "2")
            for row in selected_rows
        ))
        w.stale = False; w.energy.setText("115")
        self.assertTrue(w.stale)

    def test_scan_import_uses_same_route_archived_vm_k1_without_pvs(self):
        w = self.workspace
        local = dict(element_id="QT02", field_name="K1", value=1.25)
        upstream = dict(element_id="QT01", field_name="K1", value=-1.32)
        full = dict(machine_id="half", control_backend="vm", line=w.line.currentData(),
                    fingerprint=w.model.fingerprint, fields=[local, upstream])
        payload = dict(quad="QT02", energy_mev=2200, machine_id="half", backend="vm",
                       fit_summary={p+"plane": dict(status="valid", beta=7., alpha=.5,
                                                  emittance=.01) for p in "xy"},
                       model_snapshot=dict(fields=[local]), full_line_snapshot=full)
        w.import_inputs(payload)
        self.assertEqual(w.overrides()["QT01"]["K1"], -1.32)
        self.assertEqual(w.overrides()["QT02"]["K1"], 1.25)
        self.assertIn("archived K1", w.status.text())
        for changes in (dict(line="another"), dict(fingerprint=None), dict(capture_warning="local only")):
            w.import_inputs(dict(payload, full_line_snapshot=dict(full, **changes)))
            self.assertNotIn("K1", w.overrides().get("QT01", {}))
        for changes in (dict(fingerprint="different"), dict(machine_id="irfel"),
                        dict(control_backend="real"), dict(fields=[dict(local, value=2.)]),
                        dict(fields=[dict(upstream, model_unit="A")]), dict(source="design")):
            with self.subTest(changes=changes), self.assertRaises(ValueError):
                w.import_inputs(dict(payload, full_line_snapshot=dict(full, **changes)))

    def test_dump_scan_import_on_main_only_uses_verified_shared_k1(self):
        w = self.workspace
        self.assertEqual(w.line.currentData(), "ALL_MAIN")
        dump = ElegantMatchingModel(build_model_backend(self.context, line_name="ALL_DUMP"))
        fields = [dict(element_id=q, field_name="K1", value=k) for q, k in
                  (("QL27", -.21), ("QT02", 1.25), ("QT06", -1.8), ("QDU01", 1.), ("QT07", 2.))]
        full = dict(machine_id="half", control_backend="vm", line="ALL_DUMP",
                    fingerprint=dump.fingerprint, fields=fields)
        scan = dict(quad="QT02", flag="PRF09", energy_mev=2200, machine_id="half", backend="vm",
                    fit_summary={p+"plane": dict(status="valid", beta=7., alpha=.5,
                                                 emittance=.01) for p in "xy"},
                    model_snapshot=dict(fields=fields[:2]), full_line_snapshot=full)
        original = deepcopy(scan)
        w.import_inputs(scan)
        self.assertEqual(w.overrides()["QT06"]["K1"], -1.8)
        self.assertNotIn("K1", w.overrides().get("QT07", {}))
        with tempfile.TemporaryDirectory() as runs:
            w.execution_runs = Path(runs)
            w.combine.dual.click()
            w.combine.scan_finished(dict(scan, dual_state_id=w.combine.round.id, dual_scan_plane="y"))
            self.assertIn("y", w.combine.inputs, w.status.text())
            m = w.combine.inputs["y"]
            self.assertEqual(m.line, "ALL_MAIN")
            self.assertEqual(m.provenance["archive"]["full_line_snapshot"], full)
            self.assertEqual(m.overrides, {"QL27": {"K1": -.21}, "QT02": {"K1": 1.25}, "QT06": {"K1": -1.8}})
            for change, message in ((dict(flag="PRFD"), "shared path"),
                                    (dict(model_snapshot=dict(fields=[fields[-1]])), "shared path"),
                                    (dict(full_line_snapshot=dict(full, fingerprint=w.model.fingerprint)), "fingerprint"),
                                    (dict(full_line_snapshot=dict(full, fingerprint=None)), "Cannot verify"),
                                    (dict(full_line_snapshot=dict(full, control_backend="real")), "control_backend"),
                                    (dict(model_snapshot=dict(fields=[dict(fields[1], value=5.)])), "conflicting")):
                with self.subTest(message=message), self.assertRaisesRegex(ValueError, message):
                    w.combine.set_source("x", dict(scan, **change))
        self.assertEqual(scan, original)

    def test_snapshot_identity_rejected_without_reading_pvs(self):
        w = self.workspace
        with patch.object(w, "error") as error:
            w.apply_snapshot({"machine_id": "irfel", "control_backend": "real", "fields": []})
            error.assert_called_once()
        w.apply_snapshot({"machine_id": "half", "control_backend": "vm", "fields": [
            {"element_id": "QL07", "field_name": "K1", "value": 2}]})
        row = next(r for r in range(w.table.rowCount()) if w.table.item(r, 1).text() == "QL07")
        self.assertEqual(w.table.item(row, 2).text(), "2.0")
        self.assertTrue(w.stale)

    def test_missing_limits_identify_and_focus_cell(self):
        w = self.workspace
        w.select_group()
        selected = [r for r in range(w.table.rowCount())
                    if w.table.item(r, 0).checkState() == Qt.Checked]
        for row in selected:
            w.table.item(row, 2).setText("1")
            for column in (3, 4, 5):
                w.table.item(row, column).setText("")
        with patch.object(w, "error") as error, patch.object(w, "run_task") as run:
            w.calculate_match()
            message = str(error.call_args.args[0])
            self.assertIn("QL07: Lower", message)
            self.assertIn("QL07: Upper", message)
            self.assertIn("QL07: Max |ΔK1|", message)
            run.assert_not_called()
        self.assertEqual(w.table.currentRow(), selected[0])
        self.assertEqual(w.table.currentColumn(), 3)
        for row in selected:
            for column, value in ((3, "-2"), (4, "2"), (5, "0.2")):
                w.table.item(row, column).setText(value)
        self.assertEqual(len(w.selected_magnet_limits()), 6)
        w.table.item(selected[0], 5).setText("nan")
        with self.assertRaisesRegex(ValueError, "finite number"):
            w.selected_magnet_limits()

    def test_multi_screen_import_edge_and_uncertainty(self):
        payload = {"schema": "emit_multi_screen_v1", "machine": "half", "backend": "vm",
            "model_line": "ALL_MAIN", "reference_element": "PRF06", "energy_mev": 2200,
            "reconstruction": {p: {"status": "valid", "beta_m": 3, "alpha": 0.1,
                "geometric_emittance_m_rad": 2e-9, "geometric_emittance_standard_deviation_m_rad": 1e-10}
                               for p in ("x", "y")}}
        measurement = import_measurement(payload)
        self.assertEqual(measurement.point.edge, "exit")
        w = self.workspace
        w.populate(measurement)
        self.assertIn("uncertainty", w.measurement().provenance)
        w.edits["x", "beta"].setText("4")
        self.assertNotIn("uncertainty", w.measurement().provenance)

    def test_matching_failure_is_archived(self):
        w = self.workspace
        baseline = MeasurementBaseline(
            Point("QL07"),
            114.15,
            {plane: Twiss(3, 0.2, 2e-8) for plane in ("x", "y")},
            "half",
            "vm",
            "ALL_MAIN",
            {"QL07": {"K1": 0.0}},
            same_state_declared=True,
        )
        w.active_matching_request = MatchingRequest(
            baseline,
            Point("QL08", "exit"),
            {"QL07": MagnetLimit(-5, 5, 2)},
            initial_evaluations=100,
            max_evaluations=300,
        )
        failure = {
            "message": "backend failed",
            "exception_type": "RuntimeError",
            "cancelled": False,
        }

        with tempfile.TemporaryDirectory() as directory:
            with patch(
                "half_linac.src.apps.emit_measure.matching_workspace.resolve_app_runtime_paths",
                return_value={"runs_dir": Path(directory)},
            ):
                w.matching_failed(failure)
            payload = json.loads(w.failure_archive_path.read_text(encoding="utf-8"))

        self.assertEqual(payload["schema"], "emit_matching_failure_v1")
        self.assertEqual(payload["failure"]["termination_reason"], "solver_exception")
        self.assertEqual(payload["request"]["initial_evaluations"], 100)
        self.assertIsNone(w.active_matching_request)
        self.assertIn("Failure diagnostic archived", w.status.text())

    def test_apply_restore_buttons_and_durable_originals(self):
        w = self.workspace
        names = ["QL07", "QL08"]
        originals = {q: float(w.model.elements[q]["K1"]) for q in names}
        baseline = MeasurementBaseline(Point("QL07"), 114.15,
            {p: Twiss(3, 0.2, 2e-8) for p in ("x", "y")}, "half", "vm", "ALL_MAIN",
            {q: {"K1": v} for q, v in originals.items()}, same_state_declared=True)
        request = {"measurement": asdict(baseline), "target": asdict(Point("QL08", "exit")),
                   "magnets": {q: {"lower": -20, "upper": 20, "max_change": 1} for q in names}}
        w.result = MatchingResult(request, {"fingerprint": w.model.fingerprint}, asdict(Point("QL07")),
            {}, {}, {}, {}, {q: {"current": v, "suggested": v + .1, "change": .1}
                              for q, v in originals.items()}, "model_target_met", {})
        pvs = {resolve_write_target(w.context, q, quantity="K1").pv_name: v for q, v in originals.items()}
        before = dict(pvs)
        def write(pv, value, **kwargs):
            pvs[pv] = value
            return 1
        def synchronous(operation, completed):
            completed(operation(lambda: False))
        with tempfile.TemporaryDirectory() as directory:
            w.execution_runs = Path(directory) / "runs"
            w.execution_latest = Path(directory) / "matching_execution_latest.json"
            w.stale = False
            w.update_execution_buttons()
            self.assertTrue(w.apply_button.isEnabled())
            with patch("epics.caget", side_effect=lambda pv, **kw: pvs[pv]), \
                 patch("epics.caput", side_effect=write), patch.object(w, "run_task", side_effect=synchronous), \
                 patch.object(w, "error") as error:
                w.apply_suggestion()
                error.assert_not_called()
                self.assertEqual(w.execution["status"], "applied")
                journal = w.execution_runs / "matching" / "executions" / w.execution["execution_id"] / "execution.json"
                self.assertEqual(json.loads(journal.read_text())["status"], "applied")
                self.assertTrue(w.execution_latest.exists())
                self.assertTrue(w.restore_button.isEnabled())
                self.assertFalse(w.apply_button.isEnabled())
                with patch("half_linac.src.apps.emit_measure.matching_workspace.resolve_app_runtime_paths",
                           return_value={"runs_dir": w.execution_runs}):
                    reopened = MatchingWorkspace(self.context)
                    self.assertTrue(reopened.restore_button.isEnabled())
                    self.assertEqual(reopened.execution["original"], originals)
                    reopened.timer.stop()
                    reopened.close()
                w.restore_previous()
                error.assert_not_called()
                self.assertEqual(pvs, before)
                self.assertEqual(w.execution["status"], "restored")
                self.assertEqual(json.loads(journal.read_text())["status"], "restored")
                self.assertFalse(w.restore_button.isEnabled())


if __name__ == "__main__":
    unittest.main()
