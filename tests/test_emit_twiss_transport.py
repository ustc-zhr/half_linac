"""Offline controls, occurrence alignment and actual Elegant regressions."""
import json
import math
import shutil
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

from scripts.check_emittance_matching import isolated_model, load_app_context
from half_linac.src.apps.emit_measure import twiss_snapshot as snapshots, twiss_tracking as tracking
from half_linac.src.apps.emit_measure.twiss_transport import Point, boundary, compare, entrance_energy, residuals


class TwissTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.model = isolated_model(tmp.name)
        self.context = load_app_context("emit_measure", machine_id="half", control_backend="vm")
        self.design = snapshots.design_snapshot(self.context, self.model)
        self.selected = snapshots.select_snapshot(self.context, self.model, self.design)
        self.request = dict(mode="Beam Mismatch", plane="xplane", source="QL09", edge="entrance",
                            energy=114.15, beta=22.11, alpha=6.02, snapshot=self.selected)

    def test_partial_stops_and_explicit_fill_preserves_original(self):
        local = dict(self.design, fields=[f for f in self.design["fields"] if f["element_id"] in ("QL09","QL10")])
        local["fields"][0] = dict(local["fields"][0], value=0.1)
        partial = snapshots.select_snapshot(self.context, self.model, local)
        names = self.model.names
        start, end = snapshots.interval(names, partial["missing"], names.index("QL09"))
        self.assertEqual(start, names.index("QL08")+1)
        self.assertEqual(end, names.index("QL11"))
        mixed = snapshots.select_snapshot(self.context, self.model, local, self.design)
        self.assertEqual(mixed["fields"][0]["value"], 0.1)
        self.assertEqual(mixed["source"], "mixed")
        self.assertEqual(mixed["missing"], [])
        self.assertEqual(len(local["fields"]), 2)

    def test_baseline_uses_vm_route_and_rejects_different_local_k1(self):
        run = dict(session="example", calculation=1, input_version="abc", input_state=self.model.state)
        local = dict(self.design, fields=[f for f in self.design["fields"] if f["element_id"] == "QL09"])
        with patch.object(tracking, "read_observation", return_value=run), patch.object(
                snapshots, "build_model_snapshot", side_effect=AssertionError("unexpected PV read")):
            full = snapshots.capture_baseline(self.context, local, ["QL09", "PRF03"])
            self.assertEqual(len(full["fields"]), len(self.design["fields"]))
            self.assertEqual(full["vm_run"]["calculation"], 1)
            self.assertEqual(len(local["fields"]), 1)
            local["fields"][0] = dict(local["fields"][0], value=-10)
            different = snapshots.capture_baseline(self.context, local, ["QL09", "PRF03"])
            self.assertIn("differ", different["capture_warning"])
            self.assertEqual(len(different["fields"]), 1)

    def test_real_batch_is_opt_in_preserves_local_k1_and_handles_unavailable_batch(self):
        context = load_app_context("emit_measure", machine_id="half", control_backend="real")
        local = snapshots.build_model_snapshot(context, [("QT02", "K1")],
                                               pv_reader=lambda pv: .61234567).as_metadata()
        args = (context, local, ["QT02", "PRF09"], "ALL_DUMP")
        read = Mock(side_effect=lambda pvs, **kw: [-.5812314] * len(pvs))
        with patch("epics.caget", side_effect=AssertionError("unexpected read")), \
             patch("epics.caget_many", side_effect=AssertionError("unexpected batch")):
            off = snapshots.capture_baseline(*args)
            self.assertEqual(off["fields"], local["fields"])
            self.assertNotIn("capture_scope", off)
            full = snapshots.capture_baseline(*args, read_many=read)
            self.assertEqual(full["line"], "ALL_DUMP")
            self.assertEqual(len(full["fields"]), 35)
            self.assertEqual(full["k1_errors"], {})
            self.assertEqual(full["fields"][0], local["fields"][0])
            self.assertEqual(len(local["fields"]), 1)
            read.assert_called_once()
            read.side_effect = RuntimeError("batch unavailable")
            failed = snapshots.capture_baseline(*args, read_many=read)
            self.assertEqual(failed["fields"], local["fields"])
            self.assertIn("batch unavailable", failed["capture_warning"])

    def test_incompatible_snapshot(self):
        for key in ("machine_id", "control_backend", "line", "fingerprint"):
            with self.assertRaises(ValueError):
                snapshots.select_snapshot(self.context, self.model, dict(self.design, **{key:"other"}))
        for item in [dict(value=math.nan), dict(model_unit="A")]:
            with self.assertRaises(ValueError):
                snapshots.select_snapshot(self.context, self.model, dict(self.design,
                    fields=[dict(self.design["fields"][0], **item)]))

    def test_occurrences_and_zero_length_boundaries(self):
        names = ["Q", "M", "Q"]
        with self.assertRaises(ValueError):
            boundary(names, Point("Q"))
        self.assertEqual(boundary(names, Point("Q", "exit"), 2), 3)
        self.assertEqual(boundary(names, Point("Q"), 2), boundary(names, Point("M","exit")))
        a = dict(index=1, distance_m=0., beta=2., alpha=0.)
        self.assertEqual(residuals([a], [dict(a,index=2)]), [])

    def test_rf_edge_and_energy(self):
        backend = self.model.backend
        backend.energy_mev = 2200.
        rf = next(iter(self.model.snapshot["rf"]))
        first = self.model.names[0]
        a = backend._entrance_energy_for_measurement(first, rf)
        b = backend._entrance_energy_for_measurement(first, rf, edge="exit")
        index = self.model.names.index(rf)
        self.assertAlmostEqual(a, self.model._energy_indices(b, index, index+1, {}))

    def test_vm_observation_changes_are_rejected(self):
        runtime = self.model.backend.working_dir/"vm.json"
        directory = tracking.observation_dir(runtime)
        directory.mkdir()
        version = tracking.input_version({})
        run = dict(session="run", calculation=2, input_version=version)
        result = dict(run, input_state={})
        (directory/"result.json").write_text(json.dumps(result))
        with patch.object(tracking, "resolve_machine_runtime",
                          return_value=SimpleNamespace(vm=SimpleNamespace(runtime_json=runtime))):
            for edits in ({"phase":"Calculating"}, {"calculation":3}, {"input_version":"stale"}, {}):
                status = dict(run, phase="Ready", result_version=version)
                status.update(edits)
                (directory/"status.json").write_text(json.dumps(status))
                if edits:
                    with self.assertRaises(ValueError):
                        tracking.read_observation(self.context)
                else:
                    self.assertEqual(result, tracking.read_observation(self.context))

    def test_tracking_does_not_mix_projected_and_corrected(self):
        count = len(self.model.names)+1
        def series(x):
            return dict(s=list(range(count)), x=[x]*count, y=[x]*count)
        curves = {"Tracked Twiss": series(2.), "Tracked Alpha (corrected)": series(.25),
                  "Geometric Emittance": dict(series(1.), unit="mm·mrad"),
                  "Beam Size": dict(series(2.),unit="mm"), "Kinetic Energy":series(114.15)}
        run = dict(session="example", calculation=1, input_version="frozen")
        result = dict(run, input_state=self.model.state, curves=curves)
        def profile(corrected):
            return tracking.tracking_profile(result,self.model,self.selected,"xplane",0,114.15,corrected)
        rows, info = profile(False)
        self.assertEqual(rows[0]["beta"], 4.)
        self.assertIsNone(rows[0]["alpha"])
        self.assertTrue(info["issues"])
        self.selected["vm_run"] = run
        curves["Position-slope covariance"] = series(-.5e-6)
        rows, info = profile(False)
        self.assertEqual(rows[0]["alpha"], .5)
        self.assertFalse(info["issues"])
        rows, info = profile(True)
        self.assertEqual((rows[0]["beta"],rows[0]["alpha"]), (2.,.25))
        self.assertIsNone(rows[0]["rms_mm"])

    @unittest.skipUnless(shutil.which("elegant"), "requires Elegant")
    def test_ql09_entrance_and_exit_local_transport(self):
        for k, beta, alpha in [(-2.753931,14.514,-.04476), (-2.513931,13.471,.46611)]:
            local = dict(self.design, fields=[dict(f, value=k if f["element_id"]=="QL10" else .4677693)
                         for f in self.design["fields"] if f["element_id"] in ("QL09","QL10")])
            self.request["snapshot"] = snapshots.select_snapshot(self.context,self.model,local)
            result,_ = compare(self.model, self.request)
            self.assertNotIn("current",result["curves"])
            rows = result["curves"]["reconstructed"]
            screen = next(r for r in rows if r["element_name"]=="PRF03")
            self.assertAlmostEqual(screen["beta"],beta,places=3)
            self.assertAlmostEqual(screen["alpha"],alpha,places=5)
            q = next(r for r in rows if r["element_name"]=="QL09")
            exit_result,_ = compare(self.model,dict(self.request,edge="exit",beta=q["beta"],alpha=q["alpha"]))
            self.assertAlmostEqual(exit_result["curves"]["reconstructed"][-1]["beta"],rows[-1]["beta"])

    @unittest.skipUnless(shutil.which("elegant"), "requires Elegant")
    def test_full_curves_bmag_and_lattice_only(self):
        baseline,_ = compare(self.model,dict(self.request,mode="Lattice Change",energy=None,beta=None,alpha=None))
        a,b = (baseline["curves"][k] for k in ("design","current"))
        self.assertLess(max(abs(x["beta"]-y["beta"]) for x,y in zip(a,b)),1e-6)
        ref = self.model.names.index("QL09")
        result,_ = compare(self.model,dict(self.request,energy=entrance_energy(self.model),
                                           beta=a[ref]["beta"],alpha=a[ref]["alpha"]))
        self.assertLess(max(d["bmag"] for d in result["differences"]),1e-8)
        result,_ = compare(self.model,dict(self.request,emittance=1e-8))
        values = [d["bmag"] for d in result["differences"]]
        self.assertLess(max(values)-min(values),1e-8)
        self.assertGreater(min(values),0)
        self.assertGreater(result["curves"]["reconstructed"][ref]["rms_mm"],0)
        next(f for f in self.selected["fields"] if f["element_id"]=="QL10")["value"] += .24
        changed,_ = compare(self.model,dict(self.request,mode="Lattice Change"))
        q = self.model.names.index("QL10")
        self.assertEqual(b[q]["beta"],changed["curves"]["current"][q]["beta"])
        self.assertNotEqual(b[q+1]["beta"],changed["curves"]["current"][q+1]["beta"])
