"""Synthetic archive fixtures only. No control system, GUI, or machine data."""
from dataclasses import asdict
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from repo_bootstrap import ensure_repo_import_path
ensure_repo_import_path(__file__)

from half_linac.src.apps.emit_measure.paired_study.archive import Journal, artifact, replay
from half_linac.src.apps.emit_measure.paired_study.evaluate import (
    ScanSpec, score_scan, score_window, window_record,
)
from half_linac.src.apps.emit_measure.paired_study.legacy import audit_legacy, load_legacy
from half_linac.src.apps.emit_measure.paired_study.measurement import capture


GRID = tuple(i / 10 - 1 for i in range(21))
SPEC = ScanSpec((400., 390.), GRID, 50., tuple((1., k) for k in GRID))


def point(k, i=0):
    # Positive-definite moments and three distinct frame widths.
    frames = [dict(sigx=(1 + k*k)**.5 * scale, quality={"x": {"usable": True}})
              for scale in (.97, 1., 1.03)]
    sample = dict(status="valid", value=.400)
    charges = {key: dict(completed=True, samples=[dict(sample) for _ in frames])
               for key in ("ict1", "ict2")}
    return dict(metadata=dict(k1=k, frames=frames), charge_windows=charges)


def windows():
    return [window_record(str(i), "baseline", [1.], k, point(k),
                          scan_id="b", position=i) for i, k in enumerate(GRID)]


class StudyTests(unittest.TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)

    def test_scan_and_window_are_distinct(self):
        rows = windows()
        self.assertTrue(score_window(rows[0], SPEC)["passed"])
        for w in rows[:2]:
            for s in w["charge_windows"]["ict1"]["samples"]:
                s["value"] = 0.
        for w in rows[-2:]:
            for s in w["charge_windows"]["ict1"]["samples"]:
                s["value"] = 1.
        result = score_scan(rows, SPEC)
        self.assertTrue(result["passed"])
        self.assertEqual(result["hits"], 19)
        m = result["monitors"]["ict1"]
        self.assertEqual(m["kept_indices"], list(range(6, 57)))
        self.assertEqual(m["value_pc"], 400)
        self.assertGreater(result["fits"]["per_frame"]["emit_mm_mrad"],
                           result["fits"]["mean_width"]["emit_mm_mrad"])

    def test_missing_nan_and_bad_images(self):
        rows = windows()
        w = rows[0]
        self.assertIn("frame_id_unknown", score_window(w, SPEC)["flags"])
        for f in w["frames"]:
            f.update(frame_id=1, source_timestamp=5)
        score = score_window(w, SPEC)
        self.assertIn("frame_repeated", score["flags"])
        self.assertFalse(score["image_valid"])
        self.assertTrue(score["passed"])
        self.assertFalse(score_scan(rows, SPEC)["fit_valid"])
        w["charge_windows"]["ict1"]["samples"][0]["value"] = float("nan")
        self.assertIsNone(score_window(w, SPEC)["passed"])
        del rows[1]["charge_windows"]["ict2"]
        self.assertFalse(score_scan(rows, SPEC)["charge_pass"])

    def test_order_and_source_membership(self):
        rows = windows()
        for invalid in (rows[1:], rows[::-1], rows[:20]+[rows[0]],
                        [dict(rows[0], scan_id="other")] + rows[1:]):
            with self.assertRaises(ValueError):
                score_scan(invalid, SPEC)
        with self.assertRaises(ValueError):
            window_record("wrong", "active", [1.], 1., point(0.))
        with self.assertRaises(ValueError):
            ScanSpec((400, 390), GRID, 50, ((1, 1),)*21)

    def test_same_acquisition_and_both_legacy_formats(self):
        class Fake:
            def acquire(self, current, k, uid, check, directory):
                return point(k)

            def snapshot(self):
                return dict(current_a=[1.])

        req = dict(window_id="0", phase="baseline", position=0, current_a=[1.],
                   k1=GRID[0], scan_id="b")
        captured = capture(Fake(), req, lambda: None, self.root)
        self.assertEqual(score_window(captured, SPEC), score_window(windows()[0], SPEC))
        mp = self.root / "multipoint_experiment.json"
        cbo = self.root / "optimization.json"
        m = [point(k) for k in GRID]
        limits = [dict(minimum_nc=v/1000, element_id=k)
                  for k, v in zip(("ICT01", "ICT02"), SPEC.limits_pc)]
        mp.write_text(json.dumps(dict(
            core=dict(config=dict(ict1=limits[0], ict2=limits[1], initial_queries=10)),
            domain=dict(energy_mev=50), baseline_fit=1.,
            records=[dict(phase="baseline", scan_index=i, current_a=[1.], k1=k,
                          measurement_id=str(i), measurement=m[i]) for i, k in enumerate(GRID)])))
        channel = dict(unit="nC", samples=[dict(status="valid", value=.4)] * 63)
        record = dict(stage="Baseline", index=1, valid=True, values=dict(x=1.), point=[1.],
                      charge_summary=channel, additional_charge_summaries={"ICT02": channel},
                      result=dict(point_results=[p["metadata"] for p in m]))
        doc = dict(config=dict(plane="x", charge_constraint=limits[0],
                               additional_charge_constraints=[limits[1]]),
                   measurement=dict(energy_mev=50),
                   optimizer=dict(name="cbo", initial_samples=7), records=[record])
        cbo.write_text(json.dumps(doc))
        for path in (mp, cbo):
            self.assertEqual(audit_legacy(path)["flags"]["frame_id_unknown"], 21)
            self.assertEqual(audit_legacy(path)["scans"][0]["fit_source"], "archive_only")
            self.assertIsNone(audit_legacy(path)["stages"]["search"]["fraction"])
            self.assertEqual([score_window(w, SPEC) for w in load_legacy(path)[1]],
                             [score_window(w, SPEC) for w in windows()])
        doc["records"].append(dict(record, index=2))
        cbo.write_text(json.dumps(doc))
        self.assertEqual(len(audit_legacy(cbo)["scans"]), 2)
        channel["samples"].pop()
        cbo.write_text(json.dumps(doc))
        with self.assertRaises(ValueError):
            audit_legacy(cbo)

    def test_journal_guards_and_corruption(self):
        run = self.root / "one"
        j = Journal(run, asdict(SPEC))
        with self.assertRaises(FileExistsError):
            Journal(run, {})
        with self.assertRaisesRegex(ValueError, "Unsealed"):
            replay(run)
        image = run / "image"
        image.write_bytes(b"example")
        j.record("request", window_id="w")
        j.record("window", window_id="w", artifacts=[artifact(run, image)])
        j.seal(dict(status="completed"))
        self.assertEqual([e["seq"] for e in replay(run)], list(range(4)))
        image.write_bytes(b"changed")
        with self.assertRaisesRegex(ValueError, "artifact"):
            replay(run)
        j.path.write_bytes(j.path.read_bytes()[:-1])
        with self.assertRaisesRegex(ValueError, "checksum"):
            replay(run)

    def test_duplicate_requests_fail_even_with_matching_checksum(self):
        j = Journal(self.root / "two", {})
        for _ in range(2):
            j.record("request", window_id="abc")
            j.record("failure", window_id="abc")
        j.seal(dict(status="failed"))
        with self.assertRaisesRegex(ValueError, "Duplicate"):
            replay(j.root)
