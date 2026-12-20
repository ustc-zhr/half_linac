"""Offline R0 end-to-end and fault injection tests."""
from dataclasses import replace
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from repo_bootstrap import ensure_repo_import_path
ensure_repo_import_path(__file__)

from half_linac.src.apps.emit_measure.paired_study.archive import Journal, replay
from half_linac.src.apps.emit_measure.paired_study.measurement import capture
from half_linac.src.apps.emit_measure.paired_study.r0 import run_r0
from half_linac.src.apps.emit_measure.paired_study.r0_demo import DemoMachine, demo_plan
from half_linac.src.apps.emit_measure.paired_study.r0_report import save_report, save_preview, summarize


class R0Tests(unittest.TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.path = Path(tmp.name) / "run"
        self.plan = demo_plan()
        self.machine = DemoMachine()
        self.start = self.machine.snapshot()

    def test_repeated_frame_then_complete_replay(self):
        class RetryOnce(DemoMachine):
            def acquire(self, *args):
                raw = super().acquire(*args)
                if self.calls == 1:
                    frames = raw["metadata"]["frames"]
                    frames[1]["frame_id"] = frames[0]["frame_id"]
                if self.calls == 2:
                    for s in raw["charge_windows"]["ict2"]["samples"]:
                        s["value"] = .001  # low but valid, must not trigger retry
                return raw

        machine = RetryOnce()
        result = run_r0(machine, replace(self.plan, retries=1), self.path)
        self.assertEqual(result["status"], "completed", result)
        self.assertEqual(machine.snapshot(), self.start)
        self.assertEqual(machine.restores, 1)
        summary = save_report(self.path)
        self.assertEqual(json.loads((self.path / "summary.json").read_bytes()), summarize(self.path))
        self.assertEqual((summary["attempts"], summary["accepted"]), (208, 207))
        self.assertEqual(summary["failures"][0]["window_id"], "w000-1")
        self.assertEqual(summary["timing_windows"], 60)
        self.assertEqual([v["windows"] for v in summary["by_timing_index"].values()], [20]*3)
        self.assertEqual([v["setting"] for v in summary["scans"]], list("OPQOQPO"))
        self.assertEqual(summary["all_windows"]["event_matches"], 621)
        self.assertEqual(summary["all_windows"]["hits"], 206)
        self.assertEqual(len(list((self.path / "frames").glob("*.npz"))), 624)
        self.assertEqual(summary["by_setting"]["O"]["n"], 3)
        self.assertTrue(all(s["passed"] and s["fit_delta_mm_mrad"] > 0 for s in summary["scans"]))
        save_preview(self.path, machine.shape)
        self.assertTrue((self.path / "preview.png").is_file())
        next((self.path / "frames").glob("*.npz")).write_bytes(b"corrupt")
        with self.assertRaisesRegex(ValueError, "artifact"):
            summarize(self.path)

    def test_schedule_and_validation(self):
        sequence = list(self.plan.schedule())
        self.assertEqual([s["position"] for s in sequence[:60]], ([0]*5+[10]*5+[20]*5)*4)
        for j in range(7):
            self.assertEqual([s["position"] for s in sequence[60+j*21:81+j*21]], list(range(21)))
        for invalid in (dict(retries=-1), dict(timeout_s=float("inf")), dict(timing_indices=(0, 2, 2)),
                        dict(bounds_a=((0, 1),)*3), dict(scan=replace(self.plan.scan, projections=()))):
            with self.assertRaises(ValueError):
                replace(self.plan, **invalid)

    def test_live_backend_blocked_before_snapshot(self):
        self.machine.backend = "real"
        with patch.object(self.machine, "snapshot") as snapshot, self.assertRaises(ValueError):
            run_r0(self.machine, self.plan, self.path)
        snapshot.assert_not_called()
        self.assertFalse(self.path.exists())

    def test_initial_drift_prevents_any_motion(self):
        self.machine.state["current_readback_a"][1] = 2.
        result = run_r0(self.machine, self.plan, self.path)
        self.assertEqual(result["status"], "failed")
        self.assertEqual(self.machine.calls + self.machine.restores, 0)
        self.assertEqual(summarize(self.path)["attempts"], 0)

    def test_cancel_mid_acquisition(self):
        result = run_r0(self.machine, self.plan, self.path, cancelled=lambda: self.machine.calls >= 2)
        self.assertEqual(result["status"], "cancelled")
        self.assertEqual(self.machine.restores, 1)
        self.assertEqual(self.machine.snapshot(), self.start)
        summary = summarize(self.path)
        self.assertEqual((summary["accepted"], summary["attempts"]), (1, 2))
        self.assertIsNone(summary["by_setting"]["O"]["drift_percent"])

    def test_timeout_cannot_block_restore(self):
        result = run_r0(self.machine, self.plan, self.path,
                        clock=lambda: self.machine.calls * 1000.)
        self.assertEqual(result["status"], "timeout")
        self.assertEqual(result["restoration"], "verified")
        self.assertEqual(self.machine.snapshot(), self.start)

    def test_drift_is_fatal_even_with_retry_budget(self):
        class Drift(DemoMachine):
            def acquire(self, *args):
                data = super().acquire(*args)
                self.state["scan_k1"] += .1
                return data

        machine = Drift()
        result = run_r0(machine, replace(self.plan, retries=2), self.path)
        self.assertIn("readback mismatch", result["error"])
        self.assertEqual(machine.calls, 1)
        self.assertEqual(result["restoration"], "verified")
        self.assertTrue(replay(self.path)[-2]["data"]["partial"]["frames"])

    def test_restore_failure_retains_original_error(self):
        class Unrestored(DemoMachine):
            def acquire(self, *args):
                raise RuntimeError("camera unavailable")

            def restore(self, initial):
                raise RuntimeError("restore fault")

        result = run_r0(Unrestored(), self.plan, self.path)
        self.assertEqual(result["status"], "restore_failed")
        self.assertIn("camera", result["error"])
        self.assertIn("restore fault", result["restore_error"])

    def test_a_failed_write_never_suppresses_restore(self):
        original = Journal.record

        def fault(journal, kind, **data):
            if kind in ("window", "finish"):
                raise OSError("disk full")
            original(journal, kind, **data)

        with patch.object(Journal, "record", fault), self.assertRaises(OSError):
            run_r0(self.machine, self.plan, self.path)
        self.assertEqual(self.machine.restores, 1)
        self.assertEqual(self.machine.snapshot(), self.start)
        with self.assertRaisesRegex(ValueError, "Unsealed"):
            replay(self.path)

    def test_invalid_reading_preserved_and_no_false_acceptance(self):
        class Invalid(DemoMachine):
            def acquire(self, *args):
                raw = super().acquire(*args)
                raw["charge_windows"]["ict2"]["samples"][0]["value"] = float("nan")
                return raw

        result = run_r0(Invalid(), self.plan, self.path)
        self.assertEqual(result["status"], "failed")
        self.assertEqual(summarize(self.path)["accepted"], 0)
        bad = replay(self.path)[-2]["data"]["partial"]["charge_windows"]["ict2"]
        self.assertEqual(bad["samples"][0]["value"], "nan")

    def test_wrapped_cancellation_does_not_become_a_retry(self):
        class Wrapped(DemoMachine):
            def acquire(self, *args):
                try:
                    return super().acquire(*args)
                except Exception as exc:
                    raise RuntimeError("adapter wrapped stop") from exc

        machine = Wrapped()
        result = run_r0(machine, replace(self.plan, retries=2), self.path,
                        cancelled=lambda: machine.calls == 1)
        self.assertEqual(result["status"], "cancelled")
        self.assertEqual(result["restoration"], "verified")
        self.assertEqual(len(summarize(self.path)["failures"]), 1)

    def test_vm_receipts_are_distinct_from_source_clocks(self):
        class FakeVM(DemoMachine):
            backend = "vm"

            def acquire(self, *args, on_image_received):
                data = super().acquire(*args)
                for _ in range(3):
                    on_image_received()
                return data

        machine = FakeVM()
        self.path.mkdir()
        machine.prepare(self.start, self.path)
        request = dict(next(self.plan.schedule()), window_id="vm-test")
        row = capture(machine, request, lambda: None, self.path)
        self.assertTrue(all(f["received_monotonic_ns"] > 0 for f in row["frames"]))
        self.assertEqual(row["frames"][0]["source_timestamp"], 3.01)
        self.assertGreaterEqual(row["frames"][0]["received_at"], row["acquisition_interval_s"][0])

    def test_unavailable_source_ids_stay_unknown(self):
        class Untagged(DemoMachine):
            def acquire(self, *args):
                raw = super().acquire(*args)
                for f in raw["metadata"]["frames"]:
                    for key in ("event_id", "frame_id", "source_timestamp"):
                        del f[key]
                return raw

        machine = Untagged()
        run_r0(machine, self.plan, self.path, cancelled=lambda: machine.calls >= 2)
        stats = summarize(self.path)["all_windows"]
        self.assertEqual(stats["frame_ids"], 0)
        self.assertIsNone(stats["match_fraction"])
        self.assertEqual(stats["absolute_delta_s"]["ict1_image_source_timestamp"]["n"], 0)
