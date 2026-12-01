"""Offline tests of the decision-loss boundary, subprocess lifecycle and replay."""
import gzip
import hashlib
import json
import os
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
from time import monotonic, sleep
import unittest
from unittest.mock import patch

import numpy as np

from repo_bootstrap import ensure_repo_import_path
ensure_repo_import_path(__file__)

from half_linac.src.apps.emit_measure import infobax_decision_loss as shadow
from half_linac.src.apps.emit_measure.infobax_machine import FakeInfoBAXMachine
from half_linac.src.apps.emit_measure.infobax_workflow import InfoBAXWorkflow, WorkflowConfig
from half_linac.src.optimization.infobax import InfoBAXConfig
from scripts import run_emit_decision_loss_shadow as worker


FAKE_WORKER = """
import hashlib
import json
from pathlib import Path
import subprocess
import sys
import time

profile, request, output = map(Path, sys.argv[2:])
request = json.loads(request.read_text())
observations = request["observations"]
assert len({r["query_index"] for r in observations}) == len(observations)
budget = len(observations)
mode = json.loads(profile.read_text())["calibration"].get("test_mode")
if mode == "failure" and budget == 28:
    raise RuntimeError("synthetic numerical failure")
if mode == "hang" and budget == 28:
    child = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(60)"])
    output.with_name("child.pid").write_text(str(child.pid))
    time.sleep(60)
digest = hashlib.sha256(json.dumps(request, sort_keys=True, separators=(",", ":")).encode()).hexdigest()
status = {29: "pv_fallback", 30: "source_refusal"}.get(budget, "recorded")
output.write_text(json.dumps({"status": status, "request_sha256": digest}))
"""


@unittest.skipUnless(sys.platform == "linux", "Process-group checks require Linux")
class ShadowTests(unittest.TestCase):
    def setUp(self):
        temp = TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.directory = Path(temp.name)
        self.fake = self.directory / "fake.py"
        self.fake.write_text(FAKE_WORKER)
        self.contract = dict(quad="QL13", screen="PRF04", energy_mev=225, measurement={"samples": 4})
        k1 = np.linspace(-1., 1., 15).tolist()
        self.profile = dict(schema=shadow.PROFILE_SCHEMA, research_commit=shadow.RESEARCH_COMMIT,
                            research_checkout=str(self.directory), machine="half", backend="fake", plane="x",
                            variable="SS01", current_bounds_a=[0, 6], k1=k1,
                            projections=[[1., k] for k in k1], noise_std_mm2=[.01] * 15,
                            prior_location=[0., 0., 0.], master_seed=1234,
                            calibration={"kind": "offline"}, measurement_contract=self.contract)
        self.profile_file = self.directory / "calibration.json"
        self.config = WorkflowConfig(0, 6, k1, self.profile["projections"], 225., active_queries=11,
                                     current_candidate_count=7, settings_json=json.dumps({
                                         "measurement_contract": self.contract, "variable": "SS01"}))

    def workflow(self, name):
        return InfoBAXWorkflow(self.config, FakeInfoBAXMachine(self.config, initial_current=3.),
                               self.directory / name, automatic_measurements=True,
                               numerical_config=InfoBAXConfig(outer_fantasies=4, inner_samples=32, batch_count=2,
                                                             direct_prior_samples=64, summary_samples=64))

    def supervisor(self, workflow, *, resume=False, timeout=5):
        if not resume:
            shadow.write_json(self.profile_file, self.profile)
        job = shadow.DecisionLossShadow(workflow.path, profile_path=self.profile_file, machine="half",
                                        backend="fake", worker=self.fake, resume=resume, timeout=timeout)
        self.addCleanup(job.stop)
        return job

    def wait_for(self, job, predicate, *, host_finished=False):
        deadline = monotonic() + 10
        while not predicate() and monotonic() < deadline:
            job.tick(host_finished=host_finished)
            sleep(.01)
        self.assertTrue(predicate(), job.message)

    def test_same_controls_and_full_history_with_or_without_shadow(self):
        baseline = self.workflow("baseline")
        with_shadow = self.workflow("shadow")
        self.assertEqual(baseline.run()["status"], "completed")
        supervisor = self.supervisor(with_shadow)
        initial = with_shadow.machine.snapshot()
        save = with_shadow.save

        def save_and_poll():
            save()
            supervisor.tick()

        with patch.object(with_shadow, "save", side_effect=save_and_poll):
            result = with_shadow.run()
        self.wait_for(supervisor, lambda: supervisor.done, host_finished=True)
        self.assertFalse((baseline.run_dir / shadow.SHADOW_DIRECTORY).exists())
        self.assertEqual(result["status"], "completed")
        self.assertEqual(with_shadow.machine.moves, baseline.machine.moves)
        self.assertEqual(with_shadow.machine.snapshot(), initial)
        self.assertEqual(result["core"], baseline.payload()["core"])
        self.assertEqual(result["recommendation"], baseline.payload()["recommendation"])
        self.assertEqual(result["restoration_status"], "succeeded")
        for budget in shadow.BUDGETS:
            record = shadow.read_json(supervisor.directory / f"B{budget}.json")
            self.assertEqual(record["request"]["observations"], result["core"]["observations"][:budget])
            self.assertEqual(record["status"], {29: "pv_fallback", 30: "source_refusal"}.get(budget, "recorded"))

    def test_pause_reuses_result_and_retries_interrupted_step(self):
        workflow = self.workflow("resume")
        workflow.run()
        first = self.supervisor(workflow)
        self.wait_for(first, lambda: (first.directory / "B28.json").exists() and first.process is not None)
        path = first.directory / "B28.json"
        b28 = path.read_bytes(), path.stat().st_mtime_ns
        first.stop("paused", "Paused")
        self.assertFalse((first.directory / "B29.json").exists())
        self.profile_file.unlink()
        second = self.supervisor(workflow, resume=True)
        self.wait_for(second, lambda: second.done, host_finished=True)
        self.assertEqual((path.read_bytes(), path.stat().st_mtime_ns), b28)
        self.assertTrue((first.directory / "B32.json").is_file())

    def test_incompatible_profile_and_duplicate_observation(self):
        for issue in ("optics", "duplicate"):
            with self.subTest(issue=issue):
                workflow = self.workflow(issue)
                state = workflow.run()
                if issue == "optics":
                    state["config"]["projections"] = [[2., 0.], *state["config"]["projections"][1:]]
                else:
                    state["core"]["observations"][1] = state["core"]["observations"][0]
                shadow.write_json(workflow.path, state)
                supervisor = self.supervisor(workflow)
                supervisor.tick()
                self.assertTrue(supervisor.done)
                self.assertEqual(shadow.read_json(supervisor.directory / "status.json")["status"], "rejected")
                self.assertFalse((supervisor.directory / "B28.json").exists())

    def test_changed_history_blocks_resume(self):
        workflow = self.workflow("mismatch")
        state = workflow.run()
        supervisor = self.supervisor(workflow)
        self.wait_for(supervisor, lambda: (supervisor.directory / "B28.json").exists())
        supervisor.stop()
        state["core"]["observations"][0]["variance_mm2"] *= 1.1
        shadow.write_json(workflow.path, state)
        resumed = self.supervisor(workflow, resume=True)
        resumed.tick()
        self.assertTrue(resumed.done)
        self.assertIn("different decision-loss history", resumed.message)

    def test_timeout_kills_descendants_and_writes_no_suggestion(self):
        self.profile["calibration"]["test_mode"] = "hang"
        workflow = self.workflow("timeout")
        workflow.run()
        supervisor = self.supervisor(workflow, timeout=1)
        supervisor.tick()
        child_pid = Path(supervisor.scratch.name) / "child.pid"
        self.wait_for(supervisor, child_pid.exists)
        child_stat = Path(f"/proc/{child_pid.read_text()}/stat")
        self.wait_for(supervisor, lambda: (supervisor.directory / "B28.json").is_file())
        record = shadow.read_json(supervisor.directory / "B28.json")
        self.assertEqual(record["status"], "timeout")
        self.assertIsNone(record["result"])
        if child_stat.exists():
            self.assertIn(child_stat.read_text().rsplit(")", 1)[1].split()[0], {"Z", "X"})

    def test_worker_failure_does_not_issue_a_suggestion(self):
        self.profile["calibration"]["test_mode"] = "failure"
        workflow = self.workflow("failure")
        workflow.run()
        supervisor = self.supervisor(workflow)
        self.wait_for(supervisor, lambda: supervisor.done, host_finished=True)
        record = shadow.read_json(supervisor.directory / "B28.json")
        self.assertEqual(record["status"], "worker_error")
        self.assertIsNone(record["result"])
        self.assertTrue((supervisor.directory / "B32.json").is_file())


@unittest.skipUnless(os.getenv("HALF_DECISION_LOSS_RESEARCH"),
                     "Set HALF_DECISION_LOSS_RESEARCH to run the frozen real-optics replay")
class FrozenReplayTests(unittest.TestCase):
    def test_independent_scan_calibration(self):
        checkout = Path(os.environ["HALF_DECISION_LOSS_RESEARCH"])
        optics = shadow.read_json(checkout / "research/physics_informed_bax/experiments/p119_half_optics/optics.json")
        spec = dict(source_id="offline calibration fixture", current_a=.42, plane="x", variable="SS01",
                    current_bounds_a=[0, 1], master_seed=1234, k1=optics["k1"], projections=optics["projections"],
                    measurement_contract=dict(quad="QL13", screen="PRF04", energy_mev=225,
                                              measurement={"samples": 4}))
        r11, r12 = np.asarray(spec["projections"]).T
        variance = .08 * r11**2 - .03 * r11 * r12 + .06 * r12**2
        frames = [[k, np.sqrt(y * (1 + delta)), .4] for k, y in zip(spec["k1"], variance, strict=True)
                  for delta in (-.0035, -.001, .001, .0035)]
        with TemporaryDirectory() as directory:
            manifest, scan = Path(directory) / "manifest.json", Path(directory) / "scanResults.txt"
            shadow.write_json(manifest, spec)
            np.savetxt(scan, frames)
            profile = worker.calibrate(checkout, manifest, scan)
            self.assertEqual(profile["calibration"]["scan_sha256"], hashlib.sha256(scan.read_bytes()).hexdigest())
            self.assertEqual(profile["backend"], "real")
            self.assertEqual(len(profile["noise_std_mm2"]), 15)
            np.savetxt(scan, frames[:-1])
            with self.assertRaisesRegex(ValueError, "exactly four"):
                worker.calibrate(checkout, manifest, scan)

    def test_half_lattice_b28_and_b32(self):
        module = worker.import_research(os.environ["HALF_DECISION_LOSS_RESEARCH"])
        from p114_decision_boundary import bank_seeds
        from p118_adaptive_trial import case_data
        from run_p117_streaming_controls import settings

        root = module / "experiments" / "p119_offline_stress" / "generation"
        filename = "case-024.json.gz"
        raw = (root / filename).read_bytes()
        self.assertEqual(hashlib.sha256(raw).hexdigest(), shadow.read_json(root / "metadata.json")["result_sha256"][filename])
        record = json.loads(gzip.decompress(raw))
        _, parent, numeric, sampler = settings(module / "configs" / "P117_streaming_controls_config.json")
        optics = shadow.read_json(module / "experiments" / "p119_half_optics" / "optics.json")
        g, model, archive, meta = case_data(record["task"], parent, optics)
        rows = record["paths"]["full"]["path"]["rows"]
        loss = {row["budget"]: row for row in rows if row["policy"] == "decision_loss"}
        pv_b28 = next(row["query"] for row in rows if row["budget"] == 28 and row["policy"] == "pv")
        for budget in (28, 32):
            with self.subTest(budget=budget):
                history = list(meta["initial"]) + [loss[b]["query"] for b in range(28, budget)]
                observations = [dict(query_index=q, variance_mm2=archive.reveal(history[:i], q))
                                for i, q in enumerate(history)]
                result = worker.numerical_result(g, model, observations, meta["identity"],
                                                 bank_seeds(record["task"]["world"], budget, parent), sampler, numeric)
                self.assertEqual(result["source"]["history_digest"], loss[budget]["history_digest"])
                self.assertEqual(result["source"]["chosen_draws"], loss[budget]["retained_draws"])
                if budget == 28:
                    self.assertEqual(result["decision"], dict(branch=loss[budget]["branch"],
                                     decision_loss_query=loss[budget]["query"], predictive_variance_query=pv_b28))
                else:
                    self.assertEqual(result["decision"], dict(branch="expected_relative_loss",
                                                              candidate_index=loss[budget]["recommendation"]))
