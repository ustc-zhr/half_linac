"""Exercise R0 with the HALF VM profile and in-memory supplies and camera only."""
import contextlib
from dataclasses import replace
import io
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import time
from types import SimpleNamespace
import unittest

import numpy as np

from repo_bootstrap import ensure_repo_import_path
ensure_repo_import_path(__file__)

from half_linac.src.shared.machine_profile import load_app_context, resolve_channel
from half_linac.src.apps.emit_measure.algorithms.multipoint_bax import Config, Domain
from half_linac.src.apps.emit_measure.infobax_ict1 import ICT1WindowSampler
from half_linac.src.apps.emit_measure.measurement_service import MeasurementSnapshot
from half_linac.src.apps.emit_measure.multipoint_machine import FrameworkMultipointMachine
from half_linac.src.apps.emit_measure.multipoint_workflow import ExperimentConfig
from half_linac.src.apps.emit_measure.paired_study.archive import replay
from half_linac.src.apps.emit_measure.paired_study.r0 import VARIABLES, run_r0
from half_linac.src.apps.emit_measure.paired_study.r0_demo import demo_plan
from half_linac.src.apps.emit_measure.paired_study.r0_report import summarize
from half_linac.src.apps.emit_measure.paired_study.pair import run_pair
from half_linac.src.apps.emit_measure.paired_study.pair_report import replay_pair
from half_linac.src.apps.emit_measure.paired_study.r1 import run_arm
from half_linac.src.apps.emit_measure.paired_study.r1_demo import smoke_plan, synthetic_clock
from half_linac.src.apps.emit_measure.paired_study.r1_report import replay_arm
from scripts.check_emit_r0_vm import check_mapping


class VirtualSupplies:
    """Synthetic test signals. No caget, caput, IOC, or real fallback."""
    def __init__(self, image, k1):
        self.image, self.k1 = image, k1
        self.config = SimpleNamespace(variables=[SimpleNamespace(element_id=v) for v in VARIABLES])
        self.current = (0., 0., 0.)
        self.strength = 0.
        self.frames = 0
        xy = np.linspace(-2., 2., 64)
        self.x, self.y = np.meshgrid(xy, xy)

    def initial(self):
        return self.current

    def readback(self):
        return self.current

    def move(self, current, check):
        check()
        self.current = tuple(current)

    def restore(self, current):
        self.current = tuple(current)

    def read(self, key):
        if key not in (self.k1, "test-quad-set", "test-quad-readback"):
            raise AssertionError("Unexpected read")
        return self.strength

    def get(self, key):
        if key != self.image:
            raise AssertionError("Unexpected image channel")
        self.frames += 1
        variance = .04 * (1+self.current[0]) * (1+self.strength**2)
        return (1000*np.exp(-.5*(self.x**2/variance + self.y**2/.08))).ravel()


class InjectedQuad:
    def __init__(self, supplies):
        self.supplies = supplies

    def move(self, k1, check):
        check()
        self.supplies.strength = k1

    def __call__(self, k1):
        self.supplies.strength = k1


class ProfileBench(FrameworkMultipointMachine):
    """Reuse the framework acquisition and recovery code, injecting all motion and PV I/O."""
    def __init__(self, context):
        self.context, self.backend, self.machine_id = context, "vm", "half"
        self.domain = Domain((-1.,)*3, (1.,)*3, (-1., 1.), 50.)
        self.scan_quad = "QT02"
        image = resolve_channel(context, "PRF09", "image")
        k1 = resolve_channel(context, "QT02", "K1")
        self.measurement = MeasurementSnapshot(image, (64, 64), (-2., 2., -2., 2.),
                                               3, 0., 0., screen="PRF09")
        self.device = VirtualSupplies(image, k1)
        self.quad_pvs = dict(K1=k1, current_set="test-quad-set", current_readback="test-quad-readback")
        self.tolerance = .001
        self.fingerprint = "in-memory-only"
        self.operating_conditions_required = False
        self.exposure_pv = self.operating_conditions = self.frame_progress = None
        self.model_checks = {}
        self.samplers = {}
        settings = {}
        for name, element in (("ict1", "ICT01"), ("ict2", "ICT02")):
            settings[name] = dict(element_id=element, channel="charge", unit="nC", scale=1.,
                                  pv=resolve_channel(context, element, "charge"),
                                  sample_count=3, sample_interval_s=0., trim_fraction=.1,
                                  minimum_samples=3, minimum_valid_fraction=.8, stale_timeout_s=2.)
            sampler = ICT1WindowSampler(dict(settings[name], allow_zero=True))
            sampler.pv = SimpleNamespace(get_with_metadata=self.charge)
            self.samplers[name] = sampler
        self.config = ExperimentConfig(numerical=Config(query_budget=90, virtual_scan_points=21),
                                       charge_settings_json=json.dumps(settings))

    @property
    def calls(self):
        return self.device.frames // 3

    @staticmethod
    def charge(**kwargs):
        time.sleep(.001)  # ensure distinct source updates even on coarse clocks
        return dict(value=.420, timestamp=time.time(), severity=0, status=0)

    def prepare(self, initial, directory):
        self.initial = initial
        self.quad = InjectedQuad(self.device)


class VmIntegrationTests(unittest.TestCase):
    def setUp(self):
        self.context = load_app_context("emit_measure", machine_id="half", control_backend="vm")

    def test_preflight_reports_actual_mapping_only(self):
        report = check_mapping(self.context)
        self.assertTrue({"ICT01.charge", "ICT02.charge", "QT02.K1", "PRF09.image"} <= set(report["mapped"]))
        self.assertEqual(len(report["mapped"]) + len(report["missing"]), 12)
        self.assertEqual(report["mapping_complete"], not report["missing"])

    def test_paired_framework_rechecks_initial_state_under_each_lease(self):
        plan = smoke_plan()
        # One tick per window. With 25 available, the 14-tick E admission
        # reserve allows 12 queries and the 21-tick C reserve allows one scan.
        plan = replace(plan, budget=replace(plan.budget, search_ns=25))
        machine = ProfileBench(self.context)
        machine.domain = plan.domain
        initial = machine.snapshot()
        with TemporaryDirectory() as temp:
            root = Path(temp) / "pair"
            with contextlib.redirect_stdout(io.StringIO()):
                report = run_pair(machine, plan, root, order="CE", stop_at_ns=500,
                                  clock=lambda: machine.calls, drift_limit_pct=5.)
            self.assertTrue(report["complete"], report["reason"])
            self.assertEqual(report["clock"], "injected")
            self.assertEqual(machine.snapshot(), initial)
            self.assertEqual(report, replay_pair(root))
            for name, expected in (("C", 21), ("E", 12)):
                result = report["arms"][name]["result"]
                self.assertEqual(result["restoration"], "verified")
                self.assertEqual(result["timing"]["model_windows"], expected)

    def test_r1_arms_use_the_framework_fit_and_restore_with_synthetic_io(self):
        plan = smoke_plan()
        for method in ("C", "E"):
            with self.subTest(method=method), TemporaryDirectory() as temp:
                machine = ProfileBench(self.context)
                machine.domain = plan.domain
                original = machine.snapshot()
                root = Path(temp) / method
                with contextlib.redirect_stdout(io.StringIO()):
                    result = run_arm(machine, plan, method, root, stop_at_ns=650,
                                     clock=synthetic_clock(machine, plan, method))
                self.assertEqual(result["status"], "completed", result)
                self.assertEqual(result["restoration"], "verified")
                self.assertEqual(machine.snapshot(), original)
                self.assertEqual(result["timing"]["model_windows"], 168 if method == "C" else 12)
                self.assertEqual(replay_arm(root), result)
                self.assertEqual(result["metrics"]["H"], 1.)

    def test_r0_acquires_and_fits_all_frames_without_an_ioc(self):
        machine = ProfileBench(self.context)
        original = machine.snapshot()
        with TemporaryDirectory() as temp:
            root = Path(temp)/"run"
            with contextlib.redirect_stdout(io.StringIO()):
                outcome = run_r0(machine, demo_plan(), root)
            self.assertEqual(outcome["status"], "completed", outcome)
            self.assertEqual(outcome["restoration"], "verified")
            self.assertEqual(machine.snapshot(), original)
            self.assertEqual(machine.device.frames, 621)
            results = summarize(root)
            self.assertEqual((results["timing_windows"], len(results["scans"])), (60, 7))
            self.assertEqual(results["all_windows"]["hits"], 207)
            offsets = results["all_windows"]["absolute_delta_s"]
            self.assertEqual(offsets["ict1_image_received_at"]["n"], 621)
            self.assertEqual(offsets["ict2_image_source_timestamp"]["n"], 0)
            self.assertIsNone(results["all_windows"]["match_fraction"])
            self.assertTrue(all(s["passed"] for s in results["scans"]))
            self.assertEqual(replay(root)[0]["data"]["config"]["contract"]["fingerprint"],
                             "in-memory-only")
