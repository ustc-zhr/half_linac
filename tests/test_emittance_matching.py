"""Offline matching regression tests; no EPICS calls or persistent model outputs."""
from copy import deepcopy
from dataclasses import asdict, replace
import json
import math
from pathlib import Path
import tempfile
import unittest

import numpy as np
from repo_bootstrap import ensure_repo_import_path
ensure_repo_import_path(__file__)
from half_linac.src.apps.emit_measure.matching import (
    Point, Twiss, TwissTarget, MeasurementBaseline, MatchingRequest, MagnetLimit, Cancelled,
    solve_matching, compare_measurement, save_result, save_failure, load_result, export_csv,
    propagate, mismatch, IterationReference,
)
from half_linac.src.apps.emit_measure.matching_import import import_measurement


class AnalyticModel:
    """Four independent optical knobs for solver/control-flow tests."""
    fingerprint = "test-model"
    snapshot = {"fingerprint": fingerprint}
    names = ["Q1", "Q2", "Q3", "Q4", "END"]

    def __init__(self):
        self.transports = 0
        self.inputs = []
        self.changed = False
        self.rank_deficient = False

    def position(self, point):
        return self.names.index(point.element) + (point.edge == "exit")

    def required_quads(self, points):
        indexes = [self.position(p) for p in points]
        return [q for q in self.names[min(indexes):max(indexes)] if q.startswith("Q")]

    def assert_unchanged(self, fingerprint):
        if self.changed or fingerprint != self.fingerprint: raise ValueError("Model changed")

    def transport(self, measurement, target):
        self.transports += 1
        return deepcopy(measurement.planes), measurement.energy_mev

    @staticmethod
    def row(beta, alpha, emittance=1e-6):
        return {"s_m": 0.0, "beta": beta, "alpha": alpha, "emittance": emittance,
                "sigma_m": math.sqrt(beta * emittance)}

    def design(self, start, target):
        return {p: [self.row(2, 0)] for p in ("x", "y")}

    def profile(self, start, target, initial, energy, overrides):
        self.inputs.append(deepcopy(initial))
        values = [overrides[q]["K1"] for q in self.required_quads([start, target])]
        if self.rank_deficient: values[3] = 0
        return {p: [self.row(2 * math.exp(values[i] + 0.2), values[i+1] + 0.15)]
                for p, i in (("x", 0), ("y", 2))}


def fixture():
    model = AnalyticModel()
    baseline = MeasurementBaseline(Point("Q1"), 100, {p: Twiss(2, 0, 1e-6) for p in ("x", "y")},
                                   "half", "vm", "TEST", {q: {"K1": 0.0} for q in model.names[:4]},
                                   same_state_declared=True)
    request = MatchingRequest(baseline, Point("END", "exit"),
                              {q: MagnetLimit(-2, 2, 1) for q in model.names[:4]})
    return model, request


class MatchingTests(unittest.TestCase):
    def test_fraction_recomputes_optics_limits_and_export(self):
        model, request = fixture()
        request.measurement.overrides["Q1"]["K1"] = .2
        full = solve_matching(model, request)
        for fraction in (.25, .5):
            part = solve_matching(model, replace(request, step_fraction=fraction))
            self.assertEqual(part.status, "model_improved")
            self.assertEqual(part.diagnostics["evaluations"], full.diagnostics["evaluations"])
            for q, values in part.magnets.items():
                self.assertAlmostEqual(values["change"], fraction * full.magnets[q]["change"])
                self.assertEqual(part.diagnostics["full_solution_k1"][q], full.magnets[q]["suggested"])
            expected = 2 * math.exp(part.magnets["Q1"]["suggested"] + .2)
            self.assertAlmostEqual(part.candidate["x"][0]["beta"], expected)
            alpha = part.magnets["Q2"]["suggested"] + .15
            self.assertAlmostEqual(part.diagnostics["after_bmag"]["x"],
                                   mismatch(TwissTarget(expected, alpha), TwissTarget(2, 0)))
            with tempfile.TemporaryDirectory() as d:
                path = Path(d) / "result.json"
                save_result(path, part)
                loaded, _ = load_result(path)
                self.assertEqual(loaded.request["step_fraction"], fraction)
                export_csv(path.with_suffix(".csv"), loaded)
                first = path.with_suffix(".csv").read_text().splitlines()[1].split(",")
                self.assertAlmostEqual(float(first[2]), part.magnets["Q1"]["suggested"])
        request.envelope_m["x"] = .0015
        self.assertEqual(solve_matching(model, request).status, "model_target_met")
        limited = solve_matching(model, replace(request, step_fraction=.5))
        self.assertIn("x: RMS envelope constraint", limited.diagnostics["violations"])
        self.assertEqual(limited.status, "no_usable_suggestion")
        for fraction in (0., .1, 1.1, math.nan):
            with self.assertRaisesRegex(ValueError, "fraction"):
                solve_matching(model, replace(request, step_fraction=fraction))

    def test_partial_round_rejects_known_upstream_change(self):
        model, request = fixture()
        model.names = ["QL27", *model.names]
        request.measurement.overrides["QL27"] = {"K1": -.58}
        first = solve_matching(model, request)
        request.previous = IterationReference.from_result(first)
        request.measurement.planes.pop("y")
        request.upstream_confirmed = True
        request.measurement.overrides.pop("QL27")
        second = solve_matching(model, request)
        request.previous = IterationReference.from_result(second)
        self.assertEqual(len(request.previous.progress), 2)
        self.assertNotIn("QL27", second.request["measurement"]["overrides"])
        request.measurement.overrides["QL27"] = {"K1": 0.}
        with self.assertRaisesRegex(ValueError, "QL27.*Combine X/Y"):
            solve_matching(model, request)

    def test_partial_scan_and_multi_screen_are_opt_in(self):
        item = {"status": "valid", "beta": 2, "alpha": -1, "emittance": 1}
        payload = {"machine_id": "half", "backend": "vm", "quad": "Q1", "energy_mev": 100,
                   "model_line": "TEST", "fit_summary": {"yplane": item}}
        with self.assertRaisesRegex(ValueError, "X fit"):
            import_measurement(payload)
        sample = import_measurement(payload, allow_partial=True)
        self.assertEqual(sample.planes, {"y": Twiss(2, -1, 1e-6)})
        self.assertEqual(sample.point, Point("Q1"))
        with self.assertRaisesRegex(ValueError, "Both planes"):
            import_measurement(asdict(sample))
        self.assertEqual(import_measurement(asdict(sample), allow_partial=True), sample)
        payload["fit_summary"]["xplane"] = dict(item, validation_status="insufficient_quality_points")
        self.assertEqual(import_measurement(payload, allow_partial=True).planes, sample.planes)
        payload.update(schema="emit_multi_screen_v1", reference_element="END",
                       reconstruction={"x": dict(item, beta_m=3, geometric_emittance_m_rad=2e-9),
                                       "y": {"status": "invalid", "condition_number": math.inf}})
        multi = import_measurement(payload, allow_partial=True)
        json.dumps(asdict(multi), allow_nan=False)
        self.assertEqual(multi.point, Point("END", "exit"))
        self.assertEqual(multi.planes, {"x": Twiss(3, -1, 2e-9)})
        payload["reconstruction"].pop("x")
        with self.assertRaisesRegex(ValueError, "Neither"):
            import_measurement(payload, allow_partial=True)

    def test_iteration_lineage_and_entrance_drift(self):
        model, request = fixture()
        request.measurement.provenance["measured_at"] = "2026-12-16T01:00:00Z"
        first = solve_matching(model, request)
        initial_y = first.initial["planes"]["y"]
        previous = first
        request.upstream_confirmed = True
        request.measurement.point = Point("END", "exit")
        request.measurement.overrides["Q1"]["K1"] = first.magnets["Q1"]["suggested"] / 2
        with tempfile.TemporaryDirectory() as d:
            for index, planes in enumerate(("x", "x", "y", "xy"), 2):
                request.previous = IterationReference.from_result(previous)
                request.measurement.provenance = {}
                request.measurement.planes = {p: Twiss(index + 2, 0.3, index * 1e-7) for p in planes}
                result = solve_matching(model, request)
                self.assertEqual(result.round_number, index)
                self.assertEqual(result.request["previous"]["record_id"], previous.record_id)
                self.assertNotIn("request", result.request["previous"])
                self.assertEqual(set(result.request["measurement"]["planes"]), set(planes))
                self.assertEqual(result.magnets["Q1"]["current"], first.magnets["Q1"]["suggested"] / 2)
                self.assertEqual(model.transports, index)
                for p in "xy":
                    origin = result.plane_sources[p]
                    if p in planes:
                        self.assertEqual(origin["record_id"], result.record_id)
                        self.assertEqual(origin["inherited_rounds"], 0)
                        self.assertGreater(result.diagnostics["entrance_bmag"][p], 1)
                    else:
                        self.assertIsNone(result.diagnostics["entrance_bmag"][p])
                        self.assertEqual(result.initial["planes"][p], previous.initial["planes"][p])
                        self.assertEqual(origin["record_id"], previous.plane_sources[p]["record_id"])
                if index <= 3:
                    self.assertEqual(result.plane_sources["y"]["measured_at"], "2026-12-16T01:00:00Z")
                    self.assertEqual(result.plane_sources["y"]["inherited_rounds"], index - 1)
                    self.assertEqual(result.initial["planes"]["y"], initial_y)
                path = Path(d) / f"round-{index}.json"
                save_result(path, result)
                previous, _ = load_result(path)
                self.assertEqual(previous, result)

    def test_iteration_rejects_invalid_reference_or_current_state(self):
        model, request = fixture()
        ref = IterationReference.from_result(solve_matching(model, request))
        request.measurement.planes.pop("y")
        with self.assertRaisesRegex(ValueError, "Both planes"):
            solve_matching(model, request)
        request.previous = ref
        with self.assertRaisesRegex(ValueError, "Confirm stable"):
            solve_matching(model, request)
        request.upstream_confirmed = True
        for change, reason in (({"line": "other"}, "line"), ({"machine": "other"}, "machine"),
                               ({"backend": "other"}, "backend"), ({"fingerprint": "other"}, "Model"),
                               ({"start": Point("Q2")}, "entrance"), ({"energy_mev": 110}, "energy"),
                               ({"planes": {}}, "incomplete")):
            request.previous = replace(ref, **change)
            with self.subTest(change=change), self.assertRaisesRegex(ValueError, reason):
                solve_matching(model, request)
        request.previous = ref
        del request.measurement.overrides["Q3"]
        with self.assertRaisesRegex(ValueError, "Snapshot"):
            solve_matching(model, request)
        request.measurement.planes.clear()
        with self.assertRaisesRegex(ValueError, "At least one"):
            solve_matching(model, request)

    def test_previous_scan_is_not_new_feedback(self):
        model, request = fixture()
        request.measurement.provenance["archive"] = {"created_at": "2026-12-16T10:25:35"}
        result = solve_matching(model, request)
        request.previous = IterationReference.from_result(result)
        with self.assertRaisesRegex(ValueError, "previous measurement"):
            solve_matching(model, request)
        with self.assertRaisesRegex(ValueError, "previous measurement"):
            compare_measurement(model, result, request.measurement)

    def test_legacy_history_does_not_invent_measurement_time(self):
        model, request = fixture()
        result = solve_matching(model, request)
        legacy = asdict(result)
        del legacy["record_id"], legacy["initial"]["sources"], legacy["request"]["previous"]
        with tempfile.TemporaryDirectory() as d:
            path = Path(d) / "old.json"
            path.write_text(json.dumps({"schema": "emit_matching_v1", "result": legacy}))
            loaded, _ = load_result(path)
            self.assertEqual(loaded.record_id, load_result(path)[0].record_id)
        ref = IterationReference.from_result(loaded)
        self.assertIsNone(ref.sources["y"]["measured_at"])
        del loaded.initial["planes"]["x"]
        with self.assertRaisesRegex(ValueError, "complete"):
            IterationReference.from_result(loaded)

    def test_partial_remeasurement_cannot_pass_both_planes(self):
        model, request = fixture()
        request.target_twiss = {"x": TwissTarget(4, 1), "y": TwissTarget(5, 1)}
        result = solve_matching(model, request)
        shot = deepcopy(request.measurement)
        shot.planes = {"x": Twiss(4, 1, 2e-6)}
        comparison = compare_measurement(model, result, shot)
        self.assertTrue(comparison["planes"]["x"]["within_tolerance"])
        self.assertIsNone(comparison["planes"]["y"]["within_tolerance"])
        self.assertFalse(comparison["both_within_tolerance"])
        shot.planes["y"] = Twiss(5, 1, 2e-6)
        self.assertTrue(compare_measurement(model, result, shot)["both_within_tolerance"])

    def test_combined_remeasurement_is_not_dual_plane_verification(self):
        model, request = fixture()
        result = solve_matching(model, request)
        shot = deepcopy(request.measurement)
        original = asdict(shot)
        shot.provenance["combination"] = dict(
            output="x", inputs={p: original for p in "xy"}, confirmed=True,
            fingerprint=model.fingerprint, common=original["point"], output_planes=original["planes"])
        comparison = compare_measurement(model, result, shot)
        self.assertEqual(comparison["kind"], "combined_transport")
        self.assertTrue(all(v["within_tolerance"] for v in comparison["planes"].values()))
        self.assertFalse(comparison["both_within_tolerance"])
        combined = solve_matching(model, replace(request, measurement=shot))
        request.previous = IterationReference.from_result(combined)
        request.measurement.planes.pop("y")
        request.upstream_confirmed = True
        partial = solve_matching(model, request)
        self.assertEqual(partial.plane_sources["y"]["origin_source"], "reconstructed")

    def test_custom_targets_drive_solver_and_archived_remeasurement(self):
        model, request = fixture()
        request.target_twiss = {"x": TwissTarget(3.0, -0.25), "y": TwissTarget(1.4, 0.4)}
        result = solve_matching(model, request)
        self.assertEqual(result.status, "model_target_met")
        self.assertTrue(result.diagnostics["attempts"][-1]["target_met"])
        self.assertEqual(result.design, model.design(None, None))
        for p, target in request.target_twiss.items():
            current = result.current[p][-1]
            self.assertAlmostEqual(result.diagnostics["before_bmag"][p],
                                   mismatch(TwissTarget(current["beta"], current["alpha"]), target))
            self.assertAlmostEqual(result.diagnostics["after_bmag"][p], 1, places=6)
            self.assertAlmostEqual(result.candidate[p][-1]["beta"], target.beta, places=3)
            self.assertAlmostEqual(result.candidate[p][-1]["alpha"], target.alpha, places=3)
        with tempfile.TemporaryDirectory() as d:
            path = Path(d) / "result.json"
            save_result(path, result)
            loaded, _ = load_result(path)
        self.assertEqual(loaded.target_twiss, request.target_twiss)
        # The fixture measures exactly the original design, far from both custom targets.
        comparison = compare_measurement(model, loaded, request.measurement)
        self.assertTrue(all(not v["within_tolerance"] for v in comparison["planes"].values()))
        request.measurement.planes = {p: Twiss(t.beta, t.alpha, 3e-6)
                                      for p, t in request.target_twiss.items()}
        comparison = compare_measurement(model, loaded, request.measurement)
        for plane in comparison["planes"].values():
            self.assertTrue(plane["within_tolerance"])
            self.assertAlmostEqual(plane["bmag"], 1)

    def test_custom_requires_finite_dual_plane_target(self):
        model, request = fixture()
        for beta, alpha in ((0, 0), (-1, 0), (math.inf, 0), (1, math.nan)):
            with self.assertRaises(ValueError):
                TwissTarget(beta, alpha)
        for targets in ({}, {"x": TwissTarget(3, 0)}):
            request.target_twiss = targets
            with self.assertRaisesRegex(ValueError, "both X and Y"):
                solve_matching(model, request)
        self.assertEqual(model.transports, 0)

    def test_legacy_request_uses_design_for_comparison(self):
        model, request = fixture()
        result = solve_matching(model, request)
        result.request.pop("target_twiss", None)
        self.assertEqual(result.target_twiss["x"], TwissTarget(2, 0))
        comparison = compare_measurement(model, result, request.measurement)
        self.assertTrue(all(v["within_tolerance"] for v in comparison["planes"].values()))

    def test_recoverable_fixed_boundary(self):
        model, request = fixture()
        result = solve_matching(model, request)
        self.assertEqual(result.status, "model_target_met")
        self.assertEqual(model.transports, 1)
        self.assertTrue(all(value == model.inputs[0] for value in model.inputs))
        self.assertEqual(request.measurement.overrides["Q1"]["K1"], 0)
        self.assertEqual(result.design["x"][0]["beta"], 2)
        self.assertLessEqual(result.diagnostics["evaluations"], request.max_evaluations)

    def test_adaptive_retry_records_attempt_diagnostics(self):
        model, request = fixture()
        request.initial_evaluations = 12
        request.max_evaluations = 100
        request.tolerance = 1e-8

        result = solve_matching(model, request)

        attempts = result.diagnostics["attempts"]
        self.assertGreaterEqual(len(attempts), 2)
        self.assertEqual(attempts[0]["evaluation_limit"], 12)
        self.assertEqual(attempts[0]["retry_decision"], "retry_with_larger_budget")
        self.assertTrue(attempts[0]["residual_improved"])
        self.assertEqual(result.diagnostics["retry_count"], len(attempts) - 1)
        self.assertEqual(result.diagnostics["termination_reason"], "solver_converged")
        self.assertEqual(result.diagnostics["outcome_reason"], "target_met")
        self.assertLessEqual(result.diagnostics["evaluations"], request.max_evaluations)
        self.assertIn("cost", result.diagnostics)
        self.assertIn("optimality", result.diagnostics)
        self.assertEqual(set(result.diagnostics["active_bounds"]), set(request.magnets))

    def test_budget_exhaustion_returns_diagnostic_result(self):
        model, request = fixture()
        request.initial_evaluations = 12
        request.max_evaluations = 12
        request.tolerance = 1e-8

        result = solve_matching(model, request)

        self.assertEqual(
            result.diagnostics["termination_reason"],
            "evaluation_budget_exhausted",
        )
        self.assertEqual(
            result.diagnostics["attempts"][-1]["retry_decision"],
            "stop_maximum_budget_reached",
        )
        self.assertLessEqual(result.diagnostics["evaluations"], 12)
        self.assertIn(result.status, ("model_improved", "no_usable_suggestion"))

    def test_failure_archive_contains_request_and_reason(self):
        model, request = fixture()
        failure = {
            "message": "backend failed",
            "exception_type": "RuntimeError",
            "cancelled": False,
            "termination_reason": "solver_exception",
        }
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "failure.json"
            save_failure(path, request, model.snapshot, failure)
            payload = json.loads(path.read_text(encoding="utf-8"))

        self.assertEqual(payload["schema"], "emit_matching_failure_v1")
        self.assertEqual(payload["request"]["target"]["element"], "END")
        self.assertEqual(payload["model"]["fingerprint"], model.fingerprint)
        self.assertEqual(payload["failure"], failure)

    def test_bounded_unreachable(self):
        model, request = fixture()
        request.magnets = {q: MagnetLimit(-0.001, 0.001, 0.001) for q in request.magnets}
        request.tolerance = 1e-7
        result = solve_matching(model, request)
        self.assertNotEqual(result.status, "model_target_met")
        self.assertTrue(all(abs(v["change"]) <= 0.00100001 for v in result.magnets.values()))

    def test_rank_and_envelope(self):
        model, request = fixture()
        model.rank_deficient = True
        result = solve_matching(model, request)
        self.assertLess(result.diagnostics["rank"], 4)
        self.assertEqual(result.status, "no_usable_suggestion")
        model.rank_deficient = False
        request.envelope_m["x"] = 1e-6
        result = solve_matching(model, request)
        self.assertEqual(result.status, "no_usable_suggestion")
        self.assertTrue(result.diagnostics["violations"])

    def test_cancel_backend_failure_and_missing_state(self):
        model, request = fixture()
        with self.assertRaises(Cancelled): solve_matching(model, request, lambda: True)
        model.changed = True
        with self.assertRaisesRegex(ValueError, "Model changed"): solve_matching(model, request)
        model.changed = False
        del request.measurement.overrides["Q3"]
        with self.assertRaisesRegex(ValueError, "Q3"): solve_matching(model, request)
        model, request = fixture()
        request.measurement.same_state_declared = False
        with self.assertRaisesRegex(ValueError, "Declare"): solve_matching(model, request)

    def test_archive_and_remeasurement_bias(self):
        model, request = fixture()
        result = solve_matching(model, request)
        measurement = deepcopy(request.measurement)
        measurement.point = request.target
        measurement.planes = {p: Twiss(10, 1, 2e-6) for p in ("x", "y")}
        comparison = compare_measurement(model, result, measurement)
        self.assertFalse(comparison["planes"]["x"]["within_tolerance"])
        self.assertNotEqual(comparison["planes"]["x"]["prediction_error"]["beta"], 0)
        with tempfile.TemporaryDirectory() as d:
            path = Path(d) / "result.json"
            save_result(path, result, comparison)
            loaded, actual = load_result(path)
            self.assertEqual(asdict(loaded), asdict(result))
            self.assertEqual(actual, comparison)
            export_csv(Path(d) / "k1.csv", loaded)
        measurement.machine = "other"
        with self.assertRaisesRegex(ValueError, "differs"): compare_measurement(model, result, measurement)

    def test_transported_comparison_requires_executed_snapshot(self):
        model, request = fixture()
        result = solve_matching(model, request)
        measurement = deepcopy(request.measurement)
        comparison = compare_measurement(model, result, measurement)
        self.assertEqual(comparison["kind"], "remeasurement_transport")
        del measurement.overrides["Q2"]
        with self.assertRaisesRegex(ValueError, "Snapshot"): compare_measurement(model, result, measurement)

    def test_scan_import_units_and_both_planes(self):
        payload = {"machine_id": "half", "backend": "vm", "quad": "Q1", "energy_mev": 100,
                   "model_line": "TEST", "fit_summary": {"xplane": {"status": "valid", "beta": 2,
                   "alpha": 0, "emittance": 0, "determinant": 0.25},
                   "yplane": {"status": "valid", "beta": 3, "alpha": 1, "emittance": 2}}}
        result = import_measurement(payload)
        self.assertEqual(result.planes["x"].emittance, 0.5e-6)
        self.assertEqual(result.planes["y"].emittance, 2e-6)
        self.assertFalse(result.same_state_declared)
        del payload["fit_summary"]["yplane"]
        with self.assertRaises(ValueError): import_measurement(payload)

    def test_matrix_acceleration_and_inverse(self):
        twiss = Twiss(3, 0.5, 2e-6)
        matrix = np.array([[1, 2], [0, 0.5]])
        downstream = propagate(twiss, matrix)
        self.assertAlmostEqual(downstream.emittance, 1e-6)
        restored = propagate(downstream, np.linalg.inv(matrix))
        self.assertAlmostEqual(restored.beta, twiss.beta)
        self.assertAlmostEqual(restored.alpha, twiss.alpha)
        self.assertAlmostEqual(restored.emittance, twiss.emittance)
        self.assertAlmostEqual(mismatch(restored, twiss), 1)

    def test_quadrupole_interior_maximum_is_included(self):
        from half_linac.src.apps.emit_measure.matching_model import ElegantMatchingModel
        model = ElegantMatchingModel.__new__(ElegantMatchingModel)
        model.names = ["Q"]
        model.elements = {"Q": {"TYPE": "QUAD", "K1": "1"}}
        rows = [{"element": "Q", "edge": edge, "s_m": s, "beta": 0.1,
                 "alpha": 0., "emittance": 1e-6, "sigma_m": math.sqrt(1e-7)}
                for edge, s in (("entrance", 0.), ("exit", math.pi))]
        sampled = model._quad_extrema(rows, "x", {})
        self.assertAlmostEqual(max(r["beta"] for r in sampled), 10.)
        self.assertTrue(any(r["edge"] == "interior" for r in sampled))

    def test_changed_energy_cannot_pass_remeasurement(self):
        model, request = fixture()
        result = solve_matching(model, request)
        result.candidate["x"][-1]["energy_mev"] = 100
        changed = deepcopy(request.measurement)
        changed.energy_mev = 101
        with self.assertRaisesRegex(ValueError, "Target energy differs"):
            compare_measurement(model, result, changed)


if __name__ == "__main__":
    unittest.main()
