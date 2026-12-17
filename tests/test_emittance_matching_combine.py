"""Two-state reconstruction without live controls or an Elegant process."""
from copy import deepcopy
from dataclasses import asdict, replace
import json
from types import SimpleNamespace
import unittest
from unittest.mock import Mock

from repo_bootstrap import ensure_repo_import_path
ensure_repo_import_path(__file__)
from half_linac.src.apps.emit_measure.matching import (
    Cancelled, Point, Twiss, check_new_measurement, check_snapshot, measured_sources,
)
from half_linac.src.apps.emit_measure.matching_model import ElegantMatchingModel
from half_linac.src.apps.emit_measure.matching_combine import (
    combine_measurements, import_plane, supplement_snapshot,
)
from half_linac.src.apps.emit_measure.matching_import import import_measurement


def snapshot(**values):
    return dict(machine_id="half", control_backend="vm", line="ALL_MAIN", fingerprint="model",
                fields=[dict(element_id=name, field_name="K1", value=value, model_unit="1/m^2")
                        for name, value in values.items()])


def scan(p, k1):
    return dict(machine_id="half", backend="vm", quad="QT02", flag="PRF09", model_line="scan",
                energy_mev=2200, created_at="scan-" + p, model_snapshot=snapshot(QT02=.5),
                full_line_snapshot=snapshot(QL27=k1, QT01=-1.3, QT02=.5),
                fit_summary={p+"plane": dict(status="valid", beta=5., alpha=1., emittance=.01)})


class Model:
    names = ["QL26", "QL27", "QT01", "QT02", "QT03"]
    elements = {n: {"TYPE": "QUAD"} for n in names}
    fingerprint = "model"
    backend = SimpleNamespace(line_name="ALL_MAIN")
    position = ElegantMatchingModel.position
    required_quads = ElegantMatchingModel.required_quads

    def assert_unchanged(self, value):
        if value != self.fingerprint:
            raise ValueError("Model changed")

    def transport(self, measurement, target):
        # A reversible map with a state-dependent shift and a 100 MeV energy step.
        direction = 1 if self.position(target) > self.position(measurement.point) else -1
        shift = direction * measurement.overrides["QL27"]["K1"]
        return ({p: replace(t, alpha=t.alpha + shift) for p, t in measurement.planes.items()},
                measurement.energy_mev + direction * 100)


class CombineTests(unittest.TestCase):
    def setUp(self):
        self.model = Model()
        self.inputs = {p: self.load(scan(p, k), p) for p, k in (("x", -.58), ("y", 0))}

    def load(self, payload, p):
        return import_plane(self.model, payload, p, "half", "vm")

    def combine(self, output="x", common="QL27", **kwargs):
        return combine_measurements(self.model, self.inputs, Point(common), output, confirmed=True, **kwargs)

    def test_projection_both_directions_and_roundtrip(self):
        original = deepcopy(self.inputs)
        for output, other, alpha in (("x", "y", .42), ("y", "x", 1.58)):
            value = self.combine(output)
            self.assertEqual(value.overrides, original[output].overrides)
            self.assertEqual(value.planes[output], Twiss(5., 1., 1e-8))
            self.assertAlmostEqual(value.planes[other].alpha, alpha)
            info = value.provenance["combination"]
            self.assertEqual(info["different_k1"], ["QL27"])
            self.assertEqual(info["common_energy_mev"], 2100)
            saved = json.loads(json.dumps(asdict(value), allow_nan=False))
            self.assertEqual(import_measurement(saved), value)
            sources = measured_sources(saved, "record", 1)
            self.assertEqual(sources[other]["source"], "reconstructed")
            self.assertEqual(sources[other]["measured_at"], "scan-" + other)
            with self.assertRaisesRegex(ValueError, "previous measurement"):
                check_new_measurement(self.inputs[other], sources)
            with self.assertRaisesRegex(ValueError, "original"):
                self.load(saved, other)
        self.assertEqual(self.inputs, original)

    def test_multi_screen_and_scan_different_boundaries(self):
        self.inputs["y"] = self.load(dict(schema="emit_multi_screen_v1", machine="half", backend="vm",
            reference_element="QT01", energy_mev=2200, model_snapshot=snapshot(QL27=0, QT01=-1.3),
            reconstruction={"y": dict(status="valid", beta_m=4, alpha=2, geometric_emittance_m_rad=1e-8)}), "y")
        result = self.combine()
        self.assertEqual(result.point, Point("QT02"))
        self.assertEqual(self.combine("y").point, Point("QT01", "exit"))
        self.assertEqual(measured_sources(asdict(result), "id", 1)["y"]["point"], asdict(Point("QT01", "exit")))

    def test_reject_missing_conflicting_and_wrong_state_fields(self):
        payload = scan("y", 0)
        del payload["full_line_snapshot"]
        partial = self.inputs["y"] = self.load(payload, "y")
        with self.assertRaisesRegex(ValueError, "Y: .*QL27, QT01"):
            self.combine()
        for bad in (dict(snapshot(QT01=0), control_backend="real"), dict(snapshot(QT01=0), line="other"),
                    dict(snapshot(QT01=0), fingerprint="old"), dict(snapshot(QT01=0), source="design"),
                    snapshot(QT02=1.), snapshot(QT01=float("nan"))):
            with self.subTest(snapshot=bad), self.assertRaises(ValueError):
                supplement_snapshot(self.model, partial, bad)
        self.inputs["y"] = supplement_snapshot(self.model, partial, snapshot(QL27=0, QT01=-1.3))
        self.assertNotIn("QL27", partial.overrides)
        self.assertAlmostEqual(self.combine().planes["y"].alpha, .42)

    def test_incompatible_source_and_fit(self):
        x_only = scan("x", 0)
        x_only["fit_summary"]["yplane"] = dict(status="valid", beta=-1)
        self.assertEqual(set(self.load(x_only, "x").planes), {"x"})
        for change in (dict(backend="real"), dict(machine_id="other"), dict(quad="unknown"),
                       dict(full_line_snapshot=snapshot(QT02=1)), dict(fit_summary={})):
            with self.subTest(change=change), self.assertRaises(ValueError):
                self.load(dict(scan("x", .5), **change), "x")
        with self.assertRaisesRegex(ValueError, "Y fit"):
            self.load(scan("x", .5), "y")

    def test_require_confirmation_common_entrance_and_energy(self):
        self.model.transport = Mock(wraps=self.model.transport)
        with self.assertRaisesRegex(ValueError, "Confirm"):
            combine_measurements(self.model, self.inputs, Point("QL27"), "x", confirmed=False)
        with self.assertRaisesRegex(ValueError, "QL27 differs upstream"):
            self.combine(common="QT01")
        with self.assertRaisesRegex(ValueError, "upstream"):
            self.combine(common="QT03")
        with self.assertRaises(Cancelled):
            self.combine(cancelled=lambda: True)
        self.model.transport.assert_not_called()
        self.inputs["y"].energy_mev = 2199
        with self.assertRaisesRegex(ValueError, "Different energies"):
            self.combine()

    def test_reject_stale_output_path_even_when_match_starts_downstream(self):
        value = self.combine()
        points = [Point("QT01"), Point("QT02")]
        check_snapshot(self.model, value, points)
        value.overrides["QL27"]["K1"] = 0
        with self.assertRaisesRegex(ValueError, "QL27"):
            check_snapshot(self.model, value, points)
        for field in (dict(energy_mev=2201), dict(point=Point("QT01")), dict(planes=self.inputs["x"].planes)):
            with self.assertRaisesRegex(ValueError, "Combined measurement changed"):
                check_snapshot(self.model, replace(self.combine(), **field), points, allow_partial=True)
