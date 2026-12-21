"""Numerical and experimental controls for V3.7, without Elegant or PV access."""
from unittest import TestCase

import numpy as np

from scripts import validate_matching_envelope as study


class EnvelopeTests(TestCase):
    def test_drift_transport_and_two_plane_score(self):
        # Both planes drift from a waist with beta = 2 m through a length of 1 m.
        entrance = {p+"_"+key: value for p in "xy" for key, value in (("beta", 2.), ("alpha", 0.))}
        target = {p+"_design_"+key: value for p in "xy" for key, value in (("beta", 2.5), ("alpha", -.5))}
        error = study.predict([0.], [(.25, .75)], entrance, target)
        np.testing.assert_allclose(error, np.zeros(4), atol=1e-14)
        np.testing.assert_allclose(study.bmag(error), [1., 1.])
        error = study.predict([1.], [(.25, .75)], entrance, target)
        self.assertLess(error[0], 0.)
        self.assertGreater(error[2], 0.)
        self.assertTrue(np.all(study.bmag(error) > 1))

    def test_geometry_rejects_active_corrector_or_missing_quad(self):
        state = dict(usedline=["A", "B", "C"],
                     lattice=dict(A=dict(TYPE="QUAD", L=.15), B=dict(TYPE="HKICK", KICK=.01),
                                  C=dict(TYPE="QUAD", L=.3)))
        with self.assertRaises(ValueError):
            study.geometry(state, ("A", "C"))
        state["lattice"]["B"]["KICK"] = 0
        self.assertEqual(study.geometry(state, ("A", "C")), [(.15, 0.), (.3, 0.)])
        with self.assertRaises(ValueError):
            study.geometry(state, ("A", "missing", "C"))

    def test_envelope_limits_are_per_plane_and_per_segment(self):
        baseline = dict.fromkeys(study.QUALITY, 1.)
        row = dict(baseline, M=1.01)
        self.assertTrue(study.accepted(row, baseline))
        for key in study.QUALITY:
            self.assertFalse(study.accepted({**row, key: 1.0001}, baseline))
        self.assertFalse(study.accepted(dict(row, M=1.01001), baseline))

    def test_lower_loss_or_smaller_window_alone_cannot_win(self):
        d = dict.fromkeys(study.QUALITY, 1.)
        d.update(id="D", M=1.)
        rows = [d, dict(d, id="loss", lost=0, rf_x_mm=1.1),
                dict(d, id="small", ql_delta=.5, x_norm_um=1.01),
                dict(d, id="good", tail_x_mm=.98), dict(d, id="out", M=1.011, tail_x_mm=.94)]
        chosen = study.select(rows)
        self.assertEqual(chosen["envelope"]["id"], "good")
        self.assertEqual(chosen["narrow"]["id"], "small")
        self.assertEqual(chosen["loss"]["id"], "loss")

    def test_repeated_ql_requires_the_same_qt_particles(self):
        values = dict.fromkeys(study.QL+study.QT, 1.)
        d = dict(stations={}, peaks={}, losses=[])
        ref = dict(groups=dict(D=d), original_k1=values)
        first = dict(d, name="D", k1=values, qt_sha256="a")
        second = dict(first, name="new", k1=dict(values, QT01=1.2))
        self.assertEqual(study.validate_samples([first, second], ref), 1)
        with self.assertRaisesRegex(ValueError, "particles"):
            study.validate_samples([first, dict(second, qt_sha256="b")], ref)
        with self.assertRaisesRegex(ValueError, "window"):
            study.validate_samples([first, dict(second, k1=dict(values, QL07=-.1))], ref)

    def test_perturbations_are_paired_and_independent(self):
        names = study.QL+study.QT
        d = dict.fromkeys(names, 1.)
        chosen = dict(baseline=dict(d, id="D"), envelope=dict(d, id="T"))
        trials = list(study.perturbations(chosen))
        self.assertEqual(len(trials), 48)
        for label, values in trials:
            _, magnet, step = label.split("_")
            self.assertEqual(values, {**d, magnet: 1.+float(step)})
