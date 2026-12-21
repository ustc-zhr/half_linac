"""V3.23. Tracking responses, two-exit scores and candidate constraints."""
from unittest import TestCase

import numpy as np

from scripts import validate_matching_joint as joint


class JointTests(TestCase):
    def test_rotational_residual_encodes_bmag_in_each_plane(self):
        design = dict(beta_x_m=18., alpha_x=10., beta_y_m=41., alpha_y=3.)
        cov = np.zeros((6, 6))
        for p, j in joint.d.PLANES:
            a = joint.d.normalizer(design[f"beta_{p}_m"], design[f"alpha_{p}"])
            b = a@joint.d.squeeze(1.04 if p == "x" else 1.012, 127)
            cov[j:j+2, j:j+2] = b@b.T*(j+1)*1.e-8
        e = joint.residual(cov, design)
        np.testing.assert_allclose(np.sum(e.reshape(2, 2)**2, axis=1), [.04, .012], atol=1.e-12)

    def test_install_keeps_qt_section_and_every_original_boundary(self):
        names = ["C", "QT01", "QT06", "F2", "ES03", "F2", "WSEP1"]
        state = dict(usedline=names.copy(), lattice={n: dict(L=".5" if n in ("QT01", "F2") else "0")
                                                     for n in names})
        indices, stops = joint.install(state, "r16.5")
        self.assertEqual([state["usedline"][i] for i in indices], names)
        self.assertEqual(list(stops.values()), [2, 3, 5])
        self.assertEqual(state["usedline"][:4], ["C", "QT01", "QT06", "TESTAP"])

    def test_gradient_for_all_strategies(self):
        r = np.linspace(-.1, .5, 8)
        for s in joint.STRATEGIES:
            _, grad = joint.merit(r, s)
            fd = [(joint.merit(r+h, s)[0]-joint.merit(r-h, s)[0])/2.e-6 for h in np.eye(8)*1.e-6]
            np.testing.assert_allclose(grad, fd, atol=1.e-9)
            self.assertEqual(joint.merit(np.zeros(8), s)[0], 0.)

    def test_fixed_polarity_and_step_bound(self):
        k = np.array([-1., 1., -1., 1., 2., -2.])
        start = dict(k=k, error=np.ones(8))
        proposed = joint.propose(dict(original=k), start, np.eye(8, 6), "qt")
        np.testing.assert_allclose(proposed[:4], k[:4]-.06)
        np.testing.assert_array_equal(proposed[4:], k[4:])

    def test_update_reproduces_the_tracked_difference(self):
        jac = np.eye(8, 6)
        a = dict(k=np.arange(6.), error=np.zeros(8))
        b = dict(k=a["k"]+.01, error=np.linspace(-1, 1, 8))
        corrected = joint.correct(jac, a, b)
        np.testing.assert_allclose(corrected@(b["k"]-a["k"]), b["error"]-a["error"])
        np.testing.assert_array_equal(jac, np.eye(8, 6))

    def test_joint_ranking_checks_both_planes_and_losses(self):
        def trial(q, s, lost=80, peak=5.):
            return dict(bmag=np.array([q, 1., s, 1.]), lost=lost, peak=np.array([10., peak]))
        qt = trial(1., 1.05)
        sep = trial(1.08, 1.)
        best = trial(1.013, 1.014, lost=78)
        picks = joint.select([qt, sep, trial(1.01, 1.01, lost=81), trial(1.01, 1.01, peak=5.26), best])
        self.assertIs(picks["qt"], qt)
        self.assertIs(picks["sep"], sep)
        self.assertIs(picks["joint"], best)
