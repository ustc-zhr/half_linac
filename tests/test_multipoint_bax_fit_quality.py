"""Check virtual-fit quality against the independent shared reconstruction."""
import unittest
import numpy as np
from repo_bootstrap import ensure_repo_import_path
ensure_repo_import_path(__file__)
from half_linac.src.apps.emit_measure.algorithms.multipoint_bax import Config, Domain, MultipointBAX, ScanObjective
from half_linac.src.apps.emit_measure.algorithms.multipoint_bax.benchmark import transport
from half_linac.src.shared.beam_matrix import reconstruct_beam_matrix


class FitQualityTests(unittest.TestCase):
    def setUp(self):
        self.domain=Domain((0.,),(1.,),(-1.5,1.5),50.)
        self.plain=ScanObjective(self.domain,transport,transport_id='quality-test')
        self.screened=ScanObjective(self.domain,transport,transport_id='quality-test',max_relative_emittance_error=.7)

    def noisy_nearly_singular_curve(self):
        design=self.plain.designs['x']
        perturbation=np.sin(np.linspace(0,2*np.pi,21))
        perturbation-=design@(self.plain.inverses['x']@perturbation)
        return np.sqrt(design@np.array([.01,.00999,.01])+1e-4*perturbation)

    def test_relative_error_matches_shared_solver(self):
        rng=np.random.default_rng(2)
        curves=np.sqrt(self.plain.designs['x']@np.array([.014,-.002,.009]))+rng.normal(0,.002,(32,21))
        moments=curves**2@self.plain.inverses['x'].T
        actual=self.plain.relative_fit_error('x',curves,moments)
        expected=[]
        for curve in curves:
            fit=reconstruct_beam_matrix(self.plain.projections['x'],curve*1e-3)
            self.assertTrue(fit.valid)
            expected.append(fit.geometric_emittance_standard_deviation_m_rad/fit.geometric_emittance_m_rad)
        np.testing.assert_allclose(actual,expected,rtol=1e-10,atol=1e-12)

    def test_positive_definite_but_unreliable_curve_is_rejected_consistently(self):
        curve=self.noisy_nearly_singular_curve()
        self.assertTrue(np.isfinite(self.plain.from_widths({'x':curve})[0]))
        self.assertTrue(np.isinf(self.screened.from_widths({'x':curve})[0]))
        self.assertIsNone(self.screened.reconstruct({'x':curve}))
        class Path:
            def __call__(self,points):return curve
            def gradient(self,points):return np.zeros_like(points)
        value,gradient=self.screened.value_gradient({'x':Path()},np.array([.5]))
        self.assertTrue(np.isinf(value));np.testing.assert_array_equal(gradient,[0.])

    def test_small_exact_emittance_is_not_replaced_by_a_floor(self):
        curve=np.sqrt(self.plain.designs['x']@np.array([.01,.00999,.01]))
        expected=self.plain.from_widths({'x':curve})[0]
        self.assertLess(expected,.1)
        self.assertAlmostEqual(self.screened.from_widths({'x':curve})[0],expected,places=12)
        self.assertAlmostEqual(self.screened.reconstruct({'x':curve}),expected,places=10)

    def test_xy_requires_both_plane_fits_to_pass(self):
        domain=Domain((0.,),(1.,),(-1.5,1.5),50.,'xy')
        plain=ScanObjective(domain,transport,transport_id='quality-test')
        screened=ScanObjective(domain,transport,transport_id='quality-test',max_relative_emittance_error=.7)
        good=np.sqrt(plain.designs['x']@np.array([.014,-.002,.009]))
        design=plain.designs['y']
        perturbation=np.sin(np.linspace(0,2*np.pi,21))
        perturbation-=design@(plain.inverses['y']@perturbation)
        bad=np.sqrt(design@np.array([.01,.00999,.01])+1e-4*perturbation)
        widths={'x':good,'y':bad}
        self.assertTrue(np.isfinite(plain.from_widths(widths)[0]))
        self.assertTrue(np.isinf(screened.from_widths(widths)[0]))
        self.assertIsNone(screened.reconstruct(widths))
        class Path:
            def __init__(self,curve):self.curve=curve
            def __call__(self,points):return self.curve
            def gradient(self,points):return np.zeros_like(points)
        value,_=screened.value_gradient({p:Path(w) for p,w in widths.items()},np.array([.5]))
        self.assertTrue(np.isinf(value))

    def test_quality_settings_are_checkpointed_and_objective_mismatch_rejected(self):
        core=MultipointBAX(self.domain,self.screened,Config(max_relative_emittance_error=.7))
        saved=core.to_checkpoint()
        restored=MultipointBAX.from_checkpoint(self.screened,saved)
        self.assertEqual(core.propose(),restored.propose())
        with self.assertRaises(ValueError):MultipointBAX.from_checkpoint(self.plain,saved)
        with self.assertRaises(ValueError):MultipointBAX(self.domain,self.screened,Config())
        with self.assertRaises(ValueError):Config(max_relative_emittance_error=.7,virtual_scan_points=3)


if __name__=='__main__':unittest.main()
