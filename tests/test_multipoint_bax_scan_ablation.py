"""Frozen-posterior factorial solves match production backends without retraining."""
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
from repo_bootstrap import ensure_repo_import_path
ensure_repo_import_path(__file__)
from scripts.ablate_emit_multipoint_bax_scan import (
    FactorialObjective,FrozenStatistics,VARIANTS,fit_values,diagnose,
)
from half_linac.src.apps.emit_measure.algorithms.multipoint_bax import Domain,ScanObjective
from half_linac.src.apps.emit_measure.algorithms.multipoint_bax.adaptive_scan import AdaptiveScanObjective,weighted_fit
from half_linac.src.apps.emit_measure.algorithms.multipoint_bax.benchmark import transport,AnalyticBeam
from half_linac.src.apps.emit_measure.algorithms.multipoint_bax.model import GaussianProcess
from half_linac.src.shared.beam_matrix import reconstruct_beam_matrix


class ScanAblationTests(unittest.TestCase):
    def setUp(self):
        self.domain=Domain((0.,),(1.,),(-1.5,1.5),50.,'x')

    def test_batch_weighted_solves_match_scalar_and_preserve_invalid_scans(self):
        rows=transport(np.linspace(-1.5,1.5,10),'x')
        widths=np.sqrt(.01*(1.5*rows[:,0]**2-.4*rows[:,0]+1.04/1.5))
        rng=np.random.default_rng(91)
        curves=widths+rng.normal(0,.002,(20,10))
        curves[0]=-widths;curves[1,0]=np.nan
        expected=np.array([weighted_fit(rows,c,100.).emittance_mm_mrad for c in curves])
        np.testing.assert_allclose(fit_values(rows,curves,100.,True),expected,rtol=1e-11)
        self.assertTrue(np.all(np.isinf(fit_values(np.ones((10,2)),curves,100.,False))))
        independent=[reconstruct_beam_matrix(rows,c*1e-3) for c in curves[2:]]
        np.testing.assert_allclose(fit_values(rows,curves[2:],100.,False),
            [r.geometric_emittance_m_rad*1e8 for r in independent],rtol=1e-11)

    def test_known_beam_is_invariant_to_grid_and_weighting(self):
        for target in ('x','y','xy'):
            domain=Domain((0.,),(1.,),(-1.5,1.5),50.,target)
            objective=FactorialObjective(domain)
            paths={p:lambda q,p=p:np.sqrt(.01*(1+(q[:,0]-.237)**2)*(
                1.5*transport(-1.5+3*q[:,-1],p)[:,0]**2+1/1.5)) for p in domain.planes}
            currents=np.array([[.1],[.237],[.8]])
            values=objective.values([paths],currents)[0]
            expected=.01*(1+(currents[:,0]-.237)**2)*objective.beta_gamma
            np.testing.assert_allclose(values,np.broadcast_to(expected[:,None],values.shape),rtol=1e-10)

    def test_sampled_values_match_fixed_and_two_stage_production(self):
        x=np.array([[u,z] for u in (.1,.8) for z in np.linspace(0,1,5)])
        y=np.sqrt(.01*(1+(x[:,0]-.3)**2)*(1.5*(2.5-3*x[:,1])**2+1/1.5))
        gp=GaussianProcess(x,y,np.full(len(y),.002),parameters=np.log([1.,.5,.5]))
        paths=[{'x':p} for p in gp.sample_paths(8,64,19)]
        parameters=gp.parameters.copy()
        currents=np.array([[.2],[.5],[.9]])
        objective=FactorialObjective(self.domain)
        values=objective.values(paths,currents)
        for points,j in [(21,0),(10,2)]:
            scan=ScanObjective(self.domain,transport,transport_id='test',scan_points=points)
            expected=np.asarray([scan.evaluate(p,currents) for p in paths])
            np.testing.assert_allclose(values[:,:,j],expected,rtol=1e-10)
        adaptive=AdaptiveScanObjective(self.domain,transport,transport_id='test')
        expected=np.asarray([adaptive.evaluate(p,currents) for p in paths])
        np.testing.assert_allclose(values[:,:,5],expected,rtol=1e-9)
        statistics=FrozenStatistics(objective,paths,.75)
        before=statistics(currents)
        with patch.object(objective,'values',side_effect=AssertionError('cached points re-evaluated')):
            after=statistics(currents[::-1])
        np.testing.assert_array_equal(before[0],after[0][::-1])
        np.testing.assert_array_equal(gp.parameters,parameters)

    def test_conditional_means_reject_insufficient_valid_samples(self):
        class Objective:
            def values(self,paths,currents):
                values=np.ones((4,len(currents),len(VARIANTS)))
                values[:2,:,0]=np.inf
                values[0,:,1]=np.inf
                return values
        stats=FrozenStatistics(Objective(),[None]*4,.75)
        mean,fraction=stats([[.5]])
        self.assertTrue(np.isinf(mean[0,0]))
        self.assertEqual(mean[0,1],1.)
        self.assertEqual(fraction[0,0],.5)

    def test_diagnostic_never_measures_and_preserves_archive(self):
        # A small archived run supplies observations and fitted GP state.
        from dataclasses import asdict
        from half_linac.src.apps.emit_measure.algorithms.multipoint_bax import Config
        from half_linac.src.apps.emit_measure.algorithms.multipoint_bax.benchmark import run_case
        config=Config(query_budget=31,posterior_samples=4,features=32,search_points=4,
            local_starts=1,local_iterations=3,output_neighbors=2,gp_restarts=1)
        row=run_case(case='interior',noise_std_mm=.002,seed=4,method='bax',dimension=1,config=asdict(config))
        with tempfile.TemporaryDirectory() as directory:
            path=Path(directory)/'archive.json';path.write_text(json.dumps(row))
            saved=path.read_bytes()
            with patch.object(AnalyticBeam,'measure',side_effect=AssertionError('measurement requested')):
                result=diagnose(path,'final',samples=4,probe_points=8)
            self.assertEqual(result['status'],'ok')
            self.assertEqual(result['measurements_requested'],0)
            self.assertTrue(result['optimizer_state_unchanged'])
            self.assertEqual(set(result['variants']),set(VARIANTS))
            self.assertEqual(path.read_bytes(),saved)
            self.assertEqual(diagnose(path,'40')['status'],'unavailable_prefix')


if __name__=='__main__':unittest.main()
