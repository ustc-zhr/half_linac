"""Frozen coupled optics mean, residual inference and checkpoint identity."""
from dataclasses import replace
import copy
import json
import unittest

import numpy as np

from repo_bootstrap import ensure_repo_import_path
ensure_repo_import_path(__file__)
from half_linac.src.apps.emit_measure.algorithms.multipoint_bax import (
    ChargeLimit, Config, Domain, FrozenTransportPrior, MultipointBAX, Observation, ScanObjective,
)
from half_linac.src.apps.emit_measure.algorithms.multipoint_bax.benchmark import transport
from half_linac.src.apps.emit_measure.algorithms.multipoint_bax.physics_prior import PhysicsMeanGaussianProcess
from half_linac.src.apps.emit_measure.algorithms.multipoint_bax.model import GaussianProcess
from half_linac.src.apps.emit_measure.algorithms.multipoint_bax.acquisition import OutputInformation


def prior_fixture(target='x', *, shift=0., scale=1., model_id='coupled-reference-v1'):
    domain = Domain((1.,),(3.,),(-1.5,1.5),50.,target)
    axes = [np.linspace(0,1,17), np.array([0.,1.])]
    covariance = np.diag([2e-8,3e-8,8e-8,12e-8])*scale
    rows = {}
    for plane in domain.planes:
        table = np.empty((17,2,4))
        for i,u in enumerate(axes[0]):
            theta = np.pi*(u-.23+shift)
            c,s = np.cos(theta),np.sin(theta)
            for j,z in enumerate(axes[1]):
                k1 = -1.5+3*z
                a = 1+(-1 if plane=='x' else 1)*k1
                # Coupled, symplectic transverse rotation followed by a thin
                # quadrupole and drift. Positions are in m, angles in radians.
                table[i,j] = [a*c,c,a*s,s] if plane=='x' else [-a*s,-s,a*c,c]
        rows[plane] = table
    prior = FrozenTransportPrior(domain,axes,rows,covariance,model_id=model_id,
        provenance={'source':'synthetic independent reference covariance','reference_plane':'upstream of rotation'})
    return prior


class PhysicsPriorTests(unittest.TestCase):
    def test_optical_units_coupling_and_gradient(self):
        prior = prior_fixture('xy')
        for plane in prior.domain.planes:
            mean = prior.plane(plane)
            for u in (0.,.5,1.):
                for z in (0.,.4,1.):
                    theta=np.pi*(u-.23);c,s=np.cos(theta),np.sin(theta)
                    a=1+(-1 if plane=='x' else 1)*(-1.5+3*z)
                    factor=c*c+4*s*s if plane=='x' else s*s+4*c*c
                    expected=1e3*np.sqrt(factor*(a*a*2e-8+3e-8))
                    self.assertAlmostEqual(mean([[u,z]])[0],expected,places=12)
            point=np.array([[.137,.41]])
            expected=[]
            for j in range(2):
                delta=np.zeros((1,2));delta[0,j]=1e-6
                expected.append((mean(point+delta)[0]-mean(point-delta)[0])/2e-6)
            np.testing.assert_allclose(mean.gradient(point)[0],expected,rtol=1e-7,atol=1e-9)

    def test_artifact_roundtrip_is_immutable_and_validated(self):
        prior=prior_fixture('xy')
        data=prior.to_dict()
        restored=FrozenTransportPrior.from_dict(json.loads(json.dumps(data)))
        self.assertEqual(restored.fingerprint,prior.fingerprint)
        data['rows']['x'][0][0][0]=1e6
        self.assertNotEqual(FrozenTransportPrior.from_dict(data).fingerprint,prior.fingerprint)
        self.assertEqual(prior.to_dict(),restored.to_dict())
        for field,value in [('covariance_mks',np.zeros((4,4)).tolist()),('axes',[[0.,1.],[0.,.5]]),
                            ('rows',{'x':[[0.]]}),('provenance',{})]:
            malformed=prior.to_dict();malformed[field]=value
            with self.assertRaises(ValueError):FrozenTransportPrior.from_dict(malformed)
        with self.assertRaises(ValueError):prior.plane('x')([[1.01,.5]])

    def test_width_only_matches_joint_value_in_six_dimensions(self):
        rng = np.random.default_rng(1226)
        domain = Domain((0.,)*5,(1.,)*5,(-1.,1.),50.)
        axes = [[0.,.37,1.]]*6
        rows = rng.uniform(.1,1.,size=(3,)*6+(4,))
        prior = FrozenTransportPrior(domain,axes,{'x':rows},np.eye(4)*4e-8,
                                    model_id='six-coordinate-test',provenance={'source':'Synthetic fixture'})
        points = np.vstack([np.zeros(6),np.ones(6),np.full(6,.37),rng.uniform(size=(20,6))])
        mean = prior.plane('x')
        widths, gradients = mean.value_gradient(points)
        np.testing.assert_array_equal(mean(points),widths)
        np.testing.assert_array_equal(mean.gradient(points),gradients)

    def test_residual_posterior_matches_independent_gaussian_conditioning(self):
        prior=prior_fixture().plane('x')
        x=np.array([[.1,.1],[.3,.7],[.8,.4]])
        residual=np.array([.01,-.015,.02]);noise=np.array([.003,.005,.004])
        y=prior(x)+residual
        amplitude=1.2;length=np.array([.4,.6]);scale=max(np.std(residual),np.median(noise),1e-8)
        offset=np.mean(residual)
        def kernel(a,b):
            return amplitude**2*np.exp(-.5*np.sum(((a[:,None,:]-b[None,:,:])/length)**2,axis=-1))
        query=np.array([[.2,.3],[.7,.6]])
        matrix=kernel(x,x)+np.diag((noise/scale)**2+1e-10)
        cross=kernel(query,x)
        expected_mean=prior(query)+offset+cross@np.linalg.solve(matrix,residual-offset)
        expected_covariance=scale**2*(kernel(query,query)-cross@np.linalg.solve(matrix,cross.T))
        gp=PhysicsMeanGaussianProcess(x,y,noise,prior_mean=prior,parameters=np.log([amplitude,*length]))
        mean,covariance=gp.predict(query,full_cov=True)
        np.testing.assert_allclose(mean,expected_mean,rtol=1e-12)
        np.testing.assert_allclose(covariance,expected_covariance,rtol=1e-12)
        path=gp.sample_paths(4,128,7)[0]
        numerical=np.empty((2,2))
        for j in range(2):
            delta=np.zeros((1,2));delta[0,j]=1e-6
            numerical[:,j]=(path(query+delta)-path(query-delta))/2e-6
        np.testing.assert_allclose(path.gradient(query),numerical,rtol=1e-6,atol=1e-8)

    def test_correct_prior_sparse_prediction_and_mismatch_correction(self):
        truth=prior_fixture().plane('x')
        x=np.array([[.1,.2],[.1,.8],[.5,.2],[.5,.8],[.9,.2],[.9,.8]])
        query=np.array([[.25,.4],[.7,.6]])
        gp=PhysicsMeanGaussianProcess(x,truth(x),np.full(len(x),.002),prior_mean=truth,
                                      parameters=np.log([1.,.5,.5]))
        np.testing.assert_allclose(gp.predict(query)[0],truth(query),rtol=1e-12)
        wrong=prior_fixture(scale=1.8).plane('x')
        gp=PhysicsMeanGaussianProcess(x,truth(x),np.full(len(x),.002),prior_mean=wrong,
                                      parameters=np.log([1.,.5,.5]))
        self.assertLess(np.mean(abs(gp.predict(x)[0]-truth(x))),.05*np.mean(abs(wrong(x)-truth(x))))
        self.assertTrue(np.all(gp.predict(query)[1]>0))

    def test_information_is_invariant_to_a_known_deterministic_mean(self):
        mean=prior_fixture().plane('x')
        x=np.array([[.1,.2],[.4,.5],[.8,.9]])
        residual=np.array([.01,-.01,.02]);noise=np.full(3,.003)
        parameters=np.log([1.,.4,.4])
        models=[GaussianProcess(x,residual,noise,parameters=parameters),
                PhysicsMeanGaussianProcess(x,mean(x)+residual,noise,parameters=parameters,prior_mean=mean)]
        supports=[np.array([[.2,.3],[.7,.8]])]*4
        outputs=[np.array([u]) for u in (.2,.3,.6,.8)]
        query=np.array([[.15,.35],[.55,.65]])
        information=[]
        for model in models:
            paths=[{'x':p} for p in model.sample_paths(4,64,17)]
            information.append(OutputInformation({'x':model},paths,outputs,supports,
                                                  neighbors=1,noise_std_mm=.003))
        np.testing.assert_allclose(information[0](query),information[1](query),rtol=1e-10,atol=1e-12)

    def test_core_with_both_planes_both_monitors_and_embedded_prior_replay(self):
        prior=prior_fixture('xy')
        config=Config(seed=12,query_budget=14,posterior_samples=4,features=64,search_points=8,
            local_starts=1,local_iterations=8,path_support=8,output_neighbors=2,gp_restarts=1,gp_iterations=20,
            information_qmc_samples=32,model_mode='physics_mean',ict1=ChargeLimit(.5,.01),ict2=ChargeLimit(.4,.01))
        objective=ScanObjective(prior.domain,transport,transport_id='reference')
        with self.assertRaises(ValueError):MultipointBAX(prior.domain,objective,config)
        with self.assertRaises(ValueError):MultipointBAX(prior.domain,objective,replace(config,model_mode='ordinary'),physics_prior=prior)
        core=MultipointBAX(prior.domain,objective,config,physics_prior=prior)
        for i in range(10):
            suggestion=core.propose()
            q=prior.domain.normalize(suggestion.current_a,suggestion.k1)
            widths={p:prior.plane(p)(q)[0] for p in prior.domain.planes}
            core.observe(Observation(str(i),suggestion.current_a,suggestion.k1,widths,
                charges_nc={'ict1':.9-.1*q[0],'ict2':.8+.1*q[0]}))
        prediction=core.recommend()
        self.assertEqual(prediction.status,'predicted')
        self.assertGreaterEqual(prediction.joint_charge_feasibility,.95)
        suggestion=core.propose()
        self.assertEqual(suggestion.status,'ready')
        prediction=core.recommend()  # propose also records inner-search restart points.
        saved=json.loads(json.dumps(core.to_checkpoint()))
        restored=MultipointBAX.from_checkpoint(objective,saved)
        self.assertEqual(restored.physics_prior.fingerprint,prior.fingerprint)
        self.assertEqual(restored.propose(),suggestion)
        self.assertEqual(restored.recommend(),prediction)
        restored._last_suggestion=None
        core._last_suggestion=None
        self.assertEqual(restored.propose(),core.propose())
        changed=copy.deepcopy(saved);changed['physics_prior']['covariance_mks'][0][0]*=1.1
        with self.assertRaises(ValueError):MultipointBAX.from_checkpoint(objective,changed)
        with self.assertRaises(ValueError):MultipointBAX.from_checkpoint(objective,saved,physics_prior=prior_fixture('xy',scale=1.1))
        with self.assertRaises(ValueError):MultipointBAX.from_checkpoint(objective,{**saved,'physics_prior':None})

    def test_paired_benchmark_keeps_initial_data_budget_and_verification_separate(self):
        from scripts.benchmark_emit_multipoint_bax_prior import run_case
        rows=[run_case(seed=7001,mode=mode,target='xy',charges='dual',budget=31)
              for mode in ('ordinary','matched','mismatched')]
        for row in rows:
            self.assertLessEqual(row['measurements'],31)
            self.assertEqual(row['records'][:10],rows[0]['records'][:10])
            observations=row['checkpoint']['observations']
            verification=[r for r in row['records'] if r['phase']=='verification']
            self.assertEqual(len(observations),10)
            self.assertFalse({r['measurement_id'] for r in verification}&{r['measurement_id'] for r in observations})
            self.assertEqual(row['verification_measurements'],21 if row['recommendation']['current_a'] is not None else 0)
            if not row['reference_feasible']:self.assertIsNone(row['relative_regret'])


if __name__=='__main__':unittest.main()
