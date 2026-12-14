"""Offline noise model: Gaussian repeat moments, serialization and held-out gates."""
from copy import deepcopy
import json
import unittest

import numpy as np

from scripts import validate_emit_multipoint_noise_model as validation
from test_multipoint_lcls_benchmark import AnalyticSource
from half_linac.src.apps.emit_measure.algorithms.multipoint_bax.lcls_noise import capture_noise
from half_linac.src.apps.emit_measure.algorithms.multipoint_bax.types import fingerprint


class NoiseModelTests(unittest.TestCase):
    def test_log_sd_moments_against_independent_normal_samples(self):
        samples=np.random.default_rng(42).normal(size=(50000,20))*.17
        log_sd=np.log(np.std(samples,axis=1,ddof=1)/.17)
        bias,variance=validation.repeat_log_moments(20)
        self.assertAlmostEqual(float(log_sd.mean()),float(bias),delta=.002)
        self.assertAlmostEqual(float(log_sd.var()),float(variance),delta=.001)
        with self.assertRaises(ValueError):validation.repeat_log_moments([3])

    def test_reload_exact_and_heldout_validation_does_not_refit(self):
        source=AnalyticSource()
        training=capture_noise(source,relative_noise=.1,seed=101,groups=8,repeats=20)
        heldout=capture_noise(source,relative_noise=.1,seed=102,groups=8,repeats=20)
        model=validation.LogNoiseModel(training,seed=19)
        frozen=json.loads(json.dumps(model.to_dict()))
        restored=validation.LogNoiseModel.from_dict(frozen)
        coordinates=np.array([g['coordinate'] for g in heldout['groups']])
        for plane in ('x','y'):
            for key,value in model.predict(coordinates)[plane].items():
                np.testing.assert_array_equal(value,restored.predict(coordinates)[plane][key])
        report=validation.validate(model,heldout,seed=12)
        self.assertEqual(model.to_dict(),frozen)
        self.assertEqual(report['validation_fingerprint'],fingerprint(heldout))
        self.assertEqual(report,validation.validate(restored,heldout,seed=12))
        json.dumps(report,allow_nan=False)
        for points in ([[1.1,.5,.5,.5]], [[np.nan]*4], [[.5]*3]):
            with self.assertRaises(ValueError):model.predict(points)

    def test_overlap_reused_stream_bad_report_and_machine_artifact_rejected(self):
        source=AnalyticSource()
        training=capture_noise(source,relative_noise=.1,seed=101,groups=8,repeats=20)
        heldout=capture_noise(source,relative_noise=.1,seed=102,groups=8,repeats=20)
        model=validation.LogNoiseModel(training,seed=19)
        with self.assertRaisesRegex(ValueError,'overlap'):
            validation.validate(model,training,seed=12)
        bad=deepcopy(heldout);bad['noise_seed']=training['noise_seed']
        with self.assertRaisesRegex(ValueError,'independent'):
            validation.validate(model,bad,seed=12)
        bad=deepcopy(heldout);bad['report']['noise_std_mm']*=2
        with self.assertRaisesRegex(ValueError,'raw'):
            validation.validate(model,bad,seed=12)
        bad=model.to_dict();bad['usage']='machine'
        with self.assertRaises(ValueError):validation.LogNoiseModel.from_dict(bad)
        bad=deepcopy(training);bad['usage']='machine'
        with self.assertRaises(ValueError):validation.LogNoiseModel(bad,seed=1)

    def test_acceptance_rejects_biased_or_vacuously_wide_predictions(self):
        sigma=.02
        sd=np.std(np.random.default_rng(19).normal(size=(128,20))*sigma,axis=1,ddof=1)
        report=dict(groups=[dict(repeats=20,std_mm={'x':float(s),'y':float(s)}) for s in sd])
        def predict(mean,variance):
            return {p:dict(log_std_mean=np.full(128,mean),log_std_variance=np.full(128,variance),
                           noise_std_mm=np.full(128,np.exp(mean+variance))) for p in ('x','y')}
        self.assertTrue(validation.assess(predict(np.log(sigma),0),report,seed=1,gates=validation.GATES)['passed'])
        self.assertFalse(validation.assess(predict(np.log(sigma/10),0),report,seed=1,gates=validation.GATES)['passed'])
        wide=validation.assess(predict(np.log(sigma)-4,4),report,seed=1,gates=validation.GATES)
        self.assertFalse(wide['passed'])
        self.assertGreater(wide['planes']['x']['median_interval_ratio'],validation.GATES['maximum_median_interval_ratio'])


if __name__=='__main__':
    unittest.main()
