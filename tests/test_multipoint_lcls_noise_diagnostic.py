"""Post-hoc repeat accounting and physical-kernel invariance."""
import json
import unittest
from unittest.mock import patch

import numpy as np

from scripts import diagnose_emit_multipoint_lcls_noise as diagnostic
from test_multipoint_lcls_benchmark import AnalyticSource
from half_linac.src.apps.emit_measure.algorithms.multipoint_bax.model import GaussianProcess


class NoiseDiagnosticTests(unittest.TestCase):
    def test_independent_capture_merges_coordinates_counts_and_estimates_sd(self):
        source=AnalyticSource()
        points=[[.2]*4,[.8]*4,[.2]*4]
        events=[]
        with patch.object(source,'widths',wraps=source.widths) as model:
            result=diagnostic.capture(source,points,seed=9831,repeats=20,relative_noise=.1,event=events.append)
        self.assertEqual(result['status'],'complete')
        self.assertEqual(result['measurements'],40)
        self.assertEqual(model.call_count,40)
        self.assertEqual(len(events),40)
        self.assertEqual(len({e['measurement_id'] for e in events}),40)
        self.assertEqual(result,diagnostic.capture(source,points,seed=9831,repeats=20,relative_noise=.1))
        for group,report in zip(result['groups'],result['report']['groups']):
            for plane in ('x','y'):
                values=[r['widths_mm'][plane] for r in group['measurements']]
                self.assertEqual(report['std_mm'][plane],float(np.std(values,ddof=1)))
                self.assertTrue(all(set(r)=={'measurement_id','widths_mm'} for r in group['measurements']))
        json.dumps(result,allow_nan=False)

    def test_invalid_capture_is_retained_and_machine_usage_rejected(self):
        source=AnalyticSource()
        with patch.object(source,'widths',side_effect=lambda x:np.full((len(x),2),np.nan)):
            result=diagnostic.capture(source,[[.5]*4],seed=1,repeats=10,relative_noise=.1)
        self.assertEqual(result['status'],'failed')
        self.assertEqual(result['measurements'],10)
        self.assertEqual(len(result['groups'][0]['measurements']),10)
        json.dumps(result,allow_nan=False)
        with patch.object(source,'usage','machine'),patch.object(source,'widths',side_effect=AssertionError('No reads')):
            with self.assertRaises(ValueError):
                diagnostic.capture(source,[[.5]*4],seed=1,repeats=10,relative_noise=.1)
        with self.assertRaises(ValueError):
            diagnostic.capture(source,[[1.1]*4],seed=1,repeats=10,relative_noise=.1)

    def test_changing_noise_preserves_frozen_kernel_in_physical_units(self):
        points=np.linspace(0,1,12)[:,None]
        widths=.2+.05*np.sin(points[:,0]*3)
        original=GaussianProcess(points,widths,np.full(12,.2),parameters=np.log([.7,.3]))
        clone=diagnostic.refit(original,widths,np.full(12,.002),seed=1,frozen_kernel=True)
        self.assertNotEqual(original.scale,clone.scale)
        self.assertAlmostEqual(original.scale*original.amplitude,clone.scale*clone.amplitude)
        np.testing.assert_allclose(original.scale**2*original.kernel(points,points),
            clone.scale**2*clone.kernel(points,points),rtol=1e-13)
        # The observation likelihood changes even though the prior kernel does not.
        self.assertLess(clone.predict([[.5]])[1][0],original.predict([[.5]])[1][0])
        np.testing.assert_array_equal(original.x,clone.x)
        np.testing.assert_allclose(clone.offset+clone.scale*clone.y,widths,rtol=1e-14)

    def test_same_noise_reproduces_archived_predictions_and_paths(self):
        points=np.linspace(0,1,12)[:,None]
        widths=.2+.05*np.sin(points[:,0]*3)
        noise=np.full(12,.02)
        original=GaussianProcess(points,widths,noise,parameters=np.log([.7,.3]))
        clone=diagnostic.refit(original,widths,noise,seed=1,frozen_kernel=True)
        for a,b in zip(original.predict(points),clone.predict(points)):
            np.testing.assert_array_equal(a,b)
        for a,b in zip(original.sample_paths(4,64,12),clone.sample_paths(4,64,12)):
            np.testing.assert_array_equal(a(points),b(points))


if __name__=='__main__':
    unittest.main()
