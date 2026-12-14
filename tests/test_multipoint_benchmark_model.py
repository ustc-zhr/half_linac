"""Physical coordinates and evaluation separation in injected offline models."""
from dataclasses import replace
import unittest
from unittest.mock import Mock, patch

import numpy as np

from scripts import benchmark_emit_multipoint_bax_prior as benchmark
from scripts.emit_multipoint_benchmark_model import OfflineBenchmarkModel
from half_linac.src.apps.emit_measure.algorithms.multipoint_bax import FrozenSimulationPrior


def fixture():
    domain=benchmark.Domain((4.,-2.),(5.,-1.),(-2.,2.),80.,'xy')

    def widths(current,k1,planes):
        u,v=current[0]-4,current[1]+2
        result={}
        for p in planes:
            a=1+(-1 if p=='x' else 1)*k1
            scale=(1+.2*u+.1*v) if p=='x' else (1+.1*u+.2*v)
            result[p]=1000*np.sqrt(scale*(4e-8*a*a+3e-8))
        return result

    def prior(mode,nodes):
        axes=[np.array([0.,1.])]*3
        grid=np.array(list(np.ndindex(2,2,2)),float)
        values={p:[] for p in domain.planes}
        for row in grid:
            current,k1=domain.physical(row)
            for p,value in widths(current,np.array([k1]),domain.planes).items():
                values[p].append(value[0])
        return FrozenSimulationPrior(domain,axes,{p:np.array(v).reshape(2,2,2) for p,v in values.items()},
            model_id='offline-interface-fixture',provenance={'usage':'algorithm_test_only'},
            width_definition={'method':'RMS moments','processing':'Analytic covariance fixture'})

    return OfflineBenchmarkModel(domain=domain,widths=widths,
        charges=lambda c:{'ict1':.41+.02*(c[0]-4),'ict2':.25-.02*(c[1]+2)},
        transport=benchmark.transport,transport_id='fixture-thin-lens',initial_current=(4.3,-1.7),
        noise_std_mm=1e-6,charge_limits={'ict1':benchmark.ChargeLimit(.4,1e-6),
                                      'ict2':benchmark.ChargeLimit(.24,1e-6)},
        provenance={'usage':'algorithm_test_only','model_id':'nonunit-two-current-fixture'},
        prior_factory=prior,native_emittance=lambda current:.4+.01*(current[0]-4),
        source_costs={'prior_queries':8,'independent_validation_queries':6})


class OfflineModelTests(unittest.TestCase):
    def test_consbo_uses_physical_domain_and_unknown_optimum_stays_unknown(self):
        model=fixture()
        with patch.object(benchmark,'synthetic_model',side_effect=AssertionError('Synthetic fallback')):
            row=benchmark.run_case(seed=7001,mode='consbo',target='xy',charges='dual',budget=84,model=model)
        self.assertEqual(row['measurements'],84)
        self.assertEqual(row['verification_measurements'],21)
        self.assertEqual(tuple(row['search_scans'][0]['current_a']),model.initial_current)
        self.assertEqual(row['domain']['energy_mev'],80.)
        self.assertEqual(row['transport_id'],model.transport_id)
        self.assertIsNone(row['checkpoint'])
        self.assertEqual(row['config']['noise_std_mm'],1e-6)
        self.assertEqual(row['config']['ict1']['minimum_nc'],.4)
        self.assertEqual(row['config']['ict2']['minimum_nc'],.24)
        self.assertEqual(row['model']['source_costs'],model.source_costs)
        self.assertFalse(row['model']['reference_optimum_known'])
        self.assertIsNone(row['reference_optimum'])
        self.assertIsNone(row['relative_regret'])
        current=row['recommendation']['current_a']
        self.assertAlmostEqual(row['native_reference_emittance'],model.native_emittance(current))
        self.assertIsNotNone(row['reference_emittance'])
        for observation in row['records']:
            model.domain.normalize(observation['current_a'],observation['k1'])
        search={r['measurement_id'] for r in row['records'] if r['phase']=='search'}
        held={r['measurement_id'] for r in row['records'] if r['phase']=='verification'}
        self.assertFalse(search & held)

    def test_baseline_and_prior_keep_same_initial_measurements(self):
        model=fixture()
        factory=Mock(wraps=model.prior_factory)
        model=replace(model,prior_factory=factory)
        settings=dict(seed=7101,target='xy',charges='dual',budget=31,protocol='paper_v5_adapted',model=model)
        ordinary=benchmark.run_case(mode='ordinary',**settings)
        factory.assert_not_called()
        enhanced=benchmark.run_case(mode='matched',**settings)
        factory.assert_called_once_with('matched',17)
        self.assertEqual(ordinary['records'][:10],enhanced['records'][:10])
        self.assertIsNone(ordinary['checkpoint']['physics_prior'])
        self.assertEqual(enhanced['checkpoint']['physics_prior']['kind'],FrozenSimulationPrior.kind)
        for row in (ordinary,enhanced):
            self.assertLessEqual(row['measurements'],31)
            self.assertEqual(len(row['checkpoint']['observations']),10)
            self.assertIsNone(row['reference_optimum'])

    def test_adaptive_evaluator_converts_all_current_coordinates(self):
        model=fixture()
        row=benchmark.run_case(seed=7101,mode='consbo',target='xy',charges='dual',budget=120,
            protocol='paper_v5_adapted',measurement_scan='adaptive_pyemittance',model=model)
        self.assertEqual(row['measurements'],120)
        self.assertEqual(row['verification_measurements'],30)
        self.assertIsNotNone(row['reference_emittance'])
        self.assertEqual(tuple(row['search_scans'][0]['current_a']),model.initial_current)
        for point in row['records']:
            model.domain.normalize(point['current_a'],point['k1'])

    def test_bad_contracts_fail_before_measurements(self):
        model=fixture()
        widths=Mock(wraps=model.widths)
        for changes in ({'prior_factory':None},{'prior_factory':lambda mode,nodes:None}):
            with self.subTest(changes=changes),self.assertRaises(ValueError):
                benchmark.run_case(seed=0,mode='matched',target='xy',charges='dual',budget=31,
                                   model=replace(model,widths=widths,**changes))
        widths.assert_not_called()
        with self.assertRaises(ValueError):
            replace(model,provenance={'model_id':'not-marked-offline'})
        with self.assertRaises(ValueError):
            replace(model,initial_current=(.5,.5))
        with self.assertRaises(ValueError):
            replace(model,widths=lambda c,k,p:{'x':np.ones(1)}).width_values((4.5,-1.5),[-1,1],('x','y'))
        with self.assertRaises(ValueError):
            replace(model,charges=lambda c:{'ict1':np.nan,'ict2':.3}).charge_values((4.5,-1.5),('ict1','ict2'))


if __name__=='__main__':
    unittest.main()
