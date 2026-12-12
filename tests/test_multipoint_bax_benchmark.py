"""Measurement accounting and evaluator isolation in the offline benchmark."""
from dataclasses import asdict
import unittest

from repo_bootstrap import ensure_repo_import_path
ensure_repo_import_path(__file__)
from half_linac.src.apps.emit_measure.algorithms.multipoint_bax import Config
from half_linac.src.apps.emit_measure.algorithms.multipoint_bax.benchmark import run_case


class BenchmarkTests(unittest.TestCase):
    def test_comparators_account_for_full_verification_and_share_initial_data(self):
        config=Config(query_budget=24,posterior_samples=4,features=32,search_points=8,local_starts=1,
                      local_iterations=4,virtual_scan_points=5,path_support=5,output_neighbors=2,gp_restarts=1)
        results={method:run_case(case='interior',noise_std_mm=.002,seed=0,method=method,
                                config=asdict(config),dimension=1) for method in ['bax','random','bo']}
        for method,result in results.items():
            self.assertLessEqual(result['measurements'],24)
            self.assertEqual(len(result['records']),result['measurements'])
            self.assertEqual(result['verification_measurements'],5)
            self.assertIsNotNone(result['verified_emittance'])
        for first,second in zip(results['bax']['records'][:10],results['random']['records'][:10]):
            for field in ['current_a','k1','widths_mm']:self.assertEqual(first[field],second[field])
        self.assertEqual(results['bo']['measurements'],20)
        for method in ['bax','random']:
            trained=results[method]['checkpoint']['observations']
            self.assertEqual(len(trained),results[method]['measurements']-5)
            self.assertTrue(all('reference_emittance' not in o for o in trained))


if __name__=='__main__':unittest.main()
