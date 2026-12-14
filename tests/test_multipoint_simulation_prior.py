"""Simulator-width means: independent interpolation checks, artifacts and execution."""
from dataclasses import asdict, replace
import copy
import itertools
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

import numpy as np

from repo_bootstrap import ensure_repo_import_path
ensure_repo_import_path(__file__)
from half_linac.src.apps.emit_measure.algorithms.multipoint_bax import (
    Config, Domain, FrozenSimulationPrior, MultipointBAX, Observation, ScanObjective, ChargeLimit, load_physics_prior,
)
from half_linac.src.apps.emit_measure.algorithms.multipoint_bax.physics_prior import PhysicsMeanGaussianProcess
from half_linac.src.apps.emit_measure.algorithms.multipoint_bax.benchmark import transport
from half_linac.src.apps.emit_measure.multipoint_simulation_prior_builder import (
    EXPORT_SCHEMA, UNITS, build_simulation_prior_from_export,
)


def example_export():
    domain = Domain((1.,), (3.,), (-2., 2.), 50., 'xy')
    axes = [[0., .5, 1.], [0., .5, 1.]]
    def widths(u, k):
        return {'x': 1 + .2*u + .3*k + .1*u*k, 'y': .8 + .1*u + .2*k}
    return dict(schema=EXPORT_SCHEMA, units=UNITS, domain=asdict(domain),
        identity=dict(machine_id='synthetic_example', variables=['S'], quad='Q', screen='P',
                      model_id='synthetic-bilinear', source='Analytic test only; not IMPACT-T data'),
        simulation=dict(purpose='pre_optimization_simulation', source='Declared analytic test function'),
        width_definition=dict(method='Gaussian fit', processing='Synthetic Gaussian projection widths'),
        axes_normalized=axes,
        widths_mm={p: [[widths(u, k)[p] for k in axes[1]] for u in axes[0]] for p in domain.planes},
        validation=[dict(current_a=[1+2*u], k1=-2+4*k, widths_mm=widths(u, k))
                    for u, k in itertools.product((.125, .375, .625, .875), repeat=2)])


class SimulationPriorTests(unittest.TestCase):
    def test_continuous_values_and_gradients_against_multiaffine_formula_in_six_dimensions(self):
        domain = Domain((0.,)*5, (1.,)*5, (-1., 1.), 50.)
        axes = [[0., .3, 1.]]*6
        mesh = np.stack(np.meshgrid(*axes, indexing='ij'), axis=-1)
        def value(x):
            return 1 + np.sum(x*np.arange(1, 7), axis=-1) + .2*x[..., 0]*x[..., 5]
        prior = FrozenSimulationPrior(domain, axes, {'x': value(mesh)}, model_id='analytic',
            provenance={'source': 'test'}, width_definition={'method': 'RMS moments', 'processing': 'analytic test'})
        points = np.vstack([np.zeros(6), np.ones(6), np.full(6, .3), np.random.default_rng(12).uniform(size=(20, 6))])
        actual, gradient = prior.plane('x').value_gradient(points)
        expected_gradient = np.tile(np.arange(1, 7, dtype=float), (len(points), 1))
        expected_gradient[:, 0] += .2*points[:, 5]
        expected_gradient[:, 5] += .2*points[:, 0]
        np.testing.assert_allclose(actual, value(points), rtol=1e-13)
        np.testing.assert_allclose(gradient, expected_gradient, atol=1e-12)
        with self.assertRaises(ValueError): prior.plane('x')([1.001]*6)
        with self.assertRaises(ValueError): prior.plane('x')(np.zeros((2, 2, 6)))

    def test_build_validates_holdouts_and_preserves_artifact_identity(self):
        export = example_export()
        prior, report = build_simulation_prior_from_export(export)
        self.assertEqual(report['interpolation_validation']['covered_cells'], 4)
        loaded = load_physics_prior(json.loads(json.dumps(prior.to_dict())))
        self.assertEqual(prior.fingerprint, loaded.fingerprint)
        export['widths_mm']['x'][0][0] = 500.
        self.assertEqual(prior.plane('x')([0., 0.])[0], 1.)
        bad = []
        d = example_export(); d['validation'][0] = d['validation'][1]; bad.append(d)
        d = example_export(); d['validation'][0].update(current_a=[1.], k1=-2.); bad.append(d)
        d = example_export(); d['validation'][0]['widths_mm']['x'] *= 1.1; bad.append(d)
        d = example_export(); d['widths_mm']['x'][0][0] = 0.; bad.append(d)
        d = example_export(); d['units'] = {**UNITS, 'screen_width': 'm'}; bad.append(d)
        d = example_export(); d['width_definition']['method'] = 'unknown'; bad.append(d)
        d = example_export(); d['simulation']['purpose'] = 'final_verification'; bad.append(d)
        d = example_export(); d['axes_normalized'][0] = [0., 0., 1.]; bad.append(d)
        for d in bad:
            with self.subTest(export=d), self.assertRaises(ValueError): build_simulation_prior_from_export(d)
        altered = prior.to_dict(); altered['unit'] = 'm'
        with self.assertRaises(ValueError): load_physics_prior(altered)

    def test_residual_learning_and_path_gradients(self):
        prior, _ = build_simulation_prior_from_export(example_export())
        mean = prior.plane('x')
        points = np.array([[.1, .2], [.4, .6], [.8, .7]])
        gp = PhysicsMeanGaussianProcess(points, mean(points)+.1, np.full(3, .001),
            prior_mean=mean, parameters=np.log([1., .4, .4]))
        np.testing.assert_allclose(gp.predict(points)[0], mean(points)+.1, atol=1e-12)
        path = gp.sample_paths(1, 64, 18)[0]
        for j in range(2):
            shift = np.zeros((1, 2)); shift[0, j] = 1e-6
            np.testing.assert_allclose(path.gradient(points)[:, j], (path(points+shift)-path(points-shift))/2e-6,
                                       rtol=1e-5, atol=1e-8)

    def test_dual_charge_core_replay_detects_changed_simulation_grid(self):
        from test_multipoint_bax_physics_prior import prior_fixture
        reference = prior_fixture('xy')
        axes = [np.linspace(0, 1, 17), np.linspace(0, 1, 33)]
        points = np.stack(np.meshgrid(*axes, indexing='ij'), axis=-1).reshape(-1, 2)
        prior = FrozenSimulationPrior(reference.domain, axes,
            {p: reference.plane(p)(points).reshape(17, 33) for p in reference.domain.planes},
            model_id='synthetic-width-grid', provenance={'source': 'analytic test'},
            width_definition=dict(method='RMS moments', processing='Analytic projected RMS'))
        config = Config(seed=12, query_budget=14, posterior_samples=4, features=64, search_points=8,
            local_starts=1, local_iterations=8, path_support=8, output_neighbors=2, gp_restarts=1, gp_iterations=20,
            information_qmc_samples=32, model_mode='physics_mean', ict1=ChargeLimit(.5, .01), ict2=ChargeLimit(.4, .01))
        objective = ScanObjective(prior.domain, transport, transport_id='test')
        core = MultipointBAX(prior.domain, objective, config, physics_prior=prior)
        for i in range(10):
            suggestion = core.propose()
            q = prior.domain.normalize(suggestion.current_a, suggestion.k1)
            core.observe(Observation(str(i), suggestion.current_a, suggestion.k1,
                {p: prior.plane(p)(q)[0] for p in prior.domain.planes}, charges_nc={'ict1': .9, 'ict2': .8}))
        self.assertEqual(core.propose().status, 'ready')
        saved = core.to_checkpoint()
        restored = MultipointBAX.from_checkpoint(objective, saved)
        self.assertEqual(restored.to_checkpoint(), saved)
        self.assertEqual(restored.propose(), core.propose())
        self.assertEqual(restored.recommend(), core.recommend())
        changed = copy.deepcopy(saved); changed['physics_prior']['widths_mm']['x'][0][0] *= 1.01
        with self.assertRaisesRegex(ValueError, 'prior'): MultipointBAX.from_checkpoint(objective, changed)

    def test_cli_exports_complete_source_and_refuses_overwrite(self):
        with tempfile.TemporaryDirectory() as tmp:
            source, out = Path(tmp)/'input.json', Path(tmp)/'bundle'
            source.write_text(json.dumps(example_export()))
            cmd = [sys.executable, '-B', 'scripts/build_emit_multipoint_prior.py', str(source), '--output', str(out)]
            result = subprocess.run(cmd, capture_output=True, text=True)
            self.assertEqual(result.returncode, 0, result.stderr)
            self.assertEqual(json.loads((out/'simulation_export.json').read_text()), json.loads(source.read_text()))
            prior = load_physics_prior(json.loads((out/'prior.json').read_text()))
            self.assertEqual(prior.fingerprint, json.loads((out/'report.json').read_text())['prior_fingerprint'])
            self.assertNotEqual(subprocess.run(cmd, capture_output=True).returncode, 0)

    def test_real_factory_noise_and_actions_reject_simulation_before_device_io(self):
        from test_multipoint_framework import FrameworkTests
        from half_linac.src.apps.emit_measure.multipoint_framework import build_noise_capture
        from half_linac.src.apps.emit_measure.multipoint_workflow import MultipointExperiment
        from scripts.benchmark_emit_multipoint_bax_prior import frozen_prior
        f = FrameworkTests(); f.setUp(); self.addCleanup(f.doCleanups)
        reference = frozen_prior(f.machine.domain, 'matched')
        axes = [np.linspace(0, 1, 17), np.linspace(0, 1, 33)]
        points = np.stack(np.meshgrid(*axes, indexing='ij'), axis=-1).reshape(-1, 2)
        prior = FrozenSimulationPrior(reference.domain, axes,
            {p: reference.plane(p)(points).reshape(17, 33) for p in reference.domain.planes},
            model_id='synthetic-width-grid', width_definition=dict(method='Gaussian fit', processing='Test'),
            provenance=dict(source='Test only'))
        f.paras.defer_measurement_prepare = True
        with self.assertRaisesRegex(ValueError, 'offline algorithm tests only'):
            f.build(physics_prior=prior)
        with self.assertRaisesRegex(ValueError, 'offline algorithm tests only'):
            build_noise_capture(f.paras, f.variables, f.directory, physics_prior=prior)
        config = replace(f.experiment.config, numerical=replace(f.experiment.config.numerical, model_mode='physics_mean'))
        workflow = MultipointExperiment(config, f.experiment.objective, f.machine, f.directory, physics_prior=prior)
        with self.assertRaisesRegex(ValueError, 'offline algorithm tests only'): workflow.run()
        with self.assertRaisesRegex(ValueError, 'offline algorithm tests only'): workflow.manual_move(apply_verified=True)
        self.assertFalse(f.fixture.reads or f.fixture.writes)
        # The scope restriction must never prevent restoration of owned devices.
        workflow.initial = f.machine.snapshot()
        result = workflow.manual_move(apply_verified=False)
        self.assertEqual(result['restoration_status'], 'succeeded')

    def test_offline_simulation_workflow_keeps_dual_constraints_and_reload(self):
        from test_multipoint_workflow import WorkflowTests
        from half_linac.src.apps.emit_measure.multipoint_workflow import MultipointExperiment
        f = WorkflowTests(); f.setUp(); self.addCleanup(f.doCleanups)
        workflow, machine = f.make(target='xy')
        reference = workflow.physics_prior
        axes = [np.linspace(0, 1, 17), np.linspace(0, 1, 33)]
        points = np.stack(np.meshgrid(*axes, indexing='ij'), axis=-1).reshape(-1, 2)
        workflow.physics_prior = FrozenSimulationPrior(reference.domain, axes,
            {p: reference.plane(p)(points).reshape(17, 33) for p in reference.domain.planes},
            model_id='synthetic-width-grid', provenance=dict(source='Analytic fixture', usage='algorithm_test_only'),
            width_definition=dict(method='Gaussian fit', processing='Synthetic images'))
        result = workflow.run()
        self.assertEqual(result['status'], 'completed', result['error'])
        self.assertEqual(result['restoration_status'], 'succeeded')
        self.assertEqual(set(workflow.core.charge_limits), {'ict1', 'ict2'})
        restored = MultipointExperiment.load(workflow.config, workflow.objective, machine, workflow.run_dir)
        self.assertEqual(restored.core.to_checkpoint(), workflow.core.to_checkpoint())
