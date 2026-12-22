"""Actual optimization dialog and QThread lifecycle; no live PV access."""
from dataclasses import replace
import json
from pathlib import Path
from threading import Event
import time
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

import numpy as np
import test_emit_optimization_gui as gui
import test_multipoint_framework as framework_tests
from PyQt5.QtCore import Qt, QTimer
from PyQt5.QtWidgets import QDialog, QFileDialog, QMessageBox
from half_linac.src.apps.emit_measure import multipoint_page as page_module
from half_linac.src.apps.emit_measure.algorithms.multipoint_bax import Domain
from half_linac.src.apps.emit_measure.multipoint_framework import (
    build_multipoint_experiment, build_noise_capture, load_multipoint_experiment,
)
from half_linac.src.apps.emit_measure.optimization_gui import OptimizationDialog
from half_linac.src.shared.machine_profile import load_app_context
from scripts.compare_emit_multipoint_experiments import compare_runs


class ContinuousPageTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        gui.DialogTests.setUpClass()
        cls.app = gui.DialogTests.app

    cleanup = gui.DialogTests.cleanup
    pump = gui.DialogTests.pump

    def setUp(self):
        gui.DialogTests.setUp(self)
        self.dialog.tabs.setCurrentIndex(2)
        self.page = self.dialog.multipoint_page

    def real_dialog(self):
        context = load_app_context('emit_measure', machine_id='half', control_backend='real')
        self.dialog.close()
        self.host.app_context, self.host.machine_profile, self.host.machine_type = context, context.profile, 'real'
        self.dialog = OptimizationDialog(self.host)
        self.host.optimization_dialog = self.dialog
        self.dialog.tabs.setCurrentIndex(2)
        self.page = self.dialog.multipoint_page

    def fixture(self):
        fixture = framework_tests.FrameworkTests()
        fixture.setUp(); self.addCleanup(fixture.doCleanups)
        return fixture

    def test_vm_boundary_and_independent_model_charge_controls(self):
        self.assertFalse(self.page.recommendation_review.isChecked())
        self.assertFalse(self.dialog.start_button.isEnabled())
        self.assertFalse(self.dialog.plane.isVisible())
        self.assertFalse(self.page.ict2_enabled.isEnabled())
        self.page.ict1_enabled.setChecked(True)
        self.assertTrue(self.page.ict2_enabled.isEnabled())
        self.page.ict2_enabled.setChecked(True)
        self.assertTrue(self.page.ict2_limit.isEnabled())
        self.page.ict1_enabled.setChecked(False)
        self.assertFalse(self.page.ict2_enabled.isChecked())
        self.page.model.setCurrentIndex(1)
        self.assertFalse(self.page.prior_path.isHidden())
        self.page.model.setCurrentIndex(0)
        self.assertFalse(self.page.prior_path.isHidden())
        self.assertEqual(self.page.prior_button.text(), 'Load conditions…')
        self.dialog.tabs.setCurrentIndex(1)
        self.assertTrue(self.dialog.info_active())
        self.assertIsNot(self.page, self.dialog.infobax_page)
        gui.main.epics.caput.assert_not_called()

    def test_start_button_passes_both_constraints_and_joint_target(self):
        self.real_dialog()
        f = self.fixture()
        self.page.ict1_enabled.setChecked(True); self.page.ict2_enabled.setChecked(True)
        self.page.ict1_limit.minimum.setText('.8'); self.page.ict2_limit.minimum.setText('.7')
        self.page.target.setCurrentIndex(2)
        self.page.protocol.setCurrentIndex(1)
        self.page.recommendation_review.setChecked(True)
        self.page.budget.setValue(50)
        with patch.object(self.dialog, 'selected_variables', return_value=f.variables), \
             patch.object(self.host, 'optimization_parameters', return_value=f.paras), \
             patch.object(self.page, 'launch') as launch, patch.object(self.page, 'show_error') as error:
            self.dialog.start_button.click()
        error.assert_not_called()
        worker = launch.call_args.args[0]
        self.assertEqual(self.page.directory.parent.parts[-2:], ('optimization', 'continuous_bax'))
        self.assertIn('_bax_', self.page.directory.name)
        self.assertEqual(worker.arguments['target'], 'xy')
        self.assertEqual(worker.arguments['ict1_constraint'].element_id, 'ICT01')
        self.assertEqual(worker.arguments['ict2_constraint'].element_id, 'ICT02')
        self.assertEqual(worker.arguments['numerical'].query_budget, 50)
        self.assertFalse(worker.arguments['numerical'].weighted_queries)
        self.assertEqual(worker.arguments['numerical'].initial_design, 'random')
        self.assertEqual(worker.arguments['numerical'].width_noise_mode, 'fixed')
        self.assertEqual(worker.arguments['numerical'].scan_backend, 'adaptive_pyemittance')
        self.assertEqual(worker.arguments['numerical'].recommendation_review_samples, 256)
        self.assertEqual(worker.arguments['numerical'].recommendation_review_features, 2048)
        self.assertEqual(worker.arguments['measurement_scan'],'fixed')
        self.assertFalse(f.fixture.writes)

    def test_query_strategy_d_passes_weights_and_describes_enabled_monitors(self):
        self.check_weighted_strategy('D', .15)

    def test_query_strategy_e_passes_weights_and_describes_enabled_monitors(self):
        self.check_weighted_strategy('E', .01)

    def check_weighted_strategy(self, key, floor):
        self.real_dialog()
        f = self.fixture()
        frames = self.page.raw_frame_policy
        self.assertEqual(frames.currentData(), 'scans')
        frames.setCurrentIndex(frames.findData('none'))
        strategy = self.page.query_strategy
        self.assertEqual(strategy.currentData(), 'A')
        self.assertEqual(strategy.count(), 3)
        strategy.setCurrentIndex(strategy.findData(key))
        self.assertIn(f'{floor:.0%}', strategy.currentText())
        self.assertIn(f'{key} only discourages repeats', self.page.note.text())
        self.page.ict1_enabled.setChecked(True)
        self.assertIn('ICT1 limits', self.page.note.text())
        self.page.ict2_enabled.setChecked(True)
        self.assertIn('ICT1 and ICT2', self.page.note.text())
        self.page.ict1_limit.minimum.setText('.8')
        self.page.ict2_limit.minimum.setText('.7')
        self.page.budget.setValue(22)
        with patch.object(self.dialog, 'selected_variables', return_value=f.variables), \
             patch.object(self.host, 'optimization_parameters', return_value=f.paras), \
             patch.object(self.page, 'launch') as launch, patch.object(self.page, 'show_error') as error:
            self.dialog.start_button.click()
        error.assert_not_called()
        options = launch.call_args.args[0].arguments
        self.assertEqual(options['raw_frame_policy'], 'none')
        settings = options['numerical']
        self.assertEqual(settings.feasibility_weight_floor, floor)
        self.assertTrue(settings.penalize_repeats)
        self.assertEqual(settings.minimum_feasibility_probability, .95)
        self.assertEqual(settings.scan_backend, 'fixed')
        self.assertEqual(options['ict1_constraint'].minimum_nc, .8)
        self.assertEqual(options['ict2_constraint'].minimum_nc, .7)
        # Keep the test model small and exercise archive creation with injected I/O only.
        f.config = replace(f.config, feasibility_weight_floor=settings.feasibility_weight_floor,
                           penalize_repeats=settings.penalize_repeats)
        f.options['charge_samplers'] = f.machine.samplers
        workflow = f.build(ict1_constraint=options['ict1_constraint'], ict2_constraint=options['ict2_constraint'],
                           raw_frame_policy=options['raw_frame_policy'])
        workflow.request_pause()
        self.assertEqual(workflow.run()['status'], 'paused')
        before = workflow.path.read_bytes()
        strategy.setCurrentIndex(strategy.findData('A'))
        frames.setCurrentIndex(frames.findData('all'))
        self.page.open_archive(workflow.path)
        self.assertEqual(frames.currentData(), 'none')
        self.assertFalse(frames.isEnabled())
        self.assertEqual(strategy.currentData(), key)
        self.assertFalse(strategy.isEnabled())
        self.assertIn(strategy.currentText(), self.page.summary.text())
        with patch.object(self.page, 'launch') as launch:
            self.dialog.start_button.click()
        self.assertTrue(launch.call_args.args[0].resume)
        self.assertEqual(launch.call_args.args[0].directory, workflow.run_dir)
        self.assertEqual(launch.call_args.args[0].arguments, {})
        self.assertEqual(workflow.path.read_bytes(), before)
        self.assertFalse(f.fixture.reads)
        self.assertFalse(f.fixture.writes)
        def load(context, directory, **kwargs):
            return load_multipoint_experiment(context, directory, machine_options=f.options, **kwargs)

        with patch.object(page_module, 'load_multipoint_experiment', side_effect=load), \
             patch.object(self.host, 'display'):
            self.dialog.start_button.click()
            self.pump(lambda: not self.dialog.busy())
        self.assertEqual(self.page.saved['status'], 'completed', self.page.error)
        core_config = self.page.saved['core']['config']
        self.assertEqual(core_config['feasibility_weight_floor'], floor)
        self.assertTrue(core_config['penalize_repeats'])
        self.assertEqual(set(self.page.workflow.core.charge_limits), {'ict1', 'ict2'})
        self.assertFalse(list(workflow.run_dir.rglob('*.npz')))
        self.assertIsNotNone(self.page.saved['verification_fit'])
        self.page.clear_button.click()
        self.assertEqual(frames.currentData(), 'scans')
        self.assertTrue(frames.isEnabled())
        self.assertEqual(strategy.currentData(), 'A')
        self.assertTrue(strategy.isEnabled())
        gui.main.epics.caput.assert_not_called()

    def test_legacy_and_custom_query_weights_do_not_change_new_choices(self):
        self.real_dialog()
        f = self.fixture()
        f.config = replace(f.config, feasibility_weight_floor=.3)
        workflow = f.build()
        workflow.request_pause()
        workflow.run()
        self.page.open_archive(workflow.path)
        strategy = self.page.query_strategy
        self.assertEqual(strategy.currentData(), 'custom')
        self.assertIn('0.3', strategy.currentText())
        self.assertFalse(strategy.isEnabled())
        self.page.clear_button.click()
        self.assertEqual(strategy.count(), 3)
        strategy.setCurrentIndex(strategy.findData('D'))
        self.page.restore_query_strategy({'model_mode': 'ordinary'})
        self.assertEqual(strategy.currentData(), 'A')
        gui.main.epics.caput.assert_not_called()

    def test_ordinary_start_can_reuse_prior_conditions_without_noise_calibration(self):
        self.real_dialog()
        f = self.fixture()
        prior = f.reference_prior()
        path = f.fixture.directory/'prior.json'
        path.write_text(json.dumps(prior.to_dict()))
        with patch.object(self.page, 'choose_file', return_value=str(path)):
            self.page.prior_button.click()
        self.assertEqual(self.page.model.currentData(), 'ordinary')
        self.assertEqual(self.page.prior_path.text(), str(path))
        with (patch.object(self.dialog, 'selected_variables', return_value=f.variables),
              patch.object(self.host, 'optimization_parameters', return_value=f.paras),
              patch.object(self.page, 'root', return_value=f.fixture.directory),
              patch.object(self.page, 'launch') as launch, patch.object(self.page, 'show_error') as error):
            self.dialog.start_button.click()
            ordinary = launch.call_args.args[0].arguments
            self.assertIsNone(ordinary['physics_prior'])
            self.assertIsNone(ordinary['noise_calibration'])
            self.assertEqual(ordinary['conditions_prior'].fingerprint, prior.fingerprint)
            self.page.start_noise(windows=10, interval_s=0.)
            noise = launch.call_args.args[0].directory
            self.assertEqual(noise.parent, f.fixture.directory / 'optimization' / 'continuous_bax')
            self.assertIn('_noise_', noise.name)
            capture = launch.call_args.args[0].arguments
            self.assertEqual(capture['physics_prior'].fingerprint, prior.fingerprint)
            self.page.model.setCurrentIndex(self.page.model.findData('physics_mean'))
            self.dialog.start_button.click()
            enhanced = launch.call_args.args[0].arguments
            self.assertEqual(enhanced['physics_prior'].fingerprint, prior.fingerprint)
            self.assertIsNone(enhanced['conditions_prior'])
            self.page.model.setCurrentIndex(self.page.model.findData('ordinary'))
            self.page.prior_path.clear()
            self.dialog.start_button.click()
            self.assertIsNone(launch.call_args.args[0].arguments['conditions_prior'])
        error.assert_not_called()
        self.assertFalse(f.fixture.reads)
        self.assertFalse(f.fixture.writes)

    def test_start_displays_prior_scope_mismatch_before_camera_preparation(self):
        self.real_dialog()
        f = self.fixture()
        f.paras.defer_measurement_prepare = True
        artifact = f.reference_prior().to_dict()
        artifact['provenance']['screen'] = 'PRF08'
        path = f.fixture.directory/'wrong_screen.json'
        path.write_text(json.dumps(artifact))
        self.page.model.setCurrentIndex(self.page.model.findData('physics_mean'))
        self.page.prior_path.setText(str(path))
        prepare = Mock(side_effect=AssertionError('The prior mismatch must be detected before preparation'))

        def build(*args, **kwargs):
            return build_multipoint_experiment(*args, prepare=prepare, machine_options=f.options,
                                               backend_factory=f.backend, **kwargs)

        with (patch.object(self.page, 'root', return_value=f.fixture.directory),
              patch.object(self.dialog, 'selected_variables', return_value=f.variables),
              patch.object(self.host, 'optimization_parameters', return_value=f.paras),
              patch.object(page_module, 'build_multipoint_experiment', side_effect=build),
              patch.object(gui.main.epics, 'caget') as read):
            self.dialog.start_button.click()
            self.pump(lambda: not self.dialog.busy())
        prepare.assert_not_called()
        read.assert_not_called()
        self.assertIn('Prior provenance differs from this experiment (screen)', self.dialog.status.text())
        self.assertIsNone(self.page.workflow)
        self.assertFalse(self.host._optimization_locked)
        self.assertFalse(self.page.directory.exists())
        self.assertFalse(f.fixture.reads)
        self.assertFalse(f.fixture.writes)

    def test_paired_trials_from_page_use_one_captured_dual_ict_calibration(self):
        self.real_dialog()
        f = self.fixture()
        injected = f.fixture
        pvs = injected.pvs
        initial_current = 1.6
        injected.values.update({pvs['s']:initial_current,pvs['sr']:initial_current})
        axis = np.linspace(-2.,2.,64)
        x,y = np.meshgrid(axis,axis)

        def read(pv, **kwargs):
            if pv!=pvs['image']:
                return injected.get(pv,**kwargs)
            injected.reads.append(pv)
            injected.images+=1
            u,k1=injected.values[pvs['sr']]/2.,injected.values[pvs['k']]
            scale=1.+2.*(u-.26)**2
            jitter=1.+.004*np.sin(injected.images)
            vx=.04*scale*((1.-k1)**2+1.)*jitter
            vy=.04*scale*((1.+k1)**2+1.)*jitter
            return (1000*np.exp(-x*x/(2.*vx)-y*y/(2.*vy))).ravel()

        charge_override={}
        for name,base in (('ict1',1.),('ict2',.94)):
            def charge_read(name=name,base=base, **kwargs):
                charge=charge_override.get(name,base+.003*np.sin(injected.images))
                return dict(value=charge,timestamp=time.time(),severity=0,status=0)
            f.machine.samplers[name].pv=SimpleNamespace(get_with_metadata=charge_read)
        options=dict(f.options,get=read,charge_samplers=f.machine.samplers)

        def capture(*args, **kwargs):
            return build_noise_capture(*args,machine_options=options,**kwargs)

        def build(*args, **kwargs):
            return build_multipoint_experiment(*args,machine_options=options,backend_factory=f.backend,**kwargs)

        def load(*args, **kwargs):
            return load_multipoint_experiment(*args,machine_options=options,**kwargs)

        def wait_for_confirmation(predicate, expected_error=None):
            deadline=time.monotonic()+60
            while not predicate() and time.monotonic()<deadline:
                self.app.processEvents()
                time.sleep(.005)
            self.app.processEvents()
            self.assertTrue(predicate(),self.dialog.status.text())
            self.assertEqual(self.page.error,expected_error,self.dialog.status.text())

        path = injected.directory/'fixture_prior.json'
        domain = Domain((0.,),(2.,),(-1.,1.),50.,'xy')
        prior = f.reference_prior(domain)
        prior_artifact = prior.to_dict()
        path.write_text(json.dumps(prior_artifact))
        conditions = prior_artifact['provenance']['operating_conditions']
        conditions_path = injected.directory/'operating_conditions.json'
        conditions_path.write_text(json.dumps(conditions))
        with patch.object(self.page,'choose_file',return_value=str(conditions_path)):
            self.page.prior_button.click()
        self.assertEqual(self.page.model.currentData(),'ordinary')
        self.assertEqual(self.page.prior_path.text(),str(conditions_path))
        self.page.target.setCurrentIndex(self.page.target.findData('xy'))
        self.page.protocol.setCurrentIndex(self.page.protocol.findData('paper_v5_matched'))
        self.page.budget.setValue(71)
        self.page.seed.setValue(2)
        self.dialog.solenoid_settle.setValue(0.)
        self.page.ict1_enabled.setChecked(True); self.page.ict2_enabled.setChecked(True)
        self.page.ict1_limit.minimum.setText('.82')
        self.page.ict2_limit.mode.setCurrentIndex(self.page.ict2_limit.mode.findData('retention'))
        self.page.ict2_limit.retention.setValue(85.)
        archives={}
        with (
            patch.object(self.page,'root',return_value=injected.directory),
            patch.object(self.dialog,'selected_variables',return_value=f.variables),
            patch.object(self.host,'optimization_parameters',return_value=f.paras),
            patch.object(self.host,'display'),
            patch.object(page_module,'build_noise_capture',side_effect=capture),
            patch.object(page_module,'build_multipoint_experiment',side_effect=build),
            patch.object(page_module,'load_multipoint_experiment',side_effect=load),
            patch.object(self.page,'show_error') as error,
            patch.object(gui.main.epics,'caget',side_effect=AssertionError('Use injected reads')),
        ):
            self.page.start_noise(windows=10,interval_s=0.)
            wait_for_confirmation(lambda: not self.page.busy())
            self.assertEqual(self.page.worker.result['status'],'completed',self.page.worker.result['error'])
            calibration=self.page.noise_calibration
            self.assertEqual(calibration['report']['window_count'],10)
            self.assertEqual(set(calibration['report']['charge_window_std_nc']),{'ict1','ict2'})
            self.assertEqual(calibration['export']['context']['operating_conditions']['spec'],conditions)
            self.assertFalse(injected.writes)
            for mode in ('ordinary','physics_mean'):
                with self.subTest(mode=mode):
                    injected.images=0
                    self.page.model.setCurrentIndex(self.page.model.findData(mode))
                    self.page.prior_path.setText(str(path if mode=='physics_mean' else conditions_path))
                    self.dialog.start_button.click()
                    wait_for_confirmation(lambda: not self.page.busy())
                    error.assert_not_called()
                    self.assertEqual(self.page.saved['status'],'completed',self.page.saved['error'])
                    self.assertEqual(self.page.saved['restoration_status'],'succeeded')
                    self.assertEqual(self.page.saved['cost']['attempted_points'],71)
                    self.assertTrue(all(s['passed'] for s in self.page.saved['verification_charge'].values()))
                    self.assertTrue(self.page.saved['confirmed_improvement'])
                    self.assertEqual((injected.values[pvs['sr']],injected.values[pvs['k']]),(initial_current,0.))
                    self.assertFalse(self.host._optimization_locked)
                    self.assertEqual(self.page.table.rowCount(),71)
                    self.assertIn('ICT2: baseline',self.page.summary.text())
                    archives[mode]=self.page.directory
                    self.page.clear_button.click()
            if len(archives)!=2:
                return
            calls=(len(injected.reads),len(injected.writes),len(f.maps))
            self.page.open_archive(archives['physics_mean']/'multipoint_experiment.json')
            self.assertEqual(self.page.model.currentData(),'physics_mean')
            self.assertEqual(self.page.protocol.currentData(),'paper_v5_matched')
            self.assertEqual(self.page.noise_calibration,calibration)
            self.assertEqual(self.page.ict2_limit.constraint().retention,.85)
            report=compare_runs(archives['ordinary'],archives['physics_mean'])
            self.assertTrue(report['pairing_passed'],report['pairing_checks'])
            for run in report['runs'].values():
                self.assertEqual(run['points_by_phase'],dict(baseline=30,search=11,verification=30))
            self.assertEqual((len(injected.reads),len(injected.writes),len(f.maps)),calls)

            charge_override['ict2']=.70
            ict2_minimum=report['runs']['physics_mean']['verified_charge']['ict2']['minimum_nc']
            self.assertTrue(self.dialog.apply_button.isEnabled())
            with patch.object(QMessageBox,'exec_',return_value=QMessageBox.Yes):
                self.dialog.apply_button.click()
                wait_for_confirmation(lambda: not self.page.busy(),
                                      expected_error='Applied workpoint failed charge verification · '
                                                     f'ICT2 charge 0.7 nC is below {ict2_minimum:.6g} nC')
            self.assertEqual(self.page.saved['restoration_status'],'succeeded')
            self.assertEqual((injected.values[pvs['sr']],injected.values[pvs['k']]),(initial_current,0.))
            self.assertFalse(self.dialog.apply_button.isEnabled())
            self.assertFalse(self.host._optimization_locked)
            audit=compare_runs(archives['ordinary'],archives['physics_mean'])
            self.assertTrue(audit['pairing_passed'],audit['pairing_checks'])
            self.assertTrue(audit['runs']['physics_mean']['verification_demonstrated_improvement'])
            self.assertFalse(audit['runs']['physics_mean']['confirmed_improvement'])
        gui.main.epics.caput.assert_not_called()

    def test_review_archive_keeps_custom_settings_and_clear_returns_to_default(self):
        self.real_dialog(); f = self.fixture()
        f.config = replace(f.config, recommendation_review_samples=64, recommendation_review_features=512)
        workflow = f.build()
        workflow.request_pause(); workflow.run()
        before = workflow.path.read_bytes()
        self.page.open_archive(workflow.path)
        self.assertTrue(self.page.recommendation_review.isChecked())
        self.assertFalse(self.page.recommendation_review.isEnabled())
        self.assertEqual(self.page.saved['config']['numerical']['recommendation_review_samples'], 64)
        self.assertEqual(self.page.saved['config']['numerical']['recommendation_review_features'], 512)
        with patch.object(self.page, 'launch') as launch, patch.object(self.page, 'show_error') as error:
            self.dialog.start_button.click()
        error.assert_not_called()
        self.assertTrue(launch.call_args.args[0].resume)
        self.assertEqual(launch.call_args.args[0].arguments, {})
        self.assertEqual(workflow.path.read_bytes(), before)
        self.page.clear_archive()
        self.assertFalse(self.page.recommendation_review.isChecked())
        self.assertFalse(f.fixture.reads); self.assertFalse(f.fixture.writes)

    def test_review_rejection_is_visible_and_cannot_be_applied(self):
        self.real_dialog(); f = self.fixture()
        state = f.experiment.payload()
        state.update(status='recommendation_review_failed', restoration_status='succeeded')
        state['recommendation'] = dict(current_a=None, review=dict(passed=False, valid_count=168, samples=256,
            valid_fraction=168/256, minimum_valid_fraction=.75))
        self.page.show_progress(state)
        self.page.update_buttons()
        self.assertIn('Model review: rejected', self.page.summary.text())
        self.assertIn('168/256 valid samples (65.6%; required 75%)', self.page.summary.text())
        self.assertFalse(self.dialog.apply_button.isEnabled())
        self.assertFalse(self.dialog.start_button.isEnabled())
        self.assertTrue(self.page.clear_button.isEnabled())
        self.assertFalse(f.fixture.reads); self.assertFalse(f.fixture.writes)

    def test_verification_summary_distinguishes_scan_mean_and_joint_window_failures(self):
        self.real_dialog()
        f = self.fixture()
        state = f.experiment.payload()
        state['core'] = {'config': {name: {'minimum_nc': .4} for name in ('ict1', 'ict2')}}
        state['baseline_charge'] = {name: {'value': .48} for name in ('ict1', 'ict2')}
        state['verification_charge'] = {name: {'value': .44, 'passed': True} for name in ('ict1', 'ict2')}
        state['records'] = [
            dict(phase=phase, state='observed', current_a=[1.], k1=float(i), charge={
                name: {'value': value, 'status': 'valid' if value is not None else 'invalid'}
                for name, value in zip(('ict1', 'ict2'), values)
            })
            for i, (phase, values) in enumerate([
                ('search', (.35, .35)),
                ('verification', (.42, .42)),
                ('verification', (.38, .39)),
                ('verification', (.42, .39)),
                ('verification', (.38, None)),
            ])
        ]
        self.page.show_progress(state)
        self.assertIn('verification scan mean 0.44 nC (pass)', self.page.summary.text())
        self.assertIn('Verification windows below any ICT minimum: 2/3', self.page.summary.text())
        self.assertFalse(f.fixture.reads); self.assertFalse(f.fixture.writes)

    def test_matched_scan_selection_requires_full_target_budget(self):
        self.real_dialog();f=self.fixture()
        self.page.protocol.setCurrentIndex(self.page.protocol.findData('paper_v5_matched'))
        self.page.target.setCurrentIndex(2)
        self.page.budget.setValue(69)
        with patch.object(self.dialog,'selected_variables',return_value=f.variables), \
             patch.object(self.host,'optimization_parameters',return_value=f.paras), \
             patch.object(self.page,'launch') as launch,patch.object(self.page,'show_error') as error:
            self.dialog.start_button.click()
            launch.assert_not_called()
            self.assertIn('70 points',error.call_args.args[0])
            error.reset_mock();self.page.budget.setValue(70)
            self.dialog.start_button.click()
        error.assert_not_called()
        worker=launch.call_args.args[0]
        self.assertEqual(worker.arguments['measurement_scan'],'adaptive_pyemittance')
        self.assertEqual(worker.arguments['numerical'].scan_backend,'adaptive_pyemittance')
        self.assertFalse(f.fixture.reads);self.assertFalse(f.fixture.writes)

    def test_interrupted_matched_independent_scan_disables_continue(self):
        self.real_dialog();f=self.fixture()
        self.page.saved=f.experiment.payload()
        self.page.saved.update(status='paused',restoration_status='succeeded')
        self.page.saved['config']['measurement_scan']='adaptive_pyemittance'
        self.page.saved['records']=[dict(phase='baseline',state='interrupted')]
        self.page.update_buttons()
        self.assertFalse(self.dialog.start_button.isEnabled())
        self.assertTrue(self.page.clear_button.isEnabled())
        self.assertIn('not retried automatically',self.page.note.text())
        self.page.saved['records'][0]['state']='observed'
        self.page.update_buttons()
        self.assertTrue(self.dialog.start_button.isEnabled())
        self.assertFalse(f.fixture.reads);self.assertFalse(f.fixture.writes)

    def test_matched_archive_restores_protocol_selection_without_io(self):
        from half_linac.src.apps.emit_measure.algorithms.multipoint_bax.profiles import experiment_config
        self.real_dialog();f=self.fixture()
        f.config=experiment_config('paper_v5_adapted',base=f.config,query_budget=54)
        workflow=f.build(measurement_scan='adaptive_pyemittance')
        workflow.request_pause();workflow.run()
        self.page.open_archive(workflow.path)
        self.assertEqual(self.page.protocol.currentData(),'paper_v5_matched')
        self.assertEqual(self.page.saved['config']['measurement_scan'],'adaptive_pyemittance')
        self.assertFalse(self.page.controls.isEnabled())
        self.assertFalse(f.fixture.reads);self.assertFalse(f.fixture.writes)
        gui.main.epics.caput.assert_not_called()

    def test_pause_resume_stop_and_restore_through_real_worker(self):
        self.real_dialog()
        f = self.fixture()
        entered = Event()
        def build(*args, **kwargs):
            workflow = f.build(lease=kwargs['lease'], progress=kwargs['progress'])
            original = workflow.machine.acquire
            def acquire(current, k1, identifier, check, directory):
                entered.set()
                while not workflow.pause_requested.is_set() and not workflow.cancelled.is_set():
                    time.sleep(.002)
                check()
                return original(current, k1, identifier, check, directory)
            workflow.machine.acquire = acquire
            return workflow
        def load(context, directory, **kwargs):
            return load_multipoint_experiment(context, directory, machine_options=f.options, **kwargs)
        with patch.object(page_module, 'build_multipoint_experiment', side_effect=build), \
             patch.object(page_module, 'load_multipoint_experiment', side_effect=load), \
             patch.object(self.host, 'display'):
            self.page.launch(page_module.MultipointWorker(f.context, f.directory, paras=f.paras, parent=self.page))
            self.pump(entered.is_set)
            self.dialog.tabs.setCurrentIndex(0)
            self.assertEqual(self.dialog.tabs.currentIndex(), 2)
            self.assertTrue(self.host._optimization_locked)
            self.dialog.pause_button.click()
            self.pump(lambda: not self.dialog.busy())
            self.assertEqual(self.page.saved['status'], 'paused')
            self.assertEqual(self.page.saved['restoration_status'], 'succeeded')
            self.assertFalse(self.host._optimization_locked)
            self.assertTrue(self.dialog.start_button.isEnabled())
            self.dialog.start_button.click()
            self.pump(lambda: not self.dialog.busy())
            self.assertEqual(self.page.saved['status'], 'completed', self.page.error)
            self.assertEqual(self.page.saved['cost']['attempted_points'], len(self.page.saved['records']))
            self.assertFalse(self.dialog.start_button.isEnabled())
            self.dialog.restore_button.click()
            self.pump(lambda: not self.dialog.busy())
            self.assertEqual(self.page.saved['restoration_status'], 'succeeded')
            self.page.clear_button.click()
            self.assertIsNone(self.page.saved)
            f.directory = f.fixture.directory/'stopped'; entered.clear()
            self.page.launch(page_module.MultipointWorker(f.context, f.directory, paras=f.paras, parent=self.page))
            self.pump(entered.is_set)
            self.dialog.stop_button.click()
            self.pump(lambda: not self.dialog.busy())
            self.assertEqual(self.page.saved['status'], 'cancelled')
            self.assertEqual(self.page.saved['restoration_status'], 'succeeded')
        gui.main.epics.caput.assert_not_called()

    def test_noise_load_clear_and_start_preserve_calibration_source(self):
        from test_multipoint_noise import repeated_export
        from half_linac.src.apps.emit_measure.multipoint_noise import calibrate_noise
        self.real_dialog()
        f = self.fixture(); f.build()
        contract = json.loads((f.directory/'multipoint_framework.json').read_text())
        calibration = calibrate_noise(repeated_export(contract))
        path = f.fixture.directory/'noise.json'; path.write_text(json.dumps(calibration))
        with patch.object(self.page, 'choose_file', return_value=str(path)):
            self.page.noise_button.click()
        self.assertFalse(self.page.noise.isEnabled())
        self.assertEqual(self.page.noise_calibration, calibration)
        self.dialog.show(); self.dialog.resize(800, 720); self.app.processEvents()
        self.assertLessEqual(self.dialog.scroll_content.width(), self.dialog.scroll_area.viewport().width())
        with patch.object(self.dialog, 'selected_variables', return_value=f.variables), \
             patch.object(self.host, 'optimization_parameters', return_value=f.paras), \
             patch.object(self.page, 'launch') as launch, patch.object(self.page, 'show_error') as error:
            self.page.start()
        error.assert_not_called()
        self.assertEqual(launch.call_args.args[0].arguments['noise_calibration'], calibration)
        self.page.noise_button.click()
        self.assertTrue(self.page.noise.isEnabled())
        self.assertIsNone(self.page.noise_calibration)
        self.app.processEvents()
        self.assertLessEqual(self.dialog.scroll_content.width(), self.dialog.scroll_area.viewport().width())
        self.assertFalse(f.fixture.reads); self.assertFalse(f.fixture.writes)

    def test_noise_capture_start_stop_and_automatic_load_through_worker(self):
        from half_linac.src.apps.emit_measure.multipoint_framework import build_noise_capture
        self.real_dialog()
        f = self.fixture()
        entered = Event()
        stop_in_window = False
        def build(paras, variables, directory, **kwargs):
            capture = build_noise_capture(paras, variables, directory, machine_options=f.options, **kwargs)
            emit = capture.progress
            def progress(state):
                emit(state)
                if stop_in_window and state['records'] and state['records'][-1]['state'] == 'pending':
                    entered.set()
                    while not capture.cancelled.is_set():
                        time.sleep(.002)
            capture.progress = progress
            return capture
        with patch.object(page_module, 'build_noise_capture', side_effect=build), \
             patch.object(self.dialog, 'selected_variables', return_value=f.variables), \
             patch.object(self.host, 'optimization_parameters', return_value=f.paras), \
             patch.object(self.page, 'root', return_value=f.fixture.directory), \
             patch.object(self.host, 'display'), patch.object(self.page, 'show_error') as error:
            self.page.start_noise(windows=10, interval_s=0.)
            self.pump(lambda: not self.dialog.busy())
            error.assert_not_called()
            self.assertEqual(self.page.worker.result['status'], 'completed', self.page.worker.result['error'])
            self.assertIsNotNone(self.page.noise_calibration)
            self.assertFalse(self.page.noise.isEnabled())
            self.assertIsNone(self.page.saved)
            self.assertFalse(self.host._optimization_locked)
            self.assertEqual(self.page.table.rowCount(), 10)
            previous = self.page.noise_calibration
            stop_in_window = True
            self.page.start_noise(windows=10, interval_s=0.)
            self.pump(entered.is_set)
            self.assertTrue(self.host._optimization_locked)
            self.assertTrue(self.dialog.stop_button.isEnabled())
            self.assertFalse(self.dialog.pause_button.isEnabled())
            self.assertEqual(self.dialog.stop_button.text(), 'Stop sampling')
            self.dialog.stop_button.click()
            self.pump(lambda: not self.dialog.busy())
            self.assertEqual(self.page.worker.result['status'], 'cancelled')
            self.assertEqual(self.page.noise_calibration, previous)
            self.assertFalse(self.host._optimization_locked)
        self.assertFalse(f.fixture.writes)
        gui.main.epics.caput.assert_not_called()

    def test_physics_noise_sampling_passes_conditions_and_enabled_charge_monitors(self):
        self.real_dialog(); f = self.fixture()
        artifact = f.reference_prior().to_dict()
        path = f.fixture.directory/'bound_prior.json'; path.write_text(json.dumps(artifact))
        self.page.model.setCurrentIndex(1); self.page.prior_path.setText(str(path))
        self.page.ict1_enabled.setChecked(True)
        self.page.ict2_enabled.setChecked(True)
        with patch.object(self.dialog, 'selected_variables', return_value=f.variables), \
             patch.object(self.host, 'optimization_parameters', return_value=f.paras), \
             patch.object(self.page, 'launch') as launch, patch.object(self.page, 'show_error') as error:
            self.page.start_noise(windows=10, interval_s=0.)
        error.assert_not_called()
        arguments = launch.call_args.args[0].arguments
        prior = arguments['physics_prior']
        self.assertEqual(prior.to_dict()['provenance']['operating_conditions'], f.conditions)
        self.assertTrue(arguments['ict1_enabled'])
        self.assertTrue(arguments['ict2_enabled'])
        self.assertFalse(f.fixture.reads); self.assertFalse(f.fixture.writes)

    def test_archive_recovery_locks_host_and_restores_without_camera(self):
        self.real_dialog()
        f = self.fixture(); workflow = f.build()
        workflow.initial = workflow.machine.snapshot(); workflow.machine.prepare(workflow.initial, f.directory)
        workflow.machine.apply_current((.8,), lambda: None)
        workflow.restoration_status = 'pending'; workflow.save()
        def load(context, directory, **kwargs):
            return load_multipoint_experiment(context, directory, machine_options=f.options, **kwargs)
        with patch.object(page_module, 'load_multipoint_experiment', side_effect=load):
            self.page.open_archive(workflow.path)
            self.assertTrue(self.dialog.fault)
            self.assertFalse(self.dialog.start_button.isEnabled())
            self.assertTrue(self.dialog.restore_button.isEnabled())
            self.dialog.restore_button.click()
            self.pump(lambda: not self.dialog.busy())
            self.assertFalse(self.dialog.fault)
            self.assertEqual(self.page.saved['restoration_status'], 'succeeded')
        self.assertEqual(f.fixture.images, 0)

    def test_file_and_error_popups_from_actual_parent_in_both_themes(self):
        screenshots = Path('/tmp/half-linac-continuous-gui'); screenshots.mkdir(exist_ok=True)
        for theme in ('dark', 'light'):
            self.host.current_theme = theme; self.host._apply_theme()
            self.dialog.show(); self.app.processEvents()
            observed = []
            def inspect_file():
                box = self.app.activeModalWidget()
                observed.append(isinstance(box, QFileDialog))
                if isinstance(box, QFileDialog):
                    box.selectFile(str(Path(__file__).parent/'fixtures'/'multipoint_bax_scan_reference.json'))
                    for control in box.findChildren(gui.main.QComboBox):
                        if control.objectName() == 'fileTypeCombo':
                            control.showPopup(); self.app.processEvents(); control.hidePopup()
                    box.grab().save(str(screenshots/f'file_{theme}.png'))
                    box.reject()
            for button in (self.dialog.open_run_button, self.page.noise_button, self.page.prior_button):
                observed.clear()
                QTimer.singleShot(30, inspect_file)
                button.click()
                self.assertEqual(observed, [True])
            observed.clear()
            def inspect_error():
                box = self.app.activeModalWidget()
                observed.append(isinstance(box, QMessageBox))
                if isinstance(box, QMessageBox):
                    box.grab().save(str(screenshots/f'error_{theme}.png'))
                    box.accept()
            QTimer.singleShot(30, inspect_error)
            with patch.object(self.page, 'choose_file', return_value='/missing/calibration.json'):
                self.page.noise_button.click()
            self.assertEqual(observed, [True])
            self.dialog.grab().save(str(screenshots/f'page_{theme}.png'))

    def test_noise_setup_popup_in_both_themes(self):
        self.real_dialog()
        screenshots = Path('/tmp/half-linac-continuous-gui'); screenshots.mkdir(exist_ok=True)
        for theme in ('dark', 'light'):
            self.host.current_theme = theme; self.host._apply_theme()
            self.dialog.show(); self.app.processEvents()
            observed = []
            def inspect():
                box = self.app.activeModalWidget()
                observed.append(isinstance(box, QDialog))
                if isinstance(box, QDialog):
                    box.grab().save(str(screenshots/f'noise_setup_{theme}.png'))
                    box.reject()
            QTimer.singleShot(30, inspect)
            with patch.object(self.page, 'start_noise') as start:
                self.page.measure_noise_button.click()
            self.assertEqual(observed, [True]); start.assert_not_called()
        gui.main.epics.caput.assert_not_called()


if __name__ == '__main__':
    unittest.main()
