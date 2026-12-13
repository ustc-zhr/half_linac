"""Submission lifecycle feedback without a solver, IOC or live PV writes."""
from datetime import datetime, timedelta, timezone
import unittest
from unittest.mock import patch

import test_vm_workbench_readouts as helpers
import test_vm_workbench_gui as gui
from half_linac.src.shared.runtime_state import read_runtime_state, write_runtime_state
from half_linac.src.virtual_machine.beam_source import bootstrap_runtime_state
from half_linac.src.virtual_machine.tracking.panel import TrackingPanel
from half_linac.src.virtual_machine.tracking.job_details import elapsed


class TrackingJobUiTests(unittest.TestCase):
    setUpClass = classmethod(helpers.WorkbenchReadoutTests.setUpClass.__func__)
    make_panel = helpers.WorkbenchReadoutTests.make_panel

    def submitted(self):
        panel = self.make_panel()
        state = bootstrap_runtime_state(panel.runtime)
        state['tracking_beam'] = dict(id='old-beam', chain=panel.signature, settings={'0': {'macroparticles': '40000'}})
        write_runtime_state(panel.runtime.vm.runtime_json, state)
        for key in ('benchmark', 'library'):
            panel.edits['0', key].setText(str(panel.runtime.vm.runtime_json.parent))
        panel.edits['0', 'macroparticles'].setText('5000')
        token = panel.submit_job()
        state = read_runtime_state(panel.runtime.vm.runtime_json)
        panel.refresh(state, running=True, frame_state={'tracking_beam': state['tracking_beam']})
        start = datetime.now(timezone.utc) - timedelta(seconds=90)
        status = dict(state['tracking_request'], chain=panel.signature,
                      started_at=start.isoformat(), updated_at=start.isoformat(),
                      phase='Running', message='Stage 1 · IMPACT_T · Tracking · step 20', directories=[])
        return panel, state, status

    def report(self, panel, status, phase, message=''):
        status = dict(status, phase=phase, message=message)
        if phase in ('Active', 'Failed', 'Cancelled'):
            status['finished_at'] = (datetime.fromisoformat(status['started_at']) + timedelta(seconds=90)).isoformat()
        write_runtime_state(panel.root / 'status.json', status)
        return status

    def test_running_cancel_acknowledgement_and_retry_keep_draft_and_active_beam(self):
        panel, state, status = self.submitted()
        self.assertIn('Queued', panel.pending.text())
        self.assertFalse(panel.refresh(state))
        write_runtime_state(panel.root / 'status.json', status)
        panel.refresh(state)
        self.assertIn('Running', panel.pending.text())
        self.assertRegex(panel.pending.text(), r'Running · \d+:\d{2}')
        panel.cancel_job()
        self.assertFalse(panel.cancel.isEnabled())
        self.assertIn('Cancellation requested', panel.pending.text())
        withdrawn = read_runtime_state(panel.runtime.vm.runtime_json)
        self.assertNotIn('tracking_request', withdrawn)
        self.assertFalse(panel.refresh(withdrawn))
        self.assertTrue(panel.job_busy)
        self.assertIn('Cancelling', panel.pending.text())
        self.report(panel, status, 'Cancelled', 'Upstream cancelled')
        self.assertTrue(panel.refresh(withdrawn))
        self.assertIn('Cancelled', panel.pending.text())
        self.assertFalse(panel.job_busy)
        self.assertEqual(withdrawn['tracking_beam'], state['tracking_beam'])
        self.assertEqual(panel.edits['0', 'macroparticles'].text(), '5000')
        new_id = panel.submit_job()
        panel.refresh(read_runtime_state(panel.runtime.vm.runtime_json))
        self.assertNotEqual(new_id, status['id'])
        self.assertIn('Queued', panel.pending.text())
        self.assertNotIn('Cancelled', panel.pending.text())

    def test_fast_cancel_before_worker_has_status_does_not_leave_a_busy_panel(self):
        panel, state, status = self.submitted()
        panel.cancel_job()
        self.assertTrue(panel.refresh(read_runtime_state(panel.runtime.vm.runtime_json)))
        self.assertIn('Cancellation requested; request removed', panel.pending.text())
        self.assertFalse(panel.job_busy)
        self.assertFalse(panel.pending.isHidden())

    def test_prepared_is_not_completed_and_completion_waits_for_displayed_beam_identity(self):
        panel, state, status = self.submitted()
        self.report(panel, status, 'Prepared', 'ELEGANT · Tracking latest downstream settings')
        panel.refresh(state, frame_state=state)
        self.assertIn('Prepared', panel.pending.text())
        self.assertNotIn('Completed', panel.pending.text())
        finished = self.report(panel, status, 'Active', 'Downstream diagnostics published')
        current = dict(state)
        current.pop('tracking_request')
        current['tracking_beam'] = dict(id=status['id'], chain=panel.signature, settings=status['settings'])
        panel.refresh(current, frame_state=state)
        self.assertIn('Completed', panel.pending.text())
        self.assertNotIn('Beam active', panel.pending.text())
        panel.refresh(current)
        self.assertNotIn('Beam active', panel.pending.text())
        panel.refresh(current, frame_state=current)
        self.assertIn('Completed · Beam active', panel.pending.text())
        self.assertEqual(elapsed(finished), '1:30')
        self.assertTrue(panel.cancel.isHidden())
        self.assertFalse(panel.details.isHidden())

    def test_failure_survives_gui_reopen_and_stop_does_not_claim_completion(self):
        panel, state, status = self.submitted()
        ended = dict(state)
        ended.pop('tracking_request')
        self.report(panel, status, 'Failed', 'Stage 1: missing field file\nFull diagnostic context')
        reopened = TrackingPanel(panel.runtime)
        self.addCleanup(reopened.close)
        self.assertTrue(reopened.refresh(ended, running=False))
        self.assertIn('Failed', reopened.pending.text())
        self.assertIn('Full diagnostic context', reopened.pending.toolTip())
        self.assertEqual(reopened.edits['0', 'macroparticles'].text(), '5000')
        self.report(panel, status, 'Running', 'Still running at last update')
        reopened.refresh(ended, running=False)
        self.assertIn('Completion unconfirmed', reopened.pending.text())
        self.assertNotIn('Cancelled', reopened.pending.text())
        self.assertFalse(reopened.cancel.isEnabled())
        self.report(panel, dict(status, chain='other-config'), 'Failed', 'Unrelated job')
        reopened.refresh(ended, running=False)
        self.assertTrue(reopened.pending.isHidden())

    def test_abandoned_previous_worker_does_not_block_new_submission(self):
        panel, state, status = self.submitted()
        ended = dict(state)
        ended.pop('tracking_request')
        self.report(panel, dict(status, worker_session='old-worker'), 'Running', 'Last reported step')
        self.assertTrue(panel.refresh(ended, running=True, session='new-worker'))
        self.assertIn('Previous VM session', panel.pending.text())
        self.assertFalse(panel.job_busy)
        self.assertNotIn('Cancelling', panel.pending.text())

    def test_job_details_tail_is_bounded_and_never_switches_to_another_job(self):
        panel, state, status = self.submitted()
        root = panel.root.parent
        directory = root / 'tracking/jobs/this-job'
        directory.mkdir(parents=True)
        log = directory / 'run.log'
        log.write_bytes(b'old-log\n' + b'x' * 70000 + b'\nfinal error')
        status['directories'] = ['tracking/jobs/this-job', '../../outside']
        self.report(panel, status, 'Failed', 'Engine exited')
        panel.refresh({key: value for key, value in state.items() if key != 'tracking_request'})
        panel.details.click()
        dialog = panel.details_dialog
        self.addCleanup(dialog.close)
        self.assertTrue(dialog.viewer.isReadOnly())
        self.assertIn('5000', dialog.viewer.toPlainText())
        self.assertEqual(dialog.files.count(), 2)
        dialog.files.setCurrentIndex(1)
        self.assertIn('[Last 64 KiB]', dialog.viewer.toPlainText())
        self.assertIn('final error', dialog.viewer.toPlainText())
        self.assertNotIn('old-log', dialog.viewer.toPlainText())
        self.report(panel, dict(status, id='different-job'), 'Failed', 'Unrelated error')
        dialog.refresh()
        dialog.files.setCurrentIndex(0)
        self.assertIn(status['id'], dialog.viewer.toPlainText())
        self.assertNotIn('Unrelated error', dialog.viewer.toPlainText())

    def test_compute_action_clears_validation_error_and_immediately_disables_resubmission(self):
        isolated = self.make_panel()
        write_runtime_state(isolated.runtime.vm.runtime_json, bootstrap_runtime_state(isolated.runtime))
        case = gui.WorkbenchGuiTests()
        case.app = self.app
        case.setUp()
        self.addCleanup(case.doCleanups)
        window = case.make_window()
        window.runtime = isolated.runtime
        panel = window.tracking_panel
        panel.runtime, panel.root = isolated.runtime, isolated.root
        for key in ('benchmark', 'library'):
            panel.edits['0', key].setText(str(isolated.runtime.vm.runtime_json.parent))
        with patch.object(window, '_is_running', return_value=True):
            window._model_state = read_runtime_state(window.runtime.vm.runtime_json)
            window.beam_source_combo.setCurrentIndex(window.beam_source_combo.findData('tracking'))
            panel.edits['0', 'macroparticles'].setText('3.5')
            window._apply_beam_source()
            self.assertIn('Invalid settings', window.beam_source_status.text())
            self.assertNotIn('tracking_request', read_runtime_state(window.runtime.vm.runtime_json))
            panel.edits['0', 'macroparticles'].setText('5000')
            panel.edits['0', 'charge_pc'].setText('250')
            window._apply_beam_source()
            self.assertEqual(read_runtime_state(window.runtime.vm.runtime_json)['tracking_request']['settings']['0']['charge_pc'], '250')
            self.assertFalse(window.apply_beam_source_button.isEnabled())
            self.assertIn('Submitted upstream job', window.beam_source_status.text())
            self.assertIn('Queued', panel.pending.text())


if __name__ == '__main__':
    unittest.main()
