"""Progress suppression must not alter solver inputs or hide solver failures."""
from pathlib import Path
from types import SimpleNamespace
import unittest
from unittest.mock import Mock

from scripts.run_emit_multipoint_model_stage_progress import install_policy


class StageProgressTests(unittest.TestCase):
    def fixture(self):
        original = Mock(return_value='solver result')
        impact = SimpleNamespace(run_impact=original)
        save = Mock()
        module = SimpleNamespace(import_model=Mock(return_value=(Path('/frozen/model'), impact)),
                                 save=save, digest=Mock(return_value='wrapper-hash'))
        install_policy(module)
        return module, impact, original, save

    def test_only_progress_is_changed_and_reimport_does_not_wrap_again(self):
        module, impact, original, _ = self.fixture()
        callback, stop = Mock(), Mock(return_value=False)
        root, actual = module.import_model('/frozen/model')
        self.assertEqual(root, Path('/frozen/model'))
        self.assertIs(actual, impact)
        wrapped = impact.run_impact
        self.assertEqual(impact.run_impact('/isolated/run', '/lib', timeout_s=7200.,
                                         progress=callback, stop_requested=stop), 'solver result')
        original.assert_called_once_with('/isolated/run', '/lib', timeout_s=7200.,
                                         progress=None, stop_requested=stop)
        callback.assert_not_called()
        module.import_model('/frozen/model')
        self.assertIs(impact.run_impact, wrapped)

    def test_timeout_cancellation_and_solver_errors_propagate(self):
        for error in (TimeoutError('timeout'), KeyboardInterrupt(), RuntimeError('solver exit 1'), OSError('solver IO')):
            with self.subTest(error=type(error).__name__):
                module, impact, original, _ = self.fixture()
                module.import_model('/frozen/model')
                original.side_effect = error
                with self.assertRaises(type(error)) as caught:
                    impact.run_impact('/run', '/lib', timeout_s=1., progress=Mock())
                self.assertIs(caught.exception, error)

    def test_manifest_records_policy_without_mutating_source_manifest(self):
        module, _, _, save = self.fixture()
        manifest = dict(command='upstream', status='running', model_code_sha256={'model': 'unchanged'})
        module.save('/run/algorithm_test.json', manifest)
        written = save.call_args.args[1]
        self.assertNotIn('execution_policy', manifest)
        self.assertEqual(written['model_code_sha256'], manifest['model_code_sha256'])
        self.assertEqual(written['execution_policy']['mode'], 'stage_only_impact_progress')
        self.assertEqual(written['execution_policy']['wrapper_sha256'], 'wrapper-hash')
        for path, value in (('/run/other.json', manifest),
                            ('/run/algorithm_test.json', dict(command='downstream', status='complete'))):
            module.save(path, value)
            self.assertIs(save.call_args.args[1], value)
