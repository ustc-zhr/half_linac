"""Private deck changes, unchanged physical time windows and explicit provenance."""
import hashlib
import json
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest

from scripts.run_emit_multipoint_model_time_resolution import install_policy,refine_deck


DECK='1 1\n1e-12 42000 1\n6 40000 1 0 1 1 0.05\n72 72 64 1 0.03 0.03 12\n16 0 0 1200 1.2e-9\n1 0 0 1 1 0 0\n1 0 0 1 1 0 0\n1 0 0 1 1 0 0\n1.4919 60 511000.0 -1 2856000000 0\n0.02 1 1 0 0 0.03 /\n'


class TimeResolutionTests(unittest.TestCase):
    def test_both_time_steps_refine_with_physical_windows_unchanged(self):
        for factor in (2,4):
            with self.subTest(factor=factor):
                refined,settings=refine_deck(DECK,factor)
                before=DECK.splitlines();after=refined.splitlines()
                self.assertEqual([i for i,(a,b) in enumerate(zip(before,after)) if a!=b],[1,4])
                self.assertEqual(after[1].split()[1:], [str(42000*factor),'1'])
                self.assertEqual(after[4].split(), ['16','0','0',str(1200*factor),'1.2e-9'])
                self.assertEqual(settings['time_step_s'],1e-12/factor)
                self.assertEqual(settings['emission_time_step_s'],1e-12/factor)
                self.assertEqual(settings['maximum_tracking_time_s'],42e-9)
                self.assertEqual(settings['emission_time_s'],1.2e-9)
                with self.assertRaises(ValueError):refine_deck(refined,factor)

    def test_rejects_unknown_or_partial_resolution_settings(self):
        for factor in (1,3,2.,True):
            with self.subTest(factor=factor),self.assertRaises(ValueError):refine_deck(DECK,factor)
        for deck in [DECK.replace('42000','40000'),DECK.replace('1200','1100'),
                     DECK.replace('1.2e-9','1.1e-9'),DECK+'0 1 1 -4 1 1e-12 /\n']:
            with self.subTest(deck=deck),self.assertRaises(ValueError):refine_deck(deck,2)

    def test_policy_changes_private_deck_and_records_cache_inputs(self):
        with tempfile.TemporaryDirectory() as temporary:
            root=Path(temporary);source=root/'source.in';source.write_text(DECK)
            impact=root/'private'/'impact';impact.mkdir(parents=True)
            (impact/'ImpactT.in').write_bytes(source.read_bytes())
            calls=[]
            def original_prepare(path,requested):
                calls.append((path,requested))
                return dict(macroparticles=requested,sampling='original')
            model=SimpleNamespace(prepare_macroparticles=original_prepare)
            def save(path,value):Path(path).write_text(json.dumps(value))
            module=SimpleNamespace(import_model=lambda repository:(repository,model),save=save,
                digest=lambda path:hashlib.sha256(Path(path).read_bytes()).hexdigest())
            install_policy(module,2)
            _,loaded=module.import_model('frozen-source')
            # A second import must not refine the private deck twice.
            module.import_model('frozen-source')
            settings=loaded.prepare_macroparticles(impact,40000)
            self.assertEqual(calls,[(impact,40000)])
            self.assertEqual(source.read_text(),DECK)
            self.assertEqual(settings['time_resolution']['factor'],2)
            self.assertEqual(settings['macroparticles'],40000)
            evidence=json.loads((impact.parent/'time_resolution.json').read_text())
            self.assertEqual(evidence['source_deck_sha256'],module.digest(source))
            self.assertEqual(evidence['refined_deck_sha256'],module.digest(impact/'ImpactT.in'))
            target=root/'algorithm_test.json'
            module.save(target,dict(command='upstream',status='prepared'))
            manifest=json.loads(target.read_text())
            self.assertEqual(manifest['numerical_policy']['factor'],2)
            self.assertEqual(manifest['numerical_policy']['usage'],'algorithm_test_only')
            module.save(target,dict(command='downstream',status='complete'))
            self.assertNotIn('numerical_policy',json.loads(target.read_text()))


if __name__=='__main__':unittest.main()
