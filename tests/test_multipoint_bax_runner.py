"""Interrupted batch recovery preserves paired seeds and completed results."""
import copy
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

from repo_bootstrap import ensure_repo_import_path
ROOT = ensure_repo_import_path(__file__)
from scripts.benchmark_emit_multipoint_bax import prepare_output


class RunnerTests(unittest.TestCase):
    def test_resume_rejects_source_or_experiment_drift(self):
        with tempfile.TemporaryDirectory() as directory:
            output = Path(directory)/'run'
            source = ROOT/'scripts/benchmark_emit_multipoint_bax.py'
            metadata = dict(jobs=1,git_commit='first',seed_start=1000,
                            config={'limit':None},source_sha256={'engine':'original'})
            prepare_output(output,metadata,[source])
            original = (output/'metadata.json').read_bytes()
            prepare_output(output,dict(metadata,jobs=2,git_commit='second'),[source],resume=True)
            for field,value in [('seed_start',0),('config',{'limit':.7}),('source_sha256',{'engine':'changed'})]:
                changed=copy.deepcopy(metadata);changed[field]=value
                with self.assertRaises(ValueError):prepare_output(output,changed,[source],resume=True)
            self.assertEqual((output/'metadata.json').read_bytes(),original)
            self.assertEqual((output/'source_snapshot/scripts/benchmark_emit_multipoint_bax.py').read_bytes(),source.read_bytes())

    def test_cli_recovers_only_missing_seed_and_preserves_saved_result(self):
        with tempfile.TemporaryDirectory() as directory:
            output=Path(directory)/'run'
            command=[sys.executable,str(ROOT/'scripts/benchmark_emit_multipoint_bax.py'),
                     '--profile','smoke','--budget','15','--seeds','2','--seed-start','5000',
                     '--cases','interior','--noise-levels','.002','--methods','bax','--output-dir',str(output)]
            env=dict(os.environ,OPENBLAS_NUM_THREADS='1',OMP_NUM_THREADS='1',MPLCONFIGDIR=str(Path(directory)/'mpl'))
            subprocess.run(command,cwd=ROOT,env=env,check=True,capture_output=True,text=True)
            first=output/'interior_0.002_5000_bax.json'
            second=output/'interior_0.002_5001_bax.json'
            saved,mtime=first.read_bytes(),first.stat().st_mtime_ns
            reference=json.loads(second.read_text())
            second.unlink()  # Simulate an unfinished task in this test-owned run.
            second.with_suffix('.tmp').write_text('{unfinished')
            result=subprocess.run(command+['--resume','--jobs','2'],cwd=ROOT,env=env,check=True,capture_output=True,text=True)
            self.assertIn('1/2 saved; 1 pending',result.stdout)
            self.assertEqual(first.read_bytes(),saved);self.assertEqual(first.stat().st_mtime_ns,mtime)
            recovered=json.loads(second.read_text())
            for key in ('seed','records','checkpoint','recommended_current','verified_emittance'):
                self.assertEqual(recovered[key],reference[key])
            self.assertFalse(second.with_suffix('.tmp').exists())
            self.assertEqual(json.loads((output/'summary.json').read_text())[0]['runs'],2)


if __name__=='__main__':unittest.main()
