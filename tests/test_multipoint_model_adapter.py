"""Offline model diagnostics never silently change the observable definition."""
import copy
import gzip
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

from scripts.run_emit_multipoint_model import compress_tracking_view, digest, screen_widths


class ModelAdapterTests(unittest.TestCase):
    def test_compressed_view_preserves_exact_bytes_and_does_not_overwrite(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            source = root/'tracking-view.json'
            payload = b'{"values": [1, 2, 3]}\n'*1000
            source.write_bytes(payload)
            before = digest(source)
            record = compress_tracking_view(root)
            self.assertFalse(source.exists())
            self.assertEqual(record['uncompressed_sha256'], before)
            with gzip.open(root/record['path'], 'rb') as stream:
                self.assertEqual(stream.read(), payload)
            source.write_bytes(b'new view')
            with self.assertRaises(FileExistsError):
                compress_tracking_view(root)
            self.assertEqual(source.read_bytes(), b'new view')

    def view(self):
        return {'screens': {'3': dict(name='PRF07', sx=2., sy=3., beam_profiles={
            p: dict(status='fitted', sigma_mm=value, quality={'usable': True})
            for p, value in (('x', 1.2), ('y', 1.8))})}}

    def test_rms_and_gaussian_are_distinct_observables(self):
        view = self.view()
        self.assertEqual(screen_widths(view, 'PRF07', 'RMS moments'), {'x': 2., 'y': 3.})
        self.assertEqual(screen_widths(view, 'PRF07', 'Gaussian fit'), {'x': 1.2, 'y': 1.8})
        self.assertEqual(view, self.view())

    def test_invalid_fit_is_not_replaced_by_rms(self):
        for key, value in [('status', 'fit_failed'), ('quality', {'usable': False}), ('sigma_mm', float('nan'))]:
            view = self.view(); view['screens']['3']['beam_profiles']['x'][key] = value
            with self.subTest(key=key), self.assertRaises(ValueError):
                screen_widths(view, 'PRF07', 'Gaussian fit')
        view = self.view(); view['screens']['4'] = copy.deepcopy(view['screens']['3'])
        with self.assertRaises(ValueError): screen_widths(view, 'PRF07', 'RMS moments')
        with self.assertRaises(ValueError): screen_widths(self.view(), 'MISSING', 'RMS moments')

    def test_invalid_scan_is_rejected_before_model_import_or_output_creation(self):
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp)/'new'
            for points in (['nan'], ['1', '1']):
                result = subprocess.run([sys.executable, '-B', 'scripts/run_emit_multipoint_model.py',
                    '--model-repo', str(Path(tmp)/'missing'), '--output', str(out), 'downstream',
                    '--beam', 'missing', '--handoff', 'missing', '--snapshot', 'missing',
                    '--quad', 'QT02', '--screen', 'PRF07', '--k1', *points], capture_output=True, text=True)
                self.assertEqual(result.returncode, 2)
                self.assertIn('distinct finite K1', result.stderr)
                self.assertFalse(out.exists())
