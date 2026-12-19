"""Clean-start checks using extracted pixels only."""
import csv
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parent


class DemoTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.data = Path(tmp.name)
        self.batch = self.data / 'batch_01'
        self.batch.mkdir()
        self.cache = self.data / 'cache'
        self.manifest = self.data / 'data.csv'
        self.manifest.write_text('image_id,image,label_A,label_B,label_C,label_D\n' +
                                 'img_0015,' + ','.join('batch_01/'+n+'.tif' for n in 'XABCD')+'\n')
        mask = np.zeros((40, 48), dtype=np.uint8)
        mask[10:32, 8:28] = 2
        Image.fromarray(mask.astype(np.uint16)*20000).save(self.batch / 'X.tif')
        for s in 'ABCD':
            Image.fromarray(mask).save(self.batch / (s+'.tif'))

    def invoke(self, *options, success=True):
        result = subprocess.run([sys.executable, str(ROOT/'app.py'), '--data', str(self.data),
                                 '--prepare', '--cache', str(self.cache), *options],
                                capture_output=True, text=True)
        if success:
            self.assertEqual(result.returncode, 0, result.stderr)
        else:
            self.assertNotEqual(result.returncode, 0)
        return result.stdout + result.stderr

    def test_fresh_extracted_run_then_reuse_and_changed_pixel(self):
        dest = self.data / 'snapshot'
        self.invoke('--verify-images', '--freeze', dest)
        info = json.loads((dest/'manifest.json').read_text())
        self.assertEqual(set(info['methods']), {'score','contrast','shape','edge','peer','starter'})
        self.assertEqual(info['cases'], 1)
        self.assertEqual(len(info['pixels_sha256']), 64)
        self.assertIn('revision', info)
        with (dest/'comparisons.csv').open() as f:
            comparisons = list(csv.DictReader(f))
        self.assertEqual(len(comparisons), 30)
        self.assertTrue(all(int(row['ties']) == 1 for row in comparisons))
        original, = self.cache.glob('*/ranking.csv')
        mtime = original.stat().st_mtime_ns
        self.invoke('--validate')
        self.assertEqual(original.stat().st_mtime_ns, mtime)
        Image.new('L', (48,40), 0).save(self.batch/'A.tif')
        self.invoke('--validate')
        self.assertEqual(len(list(self.cache.glob('*/ranking.csv'))), 2)

    def test_cache_rejects_changed_output(self):
        self.invoke('--validate')
        queue, = self.cache.glob('*/priority.csv')
        queue.write_bytes(queue.read_bytes()+b'\n')
        self.assertIn('priority.csv', self.invoke('--validate', success=False))

    def test_no_partial_results_for_bad_inputs(self):
        self.manifest.write_text(self.manifest.read_text().replace('D.tif','A.tif'))
        self.assertIn('img_0015', self.invoke('--validate', success=False))
        self.manifest.write_text(self.manifest.read_text().replace('C.tif,batch_01/A.tif','C.tif,batch_01/D.tif'))
        (self.batch/'D.tif').unlink()
        self.assertIn('img_0015', self.invoke('--validate', success=False))
        self.assertFalse(list(self.cache.glob('*/ranking.csv')))

    def test_viewer_guides_resolve_in_sample_and_full_packages(self):
        from zipfile import ZipFile
        import package_demo
        rows = ['image_id,image,label_A,label_B,label_C,label_D']
        for name in package_demo.EXAMPLES:
            paths = []
            for s in 'XABCD':
                path = self.batch / f'{name}-{s}.tif'
                path.write_bytes((self.batch / f'{s}.tif').read_bytes())
                paths.append(path.relative_to(self.data).as_posix())
            rows.append(','.join([name, *paths]))
        self.manifest.write_text('\n'.join(rows)+'\n')
        for full in (False, True):
            archive = self.data / f'viewer-{full}.zip'
            package_demo.package(self.data, archive, full)
            with self.subTest(full=full), ZipFile(archive) as bundle:
                self.assertIn('VIEWER.md', bundle.namelist())
                self.assertIn('VIEWER.md#compare-vacuum-consistency',
                              bundle.read('INDEPENDENT.md').decode())
                self.assertIn('## Compare vacuum consistency', bundle.read('VIEWER.md').decode())
                self.assertIn('VIEWER.md', json.loads(bundle.read('source.json'))['sha256'])

    def test_broken_guide_links_stop_packaging(self):
        from package_demo import check_guide_links
        files = {'guide.md', 'app.py'}
        check_guide_links({'guide.md': '[app](app.py) [site](https://example.org)'}, files)
        for target in ('missing.md', 'guide.md#missing'):
            with self.subTest(target=target), self.assertRaisesRegex(ValueError, 'guide.md'):
                check_guide_links({'guide.md': '[link]('+target+')'}, files)

    def test_portable_package_excludes_review_and_answer_files(self):
        from zipfile import ZipFile
        for slot in 'ABCD':
            path = self.batch / f'{slot}.tif'
            with Image.open(path) as image:
                pixels = np.array(image)
            pixels[:5] = 4
            Image.fromarray(pixels).save(path)
        archive = self.data / 'sample.zip'
        (self.data / 'key.csv').write_text('private')
        (self.data / 'mask_index.csv').write_text('private')
        result = subprocess.run([sys.executable, str(ROOT/'package_demo.py'),
                                 str(archive), '--data', str(self.data), '--full'],
                                text=True, capture_output=True)
        self.assertEqual(result.returncode, 0, result.stderr)
        with ZipFile(archive) as bundle:
            self.assertEqual(len([p for p in bundle.namelist() if p.endswith('.tif')]), 5)
            self.assertIn('demo.py', bundle.namelist())
            self.assertEqual(bundle.read('dataset3/data.csv'), self.manifest.read_bytes())
            self.assertEqual([p for p in bundle.namelist() if p.endswith('.csv')], ['dataset3/data.csv'])
            bundle.extractall(self.data/'extracted')
        checked = subprocess.run([sys.executable, 'app.py', '--validate'],
                                 cwd=self.data/'extracted', text=True, capture_output=True)
        self.assertEqual(checked.returncode, 0, checked.stderr)
        self.assertIn('6 methods', checked.stdout)
        for args in (['--research-bundle', 'research'], ['--bundle', 'research', '--validate']):
            checked = subprocess.run([sys.executable, 'app.py', *args], cwd=self.data/'extracted',
                                     text=True, capture_output=True)
            self.assertEqual(checked.returncode, 0, checked.stderr)
        self.assertIn('8 methods', checked.stdout)


    def test_recheck_snapshot_detects_edit_and_changed_inputs(self):
        out = self.data / 'frozen'
        self.invoke('--freeze', out)
        self.invoke('--check-snapshot', out)
        summary = out / 'comparisons.csv'
        original = summary.read_bytes()
        summary.write_bytes(original + b'\n')
        self.assertIn('comparisons.csv', self.invoke('--check-snapshot', out, success=False))
        summary.write_bytes(original)
        Image.new('L', (48,40), 0).save(self.batch / 'B.tif')
        self.assertIn('mismatch', self.invoke('--check-snapshot', out, success=False))
