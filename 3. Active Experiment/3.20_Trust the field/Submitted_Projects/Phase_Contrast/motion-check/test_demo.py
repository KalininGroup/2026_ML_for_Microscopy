"""Deterministic software regression tests, no trial inputs or camera draws."""
import csv
import hashlib
import io
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import unittest

ROOT=Path(__file__).resolve().parent
sys.path.insert(0,str(ROOT))
from run import np,methods,local_phase as port,synthetic,read,validate,compare,show_evidence

FILES=('run.py','synthetic.py','examples.py','controls.py','observation.py','local_phase.py',
       'weights.npz','methods.py','requirements.txt')


class Checks(unittest.TestCase):
    def test_fixtures(self):
        for name in synthetic.CASES:
            with self.subTest(case=name):
                x=synthetic.get(name)
                before=x.tobytes()
                fixed=name in synthetic.examples.CASES
                meta,arr=compare(x,'both' if fixed else 'aligned',0.,fixed,name)
                self.assertEqual(before,x.tobytes())
                self.assertEqual((meta['frame_count'],meta['authorized_tiles'],meta['decision']),(32,0,'withhold'))
                self.assertFalse(meta['quantitative_use'])
                self.assertIsNone(meta['confidence_interval'])
                self.assertEqual(len(arr),24 if fixed else 12)
                for k in meta['methods']:
                    self.assertEqual(arr[k].shape,(128,128))
                    self.assertEqual(arr[k+'_gradient_yx'].shape,(2,112,112))
                    gy,gx=arr[k+'_gradient_yx']
                    np.testing.assert_array_equal(gy,(arr[k][9:121,8:120]-arr[k][7:119,8:120])/2)
                    np.testing.assert_array_equal(gx,(arr[k][8:120,9:121]-arr[k][8:120,7:119])/2)
                    self.assertTrue(np.isfinite(arr[k]).all())
                if name=='steady':
                    np.testing.assert_allclose(arr['raw_pool'],arr['raw_elliptic5'],atol=3e-6,rtol=0)
                if name=='step':
                    self.assertGreater(np.max(abs(arr['raw_pool']-arr['raw_elliptic5'])),.05)

    def test_separate_paths(self):
        a=synthetic.get('step')
        _,both=compare(a,'both',0,True)
        for mode in ('raw','aligned'):
            _,single=compare(a,mode,10,mode=='raw')
            self.assertEqual(len(single),12)
            for k,v in single.items():
                self.assertTrue(k.startswith(mode+'_'))
                np.testing.assert_array_equal(v,both[k])

    def test_calibrated_factors(self):
        x=synthetic.get('two_regions')[None]
        paths=methods.make_inputs(x)
        maps=methods.estimate(paths,port.load_weights())
        desired={'elliptic5':1.,'template5':1.,'multiscale4':.8}
        self.assertEqual(methods.ALPHA,desired)
        for mode,(base,diff,f) in paths.items():
            adjusted=methods.controls.predict(diff,f)
            for k,v in desired.items():
                expected=base+port.project(adjusted[k]).astype(float)*v
                np.testing.assert_allclose(expected,maps[mode+'_'+k],atol=2e-5,rtol=0)

    def test_incompatible_counts(self):
        x=synthetic.get('steady')
        for q in (x[:8],x.astype('int16'),np.ones_like(x),x.swapaxes(-1,-2).copy(),
                  np.eye(128),np.ma.array(x,mask=False),np.asfortranarray(x)):
            with self.assertRaises(ValueError):
                validate(q)
        q=x.copy();q[5,0,0,1]=65535
        with self.assertRaises(ValueError):validate(q)
        for v in (-1.,np.nan,np.inf,10.0001):
            with self.assertRaises(ValueError):compare(x,'raw',v,True)
        for path in ('raw','both','automatic'):
            with self.assertRaises(ValueError):compare(x,path,0,False)

    def test_input_file(self):
        x=synthetic.get('steady')
        with tempfile.TemporaryDirectory(prefix='field test ') as t:
            d=Path(t)
            good=d/'input.npy'
            np.save(good,x,allow_pickle=False)
            np.testing.assert_array_equal(read(good),x)
            for i,b in enumerate([good.read_bytes()[:-1],good.read_bytes()+b'extra',b'unknown']):
                k=d/f'bad{i}.npy';k.write_bytes(b)
                with self.assertRaises((ValueError,EOFError)):read(k)
            for j,v in enumerate((x[:,:,::2],np.asfortranarray(x),x.astype('>u2'),x.astype(float))):
                k=d/f'shape{j}.npy'
                np.save(k,v,allow_pickle=False)
                with self.assertRaises(ValueError):read(k)
            q=d/'link.npy';q.symlink_to(good)
            with self.assertRaises(ValueError):read(q)

    def test_released_aggregate_arithmetic(self):
        from contextlib import redirect_stdout
        text=io.StringIO()
        with redirect_stdout(text):show_evidence()
        self.assertIn('438',text.getvalue())
        with (ROOT/'evidence/summary.csv').open() as f:
            summary={(r['population'],r['method']):r for r in csv.DictReader(f)}
        self.assertEqual(len(summary),55*13)
        for g,n,parts in [('native_changing',640,('step','two_regions')),
                          ('shift_changing',640,('wave_step','wave_two'))]:
            for k in methods.NAMES:
                r=summary[g,k]
                self.assertEqual(int(r['valid']),sum(int(summary[s,k]['valid']) for s in parts))
                self.assertEqual(int(r['object_frames'])+int(r['reference_frames']),n*32)
        self.assertEqual(int(summary['pulse','raw_elliptic5']['valid']),122)
        self.assertEqual(int(summary['wave_pulse','aligned_multiscale4']['valid']),303)
        self.assertEqual(int(summary['native_changing','raw_elliptic5']['valid'])-
                         int(summary['native_changing','raw_local']['valid']),161)
        self.assertEqual(int(summary['shift_changing','aligned_multiscale4']['valid'])-
                         int(summary['shift_changing','aligned_local']['valid']),42)

    def test_detached(self):
        with tempfile.TemporaryDirectory(prefix='Detached diagnostic ') as td:
            t=Path(td);root=t/'Source copy';root.mkdir()
            for key in FILES:shutil.copyfile(ROOT/key,root/key)
            shutil.copytree(ROOT/'evidence',root/'evidence')
            env={**os.environ,'HOME':td,'TMPDIR':td,'XDG_CACHE_HOME':td}
            guard="""import sys,os,runpy
def audit(ev,args):
    if ev.startswith('socket.'):raise RuntimeError('No networking')
    if ev=='open' and isinstance(args[0],(bytes,str)) and 'workspace/next' in os.path.abspath(os.fsdecode(args[0])):
        raise RuntimeError('External source not available')
sys.addaudithook(audit)
sys.argv=sys.argv[1:]
runpy.run_path(sys.argv[0],run_name='__main__')
"""
            def command(*args,expected=0):
                z=subprocess.run([sys.executable,'-IB','-c',guard,str(root/'run.py'),*map(str,args)],
                                 cwd=t,capture_output=True,env=env,text=True,timeout=30)
                self.assertEqual(z.returncode,expected,z.stderr[:240])
                return z.stdout
            def expected(folder):
                meta=json.loads((folder/'summary.json').read_bytes())
                self.assertEqual(meta['decision'],'withhold')
                self.assertEqual(meta['estimates_sha256'],hashlib.sha256((folder/'estimates.npz').read_bytes()).hexdigest())
                return meta
            command('evidence')
            demo=t/'one case'
            doc=command('demo','--out',demo)
            self.assertEqual(expected(demo),json.loads(doc))
            before=(demo/'summary.json').read_bytes()
            command('demo','--out',demo,expected=2)
            self.assertEqual(before,(demo/'summary.json').read_bytes())
            start=['compare',demo/'pairs.npy','--path','both','--out',t/'read']
            params=['--simulation','--confirm-model','--fixed-piston','--ramp-bound-mrad','0']
            for j in range(4):
                command(*start,*(params[:j]+params[j+1:]),expected=2)
                self.assertFalse((t/'read').exists())
            result=command(*start,*params)
            self.assertEqual(expected(t/'read'),json.loads(result))
            with np.load(t/'read/estimates.npz',allow_pickle=False) as a, np.load(demo/'estimates.npz',allow_pickle=False) as b:
                self.assertEqual(len(a.files),24)
                for k in a.files: np.testing.assert_array_equal(a[k],b[k])
            command('compare',demo/'pairs.npy','--path','aligned','--out',t/'alt',
                    '--simulation','--confirm-model','--ramp-bound-mrad','10')
            self.assertEqual(len(expected(t/'alt')['methods']),6)
            (root/'weights.npz').write_bytes(b'not a verified export')
            command('demo','--out',t/'refused',expected=2)
            self.assertFalse((t/'refused').exists())


if __name__=='__main__':
    os.umask(0o077)
    unittest.main(verbosity=2)
