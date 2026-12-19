"""Internal numerical comparison on analytical inputs. No scientific data or probability draws."""
from pathlib import Path
import argparse
import os,sys,subprocess,hashlib,tempfile,json

HERE=Path(__file__).resolve().parents[1]
DESIGN='9b73690cdf15074a382b7960872b292e7ba2c08193988555fddd788339da8b39'
for key in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','VECLIB_MAXIMUM_THREADS',
            'MKL_NUM_THREADS','NUMBA_NUM_THREADS','NUMEXPR_NUM_THREADS','BLIS_NUM_THREADS'):
    os.environ[key]='1'
if not __debug__ or os.getpriority(os.PRIO_PROCESS,0)<19:
    raise RuntimeError('Keep assertions and low priority.')
import numpy as np
from threadpoolctl import threadpool_limits
hold=threadpool_limits(1)


def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def guard(event,args):
    if event.startswith('socket.'):
        raise RuntimeError('Offline only.')
    if event=='open' and isinstance(args[0],(bytes,str)):
        p=Path(os.fsdecode(args[0]))
        if 'trial' in p.parts or p.suffix in ('.pt','.pkl') or p.name=='coefficients.json':
            raise RuntimeError('Study data unavailable.')


def original(d,work):
    # Only original code and the authorized neural export are needed.
    assert sha(d/'design.sha256')==DESIGN
    for entry in (d/'design.sha256').read_text().splitlines():
        h,name=entry.split('  ',1)
        if name.endswith('.py') or name in ('../demo/weights.npz',):
            assert sha(d/name)==h,name
    sys.path.insert(0,str(d))
    import infer
    assert infer.B==20 and Path(infer.__file__).resolve()==d/'infer.py'
    with (HERE/'audit/scales.json').open() as f:
        scales=json.load(f)
    params={}
    for name in ('raw','aligned'):
        params[name+'_scale']=np.asarray(scales[name],dtype=float)
        params[name+'_coef']=np.zeros(4)
    weight=infer.port.load_weights()
    unrelated=dict(linear=np.zeros(14),adaptive=np.zeros(61))
    raw=np.load(work/'artificial.npy',allow_pickle=False)
    answers,_=infer.predict(raw,params,(weight,unrelated,0.))
    assert len(answers)==55
    select=[p+'_'+a for p in ('raw','aligned') for a in (
            'pool','global','local','elliptic5','template5','multiscale4')]
    with (work/'reference.npz').open('xb') as f:
        np.savez(f,**{k:answers[k] for k in select})


def compare(d):
    sys.path.insert(0,str(HERE))
    import local_phase,methods,synthetic
    for name in ('local_phase','controls','observation','methods'):
        assert Path(sys.modules[name].__file__).resolve()==HERE/(name+'.py')
    rows=[synthetic.get(case) for case in synthetic.CASES]
    rows.extend(synthetic.drift(i,pulse=bool(i%2)) for i in range(1,15))
    raw=np.array(rows)
    assert raw.shape==(20,16,2,128,128)
    with tempfile.TemporaryDirectory(prefix='Deterministic parity ') as temp:
        work=Path(temp)
        with (work/'artificial.npy').open('xb') as f:np.save(f,raw,allow_pickle=False)
        subprocess.run([sys.executable,'-IB',str(Path(__file__).resolve()),str(d),'--reference',str(work)],
                       cwd=work,check=True,timeout=35)
        with np.load(work/'reference.npz',allow_pickle=False) as z:
            expected={k:z[k] for k in z.files}
    weights=local_phase.load_weights()
    batch=methods.estimate(methods.make_inputs(raw),weights)
    one=[methods.predict_one(a,weights) for a in raw]
    single={name:np.stack([x[name] for x in one]) for name in methods.NAMES}
    output=dict(reference_design=DESIGN,examples=len(raw),method_count=len(expected),
                inputs_sha256=hashlib.sha256(raw.tobytes()).hexdigest(),comparisons=[])
    for mode,observed in [('batch',batch),('single',single)]:
        assert tuple(expected)==tuple(observed)==methods.NAMES
        for name,x in expected.items():
            y=observed[name]
            sx=np.stack(np.gradient(x,axis=(-2,-1)),axis=1)[:,:,8:120,8:120]
            sy=np.stack(np.gradient(y,axis=(-2,-1)),axis=1)[:,:,8:120,8:120]
            assert x.shape==y.shape==(20,128,128)
            assert sx.shape==sy.shape==(20,2,112,112)
            rec=dict(mode=mode,method=name,dtype=str(y.dtype),
                     byte_equal=x.dtype==y.dtype and x.tobytes()==y.tobytes(),
                     gradient_equal=sx.dtype==sy.dtype and sx.tobytes()==sy.tobytes(),
                     max_difference=float(abs(x-y).max()),
                     max_gradient_difference=float(abs(sx-sy).max()),
                     phase_sha256=hashlib.sha256(x.tobytes()).hexdigest())
            output['comparisons'].append(rec)
    for path in methods.PATHS:
        for index,example in enumerate(raw):
            separate=methods.predict_one(example,weights,(path,))
            assert len(separate)==6
            assert all(value.tobytes()==expected[name][index].tobytes()
                       and value.dtype==expected[name][index].dtype for name,value in separate.items())
    output['separate_path_comparisons']=len(raw)*len(expected)
    print(json.dumps(output,allow_nan=False,indent=2),flush=True)
    assert all(r['byte_equal'] and r['gradient_equal'] for r in output['comparisons'])


if __name__=='__main__':
    sys.addaudithook(guard)
    p=argparse.ArgumentParser()
    p.add_argument('source',type=Path)
    p.add_argument('--reference',type=Path)
    a=p.parse_args()
    if a.reference is None:compare(a.source.resolve())
    else:original(a.source.resolve(),a.reference)
