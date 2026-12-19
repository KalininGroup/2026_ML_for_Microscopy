"""Check the portable threshold representation and a deterministic software fixture only."""
import sys,os,math,json
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parent))
for name in ('OMP_NUM_THREADS','MKL_NUM_THREADS','VECLIB_MAXIMUM_THREADS','OPENBLAS_NUM_THREADS',
             'NUMEXPR_NUM_THREADS','NUMBA_NUM_THREADS'):os.environ[name]='1'
import common as c
import numpy as np
import policy

def boundaries(original=None):
    blocks=c.read(c.SET)
    q=policy.prepare(c.pin_params())
    seen=0;tested=0
    for code in c.UNITS:
        for arm in c.ARMS:
            g=q[str(code)][arm]
            cur=g['continuous']
            floor=blocks[str(code)][arm]['continuous']['minimum']
            threshold=np.array([-np.inf if x=='always' else np.inf if x=='never' else x for x in floor])
            if original is not None:
                prev=original[str(code)][arm]['continuous']
                assert prev['gate']==cur['gate'] and len(prev['table'])==19200
                full=np.asarray(prev['table'])
            for k,x in enumerate(threshold):
                seen+=1
                vals=(math.nextafter(x,-math.inf),x,math.nextafter(x,math.inf)) if math.isfinite(x) else (0.,)
                for v in vals:
                    scores=np.full(150,v)
                    mask=policy.ratios(scores,cur['table'])>cur['gate']
                    assert np.array_equal(mask,scores>threshold)
                    if original is not None:assert np.array_equal(mask,policy.ratios(scores,full)>cur['gate'])
                    index=np.flatnonzero(mask)
                    a=np.zeros((150,3));a[:,2]=scores
                    assert policy.take(a,'continuous',g)==(int(index[-1]+1) if len(index) else 0)
                    tested+=1
            if code==8:
                p=g['tuned']
                if original is not None:assert original[str(code)][arm]['tuned']==p
                a=np.zeros((150,3));a[:,2]=p['H']
                assert policy.take(a,'tuned',g)==0
                a[:,2]=p['cut'];a[:p['trigger']-1,2]=math.nextafter(p['H'],math.inf)
                assert policy.take(a,'tuned',g)==p['trigger']-1
                a[p['trigger']-1,2]=math.nextafter(p['H'],math.inf)
                assert policy.take(a,'tuned',g)==150
            a=np.zeros((150,3));a[:,2]=4.25
            assert policy.take(a,'archived',g)==0
    assert seen==1500
    print('PASS',seen,'rank boundaries,',tested,'tie and boundary cases, Tuned and fixed equality handling.')

def fixture():
    import predict,grade
    image,y=predict.benchmark.compare.illustration.synthetic()
    params=policy.prepare(c.pin_params())
    reader=predict.benchmark.Readers()
    masks=predict.masks(1)
    for k in c.UNITS:
        for s in c.STRESSES:
            v,_=predict.observation(image,1,k,masks[k][0],s)
            w,m,_,_=predict.benchmark.draw(image,1,c.TAGS[k],s)
            assert np.array_equal(masks[k][0],m) and v.tobytes()==w.tobytes()
    for flat in (False,True):
        data=[]
        for row in predict.predict(1,0,np.ones_like(image) if flat else image,masks,reader,params):
            item=json.loads(json.dumps(row,allow_nan=False))
            data.extend(grade.scored(item,y,params))
        assert len(data)==124
        if flat:assert all(not r['valid'] and not r['calls'] for r in data)
        else:assert any(r['valid'] and r['calls'] for r in data)
    print('PASS deterministic illustration and refusal fixtures. No study data used.')

if __name__=='__main__':
    c.pins();boundaries();fixture()
