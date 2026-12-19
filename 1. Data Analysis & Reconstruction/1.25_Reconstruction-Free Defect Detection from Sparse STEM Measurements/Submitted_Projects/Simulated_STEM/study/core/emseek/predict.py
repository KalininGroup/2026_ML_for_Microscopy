"""Physical comparisons with masked pixels only. No annotation files are read in this process."""
import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parent))
from common import *
import policy,mask_check
import numpy as np,scipy
sys.path.insert(0,str(K))
import benchmark
def masks(fid):
    result={}
    for k in UNITS:
        t=time.perf_counter_ns()
        m=benchmark.compare.prescribed(TAGS[k],fid)
        ms=(time.perf_counter_ns()-t)/1e6
        assert int(m.sum())==UNITS[k] and np.array_equal(m,mask_check.addresses(k,[24081507,fid,0,k]))
        result[k]=m,ms
    return result
def observation(image,fid,code,m,stress):
    t=time.perf_counter_ns()
    v=image[m].copy()
    clock=time.perf_counter_ns()-t
    if stress=='read_noise':
        v+=np.random.default_rng([24081507,fid,0,code,955]).normal(0,.25*v.std(),len(v)).astype('float32')
    t=time.perf_counter_ns()
    z=np.full(m.shape,np.nan,np.float32);z[m]=v
    clock+=time.perf_counter_ns()-t
    return z,clock/1e6
def predict(fid,i,image,maskset,reader,params):
    assert image.shape==(1024,1024) and image.dtype==np.float32 and np.isfinite(image).all()
    for j,k in enumerate(UNITS):
        m,mask_ms=maskset[k]
        for s,stress in enumerate(STRESSES):
            z,packet_ms=observation(image,fid,k,m,stress)
            reverse=bool((i+j+s)%2)
            t=time.perf_counter_ns()
            pair=reader.pair(z,m,TAGS[k],reverse)
            overhead=(time.perf_counter_ns()-t)/1e6-sum(v['attempt_ms'] for v in pair.values())
            assert overhead>=0
            decisions={}
            for a,row in pair.items():
                decisions[a]=policy.decide(row,k,params[str(k)][a])
                assert decisions[a]['archived']['n']==row['flags']
            yield dict(fid=fid,code=k,stress=stress,positions=UNITS[k],mask_ms=mask_ms,packet_ms=packet_ms,
                       validation_ms=overhead,support=digest(m.tobytes()),values=digest(z[m].tobytes()),reverse=reverse,
                       pair=pair,decisions=decisions)
def main():
    start();verify(O/'frozen.sha256')
    reader=benchmark.Readers();assert reader.name=='physical'
    params=policy.prepare(pin_params())
    dump(O/'environment.json',dict(python=sys.version,numpy=np.__version__,scipy=scipy.__version__,
                pillow=__import__('PIL').__version__,kit=sha(K/'SHA256SUMS'),rules=sha('policy.py')))
    seen=set();records=[];count=0
    with (O/'predictions.jsonl').open('x') as stream:
        for i,fid in enumerate(IDS):
            guard()
            maskset=masks(fid)
            path=member(fid)
            image=benchmark.compare.field(path)
            assert path==member(fid)
            h=digest(image.tobytes());assert h not in seen
            seen.add(h)
            records.append(dict(fid=fid,original_png=items()[fid][0],decoded=h))
            for x in predict(fid,i,image,maskset,reader,params):
                print(json.dumps(x,separators=(',',':'),allow_nan=False),file=stream);count+=1
            print('completed images',i+1,'cpu',round(elapsed(),3),flush=True)
    assert len(seen)==len(IDS) and count==210
    rows(O/'images.csv',records)
    seal('predictions',['predictions.jsonl','images.csv','environment.json']);guard()
if __name__=='__main__':
    if sys.argv[1:]==['--check']:pins();print('import verified',Path(__file__).name)
    else:main()
