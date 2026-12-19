"""Fixed-size alternative fields cut from identical noise realizations.

Profiling is blind to acquisition labels other than observed sampling axes. By
default only the 81 x 33 selections are kept. All use the same wide reference.
"""
from pathlib import Path
import numpy as np
import sys,json,time,argparse,traceback
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'src'))
from chreal.library import Library
from pairs import generate,axes
from profile_gate import profile,search
from generate_profiles import write,utc,array_hash

def cut(X,kind):
    a,b=axes('reservoir');v,g=axes(kind)
    u=np.searchsorted(a,v);z=np.searchsorted(b,g)
    np.testing.assert_array_equal(a[u],v);np.testing.assert_array_equal(b[z],g)
    return np.ascontiguousarray(X[:,u,:][:,:,z])

def acquire(lib,ids,a,rep):
    name='r%03d'%rep
    def planned(k):
        return dict(seed=a.seed,rep=rep,kind=k,stress=a.stress,delta=a.delta,ids=ids)
    def todo(k):
        p=a.out/k/name/'done.json'
        if not p.exists():return True
        assert json.loads(p.read_text())['config']==planned(k)
        return False
    kinds=[k for k in a.fields if todo(k)]
    if not kinds:return
    t=time.perf_counter();start=utc()
    X,Y,meta=generate(lib,ids,seed=a.seed,rep=rep,kind='reservoir',stress=a.stress,delta=a.delta)
    sim=round(time.perf_counter()-t,4)
    print(utc(),'simulated',a.stress,Y.shape,sim,flush=True)
    devices=None if a.devices=='cpu' else tuple(map(int,a.devices.split(',')))
    ref=(a.reference/name) if a.reference else None
    if ref:
        previous=json.loads((ref/'done.json').read_text())
        assert previous['source_sha256']==array_hash(X)
        assert previous['target_sha256']==array_hash(cut(Y,'zoom'))
        src=np.load(ref/'source_profile.npy')
        assert array_hash(src)==previous['source']['loss_sha256']
        sstats=dict(reused=True)
    else:
        src,sstats=profile(lib,search('wide'),X,devices=devices,chunk=a.chunk)
    sstats['loss_sha256']=array_hash(src)
    if a.keep_reservoir:
        pool=a.out/'pool'/name;pool.mkdir(parents=True,exist_ok=True)
        write(pool/'reservoir.npy',Y)
    for k in kinds:
        t=time.perf_counter()
        out=a.out/k/name;out.mkdir(parents=True,exist_ok=True)
        crop=cut(Y,k)
        if k not in ('wide','widebias','widegate'):assert crop.shape[1:]==(81,33)
        S=search(k)
        scores,stats=profile(lib,S,crop,devices=devices,chunk=a.chunk)
        stats['loss_sha256']=array_hash(scores)
        write(out/'survey.npy',X)
        write(out/'target.npy',crop)
        write(out/'source_profile.npy',src)
        write(out/'target_profile.npy',scores)
        write(out/'label.json',[dict({key:val for key,val in row.items() if key not in ('max_gap','n_out')},field=k,
                                     pool_n_out=row['n_out'],pool_max_gap=row['max_gap']) for row in meta])
        summary=dict(start=start,end=utc(),config=planned(k),source=sstats,target=stats,
                     shared_sim_seconds=sim,field_seconds=round(time.perf_counter()-t,4),
                     source_sha256=array_hash(X),target_sha256=array_hash(crop),pool_sha256=array_hash(Y))
        write(out/'done.json',summary)
        print(utc(),out,round(stats.get('seconds',0),2),[w['items'] for w in stats.get('workers',[])],flush=True)

def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--out',type=Path,required=True)
    parser.add_argument('--reference',type=Path)
    parser.add_argument('--seed',type=int,required=True)
    parser.add_argument('--fields',nargs='+',default=['zoom','bias33','gate33','both33','centre','anchors','hybrid','anchors_bias','hybrid_anchors'])
    parser.add_argument('--stress',choices=['primary','curved','noise','continuous','common'],default='primary')
    parser.add_argument('--delta',type=float,default=.02)
    parser.add_argument('--reps',type=int,default=1)
    parser.add_argument('--start',type=int,default=0)
    parser.add_argument('--devices',default='0,1,2,3')
    parser.add_argument('--chunk',type=int,default=32)
    parser.add_argument('--size',type=int,default=86)
    parser.add_argument('--keep-reservoir',action='store_true')
    a=parser.parse_args()
    lib=Library()
    assert len(lib)==86
    ids=list(range(a.size))
    for rep in range(a.start,a.start+a.reps):acquire(lib,ids,a,rep)
if __name__=='__main__':main()
