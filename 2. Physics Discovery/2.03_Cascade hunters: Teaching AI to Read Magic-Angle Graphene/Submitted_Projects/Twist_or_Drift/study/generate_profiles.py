"""Generate and fit unlabelled observations. Each complete block is restartable.

Pass labels only to the evaluation stage. The optional CPU backend uses the core
float64 reference. GPU IDs index CUDA_VISIBLE_DEVICES. Inputs remain local.
"""
from pathlib import Path
import numpy as np
import sys, json, time, argparse, datetime, hashlib, os
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'src'))
from chreal.library import Library
from pairs import generate
from profile_gate import profile,search

def utc():
    return datetime.datetime.now(datetime.timezone.utc).isoformat()

def write(path,content):
    tmp=path.with_suffix(path.suffix+'.tmp')
    with tmp.open('wb') as f:
        if isinstance(content,np.ndarray):np.save(f,content,allow_pickle=False)
        else:f.write((json.dumps(content,sort_keys=True,indent=2)+'\n').encode())
    tmp.replace(path)

def array_hash(A):
    return hashlib.sha256(np.ascontiguousarray(A).tobytes()).hexdigest()

def one(lib,ids,a,rep):
    out=a.out/('r%03d'%rep)
    out.mkdir(exist_ok=True,parents=True)
    spec=dict(seed=a.seed,rep=rep,kind=a.kind,stress=a.stress,delta=a.delta,ids=ids)
    if (out/'done.json').exists():
        assert json.loads((out/'done.json').read_text())['config']==spec
        print('skip',str(out),flush=True)
        return
    t=time.perf_counter()
    summary=dict(start=utc(),config=spec)
    X,Y,meta=generate(lib,ids,seed=a.seed,rep=rep,kind=a.kind,stress=a.stress,delta=a.delta)
    summary.update(sim_seconds=round(time.perf_counter()-t,4),source_sha256=array_hash(X),target_sha256=array_hash(Y))
    print(utc(),'simulated',str(out),X.shape,Y.shape,summary['sim_seconds'],flush=True)
    write(out/'label.json',meta)
    write(out/'survey.npy',X)
    write(out/'target.npy',Y)
    devices=None if a.devices=='cpu' else tuple(map(int,a.devices.split(',')))
    for role,kind,Q in [('source','wide',X),('target',a.kind,Y)]:
        path=out/(role+'_profile.npy')
        if role=='source' and a.source:
            ref=a.source/out.name
            frozen=json.loads((ref/'done.json').read_text())
            assert frozen['source_sha256']==array_hash(X)
            scores=np.load(ref/'source_profile.npy',allow_pickle=False)
            assert array_hash(scores)==frozen['source']['loss_sha256']
            stats=dict(reused=True)
        else:
            S=search(kind)
            scores,stats=profile(lib,S,Q,devices=devices,chunk=a.chunk)
            assert scores.shape==(len(Q),len(lib),len(S.maps))
        stats['loss_sha256']=array_hash(scores)
        write(path,scores)
        summary[role]=stats
        print(utc(),role,scores.shape,round(stats.get('seconds',0),2),[w['items'] for w in stats.get('workers',[])],flush=True)
    summary.update(end=utc(),total_seconds=round(time.perf_counter()-t,4))
    write(out/'done.json',summary)

def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--out',type=Path,required=True)
    parser.add_argument('--source',type=Path)
    parser.add_argument('--seed',type=int,required=True)
    parser.add_argument('--kind',choices=['zoom','widebias','widegate','wide'],default='zoom')
    parser.add_argument('--stress',choices=['primary','curved','noise','common','continuous'],default='primary')
    parser.add_argument('--delta',type=float,default=.02)
    parser.add_argument('--reps',type=int,default=1)
    parser.add_argument('--start',type=int,default=0)
    parser.add_argument('--devices',default='0,1,2,3')
    parser.add_argument('--chunk',type=int,default=32)
    parser.add_argument('--size',type=int,default=86)
    a=parser.parse_args()
    lib=Library()
    assert len(lib)==86
    ids=list(range(a.size))
    for rep in range(a.start,a.start+a.reps):one(lib,ids,a,rep)
if __name__=='__main__':main()
