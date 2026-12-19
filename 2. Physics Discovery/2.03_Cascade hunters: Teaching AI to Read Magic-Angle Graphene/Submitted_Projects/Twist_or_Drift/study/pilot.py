"""Small controlled end-to-end check before scaling up. All rows are development only."""
from pathlib import Path
import numpy as np
import sys, json, time, argparse, datetime
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'src'))
from chreal.library import Library
from pairs import generate
from profile_gate import profile,search,gold

def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--out',type=Path,required=True)
    parser.add_argument('--cpu',action='store_true')
    a=parser.parse_args()
    a.out.mkdir(exist_ok=True,parents=True)
    lib=Library()
    ids=[2,18,51,80]
    X,Y,meta=generate(lib,ids,312615)
    results=dict(start=datetime.datetime.now(datetime.timezone.utc).isoformat())
    print('pilot',X.shape,Y.shape,len(meta),flush=True)
    for name,Q in [('wide',X),('zoom',Y)]:
        S=search(name)
        if not a.cpu:
            test=Q[[0,1]] if name=='wide' else Q[[0,9,18,31]]
            before=time.perf_counter()
            ref=gold(lib,S,test,ids)
            t=time.perf_counter()-before
            actual,gp=profile(lib,S,test,items=ids)
            gap=float(np.max(np.abs(actual-ref)))
            selected=bool(np.all(actual.min(axis=-1).argmin(axis=1)==ref.min(axis=-1).argmin(axis=1)))
            assert gap<5e-5 and selected,(name,gap,selected)
            results[name+'_parity']=dict(max_error=gap,same_material=selected,cpu_seconds=t,gpu=gp)
            print(name,'check',gap,selected,flush=True)
        loss,stats=profile(lib,S,Q,devices=None if a.cpu else (0,1,2,3))
        results[name]=stats
        print(name,stats,flush=True)
        np.save(a.out/(name+'.npy'),loss)
    (a.out/'pairs.json').write_text(json.dumps(meta,indent=2))
    (a.out/'pilot.json').write_text(json.dumps(results,indent=2))
if __name__=='__main__':main()
