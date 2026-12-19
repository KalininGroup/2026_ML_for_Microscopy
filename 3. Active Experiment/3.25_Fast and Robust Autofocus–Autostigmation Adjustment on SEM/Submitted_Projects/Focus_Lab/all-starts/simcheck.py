"""Two full-volume trajectory comparisons against original SEM-FASTGym."""
import sys,os,hashlib
from pathlib import Path
w=Path(__file__).parent
repo=Path(os.environ['TSROOT'])
base=repo/'control-study'
sys.path[:0]=[str(w),str(base)]
os.environ['TRAVEL_ROOT']=str(repo)
os.environ['SEM_DATA']=str(w.parent/'sem_fastgym_v1')
import benchmark as b
from all_grid import run
from sem_fastgym import SEMSimulator
import numpy as np
from concurrent.futures import ProcessPoolExecutor
def check(v):
    ds=w.parent/'sem_fastgym_v1'
    sim=SEMSimulator(ds,volume_ids=[v],open_world_margin=None,max_steps=50,seed=325)
    p=dict(np.load(base/'features'/(v+'.npz')))
    score={tuple(x.tolist()):np.exp(q[0])+np.exp(q[1]) for x,q in zip(p['xyz'],p['x'])}
    h=max(z[0]for z in score)
    assert set(sim.start_offsets(v))==set(score)
    cache={}
    n=0
    for start in sorted(score):
        sim.reset(volume_id=v,start=start)
        trace=b.run(sim,None,'gradient',cache)
        end,t,_,_=run(start,h,'gradient',score,None,None,None)
        assert len(t)==len(trace) and all(tuple(a)==tuple(c) and tuple(q)==tuple(e) for (a,q),(c,e)in zip(t,trace)) and tuple(sim.result.final_offset)==end,(v,start)
        n+=1
    print(v,n,'official replay exact',flush=True)
if __name__=='__main__':
    with ProcessPoolExecutor(max_workers=2)as pool:list(pool.map(check,['vol_01','vol_14']))
