"""Only the outer training split supplies labels; this stage writes decisions before scoring."""
from pathlib import Path
import sys,json,hashlib,os
import numpy as np
import pandas as pd
import evidence as ev
sys.path.insert(0,str(Path('official/src').resolve()))
from reliable_sem.core import Dataset,Replay
from reliable_sem.benchmark import budget_matched_random
B,H='bse_low','bse_high'
R=Path('results')
C=json.loads(Path('protocol.json').read_text())
T=C['tol_pp']
def sha(path): return hashlib.sha256(Path(path).read_bytes()).hexdigest()
def dump(p,o): Path(p).write_text(json.dumps(o,indent=2,allow_nan=False,default=lambda x:x.item()))
def scale(k): return k.split('_')[-2]
def prepare(ds,h,tr):
    assert len(tr)==8 and h not in {r['specimen'] for r in tr}
    donors=sorted(set(r['specimen'] for r in tr))
    assert len(donors)==2
    grids={}; paired={}
    for r in tr:
        k=r['roi']; paired[k]=dict(held=h,validation=r['specimen'],roi=k,scale=scale(k))
    for view,tag in [(B,'low'),(H,'high')]:
        data=[]
        for r in tr:
            k=r['roi'];a=ds.image(k,view); y=ds.label(k)
            data.append((k,r['specimen'],a,y,ev.sample(k,a,y,C)))
        grid=[ev.train([d[4] for d in data if d[1]==s or s is None],C) for s in [None]+donors]
        grids[view]=grid
        for k,sp,a,y,_ in data:
            other=1-donors.index(sp)
            assert donors[other]!=sp and h not in donors
            pred,_=ev.predict(a,[grid[1+other]],C)
            paired[k]['fit']=donors[other]
            for f in ['directional','net','value','gain','loss']:
                paired[k][tag+'_'+f]=pred[f]
            paired[k][tag+'_error']=abs(pred['value']-100*y.mean())
    inner=list(paired.values())
    return grids,inner,ev.license_high(inner,T),donors

def test_fold(ds,h,te,grid,permit,donors):
    # Cache only after a successful Replay.request, scoped to this held specimen.
    memo={}; out=[]; files={}
    def trial(r,name,rule,allow=False,forced=False):
        k=r['roi']; assert r['specimen']==h and h not in donors
        reads=[]
        def load(key,view):
            assert key==k and (not reads and view==B or reads==[B] and view==H)
            reads.append(view)
            return ds.image(key,view)
        api=Replay(r,load)
        def get(view):
            obs=api.request(view)
            key=(k,view)
            if key not in memo:
                memo[key],files[key]=ev.predict(obs.image,grid[view],C)
            return memo[key]
        low=get(B)
        first=ev.decide(low,T,rule,allow)
        if forced:first='Acquire'
        final=first; kept=B; high=None
        if first=='Acquire':
            high=get(H)
            final=ev.follow(high,T)
            if name=='HighAll':
                final='Accept';kept=H
            elif low['directional']<=T: final='Accept'
            elif final=='Accept': kept=H
        assert reads==api.requested
        assert np.isclose(api.cost,sum(api.available[v]*1e6*1024**2 for v in reads))
        out.append(dict(specimen=h,roi=k,scale=scale(k),policy=name,donors=donors,
                        first=first,action=final,kept=kept,requested=reads,cost=api.cost,
                        low=low,high=high,value=(low if kept==B else high)['value']))
    for r in te:
        for name,rule in [('V4-0','all'),('Net','net'),('Directional','directional'),('Donors','donor'),('Joint','joint')]:
            trial(r,name,rule)
        trial(r,'Licensed','directional',permit['enabled'])
    for r in te:
        trial(r,'Retry','directional',True)
    # Independent paid arms, deliberately after the sequential decisions.
    costs=[r['views'][H]['dwell_s']*1e6*1024**2 for r in te]
    order=np.argsort([-memo[(r['roi'],B)]['directional'] for r in te],kind='stable')
    for n in range(5):
        chosen=set(order[:n])
        for seed in range(-1,20):
            use=chosen if seed<0 else budget_matched_random(costs,chosen,seed)
            for i,r in enumerate(te):
                trial(r,f'Batch_{n}_{seed}','directional',forced=i in use)
    for r in te:trial(r,'HighAll','directional',forced=True)
    for (k,v),m in files.items():
        np.savez_compressed(R/(k+'_'+v+'.npz'),base=m[0],a=m[1],b=m[2],coarse=m[3])
    return out

def main():
    R.mkdir(exist_ok=True)
    assert sha('protocol.json')==Path('logs/freeze.sha256').read_text().split()[0]
    ds=Dataset('data/processed');assert not ds.synthetic
    rows=[];grants={};traces=[]
    for h,tr,te in ds.folds():
        grid,inside,ok,donors=prepare(ds,h,tr)
        grants[h]=ok;rows.extend(inside)
        print('Excluded',h,'training license',ok,flush=True)
        traces+=test_fold(ds,h,te,grid,ok,donors)
    pd.DataFrame(rows).to_csv(R/'training.csv',index=False)
    dump(R/'licenses.json',grants)
    dump(R/'trajectories.json',traces)
    targets=[Path('protocol.json'),Path('evidence.py'),Path('replay.py'),R/'trajectories.json',*sorted(R.glob('*.npz'))]
    dump(R/'sealed.json',{str(p):sha(p) for p in targets})
    print('Decisions sealed',len(traces))
if __name__=='__main__':main()
