"""Descriptive audit of logged paths, not a new controller. Verify every override by replay.
Before inspection, compare observed final success to stopping at the identical prefix before the paid return.
Equal weight per volume and seed, date split and 25 requests. Stratify by whether stigmators change.
Also test the two scores on recorded adjacent focus positions, separately at fixed zero and nonzero stig.
"""
from pathlib import Path
import sys,os,gzip,csv
import numpy as np,pandas as pd
D=Path(__file__).parent
P=Path(os.environ['PACK325'])
sys.path.insert(0,str(P/'code'))
from signals import read,VOLS,DATES
from focus_eval import run
from learn import load
from replay import decode
import focus_first,json
mat=json.loads((P/'code/align.json').read_text())['date']
real=focus_first.cost
queries=[]
def record(p,t,k):
    queries.append((p,t))
    return real(p,t,k)
focus_first.cost=record
def process(v):
    a=read(v);m=len(a)//2
    frames=lambda p,t:a[tuple(q+m for q in p)]
    models={};runs=[];pairs=[]
    # Remove the two simulated layers on each side.
    h=m-2
    for z in range(-h,h):
        for x in range(-h,h+1):
            for y in range(-h,h+1):
                near,far=sorted([z,z+1],key=abs)
                diff=frames((near,x,y),0)-frames((far,x,y),0)
                pairs.append([v,DATES[v],max(abs(x),abs(y)),abs(near),np.sign(diff[17])/2+.5,np.sign(diff[0])/2+.5])
    with gzip.open(P/'results/focus/clean'/(v+'.csv.gz'),'rt')as f:
        for r in csv.DictReader(f):
            if (r['split'],r['rule'],r['cap'])!=('date','agreement','25'):continue
            k=int(r['seed']);start=tuple(int(r[c]) for c in 'zxy')
            ok=r['outcome']=='success';switch=int(r['override'])
            before=ok;changed=False;spent=0
            if switch:
                if k not in models:models[k]=load(v,'date','full',k)
                queries.clear()
                result=run(start,h,frames,models[k],25,'agreement',np.array(mat[v]),0)
                assert result==[r['outcome'],int(r['requests']),int(r['synthetic']),int(r['error']),r['path'],int(r['probe']),switch,int(r['late_keep'])],(v,start,r,result)
                assert len(queries)==1
                p,t=queries[0];spent=real(p,t,2)
                seq=np.cumsum([start]+decode(r['path']),axis=0)
                assert tuple(seq[-1-spent]-start)==p and tuple(seq[-1]-start)==t
                assert tuple(seq[-1]) in set(map(tuple,seq[:-spent]))
                changed=p[1:]!=t[1:]
                before=not seq[-1-spent].any()
            runs.append([v,DATES[v],k,*start,ok,before,switch,changed,spent,int(r['synthetic'])>0])
    return runs,pairs
if __name__=='__main__':
    runs=[];pairs=[]
    for v in VOLS:
        r,p=process(v);runs+=r;pairs+=p
    d=pd.DataFrame(runs,columns='v date seed z x y final before switch stig_changed cost simulated'.split())
    assert len(d)==76038 and d.final.sum()==61525 and d.groupby(['v','seed','z','x','y']).size().max()==1
    d['gain']=d.final&~d.before
    d['loss']=~d.final&d.before
    d['net']=d.final.astype(int)-d.before
    d.to_csv(D/'return_paths.csv.gz',index=False)
    print(d[d.switch==1].groupby(['stig_changed','simulated'])[['switch','gain','loss','cost']].sum())
    a=d.groupby(['v','date','seed'])[['switch','before','final','net','cost']].mean()
    print(a.mean(),a.groupby(level=1).mean())
    a.to_csv(D/'return_volumes.csv')
    b=pd.DataFrame(pairs,columns='v date max_stig near_z search multiscale'.split())
    t=b.groupby(['v','date','max_stig'])[['search','multiscale']].mean()
    print(t.groupby(level=2).mean())
    t.to_csv(D/'adjacent_focus.csv')

