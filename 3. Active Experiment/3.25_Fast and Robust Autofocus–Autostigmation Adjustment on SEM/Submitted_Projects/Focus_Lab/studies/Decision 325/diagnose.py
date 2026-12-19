from pathlib import Path
import numpy as np,os,csv,gzip,json,pandas as pd,sys
D=Path(__file__).parent
P=Path(os.environ['PACK325'])
sys.path.insert(0,str(P/'code'))
from signals import read,VOLS,DATES
from replay import decode
def one(v):
    a=read(v);m=len(a)//2
    state=[]
    sides=np.vstack([np.eye(3,dtype=int),-np.eye(3,dtype=int)])
    grid=np.indices(a.shape[:3]).transpose(1,2,3,0)-m
    def val(pos,i):return a[tuple((pos+m).T)+(i,)]
    # Precompute the terminal landscape; only the evaluator sees this.
    end=grid[1:-1,1:-1,1:-1].reshape(-1,3)
    topo={}
    for i in [17,0]:
        base=val(end,i)
        rise=np.stack([val(end+s,i)-base for s in sides],axis=1)
        topo[i]={tuple(p):float(x)for p,x in zip(end,rise.max(axis=1))}
    with gzip.open(P/'results/focus/clean'/(v+'.csv.gz'),'rt')as f:
        for r in csv.DictReader(f):
            if r['rule']!='agreement'or r['cap']!='25'or r['split']!='date':continue
            r['date']=DATES[v]
            start=tuple(int(r[c])for c in 'zxy')
            seq=np.cumsum([start]+decode(r['path']),axis=0)
            n=len(seq);p=seq[-1];t=tuple(p)
            error=abs(p);hit=np.where((seq==0).all(1))[0]
            seen=int(hit[0])+1 if len(hit)else 0
            ok=r['outcome']=='success';assert bool(ok)==bool(not error.any())
            ext=r['outcome']=='left_area'
            visited={tuple(q)for q in seq}
            weak=topo[17].get(t);scale=topo[0].get(t)
            assert n==int(r['requests'])
            limited=(n>=24)
            why=('success' if ok else 'exit'if ext else 'left_expert' if seen else 'margin'if weak is None else 'both_peak' if weak<0 and scale<0 else 'weak_peak_only' if weak<0 else 'scale_peak_only' if scale<0 else 'neither_peak')
            check=sum(tuple(p+j)in visited for j in sides)
            near=error.sum()==1
            state.append([v,r['date'],*start,r['seed'],n,seen,ok,n-len(visited),n-seen if ok else 0,seen>0 and seen<=20,ok and n<=20,why,*p,check,limited,near,int(r['synthetic'])>0,int(r['probe']),int(r['override'])])
    return pd.DataFrame(state,columns='v date z x y seed n first ok revisits after_hit reached20 done20 why dz dx dy sides tight near synthetic probe override'.split())
if __name__=='__main__':
    df=pd.concat([one(v)for v in VOLS],ignore_index=True)
    assert len(df)==76038 and df.ok.sum()==61525
    df.to_csv(D/'diagnosis.csv.gz',index=False)
    print(df.groupby('v')[['ok','n','revisits','reached20','done20']].mean().mean())
    print(df[df.ok].groupby('v')[['after_hit','first','revisits']].mean().mean())
    print(df.groupby('why').agg(n=('ok','size'),at24=('tight','sum'),near=('near','sum'),revisits=('revisits','mean'),checked=('sides','mean')).round(2))
    t=df[~df.ok].groupby(['v','why']).size().unstack().fillna(0).astype(int);t.to_csv(D/'failures.csv')
    print(t.loc[['vol_14','vol_16','vol_21','vol_24','vol_35']].to_string())
    print(df[~df.ok].groupby(['v','dz','dx','dy']).size().nlargest(12))

