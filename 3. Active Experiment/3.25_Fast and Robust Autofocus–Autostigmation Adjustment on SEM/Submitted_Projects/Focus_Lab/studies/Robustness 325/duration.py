from study import *
from ablate import calibrate
from paths325 import motion
from focus_first import anis
def run(v):
    a=read(v);m=len(a)//2
    def frame(p,t):return a[tuple(q+m for q in p)]
    mat=np.array(MATS['date'][v]);threshold=calibrate(v,mat)
    with gzip.open(L/'paths'/f'{v}.csv.gz','rt')as f:
        baseline={(int(r['cap']),int(r['seed']),*(int(r[z])for z in 'zxy')):r for r in csv.DictReader(f) if r['arm']=='agreement' and r['split']=='date'}
    before={};rows=[]
    with gzip.open(D/'duration'/f'{v}.csv.gz','xt',newline='')as f:
        w=csv.writer(f);w.writerow('v date seed cap z x y reason exact strict first requests exit probe_cost delta path'.split())
        for k in (325,326,327):
            net=load(v,'date','full',k)
            for s in cases(v):
                ref=baseline[25,k,*s]
                p=np.sum([s]+decode(ref['path']),axis=0)+m
                q=p+np.vstack([np.eye(3,dtype=int),-np.eye(3,dtype=int)])
                if int(ref['exact']):reason='ok'
                elif int(ref['exit']):reason='exit'
                elif int(ref['first']):reason='left'
                elif q.min()<0 or q.max()>=len(a):reason='outside'
                elif (a[tuple(q.T)][:,17]<a[tuple(p)][17]).all():
                    reason='peak_real' if int(ref['synthetic'])==0 and np.abs(q-m).max()<=m-2 else 'peak_extended'
                else:reason='other'
                for cap in (20,25,30,40,50):
                    prev=baseline.get((cap,k,*s))
                    if prev is None:
                        path=compare(s,m-2,frame,net,cap,'agreement',mat)[4]
                    else:path=prev['path']
                    steps=decode(path);n=len(steps)+1
                    ok,ex,ext,_,_,first,_=motion(s,steps,m-2)
                    delta=cost=0
                    if not ex and n+2<=cap:
                        seq=np.cumsum([s]+steps,axis=0)
                        z,x,y=seq[-1]
                        seen=set(map(tuple,seq));l=(z-1,x,y);r=(z+1,x,y)
                        if l in seen and r in seen:
                            e=(anis(frame(r,0))-anis(frame(l,0)))@mat
                            if max(abs(e))>threshold:
                                h=int(np.argmax(abs(e)));d=int(np.sign(e[h]))
                                b=(z,x+d,y)if h==0 else (z,x,y+d)
                                if b not in seen:
                                    cost=1
                                    if max(map(abs,b))>m:delta=-ok
                                    elif frame(b,0)[0]>frame(seq[-1],0)[0]:delta=int(not any(b))-ok
                                    else:cost=2
                    w.writerow([v,DATES[v],k,cap,*s,reason,ok,int(ok and not ext),first,n,ex,cost,delta,path])
    return v
def report():
    import pandas as pd
    df=pd.concat(pd.read_csv(p,dtype={'path':str},keep_default_na=False) for p in (D/'duration').glob('*.gz'))
    assert len(df)==380190
    df['wins']=(df.delta>0).astype(int);df['losses']=(df.delta<0).astype(int)
    cols=['exact','strict','requests','exit','probe_cost','delta']
    t=df.groupby(['v','date','cap','seed'])[cols].mean()
    t.to_csv(D/'duration_volumes.csv')
    g=t.groupby('cap').mean().join(df.groupby('cap')[['wins','losses']].sum())
    g.to_csv(D/'duration_summary.csv');print(g.round(5))
    a=df.groupby(['cap','reason']).agg(n=('exact','size'),success=('exact','sum'),strict=('strict','sum'),rate=('exact','mean'))
    a.to_csv(D/'duration_classes.csv');print(a.loc[50])
    s=df[(df.cap==50)&df.reason.str.startswith('peak')].groupby(['v','reason']).agg(n=('exact','size'),success=('exact','sum'),rate=('exact','mean'))
    s.to_csv(D/'duration_peaks.csv')
    df[df.delta!=0].groupby(['cap','v','date'])[['wins','losses']].sum().to_csv(D/'duration_changes.csv')
if __name__=='__main__':
    (D/'duration').mkdir()
    with ProcessPoolExecutor(5)as pool:
        for i in pool.map(run,VOLS):print(i,flush=True)
    report()

