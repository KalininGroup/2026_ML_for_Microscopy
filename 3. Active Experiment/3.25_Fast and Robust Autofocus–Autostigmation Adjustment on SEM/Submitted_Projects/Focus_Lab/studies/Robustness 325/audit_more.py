from study import *
from paths325 import motion
import pandas as pd
def job(v):
    a=read(v);m=len(a)//2
    pts=cases(v);ext=[]
    for name,i in [('weak',17),('total',0),('fft',18)]:
        arr=a[:,:,:,i]
        for maximum in (1,2):
            q=[(m,m,m)];seen=set(q)
            for p in q:
                for j in range(3):
                    for step in range(1,maximum+1):
                        for d in (-step,step):
                            b=list(p);b[j]+=d
                            if not 0<=b[j]<len(a):continue
                            b=tuple(b)
                            if b not in seen and arr[b]<arr[p]:seen.add(b);q.append(b)
            ext.append(dict(v=v,score=name,step=maximum,rate=sum(tuple(u+m for u in s) in seen for s in pts)/len(pts)))
    g=pd.read_csv(L/'paths'/f'{v}.csv.gz',dtype={'path':str},keep_default_na=False).query("arm=='agreement' and split=='date' and seed==325 and cap in (25,50)")
    long=g[g.cap==50].set_index(['z','x','y'])
    reasons=[]
    for r in g[(g.cap==25)&(g.exact==0)].itertuples():
        s=r.z,r.x,r.y
        p=np.sum([s]+decode(r.path),axis=0)+m
        q=p+np.vstack([np.eye(3,dtype=int),-np.eye(3,dtype=int)])
        if r.exit:tag='exit'
        elif r.first:tag='left'
        elif q.min()<0 or q.max()>=len(a):tag='outside'
        elif (a[tuple(q.T)][:,17]<a[tuple(p)][17]).all():
            tag='peak_real' if r.synthetic==0 and np.abs(q-m).max()<=m-2 else 'peak_extended'
        else:tag='other'
        b=long.loc[s]
        reasons.append(dict(v=v,group=tag,z=s[0],x=s[1],y=s[2],end=str(tuple(map(int,p-m))),fixed=int(b.exact),same=int(r.path==b.path),cap=int(r.requests==25)))
    check=pd.read_csv(D/'ablation'/f'{v}.csv.gz',dtype={'path':str},keep_default_na=False)
    orig=check[check.variant=='m111'].set_index(['seed','z','x','y'])
    variants=[]
    for k,b in check.groupby('variant'):
        q=b.set_index(['seed','z','x','y'])
        idx=q.path!=orig.path
        if k not in ('rescue','two','opposite','reverse_two'):continue
        for key,r in q[idx].iterrows():
            x=orig.loc[key]
            assert r.path.startswith(x.path)
            s=key[1:];pose=tuple(map(int,np.sum([s]+decode(x.path),axis=0)))
            steps=decode(r.path)
            win,left,extn,d,rev,visit,post=motion(s,steps,m-2)
            assert win==r.exact and left==r.exit and d==r.travel and r.strict==int(win and extn==0)
            variants.append(dict(v=v,date=DATES[v],arm=k,seed=key[0],start=str(s),pos=str(pose),shift=str(steps[x.requests-1]),rescued=win-int(x.exact),strict=r.strict-int(x.strict),extra=r.requests-x.requests))
    return ext,reasons,variants
def summary():
    z=pd.read_csv(D/'transitions.csv')
    g=z.groupby('group').agg(misses=('fixed','size'),at25=('cap','sum'),success50=('fixed','sum'),same=('same','sum'))
    print(g);g.to_csv(D/'transitions_summary.csv')
    h=z[z.v.isin(['vol_14','vol_16','vol_21','vol_24','vol_35'])]
    h.groupby(['v','group']).agg(misses=('fixed','size'),success50=('fixed','sum')).to_csv(D/'hard_misses.csv')
    q=pd.read_csv(D/'rescue_events.csv');r=q[q.rescued!=0]
    print(r.groupby(['v','pos','shift'])[['rescued','strict']].sum())
    r.groupby(['v','date','pos','shift','seed'])[['rescued','strict']].sum().to_csv(D/'rescued.csv')
    a=pd.read_csv(D/'geometry.csv')
    b=pd.read_csv(D/'extended.csv').pivot(index=['v','score'],columns='step',values='rate').reset_index().rename(columns={1:'padded_one',2:'padded_two'})
    a=a.merge(b,on=['v','score'])
    assert (a.one<=a.padded_one).all() and (a.two<=a.padded_two).all()
    ag=a.groupby('score')[['one','two','padded_one','padded_two']].mean()
    ag.to_csv(D/'landscape.csv');print(ag)
if __name__=='__main__':
    with ProcessPoolExecutor(4)as pool:results=list(pool.map(job,VOLS))
    for j,key in enumerate(('extended','transitions','rescue_events')):save(key+'.csv',[r for res in results for r in res[j]])
    summary()

