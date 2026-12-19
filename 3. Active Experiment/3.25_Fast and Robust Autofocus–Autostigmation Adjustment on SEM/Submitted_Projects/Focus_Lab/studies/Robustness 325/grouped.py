from study import *
from dual import mag
from angular import anis,unit
import learn
dates=sorted(set(DATES.values()))
assert len(dates)==7
bins={v:(0 if mag[v]<=10000 else 1 if mag[v]<=20000 else 2)for v in mag}
def jobs():
    # Entire adjacent dates held out jointly. Magnification groups contain disjoint values, unknowns excluded.
    for i,vals in enumerate(([0],[1],[2,3],[4],[5,6])):
        val=[v for v in VOLS if dates.index(DATES[v])in vals]
        yield 'block',i,[v for v in VOLS if v not in val],val
    for i in range(3):
        yield 'mag',i,[v for v in VOLS if v in mag and bins[v]!=i],[v for v in VOLS if bins.get(v)==i]
def matrix(train):
    mats=[]
    for v in train:
        a=anis(read(v)[2:-2,2:-2,2:-2]);m=len(a)//2
        q=np.indices((len(a),len(a))).reshape(2,-1).T
        mats.append(unit((a[m+1]-a[m-1]).reshape(-1,2)).T@unit(m-q)/len(q))
    u,_,vt=np.linalg.svd(np.mean(mats,axis=0));return u@vt
def fit(job):
    name,i,train,val=job
    assert not set(train)&set(val)
    if name=='block':assert not {DATES[v]for v in train}&{DATES[v]for v in val}
    else:assert not {mag[v]for v in train}&{mag[v]for v in val}
    # Reuse the published local fitting routine. "volume" is its arbitrary split mode.
    idx=100+i+10*int(name=='mag')
    learn.ROOT=D/'refit'
    details=learn.fit(('volume',dict(fold=idx,train=train,val=val),'full',325))
    with np.load(learn.path('volume',idx,'full',325)) as f:net=dict(f)
    M=matrix(train);out=[]
    for v in val:
        a=read(v);m=len(a)//2
        def frame(p,t):return a[tuple(q+m for q in p)]
        for s in cases(v):
            for rule in ('agreement','combined','plain'):
                result,n,ext,err,path=compare(s,m-2,frame,net,25,rule,M)
                success=int(result=='success')
                out.append(dict(split=name,group=i,v=v,date=DATES[v],arm=rule,z=s[0],x=s[1],y=s[2],exact=success,strict=int(success and not ext),exit=int(result=='left_area'),requests=n,path=path))
    save('refit/'+name+str(i)+'.csv',out)
    return dict(group=name+str(i),training=train,validation=val,matrix=M.tolist(),details=details)
if __name__=='__main__':
    from design import check
    check()
    (D/'refit/weights').mkdir(parents=True)
    with ProcessPoolExecutor(3)as pool:
        rows=[]
        for r in pool.map(fit,jobs()):print(r['group'],r['details'],flush=True);rows.append(r)
        (D/'refit/folds.json').write_text(json.dumps(rows,indent=2))

