"""Score decisions on the frozen agreement policy's measured prefixes; replay every selected prefix."""
from partial import *
from trust import eligible,describe,score
from train_stop import trust_model
def batch(v,seed,split):
    records=ref(v,split,25,'agreement',seed)
    assert len(records)==len(cases(v))
    grid=read(v);mid=len(grid)//2;h=mid-2
    pts=[];advanced=[];previous=[];keys=[];brackets=[];bracket_keys=[]
    for j,(s,r)in enumerate(records.items()):
        p=s;hist={};high=-np.inf;ext=0
        for k,d in enumerate([(0,0,0)]+decode(r[4]),1):
            p=tuple(a+b for a,b in zip(p,d))
            if max(map(abs,p))>mid:break
            ext+=max(map(abs,p))>h
            y=grid[tuple(q+mid for q in p)]
            hist[p]=y;high=max(high,y[0])
            if k>=r[1] or k<3 or y[0]<high:continue
            lo,hi=(hist.get((p[0]+j,p[1],p[2]))for j in (-1,1))
            focus_bracket=lo is not None and hi is not None and y[17]>=max(lo[17],hi[17])
            before=len(advanced)
            u=online(hist,p,high)
            if u is None:continue
            if focus_bracket:
                brackets.append(np.concatenate([lo[1:]-y[1:],hi[1:]-y[1:]]));bracket_keys.append(before)
            idx=len(advanced);advanced.append(u)
            q=eligible(hist,p,high)
            if q is not None:
                previous.append(describe(y,q)[0]);keys.append(idx)
            # Known target used by scorer only, never by online().
            both=0
            if max(map(abs,p))<mid and p!=(0,0,0):
                both=int(all(grid[tuple(i+mid+b for i,b in zip(p,d))][t]<y[t]for d in SIDES for t in (0,17)))
            pts.append([j,k,p==(0,0,0),ext,sum(abs(c)for c in p),int(u[4:10].sum()),int(u[4:10].reshape(3,2).any(1).sum()),both])
    return records,np.array(advanced),np.array(pts),np.array(previous),np.array(keys,dtype=int),np.array(brackets),np.array(bracket_keys,dtype=int)
def evaluate(v,seed,split,clf):
    rec,x,p,q,ix,br,bi=batch(v,seed,split)
    prior=np.zeros(len(x))
    if len(q):
        model=trust_model(v,split)
        for k in range(0,len(q),2048):
            prior[ix[k:k+2048]]=score(model,q[k:k+2048])
    votes=clf.predict_proba(x)[:,1]
    obs=list(rec.items())
    original=np.array([[r[0]=='success',r[1],r[2],r[3],r[0]=='left_area']for s,r in obs])
    tests={'agreement':votes<0,'old975':prior>=.975,'any2':p[:,6]>=2,'old3':prior>=0}
    tests['old3'][:]=False;tests['old3'][ix]=True
    tests['first_bracket']=votes<0;tests['first_bracket'][bi]=True
    tests['zero']=votes<0
    if len(bi):
        from signals import predict
        tests['zero'][bi]=(np.rint(predict(load(v,split,'full',seed),br))==0).all(1)
    for t in (50,75,90,975):
        tests['vote'+str(t)]=votes>=(t/100 if t<100 else .975)
    for count in (1,2,3):tests['oracle'+str(count)]=(p[:,6]>=count)&(p[:,2]>0)
    for name,mask in tests.items():
        if name in ('vote90','zero','first_bracket'):
            with (D/'prefix'/f'gate_{v}_{seed}_{name}.json').open('x')as file:
                json.dump([[int((p[:,t]==1).sum()),int(((p[:,t]==1)&mask).sum())]for t in (2,7)],file)
        w=p[mask];_,first=np.unique(w[:,0],return_index=True);tr=w[first]
        a=original.copy();idx=tr[:,0]
        a[idx]=np.column_stack([tr[:,2],tr[:,1],tr[:,3],tr[:,4],np.zeros(len(tr))])
        z=a[:,0].astype(bool);base=original[:,0].astype(bool)
        yield dict(split=split,v=v,date=DATES[v],seed=seed,arm=name,n=len(a),halt=len(idx),correct=int(tr[:,2].sum()),exact=z.mean(),strict=(z&(a[:,2]==0)).mean(),exit=a[:,4].mean(),by20=(z&(a[:,1]<=20)).mean(),cost=a[:,1].mean(),spoiled=int((base&~z).sum()),rescued=int((~base&z).sum()),maxvote=votes.max(),saved=(original[:,1]-a[:,1]).mean())

