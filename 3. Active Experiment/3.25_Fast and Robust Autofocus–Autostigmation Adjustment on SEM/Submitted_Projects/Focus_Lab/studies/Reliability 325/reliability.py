from paths325 import *
from focus_first import anis
import pandas as pd
def table(v):
    return pd.read_csv(R/'paths'/f'{v}.csv.gz',keep_default_na=False,dtype={'path':str})
def arr(v,k):return np.load(R/'feat'/v/(k+'.npy'),mmap_mode='r')
def build(v):
    x=arr(v,'X');y=arr(v,'y')
    df=table(v);a=read(v);h=len(a)//2
    rho=np.full(len(y),np.inf,np.float32)
    extra=np.zeros((len(y),4),np.float32)
    cached=set()
    for i,base,n,plain in arr(v,'index'):
        if base in cached:continue
        cached.add(base)
        r=df.iloc[i]
        p=(0,0,0);obs={};s=(r.z,r.x,r.y);dist=0
        steps=decode(r.path)
        for t in range(int(r.requests-r.exit)):
            if t:
                d=steps[t-1];p=tuple(u+b for u,b in zip(p,d));dist+=sum(map(abs,d))
            pos=tuple(int(u+b)for u,b in zip(s,p))
            c=a[tuple(u+h for u in pos)];obs[p]=c
            if t<7 and t+1!=r.requests-r.exit:continue
            k=base+max(0,t-7);assert k<base+n and y[k]==int(not any(pos)) and x[k,0]==t+1
            extra[k]=[dist,*p]
            l=obs.get((p[0]-1,p[1],p[2]));b=obs.get((p[0]+1,p[1],p[2]))
            if l is not None and b is not None and all(c[j]>max(l[j],b[j]) for j in (0,17)):
                rho[k]=np.linalg.norm(anis(b)-anis(l))/(2*c[0]-l[0]-b[0])
    np.save(R/'feat'/v/'rho.npy',rho)
    np.save(R/'feat'/v/'extra.npy',extra)
    return v
def train(v):
    ix=arr(v,'index');ix=ix[ix[:,3]==1]
    assert len(ix)==len(cases(v))
    idx=np.concatenate([np.arange(i,i+n)for _,i,n,_ in ix])
    x=arr(v,'X')[idx];y=arr(v,'y')[idx];rho=arr(v,'rho')[idx]
    return np.column_stack([x,arr(v,'extra')[idx]]),y,rho,ix[:,2]
def choose(rho,y,counts):
    # First qualifying pose per start, no conditioning on final result
    group=np.repeat(np.arange(len(counts)),counts)
    choices=[]
    for threshold in [0,.025,.05,.1,.15,.2,.3,.4,.5,.75,1,1.5,2,3,5,10,1e6]:
        i=np.where(rho<=threshold)[0]
        if len(i):
            ix=i[np.r_[True,np.diff(group[i])!=0]]
            if len(ix)>=100 and y[ix].mean()>=.95:choices.append(threshold)
    return max(choices,default=-1)
def runjob(task):
    from sklearn.ensemble import HistGradientBoostingClassifier
    import pickle
    split,g=task
    assert not set(g['train'])&set(g['val'])
    if split!='volume':assert not {DATES[v] for v in g['train']}&{DATES[v] for v in g['val']}
    if split=='dual':
        from dual import mag
        assert not {mag[v]for v in g['train']}&{mag[v]for v in g['val']}
    X,Y,rho,counts=[np.concatenate(t)for t in zip(*(train(v)for v in g['train']))]
    threshold=choose(rho,Y,counts)
    root=R/'pred'/f"{split}_{g['fold']}";root.mkdir()
    specs={'learned':[i for i in range(31) if i not in (6,7,8)],'motion':[0,1,2,3,4,5,31,32,33,34],'signal':list(range(9,13)),'curve':list(range(13,31))}
    if split!='date':specs={'learned':specs['learned']}
    models={}
    for name,cols in specs.items():
        clf=HistGradientBoostingClassifier(max_iter=70,max_leaf_nodes=15,min_samples_leaf=100,learning_rate=.13,early_stopping=False,random_state=940)
        clf.fit(X[:,cols],Y);models[name]=(cols,clf)
        with (root/(name+'.pkl')).open('xb') as f:pickle.dump((cols,clf),f)
    (root/'settings.json').write_text(json.dumps(dict(**g,split=split,threshold=threshold,prefixes=len(Y)),default=int))
    for v in g['val']:
        # No model or threshold update on validation paths
        a=np.column_stack([arr(v,'X'),arr(v,'extra')])
        pred={name:clf.predict_proba(a[:,cols])[:,1].astype('float32')for name,(cols,clf)in models.items()}
        np.savez(root/(v+'.npz'),**pred)
    return split,g['fold'],threshold
def loadlock():
    for k,h in json.loads((R/'models_lock.json').read_text())['hashes'].items():assert sha(k)==h,k
if __name__=='__main__':
    locked();loadlock()
    (R/'pred').mkdir()
    with ProcessPoolExecutor(6)as pool:
        for i in pool.map(build,VOLS):print(i,flush=True)
    with ProcessPoolExecutor(4)as pool:
        for i in pool.map(runjob,[(name,g)for name,folds in groups().items() for g in folds]):print(i,flush=True)

