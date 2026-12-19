"""Recompute the live histories without duplicate cache or batched endpoint labels."""
from reliability import *
from prefixes import history
from sklearn.ensemble import HistGradientBoostingClassifier
import pickle
def replay(v):
    a=read(v);h=len(a)//2
    g=table(v).query("cap==25 and split=='date' and arm=='agreement'")
    folder=next(d for d in (R/'pred').glob('date_*') if (d/f'{v}.npz').exists())
    with (folder/'learned.pkl').open('rb') as f:cols,clf=pickle.load(f)
    settings=json.loads((folder/'settings.json').read_text())
    assert all(DATES[q]!=DATES[v] for q in settings['train'])
    allx=[];ix=[];out=[]
    for r in g.itertuples():
        s=(r.z,r.x,r.y);steps=decode(r.path)
        pos=np.cumsum([s]+steps,axis=0)
        if r.exit:pos=pos[:-1]
        images=a[tuple((pos+h).T)]
        prefix=list(history(images,steps))
        ix.append((len(allx),len(prefix)))
        allx.extend(prefix)
    X=np.asarray(allx,dtype='float32')
    pred=clf.predict_proba(X[:,cols])[:,1].astype('float32')
    saved=pd.read_csv(R/'results'/f'{v}_stops.csv.gz').query("cap==25 and split=='date' and method=='early'")
    issued={(r.seed,r.z,r.x,r.y):r.requests for r in saved.itertuples()}
    inputs=pd.read_csv(R/'results'/f'{v}_risk.csv.gz').query("cap==25 and split=='date'")
    expected={(r.seed,r.z,r.x,r.y):r.learned for r in inputs.itertuples()}
    for r,(b,n) in zip(g.itertuples(),ix):
        key=r.seed,r.z,r.x,r.y
        assert abs(float(pred[b+n-1])-expected[key])<1e-6
        when=np.where((pred[b:b+n]>=.98)&(X[b:b+n,0]>=8))[0]
        if len(when):
            at=int(X[b+when[0],0])
            assert issued.pop(key)==at
            out.append((at,r.requests,r.seed))
        else:assert key not in issued
    assert not issued
    return dict(v=v,n=len(ix),times=len(out),saved=sum(b-a for a,b,k in out))
if __name__=='__main__':
    with ProcessPoolExecutor(5)as pool:df=pd.DataFrame(pool.map(replay,VOLS))
    df.to_csv(R/'audit_prefix.csv',index=False)
    print(df.sum(numeric_only=True),df[df.times>0])

