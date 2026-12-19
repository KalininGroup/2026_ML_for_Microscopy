"""Training and inference for a partial-neighbour stopping test, no coordinates as predictors."""
from common import *
from trust import SIDES
def shape(p):
    # Log structure-tensor trace at four resolutions and two Fourier summaries.
    t=np.logaddexp(p[...,1:17:4],p[...,2:17:4])
    return np.concatenate([t,p[...,17:19]],axis=-1)
def vector(p,q,seen):
    h=shape(p)
    delta=(h[...,None,:]-shape(q))*seen[...,None]
    local=np.concatenate([h[...,:3]-h[...,1:4],h[...,4:5]-h[...,5:6]],axis=-1)
    return np.concatenate([local,seen,delta.reshape((*p.shape[:-1],-1))],axis=-1).astype('float32')
def training(v):
    cube=read(v)[2:-2,2:-2,2:-2]
    h=len(cube)//2
    pts=np.indices(cube.shape[:3]).reshape(3,-1).T
    p=cube[tuple(pts.T)];j=pts[:,None,:]+np.array(SIDES)[None,:,:]
    q=cube[tuple(np.moveaxis(j.clip(0,2*h),2,0))]
    ok=((j>=0)&(j<=2*h)).all(2)&(q[:,:,0]<p[:,None,0])
    mask=np.array([[(b>>k)&1 for k in range(6)]for b in range(1,64)],bool)
    ids,m=np.where((ok[:,None,:]|~mask[None,:,:]).all(-1))
    X=vector(p[ids],q[ids],mask[m]);Y=(pts[ids]==h).all(1).astype('uint8')
    return X,Y
def fit(split,which,train):
    from sklearn.ensemble import ExtraTreesClassifier
    from train_stop import export
    x,y=[np.concatenate(col)for col in zip(*[training(v)for v in train])]
    clf=ExtraTreesClassifier(n_estimators=96,max_depth=20,min_samples_leaf=2,max_features='sqrt',random_state=20261217,n_jobs=1).fit(x,y)
    return clf,dict(train=train,split=split,fold=which,rows=len(x),positives=int(y.sum()),nodes=sum(t.tree_.node_count for t in clf.estimators_))
def online(obs,p,high):
    y=obs[p]
    if y[0]<high:return
    q=[obs.get(tuple(a+b for a,b in zip(p,d)))for d in SIDES]
    seen=np.array([z is not None for z in q])
    if not seen.any() or any(z is not None and z[0]>=y[0]for z in q):return
    return vector(y,np.stack([z if z is not None else y for z in q]),seen)

