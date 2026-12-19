"""Grouped point prediction and a one-sided empirical bound. No specimen-level guarantee."""
import numpy as np
from sklearn.ensemble import ExtraTreesRegressor
from itertools import combinations

def weight(g):
    _,ix,n=np.unique(g,return_inverse=True,return_counts=True)
    return 1./n[ix]

def quantile(x,g,q):
    order=np.argsort(x,kind='stable')
    w=weight(g)[order].cumsum()
    return float(x[order[min(len(x)-1,np.searchsorted(w,q*w[-1]))]])

def fit(X,y,g):
    if X.shape[1]==0:
        return quantile(y,g,.5)
    model=ExtraTreesRegressor(n_estimators=64,max_features=1.,min_samples_leaf=20,
                             n_jobs=1,random_state=118)
    return model.fit(X,np.log1p(y),sample_weight=weight(g))

def predict(model,X):
    if isinstance(model,float):
        return np.full(len(X),model)
    return np.maximum(0,np.expm1(model.predict(X)))

def grouped(X,y,g):
    # Generate out-of-fold predictions once per training subset, including all inner folds.
    labels=np.unique(g)
    n=len(labels)
    assert n>=4
    partial={}
    for size in (1,2):
        for left in combinations(labels,size):
            tr=~np.isin(g,left)
            m=fit(X[tr],y[tr],g[tr])
            z=np.full(len(y),np.nan)
            z[~tr]=predict(m,X[~tr])
            partial[frozenset(left)]=z
    out=np.full((len(y),2),np.nan)
    factors={}
    for label in labels:
        test=g==label
        inner=np.full(len(y),np.nan)
        for val in labels:
            if val!=label:
                ids=g==val
                inner[ids]=partial[frozenset([label,val])][ids]
        assert np.isfinite(inner[~test]).all() and np.isnan(inner[test]).all()
        point=partial[frozenset([label])][test]
        ratio=y[~test]/np.maximum(inner[~test],1.)
        k=max(1.,quantile(ratio,g[~test],.90))
        out[test,0]=point
        out[test,1]=k*np.maximum(point,1.)
        factors[str(label)]=k
    assert np.isfinite(out).all()
    return out,factors

def matrix(features,mode,names):
    base=['scale','confidence','centre_conf','raw_conf','motion','centre_move','drift',
          'symmetry','gap','amplitude','spread','radius','local']
    pix=['contrast','centre_snr','centre_width','corner_width','max_width','centre_offset','corner_offset','rss']
    both=['centroid_change','alignment']
    build={'amplitude':['amplitude'],'centroid':['centroid_change'],'quantile':base,'constant':[],'scale':['scale'],'randomized':base+pix+both,'motion':['scale','centre_move'],'confidence':['scale','confidence'],
           'readout':base,'unsigned':base+pix,'full':base+pix+both,'shuffle':base+pix+both}
    cols=build[mode]
    if not cols: return np.empty((len(names),0))
    x=np.column_stack([features[k] for k in cols])
    if mode in ('shuffle','randomized'):
        start=len(base) if mode=='shuffle' else 0
        rng=np.random.default_rng(20261215)
        for f in np.unique(names):
            ix=np.flatnonzero(names==f)
            x[ix,start:]=x[rng.permutation(ix),start:]
    return x

def direct_fit(X,y,g):
    from sklearn.ensemble import GradientBoostingRegressor
    return [GradientBoostingRegressor(loss='quantile',alpha=q,n_estimators=60,learning_rate=.07,
              max_depth=2,min_samples_leaf=20,random_state=118).fit(X,y,sample_weight=weight(g))
              for q in (.5,.90)]
def direct_predict(models,X):
    m,u=[model.predict(X) for model in models]
    return np.column_stack([np.maximum(0,m),np.maximum(m,u)])
def direct(X,y,g):
    out=np.full((len(y),2),np.nan)
    for i in np.unique(g):
        tr=g!=i
        out[~tr]=direct_predict(direct_fit(X[tr],y[tr],g[tr]),X[~tr])
    assert np.isfinite(out).all()
    return out

def transfer(mode,X,y,g,T):
    if mode in ('amplitude','centroid'):
        k=max(1.,quantile(y/np.maximum(1,X[:,0]),g,.90))
        return np.column_stack([T[:,0],np.maximum(1,T[:,0])*k])
    if mode=='quantile':
        return direct_predict(direct_fit(X,y,g),T)
    cv=np.zeros(len(y))
    for group in np.unique(g):
        tr=g!=group
        cv[~tr]=predict(fit(X[tr],y[tr],g[tr]),X[~tr])
    k=max(1.,quantile(y/np.maximum(cv,1.),g,.9))
    m=predict(fit(X,y,g),T)
    return np.column_stack([m,k*np.maximum(1.,m)])

def bare(z,y,g):
    out=[]
    for group in np.unique(g):
        tr=g!=group
        out.append((group,max(1.,quantile(y[tr]/np.maximum(1,z[tr]),g[tr],.9))))
    k=dict(out)
    return np.column_stack([z,np.maximum(z,1.)*np.array([k[t] for t in g])]),{str(a):b for a,b in out}
