"""Candidate readout models. This module does not import scoring or evaluation labels."""
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).parent.resolve()))
from common import *
from features import base_cols,photo_cols,fit,use
def good(t,tol=.5):
 return t['same']&t['adjacent']&(np.abs(t['smerr'])<=tol)
def parent_weights(ds,cuts):
 n=np.diff(cuts); row=idx(ds)
 group=np.array([r['group_id']for r in row])
 keys,ix=np.unique(group,return_inverse=True)
 # Weight all parents with candidates equally. Pool accepted trials within a parent.
 count=np.bincount(ix,weights=n)
 w=np.repeat(1./np.maximum(1,count[ix]),n)
 assert np.isclose(w.sum(),(count>0).sum())
 return w
def fit_models(train,scores):
 assert np.array_equal(train['cut'],scores['cut'])
 y=good(scores).astype(float);w=parent_weights('dev',train['cut'])
 X=train['X'];k=len(base_cols)
 return dict(geometry=fit(X[:,:k],y,w),pixels=fit(X,y,w),single=fit(X[:,:k-2],y,w))
def apply(M,data):
 X=data['X'];k=len(base_cols)
 displaced=np.column_stack([X[:,:k],X[data['move'],k:]])
 # Larger values always receive priority.
 d=dict(pixels=use(X,M['pixels']),geometry=use(X[:,:k],M['geometry']),single=use(X[:,:k-2],M['single']),
     displaced=use(displaced,M['pixels']),raw_conf=X[:,0],all_conf=np.minimum(X[:,0],X[:,2]),stable=-X[:,10],
     least_travel=-X[:,11],mirror=-X[:,16],corroboration=-np.maximum(X[:,17],X[:,18]),contrast=X[:,k])
 assert all(np.isfinite(arr).all()and arr.shape==(len(X),)for arr in d.values())
 return d
def ranks(s,cuts):
 n=len(s);a=np.zeros(n,np.int32)
 for i,j in zip(cuts[:-1],cuts[1:]):
    a[i+np.argsort(-s[i:j],kind='stable')]=np.arange(1,j-i+1)
 assert np.all(a>0)
 return a
