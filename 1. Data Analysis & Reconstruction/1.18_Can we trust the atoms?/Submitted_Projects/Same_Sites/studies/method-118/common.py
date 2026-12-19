"""Shared pieces: paths, the finder, the equivalent cutoff, the five arms."""
import os,sys
from pathlib import Path
import numpy as np
from scipy.ndimage import gaussian_filter
here=Path(__file__).resolve().parent;root=here.parent
sys.path[:0]=[str(root/'pairs'/'evidence'/'Learned'),str(root/'benchmark'/'study')]
import starter_fast as S
DATA=Path(os.environ.get('METHOD118',here/'data'))
GRID=(.10,.15,.20,.25,.30)
def rd(p):
    with np.load(p,allow_pickle=False) as v:return {k:v[k] for k in v.files}
def t_eq(x,sigma=1.,cut=.25):
    lo,hi=np.percentile(x,[1,99]);lo2,hi2=np.percentile(gaussian_filter(x,sigma),[1,99]);return float((lo2+cut*(hi2-lo2)-lo)/max(hi-lo,1e-12))
def rule_cut(t):return float(min(.25,t)) if np.isfinite(t) and t>0 else .25
def find(x,sigma,cut):
    try:
        o=S.predict(x,float(sigma),4,float(cut));return np.column_stack([o['xy'],o['confidence']]).reshape(-1,3),''
    except Exception as e:return np.empty((0,3)),type(e).__name__+': '+str(e)[:80]
def arms(x,tuned):
    """detections of the five arms for one image, the equivalent cutoff and any failure text"""
    t=t_eq(x);g=gaussian_filter(x,1.)
    out={'raw':find(x,0.,.25),'starter':find(x,1.,.25),'first':find(g,0.,.25) if np.isfinite(g).all() else (np.empty((0,3)),'non-finite'),'tuned':find(x,1.,tuned),'rule':find(x,1.,rule_cut(t))}
    return {a:v[0] for a,v in out.items()},t,[(a,v[1]) for a,v in out.items() if v[1]]
ARMS=('raw','starter','first','tuned','rule')
def pack(lists):
    v=np.concatenate(lists) if lists else np.empty((0,3));return v,np.concatenate([[0],np.cumsum([len(d) for d in lists])]).astype(np.int64)
