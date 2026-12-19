"""Inference helper for completed, prefix-causal line outputs of existing branches.
No metadata, onset labels, or future observations are used. All arrays are line-major.
This helper does not extract AFM features or run the upstream branches.
"""
import numpy as np
from scipy.signal import lfilter
BASE_THRESHOLD=.9181191998381129
RESCUE_THRESHOLD=.9040366132379664

def ema(x,alpha):
 return lfilter([alpha],[1,alpha-1],x,axis=0,zi=(1-alpha)*x[:1])[0]

def rescue_scores(model,geo,morph,old):
 geo,morph,old=map(lambda x:np.asarray(x,dtype=float),(geo,morph,old))
 n=len(old)
 if geo.shape!=(n,5) or morph.shape!=(n,5) or old.shape!=(n,) or not n:raise ValueError('Expected (lines,5), (lines,5), (lines,)')
 if any(not np.isfinite(x).all() for x in (geo,morph,old)):raise ValueError('Nonfinite input')
 base=.75*(1-geo[:,0])+.25*old
 L=[base[:,None]]
 for q in (geo,morph):
  for alpha in (.12,.035):
   r=ema(q,alpha);L.extend([r[:,1:],r[:,1:]-r[:,:1]])
 q=model.predict_proba(np.concatenate(L,axis=1).astype('float32'))
 rescue=.5*q[:,3]+.5*base
 return base,rescue

def first_alarm(base,rescue):
 ix=np.flatnonzero((base>=BASE_THRESHOLD)|(rescue>=RESCUE_THRESHOLD))
 return int(ix[0]) if len(ix) else -1

def final_class(p_small,p_large,p_btr1,alarm):
 p=.3*np.asarray(p_small)+.6*np.asarray(p_large)+.1*np.asarray(p_btr1)
 return (int(1+np.argmax(p[1:])) if alarm>=0 else 0),p
