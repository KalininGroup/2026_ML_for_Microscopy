"""IntelliProbe native-state models and causal alarm gate; no dataset paths at inference."""
import numpy as np
from scipy.signal import lfilter
from scipy.ndimage import minimum_filter1d
from intelliprobe_features import STEP

BASE_THRESHOLD=.9181191998381129
N=1024
EPS=1e-8

def aligned_proba(model,X,k=5):
    q=np.zeros((len(X),k),dtype='f4')
    q[:,np.asarray(model.classes_,int)]=model.predict_proba(X)
    return q

def predict_local(model,X):
    q1=aligned_proba(model['real'],X)
    q2=aligned_proba(model['aug'],X)
    q3=aligned_proba(model['boost'],X[:,model['sel']])
    return {'real':q1,'mixed':.25*q1+.35*q2+.4*q3,'aug':q2,'boost':q3}

def scan_summary(x):
    raw=(x.shape[-1]-1)//6
    # Causal descriptors summarized only for the final mechanism classification.
    v=x[:,:raw]; d=x[:,raw*3:raw*5]
    return np.r_[np.mean(v,0),np.std(v,0),np.quantile(v,.1,axis=0),
                 np.quantile(v,.9,axis=0),v[-min(8,len(v)):].mean(0),
                 v[:min(8,len(v))].mean(0),np.quantile(d,.1,axis=0),
                 np.quantile(d,.9,axis=0),np.mean(np.abs(d),0),x[-1,-1]].astype('f4')

def predict_scan(model,X):
    x=np.stack([scan_summary(v) for v in X])
    q=aligned_proba(model['scan_logit'],x)
    r=aligned_proba(model['scan_forest'],x)
    # Conditional head predicts four degradation mechanisms, independent of whether alarm fired.
    c=np.zeros((len(x),5),'f4');c[:,model['conditional'].classes_.astype(int)]=model['conditional'].predict_proba(x)
    return {'scan':.6*q+.4*r,'conditional':c,'scan_logit':q,'scan_forest':r}

def window_signal(q,kind,alpha,persistence):
    if kind=='any':s=1-q[...,0]
    elif kind=='weak':s=q[...,1]+q[...,3]
    elif kind=='double':s=q[...,3]
    elif kind=='blunt':s=q[...,1]
    else:raise ValueError(kind)
    if alpha!=1.:
        s=lfilter([alpha],[1,alpha-1],s,axis=-1,zi=(1-alpha)*s[...,:1])[0]
    if persistence>1:
        if s.shape[-1]<persistence:return np.zeros_like(s)
        v=np.lib.stride_tricks.sliding_window_view(s,persistence,axis=-1).min(axis=-1)
        s=np.pad(v,[(0,0)]*(s.ndim-1)+[(persistence-1,0)])
    return s

def hold_rows(s,n=N):
    s=np.asarray(s)
    ends=np.arange(STEP-1,n,STEP)
    ix=np.searchsorted(ends,np.arange(n),side='right')-1
    out=np.zeros(s.shape[:-1]+(n,),dtype='f4')
    out[...,ix>=0]=s[...,ix[ix>=0]]
    return out

def new_score(q,base,rule):
    s=hold_rows(window_signal(q,rule['signal'],rule['alpha'],rule['persistence']),base.shape[-1])
    w=rule['native_weight']
    return w*s+(1-w)*base

def first_alarm(s,t):
    h=s>=t
    return np.where(h.any(-1),h.argmax(-1),-1)

def combine_alarm(old,new,mode):
    if mode=='baseline':return old
    if mode=='replace':return new
    if mode=='union':
        return np.where(old<0,new,np.where(new<0,old,np.minimum(new,old)))
    raise ValueError(mode)

def class_pool(q,alarm):
    out=[]
    for v,a in zip(q,np.atleast_1d(alarm)):
        # Event-specific evidence, not a full-image label leaked into the alarm.
        if a>=0:
            start=max(0,(int(a)+1)//STEP-2)
            w=v[start:]
        else:w=v
        if len(w)==0:w=v[-1:]
        active=np.maximum(1-w[:,0],.01)
        post=np.maximum(active-.25,0)**2+EPS
        z=(w*post[:,None]).sum(0)/post.sum()
        out.append(z)
    return np.asarray(out)

def class_candidates(old,scans,locals_,alarm):
    old=np.asarray(old); out={'baseline':old}
    for name in ['scan','scan_logit','scan_forest','conditional']:
        z=scans[name]
        # For a conditional head, retain baseline healthy probability and only redistribute active mass.
        if name=='conditional':
            z=z.copy();z[:,0]=old[:,0];z[:,1:]*=(1-old[:,:1])
        for w in (.25,.5,.75,1.):
            out[f'{name}:{w}']=(1-w)*old+w*z
    for k in ('real','mixed','aug','boost'):
        z=class_pool(locals_[k],alarm)
        for w in (.25,.5,.75,1.):
            out[f'pool-{k}:{w}']=(1-w)*old+w*z
    return out

def score_to_common(native,tau):
    """Monotone mapping that gives the same first crossing under BASE_THRESHOLD."""
    native=np.asarray(native,dtype=float)
    if not 0<tau<=1:raise ValueError('Invalid native threshold')
    s=np.where(native>=tau, BASE_THRESHOLD+(1-BASE_THRESHOLD)*(native-tau)/max(1-tau,EPS),
               BASE_THRESHOLD*native/tau)
    return np.clip(s,0,1)
