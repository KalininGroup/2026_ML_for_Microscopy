"""Measurement and stopping functions. No dataset or historical results access."""
import numpy as np
from scipy import ndimage as ndi
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
import hashlib

def bin2(a):
    h,w=a.shape
    return a.astype('f').reshape(h//2,2,w//2,2).mean((1,3))

def lift(a):
    return a.repeat(2,0).repeat(2,1)

def features(raw,cfg):
    # DAER V4-0 intensity anchors and relative offsets, on either sampling grid.
    s=ndi.gaussian_filter(raw,1.45)
    e=np.hypot(ndi.sobel(s,0),ndi.sobel(s,1))/8
    pool=s[e<=np.percentile(e,70)]
    a,b=np.percentile(pool,[20,80])
    for _ in range(10):
        j=pool<.5*(a+b)
        if not j.any() or j.all(): break
        a,b=np.median(pool[j]),np.median(pool[~j])
    gap=max(5.,b-a)
    cols=[np.clip((s-(a+b)*.5)/gap,-1.4,1.4)]
    for w in cfg['windows']:
        mean=ndi.uniform_filter(s,w)
        sd=np.sqrt(np.maximum(0,ndi.uniform_filter(s*s,w)-mean*mean))
        cols.append(np.clip((s-mean)/(sd+.25*gap),-2,2))
    return np.stack(cols,-1).reshape(-1,3)

def sample(k,image,mask,cfg):
    y=bin2(mask).ravel()
    seed=int(hashlib.sha256(k.encode()).hexdigest()[:8],16)
    ids=np.random.default_rng(seed).choice(y.size,cfg['n_per_image'],False)
    x=features(bin2(image),cfg)[ids]
    return np.vstack([x,x]),np.repeat([0,1],len(ids)),np.r_[1-y[ids],y[ids]]

def train(decks,cfg):
    x,y,w=[np.concatenate(t) for t in zip(*decks)]
    m=make_pipeline(StandardScaler(),LogisticRegression(C=cfg['C'],max_iter=500,random_state=cfg['seed']))
    return m.fit(x,y,standardscaler__sample_weight=w,logisticregression__sample_weight=w)

def predict(image,models,cfg):
    a=bin2(image)
    x=features(a,cfg)
    masks=[(m.predict_proba(x)[:,1]>=.5).reshape(a.shape) for m in models]
    base=masks[0]
    coarse=lift((models[0].predict_proba(features(bin2(a),cfg))[:,1]>=.5).reshape(256,256))
    loss=100*(base&~coarse).mean()
    gain=100*(coarse&~base).mean()
    vals=[100*m.mean() for m in masks]
    d=max(loss,gain)
    spread=max(vals)-min(vals)
    signals=dict(value=vals[0],loss=loss,gain=gain,net=abs(loss-gain),directional=d,
                 instability=loss+gain,lo=vals[0]-loss,hi=vals[0]+gain,
                 donor=spread,joint=max(d,spread),estimates=vals)
    return signals,masks+[coarse]

def license_high(inner,t):
    # Reciprocal validation of the proposed transition, before any test calls.
    adopted=[r for r in inner if r['low_directional']>t>=r['high_directional']]
    good=sum(r['high_error']<=t for r in adopted)
    bad=len(adopted)-good
    damage=sum(r['low_error']<=t<r['high_error'] for r in adopted)
    return dict(eligible=len(adopted),correct=good,wrong=bad,damage=damage,
                enabled=bool(good and not bad and not damage))

def decide(low,t,rule,allowed):
    if rule=='all': return 'Accept'
    if low[rule]<=t: return 'Accept'
    return 'Acquire' if allowed else 'Abstain'

def follow(high,t):
    return 'Accept' if high['directional']<=t else 'Abstain'
