"""Label-free BSE predictor. Parameters fixed across specimens. No access to ROI IDs."""
from itertools import product
import numpy as np
import cv2 as cv

def predict(image):
    """Return a binary mask, area fraction, and dispersion in percentage points.
    Designed for the challenge's 1024-square BSE crops. The score is not a probability.
    """
    if image.shape!=(1024,1024): raise ValueError('Expected a 1024 x 1024 BSE crop')
    x=cv.resize(image.astype(np.float32),(256,256),interpolation=cv.INTER_AREA)
    votes=np.zeros_like(x,dtype=np.int16)
    fractions=[]
    for sigma,radius in product((1.,2.),(0,3,6)):
        y=cv.GaussianBlur(x,(0,0),sigma)
        if radius:
            kernel=cv.getStructuringElement(cv.MORPH_ELLIPSE,(2*radius+1,)*2)
            y=cv.morphologyEx(y,cv.MORPH_CLOSE,kernel)
        # Temper strong, narrow black rims and bright outliers.
        q=np.percentile(y,[10,15,20,80,85,90])
        for t in (q[:3]+q[-1:-4:-1])/2:
            m=y<t
            votes+=m
            fractions.append(m.mean())
    mask=np.repeat(np.repeat(votes>len(fractions)//2,4,axis=0),4,axis=1)
    span=100*float(np.ptp(fractions))
    return mask,float(mask.mean()),span

def route(low_scores,budget):
    """Indices of regions to upgrade, selected using low views only."""
    if budget not in range(len(low_scores)+1): raise ValueError('Invalid budget')
    return set(np.argsort(-np.asarray(low_scores),kind='stable')[:budget].tolist())

def replay_batch(replays,budget=0,abstain_at=None):
    """Use official Replay objects, already initialized for one held-out specimen."""
    low=[predict(r.request('bse_low').image) for r in replays]
    upgrade=route([v[2] for v in low],budget)
    records=[]
    for i,r in enumerate(replays):
        mask,f,score=predict(r.request('bse_high').image) if i in upgrade else low[i]
        records.append(dict(mask=mask, prediction_fraction=f, risk_score_pp=score,
                         low_score_pp=low[i][2],accepted=abstain_at is None or score<=abstain_at,
                         requested=';'.join(r.requested),cost_proxy=r.cost))
    return records

