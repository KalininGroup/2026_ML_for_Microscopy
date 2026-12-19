"""BSE masks from a vote across scales. Fixed or train-only offset. No test labels."""
from itertools import product
import cv2 as cv
import numpy as np
from method import route
def margin_map(image):
    if image.shape!=(1024,1024): raise ValueError('Expect a 1024 x 1024 BSE crop')
    x=cv.resize(image.astype(np.float32),(256,256),interpolation=cv.INTER_AREA)
    maps=[]
    for s,r in product((1.,2.),(0,3,6)):
        y=cv.GaussianBlur(x,(0,0),s)
        if r:
            y=cv.morphologyEx(y,cv.MORPH_CLOSE,cv.getStructuringElement(cv.MORPH_ELLIPSE,(2*r+1,)*2))
        q=np.percentile(y,[10,15,20,80,85,90])
        for left,right in zip(q[:3],q[-1:-4:-1]):
            maps.append((y-(left+right)/2)/max(right-left,1e-6))
    # At least 10/18 votes below an offset means the tenth smallest value is below it.
    return np.partition(np.stack(maps,axis=-1),9,axis=-1)[:,:,9].copy()

def fit(train,image,label):
    """Fit a separate scalar per view. train includes only two training specimens."""
    assert len({r['specimen'] for r in train})==2 and len(train)==8
    grid=np.arange(-4,5,dtype=float)/20
    offsets={}
    for v in ('bse_low','bse_high'):
        curves=[]
        for r in train:
            name=r['roi']
            z=margin_map(image(name,v))
            target=float(label(name).mean())
            curves.append([abs((z<t).mean()-target) for t in grid])
        loss=np.mean(curves,axis=0)
        offsets[v]=float(grid[min(range(len(grid)),key=lambda j:(loss[j],abs(grid[j])))])
    return offsets

def predict(image,offset=0.):
    z=margin_map(image)
    m=np.repeat(np.repeat(z<offset,4,0),4,1)
    sensitivity=50.*float((z<offset+.1).mean()-(z<offset-.1).mean())
    return m,float(m.mean()),sensitivity

def replay_batch(replays,budget=0,abstain_at=None,offsets=None):
    """Use fresh challenge Replay objects in one fold. Provide fitted offsets or use zero."""
    if offsets is None:offsets={'bse_low':0.,'bse_high':0.}
    low=[predict(r.request('bse_low').image,offsets['bse_low']) for r in replays]
    up=route([x[2] for x in low],budget)
    result=[]
    for i,r in enumerate(replays):
        m,f,score=predict(r.request('bse_high').image,offsets['bse_high']) if i in up else low[i]
        result.append(dict(mask=m,prediction_fraction=f,risk_score_pp=score,low_score_pp=low[i][2],
                      accepted=(abstain_at is None or score<=abstain_at),requested=';'.join(r.requested),cost_proxy=r.cost,
                      offset_low=offsets['bse_low'],offset_high=offsets['bse_high']))
    return result

