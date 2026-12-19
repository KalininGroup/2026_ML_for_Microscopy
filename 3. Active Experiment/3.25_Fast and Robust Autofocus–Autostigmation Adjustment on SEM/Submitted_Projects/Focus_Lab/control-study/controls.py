"""Paired-probe comparators under the same SEMSimulator readout and stop budget.
Uses the upstream FFT sectors and the MAPFoSt estimator, with our own stated calibration.
"""
from pathlib import Path
import sys,os,hashlib
import numpy as np
sys.path.insert(0,str(Path(__file__).parent.resolve()))
from optics import base,source,ds,hashed,GridImages,cv2
if os.environ.get('AFAS_EXTRA'):sys.path.append(os.environ['AFAS_EXTRA'])
from mapfost.mapfost import est_aberr
from baselines.tables import ong_counts

def maps(a,b):
    # Same 384 central crop as upstream mapfost_tables.py
    ok,_,res=est_aberr([np.ascontiguousarray(img[2:386,2:386]) for img in (a,b)],
                       [-1.,1.],pix_size_um=1.,num_aperture=.5,crop_size=(384,384),
                       crop_ref=[0,0],test_ims_aligned=1)
    if not ok or res is None or not np.isfinite(res.x).all():return None
    return np.r_[res.x,1.]

def counts(im):
    x=ong_counts(cv2.medianBlur(im,3),thresholds=[100])
    return np.array([x[k][0] for k in ('P','R12','R34','S12','S34')],float)

def fractions(a,b):
    # a is under focus, b is over focus.
    return np.r_[(b[0]-a[0])/max(1.,a[0]+b[0]),100*(b[1:]/max(1.,b[0])-a[1:]/max(1.,a[0]))]

def direction(f):
    r,x1,x2,y1,y2=f
    return np.array([r,x1-x2,y1-y2])
def calibrate(v):
    gi=GridImages(ds,v)
    valid=[c for c in gi.offsets() if abs(c[0])<gi.half[0]]
    ix=np.random.default_rng(746+int(v[-2:])).choice(len(valid),24,replace=False)
    m=[];y=[];o=[]
    for i in ix:
        z,x,b=valid[i]
        p,q=gi.image((z-1,x,b)),gi.image((z+1,x,b))
        g=maps(p,q)
        o.append(direction(fractions(counts(p),counts(q))))
        m.append(g if g is not None else np.full(4,np.nan))
        y.append([z,x,b])
    with (base/'fit'/(v+'.npz')).open('xb') as f:np.savez_compressed(f,m=m,y=y,o=o)

def parameters(allowed):
    X=[];Y=[];W=[];S=[]
    for v in allowed:
        with np.load(base/'fit'/(v+'.npz')) as obj:
            m=obj['m'];y=obj['y'];o=obj['o']
        ok=np.isfinite(m).all(1)
        if ok.any():
            X.extend(m[ok]);Y.extend(y[ok]);W.extend([1./np.sqrt(ok.sum())]*ok.sum())
        S.append((-np.sign(o)*np.sign(y)).sum(0))
    w=np.array(W)[:,None]
    return np.linalg.lstsq(np.array(X)*w,np.array(Y)*w,rcond=None)[0],np.where(np.sum(S,0)>=0,1,-1)

def ong(a,b,sgn):
    r,x1,x2,y1,y2=fractions(a,b)
    ax,ay=abs(x1-x2)/2,abs(y1-y2)/2
    if abs(r)>=.05:return (int(sgn[0]*np.sign(r)),0,0)
    done_x=abs(x1)<2 and abs(x2)<2 and ax<1.
    done_y=abs(y1)<2 and abs(y2)<2 and ay<1.
    if done_x and done_y:return (0,0,0)
    if done_y or (not done_x and ax>=ay):
        return (0,int(sgn[1]*np.sign(x1)) if x1*x2<0 else 0,0)
    return (0,0,int(sgn[2]*np.sign(y1)) if y1*y2<0 else 0)

if __name__=='__main__':
    from concurrent.futures import ProcessPoolExecutor
    (base/'fit').mkdir(exist_ok=False)
    with ProcessPoolExecutor(max_workers=5) as pool:list(pool.map(calibrate,['vol_%02d'%j for j in range(1,41)]))
