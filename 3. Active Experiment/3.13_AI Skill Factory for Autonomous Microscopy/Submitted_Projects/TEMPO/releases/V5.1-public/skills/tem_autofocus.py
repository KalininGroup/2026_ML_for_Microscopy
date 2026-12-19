"""Bracket the contrast minimum and interpolate between actual sampled offsets."""
import numpy as np
from autoscript_tem_microscope_client.enumerations import CameraType as C
SKILL = dict(name="tem_autofocus",task="tem_autofocus",instrument="TEM",description="History-based contrast search",parameters={})


def vertex(xs,ys):
    x,y=np.asarray(xs,float),np.asarray(ys,float)
    if len(x)!=len(np.unique(x)) or len(x)<3 or not np.isfinite(y).all() or not np.isfinite(x).all():
        raise ValueError('Invalid or duplicate focus samples')
    order=np.argsort(x)
    x,y=x[order],y[order]
    i=int(np.argmin(y))
    if i==0 or i==len(x)-1 or np.ptp(y)<max(1e-6,.005*np.median(y)):
        raise ValueError('Unbracketed or flat focus curve')
    lo,hi=x[i]-x[i-1],x[i+1]-x[i]
    left,right=(y[i-1]-y[i])/lo,(y[i+1]-y[i])/hi
    curvature=(left+right)/(lo+hi)
    if curvature<=1e-11:raise ValueError('Unresolved minimum')
    delta=(left*hi-right*lo)/(2*(left+right))
    return float(x[i]+np.clip(delta,-lo/2,hi/2))

def run(m,**params):
    f=m.optics.focusing.tem
    initial,brightness=f.defocus,m.optics.intensity
    xs,ys=[],[]
    def sample(offset):
        if not np.isfinite(offset) or abs(offset)>3800 or offset in xs:raise ValueError('Invalid focus command')
        f.defocus=float(initial+offset*1e-9)
        a=m.acquisition.acquire_camera_image(C.BM_CETA,512,.2).data[64:-64,64:-64]
        if not np.isfinite(a).all() or a.mean()<=0 or a.std()<=0:raise ValueError('Invalid contrast')
        xs.append(float(offset))
        ys.append(float(a.std()/a.mean()))
    try:
        m.optics.intensity=.50
        for x in range(-3000,3001,1000):sample(x)
        center=xs[int(np.argmin(ys))]
        for x in (-300,300,-600,600):sample(center+x)
        center=xs[int(np.argmin(ys))]
        # Stop with an interior bracket. Only extend on the descending side.
        sample(center-80)
        sample(center+80)
        best_x=xs[int(np.argmin(ys))]
        if best_x!=center:
            sample(center+2*(best_x-center))
        best=vertex(xs,ys)
        if abs(best)>3800:raise ValueError('Excessive final offset')
        f.defocus=float(initial+best*1e-9)
        return dict(defocus_m=f.defocus,frames=len(xs))
    except BaseException:
        f.defocus=initial
        raise
    finally:m.optics.intensity=brightness
