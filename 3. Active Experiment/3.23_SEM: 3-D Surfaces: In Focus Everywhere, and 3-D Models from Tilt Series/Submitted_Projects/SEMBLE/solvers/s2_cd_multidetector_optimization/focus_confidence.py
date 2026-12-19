"""Multi-scale focus confidence and low-return pore focus, with no segmentation."""
import cv2
import numpy as np


def evaluate_curve(curve):
    """Local sharpness peak relative to both floor and separate competitors."""
    index = curve.argmax(axis=0).astype(np.int32)
    peak = curve.max(axis=0)
    floor = np.median(curve,axis=0)
    rival=np.zeros_like(peak)
    for i,plane in enumerate(curve):
        np.maximum(rival,np.where(abs(i-index)>1,plane,0),out=rival)
    amplitude=np.maximum(peak,1.e-6)
    prominence=np.clip((peak-floor)/amplitude,0,1)
    separation=np.clip((peak-rival)/amplitude,0,1)
    return np.sqrt(prominence*separation)


def reliability(curve):
    shape=curve.shape[1:][::-1]
    coarse=curve[:,::4,::4]
    return cv2.resize(evaluate_curve(coarse),shape,interpolation=cv2.INTER_LINEAR)


def detector_curve(stack, z, window, measure, multi_scale):
    indices=[i for i,frame in enumerate(stack) if frame is not None]
    if not indices or indices[0]!=0 or indices[-1]!=len(stack)-1:
        raise ValueError('Each focus stack requires its endpoint frames')
    fine_window=max(9,(window//3)|1)
    large=np.empty((len(stack),*stack[0].shape),np.float32)
    small=np.empty_like(large) if multi_scale else None
    for i in indices:
        if small is not None:
            small[i]=measure(stack[i],fine_window)
            large[i]=cv2.blur(small[i],(window,window))
        else:
            large[i]=measure(stack[i],window)
    for curve in (large,small):
        if curve is None:
            continue
        for lo,hi in zip(indices,indices[1:]):
            for i in range(lo+1,hi):
                fraction=(z[i]-z[lo])/(z[hi]-z[lo])
                curve[i]=(1-fraction)*curve[lo]+fraction*curve[hi]
        curve/=max(float(np.median(curve[:,::8,::8].max(0))),1.e-6)
    if small is not None:
        coarse_quality=reliability(large)
        fine_quality=reliability(small)
        mix=np.clip(.30+1.5*(fine_quality-coarse_quality),.10,.75)
        for large_plane,small_plane in zip(large,small):
            large_plane*=1-mix
            large_plane+=small_plane*mix
    return large


def fuse_detectors(curves, confidence):
    if not confidence:
        return curves[0]+curves[1]
    quality=[reliability(c) for c in curves]
    w=(.15+quality[0]**2)/(.30+quality[0]**2+quality[1]**2)
    w=cv2.GaussianBlur(np.clip(w,.18,.82),(0,0),3)
    for first, second in zip(*curves):
        first*=w
        first+=second*(1-w)
    return curves[0]


def pore_focus(mask, se_stack, planes, fallback, measure):
    """Measure a common substrate WD using texture strictly inside dark pores."""
    interior=cv2.erode(mask.astype('uint8'),np.ones((15,15),'uint8')).astype(bool)
    if interior.sum()<200:
        return np.full(int(mask.sum()),fallback,dtype='f')
    # Use high-frequency SE contrast on the confidently dark interiors.
    # Limit the estimate to the lower half of the acquired relief.
    energy=[]
    for frame in se_stack:
        values=measure(frame,5)[interior]
        energy.append(float(np.mean(np.minimum(values,np.percentile(values,95)))))
    response=np.asarray(energy)
    prefix=response[:max(3,len(planes)//2)]
    i=int(np.argmax(prefix))
    if prefix[i]<1.15*np.median(response):
        return np.full(int(mask.sum()),fallback,dtype='f')
    frac=0.
    if 0<i<len(prefix)-1:
        a,b,c=prefix[i-1:i+2]
        curvature=2*b-a-c
        if curvature>1.e-6:
            frac=float(np.clip(.5*(c-a)/curvature,-.5,.5))
    level=float(planes[i]-planes[0]+frac*(planes[1]-planes[0]))
    return np.full(int(mask.sum()),level,dtype='f')
