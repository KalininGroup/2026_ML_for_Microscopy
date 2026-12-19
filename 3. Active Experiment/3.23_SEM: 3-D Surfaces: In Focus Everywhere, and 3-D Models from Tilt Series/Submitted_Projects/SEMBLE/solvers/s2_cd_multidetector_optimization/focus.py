"""Plan WD positions and combine focus evidence from SE2 and InLens."""
import cv2
import numpy as np


def energy(frame,win):
    x=frame.astype('f')
    dog=cv2.GaussianBlur(x,(0,0),1)-cv2.GaussianBlur(x,(0,0),2.5)
    return cv2.blur(dog*dog,(win,win))

def plan(scout,planes,dof):
    """Bracket robust lower/upper surface peaks within a nominal scouting envelope.

    Bounds are proxies for the lowest and highest visible texture. A buried
    substrate cannot be observed. Preserve the envelope if evidence is weak.
    """
    idx=scout.argmax(0)
    peak=scout.max(0)
    good=(idx>0)&(idx<len(planes)-1)&(peak>1.12*np.median(scout,0))
    if good.mean()<.01:
        low,high=0,len(planes)-1
    else:
        low,high=np.percentile(idx[good],[1,99.7])
        low=max(0,int(np.floor(low))-1)
        high=min(len(planes)-1,int(np.ceil(high))+1)
    span=planes[high]-planes[low]
    n=int(np.clip(np.ceil(span/(.74*dof)),4,16))
    # Keep the scout grid when it provides appropriate spacing.
    if high-low>=2*n:
        return planes[low:high+1:2] if (high-low)%2==0 else np.linspace(planes[low],planes[high],n+1)
    if high-low>=n:
        return planes[low:high+1]
    return np.linspace(planes[low],planes[high],n+1)

def reconstruct(frames,z,win,improvements=()):
    """Fuse the two detector stacks and compose real primary-detector pixels."""
    if improvements:
        from .focus_confidence import detector_curve, fuse_detectors
        curves=[detector_curve(stack,z,win,energy,'scale' in improvements) for stack in frames]
        curve=fuse_detectors(curves,'confidence' in improvements)
        del curves
    else:
        # Use one scale per detector, constant across the series.
        curve=None
        for stack in frames:
            available = [i for i, frame in enumerate(stack) if frame is not None]
            if not available or available[0] != 0 or available[-1] != len(stack) - 1:
                raise ValueError('Each detector needs both endpoint frames')
            e = np.empty((len(stack), *stack[available[0]].shape), np.float32)
            for i in available:
                e[i] = energy(stack[i], win)
            for lo, hi in zip(available, available[1:]):
                for i in range(lo + 1, hi):
                    fraction = (z[i] - z[lo]) / (z[hi] - z[lo])
                    e[i] = (1 - fraction) * e[lo] + fraction * e[hi]
            e/=max(float(np.median(e.max(0)[::8,::8])),1e-6)
            if curve is None: curve=e
            else: curve+=e
            del e
    k=curve.argmax(0).astype(np.int32)
    def at(i): return np.take_along_axis(curve,i[None],axis=0)[0]
    a,b,c=at(np.maximum(k-1,0)),at(k),at(np.minimum(k+1,len(z)-1))
    shift=.5*(c-a)/np.maximum(2*b-a-c,1e-6)
    shift[(k==0)|(k==len(z)-1)]=0
    h=(k.astype('f')+shift)*float(z[1]-z[0])
    h=cv2.GaussianBlur(h,(0,0),12)
    mask=cv2.GaussianBlur(frames[0][0],(0,0),2)<=89
    # A dark pore may have too little texture to resolve the substrate.
    interior=cv2.erode(mask.astype('uint8'),np.ones((11,11),'uint8')).astype(bool)
    floor=0
    if interior.sum()>500:
        response=np.array([energy(f,7)[interior].mean() for f in frames[1]])
        early=response[:max(2,len(z)//3)]
        if early.max()>1.1*np.median(response):
            floor=int(early.argmax())
    h[mask]=z[floor]-z[0]
    if 'pores' in improvements:
        from .focus_confidence import pore_focus
        h[mask]=pore_focus(mask,frames[1],z,z[floor]-z[0],energy)
    src=np.clip(np.rint(h/(z[1]-z[0])),0,len(z)-1).astype(int)
    def compose(stack, source):
        out=np.empty_like(stack[0])
        for i, f in enumerate(stack):
            if f is not None:
                np.copyto(out, f, where=source == i)
        return out
    lens_indices = np.array([i for i, frame in enumerate(frames[0]) if frame is not None])
    lens_src = lens_indices[np.abs(z[lens_indices, None] - z).argmin(axis=0)][src]
    lens = compose(frames[0], lens_src)
    return h, mask, src, lens, compose(frames[1], src)
