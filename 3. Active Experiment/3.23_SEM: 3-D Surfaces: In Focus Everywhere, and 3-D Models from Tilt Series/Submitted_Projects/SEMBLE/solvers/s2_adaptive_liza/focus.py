"""Focus measures, stack planning and reconstruction of Liza's adaptive S2 method.

These functions are copied unchanged from adaptive.py on the branch liza/s2-adaptive-focus (settings, energy,
isotropic, centroid, plan, reconstruct). The rest of her script (its own session on a private twin, the practice
reports) is not here: solver.py runs the sequence on the session the app provides."""
import cv2
import numpy as np

# Nominal DOF and relief from the challenge, plus local support in pixels.
settings={'S2-a':(4,9,25),'S2-b':(2,7,31),'S2-c':(33,70,21),'S2-d':(7,60,35)}

def energy(frame,win):
    x=frame.astype('f')
    dog=cv2.GaussianBlur(x,(0,0),1)-cv2.GaussianBlur(x,(0,0),2.5)
    return cv2.blur(dog*dog,(win,win))

def isotropic(frame,win):
    # The two astigmatic line foci can each give a spurious sharpness peak.
    # Use the smaller eigenvalue of the local gradient covariance.
    x=cv2.GaussianBlur(frame.astype('f'),(0,0),.8)
    dx=cv2.Sobel(x,-1,1,0)
    dy=cv2.Sobel(x,-1,0,1)
    a,b,c=[cv2.blur(v,(win,win)) for v in (dx*dx,dy*dy,dx*dy)]
    return np.maximum(a+b-np.hypot(a-b,2*c),0)

def centroid(curve):
    floor=curve.min(0)
    threshold=floor+.38*(curve.max(0)-floor)
    mass=np.zeros_like(floor)
    moment=np.zeros_like(floor)
    for i,c in enumerate(curve):
        w=np.maximum(c-threshold,0)
        mass+=w
        moment+=w*i
    return np.divide(moment,mass,out=np.full_like(moment,(len(curve)-1)/2),where=mass>0)

def plan(scout,planes,dof):
    """Bracket robust lower/upper surface peaks within a nominal scouting envelope.

    Bounds are proxies for the lowest and highest visible texture. A buried
    substrate cannot be observed. Preserve the envelope if evidence is weak.
    """
    # Reject flat curves and boundary maxima. Quantiles suppress isolated noise.
    if dof<=4:
        # The response of fine tin texture can have a broad plateau.
        center=centroid(scout)
        valid=(scout.max(0)>1.5*scout.min(0))
        if valid.mean()>.01:
            lo,hi=np.percentile(center[valid],[1,99.7])
            pad=1.55*dof/(planes[1]-planes[0])
            a=max(0,int(np.floor(lo-pad)))
            b=min(len(planes)-1,int(np.ceil(hi+pad)))
            stride=planes[1]-planes[0]
            subdivisions=int(np.ceil(stride/(.72*dof)))
            return np.linspace(planes[a],planes[b],(b-a)*subdivisions+1)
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

def reconstruct(frames,z,win,paper):
    # Use one scale per detector, constant across the series.
    curve=None
    for stack in frames:
        measure=energy if paper else isotropic
        e=np.stack([measure(f,win) for f in stack])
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
    if not paper:
        h=.75*h+.25*centroid(curve)*float(z[1]-z[0])
    h=cv2.GaussianBlur(h,(0,0),12 if paper else win/7)
    mask=np.zeros_like(k,bool)
    if paper:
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
    src=np.clip(np.rint(h/(z[1]-z[0])),0,len(z)-1).astype(int)
    def compose(stack):
        out=np.empty_like(stack[0])
        for i,f in enumerate(stack): np.copyto(out,f,where=src==i)
        return out
    lens=compose(frames[0])
    return h,mask,src,lens,compose(frames[1]) if paper else lens

