"""Recover a displacement prior. No image or strain is warped by this module."""
import warnings
import cv2 as cv
import numpy as np


class Uncertain(ValueError):
    """The frame cannot be compared to the reference."""


def band(a, scale):
    h,w=a.shape
    z=cv.resize(a[:h//scale*scale,:w//scale*scale],(w//scale,h//scale),
                interpolation=cv.INTER_AREA).astype('f')
    return z-cv.GaussianBlur(z,(0,0),3.)


def peak(a,b,mask,origin,x,y,r,d,guess=None,radius=0,gradient=None):
    # Return reference-centred pixel offsets even for non-aligned ROI origins.
    i,j=x//d,y//d
    l,t=i-r,j-r
    if mask[t*d:(j+r)*d,l*d:(i+r)*d].mean()<.8:
        return
    patch=a[t:j+r,l:i+r]
    if gradient is not None:
        # Match a deformed reference window, keeping the centre fixed.
        warp=np.eye(2)+gradient
        center=np.full(2,r-.5)
        patch=cv.warpAffine(patch,np.column_stack([warp,center-warp@center]),
                            (2*r,2*r),borderMode=cv.BORDER_REFLECT_101)
    if patch.std()<1:
        return
    loc=np.array(origin)+[l*d,t*d]
    left=top=0
    region=b
    if guess is not None:
        u,v=np.rint((loc+guess)/d).astype(int)
        left,top=max(0,u-radius),max(0,v-radius)
        region=b[top:max(0,v+2*r+radius+1),left:max(0,u+2*r+radius+1)]
    if min(region.shape)<2*r:
        return
    score=cv.matchTemplate(region,patch,cv.TM_CCOEFF_NORMED)
    _,best,_,(u,v)=cv.minMaxLoc(score)
    if best<.21:
        return
    score[max(0,v-2):v+3,max(0,u-2):u+3]=-1
    if best-score.max()<.035:
        return
    return (np.array([left+u,top+v])*d-loc,best)


def spatial(ref,image,origin,mask):
    h,w=ref.shape
    d=8 if min(h,w)>=2200 else 4 if min(h,w)>=480 else 2
    a,b=band(ref,d),band(image,d)
    r=min(22,min(a.shape)//5)
    def axis(n):
        edge=max(r*d,n//8)
        return np.linspace(edge,n-edge,9 if n>=2200 else 5 if n>=800 else 3,dtype=int)
    sites=[]
    for y in axis(h):
        for x in axis(w):
            hit=peak(a,b,mask,origin,x,y,r,d)
            if hit:
                sites.append([x,y,*hit[0],hit[1]])
    if len(sites)<4:
        raise Uncertain('Too few distinct multiscale matches')
    z=np.float32(sites)
    affine,inlier=cv.estimateAffine2D(z[:,:2].copy(),z[:,2:4].copy(),
                                    ransacReprojThreshold=5*d)
    if affine is None or inlier.sum()<max(4,.55*len(z)) or np.linalg.norm(affine[:,:2])>.25:
        raise Uncertain('No consistent multiscale deformation')
    # Refine the affine seed on a denser lattice, then interpolate deviations.
    # An absent peak contributes no local correction.
    fine=max(2,d//2)
    a,b=band(ref,fine),band(image,fine)
    r=min(24,min(a.shape)//6)
    def nodes(n):
        return np.linspace(fine*r,n-fine*r,max(3,1+int(np.ceil(n/300))),dtype=int)
    xs,ys=nodes(w),nodes(h)
    delta=np.zeros((len(ys),len(xs),2),'f')
    scores=np.zeros(delta.shape[:2],"f")
    for j,y in enumerate(ys):
        for i,x in enumerate(xs):
            seed=affine@[x,y,1]
            hit=peak(a,b,mask,origin,x,y,r,fine,seed,26,affine[:,:2])
            if hit and np.linalg.norm(hit[0]-seed)<24*fine:
                delta[j,i]=hit[0]-seed
                scores[j,i]=hit[1]
    # Reject isolated peaks relative to the surrounding deviations.
    padded=np.pad(np.where((scores>0)[...,None],delta,np.nan),((1,1),(1,1),(0,0)),mode="edge")
    with warnings.catch_warnings():
        warnings.simplefilter("ignore",RuntimeWarning)
        med=np.nanmedian(np.stack([padded[j:j+len(ys),i:i+len(xs)]
                                   for j in range(3) for i in range(3)]),axis=0)
    good=(scores>0)&(np.linalg.norm(delta-med,axis=2)<max(10,4*fine))
    scores=scores[good]
    delta[~good]=np.nan_to_num(med[~good])
    if len(scores)<max(3,.1*good.size*mask.mean()):
        raise Uncertain('Insufficient local matches after coarse registration')
    yy,xx=np.mgrid[:h:10,:w:10].astype('f')
    mx=np.interp(xx,xs,np.arange(len(xs))).astype('f')
    my=np.interp(yy,ys,np.arange(len(ys))).astype('f')
    field=cv.remap(delta,mx,my,cv.INTER_LINEAR,borderMode=cv.BORDER_REPLICATE)
    field+=np.stack([xx,yy,np.ones_like(xx)],-1)@affine.T
    shift=tuple(map(int,np.rint(np.median(field[mask[::10,::10]],axis=0))))
    return shift,float(np.median(scores)),len(scores),field-np.float32(shift)

