"""Trace morphology only. No repeat discrepancy enters center choice."""
import numpy as np
import cv2
from detect import _refine

def center(m, q, sign):
    y,x=np.rint(q).astype(int)
    patch=m[y-28:y+29,x-28:x+29]
    a=cv2.GaussianBlur(patch,(0,0),3.5)-cv2.GaussianBlur(patch,(0,0),12)
    z=a*np.sign(sign)
    dy,dx=np.mgrid[-5:6,-5:6]
    search=np.where(dy**2+dx**2<=16,z[23:34,23:34],-np.inf)
    i,j=np.unravel_index(search.argmax(),search.shape)
    p=_refine(z,i+23,j+23)+[y-28,x-28]
    return p if np.linalg.norm(q-p)<=4.9 else q

def displacement(trace,loc):
    # Symmetric subpixel template registration using normalized shape.
    chips=[]
    for image,q in zip(trace,loc):
        a=cv2.getRectSubPix(image,(49,49),tuple(q[::-1]))
        chips.append(cv2.GaussianBlur(a,(0,0),1.5)-cv2.GaussianBlur(a,(0,0),9))
    def match(a,b):
        score=cv2.matchTemplate(b[8:-8,8:-8],a[13:-13,13:-13],cv2.TM_CCOEFF_NORMED)
        y,x=np.unravel_index(score.argmax(),score.shape)
        if min(y,x,10-y,10-x)<1 or score[y,x]<.5:
            return np.zeros(2)
        return _refine(score,y,x)-5
    return (match(*chips)-match(*chips[::-1]))*.5

def apertures(trace,pos,z,ids,mode):
    ap=np.full_like(pos,np.nan)
    for k in ids:
        for i in range(0,len(pos),2):
            u=slice(i,i+2)
            loc=pos[u,k]
            if not ((loc>=28)&(loc<=227)).all():
                continue
            if mode in ('register','rigid'):
                delta=displacement(trace[u],loc)
                ap[u,k]=loc+np.array([-.5,.5])[:,None]*delta
                continue
            if mode=='stable':
                ap[u,k]=loc.mean(0)
                continue
            p=np.array([center(trace[j],pos[j,k],z[j,k]) for j in (i,i+1)])
            if mode=='peak':
                ap[u,k]=p
            elif mode=='pair':
                ap[u,k]=loc+(p-loc).mean(0)
            else:
                raise ValueError(mode)
    if mode=='rigid':
        for i in range(len(pos)):
            ok=np.isfinite(ap[i,:,0])
            if ok.sum()>1:
                ap[i,ok]=pos[i,ok]+(ap[i,ok]-pos[i,ok]).mean(0)
    return ap

def reference_shape(trace,pos,z,ids,mode):
    q=pos[:,ids]
    valid=np.flatnonzero(((q>=35)&(q<=220)).all((1,2)))
    if mode=='central':
        # Central complete acquisition, first repeat, at median native coordinates.
        common=valid[valid%2==0]
        ref=common[(len(common)-1)//2]
        return np.rint(np.median(q[valid],axis=0)).astype(int),ref
    from assignment import band
    patches=np.array([[cv2.getRectSubPix(band(trace[i]),(25,25),tuple(pos[i,k,::-1]))*np.sign(z[i,k])
                       for k in ids] for i in valid])
    similarity=sum(np.corrcoef(patches[:,k].reshape(len(valid),-1)) for k in range(len(ids)))
    if mode=='consensus':
        # Joint shape medoid across complete repeats, removing single-scan outliers.
        complete=[i for i in valid if i%2==0 and i+1 in valid]
        ranks=np.median(similarity,axis=1)
        ref=max(complete,key=lambda i:min(ranks[valid==i][0],ranks[valid==i+1][0]))
        return np.rint(q[ref:ref+2].mean(0)).astype(int),ref
    ref=valid[np.median(similarity,axis=1).argmax()]
    return np.rint(q[ref]).astype(int),ref
