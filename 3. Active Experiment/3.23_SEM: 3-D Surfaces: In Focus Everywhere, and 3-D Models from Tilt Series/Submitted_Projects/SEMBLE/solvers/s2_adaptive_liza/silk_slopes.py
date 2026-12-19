"""Screened gradient integration in physical units. No reference inputs."""
import numpy as np
import cv2
from scipy.ndimage import gaussian_filter
from scipy.sparse import coo_matrix,diags
from scipy.sparse.linalg import spsolve

def refine(base,lens,mask,bsd,angle,pitch,d,max_height=60,length=2.):
    # Approximate offset by the low tail and equalize the upper quartiles.
    # No assumption that a shaded pore has equal brightness in the four quadrants.
    b=bsd.astype(np.float32)
    lo,hi=np.percentile(b,[0.5,75],axis=(1,2)).astype(np.float32)
    scale=np.maximum(hi-lo,1)
    filtered=[gaussian_filter(np.maximum(x-l,0)/s,2) for x,l,s in zip(b,lo,scale)]
    A,B,C,D=filtered
    tot=A+B+C+D+1e-5
    sx=(A+D-B-C)/tot
    sy=(A+B-C-D)/tot
    ph=np.deg2rad(angle)
    c,s=np.cos(ph),np.sin(ph)
    k=np.sqrt(2)*np.tan(np.deg2rad(62))/.75
    p=np.clip(-k*(c*sx+s*sy),-2,2).astype(np.float32)
    q=np.clip(k*(-s*sx+c*sy),-2,2).astype(np.float32)
    # Gate large shadow imbalances. Bright InLens ridges are likely boundaries.
    visibility=np.clip(5*np.minimum.reduce(filtered)/tot,0,1)
    visibility[mask | (lens>=235)]=0
    np.savez(d/'slopes.npz',p=p,q=q,confidence=visibility)
    H,W=base.shape
    ds=4
    shape=(W//ds,H//ds)
    def down(x):
        return cv2.resize(x.astype(np.float32),shape,interpolation=cv2.INTER_AREA).astype(float)
    z=down(base)
    px=pitch*ds
    m=down(mask)
    v=down(visibility)
    edge=down(lens)
    idx=np.arange(z.size).reshape(z.shape)
    rhs=z.copy().ravel()
    rr=[];cc=[];vv=[]
    for axis,g in [(1,p),(0,q)]:
        left,right=(np.s_[:,:-1],np.s_[:,1:]) if axis else (np.s_[:-1,:],np.s_[1:,:])
        i,j=idx[left].ravel(),idx[right].ravel()
        gd=down(g)
        target=(.5*px*(gd[left]+gd[right])).ravel()
        weight=np.minimum(v[left],v[right])*np.exp(-((edge[left]-edge[right])/35)**2)
        weight[(m[left]+m[right])>0]=0
        weight*=np.exp(-((z[left]-z[right])/4)**2)
        w=weight.ravel()*(length/px)**2
        rhs[i]-=w*target
        rhs[j]+=w*target
        rr.extend([i,j,i,j]);cc.extend([i,j,j,i]);vv.extend([w,w,-w,-w])
    mat=coo_matrix((np.concatenate(vv),(np.concatenate(rr),np.concatenate(cc))),shape=(z.size,z.size)).tocsc()
    sol=spsolve(mat+diags(np.ones(z.size),format='csc'),rhs).reshape(z.shape)
    delta=cv2.resize((sol-z).astype(np.float32),(W,H),interpolation=cv2.INTER_LINEAR)
    h=np.where(mask,0.,np.clip(base+delta,0,max_height)).astype(np.float32)
    return h,dict(bsd_low=lo.tolist(),bsd_scale=scale.tolist(),mask_fraction=float(mask.mean()))
