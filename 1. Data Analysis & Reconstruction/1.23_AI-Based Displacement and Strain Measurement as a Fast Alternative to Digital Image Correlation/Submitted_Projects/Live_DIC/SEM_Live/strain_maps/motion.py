"""Motion-only inference. Quality scores never delete grid sites."""
import cv2 as cv
import torch
import numpy as np
from motion import Motion,normalize,resize_grid,moments,coords,sample,lk_seed
from .refine import refine,P,MARGIN


@torch.inference_mode()
def local_match(encoder,a,b,d=2,radius=6):
    """Use the frozen CNN at finer sampling after coarse external recentering."""
    x=torch.from_numpy(np.ascontiguousarray(np.stack([a[::d,::d],b[::d,::d]])))[:,None]
    f,g=torch.nn.functional.normalize(encoder.net(x),dim=1).permute(0,2,3,1).contiguous()
    return match_features(f,g,d,radius)


@torch.inference_mode()
def match_features(f,g,d=2,radius=6,prior=None):
    """Match two channels-last encoded images, including a cached reference."""
    h,w,_=f.shape
    # Dense feature evidence is pooled over a 3 x 3 grid of neighbouring sites.
    points=f[::P//d,::P//d]
    ny,nx=points.shape[:2]
    axis=torch.arange(-radius,radius+1)
    yy,xx=torch.meshgrid(axis,axis,indexing='ij')
    q=torch.stack([xx.ravel(),yy.ravel()],-1)
    padded=torch.nn.functional.pad(g,(0,0,radius,radius,radius,radius)).view(-1,32)
    width=w+2*radius
    start=(torch.arange(ny)[:,None]*width+torch.arange(nx)[None,:])*(P//d)
    if prior is not None:
        # Centre each cost volume on the predicted target descriptor.
        shift=torch.from_numpy(np.rint(prior/d).astype("int64"))
        col=(torch.arange(nx)*(P//d)+shift[...,0]).clamp(0,w-1)
        row=(torch.arange(ny)[:,None]*(P//d)+shift[...,1]).clamp(0,h-1)
        center=torch.stack([col-torch.arange(nx)*(P//d),
                            row-torch.arange(ny)[:,None]*(P//d)],-1)
        start=row*width+col
    offsets=(q[:,1]+radius)*width+(q[:,0]+radius)
    chunks=[]
    for base,key in zip(start.flatten().split(384),points.reshape(-1,32).split(384)):
        m=padded.index_select(0,(base[:,None]+offsets).flatten()).view(len(base),-1,32)
        chunks.append(torch.bmm(m,key[:,:,None]).squeeze(-1))
    score=torch.cat(chunks).reshape(ny,nx,-1).permute(2,0,1)[None]
    score=score+2*torch.nn.functional.avg_pool2d(score,3,1,1,count_include_pad=False)
    score=score[0].permute(1,2,0).reshape(ny*nx,-1)
    best=q[score.argmax(1)]
    local=(q[None]-best[:,None]).abs().amax(-1)<=1
    weights=torch.softmax((score*5).masked_fill(~local,-1e6),-1)
    result=(weights@q.float()).reshape(ny,nx,2)
    if prior is not None:
        result+=center
    return result.numpy()*d


def rescue(ref,cur,uv,corr):
    """Reacquire ambiguous LK peaks by matching the actual texture, never filling from neighbours."""
    retry=np.zeros(corr.shape,bool)
    for j,i in np.argwhere(corr<.55):
        x,y=i*P,j*P
        if min(x,y,ref.shape[0]-1-y,ref.shape[1]-1-x)<MARGIN:
            continue
        patch=ref[y-17:y+18,x-17:x+18]
        if patch.std()<.04:
            continue
        l=max(x-31,0)
        t=max(y-31,0)
        area=cur[t:y+32,l:x+32]
        scores=cv.matchTemplate(area,patch,cv.TM_CCOEFF_NORMED)
        _,score,_,(u,v)=cv.minMaxLoc(scores)
        q=np.float32([u+l+17-x,v+t+17-y])
        if score>.42 and score>corr[j,i]+.06 and np.linalg.norm(q-uv[j,i])>1.25:
            uv[j,i]=q
            retry[j,i]=True
    return retry


def learned(model,a,b,passes=2):
    ref,cur=normalize(a),normalize(b)
    if model.mode=='A':
        initial=resize_grid(lk_seed(ref,cur),16,a.shape,P)
    else:
        initial=local_match(model.encoder,ref,cur)
    return residual_passes(model,ref,cur,initial,passes)


def residual_passes(model,ref,cur,initial,passes=2,measure=moments):
    uv=initial.copy()
    if model.mode=='B':
        # Median consensus on the initial cost-volume coordinates only.
        uv=np.stack([cv.medianBlur(uv[...,j],3) for j in (0,1)],-1)
    for _ in range(passes):
        features=measure(ref,cur,uv,P)
        uv+=model.head(features).clip(-4,4)
    if model.mode=='A':
        return uv,rescue(ref,cur,uv,features[...,8])
    return uv,np.zeros(uv.shape[:2],bool)


class Estimator:
    def __init__(self,mode):
        self.net=Motion(mode,P)
        self.mode=mode

    def __call__(self,a,b):
        if a.shape!=b.shape or a.dtype!=np.uint8 or b.dtype!=np.uint8 or a.ndim!=2:
            raise ValueError('Expected paired uint8 grayscale crops')
        ref=a.astype('f')/255
        cur=b.astype('f')/255
        uv,retry=learned(self.net,ref,cur)
        if self.mode=='A':
            field,corr,n,last=refine(ref,cur,uv,steps=8,order=5,tol=.003)
            return field,dict(corr=corr,iterations=n,last_step=last,retry=retry)
        return uv,dict()
