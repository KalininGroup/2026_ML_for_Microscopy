"""Translation-aligned keyframes and short-wavelength horizontal scan diagnostics."""
from dataclasses import dataclass
import cv2 as cv
import numpy as np
from motion import coords
from .tiles import prepare


def scan_rows(a,mode):
    """Estimate common fast-axis jitter from inter-line phase changes in five strips."""
    empty=np.zeros(len(a),'f')
    if mode=='off':
        return a,empty,0.,'off'
    z=a.astype('f')
    z=cv.GaussianBlur(z,(5,1),.85)
    gx=cv.Sobel(z,-1,1,0,ksize=1,scale=.5)
    g=.5*(gx[:-1]+gx[1:])
    w=a.shape[1]//5*5
    def sums(v):
        return v[:,:w].reshape(len(v),5,-1).sum(-1)
    step=(-sums(g*np.diff(z,axis=0))/np.maximum(sums(g*g),1)).clip(-2.5,2.5)
    integrated=np.vstack([np.zeros((1,5),'f'),np.cumsum(step,0)])
    jitter=integrated-cv.GaussianBlur(integrated,(1,15),0,sigmaY=2.2)
    shift=np.median(jitter,axis=1).astype('f')
    rms=float(np.sqrt(np.mean(shift**2)))
    agree=float(np.median(np.mean((jitter-shift[:,None])**2,axis=0)))
    if rms<.18 or rms*rms<1.6*agree:
        return a,empty,rms,'clear'
    if mode!='correct' or rms>1.3 or np.percentile(abs(shift),99)>2.5:
        return a,shift,rms,'suspect'
    xy=coords(a.shape)
    xy[...,0]+=shift[:,None]
    return cv.remap(a,xy,None,cv.INTER_CUBIC,borderMode=cv.BORDER_REFLECT_101),shift,rms,'corrected'


@dataclass
class Anchor:
    image: np.ndarray
    tracker: object
    shift: tuple
    key: str
    uv: np.ndarray
    valid: np.ndarray
    vector: np.ndarray
    strain: np.ndarray
    mask: np.ndarray
    depth: int


def compose(anchor,q,s,xy,shift,thresholds):
    # q describes motion in aligned crop coordinates, with zero offset.
    # An original site X landed at X+U(X)-crop_shift in the anchor.
    old=anchor.uv
    pos=(xy+np.nan_to_num(old)-np.float32(anchor.shift))/10
    ix,iy=np.floor(pos).astype('i').transpose(2,0,1)
    fx,fy=pos[...,0]-ix,pos[...,1]-iy
    h,w=anchor.valid.shape
    valid=anchor.valid.copy()
    delta=np.zeros_like(old)
    scores={name:np.zeros_like(anchor.vector) for name in ('vector_confidence','strain_confidence','jump','loss','blur')}
    for dy,wy in [(0,1-fy),(1,fy)]:
        for dx,wx in [(0,1-fx),(1,fx)]:
            x,y=ix+dx,iy+dy
            weight=wx*wy
            inside=(x>=0)&(y>=0)&(x<w)&(y<h)
            idx=(y.clip(0,h-1),x.clip(0,w-1))
            valid&=(weight<=1e-6)|(inside&q['valid'][idx])
            delta+=np.nan_to_num(q['uv'][idx])*weight[...,None]
            for k in scores:
                scores[k]+=np.nan_to_num(s[k][idx])*weight
    total=old+delta+np.float32(shift)-np.float32(anchor.shift)
    # Keep the new link on the material grid before applying history.
    scores['step_confidence']=scores['vector_confidence'].copy()
    scores['vector_confidence']=np.minimum(anchor.vector,scores['vector_confidence'])
    scores['strain_confidence']=np.minimum(anchor.strain,scores['strain_confidence'])
    flags=np.zeros_like(valid,dtype='u1')
    for bit,name,t in zip((1,2,4),('jump','loss','blur'),thresholds):
        flags[scores[name]>=t]|=bit
    scores['flags']=flags
    return dict(valid=valid,uv=np.where(valid[...,None],total,np.nan)),scores


def step_check(anchor,xy,valid,cur,local_q):
    # Inspect the actual anchor-grid samples used by the surviving material.
    pos=(xy[valid]+anchor.uv[valid]-np.float32(anchor.shift))/10
    x,y=np.rint(pos).astype(int).T
    h,w=valid.shape
    keep=(x>=0)&(y>=0)&(x<w)&(y<h)
    active=np.zeros_like(valid)
    active[y[keep],x[keep]]=True
    active&=local_q['valid']
    if active.sum()<25:
        return 1.
    return consistency(anchor.image,cur,local_q['uv'],active,(0,0))


def promote(model,cur,inside,key,f,depth):
    # Invalidate damaged material before it can influence a future interpolation.
    safe=f['valid']&((f['flags']&7)==0)
    if safe.sum()<max(.5*model.support.sum(),.7*f["valid"].sum()):
        return None
    # Exclude newly damaged neighbourhoods at their positions in the new crop.
    mask=model.mask&inside.astype(bool)
    bad=f['valid']&~safe
    if bad.any():
        landed=model.xy[bad]+f['uv'][bad]-f['offset_px']
        x,y=np.rint(landed).astype(int).T
        holes=np.zeros(cur.shape,'u1')
        holes[y,x]=1
        mask&=cv.dilate(holes,np.ones((21,21),'u1'))==0
    return Anchor(cur,prepare(model.estimator,cur),tuple(f['offset_px']),key,
                  f['uv'].copy(),safe,np.nan_to_num(f['vector_confidence']),
                  np.nan_to_num(f['strain_confidence']),mask,depth)

def reconcile(ref,cur,shift,uv,valid,flags):
    """Two bounded translation updates using the accumulated local affine warp."""
    reliable=valid&((flags&7)==0)
    # Opposite sides of a detected discontinuity never share an update.
    ok=cv.erode(reliable.astype('u1'),np.ones((3,3),'u1'),borderValue=0)>0
    j,i=np.nonzero(ok)
    corr=np.full(valid.shape,np.nan,'f')
    adjustment=np.zeros_like(uv)
    if not len(j):
        return adjustment,corr
    a=ref.astype('f')/255
    b=cur.astype('f')/255
    xgrad=cv.Sobel(b,-1,1,0,ksize=1,scale=.5)
    ygrad=cv.Sobel(b,-1,0,1,ksize=1,scale=.5)
    oy,ox=np.mgrid[-10:11:2,-10:11:2].reshape(2,-1)
    # Chunk rows to stay below OpenCV remap limits even on native images.
    for start in range(0,len(j),4000):
        sl=slice(start,start+4000)
        y,x=j[sl],i[sl]
        dx=(uv[y,x+1]-uv[y,x-1])/20
        dy=(uv[y+1,x]-uv[y-1,x])/20
        px=x[:,None]*10+ox
        py=y[:,None]*10+oy
        template=a[py,px]
        template-=template.mean(1,keepdims=True)
        ts=template.std(1,keepdims=True).clip(.002)
        pos=np.stack([px,py],-1).astype('f')
        pos+=((uv[y,x]-np.float32(shift))[:,None]+dx[:,None]*ox[:,None]+dy[:,None]*oy[:,None])
        delta=np.zeros((len(y),2),'f')
        for _ in range(2):
            def take(z):
                return cv.remap(z,pos,None,cv.INTER_CUBIC,borderMode=cv.BORDER_REPLICATE)
            t=take(b)
            t-=t.mean(1,keepdims=True)
            sd=t.std(1,keepdims=True).clip(.002)
            residual=template*(sd/ts)-t
            gx,gy=take(xgrad),take(ygrad)
            def dot(l,r):
                return (l*r).mean(1)
            xx,xy,yy=dot(gx,gx),dot(gx,gy),dot(gy,gy)
            u,v=dot(residual,gx),dot(residual,gy)
            det=xx*yy-xy**2
            step=np.stack([yy*u-xy*v,xx*v-xy*u],1)/det[:,None].clip(1e-10)
            step=np.clip(step,-.35,.35)*.85
            delta+=step
            pos+=step[:,None]
        score=dot(template/ts,t/sd)
        corr[y,x]=score
        use=(score>.85)&(det>1e-9)&(np.linalg.norm(delta,axis=1)<.6)
        adjustment[y[use],x[use]]=delta[use]
    return adjustment,corr


def consistency(ref,cur,uv,valid,shift,affine=False):
    # Sparse normalized correlation check on 7 x 7 samples in a 13 px region.
    y,x=np.nonzero(valid)
    stride=max(1,len(x)//3000)
    y,x=y[::stride],x[::stride]
    oy,ox=np.mgrid[-6:7:2,-6:7:2].reshape(2,-1)
    px=x[:,None]*10+ox
    py=y[:,None]*10+oy
    target=np.stack([px,py],-1).astype('f')+(uv[y,x]-np.float32(shift))[:,None]
    if affine:
        # Compare deformed neighbourhoods, not rigid patches. Use a distinct
        # sampling pattern from reconcile and retain the original score cutoff.
        core=cv.erode(valid.astype('u1'),np.ones((3,3),'u1'),borderValue=0)
        use=core[y,x].astype(bool)
        j,i=y[use],x[use]
        dx=(uv[j,i+1]-uv[j,i-1])/20
        dy=(uv[j+1,i]-uv[j-1,i])/20
        target[use]+=dx[:,None]*ox[:,None]+dy[:,None]*oy[:,None]
    a=ref[py,px].astype('f')
    b=cv.remap(cur,target,None,cv.INTER_LINEAR).astype('f')
    a-=a.mean(1,keepdims=True)
    b-=b.mean(1,keepdims=True)
    c=np.mean(a*b,1)/np.maximum(a.std(1)*b.std(1),1)
    return float((c<.5).mean())
