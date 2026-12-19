"""Bound descriptor memory while preserving a common 10 px reference lattice."""
import os
import cv2 as cv
import numpy as np
from .spatial import Uncertain


# Keep one encoded 2048 x 1536 reference for streaming. Bound memory on larger scans.
CACHE_PIXELS=2048*1536


def prepare(model,ref):
    if getattr(model,'fast',False):
        from s1.fast import warmup
        warmup()
    if ref.size<=CACHE_PIXELS and max(ref.shape)<=2400:
        return model.prepare(ref)
    if getattr(model,'fast',False):
        return TileCache(model)
    return None


class TileCache:
    """Lazy, reference-local cache. Pin the first tiles that fit to avoid LRU scan thrashing."""
    def __init__(self,model):
        self.model=model
        self.limit=max(0,int(os.getenv('SEM_DIC_TILE_MIB','640')))*1024**2
        self.reserved=0
        self.tiles={}

    def get(self,key,a):
        if key in self.tiles:
            return self.tiles[key]
        tracker=self.model.prepare(a)
        # 32 channels per 2x2 descriptor, five float images, pooled fields and
        # room for the optional quality features. Does not include working memory.
        cost=64*a.size+65536
        if self.reserved+cost<=self.limit:
            self.tiles[key]=tracker
            self.reserved+=cost
        return tracker


def quality(model,tracker,a,b,q,offset):
    cache=getattr(tracker,'cache',None)
    if cache is not None and hasattr(model.quality,'cached'):
        return model.quality.cached(a,b,q,offset,cache)
    return model.quality(a,b,q,offset)


def blocks(n):
    for i in range(0,n,900):
        yield i,min(n,i+900)


def predict(model,ref,cur,tracker,offset,prior):
    if tracker is not None and not isinstance(tracker,TileCache):
        q=tracker(cur,offset,prior)
        return q,quality(model,tracker,ref,cur,q,offset)
    h,w=ref.shape
    shape=((h+9)//10,(w+9)//10)
    uv=np.full((*shape,2),np.nan,'f')
    valid=np.zeros(shape,bool)
    scores={}
    for y,v in blocks(h):
        for x,u in blocks(w):
            dst=np.s_[y//10:(v+9)//10,x//10:(u+9)//10]
            shift=np.zeros(2,dtype=int)
            if prior is not None:
                shift=np.rint(np.median(prior[dst],axis=(0,1))).astype(int)
            left,top=max(0,x-110),max(0,y-110)
            right,bottom=min(w,u+110),min(h,v+110)
            # Last sliver still needs enough halo on the opposite side.
            a=ref[top:bottom,left:right]
            l,t=left+shift[0],top+shift[1]
            r,b=l+a.shape[1],t+a.shape[0]
            if l>=w or t>=h or r<=0 or b<=0:
                continue
            target=cv.copyMakeBorder(cur[max(0,t):b,max(0,l):r],
                max(0,-t),max(0,b-h),max(0,-l),max(0,r-w),cv.BORDER_REPLICATE)
            seed=None if prior is None else prior[top//10:(bottom+9)//10,left//10:(right+9)//10]-shift
            base=np.float32(offset)+shift
            tile=(tracker.get((top,left,bottom,right),a) if tracker is not None
                  else model.estimator.prepare(a))
            q=tile(target,base,seed)
            s=quality(model,tile,a,target,q,base)
            src=np.s_[(y-top)//10:(v-top+9)//10,(x-left)//10:(u-left+9)//10]
            uv[dst]=q['uv'][src]
            valid[dst]=q['valid'][src]
            # Do not accept estimates that sampled a tile edge.
            yy,xx=np.mgrid[y:v:10,x:u:10]
            end=uv[dst]-np.float32(offset)
            valid[dst]&=((xx+end[...,0]>=l+26)&(xx+end[...,0]<r-26)&
                         (yy+end[...,1]>=t+26)&(yy+end[...,1]<b-26))
            for key,local in s.items():
                if key not in scores:
                    scores[key]=np.zeros(shape,local.dtype)
                scores[key][dst]=local[src]
    if not scores:
        raise Uncertain('No overlapping tiles')
    return dict(uv=uv,valid=valid),scores
