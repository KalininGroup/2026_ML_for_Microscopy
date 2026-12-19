"""Streaming S1 features. Preserve OpenCV's warp, sampling phase and reflected edges."""
import cv2 as cv
import numpy as np
from strain_maps.refine import njit,prange,set_num_threads
from numba import config
from functools import lru_cache
from motion import warp_grid
from strain_maps.residual import norm


@njit(cache=True,parallel=True)
def _pool(gx,gy,ref,warped,pitch,width):
    # Fuse nine products and row sums. Keep only the columns anchored on the
    # measurement lattice, then reduce vertically at the requested rows.
    h,w=ref.shape
    ny,nx=(h+pitch-1)//pitch,(w+pitch-1)//pitch
    r=width//2
    rows=np.empty((h,nx,9),np.float64)
    out=np.empty((ny,nx,9),np.float32)
    for block in prange((h+31)//32):
        prefix=np.empty((w+width,9),np.float64)
        for k in range(9):
            prefix[0,k]=0.
        for i in range(block*32,min(block*32+32,h)):
            for j in range(w+2*r):
                x=abs(j-r)
                if x>=w:
                    x=2*w-2-x
                a=gx[i,x]
                b=gy[i,x]
                v=warped[i,x]
                d=ref[i,x]-v
                prefix[j+1,0]=prefix[j,0]+a*a
                prefix[j+1,1]=prefix[j,1]+a*b
                prefix[j+1,2]=prefix[j,2]+b*b
                prefix[j+1,3]=prefix[j,3]+a*d
                prefix[j+1,4]=prefix[j,4]+b*d
                prefix[j+1,5]=prefix[j,5]+d*d
                prefix[j+1,6]=prefix[j,6]+d
                prefix[j+1,7]=prefix[j,7]+v*v
                prefix[j+1,8]=prefix[j,8]+v
            for j in range(nx):
                for k in range(9):
                    rows[i,j,k]=prefix[j*pitch+width,k]-prefix[j*pitch,k]
    scale=1./(width*width)
    for i in prange(ny):
        sums=np.zeros((nx,9),np.float64)
        for offset in range(width):
            y=abs(int(i*pitch+offset)-r)
            if y>=h:
                y=2*h-2-y
            for j in range(nx):
                for k in range(9):
                    sums[j,k]+=rows[y,j,k]
        for j in range(nx):
            for k in range(9):
                out[i,j,k]=sums[j,k]*scale
    return out


def variance(a,window):
    def pool(x):
        return cv.boxFilter(x,-1,(window,window))[::10,::10].copy()
    return pool(a*a)-pool(a)**2


def pooled(a,warped,window,va):
    avg=cv.addWeighted(a,.5,warped,.5,0)
    x=cv.Sobel(avg,cv.CV_32F,1,0,scale=.125)
    y=cv.Sobel(avg,cv.CV_32F,0,1,scale=.125)
    set_num_threads(min(config.NUMBA_NUM_THREADS,max(1,cv.getNumThreads())))
    xx,xy,yy,xt,yt,dd,d,vv,v=_pool(x,y,a,warped,10,window).transpose(2,0,1)
    tt=np.maximum(dd-d**2,0)
    vb=vv-v**2
    strength=xx+yy+.0001
    corr=(va+vb-tt)/(2*np.sqrt(np.maximum(va*vb,.00001)))
    return np.stack((xt/strength,yt/strength,(xx-yy)/strength,xy/strength,
               np.sqrt(tt/strength),strength,va,vb,corr.clip(-1,1)),axis=-1).clip(-10,10)


@lru_cache(maxsize=1)
def warmup():
    """Compile on reference setup, before the first deformed frame arrives."""
    small=np.zeros((48,48),dtype='f')
    set_num_threads(min(config.NUMBA_NUM_THREADS,max(1,cv.getNumThreads())))
    _pool(small,small,small,small,10,25)


class CachedFeatures:
    """One immutable reference or tile. No shared mutable frame state."""
    def __init__(self,a,ref,bands):
        self.normal=norm(a)
        self.bands=bands
        self.var={w:variance(x,w) for w,x in zip((25,21,17,31),(ref,self.normal,*bands))}
        self.appearance=None

    def moments(self,a,b,uv,pitch=10,window=25,grid=None):
        assert pitch==10 and a.dtype==b.dtype==np.float32
        if grid is None:
            grid=warp_grid(uv,a.shape,pitch)
        warped=cv.remap(b,grid,None,cv.INTER_LINEAR,borderMode=cv.BORDER_REPLICATE)
        return pooled(a,warped,window,self.var[window])

    def context(self,y,yc,prior):
        x,xc=self.bands
        grid=warp_grid(prior,x.shape,10)
        return (self.moments(x,y,prior,window=17,grid=grid),
                self.moments(xc,yc,prior,window=31,grid=grid))
