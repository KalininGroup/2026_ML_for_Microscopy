"""Parallel local affine refinement of a learned motion estimate, in native pixels."""
import os
from pathlib import Path
import sys
import numpy as np
from scipy import ndimage as ndi

from numba import njit,prange,set_num_threads


R=20
P=10
MARGIN=26


def weights(order=3):
    t=np.linspace(0,1,2049)
    if order==5:
        # Centered cardinal quintic B-spline at the six bracketing knots.
        from math import comb
        x=t[:,None]-np.arange(-2,4)[None,:]
        return (sum((-1)**j*comb(6,j)*np.maximum(x+3-j,0)**5 for j in range(7))/120).astype('f')
    return np.ascontiguousarray(np.array([(1-t)**3,4-6*t*t+3*t**3,
                                1+3*t+3*t*t-3*t**3,t**3]).T/6,dtype='f')


LUT=weights()
FINE=weights(5)


@njit(inline='always',fastmath=True)
def interp(im,x,y,tab):
    i,j=int(x),int(y)
    a=int((x-i)*2048+.5)
    b=int((y-j)*2048+.5)
    z=0.
    if tab.shape[1]==6:
        for k in range(6):
            row=j+k-2
            z+=tab[b,k]*(im[row,i-2]*tab[a,0]+im[row,i-1]*tab[a,1]+im[row,i]*tab[a,2]+im[row,i+1]*tab[a,3]+im[row,i+2]*tab[a,4]+im[row,i+3]*tab[a,5])
        return z
    for k in range(4):
        row=j+k-1
        z+=tab[b,k]*(im[row,i-1]*tab[a,0]+im[row,i]*tab[a,1]+im[row,i+1]*tab[a,2]+im[row,i+2]*tab[a,3])
    return z


@njit(cache=True,parallel=True,fastmath=True)
def iterate(ref,gx,gy,coef,seed,init,coords,tab,steps,tol,radius=R):
    # Translation, rotation, stretch and shear fitted jointly over a disk.
    # Per-worker scratch is reused within each group of adjacent grid sites.
    h,w=ref.shape
    nmax=len(coords)
    quality=np.full(seed.shape[:2],np.nan,np.float32)
    result=seed.copy()
    iterations=np.zeros(seed.shape[:2],np.uint8)
    change=np.full(seed.shape[:2],np.nan,np.float32)
    count=seed.shape[0]*seed.shape[1]
    for chunk in prange((count+15)//16):
        J=np.empty((8,nmax),np.float32)
        offsets=np.empty_like(coords)
        H=np.empty((6,6),np.float64)
        rhs=np.empty(6,np.float64)
        for q in range(chunk*16,min(chunk*16+16,count)):
            r,c=q//seed.shape[1],q%seed.shape[1]
            y,x=r*P,c*P
            if min(x,y,w-1-x,h-1-y)<MARGIN:
                continue
            n=0
            for l in range(nmax):
                dx,dy=coords[l,0],coords[l,1]
                if min(x+dx,y+dy,w-1-x-dx,h-1-y-dy)<MARGIN:
                    continue
                k=n
                n+=1
                offsets[k,0]=dx
                offsets[k,1]=dy
                ax,ay=gx[y+dy,x+dx],gy[y+dy,x+dx]
                J[0,k],J[1,k],J[2,k]=ax,ax*dx/radius,ax*dy/radius
                J[3,k],J[4,k],J[5,k]=ay,ay*dx/radius,ay*dy/radius
                J[6,k]=ref[y+dy,x+dx]
            mean=0.
            for k in range(n):
                mean+=J[6,k]
            mean/=n
            f2=0.
            for k in range(n):
                val=J[6,k]-mean
                J[6,k]=val
                f2+=val*val
            if f2<1e-8:
                continue
            for i in range(6):
                a,b=0.,0.
                for k in range(n):
                    a+=J[i,k]
                    b+=J[i,k]*J[6,k]
                a/=n
                b/=f2
                for k in range(n):
                    J[i,k]-=a+J[6,k]*b
                for j in range(i+1):
                    dot=0.
                    for k in range(n):
                        dot+=J[i,k]*J[j,k]
                    H[i,j]=dot
            # Lower triangular Cholesky factor for inverse composition.
            stable=True
            for i in range(6):
                for j in range(i+1):
                    t=H[i,j]
                    for k in range(j):
                        t-=H[i,k]*H[j,k]
                    if i==j:
                        if t<1.e-7*f2:
                            stable=False
                        H[i,j]=np.sqrt(max(t,1.e-10))
                    else:
                        H[i,j]=t/H[j,j]
            if not stable:
                continue
            u,v=float(seed[r,c,0]),float(seed[r,c,1])
            xx,xy=1.+init[r,c,0,0],init[r,c,0,1]+0.
            yx,yy=init[r,c,1,0]+0.,1.+init[r,c,1,1]
            best=-2.
            left,right=max(-radius,MARGIN-x),min(radius,w-1-MARGIN-x)
            top,bottom=max(-radius,MARGIN-y),min(radius,h-1-MARGIN-y)
            for it in range(steps):
                cx,cy=x+u,y+v
                # Bound the true ROI-clipped patch, including interpolation halo.
                lo_x=cx+min(xx*left,xx*right)+min(xy*top,xy*bottom)
                hi_x=cx+max(xx*left,xx*right)+max(xy*top,xy*bottom)
                lo_y=cy+min(yx*left,yx*right)+min(yy*top,yy*bottom)
                hi_y=cy+max(yx*left,yx*right)+max(yy*top,yy*bottom)
                if min(lo_x,lo_y,w-1-hi_x,h-1-hi_y)<tab.shape[1]//2:
                    break
                g1,g2,fg=0.,0.,0.
                for k in range(n):
                    dx,dy=offsets[k,0],offsets[k,1]
                    a=interp(coef,cx+xx*dx+xy*dy,cy+yx*dx+yy*dy,tab)
                    J[7,k]=a
                    g1+=a
                    g2+=a*a
                    fg+=a*J[6,k]
                g2-=g1*g1/n
                if g2<1e-8:
                    break
                scale=np.sqrt(f2/g2)
                score=fg*scale/f2
                if score>best:
                    best=score
                    quality[r,c]=score
                    result[r,c,0]=u
                    result[r,c,1]=v
                for i in range(6):
                    a=0.
                    for k in range(n):
                        a+=J[i,k]*J[7,k]
                    a*=scale
                    for j in range(i):
                        a-=rhs[j]*H[i,j]
                    rhs[i]=a/H[i,i]
                for i in range(5,-1,-1):
                    a=rhs[i]
                    for j in range(i+1,6):
                        a-=rhs[j]*H[j,i]
                    rhs[i]=a/H[i,i]
                iterations[r,c]=it+1
                step2=0.
                for i in range(6):
                    step2+=rhs[i]**2
                change[r,c]=np.sqrt(step2)
                if step2<tol*tol or step2>25.:
                    break
                a,b=1+rhs[1]/radius,rhs[2]/radius
                e,f=rhs[4]/radius,1+rhs[5]/radius
                det=a*f-b*e
                if det<.4:
                    break
                xx,xy=(xx*f-xy*e)/det,(xy*a-xx*b)/det
                yx,yy=(yx*f-yy*e)/det,(yy*a-yx*b)/det
                u-=xx*rhs[0]+xy*rhs[3]
                v-=yx*rhs[0]+yy*rhs[3]
    return result,quality,iterations,change


def refine(a,b,seed,steps=6,stride=1,tol=.003,threads=4,order=3,radius=R):
    set_num_threads(threads)
    if a.shape!=b.shape or a.ndim!=2 or a[::P,::P].shape!=seed.shape[:2] or seed.shape[-1]!=2:
        raise ValueError('Grid and image dimensions differ')
    if not np.isfinite(seed).all() or not np.isfinite(a).all() or not np.isfinite(b).all():
        raise ValueError('Nonfinite input')
    a=np.ascontiguousarray(a,dtype='f')
    seed=np.ascontiguousarray(seed,dtype='f')
    def derivative(axis):
        c=ndi.spline_filter1d(a,order=order,axis=axis,output=np.float32)
        kernel=[-.5,0,.5] if order==3 else [-1/24,-10/24,0,10/24,1/24]
        return ndi.correlate1d(c,kernel,axis=axis)
    coeff=ndi.spline_filter(b,order=order,output=np.float32)
    init=np.stack(np.gradient(seed,P,axis=(1,0)),axis=-1).clip(-.15,.15)
    y,x=np.mgrid[-radius:radius+1:stride,-radius:radius+1:stride]
    ix=x*x+y*y<=radius*radius
    grid=np.stack([x[ix],y[ix]],1).astype('i4')
    return iterate(a,derivative(1),derivative(0),coeff,seed,init,grid,FINE if order==5 else LUT,steps,tol,radius)
