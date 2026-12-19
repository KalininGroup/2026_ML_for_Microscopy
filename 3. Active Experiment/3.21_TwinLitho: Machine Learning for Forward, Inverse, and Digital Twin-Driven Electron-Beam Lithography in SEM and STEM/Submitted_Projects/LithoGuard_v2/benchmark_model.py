"""Reimplementation of the original TwinLitho notebook benchmark, based on the
public MIT-licensed TwinLitho v2.0 notebook by Kenan Elibol, MPI-FKF.
Source: https://github.com/KenanElibol/TwinLitho/blob/4c700ebe5be15c9183bb29e1906d1e61eaaa2b5f/TwinLitho_Challenge.ipynb
Use the organizer's original module for independent verification.
"""
from dataclasses import dataclass, replace
import numpy as np
from scipy.ndimage import convolve1d, distance_transform_edt, binary_erosion
from scipy.special import expit
SIZE=80
SEED=2026
@dataclass(frozen=True)
class Process:
    pitch:float=.5
    core:float=1.1
    halo:float=13.
    fraction:float=.18
    gain:float=1.
    contrast:float=12.
    dx:int=0
    dy:int=0
    cap:float=4.
def shift(a, dx, dy):
    h,w=a.shape
    out=np.zeros_like(a)
    if abs(dx)<w and abs(dy)<h:
        out[max(0,dy):min(h,h+dy),max(0,dx):min(w,w+dx)]=a[max(0,-dy):min(h,h-dy),max(0,-dx):min(w,w-dx)]
    return out
def gaussian(sigma):
    r=int(np.ceil(4*sigma)); x=np.arange(-r,r+1)
    k=np.exp(-.5*(x/sigma)**2)
    return k/k.sum()
class TwinLitho:
    def __init__(self,process):
        self.process=process
        self.core=gaussian(process.core/process.pitch)
        self.halo=gaussian(process.halo/process.pitch)
    def blur(self,a):
        def conv(k):
            return convolve1d(convolve1d(a,k,axis=0,mode='constant'),k,axis=1,mode='constant')
        f=self.process.fraction
        return (1-f)*conv(self.core)+f*conv(self.halo)
    def forward(self,d):
        p=self.process
        return p.gain*shift(self.blur(np.asarray(d,dtype=float)),p.dx,p.dy)
    def adjoint(self,s):
        p=self.process
        return p.gain*self.blur(shift(np.asarray(s,dtype=float),-p.dx,-p.dy))
    def develop(self,e): return expit(self.process.contrast*(e-1))
    def inverse(self,target,steps=35,initial=None,penalty=.008):
        d=np.clip(1.6*target if initial is None else initial,0,self.process.cap)
        trace=[]
        for _ in range(steps):
            r=self.forward(d)-1.4*target
            trace.append(float(np.mean(.5*r*r+penalty*d)))
            d=np.clip(d-.95/self.process.gain**2*(self.adjoint(r)+penalty),0,self.process.cap)
        return d,np.array(trace)
def geometry(family,seed,size=80,pitch=.5):
    rng=np.random.default_rng(seed)
    y,x=(np.indices((size,size))-(size-1)/2)*pitch
    x,y=x-rng.uniform(-2,2),y-rng.uniform(-2,2)
    width,period=rng.uniform(1.3,4.2),rng.uniform(6,10)
    gx=np.abs(x-period*np.round(x/period)); gy=np.abs(y-period*np.round(y/period))
    if family=='lines': m=gx<width/2
    elif family=='dots': m=np.hypot(gx,gy)<width/2
    elif family=='rings': m=np.abs(np.hypot(gx,gy)-period*.28)<width/3
    elif family=='bowtie':
        u=np.abs(x)-width/2
        m=(u>0)&(u<13)&(np.abs(y)<.65*u)
    else: raise ValueError(family)
    edge=size*pitch*.39
    return (m&(np.abs(x)<edge)&(np.abs(y)<edge)).astype(float)
def metrics(mask,target,pitch):
    a,b=np.asarray(mask,bool),np.asarray(target,bool)
    i=np.count_nonzero(a&b); u=np.count_nonzero(a|b); total=a.sum()+b.sum()
    ea=a^binary_erosion(a); eb=b^binary_erosion(b)
    edge=np.nan if not ea.any() or not eb.any() else pitch*(distance_transform_edt(~ea)[eb].mean()+distance_transform_edt(~eb)[ea].mean())*.5
    return dict(IoU=i/u if u else 1.,Dice=2*i/total if total else 1.,edge_nm=float(edge))
