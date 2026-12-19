"""CNN correction on a 10 px lattice. Inputs never include Ncorr or crack labels."""
import cv2 as cv
import torch
from torch import nn
import numpy as np
from motion import moments,ROOT,normalize
from strain_maps.motion import match_features,residual_passes
from strain_maps.fields import StrainEstimator,calculate,support

OUT=ROOT/'review'/'b2'
DATA=ROOT/'data'/'b2'
FILE=DATA/'model.npz'


def preprocess(a):
    x=cv.GaussianBlur(a.astype('f')/255,(5,5),.85)
    x=x-cv.GaussianBlur(x,(0,0),5.)
    x=(x-x.mean())/max(x.std(),.01)
    return x,cv.GaussianBlur(x,(7,7),1.25)


def context(a,b,uv,reference=None):
    # Median consensus suppresses isolated aliases. Approximate a smooth motion
    # locally, then learn deviations from it using the original image evidence.
    median=np.stack([cv.medianBlur(uv[...,j],3) for j in range(2)],-1)
    prior=cv.GaussianBlur(median,(5,5),.95,borderType=cv.BORDER_REPLICATE)
    y,yc=preprocess(b)
    if hasattr(reference,'context'):
        fine,coarse=reference.context(y,yc,prior)
    else:
        x,xc=preprocess(a) if reference is None else reference
        fine=moments(x,y,prior,10,window=17)
        coarse=moments(xc,yc,prior,10,window=31)
    phase=prior*(2*np.pi)
    features=[fine,coarse,uv-prior,median-prior,np.sin(phase),np.cos(phase)]
    p=np.pad(prior,((1,1),(1,1),(0,0)),mode='edge')
    for axis in (0,1):
        m=p[1:-1,:] if axis else p[:,1:-1]
        l,r=(m[:,:-2],m[:,2:]) if axis else (m[:-2],m[2:])
        features.extend([.5*(r-l),.5*(r+l)-prior])
    return prior,np.concatenate(features,-1).clip(-4,4).transpose(2,0,1).copy()


def network():
    return nn.Sequential(nn.Conv2d(34,40,1),nn.SiLU(),
                         nn.Conv2d(40,40,3,padding=1),nn.SiLU(),
                         nn.Conv2d(40,32,3,padding=1),nn.SiLU(),
                         nn.Conv2d(32,24,3,padding=1),nn.SiLU(),
                         nn.Conv2d(24,2,1))


def bounded(uv,prior,delta):
    """Keep rapid spatial variation from B. Smooth residual noise on gentle slopes."""
    # Use the largest directional change of the smooth displacement in a local
    # stencil. Units are pixels of displacement per 10 px lattice interval.
    slope=np.zeros(uv.shape[:2],dtype='f')
    for axis in (0,1):
        diff=np.diff(prior,axis=axis)
        mag=np.linalg.norm(diff,axis=2)
        lo,hi=(slope[:-1],slope[1:]) if axis==0 else (slope[:,:-1],slope[:,1:])
        np.maximum(lo,mag,out=lo)
        np.maximum(hi,mag,out=hi)
    strength=cv.dilate(slope,np.ones((3,3),'u1'))[...,None]
    trust=1./(1.+(strength/.42)**4)
    # A bad residual prediction must never push a reliable prior by several px.
    estimate=prior+.35*np.tanh(delta/.35)
    smooth=cv.GaussianBlur(estimate,(3,3),.85)
    estimate=estimate+.25*(smooth-estimate)/(1.+(strength/.19)**4)
    # In rapidly varying regions use B with only isolated component extrema
    # limited. The middle seven ranks include monotone affine ramps.
    p=np.pad(uv,((1,1),(1,1),(0,0)),mode='edge')
    patches=np.stack([p[j:j+len(uv),i:i+uv.shape[1]] for j in range(3) for i in range(3)],-1)
    ranks=np.partition(patches,[1,7],axis=-1)
    baseline=np.clip(uv,ranks[...,1]-.1,ranks[...,7]+.1)
    return baseline+trust*(estimate-baseline)


def extend(uv,shape):
    """Only supported seed vectors may influence a correction near the margin."""
    mask=support(shape)
    y,x=np.where(mask)
    return cv.copyMakeBorder(uv[y.min():y.max()+1,x.min():x.max()+1],
           int(y.min()),int(len(uv)-1-y.max()),int(x.min()),int(uv.shape[1]-1-x.max()),cv.BORDER_REPLICATE)


class Correction:
    def __init__(self,path=FILE):
        self.net=network().eval()
        with np.load(path) as d:
            self.net.load_state_dict({k:torch.from_numpy(d[k]) for k in self.net.state_dict()})
            self.mean,self.std=d['mean'],d['std']

    @torch.inference_mode()
    def __call__(self,a,b,uv,reference=None):
        uv=extend(uv,b.shape)
        prior,f=context(a,b,uv,reference)
        x=((f-self.mean)/self.std).clip(-6,6)
        delta=self.net(torch.from_numpy(x)[None])[0].numpy().transpose(1,2,0)
        return bounded(uv,prior,delta)


class B2:
    def __init__(self,path=FILE):
        self.base=StrainEstimator('B')
        self.update=Correction(path)

    def prepare(self,a):
        """Freeze one grayscale reference and return a callable for recentered frames."""
        return FixedReference(self,a)

    def __call__(self,a,b,offset=(0,0)):
        a,b=np.ascontiguousarray(a),np.ascontiguousarray(b)
        raw,_=self.base.base(a,b)
        uv=self.base.correction(a.astype('f')/255,b.astype('f')/255,raw)
        return calculate(self.update(a,b,uv),support(a.shape),offset)


class FixedReference:
    def __init__(self,model,a):
        if a.ndim!=2 or a.dtype!=np.uint8 or min(a.shape)<96:
            raise ValueError('Expected a uint8 reference, at least 96 px per side')
        self.model=model
        self.net=model.base.base.net
        self.shape=a.shape
        self.a=a.astype('f')/255
        self.ref=normalize(self.a)
        self.descriptors=self.encode(self.ref)
        self.bands=preprocess(a)
        self.mask=support(a.shape)
        self.cache=None

    @torch.inference_mode()
    def encode(self,x):
        t=torch.from_numpy(np.ascontiguousarray(x[::2,::2]))[None,None]
        return torch.nn.functional.normalize(self.net.encoder.net(t),dim=1)[0].permute(1,2,0).contiguous()

    def __call__(self,b,offset=(0,0),prior=None):
        if b.dtype!=np.uint8 or b.shape!=self.shape:
            raise ValueError('Expected a same-size uint8 frame')
        b=np.ascontiguousarray(b)
        image=b.astype('f')/255
        cur=normalize(image)
        initial=match_features(self.descriptors,self.encode(cur),prior=prior)
        measure=self.cache.moments if self.cache is not None else moments
        raw,_=residual_passes(self.net,self.ref,cur,initial,measure=measure)
        if self.cache is None:
            uv=self.model.base.correction(self.a,image,raw)
        else:
            uv=self.model.base.correction(self.a,image,raw,self.cache)
        return calculate(self.model.update(None,b,uv,self.cache or self.bands),self.mask,offset)
