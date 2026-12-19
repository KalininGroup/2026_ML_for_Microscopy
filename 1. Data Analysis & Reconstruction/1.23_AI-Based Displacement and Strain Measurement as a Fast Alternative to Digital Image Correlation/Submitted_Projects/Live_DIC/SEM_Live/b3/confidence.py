"""Optional reliability maps. No feedback into the displacement calculation."""
import cv2 as cv
import numpy as np
from motion import coords,sample
from b2.model import extend
from .model import DATA,FILE,unpack,infer
from m6.sem_data import sha

HEAD=DATA/'confidence.npz'
NAMES=('vector_confidence','strain_confidence','jump','loss','blur')
VECTOR=.05
STRAIN=.001


def features(a,b,q,offset):
    u=extend(q['uv']-np.float32(offset),a.shape)
    if not np.isfinite(u).all():
        raise ValueError('Compute confidence on the native prediction before applying external masks')
    xy=coords(a.shape)
    dst=xy+sample(u,xy/10)
    ref=a.astype('f')/255
    cur=b.astype('f')/255
    aligned=sample(cur,dst)
    def pool(x):
        return cv.blur(x,(21,21))[::10,::10].copy()
    def sd(x,mean):
        return np.sqrt(np.maximum(pool(x*x)-mean**2,0)+1e-6)
    def focus(x):
        return (x-cv.GaussianBlur(x,(5,5),1.1))**2
    m1,m2=pool(ref),pool(aligned)
    std1,std2=sd(ref,m1),sd(aligned,m2)
    h1=np.sqrt(pool(focus(ref))+1e-6)
    h2=np.sqrt(pool(sample(focus(cur),dst))+1e-6)
    smooth=lambda v:cv.GaussianBlur(v,(7,7),1.25)
    x,y=smooth(ref),smooth(aligned)
    mx,my=pool(x),pool(y)
    r=((pool(x*y)-mx*my)/(sd(x,mx)*sd(y,my))).clip(-1,1)
    fine=((pool(ref*aligned)-m1*m2)/(std1*std2)).clip(-1,1)
    diff=ref-aligned
    parts=[std1,std2,h1,h2,np.log(std2/std1),np.log(h2/h1),h1/std1,h2/std2,
           fine,r,sd(diff,pool(diff)),cv.erode(r,np.ones((3,3),'u1')),
           m2-m1,cv.blur(r,(5,5))]
    for j in range(2):
        v=u[...,j]
        dx=cv.Sobel(v,-1,1,0,scale=.125)
        dy=cv.Sobel(v,-1,0,1,scale=.125)
        parts.extend([dx,dy,abs(v-cv.medianBlur(v,3)),abs(v-cv.blur(v,(5,5))),
                      np.cos(2*np.pi*v),np.sin(2*np.pi*v)])
    return np.stack(parts).clip(-5,5).astype('f')


class Confidence:
    extract=staticmethod(features)

    def __init__(self):
        self.model=unpack(HEAD,26,5)
        with np.load(HEAD) as d:
            if d['model'].item()!=sha(FILE):
                raise ValueError('Confidence checkpoint requires the matching B3 weights')
            self.knots=[(d['x'+str(i)],d['p'+str(i)]) for i in range(5)]
            self.thresholds=d['thresholds']

    def __call__(self,a,b,q,offset=(0,0)):
        x=self.extract(a,b,q,offset)
        return self.evaluate(x,q)

    def evaluate(self,x,q):
        raw=infer(self.model,x)
        result={}
        for i,k in enumerate(NAMES):
            mask=q['strain_valid'] if i==1 else q['valid']
            score=np.interp(raw[...,i],*self.knots[i]).astype('f')
            score[~mask]=np.nan
            result[k]=score
        # A constant 21 px neighborhood cannot support image tracking. Keep
        # this deterministic failure separate from the learned blur estimate.
        flat=(np.minimum(x[0],x[1])<.5/255)&q['valid']
        touched=cv.dilate(flat.astype('u1'),np.ones((5,5),'u1')).astype(bool)
        result['loss'][flat]=1
        result['blur'][flat]=0
        result['vector_confidence'][flat]=0
        result['strain_confidence'][touched&q['strain_valid']]=0
        flags=np.zeros(q['valid'].shape,dtype='u1')
        for bit,k in enumerate(NAMES[2:]):
            flags[result[k]>=self.thresholds[bit]]|=1<<bit
        flags[~q['valid']]|=8
        flags[~q['strain_valid']]|=16
        result['flags']=flags
        return result
