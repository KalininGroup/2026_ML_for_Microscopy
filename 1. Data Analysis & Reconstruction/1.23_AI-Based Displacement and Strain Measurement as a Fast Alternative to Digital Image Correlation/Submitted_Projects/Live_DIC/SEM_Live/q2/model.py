import cv2 as cv
import numpy as np
from motion import coords,sample,ROOT
from b2.model import extend
from b3.confidence import Confidence as Base,features
from b3.model import unpack
from m6.sem_data import sha
from s1.confidence import WEIGHTS

OUT=ROOT/'review'/'q2'
DATA=ROOT/'data'/'q2'
HEAD=DATA/'confidence.npz'
LOCK=DATA/'motion.sha256'


def signature():
    return ''.join(sha(p)+'\n' for p in WEIGHTS[:-1])


def appearance(image,dst):
    # Compare focus on the original sensor samples to avoid resampling blur.
    z=image.astype('f')/255
    def at(x):
        return x[::10,::10].copy() if dst is None else sample(x,dst)
    def avg(x):
        return at(cv.blur(x,(21,21)))
    def power(x):
        return np.sqrt(avg(x*x).clip(0)+1e-6)
    mean=avg(z)
    std=np.sqrt((avg(z*z)-mean**2).clip(0)+1e-6)
    lo=cv.GaussianBlur(z,(5,5),.95)
    mid=cv.GaussianBlur(lo,(13,13),2.3)
    fine=power(z-lo)
    edge=power(lo-mid)
    low=power(mid-cv.blur(mid,(17,17)))
    cutoff=z.mean()-1.85*max(z.std(),.035)
    dark=avg((lo<cutoff).astype('f'))
    bright=avg((lo>2*z.mean()-cutoff).astype('f'))
    return [fine,edge,low,edge/std,fine/std,dark,bright,avg((z<.1).astype('f'))]


def extract(a,b,q,offset,appearance_ref=None):
    base=features(a,b,q,offset)
    dst=coords(a.shape,10)+extend(q['uv']-np.float32(offset),a.shape)
    x=appearance(a,None) if appearance_ref is None else appearance_ref
    y=appearance(b,dst)
    extra=np.stack(x+y+[np.log(j/i) for i,j in zip(x[:5],y[:5])])
    return np.concatenate([base,extra.clip(-5,5)]).astype('f')


class Recognition(Base):
    extract=staticmethod(extract)

    def cached(self,a,b,q,offset,cache):
        if cache.appearance is None:
            cache.appearance=appearance(a,None)
        return self.evaluate(extract(a,b,q,offset,cache.appearance),q)

    def __init__(self,HEAD=HEAD,LOCK=LOCK):
        if LOCK.read_text()!=signature():
            raise ValueError('Q2 needs the frozen S1 motion weights')
        self.model=unpack(HEAD,47,5)
        with np.load(HEAD) as d:
            if d['model'].item()!=sha(LOCK):
                raise ValueError('Q2 checkpoint mismatch')
            self.knots=[(d['x'+str(i)],d['p'+str(i)]) for i in range(5)]
            self.thresholds=d['thresholds']
