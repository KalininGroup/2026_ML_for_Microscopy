from .decision import probability
from .strips import describe,features
from pathlib import Path
from .early import Detector as Base
TAU=0.5000000000000001
import json
import numpy as np
from functools import lru_cache

def change(p,c,active):
    if active:return .9,np.array([.1,0.,0.,.9,0.])
    return p,c

class Detector(Base):
    def __init__(self,info):
        super().__init__(info)
        self.last=0.
        self.first=None
        self.pitch_nm=info['pixel_size_nm']
    def threshold(self):raise NotImplementedError
    def baseline(self,y,a,b):return super().step(y,a,b)
    def step(self,y,a,b):
        p,c=self.baseline(y,a,b)
        if self.first is None:
            if p>=TAU:self.first='base'
            elif y>=127 and (y+1)%64==0:
                net=self.network
                u,v=np.stack(net.trace[-128:]),np.stack(net.retrace[-128:])
                strip=describe(np.minimum(u,v+np.median(u-v,axis=1,keepdims=True)),self.pitch_nm)
                if y==127:self.ref=strip
                else:
                    q=probability(features(self.ref,strip,self.pitch_nm))
                    if min(q,self.last)>self.threshold():self.first='satellite'
                    self.last=q
        return change(p,c,self.first=='satellite')
