from functools import lru_cache
from pathlib import Path
import numpy as np
from scipy.special import logsumexp
from .recurrent import advance
from .calibrated import Detector as Guard
import json
ROOT=Path(__file__).resolve().parent
@lru_cache
def models():
    result=[]
    for seed in [817,829]:
        with np.load(ROOT/f'model-{seed}.npz') as f:result.append(dict(f))
    return result

class Evidence:
    def __init__(self):
        self.hidden=[np.zeros(64,dtype='f') for _ in models()]
        self.previous=-np.inf
    def step(self,x):
        logits=[]
        for i,w in enumerate(models()):
            self.hidden[i],v=advance(x,self.hidden[i],w)
            logits.append(v[1]-logsumexp(v[[0,2,3,4]]))
        v=float(np.mean(logits))
        out=min(self.previous,v)
        self.previous=v
        return out

@lru_cache
def cutoff():
    return json.loads((ROOT/'calibration.json').read_text())['cut']

class Detector(Guard):
    def __init__(self,info):
        super().__init__(info)
        self.trend=Evidence()
        self.wear_alarm=False
    def step(self,y,a,b):
        p,c=super().step(y,a,b)
        if (y+1)%8==0 and y>=103 and not self.wear_alarm:
            s=self.network.net
            x=np.arcsinh((np.stack(s.x[-8:])-s.center)/s.scale).astype('f')
            self.wear_alarm=self.trend.step(np.r_[x.mean(0),x.std(0)])>cutoff()
        if self.wear_alarm and p<=.5:
            return .9,np.array([.1,.9,0.,0.,0.])
        return p,c
