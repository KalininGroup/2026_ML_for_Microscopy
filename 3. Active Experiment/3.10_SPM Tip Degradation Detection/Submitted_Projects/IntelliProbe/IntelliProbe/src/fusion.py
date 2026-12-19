"""IntelliProbe causal first crossing across four frozen policies."""
import numpy as np
from collections import deque
from integrated_detector import Detector as Base,BASE_THRESHOLD
from intelliprobe_detector import enrich_geometry
from intelliprobe_features import NativeBank
from texture_features import TextureBank
from cumulative import CumulativeGate,first_alarm

class Gate:
    def __init__(self):
        self.slow=None
        self.hist=deque(maxlen=4)
        self.a=self.b=self.c=0.
        self.alarm=-1
    def update(self,a,b,c):
        self.a=float(np.float32(1)-np.float32(a))
        v=float(np.float32(1)-np.float32(b))
        self.slow=v if self.slow is None else .5*(self.slow+v)
        self.hist.append(self.slow)
        self.b=float(np.float32(min(self.hist))) if len(self.hist)==4 else 0.
        self.c=float(c)
    def step(self,i,old,base):
        base=float(np.float32(base))
        vals=[old,BASE_THRESHOLD+float(np.float32(.5*self.a+.5*base))-.8741828250885011,
              BASE_THRESHOLD+float(np.float32(np.float32(.75*self.b)+np.float32(.25*base)))-.8656499433517457,
              BASE_THRESHOLD+.25*self.c+.75*base-.8756545817852021]
        s=min(1.,max(vals))
        if s>=BASE_THRESHOLD and self.alarm<0:self.alarm=i
        return s

def load_native(paths):
    import torch,joblib
    from torch import nn
    torch.set_num_threads(1)
    nets=[]
    for path,tau in zip(paths[:2],[.8741828250885011,.8656499433517457]):
        z=joblib.load(path)
        assert z['config']['alarm']['tau']==tau and z['config']['classifier']=='baseline'
        model=z['model']['aug']
        model.n_jobs=1
        assert list(model.classes_)==list(range(5))
        nets.append(model)
    net=nn.Sequential(nn.Conv2d(15,24,3,padding=1),nn.BatchNorm2d(24),nn.ReLU(),
        nn.MaxPool2d(2),nn.Conv2d(24,32,3,padding=1),nn.BatchNorm2d(32),nn.ReLU(),
        nn.MaxPool2d(2),nn.Conv2d(32,48,3,padding=1),nn.BatchNorm2d(48),nn.ReLU(),
        nn.AvgPool2d(4),nn.Flatten(),nn.Dropout(.25),nn.Linear(192,5))
    net.load_state_dict(torch.load(paths[2],map_location='cpu',weights_only=True))
    return (*nets,net.eval())

class Detector(Base):
    def __init__(self,info,models,geometry,native,cumulative=False):
        super().__init__(info,models,geometry)
        self.f1,self.f2,self.net=native
        self.nb=NativeBank(self.pitch)
        self.tb=TextureBank(self.pitch)
        self.gate=Gate()
        self.extra=[]
        self.original=[]
        self.cumulative=bool(cumulative)
        self.cusum=CumulativeGate(BASE_THRESHOLD)
        self.cumulative_evidence=[]
        self.frozen_scores=[]
        self.texture_probs=[]
    def step(self,y,t,r):
        import torch
        old,q=super().step(y,t,r)
        self.original.append(old)
        if (y+1)%8==0:
            tr=np.asarray(self.t[-64:])
            rt=np.asarray(self.r[-64:])
            x=self.nb.update(tr,rt)[None]
            v=self.tb.update(tr,rt).astype('f4')/127.
            with torch.no_grad():
                texture=self.net(torch.from_numpy(v[None])).softmax(1)[0].cpu().numpy()
                c=float(texture[3])
            a=self.f1.predict_proba(x)[0,0]
            b=self.f2.predict_proba(x)[0,0]
            self.gate.update(a,b,c)
            self.extra.append([a,b,c])
            self.texture_probs.append(texture.copy())
            self.cusum.update(y,self.base[-8:],texture[0])
        s=self.gate.step(y,old,self.base[-1])
        self.frozen_scores.append(s)
        self.cumulative_evidence.append(self.cusum.score)
        if self.cumulative:s=max(s,self.cusum.score)
        self.scores[-1]=s
        if y==self.n-1:
            self.old_alarm=self.rescue.alarm
            self.rescue.alarm=first_alarm(self.gate.alarm,self.cusum.alarm) if self.cumulative else self.gate.alarm
            self.out['predicted_class']=int(1+np.argmax(q[1:])) if self.rescue.alarm>=0 else 0
        return s,q
    def finalize(self):
        out=super().finalize()
        out.update(original_alarm_score=np.array(self.original),original_alarm=self.old_alarm,
                   eight_line_evidence=np.array(self.extra))
        out.update(frozen_gate_alarm=np.array(self.gate.alarm),frozen_gate_score=np.asarray(self.frozen_scores),
                   cumulative_alarm=np.array(self.cusum.alarm),cumulative_score=np.asarray(self.cumulative_evidence),
                   cumulative_enabled=np.array(self.cumulative),texture_probability=np.asarray(self.texture_probs))
        out['independent_class']=np.array(int(np.argmax(out['final_probability'])),dtype='int64')
        return enrich_geometry(out)
