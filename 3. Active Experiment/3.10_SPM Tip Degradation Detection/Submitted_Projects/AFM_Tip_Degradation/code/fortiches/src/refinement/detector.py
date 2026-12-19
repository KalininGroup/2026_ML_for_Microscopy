from ..strict import Detector as Base
from ..variant import TAU
from evaluation.baseline import level_image
from .geometry import correct
from .direction import directed as gated
import numpy as np

class Detector(Base):
    def __init__(self,info):
        super().__init__(info)
        self.trigger=None
        self.correction=None

    def step(self,y,a,b):
        p,c=super().step(y,a,b)
        if self.trigger is None and p>=TAU:self.trigger=y
        self.last_probs=c.copy()
        return p,c

    def finalize(self):
        result=super().finalize()
        if self.trigger is not None and 1+np.argmax(self.last_probs[1:])==3:
            net=self.network
            level=level_image(net.trace,net.retrace).astype('f')
            self.correction=gated(level,self.trigger,net.pitch)
            result['surface']=correct(result['surface'],self.trigger,self.correction)
        return result
