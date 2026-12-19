from .detector import Detector as Base
from evaluation.baseline import level_image
from .model import estimate,disk
import numpy as np

def refine(out,z,t,p):
    eff,plateau,_,confidence=estimate(z,t,p)
    start=max(103,t-3)
    r=out['tip_radius_per_line'].copy()
    r[start:]=.5*(r[start:]+eff)
    surface=out['surface'].copy()
    if confidence>=.6:
        surface[start:]=np.minimum(surface[start:],disk(z[start:],plateau/p)+.35)
    return dict(out,surface=surface,tip_radius_per_line=r)

class Detector(Base):
    def finalize(self):
        result=super().finalize()
        if self.trigger is None or 1+np.argmax(self.last_probs[1:])!=2:return result
        net=self.network
        return refine(result,level_image(net.trace,net.retrace).astype('f'),self.trigger,net.pitch)
