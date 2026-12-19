"""Strain-first fields, with a single reference image coordinate system."""
import numpy as np
from mechanics import mechanics,slope
from .refine import P,MARGIN
from .motion import Estimator
from .residual import Correction


def support(shape):
    y,x=np.mgrid[0:shape[0]:P,0:shape[1]:P]
    return (x>=MARGIN)&(y>=MARGIN)&(x<shape[1]-MARGIN)&(y<shape[0]-MARGIN)


def calculate(uv,mask,offset=(0,0)):
    """Physical supports only. No neural or photometric acceptance gates."""
    if uv.shape!=(*mask.shape,2):
        raise ValueError('Grid shape mismatch')
    valid=mask&np.isfinite(uv).all(-1)
    local=np.where(valid[...,None],uv,0).astype('f')
    e=mechanics(*slope(local,valid,P))
    return dict(uv=np.where(valid[...,None],local+np.asarray(offset,dtype='f'),np.nan),
                valid=valid,strain=e['strain'],strain_valid=e['strain_valid'],shear=e['max_shear'])


class StrainEstimator:
    """Input two registered uint8 grayscale frames. The optional target crop shift is in px."""
    def __init__(self,mode):
        self.base=Estimator(mode)
        self.correction=Correction() if mode=='B' else None

    def __call__(self,a,b,offset=(0,0)):
        if min(a.shape)<96 or a.shape!=b.shape:
            raise ValueError('Expected paired images at least 96 px wide and high')
        uv,diagnostics=self.base(a,b)
        if self.correction is not None:
            diagnostics['before']=uv
            uv=self.correction(a.astype('f')/255,b.astype('f')/255,uv)
        return dict(**calculate(uv,support(a.shape),offset),**diagnostics)
