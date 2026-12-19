"""Learned uncertainty and discontinuity features, on the displacement grid."""
import numpy as np
import cv2 as cv
from motion import WEIGHTS,Head


def quality_features(uv,seed,z,pitch):
    def norm(a):
        return np.sqrt(np.sum(a*a,axis=-1))
    # Texture/photometry, correction size, first and second differences,
    # and residuals at two physical neighbourhood scales.
    feats=[z, norm(uv-seed)[...,None], np.full((*uv.shape[:2],1),pitch/10,'f')]
    for stride in (1,max(2,round(16/pitch))):
        padded=np.pad(uv,((stride,stride),(stride,stride),(0,0)),mode='edge')
        dx,dy=[padded[stride:-stride,2*stride:]-padded[stride:-stride,:-2*stride],
               padded[2*stride:,stride:-stride]-padded[:-2*stride,stride:-stride]]
        avg=cv.blur(uv,(2*stride+1,2*stride+1))
        corr=z[...,8].copy()
        low=cv.erode(corr,np.ones((2*stride+1,2*stride+1),'u1'))
        feats.extend([dx,dy,np.stack([norm(dx),norm(dy),norm(avg-uv),
                      low,cv.blur(corr,(2*stride+1,2*stride+1))],axis=2)])
    return np.concatenate(feats,-1).clip(-8,8)


class Quality:
    def __init__(self,mode):
        self.head=Head('quality_'+mode)
        with np.load(WEIGHTS/('cal_'+mode+'.npz')) as file:
            self.knots=[(file[f'x{i}'],file[f'y{i}']) for i in range(4)]

    def predict(self,uv,seed,z,pitch):
        scores=self.head(quality_features(uv,seed,z,pitch))
        vals=[np.interp(scores[...,i],x,y).astype('f') for i,(x,y) in enumerate(self.knots)]
        return (*vals,scores[...,4:6])
