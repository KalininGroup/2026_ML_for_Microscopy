"""Additional strain confidence for CNN predictions with a local DIC check."""
from pathlib import Path
import cv2 as cv
import numpy as np
MODEL=Path(__file__).resolve().parents[1]/'data'/'checked_confidence.npz'

def evidence(f):
    def avg(a):
        return cv.blur(np.nan_to_num(a.astype('f')),(5,5))
    def log(a):
        return np.log(np.maximum(1e-6,np.nan_to_num(a)))
    delta=f['dic_delta']
    s=f['strain']
    diff=np.max(abs(f['dic_strain']-s),axis=2)
    spread=np.max(abs(s-cv.blur(np.nan_to_num(s),(3,3))),axis=2)
    rough=np.linalg.norm(f['uv']-cv.medianBlur(np.nan_to_num(f['uv']),3),axis=2)
    return np.stack([np.nan_to_num(f['strain_confidence']),avg(f['vector_confidence']),avg(f['blur']),
        log(1-avg(f['dic_score'])),log(avg(f['dic_change'])),log(avg(delta)),
        log(diff),log(avg(diff)),log(avg(spread)),log(avg(rough)),log(avg(f['max_shear'])),
        np.full_like(diff,float(f['dic_coarse']))],-1)

def allowed(f):
    support=f['valid']&np.isfinite(f['dic_score'])&(f['dic_score']>.82)&(f['dic_delta']<.45)
    support&=((f['flags']&3)==0)&~f['visual_sites']
    good=cv.erode(support.astype('u1'),np.ones((5,5),'u1'),borderValue=0,borderType=cv.BORDER_CONSTANT)>0
    return good&f['strain_valid']&(f['scan_state']!='suspect')&bool(f['total_ok'])

def score(f):
    x=evidence(f)
    with np.load(MODEL,allow_pickle=False) as d:
        h=np.maximum(0,(x-d['mean'])/d['std']@d['w']+d['b'])
        z=(h@d['v']+d['c'])[...,0]
        return np.interp(z,d['axis'],d['rate']).astype('f')

