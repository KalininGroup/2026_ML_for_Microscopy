"""Per-image features and training-only offset fits. No volume-wide normalization."""
from pathlib import Path
import numpy as np

import os,json,csv

HERE=Path(__file__).resolve().parent
WORK=HERE.parent/'data'
DATA=UP=WORK
FOLDS=json.loads((UP/'configs/folds_cv5.json').read_text())['folds']
VOLS=sorted(v for f in FOLDS for v in f['val'])
with (DATA/'volumes.csv').open(encoding='utf-8-sig') as f:
    DATES={r['volume_id']:r['acquired_date'] for r in csv.DictReader(f)}
DATESPLIT=[dict(fold=i+5,train=[v for v in VOLS if DATES[v]!=d],
                val=[v for v in VOLS if DATES[v]==d]) for i,d in enumerate(sorted(set(DATES.values())))]



def optics(im):
    import cv2
    x=im.astype(np.float32)
    rows=[]
    for i in range(4):
        dx=cv2.Sobel(x,cv2.CV_32F,1,0,ksize=3)
        dy=cv2.Sobel(x,cv2.CV_32F,0,1,ksize=3)
        xx,yy,xy=[cv2.mean(a)[0] for a in (dx*dx,dy*dy,dx*dy)]
        rows.extend(np.log(np.maximum(1e-6,[xx,yy,.5*(xx+yy)+xy,.5*(xx+yy)-xy])))
        if i<3:x=cv2.pyrDown(x)
    return np.array(rows)

def one(im):
    from sem_fastgym.features import fft_polar_features,DEFAULT_POLAR_CONFIG
    a=np.asarray(im).squeeze()
    ft=np.array(fft_polar_features(a,polar=DEFAULT_POLAR_CONFIG),dtype=np.float32)
    return combine(optics(a),ft)

def combine(x,ft):
    scale=np.logaddexp(x[...,0::4],x[...,1::4])
    return np.concatenate([scale.mean(-1,keepdims=True),x,np.log(np.maximum(1e-12,ft.astype(float)))],axis=-1)

def read(v):
    with np.load(WORK/'signals'/(v+'.npz')) as f:
        return f['values']

def scalar_frame(a):
    # Log trace of the gradient structure tensor at each scale, plus two scalar features.
    return np.concatenate([a[...,:1],np.logaddexp(a[...,1:17:4],a[...,2:17:4]),a[...,-2:]],axis=-1)

def predict(model,x):
    z=np.clip((x-model['mu'])/model['sd'],-6,6)
    for k in range(3):
        z=z@model['W%d'%k]+model['b%d'%k]
        if k<2:z=np.tanh(z)
    return z
