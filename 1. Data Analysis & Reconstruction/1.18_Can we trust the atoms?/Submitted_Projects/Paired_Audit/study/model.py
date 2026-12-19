"""Frozen scoring functions for column review. Francisco Angulo de Lafuente, MIT."""
from __future__ import annotations
import hashlib
import json
import time
import warnings
from pathlib import Path
import numpy as np
from scipy.special import expit
from sklearn.exceptions import ConvergenceWarning
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler

from atoms_challenge.baseline import predict
from atoms_challenge.metrics import match_coordinates
from atoms_challenge.data import read_sample
from pixelflow import Reservoir, ReservoirConfig

ARMS=('confidence','stability','confidence_fit','patch','pixelflow')
LEARNED=ARMS[2:]
RADIUS=2.0
T=(0.25,0.5,0.75)
Y,X=np.mgrid[-4:5,-4:5]
D=np.maximum(abs(Y),abs(X)).reshape(-1)
RINGS=[np.flatnonzero(D==r) for r in range(5)]
RESERVOIRS=[Reservoir(ReservoirConfig(width=9,height=9,channels=1,steps=1,
    rule='life_like',rule_params={'threshold':t,'noise':0.0},
    input_encoding='tile',seed=118),backend='cpu') for t in T]
# Raw confidence (2), mean/std/three fractions for each r=0..4, and 12 evolved fractions.
WIDTH={'confidence_fit':2,'patch':27,'pixelflow':39}

def detector(image):
    return predict(image,sigma=0.,min_distance=4,threshold=.25)

def make_patches(raw):
    """Image is the normalized, unsmoothed detector image. Never read a sibling view."""
    img=np.clip(raw['processed'],0,1).astype(np.float32)
    padded=np.pad(img,4,mode='reflect')
    xy=np.rint(raw['xy']).astype(int)
    return padded[(xy[:,1,None]+4)+Y.reshape(-1),(xy[:,0,None]+4)+X.reshape(-1)]

def confidence_x(raw):
    return np.column_stack((raw['confidence'],np.full(len(raw['xy']),raw['image_confidence'])))

def patch_x(patches):
    a=[]
    for ring in RINGS:
        v=np.ascontiguousarray(patches[:,ring],dtype=np.float64)
        a.extend((v.mean(1),v.std(1)))
        a.extend((v>=t).mean(1) for t in T)
    return np.column_stack(a).astype('float64')

def pixel_x(patches):
    """Use actual frozen PixelFlow CPU code, never a stand-in convolution."""
    a=[]
    for res in RESERVOIRS:
        z=res.transform(patches)
        # One step depends on immediate neighbors only. Do not pool the wrapped edge.
        a.extend(z[:,r].mean(1) for r in RINGS[:4])
    return np.column_stack(a).astype('float64')

def design(raw):
    p=make_patches(raw)
    return np.column_stack((confidence_x(raw),patch_x(p),pixel_x(p)))

def target(xy,truth):
    pairs,dist=match_coordinates(xy,truth,RADIUS)
    y=np.zeros(len(xy),dtype=np.int8)
    y[pairs[:,0]]=1
    return y,pairs,dist

def fit(data,rows,out,check=lambda: None):
    if any(row['split']!='validation' for row in rows):
        raise ValueError('Only designated development groups can be used to fit.')
    from .partitions import split_ids
    expect=set(split_ids()['fit'])
    if {r['group_id'] for r in rows}!=expect or len(rows)!=12*len(expect):
        raise ValueError('Wrong fit cohort')
    chunks=[]; labels=[]; weights=[]
    start=time.perf_counter()
    for i,r in enumerate(rows):
        image,truth=read_sample(data,r)
        raw=detector(image)
        y,_,_=target(raw['xy'],truth)
        if len(y):
            chunks.append(design(raw))
            labels.append(y)
            weights.append(np.full(len(y),1/len(y)))
        check()
        if (i+1)%60==0:
            print('fit views',i+1,'elapsed',round(time.perf_counter()-start,1),flush=True)
    XX=np.vstack(chunks)
    yy=np.concatenate(labels)
    sw=np.concatenate(weights)
    sw/=sw.mean()
    assert XX.shape==(len(yy),39) and np.isfinite(XX).all() and set(yy)=={0,1}
    models={}
    for name in LEARNED:
        x=XX[:,:WIDTH[name]]
        sc=StandardScaler().fit(x,sample_weight=sw)
        lr=LogisticRegression(C=.05,solver='lbfgs',max_iter=1000,tol=1.e-8,random_state=118)
        with warnings.catch_warnings():
            warnings.simplefilter('error',ConvergenceWarning)
            lr.fit(sc.transform(x),yy,sample_weight=sw)
        models[name]=dict(mean=sc.mean_.tolist(),scale=sc.scale_.tolist(),
            coefficients=lr.coef_[0].tolist(),intercept=float(lr.intercept_[0]),
            iterations=int(lr.n_iter_[0]))
        assert np.allclose(lr.predict_proba(sc.transform(x))[:,1],readout(x,models[name]),atol=1.e-12,rtol=0.)
    payload=dict(groups=sorted(expect),views=len(rows),columns=len(yy),
                 matched=int(yy.sum()),unmatched=int((yy==0).sum()),models=models)
    Path(out).write_text(json.dumps(payload,indent=2,allow_nan=False)+'\n',encoding='utf-8')
    return payload

def readout(x,m):
    z=(x-np.asarray(m['mean']))/np.asarray(m['scale'])
    return expit(z@np.asarray(m['coefficients'])+m['intercept'])

def stability(image,image_id,xy):
    seed=int.from_bytes(hashlib.sha256(('118/stability/v1/'+image_id).encode()).digest()[:8],'big')
    rng=np.random.Generator(np.random.PCG64(seed))
    span=float(np.diff(np.percentile(image,[1,99]))[0])
    survival=np.zeros(len(xy),dtype=float)
    dice=[]
    for s in [.02]*4+[.04]*4:
        other=detector(image+rng.normal(0.,s*span,size=image.shape))['xy']
        pairs,_=match_coordinates(xy,other,RADIUS)
        survival[pairs[:,0]]+=1.
        denom=len(xy)+len(other)
        dice.append(2*len(pairs)/denom if denom else 1.)
    return survival/8.,float(np.mean(dice)) if len(xy) else 0.

def inference(image,image_id,models):
    """Label-free paths. Inference times include shared detection on every arm."""
    clock=time.perf_counter_ns
    t=clock()
    raw=detector(image)
    base=clock()-t
    pts={'confidence':raw['confidence']}
    scores={'confidence':raw['image_confidence']}
    times={'confidence':base}
    t=clock()
    pts['stability'],scores['stability']=stability(image,image_id,raw['xy'])
    times['stability']=base+(clock()-t)
    t=clock()
    x=confidence_x(raw)
    c=clock()-t
    def score(name,x,prior):
        start=clock()
        p=readout(x,models[name])
        pts[name]=p
        scores[name]=float(np.mean(p)) if len(p) else 0.
        times[name]=prior+(clock()-start)
    score('confidence_fit',x,base+c)
    t=clock()
    patches=make_patches(raw)
    x=np.column_stack((x,patch_x(patches)))
    q=clock()-t
    score('patch',x,base+c+q)
    t=clock()
    x=np.column_stack((x,pixel_x(patches)))
    z=clock()-t
    score('pixelflow',x,base+c+q+z)
    return raw['xy'],pts,scores,{k:v/1.e6 for k,v in times.items()}

