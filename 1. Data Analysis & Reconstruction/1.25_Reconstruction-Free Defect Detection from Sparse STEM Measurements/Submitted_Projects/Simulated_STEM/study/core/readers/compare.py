#!/usr/bin/env python3
"""Compare measured-only and completed-image physical scores on prescribed masks."""
import os, sys, time
from pathlib import Path
for key in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS','NUMEXPR_NUM_THREADS',
            'VECLIB_MAXIMUM_THREADS','BLIS_NUM_THREADS','NUMBA_NUM_THREADS'):
    os.environ[key]='1'
ROOT=Path(__file__).resolve().parent
sys.path[:0]=[str(ROOT),str(ROOT/'kernels')]
import numpy as np
from scipy.optimize import linear_sum_assignment
from scipy.spatial.distance import cdist
import illustration, readings, readout
from readout import lattice,scan,reference

# Reproduce the fixed periodic masks from the local EMSeek replay.
SPECS={'10':(3,[0,10,20,30]),'15':(4,[0,6,13,20,26,33]),
       '17.5':(3,[0,5,12,17,22,29,34]),'20':(2,list(range(0,40,5))),
       '25':(7,list(range(0,40,4)))}
LIMIT=150
CUTOFF=4.25  # Fixed illustration, no post-selection or laboratory calibration.
def prescribed(percent,field_id):
    if type(field_id)!=int or not 0<=field_id<2**32:raise ValueError('Use an unsigned 32-bit field identifier')
    slope,offsets=SPECS[percent]
    n=len(offsets)
    rng=np.random.default_rng([24081507,field_id,0,n])
    y,x=np.ogrid[:1024,:1024]
    phases=rng.integers(0,40,size=8,dtype=np.int32)
    lookup=np.zeros(40,bool)
    lookup[offsets]=True
    mask=lookup[(x+slope*y+phases[y//128])%40]
    count=round(mask.size*n/40)
    gap=int(mask.sum())-count
    if gap:
        idx=rng.choice(np.flatnonzero(mask if gap>0 else ~mask),abs(gap),replace=False)
        mask.flat[idx]=gap<0
    assert mask.sum()==count
    return mask

def field(path):
    if path.is_symlink() or not path.is_file():raise ValueError('Use a regular image file')
    if path.suffix.lower()=='.png':
        from PIL import Image
        with Image.open(path) as im:
            if im.format!='PNG' or im.size!=(1024,1024) or im.mode!='L':
                raise ValueError('Expected a 1024 by 1024 grayscale (L) PNG')
            return np.asarray(im,dtype='<f4')
    z=readout.read(path)
    if not np.isfinite(z).all():
        raise ValueError('Full fields must be finite. For sparse data use packet.')
    return z

def packet(path,m):
    if path.is_symlink() or not path.is_file():raise ValueError('Use a regular packet file')
    if path.suffix.lower()=='.csv':
        return readings.load_csv(path,int(m.sum()),m)[0]
    z=readout.read(path)
    if not np.array_equal(np.isfinite(z),m):
        raise ValueError('Sparse packet support differs from prescribed mask or field ID')
    return z

def labels(path):
    """Optional one-class YOLO box centers, evaluation only."""
    if path is None:return None
    rows=[]
    for i,line in enumerate(readings.bounded(path,500000).splitlines(),1):
        if not line.strip():continue
        a=line.split()
        if len(a)!=5 or a[0]!='0':
            raise ValueError(f'Expected single-class YOLO row with class 0 at line {i}')
        x,y,w,h=map(float,a[1:])
        if not (0<=x<1 and 0<=y<1 and 0<w<=1 and 0<h<=1):
            raise ValueError(f'Invalid normalized box at line {i}')
        rows.append([x*1024,y*1024])
    if len(rows)>5000:raise ValueError('Too many boxes')
    return np.asarray(rows,dtype=float).reshape(-1,2)

def metrics(calls,truth):
    if truth is None:return None
    xy=np.array([[c['x_px'],c['y_px']] for c in calls]).reshape(-1,2)
    dist=cdist(xy,truth)
    a,b=linear_sum_assignment(np.where(dist<=3,dist,3*(len(calls)+1)))
    good=dist[a,b]<=3
    errors=dist[a[good],b[good]]
    hits=len(errors)
    for c in calls:c['match']=False
    for i in a[good]:calls[i]['match']=True
    return dict(truth=len(truth),hits=hits,false_calls=len(calls)-hits,misses=len(truth)-hits,
        precision=hits/len(calls) if calls else None,recall=hits/len(truth) if len(truth) else None,
        mean_error_px=float(errors.mean()) if hits else None)

def infer(z,m,complete,include_ranking=False):
    """This routine receives only a sparse packet, never a full raster or labels."""
    if z.shape!=m.shape or not np.isfinite(z[m]).all() or not np.isnan(z[~m]).all():
        raise ValueError('Malformed observation packet')
    tic=time.perf_counter()
    g=lattice.register(z,m)
    if not g['ok'] or not len(g['xy']):raise ValueError(g['reason'] or 'Registration failed')
    if complete:
        v=reference.reconstruct(z,m,g)
        if not np.isfinite(v).all() or z[m].tobytes()!=v[m].tobytes():
            raise ArithmeticError('Completion changed measured values')
        use=np.ones_like(m)
    else:
        v,use=z,m
    scores=lattice.score(v,use,scan.with_values(g,use,v))
    if not np.isfinite(scores).all():raise ArithmeticError('Invalid physical score')
    ranked=np.argsort(-scores,kind='stable')[:LIMIT]
    calls=[dict(site=int(i),x_px=float(g['xy'][i,0]),y_px=float(g['xy'][i,1]),score=float(scores[i]))
           for i in ranked if scores[i]>CUTOFF]
    report=dict(elapsed_ms=(time.perf_counter()-tic)*1000,reported=len(calls),calls=calls)
    if include_ranking:
        report['ranked']=np.column_stack((g['xy'][ranked],scores[ranked]))
    return g['xy'],report

