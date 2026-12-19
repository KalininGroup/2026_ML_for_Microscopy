"""Run from Live DIC with the development environment. No training or application changes."""
import csv, json, itertools, sys, platform, os
from pathlib import Path
from time import perf_counter as now
from types import SimpleNamespace
import numpy as np
import cv2 as cv
import torch
from pipeline import cpu
from motion import coords
from mechanics import mechanics,slope
from semlive.analysis import register,crop
from semlive.tiles import prepare,predict
from s1.model import S1
from strain_maps.refine import refine
from semlive.stream import read
import hashlib

dest=Path(os.environ.get('SEM_DIC_BENCH_DIR','review/fast_s1/three'))
methods=('CNN','Hybrid','Affine')
orders=list(itertools.permutations(methods))
cpu(4)
np.random.default_rng(20261217).shuffle(orders)

def run(a,b,mask,xy,support,model,tracker,method,coarse=False,radius=10):
    t0=now()
    h,w=a.shape
    shift,_,_,prior=register(a,b,(0,0),96,mask)
    current,_=crop(b,*shift,w,h)
    off=np.float32(shift)
    t1=now()
    if method in ('CNN','Hybrid'):
        q,_=predict(model,a,current,tracker,shift,prior)
        uv=q['uv']
        valid=support&q['valid']
        end=xy+uv
        valid&=((end>=26)&(end<np.float32([w,h])-26)&(end-off>=26)&(end-off<np.float32([w,h])-26)).all(-1)
        seed=np.where(valid[...,None],uv-off,0).astype('f')
    else:
        seed=np.zeros_like(xy) if prior is None else prior.astype('f')
        if method=='LK_Affine':
            from motion import lk_seed,resize_grid,normalize
            coarse_prior=resize_grid(prior,10,a.shape,16) if prior is not None else None
            seed=resize_grid(lk_seed(normalize(a),normalize(current),coarse_prior),16,a.shape,10)
        valid=support.copy()
    t2=now()
    it=score=change=None
    if method!='CNN':
        if coarse:
            a,current=[cv.GaussianBlur(x.astype('f'),(0,0),1.6) for x in (a,current)]
            # Matched two-pass coarse recipe including repeatability fit.
            alt=refine(a,current,cv.medianBlur(seed,3),steps=8,stride=3,threads=4,radius=36)[0]
            seed=cv.medianBlur(seed,5)
        uv,score,it,change=refine(a,current,seed,steps=10 if coarse else 8,
              stride=2 if coarse else 1,threads=4,radius=36 if coarse else 20,tol=.003,order=3)
        if coarse:
            disparity=np.linalg.norm(uv-alt,axis=-1)
        uv+=off
        valid&=np.isfinite(score)&np.isfinite(change)&np.isfinite(uv).all(-1)
        end=xy+uv
        valid&=((end>=26)&(end<np.float32([w,h])-26)&(end-off>=26)&(end-off<np.float32([w,h])-26)).all(-1)
    t3=now()
    uv=np.where(valid[...,None],uv,np.nan)
    f=mechanics(*slope(np.nan_to_num(uv),valid,10,radius,'circle'))
    t4=now()
    stats=dict(ms=1000*(t4-t0),registration_ms=1000*(t1-t0),seed_ms=1000*(t2-t1),
       affine_ms=1000*(t3-t2),strain_ms=1000*(t4-t3),dx=shift[0],dy=shift[1],
       spatial=int(prior is not None),iterations=float(it[valid].mean()) if it is not None else '',
       corr90=float((score[valid]>=.9).mean()) if it is not None else '')
    return dict(uv=uv,valid=valid,**f),stats

def cases():
    directory=Path(os.environ.get("AI_DIC_DIR","AI_DIC"))
    for k,names in [('bmp_0',('Referenz 2500 oben.bmp','Test 78k oben2500.bmp')),
                    ('tiff_0',('Referenz oben.tif','Test 1634N oben.tif'))]:
        paths=[directory/n for n in names]
        if not any(p.exists() for p in paths):
            print('Skipping',k,'(optional original image pair absent)',flush=True)
            continue
        a,b=map(read,paths)
        with np.load(Path('data/comparison')/(k+'.npz'),allow_pickle=False) as z:
            for field,im in [('reference',a),('current',b)]:
                if hashlib.sha256(im.tobytes()).hexdigest()!=z[field].item():
                    raise ValueError('Unexpected pixels for '+k+' '+field)
            m=z['mask']
            truth={key:z[key] for key in ('uv','valid','strain') if key in z}
        yield k,a,b,m,truth,False,6
        if k=='bmp_0':
            yield 'bmp_coarse',a,b,m,truth,True,6
    src=read(Path('data/inconel/Inconel_SIM_000.tif'))
    assert src.shape==(1536,2048)
    for size in ['roi','full']:
        a=src[460:972,700:1212].copy() if size=='roi' else src
        h,w=a.shape
        xy=coords(a.shape)
        x,y=xy.transpose(2,0,1)
        for i,(dx,dy,stretch,jump,sigma,noise) in enumerate([
            (.4,-.23,0,0,0,0),(7.32,-5.7,.002,0,0,2),
            (5.4,-3.15,.004,1.2,.6,3),(12.47,6.08,.007,0,0,2),
            (4.38,-2.14,.002,3,0,2),(7.47,-5.3,.01,2,.4,3)]):
            # Invert vertical contraction first, then horizontal stretch and a smooth slip band.
            def band(v):return jump*np.tanh((v-.52*h)/24)
            by=(y-dy-h/2)/(1-.32*stretch)+h/2
            bx=(x-dx-w/2-band(by))/(1+stretch)+w/2
            uv=np.stack([dx+stretch*(x-w/2)+band(y),dy-.32*stretch*(y-h/2)],-1)[::10,::10].copy()
            b=cv.remap(a,bx,by,cv.INTER_CUBIC,borderMode=cv.BORDER_REFLECT_101)
            if sigma:b=cv.GaussianBlur(b,(0,0),sigma)
            b=np.clip(np.rint(b+np.random.default_rng(i+941).normal(0,noise,b.shape)),0,255).astype('u1')
            yield size+'_'+str(i),a,b,np.ones_like(a,bool),dict(uv=uv,valid=np.ones(uv.shape[:2],bool)),False,1

def benchmark(control=False,part='all'):
    model=SimpleNamespace(estimator=S1(),quality=lambda *args:dict(dummy=np.zeros(args[2]['valid'].shape,'u1')))
    print('warmup',flush=True)
    a=read(Path('data/inconel/Inconel_SIM_000.tif'))
    a=a[:512,:512].copy()
    tr=prepare(model.estimator,a)
    for k in (False,True):
        run(a,a,np.ones_like(a,bool),coords(a.shape,10),np.ones_like(a[::10,::10],bool),model,tr,'Hybrid',k)
    last=None
    filename='control' if control else 'runs'
    if part!='all': filename+='_'+part
    dest.mkdir(exist_ok=True,parents=True)
    with (dest/(filename+'.csv')).open('w',newline='') as fp:
        writer=None
        for key,a,b,mask,truth,coarse,reps in cases():
            if part!='all' and not key.startswith(part):continue
            if control:reps=min(reps,3)
            h,w=a.shape
            xy=coords(a.shape,10)
            valid=cv.erode(mask.astype('u1'),np.ones((53,53),'u1'))[::10,::10].astype(bool)
            valid&=((xy>=26)&(xy<np.float32([w,h])-26)).all(-1)
            t=now()
            tracker=prepare(model.estimator,a)
            prep=(now()-t)*1000
            goals=truth['valid']&valid
            if 'strain' in truth and key.startswith('bmp'):
                target=truth['strain']
            else:
                target=mechanics(*slope(np.nan_to_num(truth['uv']),truth['valid'],10,10,'circle'))['strain']
            gauges=mechanics(*slope(xy,goals,10,10,'circle'))['strain_valid']&np.isfinite(target).all(-1)
            # One untimed pass through each method per real configuration.
            for j in range(-1 if reps>1 else 0,reps):
                idx=j if reps>1 else int(key[-1])
                order=('LK_Affine',) if control else orders[idx]
                results={}
                for method in order:
                    results[method]=run(a,b,mask,xy,valid,model,tracker,method,coarse)
                if j<0:continue
                shared=goals&np.logical_and.reduce([f['valid'] for f,_ in results.values()])
                common=gauges&np.logical_and.reduce([f['strain_valid'] for f,_ in results.values()])
                assert shared.any() and common.any()
                for pos,(method,(f,stats)) in enumerate(results.items()):
                    e=np.linalg.norm((f['uv']-truth['uv'])[shared],axis=1)
                    d=(f['strain']-target)[common]
                    row=dict(case=key,width=w,height=h,rep=j,position=pos,method=method,
                             prep_ms=prep if method in ('CNN','Hybrid') else 0,**stats,sites=int(goals.sum()),
                             vectors=int((goals&f['valid']).sum()),shared=int(shared.sum()),gauges=int(gauges.sum()),
                             strain_n=int((gauges&f['strain_valid']).sum()),common=int(common.sum()),
                             epe=float(e.mean()),p95=float(np.percentile(e,95)),rmse=float(np.sqrt((d*d).mean())),
                             rmse_x=float(np.sqrt((d[:,0]**2).mean())),rmse_y=float(np.sqrt((d[:,1]**2).mean())),
                             rmse_xy=float(np.sqrt((d[:,2]**2).mean())),pass1=int((np.max(abs(d),axis=1)<=.001).sum()))
                    if writer is None:
                        writer=csv.DictWriter(fp,fieldnames=row.keys())
                        writer.writeheader()
                    writer.writerow(row)
                fp.flush()
                print(key,j,' '.join('%s %.0f'%(method,v[1]['ms']) for method,v in results.items()),flush=True)
if __name__=='__main__':
    import argparse
    parser=argparse.ArgumentParser()
    parser.add_argument('--control',action='store_true',help='Additional classical LK-initialized affine sensitivity check')
    parser.add_argument('--part',default='all')
    o=parser.parse_args()
    benchmark(o.control,o.part)
