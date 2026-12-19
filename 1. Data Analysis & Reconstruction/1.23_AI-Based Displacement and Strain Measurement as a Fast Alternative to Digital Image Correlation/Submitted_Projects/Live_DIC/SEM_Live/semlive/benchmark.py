"""Known motion and independent geometry checks. No fitting and no private images."""
from time import perf_counter
import numpy as np
import cv2 as cv
from motion import ROOT,coords
from pipeline import cpu
from m6.dataset import write
from strain_maps.fields import calculate,support
from .analysis import Monitor,Uncertain
from .demo import frames

OUT=ROOT/'review'/'finish'


def evaluate(model,key,b,truth):
    t=perf_counter()
    row=dict(case=key,state='',ms='',mode='',depth='',anchor='',scan='',blur='',confidence='',coverage=0,loss_fraction='',screened_rmse='',screened_n=0,
             event='',vectors=0,gauges=0,epe='',p95='',rmse='',direct_delta='',promoted=False)
    try:
        d,f,_=model.analyze(b,key)
    except Uncertain as exc:
        model.anchor=None
        model.events.gap()
        row.update(state=str(exc),ms=1000*(perf_counter()-t))
        return row,None
    row.update(state=d['state'],ms=1000*(perf_counter()-t),mode=d['tracking'],depth=d['depth'],
               anchor=d['anchor'],scan=d['scan'],blur=d['blur'],confidence=d['vector_conf'],
               coverage=d['usable'],event=d['event'],direct_delta=d['direct_delta'],promoted=d['promoted'])
    row['loss_fraction']=d['loss']
    if truth is not None:
        gt=calculate(truth,support(b.shape))
        v=f['valid']&gt['valid']
        g=f['strain_valid']&gt['strain_valid']
        trusted=g&f['reliable']
        if trusted.any():
            row.update(screened_n=int(trusted.sum()),screened_rmse=np.sqrt(((f['strain']-gt['strain'])[trusted]**2).mean()))
        err=np.linalg.norm((f['uv']-gt['uv'])[v],axis=1)
        row.update(vectors=int(v.sum()),gauges=int(g.sum()),epe=err.mean(),p95=np.percentile(err,95),
                   rmse=np.sqrt(((f['strain']-gt['strain'])[g]**2).mean()) if g.any() else '')
    return row,f


def warp(a,p):
    return cv.remap(a,p.astype('f'),None,cv.INTER_CUBIC,borderMode=cv.BORDER_REFLECT_101)


def large():
    a=next(frames())[1]
    xy=coords(a.shape)
    models={k:Monitor(a,incremental=k=='incremental',scan='flag') for k in ('direct','incremental')}
    rows=[]
    for i in range(1,17):
        stretch=np.float32([1+i*.012,1-i*.0036])
        offset=np.float32([i*1.6,-i*.7])
        b=warp(a,(xy-255.5-offset)/stretch+255.5)
        truth=((xy-255.5)*(stretch-1)+offset)[::10,::10]
        results={}
        for name,model in models.items():
            row,f=evaluate(model,str(i),b,truth)
            rows.append(dict(step=i,method=name,stretch=stretch[0],**row))
            results[name]=f
        if all(z is not None for z in results.values()):
            v=np.logical_and.reduce([z['valid'] for z in results.values()])
            g=np.logical_and.reduce([z['strain_valid'] for z in results.values()])
            gt=calculate(truth,support(a.shape))
            for row in rows[-2:]:
                f=results[row['method']]
                row.update(shared=int(v.sum()),shared_epe=np.linalg.norm((f['uv']-truth)[v],axis=1).mean(),
                           shared_rmse=np.sqrt(((f['strain']-gt['strain'])[g]**2).mean()) if g.any() else '')
        else:
            for row in rows[-2:]:
                row.update(shared=0,shared_epe='',shared_rmse='')
        print(i,[(z['state'],z['depth'],z['epe']) for z in rows[-2:]],flush=True)
    write(OUT/'large.csv',rows)


def conditions():
    from s1.scenes import texture,C,TEXTURES
    from q2.scenes import lines
    rows=[]
    for k,t in enumerate((*TEXTURES,'lines')):
        rng=np.random.default_rng(815230+k)
        ref=(lines(rng) if t=='lines' else texture(rng,t))[C]
        a=np.rint(255*ref).astype('u1')
        p=coords(a.shape)
        shift=np.float32([7.4,-5.25])
        u=p-shift
        b=warp(a,u)
        static=np.broadcast_to(shift,p.shape)[::10,::10]
        row=rng.normal(0,.67,len(a))
        jitter=u.copy()
        jitter[...,0]-=row[:,None]
        scan=warp(a,jitter)
        slip=u.copy()
        slip[...,0]-=1.4*np.tanh((u[...,1]-120)/10)
        # Neck with a monotonic axial map inverted iteratively.
        inv=u.copy()
        for _ in range(9):
            inv[...,0]=u[...,0]-3*np.tanh((inv[...,0]-120)/27)
        def local(dim,m,w):
            gt=np.broadcast_to(shift,p.shape).copy()
            gt[...,0]+=m*np.tanh((p[...,dim]-120)/w)
            return gt[::10,::10]
        damaged=b.copy()
        damaged[80:160,80:160]=135
        noisy=(b*.75+21+rng.normal(0,8,b.shape)).clip(0,255).astype('u1')
        tests=[('translation',b,static),('noise_light',noisy,static),('mild_blur',cv.GaussianBlur(b,(0,0),1.2),static),
               ('defocus',cv.GaussianBlur(b,(0,0),4),static),('recovered',b,static),('loss',damaged,static),
               ('slip',warp(a,slip),local(1,1.4,10)),('neck',warp(a,inv),local(0,3,27)),('row_jitter',scan,static)]
        for mode in ('off','flag','correct'):
            model=Monitor(a,scan=mode)
            for name,img,gt in tests:
                if mode=='off' and name!='row_jitter':
                    continue
                r,f=evaluate(model,name,img,gt)
                rows.append(dict(texture=t,setting=mode,**r))
    write(OUT/'conditions.csv',rows)


if __name__=='__main__':
    cpu(4)
    OUT.mkdir(exist_ok=True,parents=True)
    large()
    conditions()
