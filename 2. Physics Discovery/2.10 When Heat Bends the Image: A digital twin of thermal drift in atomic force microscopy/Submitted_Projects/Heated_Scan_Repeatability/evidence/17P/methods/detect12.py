"""Online scores computed from the available observation prefix only. Larger numbers mean check the reference."""
import numpy as np
from time import perf_counter
import posterior,process,onset6,reorder12,bayes12,slip10,readout6,innovate,hybrid
from prefix_guard import require_prefix
from design12 import route
import fusion13
import half14,published14,position14
P=13
HALF_COUNT={}
BASIC=('slope','change','secant','thermal','unmodeled','weak_tilt','bayes','innovation','plane','fold_energy')
BASIC=(*BASIC,*fusion13.SCORES,*position14.SCORES,'degenhardt_half','degenhardt_bayes')
ALL=(*BASIC,*innovate.SCORES,*published14.SCORES)
def priors(path,ann,sensors,cal):
    seq=[]
    for v in path.visits():
        start=max(v.release,96)
        allowed=np.asarray(sensors[:start]).copy()
        forecast=posterior.state(process.measured(np.pad(allowed,((0,268-len(allowed)),(0,0)),mode='edge')),ann,'learned',cal)
        seq.append(onset6.condition(forecast,allowed,ann,cal,mode='thermal'))
    return seq
def score(path,kind,survey,obs,bundles,keep=False):
    v=path.visits();q=len(v)-1
    assert len(obs)==len(bundles)==len(v)
    samples=tuple(int(z.samples) for z in v)
    surveyed=perf_counter();p,_=readout6.read(None,survey)
    centers=[];pt=[];noise=[];rates=[];halves=[];projections=[];bad=False;worst=perf_counter()-surveyed
    result=np.full((q,len(BASIC)),-1.e8)
    X=np.zeros((q+1,P));R=np.zeros(q+1)
    for a,w in enumerate(v):
        t0=perf_counter();ids=route(w,a,kind)
        tick=max(96,w.release);now=np.array([tick],int)
        xi,ri=reorder12.read(w,obs[a],p,ids) if p is not None else(None,None)
        if xi is None or ri is None:bad=True;break
        noise.append(fusion13.read(w,obs[a],ids,p+xi))
        detail={};hr=half14.read(w,obs[a],ids,p+xi,ri,report=detail)
        halves.append(hr)
        HALF_COUNT[detail.get('method','unknown')]=HALF_COUNT.get(detail.get('method','unknown'),0)+1
        centers.append(w.center);pt.append(xi);rates.append(ri)
        local=bundles[a];mu,F,_,_=local
        r=ri.value;u=ri.ticks;coef=ri.weights
        pred=coef@mu[u,2]
        s=np.sqrt(ri.variance+np.sum((coef@F[u,2])**2))
        grad=ri.gradient.value if ri.gradient is not None else 0.
        tx=ri.transverse.value if ri.transverse is not None else 0.
        # Time, temperature, measured positions and spatial contrasts, never labels.
        cz=np.interp(w.center,np.arange(len(mu)),mu[:,2])
        signed=float(r-pred-ri.plane[3,0]*grad)
        X[a]=[*xi,grad,tx,pred,mu[tick,2],mu[tick,0],mu[tick,1],w.center,ri.plane[3,0],cz,signed]
        R[a]=r
        require_prefix(v,list(v[:a+1]),now,centers,list(range(a+1)),rates)
        if a==0:
            worst=max(worst,perf_counter()-t0);continue
        values=R[:a+1]
        secant=(pt[-1][2]-pt[-2][2])/(centers[-1]-centers[-2])
        stats={}
        slip10.update(local,centers,pt,now,list(range(a+1)),rates,method='full',report=stats)
        oldbf=stats['log_bayes_factor']
        bay=bayes12.score(local,centers,pt,now,list(range(a+1)),rates,mode='onset',visit_samples=samples,visit_holds=tuple(getattr(z,'hiatus',0) for z in v))
        innovation=bayes12.score(local,centers,pt,now,list(range(a+1)),rates,mode='innovation',visit_samples=samples)
        plane=abs((r-pred)/max(s,1e-10))
        if kind not in ('forward','alternating','balanced'):
            _,proj=reorder12.read_projected(w,obs[a],p,ids)
            if proj is not None:
                z=proj.weights
                rate=proj.value-z@mu[proj.ticks,2]
                X[a,12]=rate
                plane=abs(rate)/np.sqrt(proj.variance+np.sum((z@F[proj.ticks,2])**2))
        projections.append(plane)
        details=fusion13.scores(local,centers,pt,now,list(range(a+1)),rates,noise,visit_samples=samples)
        joint=position14.scores(local,centers,pt,now,list(range(a+1)),rates,noise,visit_samples=samples)
        h0=half14.standardized(local,hr,now)
        h1=bayes12.score(local,centers,pt,now,list(range(a+1)),halves,mode='onset',visit_samples=samples,visit_holds=tuple(getattr(t,'hiatus',0)for t in v))
        result[a-1]=[abs(r),abs(r-values[-2]),abs(r-secant),abs(r-pred)/s,
                      abs(r-pred-ri.plane[3,0]*grad),oldbf,bay,innovation,plane,np.sum(np.square(projections)),*[details[k]for k in fusion13.SCORES],*[joint[k]for k in position14.SCORES],h0,h1]
        worst=max(worst,perf_counter()-t0)
    assert np.isfinite(result).all()and np.isfinite(X).all()and np.isfinite(R).all()
    return result,X,R,bad,worst
def prior_fill(features,rates,valid,train,learned=None):
    n,l,v,k=features.shape;models=[];out=np.zeros((n,l,v-1,len(innovate.SCORES)))
    for t in range(2,v+1):
        take=valid[:train,0];assert take.sum()>=.95*train
        f=features[:train,0,:t][take];r=rates[:train,0,:t][take]
        model=innovate.fit(f,r)if learned is None else learned[t-2];models.append(model)
        probs=innovate.predict(model,features[:,:,:t].reshape(n*l,t,k),rates[:,:,:t].reshape(n*l,t))
        out[:,:,t-2]=np.stack([probs[k]for k in innovate.SCORES],axis=-1).reshape(n,l,-1)
    return out,models

def fill(features,rates,valid,train,learned=None):
    i,im=prior_fill(features[...,:11],rates,valid,train,learned)
    u,um=published14.fill(features,rates,valid,train,learned)
    return np.concatenate([i,u],axis=-1),[{**a,**b}for a,b in zip(im,um)]
