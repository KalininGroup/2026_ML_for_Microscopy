"""Evaluación: la única capa que necesita verdad real; no importa entrenar."""
import numpy as np
import pandas as pd

def decode(p, method='median'):
    p=np.asarray(p,dtype=np.float64)
    if not np.isfinite(p).all() or (p<0).any() or not np.allclose(p.sum(1),1,atol=1e-5):raise ValueError('Probabilidades inválidas')
    return (p.cumsum(1)>=.5).argmax(1)+1 if method=='median' else p.argmax(1)+1

def score(y,p,method='median'):
    y=np.asarray(y,dtype=int);pred=decode(p,method);err=pred-y
    if len(y)!=len(pred) or (y<1).any() or (y>6).any():raise ValueError('Verdad/posiciones inválidas')
    conf=p[np.arange(len(p)),pred-1];correct=err==0;bins=np.minimum((conf*10).astype(int),9)
    ece=sum((bins==i).mean()*abs(correct[bins==i].mean()-conf[bins==i].mean()) for i in range(10) if (bins==i).any())
    cm=np.zeros((6,6),np.int64);np.add.at(cm,(y-1,pred-1),1)
    recalls=[float(np.mean(pred[y==k]==k)) if (y==k).any() else None for k in range(1,7)]
    return dict(positions=len(y),accuracy=float(correct.mean()),mae=float(abs(err).mean()),bias=float(err.mean()),within_one=float((abs(err)<=1).mean()),ece=float(ece),nll=float(-np.log(np.maximum(p[np.arange(len(y)),y-1],1e-30)).mean()),recall=recalls,confusion=cm.tolist(),accuracy_mode=float((decode(p,'mode')==y).mean()))

def paired_bootstrap(movies,replicates=3000,seed=20261217):
    """movies: (id, keys, y, baseline_p, candidate_p); whole paired tracks."""
    rng=np.random.default_rng(seed);rows=[];draws=[];points=[]
    for mid,keys,y,a,b in movies:
        ea=decode(a)-y;eb=decode(b)-y
        d=pd.DataFrame(dict(track_id=keys.track_id,n=1,gain=(eb==0).astype(int)-(ea==0).astype(int),mae=abs(eb)-abs(ea)))
        t=d.groupby('track_id')[['n','gain','mae']].sum().to_numpy()
        v=np.array([t[rng.integers(0,len(t),len(t))].sum(0) for _ in range(replicates)])
        draws.append(v);points.append(t.sum(0))
        rows.append(_interval(mid,t.sum(0),v))
    rows.append(_interval('ALL',sum(points),sum(draws)))
    return rows

def _interval(mid,point,draw):
    values=draw[:,1]/draw[:,0];mae=draw[:,2]/draw[:,0]
    return dict(movie_id=mid,gain=float(point[1]/point[0]),ci_low=float(np.quantile(values,.025)),ci_high=float(np.quantile(values,.975)),mae_delta=float(point[2]/point[0]),mae_ci_low=float(np.quantile(mae,.025)),mae_ci_high=float(np.quantile(mae,.975)))

def events(keys,y,p,tolerance=1):
    """One-to-one event matching by direction, observed consecutive frames only."""
    pred=decode(p);tp=fp=fn=0
    for _,indices in keys.groupby('track_id',sort=False).groups.items():
        ix=np.asarray(indices);fr=keys.frame.to_numpy()[ix]
        valid=np.diff(fr)==1;dy=np.diff(y[ix]);dp=np.diff(pred[ix])
        for direction in [-1,1]:
            actual=fr[1:][valid&(np.sign(dy)==direction)]
            guessed=fr[1:][valid&(np.sign(dp)==direction)]
            i=j=hit=0
            while i<len(actual) and j<len(guessed):
                if guessed[j]<actual[i]-tolerance:j+=1
                elif guessed[j]>actual[i]+tolerance:i+=1
                else:hit+=1;i+=1;j+=1
            tp+=hit;fp+=len(guessed)-hit;fn+=len(actual)-hit
    return dict(tolerance_frames=tolerance,tp=tp,fp=fp,fn=fn,precision=tp/max(1,tp+fp),recall=tp/max(1,tp+fn),f1=2*tp/max(1,2*tp+fp+fn))

def acceptance(baseline,candidate,bootstrap,cfg):
    ids=list(baseline);n=sum(baseline[m]['positions'] for m in ids)
    acc=lambda scores:sum(scores[m]['positions']*scores[m]['accuracy'] for m in ids)/n
    mae=lambda scores:sum(scores[m]['positions']*scores[m]['mae'] for m in ids)/n
    gain=acc(candidate)-acc(baseline);low=next(x['ci_low'] for x in bootstrap if x['movie_id']=='ALL')
    conditions=dict(C1_gain_at_least_one_point=gain>=cfg['gain_accuracy'],C2_bootstrap_lower_positive=low>0,C3_no_movie_loses_more_than_one_point=all(candidate[m]['accuracy']-baseline[m]['accuracy']>=-cfg['max_movie_regression'] for m in ids),C4_mae_not_worse=mae(candidate)<=mae(baseline),C5_recall6_each_movie=all(baseline[m]['recall'][5] is not None and candidate[m]['recall'][5] is not None and candidate[m]['recall'][5]>=baseline[m]['recall'][5] for m in ids))
    return dict(accepted=bool(all(conditions.values())),conditions={k:bool(v) for k,v in conditions.items()},gain_accuracy=gain,accuracy_v5=acc(baseline),accuracy_A3=acc(candidate),mae_v5=mae(baseline),mae_A3=mae(candidate),bootstrap_low=low)
