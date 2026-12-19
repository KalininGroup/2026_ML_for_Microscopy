"""L1 fallback joint reconstruction after an unreadable initial grating.
Uses existing G8 recovery survey outputs (public camera observations) and new
specimen-out steering pairs. No truth or practice scorer in this module.
"""
import argparse,json,time
from pathlib import Path
from datetime import datetime
import numpy as np
from scipy.optimize import least_squares
from mlm3.column_oracle.client import ColumnClient
from g8_upstream_probe import Probe,moments,load,save,sha
from g4_joint_map_v2 import DEFS,DP,LENSES,PARAMS,angle_diff

def main():
    ap=argparse.ArgumentParser();ap.add_argument('survey',type=Path)
    ap.add_argument('--max-nfev',type=int,default=65);args=ap.parse_args()
    survey=load(args.survey/'recovery_fit.json')
    features=load(args.survey/'features.json')
    nom=load(args.survey/'public_nominal.json')
    col=ColumnClient(host='127.0.0.1',port=8790);info=col.info()
    seed=int(info['seed']);start=int(info['acquisitions'])
    assert info['level']=='L1' and seed==survey['seed'] and start>=50
    assert len(features)==25 and start+52<=int(info['budget'])
    out=Path.home()/'REVEAL-EM-results'/datetime.now().strftime('L1_recovery_joint_%Y%m%d_%H%M%S_%f')
    out.mkdir(parents=True,exist_ok=False)
    # Near-nominal perturbations in each lens. Reserve .96 settings for prediction.
    contexts=[dict(lens=None,excitation=1.,c3=.5,split='train')]
    contexts += [dict(lens=n,excitation=v,c3=.5,split='holdout' if v==.96 else 'train')
                 for n in LENSES for v in [.88,.96,1.12]]
    save(out/'plan.json',dict(seed=seed,start=start,images=52,contexts=contexts,source_survey_sha256=sha(args.survey/'recovery_fit.json')))
    print('FALLBACK_PLAN',sha(out/'plan.json'),flush=True)
    rr=[];idx=0
    try:
        for c in contexts:
            for s in DEFS:
                pair=[]
                for sign in [-1,1]:
                    col.reset();col.set_specimen(False);col.set_lens('c3_lens',.5)
                    if c['lens']:col.set_lens(c['lens'],c['excitation'])
                    col.set_deflector('image_deflector_'+s,sign*.5,0.)
                    a=col.acquire(exposure_s=.01,binning=2);im=a.pop('image');idx+=1
                    state=col.state()
                    assert state['acquisitions']==start+idx and im.shape==(2048,2048)
                    path=out/f'{idx:03d}.npz';np.savez_compressed(path,image=im)
                    m=moments(im,float(a['pixel_size_m']));pair.append(m)
                    with (out/'observations.jsonl').open('a',encoding='utf-8') as f:
                        f.write(json.dumps(dict(index=idx,context=c,deflector=s,command=sign*.5,state=state,metadata=a,image=path.name,sha256=sha(path),moments=m))+'\n')
                lo,hi=pair
                valid=all(x is not None and x['edge_fraction']<.001 and x['counts']>0 for x in pair)
                row=dict(**c,deflector=s,axis=0,valid=valid)
                if valid:
                    ratio=min(lo['counts'],hi['counts'])/max(lo['counts'],hi['counts'])
                    row['count_ratio']=ratio
                    row['valid']=ratio>=.95
                    if row['valid']:row['response_mm_per_command']=(np.array(hi['centroid_mm'])-lo['centroid_mm']).tolist()
                rr.append(row);save(out/'steering.json',rr);print('FALLBACK_RESPONSE',json.dumps(row),flush=True)
    finally:
        col.reset();save(out/'final_state.json',col.state())
    assert idx==52 and col.info()['acquisitions']==start+52
    tr=[r for r in features if r['split']=='train'];ho=[r for r in features if r['split']=='holdout']
    rt=[r for r in rr if r['split']=='train' and r['valid']]
    rh=[r for r in rr if r['split']=='holdout' and r['valid']]
    assert len(rt)>=8 and all(sum(r['deflector']==s for r in rt)>=3 for s in DEFS)
    m=Probe(nom)
    sd=np.r_[m.sd,m.dsd];mu=np.r_[m.mu,m.dmu]
    names=[(n,p) for n in LENSES for p in PARAMS]+[('image_deflector_'+s,p) for s in DEFS for p in DP]
    def raw(q,ls,rs,weighted=False):
        ew=[];em=[];ea=[];er=[]
        for r in ls:
            if 'envelope_mm' in r:
                w=m.beam_sigma(q,r)
                ew.append(float(np.mean(np.log(np.maximum(w,1e-12)/r['envelope_mm']))))
            if 'magnification' in r:
                a,b=m.predict(q[:12],r,'correlated')
                em.append(float(np.log(max(a,1e-12)/r['magnification'])))
                ea.append(float(angle_diff(b,r['angle'])))
        for r in rs:
            y=np.asarray(r['response_mm_per_command'])
            e=m.response(q,r)-y
            if weighted:e=e/np.hypot(.015,.03*np.linalg.norm(y))
            er.extend(e)
        return tuple(np.asarray(a) for a in [ew,em,ea,er])
    def objective(q):
        w,mag,a,r=raw(q,tr,rt,True)
        # Broader assumed discrepancy than the original local solver.
        e=np.r_[w/.04,mag/.04,a/.7,r]
        # Cauchy-like robust loss for potentially aliased spectral observations,
        # quadratic prior retained. Every accepted measurement is recorded.
        z=e*np.sqrt(2/(np.sqrt(1+(e/2.5)**2)+1))
        return np.r_[z,q]
    def jac(fun,q):
        b=fun(q);J=np.empty((len(b),len(q)))
        for i in range(len(q)):
            u=q.copy();h=.003 if q[i]+.003<=2.5 else -.003
            u[i]+=h;J[:,i]=(fun(u)-b)/h
        return J
    def check(q,ls,rs):
        w,mag,a,r=raw(q,ls,rs)
        rms=lambda x:float(np.sqrt(np.mean(x*x))) if len(x) else None
        return dict(envelopes=len(w),gratings=len(mag),pairs=len(r)//2,
                    width_log_RMSE=rms(w),M_log_RMSE=rms(mag),angle_RMSE_deg=rms(a),
                    response_vector_RMSE_mm_per_unit=None if not len(r) else float(np.sqrt(np.mean(np.sum(r.reshape(-1,2)**2,axis=1)))))
    candidates=sorted(survey['fits'],key=lambda r:r['cost'])[:2]
    fits=[]
    for j,c in enumerate(candidates):
        qlens=np.asarray(c['q'])
        q0=np.r_[qlens,np.zeros(6)]
        def dfit(d):
            q=np.r_[qlens,d]
            v=raw(q,[],rt,True)[3]
            return np.r_[v*np.sqrt(2/(np.sqrt(1+(v/2.5)**2)+1)),d]
        stage=least_squares(dfit,np.zeros(6),bounds=(-2.5,2.5),jac=lambda d:jac(dfit,d),max_nfev=40)
        q0[12:]=stage.x
        calls=[0]
        def obj(q):
            calls[0]+=1;r=objective(q)
            if calls[0]%100==1:print('FALLBACK_EVAL',j,calls[0],float(r@r/2),flush=True)
            return r
        f=least_squares(obj,np.clip(q0,-2.5+1e-8,2.5-1e-8),bounds=(-2.5,2.5),jac=lambda q:jac(obj,q),max_nfev=args.max_nfev,ftol=1e-7,xtol=1e-7,gtol=1e-7)
        fits.append(f)
        print('FALLBACK_FIT',json.dumps(dict(start=j,cost=float(f.cost),success=bool(f.success),train=check(f.x,tr,rt),holdout=check(f.x,ho,rh))),flush=True)
    f=min(fits,key=lambda v:v.cost);q=f.x
    J=f.jac[:-18];cov=np.linalg.solve(np.eye(18)+J.T@J,np.eye(18))
    local=sd*np.sqrt(np.maximum(np.diag(cov),0))
    # Conservative provisional floor because the fallback is discrepancy-limited.
    # Fixed a priori, not fitted to the official score.
    theta=mu+sd*q;est={};ident={}
    for i,(n,k) in enumerate(names):
        est.setdefault(n,{})[k]=[float(theta[i]),float(max(local[i],.5*sd[i]))]
        ratio=local[i]/sd[i];ident[n+'.'+k]='well' if ratio<.1 else ('coarse' if ratio<.5 else 'not')
    path=out/'submission.json'
    save(path,dict(team='REVEAL-EM',level='L1',seed=seed,acquisitions=int(col.info()['acquisitions']),estimates=est,identifiability=ident))
    result=dict(seed=seed,acquisitions=int(col.info()['acquisitions']),new_acquisitions=52,success=bool(f.success),cost=float(f.cost),q=q.tolist(),
                boundaries=[n+'.'+k for i,(n,k) in enumerate(names) if abs(q[i])>2.49],train=check(q,tr,rt),holdout=check(q,ho,rh),submission_sha256=sha(path),
                limitations='Development recovery candidate, approximate central-ray and envelope models; local covariance and 0.5 prior floor uncalibrated. No score or truth in inference.')
    save(out/'fit.json',result)
    print('FALLBACK_FROZEN',json.dumps({k:v for k,v in result.items() if k!='q'}),flush=True)
    print('SAVED:',out,flush=True)
if __name__=='__main__':main()
