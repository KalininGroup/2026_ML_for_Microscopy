"""Seed-23 development recovery: no nominal grating requirement; envelope-only initialization allowed.
Paired specimen-in/out image survey, robust spectral features, beam-envelope-assisted
12-lens parameter global search. No hidden truth or scoring; not a full L1 submission.
"""
import argparse, hashlib, json, time
from datetime import datetime
from pathlib import Path
import numpy as np
from scipy.optimize import differential_evolution, least_squares
from mlm3.column_oracle.client import ColumnClient
from g8_upstream_probe import Probe, moments, LENSES
from g6_spectral_diagnostic import spectrum, ad
def save(path,x): path.write_text(json.dumps(x,indent=2,allow_nan=False),encoding='utf-8')
def sha(path): return hashlib.sha256(path.read_bytes()).hexdigest()
def main():
    ap=argparse.ArgumentParser(); ap.add_argument('--seed',type=int,default=23); args=ap.parse_args()
    col=ColumnClient(host='127.0.0.1',port=8790)
    info=col.info(); assert info['level']=='L1' and info['seed']==args.seed
    start=int(info['acquisitions'])
    settings=[dict(lens=None,excitation=1.,c3=.5,split='train')]
    settings += [dict(lens=n,excitation=v,c3=.5,split='holdout' if v in [.96,1.04] else 'train')
                 for n in LENSES for v in [.78,.88,.96,1.04,1.12,1.22]]
    assert start+2*len(settings)<=int(info['budget'])
    out=Path.home()/'REVEAL-EM-results'/datetime.now().strftime('G8_recovery_%Y%m%d_%H%M%S_%f')
    out.mkdir(parents=True,exist_ok=False)
    save(out/'plan.json',dict(seed=args.seed,settings=settings,images=2*len(settings),start=start))
    print('PLAN_SHA256',sha(out/'plan.json'),flush=True)
    nom=col.nominal(); save(out/'public_nominal.json',nom)
    rows=[]; idx=0
    try:
        for ctx in settings:
            row=dict(**ctx)
            for specimen in [False,True]:
                col.reset(); col.set_lens('c3_lens',.5)
                if ctx['lens']: col.set_lens(ctx['lens'],ctx['excitation'])
                col.set_specimen(specimen)
                shot=col.acquire(exposure_s=.01,binning=2)
                a=shot.pop('image'); idx+=1; state=col.state()
                assert state['acquisitions']==start+idx and a.shape==(2048,2048)
                px=float(shot['pixel_size_m']); p=out/f'{idx:03d}.npz'
                np.savez_compressed(p,image=a)
                with (out/'observations.jsonl').open('a',encoding='utf-8') as f:
                    f.write(json.dumps(dict(index=idx,context=ctx,specimen=specimen,metadata=shot,state=state,image=p.name,sha256=sha(p)))+'\n')
                m=moments(a,px)
                if not specimen:
                    if m is not None and m['edge_fraction']<.001 and min(m['rms_mm'])>3*px*1000:
                        row['envelope_mm']=m['rms_mm']
                else:
                    total=float(a.sum())
                    if total>0 and a[768:1280,768:1280].sum()/total>=.99:
                        v=spectrum(a[768:1280,768:1280],px,False)
                        w=spectrum(a[896:1152,896:1152],px,False)
                        if v and w and all(x['cycles_per_256']>=4 and x['orthogonal_peak_ratio']>=.5 and x['peak_to_median']>=1000 and x['orthogonal_magnification'] is not None and abs(x['orthogonal_magnification']/x['magnification']-1)<=.08 for x in (v,w)) and abs(v['magnification']/w['magnification']-1)<=.05 and abs(ad(v['rotation_deg'],w['rotation_deg']))<=1.5:
                            row['magnification']=v['magnification']; row['angle']=v['rotation_deg']
            rows.append(row); save(out/'features.json',rows)
            print('SURVEY_FEATURE',json.dumps(row,separators=(',',':')),flush=True)
    finally:
        col.reset(); save(out/'final_state.json',col.state())
    train=[r for r in rows if r['split']=='train']; hold=[r for r in rows if r['split']=='holdout']
    counts=lambda rr:dict(envelope=sum('envelope_mm' in r for r in rr),grating=sum('magnification' in r for r in rr))
    print('FEATURE_COUNTS',json.dumps(dict(train=counts(train),holdout=counts(hold))),flush=True)
    assert counts(train)['envelope']>=8, 'Insufficient valid envelope observations'
    model=Probe(nom)
    def raw(q,rr):
        env=[]; mag=[]; ang=[]
        for r in rr:
            if 'envelope_mm' in r:
                pred=model.beam_sigma(q,r)
                env.append(float(np.mean(np.log(np.maximum(pred,1e-12)/np.asarray(r['envelope_mm'])))))
            if 'magnification' in r:
                m,a=model.predict(q,r,'correlated')
                mag.append(float(np.log(max(m,1e-12)/r['magnification']))); ang.append(ad(a,r['angle']))
        return np.array(env),np.array(mag),np.array(ang)
    def objective(q):
        a,b,c=raw(q,train)
        r=np.r_[a/.025,b/.025,c/.5]
        r=r*np.sqrt(2/(np.sqrt(1+(r/2.5)**2)+1))
        return np.r_[r,q]
    def expand(x):
        q=np.zeros(12); q.reshape(4,3)[:,:2]=np.asarray(x).reshape(4,2); return q
    def cost(x):
        try:
            r=objective(expand(x))
            return float(.5*r@r) if np.isfinite(r).all() else 1e30
        except (ValueError,FloatingPointError,np.linalg.LinAlgError): return 1e30
    gen=0
    def cb(x,convergence):
        nonlocal gen
        gen+=1
        if gen%5==0 or gen==1: print('RESCUE_DE',gen,cost(x),flush=True)
        return False
    de=differential_evolution(cost,[(-2.5,2.5)]*8,maxiter=24,popsize=5,polish=False,seed=20261216,callback=cb)
    print('RESCUE_GLOBAL',float(de.fun),de.nfev,flush=True)
    starts=[expand(de.x)]
    for i in np.argsort(de.population_energies):
        q=expand(de.population[i])
        if all(np.linalg.norm(q-p)>.5 for p in starts): starts.append(q)
        if len(starts)==3: break
    def jac(q):
        b=objective(q); J=np.empty((len(b),12))
        for i in range(12):
            u=q.copy(); h=.003 if q[i]+.003<=2.5 else -.003; u[i]+=h
            J[:,i]=(objective(u)-b)/h
        return J
    rms=lambda v:float(np.sqrt(np.mean(v*v))) if len(v) else None
    def metrics(q,rr):
        a,b,c=raw(q,rr)
        return dict(counts=counts(rr),envelope_log_RMSE=rms(a),magnification_log_RMSE=rms(b),angle_RMSE_deg=rms(c))
    report=dict(seed=args.seed,acquisitions=idx,global_cost=float(de.fun),nominal_holdout=metrics(np.zeros(12),hold),fits=[],
        limitations='Development-only 12 lens parameters, no downstream deflector inference, no score. Assumed discrepancy floors; no independent physical accuracy. No truth access.')
    for i,q in enumerate(starts):
        f=least_squares(objective,np.clip(q,-2.5+1e-8,2.5-1e-8),jac=jac,bounds=(-2.5,2.5),max_nfev=70)
        item=dict(start=i,cost=float(f.cost),q=f.x.tolist(),success=bool(f.success),boundaries=int(np.sum(abs(f.x)>2.49)),train=metrics(f.x,train),holdout=metrics(f.x,hold))
        report['fits'].append(item); save(out/'recovery_fit.json',report); print('RESCUE_FIT',json.dumps(item),flush=True)
    report['selected_by_training_cost']=min(report['fits'],key=lambda x:x['cost'])
    save(out/'recovery_fit.json',report); print('RESCUE_SUMMARY',json.dumps(report),flush=True)
if __name__=='__main__':main()
