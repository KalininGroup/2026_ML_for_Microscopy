"""Recompute the highlighted synthetic example and real scan maps from the challenge data.

Run after setting CASCADE_HUNTERS_DATA. The written numeric assets stay local.
The display uses common preprocessing, separate from the score function.
"""
import argparse
from pathlib import Path
import sys
import json
import numpy as np
import cascade_hunters as ch
from cascade_hunters.baseline import Baseline, prep, EMAX, STEP, DV
from cascade_hunters.io import data_dir

sys.path.insert(0,str(Path(__file__).resolve().parents[1] / 'src'))
from chid.fit import Fitter

def example(out, pid='pe_0896'):
    pe=ch.load_pseudo(pid, 'dev')
    v,g,z=(pe[k] for k in ['bias','gate','didv'])
    baseline=Baseline()
    official=baseline.predict(z,g)
    grid=baseline.cand[official['cascade']]
    idx=np.clip(np.round((g/DV + 4) / STEP).astype(int),0,len(baseline.nu_fine)-1)
    y0=grid[:,idx]
    f=Fitter(pe['meta']['level'])
    fit=f.run(z,v,g)
    _,name,profile=min((float(value),key,fam) for key,d in fit['chi2'].items() for fam,value in d.items())
    cfg=fit['cfg'][name][profile]
    model=f.render_cfg(name,cfg,v,g) * fit['B'][:,None]
    obs=prep(z,baseline.bias)
    sim=prep(model,baseline.bias)
    nominal=dict(cfg,gate=(0.0,DV,0.0))
    fixed=prep(f.render_cfg(name,nominal,v,g) * fit['B'][:,None],baseline.bias)
    def corr(y):return float(np.corrcoef(obs.ravel(),y.ravel())[0,1])
    assert abs(corr(y0)-official['score'])<1e-6
    theory=next(x for x in ch.theory_index() if x['name']==name)
    truth=ch.dev_answers()[pid]
    report=dict(id=pid,baseline=official,fit={k:theory[k] for k in ['theta','eps','w0w1','name']},instrument=cfg,
                profile=profile,truth=truth,display_correlation={'baseline':corr(y0),'fit':corr(sim),'fit_with_nominal_gate':corr(fixed)})
    np.savez_compressed(out/'synthetic.npz',bias=baseline.bias[np.abs(baseline.bias)<=EMAX],gate=g,observed=obs,baseline=y0,fit=sim,fixed=fixed)
    (out/'example.json').write_text(json.dumps(report,indent=2)+'\n')

def experiments(out):
    for paper, panel in [('wong2020','fig1c_low_res'),('wong2020','fig1c_high_res'),('oh2021','fig1c'),('oh2021','fig1d')]:
        root=data_dir()/'experiment'/paper
        k=json.loads((root/'meta.json').read_text())['panels'][panel]['gate_to_filling']
        f=np.load(root/(panel+'.npz'),allow_pickle=False)
        v,g,z=(np.array(f[key],dtype=float) for key in ['bias','gate','didv'])
        assert np.isfinite(z).all() and (np.diff(v)>0).all() and (np.diff(g)>0).all()
        nu=-4+8*(g-k['V_g_nu_minus4'])/(k['V_g_nu_plus4']-k['V_g_nu_minus4'])
        # Display only. Energy on x, experimental gate (or inferred filling) on y.
        signal=np.clip(z,0,None)
        rel=signal/np.maximum(np.mean(signal,axis=0),1e-9)
        np.savez_compressed(out/(paper+'_'+panel+'.npz'),bias=v,gate=g,nu=nu,normalised=rel,measured=z)
if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out',required=True,type=Path)
    target=parser.parse_args().out
    target.mkdir(exist_ok=True,parents=True)
    example(target)
    experiments(target)
    print((target/'example.json').read_text())
