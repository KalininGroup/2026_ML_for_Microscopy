"""Evaluate blind parameter recovery and closed-loop re-planning under synthetic shifts."""
from pathlib import Path
from dataclasses import replace,asdict
from time import perf_counter
import csv,json
import numpy as np
from twinlitho import *
from lithoguard import optimize
from calibration import coupon,calibrate,uncertainty_map
OUT=Path(__file__).parent/'results';OUT.mkdir(exist_ok=True)
prior=Process(dx=2,dy=-1);nom=TwinLitho(prior)
conditions=[('Official shift',replace(prior,dx=4,dy=0,gain=.87,core=1.35),.04),
 ('Opposite drift',replace(prior,dx=0,dy=-3,gain=1.11,core=.94),.06),
 ('Gain loss + blur',replace(prior,dx=3,dy=-2,gain=.78,core=1.52),.08),
 ('Mismatched halo',replace(prior,dx=1,dy=1,gain=.92,core=1.25,fraction=.26),.08)]
cases=[(f,s) for f in ['lines','dots','rings'] for s in range(100,104)]
rng=np.random.default_rng(574)
d=coupon(); calrows=[]; rows=[]
for name,true,noise in conditions:
    evaluator=TwinLitho(true)
    observed=evaluator.forward(d)+rng.normal(0,noise,d.shape)
    start=perf_counter(); estimate,resid=calibrate(d,observed,prior);duration=perf_counter()-start
    calrows.append(dict(condition=name,noise_std=noise,true=asdict(true),estimated=asdict(estimate),rmse=resid,seconds=duration))
    estimated=TwinLitho(estimate)
    for f,s in cases:
        m=geometry(f,s)
        methods={'Open-loop physics':nom.inverse(m)[0],'Open-loop nominal':optimize(m,nom,False),'Open-loop robust':optimize(m,nom,True),'Calibrated physics':estimated.inverse(m)[0],'LithoGuard adaptive':optimize(m,estimated,False)}
        for method,dose in methods.items():
            pattern=evaluator.forward(dose)>=1
            rows.append(dict(condition=name,family=f,seed=s,method=method,mean_dose=float(dose.mean()),**metrics(pattern,m,.5)))
        if name=='Official shift' and f=='dots' and s==101:
            np.savez_compressed(OUT/'adaptive_example.npz',coupon=d,observed=observed,fit=estimated.forward(d),target=m,baseline=evaluator.forward(methods['Open-loop physics'])>=1,open_loop=evaluator.forward(methods['Open-loop robust'])>=1,adaptive=evaluator.forward(methods['LithoGuard adaptive'])>=1,dose=methods['LithoGuard adaptive'],risk=uncertainty_map(methods['LithoGuard adaptive'],estimate))
    print(name,calrows[-1],flush=True)
with (OUT/'adaptive_benchmark.csv').open('w',newline='') as f:
    w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
summary=[]
for name,_,_ in conditions:
    for method in methods:
        rs=[r for r in rows if r['condition']==name and r['method']==method]
        summary.append(dict(condition=name,method=method,n=len(rs),IoU=float(np.mean([r['IoU'] for r in rs])),dose=float(np.mean([r['mean_dose'] for r in rs]))))
(OUT/'adaptive_summary.json').write_text(json.dumps(summary,indent=2));(OUT/'calibration_parameters.json').write_text(json.dumps(calrows,indent=2))
for r in summary:print(r)
