"""Positive control for charge_flip.py: same reflection set, amplitudes from exact CIF |F|^2 (post-freeze tool test only)."""
import sys,os,json,numpy as np; sys.path.insert(0,os.path.dirname(os.path.abspath(__file__)))
import cf_validate as v, charge_flip as cf
A0=cf.A.copy(); cf.A=np.abs(v.Fc[cf.ix]); sh=np.quantile(cf.A,.5); out=[]
for s in range(2):
    (r,rho),h=cf.run(s,ncyc=2000); cc,_,_=v.best_cc(rho); out.append(dict(seed=s,R_min=float(r),map_cc=float(cc),peak_over_sd=float(rho.max()/rho.std())))
    print(out[-1],flush=True)
json.dump(out,open(v.R+'/cf_positive_control.json','w'),indent=1)
