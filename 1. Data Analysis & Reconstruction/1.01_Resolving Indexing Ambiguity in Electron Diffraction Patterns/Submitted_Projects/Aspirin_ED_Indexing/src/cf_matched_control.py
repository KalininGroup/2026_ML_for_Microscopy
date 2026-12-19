"""Post-freeze: does charge_flip.py (same E path, same delta) solve CIF intensities degraded to CC~0.89 with the exact ones?
If not, the failed phasing of our list says nothing about the list. Nothing here changes the HKL files."""
import sys,os,json,numpy as np,pandas as pd,gemmi; sys.path.insert(0,os.path.dirname(os.path.abspath(__file__)))
import charge_flip as cf, cf_validate as v
m=pd.read_csv(v.R+'/aspirin_merged_2m_setting_A.csv'); m=m[m.I>0]; H=m[['H','K','L']].values; g=m.g.values
I0=np.array([abs(v.c.calculate_sf_from_small_structure(v.st,[int(x) for x in h]))**2 for h in H]); rng=np.random.default_rng(0); out=[]
for sig in (0.0,0.3,0.5,0.7):
    I=I0*rng.lognormal(0,sig,len(I0)); cc=float(np.corrcoef(I,I0)[0,1])
    sh=np.quantile(g,np.linspace(0,1,11)); b=np.clip(np.searchsorted(sh,g)-1,0,9); E2=I/np.array([I[b==k].mean() for k in range(10)])[b]; E=np.sqrt(np.minimum(E2,9))
    amp={}
    for h,e in zip(H,E):
        for M in cf.ops: amp[tuple(M@h)]=e
    cf.idx=np.array(list(amp.keys())); cf.A=np.array(list(amp.values())); cf.ix=tuple((cf.idx%np.array(cf.N)).T)
    for s in range(2):
        (r,rho),_=cf.run(s,ncyc=2000); c,_,_=v.best_cc(rho); out.append(dict(lognormal_sigma=sig,cc_to_exact=cc,seed=s,R_min=float(r),map_cc=float(c),peak_over_sd=float(rho.max()/rho.std()))); print(out[-1],flush=True)
json.dump(out,open(v.R+'/cf_matched_control.json','w'),indent=1)
