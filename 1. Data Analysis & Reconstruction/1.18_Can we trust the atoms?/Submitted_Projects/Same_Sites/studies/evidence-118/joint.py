"""Whole-column +-5 and +-20 pm renders. Imports physics-118/render118.py unchanged. Run with the pinned abTEM runtime:
  GPU118=C:/Users/Rohit/mlm3-gpu  <runtime python> -I -B joint.py"""
import sys,json,time
from pathlib import Path
here=Path(__file__).resolve().parent;phys=here.parent/'physics-118';out=here/'renders'
sys.path.insert(0,str(phys));import render118 as R
import numpy as np,abtem
amp=json.loads((phys/'amplitudes.primary.json').read_text());K=4
def thermal(ti,o,seed):
    at=R.cell(ti,o,0);return R.run(abtem.FrozenPhonons(at,num_configs=K,sigmas=R.sigmas(amp,at),seed=seed))
log=[]
chk=out/'check-joint+10-118001-4.npz'
if not chk.exists():R.save(chk,planes=thermal(10,10,118001))
d=float(np.abs(np.load(chk)['planes']-np.load(phys/'thermal'/'joint+10-118001-4.npz')['planes']).max());print('reproduction of saved joint+10, seed 118001: max abs diff %.2e'%d,flush=True);assert d<1e-6
for s in (5,-5,20,-20):
    n='joint%+d'%s
    f=out/('static-%s.npz'%n)
    if not f.exists():R.save(f,planes=R.run(R.cell(s,s,0)),settings=np.array((s,s,0)))
    for seed in R.SEEDS:
        f=out/('%s-%d-%d.npz'%(n,seed,K))
        if f.exists():continue
        t=time.monotonic();R.save(f,planes=thermal(s,s,seed),settings=np.array((s,s,0)),seed=seed,configs=K,sigmas=json.dumps(amp));print(n,seed,round(time.monotonic()-t,1),flush=True)
(here/'render.json').write_text(json.dumps(dict(device=R.DEV,abtem=abtem.__version__,reproduction_max_abs_diff=d,configs=K,seeds=list(R.SEEDS)),indent=1))
print('done',R.DEV)
