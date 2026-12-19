import json, numpy as np
TOL=5.0
def outcomes(rows, name):
    n=len(rows); acc=[r for r in rows if r['accepted']]; ab=[r for r in rows if not r['accepted']]
    ca=sum(r['err']<=TOL for r in acc); ia=len(acc)-ca; ja=sum(r['err']>TOL for r in ab); ua=len(ab)-ja
    specs=sorted({r['specimen'] for r in rows})
    worst=max(np.mean([r['err'] for r in rows if r['specimen']==s]) for s in specs)
    print(f"{name:34s} n={n:3d} | correct accept {ca:3d} ({ca/n*100:3.0f}%) | WRONG accept {ia:3d} ({(ia/len(acc)*100 if acc else float('nan')):3.0f}% of accepted) | justified abstain {ja:2d} | unnecessary abstain {ua:2d} | worst-specimen MAE {worst:5.2f}")
from policy_v2 import models_for, run
from policy_v import run_unit, index
from final_policy import apply
DEV=json.load(open('multi_dev.json'))+json.load(open('multi_starter.json')); LB=json.load(open('multi_lockbox.json'))
M=models_for(DEV)
for label,U in [('DEV',DEV),('LOCKBOX',LB)]:
    print(f"\n=== {label} ===")
    IDX=index(U)
    outcomes([apply(u,M[u['specimen']],upgrade=False)|{'accepted':True} for u in U],'cheap image (as acquired)')
    outcomes([apply(u,M[u['specimen']],upgrade=True)|{'accepted':True} for u in U],'always high dwell')
    outcomes([run_unit(u,M[u['specimen']],IDX,allow_kv=False) for u in U],'dwell-only policy')
    outcomes([run(u,M[u['specimen']],IDX) for u in U],'prior + evidence policy')
    outcomes([run_unit(u,M[u['specimen']],IDX,force_kv=True) for u in U],'always re-acquire at 20 kV')
    # START at 20 kV directly: one unit per (instrument, region) at 20 kV
    s20=[u for u in U if u['voltage']==20000]
    r=[apply(u,M[u['specimen']],upgrade=False)|{'accepted':True} for u in s20]
    outcomes(r,'START at 20 kV, cheap image (1x)')
    print(f"{'':34s} MAE {np.mean([x['err'] for x in r]):.2f} pp at cost 1.0x (n={len(r)} instrument-regions)")
    r=[apply(u,M[u['specimen']],upgrade=True)|{'accepted':True} for u in s20]
    print(f"{'START at 20 kV, high dwell':34s} MAE {np.mean([x['err'] for x in r]):.2f} pp at cost ~21x")
# official replay
import csv
rows=list(csv.DictReader(open('official/roi_results.csv')))
print("\n=== OFFICIAL 10 kV REPLAY (12 regions) ===")
for pol in ['always_low','always_high','kws_dwell_policy']:
    g=[dict(err=float(x['error_pp']),accepted=x['accepted']=='True',specimen=x['specimen']) for x in rows if x['policy']==pol]
    outcomes(g,pol)
