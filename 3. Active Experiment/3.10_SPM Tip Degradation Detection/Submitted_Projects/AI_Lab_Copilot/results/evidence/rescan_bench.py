"""Verdicts of `copilot.mcp.evidence` on demo scenes with a known tip after line 200. Thresholds were set on seeds 1200-1209.
From the repo root: conda run --no-capture-output -n microhack python -m results.evidence.rescan_bench 1300 20 > results/evidence/rescan_1300_1319.txt
Columns: kind, seed, true tip (second contact: dx, dy, height difference), verdict, growth of the radius, second tip, width
ratio, mean difference left by each explanation (nm), number of objects."""
import sys,time,numpy as np
from concurrent.futures import ProcessPoolExecutor
from copilot import contracts as c
from copilot.mcp.evidence import scene_result
from copilot.mcp.real import double_tip
def tip(kind,seed):
    r=np.random.default_rng([seed,55])
    if kind=='fresh': return c.NOMINAL_TIP
    if kind=='blunt15': return c.TipParams(radius_nm=15.)
    if kind=='blunt': return c.TipParams(radius_nm=r.uniform(3,30))
    if kind=='double': return double_tip(seed)
    if kind=='debris': return c.TipParams(lobes=(c.Lobe(r.uniform(-15,15),r.uniform(-15,15),r.uniform(0,3),r.uniform(4,15),r.uniform(4,15),r.uniform(0,180)),))
def job(a):
    k,s=a; t=time.time()
    try: r=scene_result(s,tip(k,s))
    except ValueError as e: r={'verdict':'ERR '+str(e)}
    return k,s,tip(k,s),r,time.time()-t
if __name__=='__main__':
    n0,n=int(sys.argv[1]),int(sys.argv[2])
    jobs=[(k,s) for k in ('fresh','blunt15','blunt','double','debris') for s in range(n0,n0+n)]
    with ProcessPoolExecutor(2) as ex: rows=list(ex.map(job,jobs))
    from collections import Counter
    for k in ('fresh','blunt15','blunt','double','debris'):
        R=[x for x in rows if x[0]==k]; print(k,dict(Counter(x[3]['verdict'] for x in R)),'s',round(np.mean([x[4] for x in R]),1))
    for k,s,t,r,_ in rows:
        l=t.lobes[0] if t.lobes else None
        true=f"R{t.radius_nm:.1f}"+(f" ({l.du_nm:.0f},{l.dv_nm:.0f},{l.recess_nm:.1f})" if l else '')
        print(k,s,true,r['verdict'],r.get('tip_radius_grew_nm'),r.get('second_tip_nm'),r.get('width_ratio'),r.get('rest_nm'),r.get('n_objects'))
