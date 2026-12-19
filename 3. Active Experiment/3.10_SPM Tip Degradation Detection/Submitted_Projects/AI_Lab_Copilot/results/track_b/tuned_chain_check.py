"""Does the demo chain still work at settings that the optimisation loop of track Q chose? Tip alarm, second-tip check and score at constant speed.

    conda run -n microhack python results/track_b/tuned_chain_check.py          (needs copilot/quality/tune_settings.py; about 8 min)

The loop runs on a test patch of the same kind of sample (stream 3), never on the scanned surface, with the limits of `act` (Ki to 10,000,
Kp to 0.2, 20 Hz). Then eight seeds per case, change at line 200 of 512. Names: target error in nm, None = as good as the start, but faster."""
import sys,tempfile; sys.path.insert(0,str(__import__('pathlib').Path(__file__).resolve().parents[2]))
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
import numpy as np
SET={}
def tune(t):
    from copilot import contracts as c
    from copilot.mcp.real import spike_surface
    from copilot.quality.tune_settings import optimise,Param,PARAMS
    from copilot.sim.afm_sim import LoopParams
    P=dict(PARAMS,Ki=Param(500.,10000.),line_rate_hz=Param(.5,20.),Kp=Param(0.,.2,.1,log=False))
    o=optimise(spike_surface((256,256),1.0,0,3),c.NOMINAL_TIP,pixel_size_nm=1.0,loop=LoopParams(),line_rate_hz=3.0,target_nm=t,params=P)
    return t,o['best']['settings'],round(o['best']['error_nm'],3),o['met'],len(o['tried'])
def job(a):
    name,st,kind,seed=a
    from copilot.mcp.real import double_tip,real_parts,spike_surface,_SCENE
    from copilot.mcp.runner import run_session
    from copilot import contracts as c
    from copilot.samples.scan import sample_world
    from copilot.sim.afm_sim import LoopParams
    from copilot.viewer.scan_view import ScanView,SECOND_TIP,LINE_CHECK
    st=dict(st); rate=st.pop('line_rate_hz')
    new={'double':double_tip(seed),'blunt':c.TipParams(radius_nm=15.)}.get(kind,c.NOMINAL_TIP)
    tips=[c.NOMINAL_TIP]*200+[new]*312
    mk,q,_=real_parts()
    with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as t:
        run_session(t,lambda _:sample_world(spike_surface((512,512),1.0,seed,_SCENE),tips,pixel_size_nm=1.0,line_rate_hz=rate,loop=LoopParams(**st),scan_seed=seed),mk,q,None,blind=True,hold_s=0.,speedup=None)
        v=ScanView.from_log(Path(t)/'scan_000.jsonl')
    al=[e.line for e in v.events if e.source!=SECOND_TIP]; s2=[e.line for e in v.events if e.source==SECOND_TIP]
    return name,kind,al,s2,sum(x=='invalid' for x in v.stripe_state),v.quality[-1].parts['combined'],v.quality[199].parts['combined'],sum('raw-data' in x.parts['state'] for x in v.quality),sum(m.source==LINE_CHECK for m in v.messages)
if __name__=='__main__':
    with ProcessPoolExecutor(8) as p:
        T=list(p.map(tune,[None,.06,.1,.2,.4]))
        for x in T: print(x)
        sets=[('default 3Hz',dict(Ki=4000.,Kp=0.,setpoint_nm=5.,line_rate_hz=3.))]+[(str(x[0]),x[1]) for x in T]
        R=list(p.map(job,[(n,s,k,sd) for n,s in sets for k in ('double','blunt','none') for sd in range(2200,2208)]))
    for n,_ in sets:
        for k in ('double','blunt','none'):
            z=[r for r in R if r[0]==n and r[1]==k]
            first=[next((l for l in r[2] if l>=200),None) for r in z]
            print(f"{n:12s}{k:7s} alarm {sum(f is not None for f in first)}/8 med {np.median([f for f in first if f] or [0]):.0f} false {sum(any(l<200 or k=='none' for l in r[2]) for r in z)} second {sum(bool(r[3]) for r in z)} med {np.median([r[3][0] for r in z if r[3]] or [0]):.0f} invalid lines {sum(r[4] for r in z)} q200 {np.median([r[6] if r[6] is not None else -1 for r in z]):.2f} qend {np.median([r[5] if r[5] is not None else -1 for r in z]):.2f} rawfail {sum(r[7] for r in z)} odd {sum(r[8] for r in z)}")
