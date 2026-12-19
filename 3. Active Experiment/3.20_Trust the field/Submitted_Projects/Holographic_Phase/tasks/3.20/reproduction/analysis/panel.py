"""Generate organizer scenes, run each policy on prefixes, then score against truth."""
import argparse
import hashlib
from pathlib import Path
import numpy as np
import pandas as pd
from holo_challenge.synthetic import simulate
from holo_challenge.core import Replay, metrics, measurement
from policy import LOOKS, ARMS, observe, estimate, decide, gx_measure, PHASE_TOL, GX_TOL, VECTOR_TOL

REGIMES = [(2,.35,'low-count'), (5,.35,'medium-low-count'), (15,.35,'medium-count'),
           (50,.35,'high-count'), (15,0.,'no-fringes'), (50,.04,'weak-fringes')]


def score(e,d,truth):
    m = metrics(e['p'],truth)
    phase_truth = measurement(truth)
    gx_truth = float(gx_measure(truth))
    pe = abs(d['phase']-phase_truth)
    ge = abs(d['gx']-gx_truth)
    bad = pe>PHASE_TOL or ge>GX_TOL or m['gradient_rmse_rad_per_pixel']>VECTOR_TOL
    accepted = d['decision']=='accept'
    return dict(**m,phase_truth=phase_truth,gx_truth=gx_truth,gx_error=ge,
                phase_covered=pe<=d['phase_hw'],gx_covered=ge<=d['gx_hw'],
                phase_width=2*d['phase_hw'],gx_width=2*d['gx_hw'],
                phase_wrong=accepted and pe>PHASE_TOL,gx_wrong=accepted and ge>GX_TOL,
                vector_wrong=accepted and m['gradient_rmse_rad_per_pixel']>VECTOR_TOL,
                joint_wrong=accepted and bad,correct_accept=accepted and not bad)


def one(spec):
    seed, index, panel, split = spec
    counts,vis,regime=REGIMES[index]
    obj,ref,t = simulate(seed,counts=counts,visibility=vis)
    replay = Replay(obj,ref)
    info = dict(seed=seed,regime=regime,counts=counts,visibility_parameter=vis,panel=panel,split=split)
    estimates, traces, stops = {}, [], {}
    observations=[]
    # Continue after each arm stops only to compute independent fixed controls.
    for i in range(1,17):
        observations.append(observe(*replay.next_pair()))
        if i not in LOOKS:
            continue
        for pooled in [False, True]:
            estimates[i,pooled]=estimate(observations,pooled)
        for arm in ARMS:
            if arm in stops:
                continue
            d=decide(estimates[i,arm!='starter'],arm)
            traces.append(dict(**info,arm=arm,**d))
            if d['decision']!='acquire_more':
                stops[arm]=d
    cases=[]
    worlds={'clean':t,'hidden_bias':t+.18*np.sin(2*np.pi*np.arange(128)/128)}
    for arm in [*ARMS,'fixed4','fixed8','fixed16','matched_joint','matched_poisson']:
        if arm in stops:
            d=stops[arm]
            e=estimates[d['n'],arm!='starter']
        else:
            n=stops[arm[8:]]['n'] if arm.startswith('matched_') else int(arm[5:])
            e=estimates[n,False]
            d=dict(decide(e,'starter'),decision='accept',reason='fixed_average')
        for world,truth in worlds.items():
            cases.append(dict(**info,world=world,arm=arm,**d,**score(e,d,truth)))
    return cases,traces


def summarize(g):
    a=g[g.decision=='accept']
    return pd.Series(dict(cases=len(g),accepted=len(a),accepted_fraction=len(a)/len(g),
        wrong_phase=g.phase_wrong.sum(),wrong_gx=g.gx_wrong.sum(),wrong_vector=g.vector_wrong.sum(),
        wrong_joint=g.joint_wrong.sum(),correct_joint=g.correct_accept.sum(),wrong_joint_all=g.joint_wrong.mean(),
        wrong_joint_accepted=a.joint_wrong.mean(),wrong_phase_accepted=a.phase_wrong.mean(),wrong_phase_all=g.phase_wrong.mean(),
        phase_mae=g.measurement_error_rad.mean(),accepted_phase_mae=a.measurement_error_rad.mean(),
        phase_rmse=g.phase_rmse_rad.mean(),accepted_phase_rmse=a.phase_rmse_rad.mean(),
        vector_rmse=g.gradient_rmse_rad_per_pixel.mean(),accepted_vector_rmse=a.gradient_rmse_rad_per_pixel.mean(),
        gx_mae=g.gx_error.mean(),accepted_gx_mae=a.gx_error.mean(),
        phase_coverage=g.phase_covered.mean(),accepted_phase_coverage=a.phase_covered.mean(),
        gx_coverage=g.gx_covered.mean(),accepted_gx_coverage=a.gx_covered.mean(),
        phase_width=g.phase_width.mean(),accepted_phase_width=a.phase_width.mean(),
        gx_width=g.gx_width.mean(),accepted_gx_width=a.gx_width.mean(),
        frames=g.total_frames.sum(),mean_frames=g.total_frames.mean(),object_frames=g.object_frames.sum(),
        reference_frames=g.reference_frames.sum(),utility=(g.correct_accept.sum()-2*g.joint_wrong.sum())/len(g)))


def execute(split,out,workers=3):
    from concurrent.futures import ProcessPoolExecutor
    out=Path(out);out.mkdir(parents=True,exist_ok=True)
    if split=='validation':
        panels=[('public_validation',100)]+[('development',317201600+10*i) for i in range(8)]
    else:
        freeze=Path(__file__).resolve().parents[1]/'policy.txt'
        digest=freeze.read_text().split()[0]
        assert hashlib.sha256(Path(__file__).with_name('policy.py').read_bytes()).hexdigest()==digest
        base=1_000_000_000+int(digest[:6],16)
        panels=[('public_test',10000)]+[('confirmation',base+10*i) for i in range(16)]
    specs=[(start+i,i,p,group) for p,(group,start) in enumerate(panels) for i in range(6)]
    with ProcessPoolExecutor(workers) as pool:
        results=list(pool.map(one,specs))
    cases=pd.DataFrame([r for c,_ in results for r in c])
    traces=pd.DataFrame([r for _,tr in results for r in tr])
    # Cost-matched, scene-blind fixed schedule conditional on the panel's frame total.
    # Permute the observed multiset among cases. Average over all permutations exactly
    # by reporting every cyclic rotation of a seeded shuffle (one of each budget per scene).
    fixed=[]
    for (_,world),frame in cases.groupby(['panel','world']):
        sched=frame[frame.arm=='poisson'].sort_values('seed').n.to_numpy()
        sched=np.random.default_rng(18071).permutation(sched)
        for offset in range(6):
            for seed,n in zip(sorted(frame.seed.unique()),np.roll(sched,offset)):
                row=frame[(frame.seed==seed)&(frame.arm=='fixed'+str(n))].iloc[0].to_dict()
                row.update(arm='budget_matched',rotation=offset)
                fixed.append(row)
    control=pd.DataFrame(fixed)
    control.to_csv(out/'fixed-allocation-rotations.csv',index=False)
    for keys,path in [(['split','world','arm'],'summary.csv'),(['split','world','arm','regime'],'by-regime.csv')]:
        main=cases.groupby(keys).apply(summarize).reset_index()
        rotated=control.groupby(keys+['rotation']).apply(summarize).groupby(level=list(range(len(keys)))).mean().reset_index()
        pd.concat([main,rotated],ignore_index=True).to_csv(out/path,index=False)
    cases.to_csv(out/'cases.csv',index=False)
    traces.to_csv(out/'traces.csv',index=False)
    return cases,traces

if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('split',choices=['validation','test'])
    parser.add_argument('out')
    args=parser.parse_args()
    execute(args.split,args.out)
