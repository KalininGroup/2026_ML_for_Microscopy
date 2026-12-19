"""Conditional inter-pattern intensity scaling; never changes HKL or ambiguity status."""
import argparse,csv,json,hashlib,math,os,statistics,sys
from pathlib import Path
from collections import defaultdict,Counter
from itertools import combinations
import numpy as np
from scipy.optimize import least_squares

def read(p):
    with p.open(encoding='utf-8-sig',newline='') as f:return list(csv.DictReader(f))
def sha(p):
    with p.open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def atomic(p,s):
    t=p.with_suffix(p.suffix+'.tmp');t.write_text(s,encoding='utf8');os.replace(t,p)
def dump(p,x):atomic(p,json.dumps(x,indent=2,allow_nan=False))
def table(p,rows,fields):
    t=p.with_suffix(p.suffix+'.tmp')
    with t.open('w',encoding='utf8',newline='') as f:
        w=csv.DictWriter(f,fieldnames=fields);w.writeheader();w.writerows(rows)
    os.replace(t,p)
def sound(kind):
    try:
        import winsound
        for hz in {'success':[900,1400],'warning':[650,650],'error':[350,350,350]}[kind]:winsound.Beep(hz,180)
    except (ImportError,OSError,RuntimeError):pass

def hkl(r):return tuple(int(r[k]) for k in 'hkl')
def split(h):
    # Invariant to the challenge's global pseudo-metric swap.
    k=min(h,(h[2],-h[1],h[0]));return int(hashlib.sha256(str(k).encode()).hexdigest()[:8],16)%4==0

def analyze(rows,min_shared=3,min_test=5,max_factor=5.):
    groups=defaultdict(dict);frames=sorted({int(r['frame']) for r in rows})
    for r in rows:
        f=int(r['frame']);h=hkl(r);I=float(r['I']);sig=float(r['sigma_bg'])
        if f in groups[h] or not(math.isfinite(I) and I>0 and math.isfinite(sig) and sig>0):raise ValueError('Duplicate or invalid observation')
        groups[h][f]=I
    pairs=defaultdict(list)
    for h,rs in groups.items():
        if split(h):continue
        for i,j in combinations(sorted(rs),2):pairs[i,j].append(math.log(rs[j]/rs[i]))
    edges=[(i,j,statistics.median(v),len(v)) for (i,j),v in sorted(pairs.items()) if len(v)>=min_shared]
    adj={f:set() for f in frames}
    for i,j,_,_ in edges:adj[i].add(j);adj[j].add(i)
    comps=[];seen=set()
    for f in frames:
        if f in seen:continue
        q=[f];seen.add(f);c=[]
        while q:
            i=q.pop();c.append(i)
            for j in adj[i]-seen:seen.add(j);q.append(j)
        comps.append(sorted(c))
    scales={};compid={};cstats=[];limit=math.log(max_factor)
    for cid,c in enumerate(comps,1):
        ix={f:i for i,f in enumerate(c)};ce=[e for e in edges if e[0] in ix];x=np.zeros(len(c));boundary=False
        if ce:
            A=np.zeros((len(ce),len(c)));b=np.zeros(len(ce));w=np.zeros(len(ce))
            for n,(i,j,y,k) in enumerate(ce):A[n,ix[j]]=1;A[n,ix[i]]=-1;b[n]=y;w[n]=math.sqrt(min(k,20))
            # Anchor one frame for identifiability; center in log space afterwards.
            fit=least_squares(lambda z:w*(A[:,1:]@z-b),np.zeros(len(c)-1),loss='soft_l1',f_scale=.3,bounds=(-2*limit,2*limit))
            x[1:]=fit.x;x-=x.mean();boundary=bool(np.max(abs(x))>limit or not fit.success)
        sf={f:float(math.exp(x[ix[f]])) for f in c};scales.update(sf);compid.update({f:cid for f in c})
        test=[]
        for h,rs in groups.items():
            if not split(h):continue
            vs=[(f,I) for f,I in rs.items() if f in ix]
            if len(vs)>1:test.append(vs)
        def metric(correct):
            num=den=0.;lr=[]
            for vs in test:
                vals=[I/(sf[f] if correct else 1.) for f,I in vs];m=statistics.mean(vals);num+=sum(abs(v-m) for v in vals);den+=sum(vals)
                lr.extend(abs(math.log(v/u)) for u,v in combinations(vals,2))
            return (num/den if den else None,statistics.median(lr) if lr else None)
        rb,lb=metric(False);ra,la=metric(True)
        # Diagnostic gate, not a proof of absolute or dynamical intensity accuracy.
        status='isolated' if len(c)==1 else 'scale_out_of_bounds' if boundary else 'insufficient_holdout' if len(test)<min_test else 'improved_holdout' if rb>0 and lb>0 and ra<.95*rb and la<.95*lb else 'no_holdout_improvement'
        cstats.append(dict(component=cid,frames=len(c),training_edges=len(ce),heldout_hkl=len(test),Rmerge_before=rb,Rmerge_after=ra,median_abs_log_ratio_before=lb,median_abs_log_ratio_after=la,status=status))
    status={c['component']:c['status'] for c in cstats}
    fs=[dict(frame=f,component=compid[f],scale=scales[f],status=status[compid[f]]) for f in frames]
    out=[]
    for r in rows:
        f=int(r['frame']);s=scales[f];cid=compid[f];ok=status[cid]=='improved_holdout'
        out.append(dict(**r,component=cid,scale=s,I_scaled_diagnostic=float(r['I'])/s,sigma_bg_scaled_diagnostic=float(r['sigma_bg'])/s,scale_status=status[cid],I_selected=float(r['I'])/s if ok else float(r['I']),sigma_bg_selected=float(r['sigma_bg'])/s if ok else float(r['sigma_bg']),split='holdout' if split(hkl(r)) else 'training'))
    return fs,cstats,out,dict(observations=len(rows),frames=len(frames),unique_hkl=len(groups),training_edges=len(edges),components=len(comps),isolated_frames=sum(len(c)==1 for c in comps),heldout_hkl=sum(c['heldout_hkl'] for c in cstats),improved_components=sum(c['status']=='improved_holdout' for c in cstats),frames_in_improved_components=sum(c['frames'] for c in cstats if c['status']=='improved_holdout'))

def selftest():
    rows=[dict(frame=f,h=h,k=1,l=0,I=(100+h)*s,sigma_bg=2) for h in range(1,101) for f,s in [(1,1),(2,2),(3,.7)]]
    fs,cs,rs,st=analyze(rows);assert st['improved_components']==1 and cs[0]['Rmerge_after']<1e-8
    assert abs(fs[1]['scale']/fs[0]['scale']-2)<1e-7
    assert analyze([])[3]['frames']==0
    assert analyze([dict(frame=1,h=1,k=1,l=1,I=1,sigma_bg=1)])[1][0]['status']=='isolated'
    # Fit training ratios that are contradicted in held-out observations.
    rows=[dict(frame=f,h=h,k=1,l=0,I=(100+h)*(s if not split((h,1,0)) else 1),sigma_bg=2) for h in range(1,101) for f,s in [(1,1),(2,2)]]
    assert analyze(rows)[3]['improved_components']==0

def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--results',default='results');p.add_argument('--min-shared',type=int,default=3);p.add_argument('--min-test',type=int,default=5);p.add_argument('--max-factor',type=float,default=5.);p.add_argument('--allow-partial',action='store_true');p.add_argument('--no-sound',action='store_true');a=p.parse_args()
    if a.min_shared<2 or a.min_test<2 or not math.isfinite(a.max_factor) or a.max_factor<=1:raise ValueError('Invalid settings')
    selftest();base=Path(a.results);prev=base/'step14';out=base/'step15';out.mkdir(exist_ok=True)
    paths={k:prev/k for k in ('manifest.json','hkl_export_summary.json','local_A_unmerged.csv','provisional_unmerged.csv')};hashes={k:sha(v) for k,v in paths.items()};old=json.loads(paths['hkl_export_summary.json'].read_text());m=json.loads(paths['manifest.json'].read_text());
    if old['pilot'] and not a.allow_partial:raise RuntimeError('Pilot: use --allow-partial for tests only')
    if m['inputs']['intensity']!=sha(base/'step13/integrated_reflections.csv'):raise RuntimeError('Step 13 changed; rerun Step 14')
    summary=dict(pilot=old['pilot'],variants={},warning='Conditional intensity scaling only; no A/B decisions, no new indexing. Separate components have independent scale gauges. Background-only sigma; no partiality or dynamical correction. Local A is not globally established. Local B is a global permutation, not independent evidence.',settings=vars(a))
    dash={}
    for name in ('local_A','provisional'):
        rows=read(paths[name+'_unmerged.csv']);assert len(rows)==old['variants'][name]['observations'],'Step 14 observation count mismatch'
        fs,cs,rs,st=analyze(rows,a.min_shared,a.min_test,a.max_factor);summary['variants'][name]=st;dash[name]=dict(components=cs,frames=fs)
        table(out/(name+'_frame_scales.csv'),fs,['frame','component','scale','status']);table(out/(name+'_components.csv'),cs,'component frames training_edges heldout_hkl Rmerge_before Rmerge_after median_abs_log_ratio_before median_abs_log_ratio_after status'.split())
        table(out/(name+'_scaled_observations.csv'),rs,list(rs[0]) if rs else 'frame filename source spot_id x_px y_px branch h k l I sigma_bg ambiguity_status component scale I_scaled_diagnostic sigma_bg_scaled_diagnostic scale_status I_selected sigma_bg_selected split'.split())
        print(name,st,flush=True)
    dump(out/'scaling_summary.json',summary);dump(out/'scaling_dashboard.json',dict(summary=summary,details=dash));dump(out/'manifest.json',dict(version='1.0',inputs=hashes,settings=vars(a)))
    atomic(out/'README.txt','Step 15: scale estimates from training HKL only, robust pairwise log ratios; 25% deterministic HKL holdout. Component-wise geometric mean scale = 1. Gate: >= minimum heldout HKL and both Rmerge and median absolute log ratio improve by >5%. Heuristic diagnostic, no statistical significance claimed. I_selected uses scaling only for components passing this gate. Do not merge across components; do not use this to decide A/B. No final structure HKL exported. Original values retained.\n')
    if not a.no_sound:sound('success' if summary['variants']['local_A']['improved_components'] else 'warning')
if __name__=='__main__':
    try:main()
    except Exception:
        if '--no-sound' not in sys.argv:sound('error')
        raise
