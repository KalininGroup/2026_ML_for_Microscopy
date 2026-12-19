"""Usage: python -E -B tally.py   Scores detections.npz against the fitted references and writes results.json. NumPy and SciPy only."""
import sys,json
from pathlib import Path
import numpy as np
from scipy.spatial import cKDTree
here=Path(__file__).resolve().parent;root=here.parent;sys.path.insert(0,str(root/'benchmark'/'study'))
import matching
ARMS=('starter','old','old_no_vote','wide','wide_no_vote');B=10000
def rd(p):
    with np.load(p,allow_pickle=False) as v:return {k:v[k] for k in v.files}
def edges(xy):
    """reference nearest-neighbour spacings, as in method-118/score.py"""
    if len(xy)<2:return np.empty((0,2),int)
    d,ix=cKDTree(xy).query(xy,k=min(len(xy),5));out=set()
    for i in range(len(xy)):
        for dd,j in zip(d[i,1:],ix[i,1:]):
            if dd==d[i,1]:out.add((min(i,int(j)),max(i,int(j))))
    return np.array(sorted(out),int).reshape(-1,2)
def per_image(which,det):
    """per arm and image: matched columns, extra detections, missing columns, measurable spacings, summed spacing error; per image: reference spacings, median spacing"""
    ref=rd(root/'identity'/'inputs'/which/'reference.npz');n=len(ref['cut'])-1;S={a:np.zeros((n,5)) for a in ARMS};NE=np.zeros(n);SP=np.full(n,np.nan)
    for i in range(n):
        xy=ref['values'][ref['cut'][i]:ref['cut'][i+1]].astype(float);e=edges(xy);NE[i]=len(e);L=np.hypot(*(xy[e[:,0]]-xy[e[:,1]]).T) if len(e) else np.empty(0)
        if len(xy)>2:SP[i]=np.median(cKDTree(xy).query(xy,k=2)[0][:,1])
        for a in ARMS:
            c=det['%s_%s_cut'%(which,a)];p=det['%s_%s'%(which,a)][c[i]:c[i+1]];ix,_=matching.match(p,xy,2.);asg=np.full(len(xy),-1);asg[ix[:,1]]=ix[:,0]
            ok=(asg[e[:,0]]>=0)&(asg[e[:,1]]>=0) if len(e) else np.zeros(0,bool);err=np.abs(np.hypot(*(p[asg[e[ok,0]]]-p[asg[e[ok,1]]]).T)-L[ok]).sum() if ok.any() else 0.
            S[a][i]=(len(ix),len(p)-len(ix),len(xy)-len(ix),ok.sum(),err)
    return S,NE,SP
def row(s,ne):return dict(measurable=int(s[3]),measurable_percent=float(100*s[3]/max(ne,1)),extra=int(s[1]),missing=int(s[2]),f1=float(2*s[0]/max(1.,2*s[0]+s[1]+s[2])),error_px=float(s[4]/max(s[3],1)))
def stats(a,b,ne):
    """a minus b from sums over images (last axis holds the five sums): points of spacings, mean spacing error, extra detections, F1"""
    f=lambda s:2*s[...,0]/np.maximum(1.,2*s[...,0]+s[...,1]+s[...,2])
    return 100*(a[...,3]-b[...,3])/np.maximum(ne,1),a[...,4]/np.maximum(a[...,3],1)-b[...,4]/np.maximum(b[...,3],1),a[...,1]-b[...,1],f(a)-f(b)
def compare(S,NE,x,y):
    d=stats(S[x].sum(0),S[y].sum(0),NE.sum());rng=np.random.default_rng(118);n=len(NE);bs=[[] for _ in d]
    for _ in range(B//250):
        idx=rng.integers(0,n,(250,n));k=stats(S[x][idx].sum(1),S[y][idx].sum(1),NE[idx].sum(1))
        for j in range(len(d)):bs[j].append(k[j])
    q=[[float(v) for v in np.percentile(np.concatenate(z),[2.5,97.5])] for z in bs]
    return {n:dict(diff=float(d[j]),ci=q[j]) for j,n in enumerate(('points','error_px','extra','f1'))}
def cohort(which,det):
    S,NE,SP=per_image(which,det);o=dict(images=len(NE),reference_spacings=int(NE.sum()),table={a:row(S[a].sum(0),NE.sum()) for a in ARMS},wide_minus_old=compare(S,NE,'wide','old'),wide_minus_starter=compare(S,NE,'wide','starter'))
    o['bands']=[dict(spacing_px=[lo,hi],images=int(m.sum()),reference_spacings=int(NE[m].sum()),**{a:round(float(100*S[a][m][:,3].sum()/max(NE[m].sum(),1)),1) for a in ARMS}) for lo,hi in((0,8.1),(8.1,14.3),(14.3,18),(18,22),(22,30),(30,999)) for m in [(SP>=lo)&(SP<hi)]]
    return o
if __name__=='__main__':
    det=rd(here/'detections.npz');res={c:cohort(c,det) for c in('wei','experimental')};w=res['wei'];a=w['wide_minus_old'];b=w['wide_minus_starter']
    res['verdict']=dict(r1_more_spacings=bool(a['points']['diff']>=3. and a['points']['ci'][0]>0),r1_error_not_higher=bool(a['error_px']['ci'][1]<=0),r1_f1_not_lower=bool(a['f1']['ci'][0]>=0),
        r2_more_spacings=bool(b['points']['diff']>=3. and b['points']['ci'][0]>0),r2_error_not_higher=bool(b['error_px']['ci'][1]<=0),r2_extra_not_more=bool(b['extra']['ci'][1]<=0))
    v=res['verdict'];v['r1_wide_beats_old']=bool(v['r1_more_spacings'] and v['r1_error_not_higher'] and v['r1_f1_not_lower']);v['r2_wide_beats_starter']=bool(v['r2_more_spacings'] and v['r2_error_not_higher'] and v['r2_extra_not_more'])
    (here/'results.json').write_text(json.dumps(res,indent=1))
    for c in('wei','experimental'):
        o=res[c];print(c,o['images'],o['reference_spacings'])
        for k,r in o['table'].items():print('  %-13s %6d %5.1f%% extra %6d f1 %.3f err %.3f'%(k,r['measurable'],r['measurable_percent'],r['extra'],r['f1'],r['error_px']))
        for k in('wide_minus_old','wide_minus_starter'):print('  ',k,{n:(round(x['diff'],4),[round(y,4) for y in x['ci']]) for n,x in o[k].items()})
        for bnd in o['bands']:print('  ',bnd)
    print(v)
