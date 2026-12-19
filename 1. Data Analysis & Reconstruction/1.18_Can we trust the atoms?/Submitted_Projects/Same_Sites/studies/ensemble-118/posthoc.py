"""After the registered run, with no rule: the ensemble detector on cohorts with reference positions. Columns are matched and spacings counted as in
method-118, whose scoring code is imported unchanged. Cohorts: the ten experimental frames and the Wei images (agreement with fitted references),
and the procedural test scenes of the ladder file, which the networks did not see in training.
Usage: python -E -B posthoc.py   (GPU). Writes posthoc.json."""
import json,sys,importlib.util
import numpy as np
import ens118 as E
M=E.ROOT/'method-118';sys.path.insert(0,str(M))
import common as C
s=importlib.util.spec_from_file_location('method118_score',M/'score.py');SC=importlib.util.module_from_spec(s);s.loader.exec_module(SC)
ARMS=('raw','starter','rule','ensemble','mean_only');C.ARMS=ARMS
ms=E.load(E.HERE/'weights-synthetic.pt');out={}
for which in('experimental','wei','synthetic','dev'):
    inp=E.ROOT/'identity'/'inputs'/which;im=C.rd(inp/'images.npz');ref=C.rd(inp/'reference.npz');n=len(im['shape']);D={a:[] for a in ARMS}
    for i in range(n):
        x=im['values'][im['cut'][i]:im['cut'][i+1]].reshape(im['shape'][i]).astype(float);maps=np.stack([E.norm(d) for d in E.apply(ms,x)]);A=E.arms(x,maps,*E.DET)
        D['raw'].append(np.asarray(A['raw'],float).reshape(-1,2));D['starter'].append(np.asarray(A['starter'],float).reshape(-1,2));D['rule'].append(C.find(x,1.,C.rule_cut(C.t_eq(x)))[0][:,:2])
        D['ensemble'].append(np.asarray(A['ensemble'],float).reshape(-1,2));D['mean_only'].append(np.asarray(A['mean_only'],float).reshape(-1,2))
    refs=[ref['values'][ref['cut'][i]:ref['cut'][i+1]].astype(float) for i in range(n)];S,NE,PE=SC.per_image(refs,lambda a,i:D[a][i]);t=SC.table(S,NE,PE)
    # paired with the starter: spacings both measure, and the error of each on those
    sh=0;es=0.;ee=0.
    for i,xy in enumerate(refs):
        e=SC.edges(xy)
        if not len(e):continue
        L=np.hypot(*(xy[e[:,0]]-xy[e[:,1]]).T);er={}
        for a in('starter','ensemble'):
            p=D[a][i];ix,_=SC.matching.match(p,xy,2.);asg=np.full(len(xy),-1);asg[ix[:,1]]=ix[:,0];ok=(asg[e[:,0]]>=0)&(asg[e[:,1]]>=0);v=np.full(len(e),np.nan)
            if ok.any():v[ok]=np.abs(np.hypot(*(p[asg[e[ok,0]]]-p[asg[e[ok,1]]]).T)-L[ok])
            er[a]=v
        b=np.isfinite(er['starter'])&np.isfinite(er['ensemble']);sh+=int(b.sum());es+=float(er['starter'][b].sum());ee+=float(er['ensemble'][b].sum())
    per=[dict(image=i,spacings=int(NE[i]),**{a:dict(measurable=int(S[a][i][3]),extra=int(S[a][i][1]),missing=int(S[a][i][2])) for a in ARMS}) for i in range(n)] if n<=10 else None
    out[which]=dict(table=t,shared_with_starter=dict(spacings=sh,starter_error_px=es/max(sh,1),ensemble_error_px=ee/max(sh,1)),per_image=per,note='run after the registered test; no rule')
    print(which,n,'images',t['_reference_spacings'],'spacings',{a:(t[a]['measurable'],round(t[a]['measurable_percent'],1),t[a]['extra'],t[a]['missing'],round(t[a]['f1'],4),round(t[a]['own_error_px'],3)) for a in ARMS},out[which]['shared_with_starter'],flush=True)
(E.HERE/'posthoc.json').write_text(json.dumps(out,indent=1))
