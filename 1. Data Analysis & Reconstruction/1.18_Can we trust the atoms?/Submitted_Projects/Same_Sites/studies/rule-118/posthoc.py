"""Post hoc, after count.py and control.py were read. Raw-arm sweep, agreement per cutoff, and the 15-versus-19 reconciliation.
Usage: python -E -B posthoc.py"""
import json,sys
from pathlib import Path
import numpy as np
from scipy.spatial import cKDTree
from scipy.ndimage import gaussian_filter
here=Path(__file__).resolve().parent;root=here.parent
sys.path.insert(0,str(root/'pairs'/'evidence'/'Learned'));sys.path.insert(0,str(root/'benchmark'/'study'));sys.path.insert(0,str(root/'trust-118'));import starter_fast as S,matching,trust118 as T
inp=root/'identity'/'inputs';det=root/'denoisers-118'/'detections'
def rd(p):
    with np.load(p,allow_pickle=False) as v:return {k:v[k] for k in v.files}
def edges(xy):
    if len(xy)<2:return []
    d,ix=cKDTree(xy).query(xy,k=min(len(xy),5));out=set()
    for i in range(len(xy)):
        for dd,j in zip(d[i,1:],ix[i,1:]):
            if dd==d[i,1]:out.add((min(i,int(j)),max(i,int(j))))
    return sorted(out)
GRID=(0.10,0.15,0.20,0.25,0.30);ARMS=[(a,t) for a in('raw','smoothed') for t in GRID];out={}
for ds in('experimental','synthetic'):
    im=rd(inp/ds/'images.npz');ref=rd(inp/ds/'reference.npz');acc={k:np.zeros(5) for k in ARMS};err={k:[] for k in ARMS};common={k:[] for k in ARMS}
    for i,shape in enumerate(im['shape']):
        x=im['values'][im['cut'][i]:im['cut'][i+1]].reshape(shape).astype(float);xy=ref['values'][ref['cut'][i]:ref['cut'][i+1]].astype(float);E=edges(xy);per={}
        for k in ARMS:
            p=S.predict(x,0. if k[0]=='raw' else 1.,4,k[1])['xy'];ix,_=matching.match(p,xy,2.);asg=np.full(len(xy),-1);asg[ix[:,1]]=ix[:,0]
            e=np.array([abs(np.hypot(*(p[asg[a]]-p[asg[b]]))-np.hypot(*(xy[a]-xy[b]))) if asg[a]>=0 and asg[b]>=0 else np.nan for a,b in E]);per[k]=e
            acc[k]+=[len(ix),len(p),len(xy),int(np.isfinite(e).sum()),len(E)];err[k].append(e[np.isfinite(e)])
        if E:
            ok=np.all([np.isfinite(per[k]) for k in ARMS],0)
            for k in ARMS:common[k].append(per[k][ok])
    rows=[];print('\n%s  (agreement in px: own measurable set | set measurable in all ten settings, n=%d)'%(ds,sum(len(v) for v in common[ARMS[0]])))
    for k in ARMS:
        v=acc[k];r=dict(arm=k[0],cutoff=k[1],precision=v[0]/max(1,v[1]),recall=v[0]/max(1,v[2]),measurable=v[3]/max(1,v[4]),extra=int(v[1]-v[0]),missing=int(v[2]-v[0]),agreement_own=float(np.concatenate(err[k]).mean()),agreement_common=float(np.concatenate(common[k]).mean()));rows.append(r)
        print('  %-8s %.2f  precision %.4f  recall %.4f  measurable %.4f  extra %6d  missing %6d  agreement %.4f | %.4f'%(k[0],k[1],r['precision'],r['recall'],r['measurable'],r['extra'],r['missing'],r['agreement_own'],r['agreement_common']))
    out[ds]=dict(sweep=rows,common_n=int(sum(len(v) for v in common[ARMS[0]])))
# reconciliation on the ten frames
ds='experimental';im=rd(inp/ds/'images.npz');ref=rd(inp/ds/'reference.npz');D=rd(det/(ds+'.npz'));s=rd(root/'trust-118'/'signals'/(ds+'.npz'));asg0=rd(inp/ds/'starter-assign.npz')
ev_lost=set();ev_back=set();tr_real=set();tr_rec=set();nonref=[]
for i in range(len(im['shape'])):
    xy=ref['values'][ref['cut'][i]:ref['cut'][i+1]].astype(float);E=edges(xy);A={}
    for a in('raw','gauss_archived','gauss_first'):
        p=D[a][D[a+'_cut'][i]:D[a+'_cut'][i+1],:2];ix,_=matching.match(p,xy,2.);g=np.full(len(xy),-1);g[ix[:,1]]=ix[:,0];A[a]=g
    for a,b in E:
        if A['raw'][a]>=0 and A['raw'][b]>=0 and not(A['gauss_archived'][a]>=0 and A['gauss_archived'][b]>=0):
            ev_lost.add((i,a,b))
            if A['gauss_first'][a]>=0 and A['gauss_first'][b]>=0:ev_back.add((i,a,b))
    raw=D['raw'][D['raw_cut'][i]:D['raw_cut'][i+1],:2];first=D['gauss_first'][D['gauss_first_cut'][i]:D['gauss_first_cut'][i+1],:2];lf=T.links(raw,first)
    a2=asg0['values'][ref['cut'][i]:ref['cut'][i+1]].astype(int);r2ref={int(r):k for k,r in enumerate(a2[:,0]) if r>=0};Es=set(E)
    for k in np.where(s['image']==i)[0]:
        if not((s['link'][k]<0).any() and s['length'][k]>1.0):continue
        i0,i1=int(s['e'][k,0]),int(s['e'][k,1]);p,q=r2ref.get(i0),r2ref.get(i1);rec=lf[i0]>=0 and lf[i1]>=0
        if p is not None and q is not None and (min(p,q),max(p,q)) in Es:
            key=(i,min(p,q),max(p,q));tr_real.add(key)
            if rec:tr_rec.add(key)
        elif rec:nonref.append(dict(frame=i+1,both_endpoints_reference_columns=bool(p is not None and q is not None)))
rec=dict(evidence_lost=len(ev_lost),evidence_returned=len(ev_back),trust_failures=len(tr_real),trust_recovered=len(tr_rec),same_lost_set=ev_lost==tr_real,lost_in_both_definitions=len(ev_lost&tr_real),
         returned_at_2px_not_1px=len(ev_back-tr_rec),recovered_at_1px_not_2px=len(tr_rec-ev_back),recovered_not_reference=nonref)
out['reconciliation']=rec;print('\nreconciliation on the ten frames:',json.dumps(rec))
(here/'posthoc.json').write_text(json.dumps(out,indent=1)+'\n')
