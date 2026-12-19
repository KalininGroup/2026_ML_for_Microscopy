"""Counts the label-free rule on saved detections. See PROTOCOL.md. Usage: python -E -B count.py"""
import json,hashlib,sys
from pathlib import Path
import numpy as np
from scipy.spatial import cKDTree
here=Path(__file__).resolve().parent;root=here.parent
L=json.loads((here/'protocol.lock.json').read_text())
for n,h in L['sha256'].items():assert hashlib.sha256((here/n).read_bytes()).hexdigest()==h,n
sys.path.insert(0,str(root/'trust-118'));import trust118 as T
inp=root/'identity'/'inputs';sig=root/'trust-118'/'signals';det=root/'denoisers-118'/'detections'
SH=json.loads((root/'trust-118'/'shipped.json').read_text())
def rd(p):
    with np.load(p,allow_pickle=False) as v:return {k:v[k] for k in v.files}
def ref_edges(xy):   # copied from trust-118/evaluate.py
    if len(xy)<2:return set()
    d,ix=cKDTree(xy).query(xy,k=min(len(xy),5));out=set()
    for i in range(len(xy)):
        for dd,j in zip(d[i,1:],ix[i,1:]):
            if dd==d[i,1]:out.add((min(i,int(j)),max(i,int(j))))
    return out
def cohort(ds):
    s=rd(sig/(ds+'.npz'));ref=rd(inp/ds/'reference.npz');asg=rd(inp/ds/'starter-assign.npz');sv=rd(inp/ds/'starter.npz');D=rd(det/(ds+'.npz'))
    n=len(s['e']);real=np.zeros(n,bool);truth=np.full(n,np.nan);rec=np.zeros(n,bool);vfirst=np.full(n,np.nan);venh=np.full(n,np.nan)
    starts=np.searchsorted(s['image'],np.arange(len(s['nraw'])));ends=np.searchsorted(s['image'],np.arange(len(s['nraw'])),side='right')
    for i in range(len(s['nraw'])):
        raw=sv['raw'][sv['r'][i]:sv['r'][i+1],:2];assert np.array_equal(raw,D['raw'][D['raw_cut'][i]:D['raw_cut'][i+1],:2]),(ds,i)
        first=D['gauss_first'][D['gauss_first_cut'][i]:D['gauss_first_cut'][i+1],:2];arch=D['gauss_archived'][D['gauss_archived_cut'][i]:D['gauss_archived_cut'][i+1],:2]
        la=T.links(raw,arch);lf=T.links(raw,first);sl=slice(ref['cut'][i],ref['cut'][i+1]);xy=ref['values'][sl].astype(float);a=asg['values'][sl].astype(int)
        r2ref={int(r):k for k,r in enumerate(a[:,0]) if r>=0};E=ref_edges(xy)
        for k in range(starts[i],ends[i]):
            i0,i1=int(s['e'][k,0]),int(s['e'][k,1]);assert la[i0]==s['link'][k,0] and la[i1]==s['link'][k,1],(ds,i,k)
            if lf[i0]>=0 and lf[i1]>=0:rec[k]=True;vfirst[k]=np.hypot(*(first[lf[i0]]-first[lf[i1]]))
            if la[i0]>=0 and la[i1]>=0:venh[k]=np.hypot(*(arch[la[i0]]-arch[la[i1]]))
            p,q=r2ref.get(i0),r2ref.get(i1)
            if p is None or q is None:continue
            if (min(p,q),max(p,q)) in E:real[k]=True;truth[k]=np.hypot(*(xy[p]-xy[q]))
    cand=(s['link']<0).any(1)&(s['length']>1.0);kept=(s['link']>=0).all(1)&(s['length']>1.0)
    assert int(cand.sum())==SH[ds]['changed'] and int((cand&real).sum())==SH[ds]['real'],(ds,int(cand.sum()),int((cand&real).sum()))
    nm=np.array([float(x) if x not in('','None') else np.nan for x in s['nm']])
    return dict(cand=cand,kept=kept,real=real,rec=rec&cand,truth=truth,vfirst=vfirst,venh=venh,raw=s['length'],group=s['group'][s['image']],pm=nm[s['image']]*1000)
out={}
for ds in('synthetic','experimental','wei'):
    c=cohort(ds);ca,re,rc=c['cand'],c['real'],c['rec'];st=ca&~rc;sh=SH[ds]
    row=dict(candidates=int(ca.sum()),failures=int((ca&re).sum()),recovered=int(rc.sum()),recovered_failures=int((rc&re).sum()),recovered_not_reference=int((rc&~re).sum()),
             still_lost=int(st.sum()),still_lost_failures=int((st&re).sum()),still_lost_false_alarms=int((st&~re).sum()),
             tool=dict(warnings=sh['flagged'],caught=sh['flagged_real'],missed=sh['rejected_real'],false_alarms=sh['flagged']-sh['flagged_real']),
             warn_all=dict(warnings=sh['changed'],false_alarms=sh['changed']-sh['real']))
    row['recovered_share_failures']=row['recovered_failures']/max(1,row['recovered']);row['kept_pairs']=int(c['kept'].sum());row['kept_reference']=int((c['kept']&re).sum())
    if ds=='synthetic':
        g=c['group'];gs=np.unique(g);ix={u:np.where(g==u)[0] for u in gs};a=np.array([rc[ix[u]].sum() for u in gs]);b=np.array([(rc&re)[ix[u]].sum() for u in gs])
        rng=np.random.default_rng(118);B=rng.integers(0,len(gs),(2000,len(gs)));sh_=b[B].sum(1)/a[B].sum(1);row['recovered_share_ci']=[float(np.percentile(sh_,2.5)),float(np.percentile(sh_,97.5))];row['parents']=int(len(gs))
        m=rc&re;ef=np.abs(c['vfirst']-c['truth'])[m];er=np.abs(c['raw']-c['truth'])[m];k=c['kept']&re;ek=np.abs(c['venh']-c['truth'])[k];ekr=np.abs(c['raw']-c['truth'])[k];s2=st&re;es=np.abs(c['raw']-c['truth'])[s2]
        row['error_px']=dict(recovered_filtered_first=dict(mean=float(ef.mean()),median=float(np.median(ef))),recovered_raw_fallback=dict(mean=float(er.mean()),median=float(np.median(er))),
            kept_smoothed=dict(mean=float(ek.mean()),median=float(np.median(ek))),kept_raw=dict(mean=float(ekr.mean()),median=float(np.median(ekr))),still_lost_raw_fallback=dict(mean=float(es.mean()),median=float(np.median(es))),n=dict(recovered=int(m.sum()),kept=int(k.sum()),still_lost=int(s2.sum())))
        d=np.array([(ef[np.isin(np.where(m)[0],ix[u])]-er[np.isin(np.where(m)[0],ix[u])]).sum() for u in gs]) if False else None
    out[ds]=row
    print('\n%s: %d candidates, %d failures'%(ds,row['candidates'],row['failures']))
    print('  recovered   %7d  failures %6d  not a reference spacing %6d  share %.3f %s'%(row['recovered'],row['recovered_failures'],row['recovered_not_reference'],row['recovered_share_failures'],row.get('recovered_share_ci','')))
    print('  still lost  %7d  failures %6d  false alarms %6d'%(row['still_lost'],row['still_lost_failures'],row['still_lost_false_alarms']))
    print('  shipped tool warnings %d caught %d missed %d false alarms %d | warn on all: false alarms %d'%(*row['tool'].values(),row['warn_all']['false_alarms']))
    if 'error_px' in row:
        for k,v in row['error_px'].items():print('   ',k,v)
(here/'counts.json').write_text(json.dumps(out,indent=1)+'\n')
