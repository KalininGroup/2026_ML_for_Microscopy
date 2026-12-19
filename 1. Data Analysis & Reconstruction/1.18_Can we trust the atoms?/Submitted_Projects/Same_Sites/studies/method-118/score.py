"""Opens the references and scores every arm. Usage: python -E -B score.py [cohort]
With no argument it scores the new images (the registered test). With experimental, wei or dev it detects and scores a cohort
that earlier studies had scored already, for the secondary table."""
import json,hashlib,sys
from pathlib import Path
import numpy as np
from scipy.spatial import cKDTree
import common as C
import matching
H=lambda p:hashlib.sha256(Path(p).read_bytes()).hexdigest()
for n,h in json.loads((C.here/'protocol.lock.json').read_text())['files'].items():assert H(C.here/n)==h,n
def edges(xy):
    if len(xy)<2:return np.empty((0,2),int)
    d,ix=cKDTree(xy).query(xy,k=min(len(xy),5));out=set()
    for i in range(len(xy)):
        for dd,j in zip(d[i,1:],ix[i,1:]):
            if dd==d[i,1]:out.add((min(i,int(j)),max(i,int(j))))
    return np.array(sorted(out),int).reshape(-1,2)
def per_image(refs,get):
    """per image and arm: tp, fp, fn, measurable spacings; per image: spacings; per image and arm pair with the rule: shared spacings and summed error difference"""
    n=len(refs);A=C.ARMS;S={a:np.zeros((n,4)) for a in A};NE=np.zeros(n);PE={a:np.zeros((n,3)) for a in A}
    for i,xy in enumerate(refs):
        e=edges(xy);L=np.hypot(*(xy[e[:,0]]-xy[e[:,1]]).T) if len(e) else np.empty(0);NE[i]=len(e);ok={};er={}
        for a in A:
            p=get(a,i)[:,:2];ix,_=matching.match(p,xy,2.);asg=np.full(len(xy),-1);asg[ix[:,1]]=ix[:,0]
            ok[a]=(asg[e[:,0]]>=0)&(asg[e[:,1]]>=0) if len(e) else np.zeros(0,bool);er[a]=np.zeros(len(e))
            if ok[a].any():er[a][ok[a]]=np.abs(np.hypot(*(p[asg[e[ok[a],0]]]-p[asg[e[ok[a],1]]]).T)-L[ok[a]])
            S[a][i]=(len(ix),len(p)-len(ix),len(xy)-len(ix),ok[a].sum())
        for a in A:
            b=ok['rule']&ok[a];PE[a][i]=(b.sum(),(er['rule']-er[a])[b].sum(),er[a][ok[a]].sum())
    return S,NE,PE
def f1(s):return 2*s[0]/max(1.,2*s[0]+s[1]+s[2])
def table(S,NE,PE,sel=None):
    sel=slice(None) if sel is None else sel;out={}
    for a in C.ARMS:
        s=S[a][sel].sum(0);out[a]=dict(precision=s[0]/max(1.,s[0]+s[1]),recall=s[0]/max(1.,s[0]+s[2]),f1=f1(s),missing=int(s[2]),extra=int(s[1]),measurable=int(s[3]),measurable_percent=100*s[3]/max(1.,NE[sel].sum()),own_error_px=PE[a][sel][:,2].sum()/max(1.,s[3]))
    out['_images']=int(len(NE[sel]));out['_reference_spacings']=int(NE[sel].sum());return out
def diffs(S,NE,PE,b,idx=None):
    r=S['rule'] if idx is None else S['rule'][idx];o=S[b] if idx is None else S[b][idx];ne=NE if idx is None else NE[idx];pe=PE[b] if idx is None else PE[b][idx]
    if r.ndim==2:r,o,ne,pe=r.sum(0),o.sum(0),ne.sum(),pe.sum(0)
    else:r,o,ne,pe=r.sum(1),o.sum(1),ne.sum(1),pe.sum(1)
    F=lambda s:2*s[...,0]/np.maximum(1.,2*s[...,0]+s[...,1]+s[...,2])
    return 100*(r[...,3]-o[...,3])/np.maximum(1.,ne),F(r)-F(o),pe[...,1]/np.maximum(1.,pe[...,0])
def compare(S,NE,PE,b,seed=118,B=10000):
    d=diffs(S,NE,PE,b);rng=np.random.default_rng(seed);n=len(NE);bs=[[],[],[]]
    for _ in range(B//250):
        k=diffs(S,NE,PE,b,rng.integers(0,n,(250,n)))
        for j in range(3):bs[j].append(k[j])
    q=[np.percentile(np.concatenate(x),[2.5,97.5]) for x in bs]
    return dict(D1_measurable_points=float(d[0]),D1_lo=float(q[0][0]),D1_hi=float(q[0][1]),D2_f1=float(d[1]),D2_lo=float(q[1][0]),D2_hi=float(q[1][1]),D3_error_px=float(d[2]),D3_lo=float(q[2][0]),D3_hi=float(q[2][1]),shared_spacings=int(PE[b][:,0].sum()))
def report(S,NE,PE):
    out={'table':table(S,NE,PE),'rule_minus':{b:compare(S,NE,PE,b) for b in('starter','raw','first','tuned')}};return out
if __name__=='__main__':
    which=sys.argv[1] if len(sys.argv)>1 else 'new';tuned=json.loads((C.here/'pilot.json').read_text())['tuned_cutoff']
    if which=='new':
        for n,h in json.loads((C.here/'detections.sha256.json').read_text()).items():assert H(C.here/n)==h,n
        det=C.rd(C.here/'detections.npz');ref=C.rd(C.here/'reference.npz');idx=json.loads((C.here/'index.json').read_text());n=len(idx)
        refs=[ref['values'][ref['cut'][i]:ref['cut'][i+1]].astype(float) for i in range(n)];get=lambda a,i:det[a][det[a+'_cut'][i]:det[a+'_cut'][i+1]]
        S,NE,PE=per_image(refs,get);R=report(S,NE,PE);c=R['rule_minus']['starter'];teq=det['t_eq']
        R['decision']=dict(D1_at_least_1_point_and_lower_limit_above_zero=bool(c['D1_measurable_points']>=1. and c['D1_lo']>0),D2_lower_limit_at_least_minus_0p002=bool(c['D2_lo']>=-.002),D3_upper_limit_at_most_0p02=bool(c['D3_hi']<=.02))
        R['decision']['rule_beats_starter_as_shipped']=bool(all(R['decision'].values()))
        R['t_eq']=dict(median=float(np.median(teq)),p5=float(np.percentile(teq,5)),p95=float(np.percentile(teq,95)),below_025=int((teq<.25).sum()),not_positive_or_not_finite=int((~np.isfinite(teq)|(teq<=0)).sum()),images=n)
        nv=np.array([np.nan if r['noise_value'] is None else r['noise_value'] for r in idx])
        if np.isfinite(nv).all():
            order=np.argsort(nv,kind='stable');R['noise_thirds']={}
            for k,name in enumerate(('lowest','middle','highest')):
                s=np.sort(order[k*n//3:(k+1)*n//3]);t=table(S,NE,PE,s);d=diffs({a:S[a][s] for a in S},NE[s],{a:PE[a][s] for a in PE},'starter')
                R['noise_thirds'][name]=dict(images=int(len(s)),noise_value_min=float(nv[s].min()),noise_value_max=float(nv[s].max()),starter=t['starter'],rule=t['rule'],D1=float(d[0]),D2=float(d[1]),D3=float(d[2]))
        R['tuned_cutoff']=tuned;(C.here/'results.json').write_text(json.dumps(R,indent=1));print(json.dumps(R['table'],indent=1)[:1800]);print(c);print(R['decision'])
    else:
        inp=C.root/'identity'/'inputs'/which;im=C.rd(inp/'images.npz');ref=C.rd(inp/'reference.npz');n=len(im['shape']);D={a:[] for a in C.ARMS};teq=[]
        for i in range(n):
            d,t,_=C.arms(im['values'][im['cut'][i]:im['cut'][i+1]].reshape(im['shape'][i]).astype(float),tuned);teq.append(t)
            for a in C.ARMS:D[a].append(d[a])
        refs=[ref['values'][ref['cut'][i]:ref['cut'][i+1]].astype(float) for i in range(n)];S,NE,PE=per_image(refs,lambda a,i:D[a][i]);t=table(S,NE,PE);d=diffs(S,NE,PE,'starter')
        out=dict(table=t,rule_minus_starter=dict(D1=float(d[0]),D2=float(d[1]),D3=float(d[2])),t_eq_median=float(np.median(teq)),t_eq_below_025=int((np.array(teq)<.25).sum()),note='scored before by earlier studies; not part of the registered test')
        p=C.here/'known.json';K=json.loads(p.read_text()) if p.exists() else {};K[which]=out;p.write_text(json.dumps(K,indent=1));print(which,{a:(t[a]['measurable'],t[a]['extra'],round(t[a]['f1'],4)) for a in C.ARMS},out['rule_minus_starter'])
