"""Opens references and scores every arm. NumPy and SciPy only. Usage: python -E -B score.py"""
import json,hashlib,sys
from pathlib import Path
import numpy as np
from scipy.spatial import cKDTree
here=Path(__file__).resolve().parent;root=here.parent;inp=root/'identity'/'inputs'
sys.path[:0]=[str(root/'benchmark'/'study')];import matching
H=lambda p:hashlib.sha256(Path(p).read_bytes()).hexdigest()
for n,h in json.loads((here/'protocol.lock.json').read_text())['sha256'].items():assert H(here/n)==h,n
for n,h in json.loads((here/'detections.sha256.json').read_text()).items():assert H(here/'detections'/n)==h,n
ARMS=['raw','gauss_archived','gauss_first','median','wiener'];REF='gauss_first'
def rd(p):
    with np.load(p,allow_pickle=False) as v:return {k:v[k] for k in v.files}
def edges(xy):
    if len(xy)<2:return np.empty((0,2),int)
    d,ix=cKDTree(xy).query(xy,k=min(len(xy),5));out=set()
    for i in range(len(xy)):
        for dd,j in zip(d[i,1:],ix[i,1:]):
            if dd==d[i,1]:out.add((min(i,int(j)),max(i,int(j))))
    return np.array(sorted(out),int).reshape(-1,2)
def cohort(ds,check):
    det=rd(here/'detections'/(ds+'.npz'));ref=rd(inp/ds/'reference.npz');idx=json.loads((inp/ds/'index.json').read_text());saved=rd(inp/ds/'starter-assign.npz') if check else None
    n=len(idx);S={a:dict(tp=np.zeros(n),fp=np.zeros(n),fn=np.zeros(n),pos=np.zeros(n)) for a in ARMS};E=[];M={a:[] for a in ARMS};ER={a:[] for a in ARMS};IMG=[]
    for i in range(n):
        xy=ref['values'][ref['cut'][i]:ref['cut'][i+1]].astype(float);e=edges(xy);L=np.hypot(*(xy[e[:,0]]-xy[e[:,1]]).T) if len(e) else np.empty(0);IMG.append(np.full(len(e),i))
        for k,a in enumerate(ARMS):
            p=det[a][det[a+'_cut'][i]:det[a+'_cut'][i+1],:2];ix,dist=matching.match(p,xy,2.);asg=np.full(len(xy),-1);asg[ix[:,1]]=ix[:,0]
            if check and k<2:assert np.array_equal(asg,saved['values'][saved['cut'][i]:saved['cut'][i+1],k]),(ds,i,a)
            s=S[a];s['tp'][i]=len(ix);s['fp'][i]=len(p)-len(ix);s['fn'][i]=len(xy)-len(ix);s['pos'][i]=dist.sum()
            ok=(asg[e[:,0]]>=0)&(asg[e[:,1]]>=0) if len(e) else np.zeros(0,bool);er=np.full(len(e),np.nan)
            if ok.any():er[ok]=np.abs(np.hypot(*(p[asg[e[ok,0]]]-p[asg[e[ok,1]]]).T)-L[ok])
            M[a].append(ok);ER[a].append(er)
    g=np.array([r['group_id'] for r in idx]);img=np.concatenate(IMG)
    return dict(S=S,M={a:np.concatenate(M[a]) for a in ARMS},ER={a:np.concatenate(ER[a]) for a in ARMS},img=img,group=g,n=n)
def table(c):
    out={};allok=np.all([c['M'][a] for a in ARMS],0)
    for a in ARMS:
        s=c['S'][a];tp,fp,fn=s['tp'].sum(),s['fp'].sum(),s['fn'].sum();f1i=2*s['tp']/np.maximum(1,2*s['tp']+s['fp']+s['fn']);m=c['M'][a];r=c['M']['raw']
        out[a]=dict(precision=tp/max(1,tp+fp),recall=tp/max(1,tp+fn),f1=2*tp/max(1,2*tp+fp+fn),reliable_yield=float((f1i>=.8).mean()),missing=int(fn),extra=int(fp),position_error_px=s['pos'].sum()/max(1,tp),
            measurable=int(m.sum()),lost_vs_raw=int((r&~m).sum()),gained_vs_raw=int((~r&m).sum()),own_error_px=float(np.nanmean(c['ER'][a])) if m.any() else None,shared_error_px=float(c['ER'][a][allok].mean()) if allok.any() else None)
    out['_shared_pairs']=int(allok.sum());out['_reference_pairs']=int(len(allok));out['_images']=c['n'];return out
def show(tag,t):
    print('\n%s: %d images, %d reference spacings, %d measurable in every arm'%(tag,t['_images'],t['_reference_pairs'],t['_shared_pairs']))
    print('  %-15s %6s %6s %6s %6s %8s %8s %7s | %9s %7s %7s %8s %8s'%('arm','prec','recall','F1','yield','missing','extra','pos px','measurable','lost','gained','own err','shared'))
    for a in ARMS:
        r=t[a];print('  %-15s %6.3f %6.3f %6.3f %6.3f %8d %8d %7.3f | %9d %7d %7d %8.3f %8.3f'%(a,r['precision'],r['recall'],r['f1'],r['reliable_yield'],r['missing'],r['extra'],r['position_error_px'],r['measurable'],r['lost_vs_raw'],r['gained_vs_raw'],r['own_error_px'],r['shared_error_px']))
def compare(c,a,b,rng):
    """per group: measurable(a)-measurable(b); error difference on pairs measurable in both"""
    gs,inv=np.unique(c['group'],return_inverse=True);pg=inv[c['img']];both=c['M'][a]&c['M'][b]
    dm=np.bincount(pg,c['M'][a].astype(float)-c['M'][b],len(gs));se=np.bincount(pg[both],(c['ER'][a]-c['ER'][b])[both],len(gs));nb=np.bincount(pg[both],minlength=len(gs))
    bs=rng.integers(0,len(gs),(2000,len(gs)));bm=dm[bs].mean(1);be=se[bs].sum(1)/np.maximum(1,nb[bs].sum(1))
    return dict(measurable_per_group=float(dm.mean()),m_lo=float(np.percentile(bm,2.5)),m_hi=float(np.percentile(bm,97.5)),error_diff_px=float(se.sum()/max(1,nb.sum())),e_lo=float(np.percentile(be,2.5)),e_hi=float(np.percentile(be,97.5)),groups=int(len(gs)),pairs_both=int(nb.sum()))
report={}
cohort('dev',True);print('dev: raw and archived-Gaussian assignments equal the saved ones on all 1,152 images')
ex=cohort('experimental',True);t=table(ex);r,g=ex['M']['raw'],ex['M']['gauss_archived'];b=r&g
chk=dict(raw=int(r.sum()),gauss=int(g.sum()),shared=int(b.sum()),lost=int((r&~g).sum()),gained=int((~r&g).sum()),raw_err=round(float(ex['ER']['raw'][b].mean()),3),gauss_err=round(float(ex['ER']['gauss_archived'][b].mean()),3))
print('archive check on the ten frames:',chk);assert chk==dict(raw=482,gauss=455,shared=450,lost=32,gained=5,raw_err=0.374,gauss_err=0.222),chk
report['archive_check']=chk
cs={'synthetic (primary)':cohort('synthetic',False),'experimental (transfer)':ex,'wei (transfer)':cohort('wei',False)}
for tag,c in cs.items():
    t=table(c);show(tag,t);report[tag]={'table':t,'compare':{}};rng=np.random.default_rng(1180)
    print('  differences, 95%% interval over %s'%('parents' if 'synthetic' in tag else 'groups'))
    for a,b_ in(('median',REF),('wiener',REF),('gauss_archived',REF),('gauss_first','raw'),('median','raw'),('wiener','raw'),('gauss_archived','raw')):
        d=compare(c,a,b_,rng);d['more_measurable']=bool(d['m_lo']>0);d['error_not_worse']=bool(d['e_hi']<=.02);d['rule_met']=bool(d['more_measurable'] and d['error_not_worse']);report[tag]['compare'][a+' vs '+b_]=d
        print('    %-28s measurable %+8.2f [%+.2f, %+.2f]   error %+.4f [%+.4f, %+.4f] px   %s'%(a+' vs '+b_,d['measurable_per_group'],d['m_lo'],d['m_hi'],d['error_diff_px'],d['e_lo'],d['e_hi'],'RULE MET' if d['rule_met'] else ''))
(here/'results.json').write_text(json.dumps(report,indent=1,default=float))
