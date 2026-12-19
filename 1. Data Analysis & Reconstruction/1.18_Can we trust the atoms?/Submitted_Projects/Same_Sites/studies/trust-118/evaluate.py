"""Opens references, fits on the first dev half, scores every cohort. Usage: python -E -B evaluate.py"""
import json,hashlib
from pathlib import Path
import numpy as np
from scipy.spatial import cKDTree
here=Path(__file__).resolve().parent;inp=here.parent/'identity'/'inputs';sig=here/'signals'
seal=json.loads((here/'signals.sha256.json').read_text())
for n,h in seal.items():assert hashlib.sha256((sig/n).read_bytes()).hexdigest()==h,n
lock=json.loads((here/'protocol.lock.json').read_text())
for n,h in lock['sha256'].items():assert hashlib.sha256((here/n).read_bytes()).hexdigest()==h,n
def rd(p):
    with np.load(p,allow_pickle=False) as v:return {k:v[k] for k in v.files}
def ref_edges(xy):
    if len(xy)<2:return set()
    d,ix=cKDTree(xy).query(xy,k=min(len(xy),5));out=set()
    for i in range(len(xy)):
        for dd,j in zip(d[i,1:],ix[i,1:]):
            if dd==d[i,1]:out.add((min(i,int(j)),max(i,int(j))))
    return out
def cohort(ds):
    s=rd(sig/(ds+'.npz'));ref=rd(inp/ds/'reference.npz');asg=rd(inp/ds/'starter-assign.npz');assert np.array_equal(ref['cut'],asg['cut'])
    n=len(s['e']);real=np.zeros(n,bool);lost=np.zeros(n,bool);err=np.full(n,np.nan);cov=np.zeros(3,int);edges_by_img={}
    starts=np.searchsorted(s['image'],np.arange(len(s['nraw'])));ends=np.searchsorted(s['image'],np.arange(len(s['nraw'])),side='right')
    recover_key=[None]*n
    for i in range(len(s['nraw'])):
        sl=slice(ref['cut'][i],ref['cut'][i+1]);xy=ref['values'][sl].astype(float);a=asg['values'][sl].astype(int)
        assert a[:,0].max(initial=-1)<s['nraw'][i]
        r2ref={int(r):k for k,r in enumerate(a[:,0]) if r>=0};E=ref_edges(xy)
        cov+=[len(E),sum(a[p,0]>=0 and a[q,0]>=0 for p,q in E),sum(a[p,1]>=0 and a[q,1]>=0 for p,q in E)]
        for k in range(starts[i],ends[i]):
            p,q=r2ref.get(int(s['e'][k,0])),r2ref.get(int(s['e'][k,1]))
            if p is None or q is None:continue
            key=(min(p,q),max(p,q))
            if key in E:
                real[k]=True;lost[k]=a[p,1]<0 or a[q,1]<0;err[k]=abs(s['length'][k]-np.hypot(*(xy[p]-xy[q])))
    cand=(s['link']<0).any(1)&(s['length']>1.0)
    nm=np.array([float(x) if x not in('','None') else np.nan for x in s['nm']])
    return dict(X=s['X'][cand],real=real[cand],lost=lost[cand],err=err[cand],group=s['group'][s['image'][cand]],pm=nm[s['image'][cand]]*1000,coverage=cov,ncand=int(cand.sum()),npairs=n)
def fit(X,y,ridge=1.0):
    mu,sd=X.mean(0),X.std(0)+1e-12;Z=np.column_stack([(X-mu)/sd,np.ones(len(X))]);w=np.zeros(Z.shape[1]);R=np.eye(Z.shape[1])*ridge;R[-1,-1]=0
    for _ in range(50):
        p=1/(1+np.exp(-Z@w));g=Z.T@(p-y)+R@w;H=(Z*(p*(1-p))[:,None]).T@Z+R;step=np.linalg.solve(H,g);w-=step
        if np.abs(step).max()<1e-10:break
    return dict(mean=mu.tolist(),scale=sd.tolist(),weights=w[:-1].tolist(),bias=float(w[-1]))
def sc(X,m):return ((X-m['mean'])/np.array(m['scale']))@np.array(m['weights'])+m['bias']
def per_parent(score,c,tie):
    """returns dict parent -> (calls, real among calls, indices called)"""
    out={}
    for g in np.unique(c['group']):
        ix=np.flatnonzero(c['group']==g)
        if len(ix)<2:continue
        order=ix[np.lexsort((tie[ix],-score[ix]))];top=order[:len(ix)//2];out[g]=(len(top),int(c['real'][top].sum()),top)
    return out
rng=np.random.default_rng(118)
dev=cohort('dev');syn=cohort('synthetic');assert not set(dev['group'])&set(syn['group'])
parents=np.unique(dev['group']);perm=rng.permutation(len(parents));A=set(parents[perm[:len(parents)//2]]);inA=np.array([g in A for g in dev['group']])
m=fit(dev['X'][inA],dev['real'][inA].astype(float))
signs=[1.0 if dev['X'][inA][dev['real'][inA],k].mean()>=dev['X'][inA][~dev['real'][inA],k].mean() else -1.0 for k in range(4)]
m['threshold']=float(np.median(sc(dev['X'][inA],m)));m['signs']=signs;m['fit']='first half of dev parents, seed 118, ridge 1.0';(here/'model.json').write_text(json.dumps(m,indent=1))
names=['method','confidence','count difference','neighbour disagreement','cutoff margin','shuffle'];col={'confidence':0,'cutoff margin':1,'neighbour disagreement':2,'count difference':3}
report={'model':m,'cohorts':{}}
def run(tag,c,keep=None):
    if keep is not None:c={k:(v[keep] if isinstance(v,np.ndarray) and len(v)==len(keep) else v) for k,v in c.items()}
    tie=np.random.default_rng(118).permutation(len(c['real']));S={'method':sc(c['X'],m)}
    for nme,k in col.items():S[nme]=signs[k]*c['X'][:,k]
    S['shuffle']=np.random.default_rng(1180).random(len(c['real']))
    R={n:per_parent(S[n],c,tie) for n in names};gs=sorted(R['method']);rate={n:np.array([100*R[n][g][1]/R[n][g][0] for g in gs]) for n in names}
    out=dict(parents=len(gs),candidates=int(len(c['real'])),real=int(c['real'].sum()),real_lost_2px=int((c['real']&c['lost']).sum()),underpowered=bool(c['real'].sum()<200),rows={})
    bs=np.random.default_rng(11800).integers(0,len(gs),(2000,len(gs))) if len(gs)>1 else None
    for n in names:
        calls=sum(R[n][g][0] for g in gs);hit=sum(R[n][g][1] for g in gs);row=dict(per_parent=float(rate[n].mean()),pooled=100*hit/max(1,calls),calls=calls,real=hit)
        if n!='method' and bs is not None:
            d=rate['method']-rate[n];b=d[bs].mean(1);row.update(method_minus=float(d.mean()),lo=float(np.percentile(b,2.5)),hi=float(np.percentile(b,97.5)))
            row['method_better']=bool(d.mean()>=3 and row['lo']>0)
        out['rows'][n]=row
    top=np.concatenate([R['method'][g][2] for g in gs]) if gs else np.array([],int);rec=top[c['real'][top]&c['lost'][top]];e=c['err'][top[c['real'][top]]]
    out['recovered_lost_spacings']=int(len(rec));out['fallback_error_px']=dict(mean=float(np.nanmean(e)) if len(e) else None,median=float(np.nanmedian(e)) if len(e) else None)
    epm=(c['err']*c['pm'])[top[c['real'][top]]];out['fallback_error_pm_median']=float(np.nanmedian(epm)) if np.isfinite(epm).any() else None
    if 'coverage' in c:
        tot,rawc,enhc=map(int,c['coverage']);out['coverage']=dict(reference_spacings=tot,raw_only=rawc,enhanced_only=enhc,tool=enhc+int(len(rec)))
    report['cohorts'][tag]=out
    print('\n%s: %d parents, %d candidates, %d real (%d lost at 2 px)%s'%(tag,out['parents'],out['candidates'],out['real'],out['real_lost_2px'],'  UNDERPOWERED' if out['underpowered'] else ''))
    for n in names:
        r=out['rows'][n];print('  %-24s %6.2f per parent  %6.2f pooled'%(n,r['per_parent'],r['pooled'])+('   method minus %+6.2f [%+.2f, %+.2f] %s'%(r['method_minus'],r['lo'],r['hi'],'BETTER' if r['method_better'] else '') if 'method_minus' in r else ''))
    print('  recovered lost spacings %d; fallback error median %s px, %s pm; coverage %s'%(out['recovered_lost_spacings'],out['fallback_error_px']['median'],out['fallback_error_pm_median'],out.get('coverage')))
    return out
print('weights',dict(zip(('confidence','margin','disagreement','count difference'),np.round(m['weights'],3))),'signs',signs)
dv=dict(dev);cov=dv.pop('coverage');run('dev second half (fit check)',dv,~inA)
P=run('synthetic (primary, held out)',syn)
for ds in('wei','experimental','bfo','blur'):run(ds+' (transfer)',cohort(ds))
rows=P['rows'];base=['confidence','count difference','neighbour disagreement','cutoff margin'];report['superior_to_all_four']=bool(all(rows[b]['method_better'] for b in base))
best=max(base,key=lambda b:rows[b]['per_parent']);report['best_single_signal']=best
print('\nPRIMARY RULE: method better than all four baselines on held-out parents -> %s. Best single signal: %s (%.2f) against method %.2f'%(report['superior_to_all_four'],best,rows[best]['per_parent'],rows['method']['per_parent']))
(here/'results.json').write_text(json.dumps(report,indent=1,default=float))
