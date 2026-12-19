"""16C. Policy-side code gets the public setup, programme and sensor prefix only."""
from pathlib import Path as P
import sys,json,csv,time,hashlib
sys.path.insert(0,str(P(__file__).resolve().parent))
import numpy as np
from scipy.special import betaincinv,bdtr
import guard as g, rescan15 as a, guard16 as modal, decay16,features16 as feat, floor16
PLAN=json.loads((P(__file__).parent/'cool16.json').read_text())
SCORES=('fixed','nom_wait','nominal','slope30','NE','maximum','ridge16','physics16','decay30','decay60','decay_history','hybrid')
PRIOR=('command','NE_box','four','HF')
def safe(v):
    if isinstance(v,np.ndarray):return v.tolist()
    if isinstance(v,np.generic):return v.item()
    raise TypeError(type(v))
def serial(o):return json.loads(json.dumps(o,default=safe,allow_nan=False))
def shift(i):
    x=a.spec(i,PLAN['seed'])
    gen=np.random.default_rng(np.random.SeedSequence([PLAN['seed'],i,1702]))
    q=int(gen.integers(3,6))
    rise=gen.uniform(1.,15.,size=q)
    tim=np.r_[0,np.cumsum(gen.integers(18,116,size=q+1))]
    knots=np.stack((tim,np.r_[0.,rise,0.]),axis=1)
    x.update(profile=knots.tolist(),rate=(.95,1.05)[i%2],loads=np.full((6,3),(.95,1.05)[(i//2)%2]))
    return x
def data(q,m):
    p=np.asarray(q['profile'])
    r,c,y,b=a.readout(q,m)
    tr,mon=a.actual(r,c)
    assert np.exp(-(a.END+a.START)*r)@np.linalg.norm(c,axis=1)<1.-1e-7
    return p,r,c,y,b,tr,mon
def training(m,n,seed):
    for i in range(n):
        if i%32==0:g.live()
        p,r,c,y,b,tr,mon=data(a.spec(i,seed),m)
        yield p,y,b,tr,a.predict(m,p,y,b)['nominal']
def rank(n,m):
    ks=np.arange(1,n+1)
    alpha=PLAN['max_early_probability']
    p=bdtr(ks-1,n,alpha)
    valid=ks[p<=.05/m]
    k=int(valid[-1]);return k,float(p[k-1]*m)
def guarded(m,G,p,y,b,base,err=0.):
    det=modal.predict(G,p,y,b,error_K=err,details=True)
    E=G.carry[:len(y)]
    def carry(x):return E*np.minimum.accumulate(x/E)
    four=carry(np.min((y-b+err)*m['box'],axis=1))
    hf=np.minimum(four,base['command'])
    fixed=np.minimum(hf,carry(det['fixed_rate']))
    conflict=det['conflict']
    # Use this clock only within the declared box. Conflicts outside it require abstention.
    return dict(HF=hf,fixed_rate=np.where(conflict,np.inf,fixed),
        observer=np.where(conflict,np.inf,np.minimum(det['guard'],hf))),int(conflict.sum())
def pick(scores,lim):
    return {k:a.first(s,lim)for k,s in scores.items()}
def online(m,G,p,y,b,model):
    s=a.predict(m,p,y,b)
    f,conflict=guarded(m,G,p,y,b,s)
    v=dict(command=s['command'],NE_box=s['NE'],four=s['four'],**f)
    w=a.first_safe(s['nominal']);lag=30
    slope=np.full(len(y),1.e6)
    slope[lag:]=np.abs(y[lag:,-1]-y[:-lag,-1])/lag
    t=dict(fixed=-a.TICKS,nom_wait=w-a.TICKS,nominal=s['nominal'],slope30=slope,
           NE=s['empirical_NE'],maximum=s['empirical_max'])
    t.update(feat.predict(m,p,y,b,model,nominal=s['nominal']))
    t.update(decay16.predict(m,p,y,b))
    t['hybrid']=np.sqrt(np.maximum(t['ridge16'],0.)*np.maximum(f['observer'],0.))
    assert tuple(t)==SCORES and all(not np.isnan(x).any()for x in t.values())
    return v,t,conflict
def extrema(t,w):
    return np.array([np.min(x[:w])if w else np.inf for x in t.values()])
def trigger(t,k):
    ticks=np.flatnonzero(t<k)
    return int(ticks[0])if len(ticks)else a.END+1
def cuts(Z,n):
    k,alpha=rank(n,len(SCORES))
    thresholds=dict(zip(SCORES,np.partition(Z,k-1,axis=0)[k-1]))
    assert all(np.isfinite(s)for s in thresholds.values())
    return thresholds,k,alpha
def actions(v,t,limits):
    d=pick(v,1.)
    q=trigger(t['NE'],np.nextafter(PLAN['prior_ne'],np.inf))
    d.update(fixed414=PLAN['prior_fixed'],empirical15=q,insurance15=min(a.END+1,q+1))
    for name in SCORES:
        u=trigger(t[name],limits[name])
        d['raw_'+name]=u
        d['cap_'+name]=min(u,d['observer'])
    return d
def ideal(m,q,p,r):
    u=q['rate']*(m['U'].T@(m['n'].S*np.r_[q['source'],[1.]*4]))*a.terminal(p,r)
    z=floor16.mechanical_floor(m,r,u,details=False)
    return z['first_safe_s'],z['certified_upper_nm'],z['witness_lower_nm']
def tests(i,q,m,G,model,limits,stress):
    p,r,c,y,b,tr,mon=data(q,m)
    tic=time.perf_counter()
    v,t,fail=online(m,G,p,y,b,model)
    d=actions(v,t,limits)
    batch=time.perf_counter()-tic
    if stress:
        noise=.001*np.sin(.037*a.TICKS[:,None]+np.arange(4)+i)
        s=a.predict(m,p,y+noise,b)
        noisy,con=guarded(m,G,p,y+noise,b,s,.001)
        d.update({'noise_'+k:w for k,w in pick(noisy,1.).items()})
        fail+=con
    true=a.first_safe(tr);lo,hi,lower=ideal(m,q,p,r)
    evidence=dict(i=i,duration_s=int(p[-1,0]),oracle=true,box=lo,box_upper=hi,preceding_witness=lower,
       monotone=int(mon),conflicts=fail,batch_s=batch,release_excess=float('-inf'))
    d.update(mechanics_floor=lo,oracle=true)
    err={}
    for name,u in d.items():
        err[name]=np.nan if u>a.END else float(tr[u]if mon else a.exact(r,c,u))
        if name in v and u<=a.END:
            evidence['release_excess']=max(evidence['release_excess'],float(err[name]-v[name][u]))
    # Direct raster cross-check at the first 12 assessed crossings of each panel.
    gap=0.
    if i%4096<12 or (i-PLAN['setup']-PLAN['calibrate'])%4096<12:
        for w in [true,max(true-1,0),d['observer']]:
            if w<=a.END:
                z=a.exact(r,c,w)
                if mon:gap=max(gap,abs(z-tr[w]))
                else:assert (z>1.)==(tr[w]>1.)
    evidence['direct_gap_nm']=gap
    return evidence,d,err
def cal(n,offset,m,G,model):
    Z=[]
    for i in range(offset,offset+n):
        if i%32==0:g.live()
        if i%128==0:print('cal',i-offset,n,round(g.cpu(),2),flush=True)
        p,r,c,y,b,tr,mon=data(a.spec(i,PLAN['seed']),m)
        v,t,ff=online(m,G,p,y,b,model)
        Z.append(extrema(t,a.first_safe(tr)))
    return np.stack(Z)
def upper(k,n,alpha=.05):return 1. if k>=n else float(betaincinv(k+1,n-k,1-alpha))
def stats(d,errors,pre,truth,names):
    n=len(d);miss=d>a.END
    bad=miss|(d<truth[:,None])|(errors>1.)
    w=np.minimum(a.END,d)
    duration=w+pre[:,None]+256
    tally=[]
    for j,name in enumerate(names):
        count=int(bad[:,j].sum());val=errors[:,j]
        tally.append(dict(method=name,n=n,mean_wait_s=float(w[:,j].mean()),
           p95_s=int(np.quantile(w[:,j],.95,method='higher')),max_s=int(w[:,j].max()),
           fail=count,deferred=int(miss[:,j].sum()),upper95=upper(count,n),
           upper_family=(upper(count,n,.05/len(SCORES))if name.startswith('cap_')else ''),
           worst_nm=float(np.nanmax(val)) if np.isfinite(val).any()else '',
           overrun_s=int((truth-w[:,j]).max().clip(0)),valid_per_hr=float(3600*(n-count)/duration[:,j].sum())))
    return tally,w,duration,bad
def compare(names,duration,bad,w,pre,draws,seed,live):
    rng=np.random.default_rng(seed)
    n=len(w);W=[];V=[];A=np.column_stack((w,(~bad).astype(float),pre));k=len(names)
    for i in range(0,draws,128):
        live()
        b=rng.multinomial(n,np.full(n,1/n),size=min(128,draws-i))
        sample=b@A/n;wt=sample[:,:k];W.append(wt);V.append(3600*sample[:,k:2*k]/(wt+sample[:,[-1]]+256))
    W=np.concatenate(W);V=np.concatenate(V)
    comparison=[]
    def ci(x):return list(map(float,np.quantile(x,[.025,.975])))
    for cand,ref in [('observer',PRIOR),('observer',('fixed_rate',)),('observer',('mechanics_floor',)),
                     ('observer',('empirical15',)),('observer',('cap_NE',)),('cap_hybrid',tuple('cap_'+k for k in SCORES if k!='hybrid')),
                     ('cap_hybrid',('observer',)),('cap_hybrid',('insurance15',)),('cap_ridge16',('cap_NE',)),('cap_NE',('observer',))]:
        j=names.index(cand);ix=[names.index(r)for r in ref]
        f=min(ix,key=lambda a:w[:,a].mean())
        rate=3600*(~bad).sum(0)/duration.sum(0);adv=w[:,f]-w[:,j]
        lo,hi=ci(W[:,ix].min(1)-W[:,j])
        vl,vh=ci(V[:,j]-V[:,ix].max(1))
        risk=upper(int(bad[:,j].sum()),n,.05/len(SCORES))
        comparison.append(dict(candidate=cand,fastest=names[f],refs=' '.join(ref),faster=int((adv>0).sum()),
           ties=int((adv==0).sum()),slower=int((adv<0).sum()),seconds=float(adv.mean()),lo95=lo,hi95=hi,
           valid_gain_per_hr=float(rate[j]-rate[ix].max()),gain_lo=vl,gain_hi=vh,
           empirical_risk_gate=bool(risk<=.01 and bad[:,j].sum()<=bad[:,f].sum() and not np.any(w[:,j]>a.END)),
           over_five=bool(lo>5.)))
    return comparison
def panel(offset,n,m,G,model,limits,stress):
    tag='shift'if stress else 'test'
    out=g.OUT;rows=[];dec=[];errors=[]
    with (out/(tag+'-inputs.jsonl')).open('x')as f:
        for i in range(offset,offset+n):
            if i%32==0:g.live()
            if i%128==0:print(tag,i-offset,n,round(g.cpu(),2),flush=True)
            q=shift(i)if stress else a.spec(i,PLAN['seed'])
            print(json.dumps(q,default=safe,separators=(',',':')),file=f)
            e,d,b=tests(i,q,m,G,model,limits,stress);rows.append(e);dec.append(d);errors.append(b)
    g.live()
    names=list(dec[0]);pre=np.array([v['duration_s']for v in rows])
    truth=np.array([v['oracle']for v in rows])
    mat=np.array([list(r.values())for r in dec],dtype='i4');err=np.array([list(r.values())for r in errors])
    g.table(out/(tag+'-audit.csv'),rows)
    g.table(out/(tag+'-waits.csv'),[dict(i=r['i'],**u)for r,u in zip(rows,dec)])
    tally,w,duration,bad=stats(mat,err,pre,truth,names)
    g.table(out/(tag+'-outcomes.csv'),tally)
    g.to_npz(out/(tag+'-results.npz'),names=np.array(names),wait=mat,errors_nm=err,invalid=bad,duration_s=duration)
    prior=w[:,names.index('HF')];floor=w[:,names.index('mechanics_floor')]
    obs=w[:,names.index('observer')];ear=w[:,names.index('empirical15')]
    direct=dict(failed_conflicts=int(sum(x['conflicts']>0 for x in rows)),nonmonotone=sum(1-x['monotone']for x in rows),
     largest_release_excess=max(v['release_excess']for v in rows),max_batch_s=max(v['batch_s']for v in rows),
     max_direct_gap_nm=max(v['direct_gap_nm']for v in rows),
     oracle_gap=float((floor-truth).mean()),earlier_physical_gap=float((prior-ear).mean()),
     identified80_s=float(np.maximum(prior-np.maximum(floor,80),0).mean()),
     max_conditional_gain_s=float((prior-floor).mean()),observer_overhead=float((obs-floor).mean()),
     earliest_box=int(floor.min()),at_floor=int((floor==obs).sum()),below_floor=int((obs<floor).sum()))
    sha=out/(tag+'-actions.sha256')
    g.seal(sha,[f for f in out.glob(tag+'-*')if f!=sha])
    if not stress:
        c=compare(names,duration,bad,w,pre,PLAN['bootstrap'],PLAN['bseed'],g.live)
        g.table(out/'comparison.csv',c)
        direct['conditional_pass']=bool(c[0]['over_five'] and not bad[:,names.index('observer')].any()
             and direct['largest_release_excess']<=1e-8 and not direct['below_floor'] and not direct['failed_conflicts'])
        direct['hybrid_pass']=bool(c[5]['over_five']and c[5]['empirical_risk_gate']and c[5]['gain_lo']>0 and
            mat[:,names.index('cap_hybrid')].max()<=a.END)
    return direct
def run():
    g.start('trial');out=g.OUT
    m=a.setup();G=modal.prepare(m);n=PLAN['setup']
    mdl=feat.fit(m,training(m,n,PLAN['seed']))
    proof=floor16.corner_condition(m)
    g.save(out/'fit.json',serial(dict(fit=mdl,n=n,visibility=proof)))
    print('fit complete',n,g.cpu(),flush=True)
    Z=cal(PLAN['calibrate'],n,m,G,mdl)
    thresholds,k,err=cuts(Z,PLAN['calibrate'])
    g.to_npz(out/'calibration.npz',scores=np.array(SCORES),min_unsafe=Z)
    g.save(out/'rules.json',serial(dict(thresholds=thresholds,rank=k,alpha=err)))
    g.seal(out/'locked.sha256',[out/x for x in ['fit.json','calibration.npz','rules.json']])
    print('calibration locked',g.sha(out/'locked.sha256'),g.cpu(),flush=True)
    offset=n+PLAN['calibrate']
    primary=panel(offset,PLAN['test'],m,G,mdl,thresholds,False)
    print('primary closed',g.cpu(),flush=True)
    stress=panel(offset+PLAN['test'],PLAN['challenge'],m,G,mdl,thresholds,True)
    g.save(out/'summary.json',serial(dict(primary=primary,stress=stress)))
    for tag in ('locked','test-actions','shift-actions'):g.verify(out/(tag+'.sha256'))
    g.seal(out/'trial.sha256',[out/x for x in ('summary.json','locked.sha256','comparison.csv','test-actions.sha256','shift-actions.sha256')])
    g.live()
if __name__=='__main__':
    if sys.argv[1:]==['--check']:g.gate();print('16C study locked')
    else:run()
