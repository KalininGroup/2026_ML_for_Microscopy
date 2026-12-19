"""Locked comparison of complete alarms at matched cost with held-out nominal cutoffs and a favorable comparator envelope."""
import numpy as np,csv,json
from scipy.stats import beta,binom
from pathlib import Path
def cp(k,n,tail,upper=False):
    k=np.asarray(k)
    if upper:return np.where(k>=n,1.,beta.ppf(1-tail,k+1,n-k))
    return np.where(k<=0,0.,beta.ppf(tail,k,n-k+1))
def bounds(c,r):
    # Valid one-sided 96% lower bound by subtracting upper and lower limits
    # on the discordant cases (Bonferroni, 2% each); no independence of pairs.
    n=len(c)
    gain=(c[:,None]&~r).sum(0);loss=(~c[:,None]&r).sum(0)
    return gain,loss,cp(gain,n,.02)-cp(loss,n,.02,True)
def slots(x,p):
    N,A,L,V,M=x['test'].shape
    assert (A,V,M)==(len(x['arms']),4,len(x['methods']))
    releases=x['release'].astype(float)+p['latency_s'];onset=x['onset'][:,None]
    assert np.max(releases[releases<999])<264
    flags=x['valid_cal']
    calibration=np.where(flags[:,:,None],np.where(x['release'][0][None,:,:,None]!=999,x['tune'],-np.inf).max(axis=2),np.inf)
    n=len(calibration)
    k=int(np.ceil((n+1)*(1.-p['fpr'])))-1
    cut=np.sort(calibration,axis=0)[k];assert np.isfinite(cut).all()
    J=A*M-1
    rank=next(r for r in range(1,n+1)if binom.sf(r-1,n,.05)<=.01/J)
    permissive=np.sort(calibration,axis=0)[-rank]
    assert np.all(permissive<cut)
    signal=x['test']
    rel=releases[:,:,None,:,None]
    active=rel<999
    alert=np.where((signal>cut[None,:,None,None,:])&active,rel,999.).min(3)
    valid=x['valid'][:,:,:,None]
    if not np.isfinite(signal).all():raise ValueError('Invalid score')
    first=x['first'][:,:,:,None]
    ti=onset[:,:,None,None]
    correct=valid&(alert<999)&(alert>=first)
    delay=np.where(correct,alert-ti,999)
    early=(alert<first)&(alert<999)
    hit=delay<=p['deadline']
    fp=(alert<999)|~valid
    # A rival gets a casewise oracle threshold no lower than its permissive cutoff,
    # but cannot count an early alarm. Padding is never an eligible look.
    prior=(rel<first[:,:,:,None,:])&active
    window=(~prior)&active&(rel<=ti[:,:,:,None,:]+p['deadline'])
    best=np.where(window,signal,-np.inf).max(3)
    earlymax=np.where(prior,signal,-np.inf).max(3)
    oracle=(best>earlymax)&(best>=permissive[None,:,None,:])&valid
    assert not np.any(hit&~oracle)
    return locals()
def analyze(x,out,p):
    s=slots(x,p);N,A,L,V,M=x['test'].shape;arms=list(x['arms']);methods=list(x['methods']);laws=list(x['laws'])
    cand=p['nominee'];a=arms.index(cand[0]);m=methods.index(cand[1]);flat=lambda y:y.reshape(N,-1)
    C=a*M+m;R=arms.index(p['reference'][0])*M+methods.index(p['reference'][1])
    cols=[(i,j) for i in range(A)for j in range(M)]
    label=lambda k:arms[k//M]+'/'+methods[k%M]
    q=[int(np.count_nonzero(r<999))for r in x['release'][0]]
    for u in range(A):assert np.all(np.sum(x['release'][:,u]<999,axis=1)==q[u])
    groups={'other_visit_counts':[k for k,(i,j)in enumerate(cols)if q[i]!=2],
            'all_alternatives':[k for k in range(A*M) if k!=C],
            'same_clock_score':[k for k,(i,j) in enumerate(cols)if i==a and j!=m],
            'other_two_visit_paths':[k for k,(i,j) in enumerate(cols)if q[i]==2 and i!=a],
            'other_counts_same_score':[k for k,(i,j) in enumerate(cols)if q[i]!=2 and j==m],
            'simple_same_path':[R],
            'old_schedule':[k for k,(i,j)in enumerate(cols)if arms[i]=='legacy']}
    groups.update({'q'+str(k):[u for u,(i,j)in enumerate(cols)if q[i]==k]for k in [1,3,4]})
    strata={'all':np.ones(N,bool),'late_heat':x['family']==0,'other_holder':x['family']==1}
    risk=[];details=[];effects=[];paired=[];sensor=[]
    weights=np.random.default_rng(p['bseed']).multinomial(N,np.ones(N)/N,size=10000).astype(float)
    def iv(z):return list(map(float,np.quantile(z,[.025,.975])))
    for k in ['clean','tilt','quiet_lag']:
        b=laws.index(k)
        for tag,take in strata.items():
            y=s['fp'][take,a,b,m]
            risk.append(dict(control=k,family=tag,n=len(y),false=int(y.sum()),fraction=float(y.mean()),upper95=float(cp(y.sum(),len(y),.05,True))))
    for i,j in cols:
        r=dict(arm=arms[i],method=methods[j],visits=q[i],threshold=s['cut'][i,j],permissive=s['permissive'][i,j],n=N)
        for k in ['clean','tilt','quiet_lag']:r[k+'_fp']=s['fp'][:,i,laws.index(k),j].sum()
        for b,k in enumerate(laws):
            if k in ['clean','tilt','quiet_lag']:continue
            r[k]=s['hit'][:,i,b,j].sum();r[k+'_any']=s['correct'][:,i,b,j].sum();r[k+'_premature']=s['early'][:,i,b,j].sum()
            r[k+'_oracle']=s['oracle'][:,i,b,j].sum()
            for h in [30,60,84,168]:r[k+'_'+str(h)]=int((s['delay'][:,i,b,j]<=h).sum())
        r['min_hits']=min(r['persistent'],r['alternating'])
        details.append(r)
    for b,k in enumerate(laws):
        if k in ('clean','tilt','quiet_lag'):continue
        c=s['hit'][:,a,b,m]
        for tag,take in strata.items():
            ts=s['delay'][take,a,b,m]
            success=c[take];times=ts[success];clock=s['alert'][take,a,b,m][success]
            possible=(x['first'][take,a,b]<999)&(x['first'][take,a,b]+p['latency_s']-x['onset'][take]<=p['deadline'])
            sensor.append(dict(family=tag,law=k,n=len(ts),could=int(possible.sum()),hits=int(success.sum()),premature=int(s['early'][take,a,b,m].sum()),lower95=float(cp(success.sum(),len(ts),.05)),rate=success.mean(),median_delay=float(np.median(times)) if len(times) else None,median_remaining_to_264=float(np.median(264.-clock)) if len(times)else None))
        if k not in ('persistent','alternating'):continue
        for variant in ('hit','oracle'):
            y=flat(s[variant][:,:,b,:])
            gains,losses,lbs=bounds(c,y)
            point=(gains-losses)/N
            reps=weights@((c[:,None].astype(np.int8)-y).astype(float))/N
            for group,inds in groups.items():
                lead=min(inds,key=lambda i:point[i]);match=[label(i) for i in inds if point[i]==point[lead]]
                lo,hi=iv(np.min(reps[:,inds],axis=1))
                effects.append(dict(law=k,variant=variant,group=group,best='|'.join(match),hits=int(c.sum()),rival=int(y[:,lead].sum()),gains=int(gains[lead]),losses=int(losses[lead]),gain=float(point[lead]),lo95=lo,hi95=hi,min_exact_lower=float(lbs[inds].min()),passes=bool(lbs[inds].min()>.10)))
            for other in range(len(cols)):
                if other==C:continue
                paired.append(dict(method=label(other),law=k,variant=variant,gains=int(gains[other]),losses=int(losses[other]),delta=float(point[other]),lower=float(lbs[other])))
    def ok(grp):return all(r['passes']for r in effects if r['group']==grp)
    risk_gate=all(r['upper95']<.05 for r in risk if r['control']=='clean'and r['family']!='all')
    extra=all(r['upper95']<.05 for r in risk if r['control']!='clean'and r['family']!='all')
    high=all(r['lower95']>.8 for r in sensor if r['law']in ('persistent','alternating')and r['family']=='all')
    timely=bool((np.max(x['max_s'])+np.max(x['prior_s'])+np.max(x['batch_s']))<p['latency_s'])
    equivalent=all(r['lo95']>-.03 and r['hi95']<.03 for r in effects if r['group']=='simple_same_path' and r['variant']=='hit')
    record=dict(candidate=cand,n=N,alpha=.05,cutoff=float(s['cut'][a,m]),rank_control=s['rank'],nominal_rank=len(s['calibration'])-s['k'],fit_invalid=int(np.sum(~x['valid'])),clean=risk_gate,nuisance_clean=extra,sensitivity=high,processing=timely,
        design_gate=bool(high and risk_gate and timely and ok('other_visit_counts')),unique_gate=bool(high and risk_gate and timely and ok('other_visit_counts') and ok('all_alternatives')),equivalent_bootstrap=equivalent,
        primary=[r for r in effects if r['group']=='other_visit_counts'],risk=risk,sensitivity_by_law=[r for r in sensor if r['family']=='all'])
    results=[]
    for filename,rows in [('table',details),('risk',risk),('contrasts',effects),('pairs',paired),('alarms',sensor)]:
        f=out/(filename+'.csv');results.append(f)
        with f.open('x')as dest:
            w=csv.DictWriter(dest,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
    qf=out/'decision.json';qf.write_text(json.dumps(record,indent=2,allow_nan=False));results.append(qf)
    qf=out/'actions.npz'
    np.savez_compressed(qf,threshold=s['cut'],permissive=s['permissive'],alarm=s['alert'],oracle=s['oracle'],timely=s['hit'])
    results.append(qf)
    return results
