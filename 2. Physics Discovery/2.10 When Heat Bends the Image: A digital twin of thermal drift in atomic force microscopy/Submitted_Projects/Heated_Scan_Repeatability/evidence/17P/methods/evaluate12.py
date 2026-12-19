"""One threshold at all looks. Decision times are measured from continuous common onset."""
import json,csv
from pathlib import Path
import numpy as np
from scipy.special import betaincinv
import guard as g,threshold13 as limits

def cp(i,n,upper=False,tail=.05):
    if upper:return 1. if i>=n else float(betaincinv(i+1,n-i,1.-tail))
    return 0. if i<=0 else float(betaincinv(i,n-i+1,tail))

def decisions(x,p):
    N,A,L,V,M=x['test'].shape;K=len(x['tune'])//2
    assert N>0 and len(x['tune'])==2*K and list(x['laws'][:5])==['clean','tilt','quiet_lag','quiet_bias','quiet_biaslag']
    active=x['release']<999
    assert np.all(active==active[:1]) and x['tune'].shape==(K*2,A,5,V,M)
    # calibration sample over holders for each of six negative settings
    m=np.where(active[:1,:,None,:,None],x['tune'],-np.inf).max(3)
    m=np.where(x['valid_cal'][:,:,:,None],m,np.inf)
    m=np.stack([m[x['family_cal']==j]for j in range(2)]) # 2 K A 3 M
    q=m.transpose(2,4,0,3,1).reshape(A*M,10,K)
    k=int(np.ceil((K+1)*(1.-p['fpr'])))-1;assert 0<=k<K
    cut=np.sort(q,axis=-1)[:,:,k].max(axis=-1).reshape(A,M)
    assert np.isfinite(x['test']).all()
    rel=x['release'][:,:,None,:,None].astype(float)+p['latency_s'];op=x['lead'][:,:,None,:,None]>=20.
    flags=(x['test']>cut[None,:,None,None,:])&(rel<999)
    first=x['first'][:,:,:,None,None]
    valid=x['valid'][:,:,:,None]
    onset=x['onset'][:,None,None,None,None]
    delay=rel-onset
    # First crossing, even if premature.
    alarm=np.where(flags,rel,np.inf).min(3)
    seen=np.isfinite(alarm);premature=seen&(alarm<first[:,:,:,0])
    lag=alarm-onset[:,:,:,0]
    effect=seen&valid&(~premature)
    timely=effect&(lag<=p['deadline'])
    ready=timely&np.any((rel==alarm[:,:,:,None,:])&op,axis=3)
    fp=seen|~valid
    assert np.all(~ready|timely)
    pre=np.where((rel<first)&(rel<999),x['test'],-np.inf).max(3)
    eligible=(rel>=first)&(rel<999)&(delay<=p['deadline'])&op
    best=np.where(eligible,x['test'],-np.inf).max(3)
    assert np.all(ready==((pre<=cut[None,:,None,:])&(best>cut[None,:,None,:])&valid))
    return dict(cut=cut,alarm=alarm,fp=fp,early=premature,delay=lag,correct=effect,
                timely=timely,ready=ready,pre=pre,best=best,cal=q,possible=np.any(eligible,3)[:,:,:,0])
def toy():
    N,A,L,V,M=6,2,6,4,2
    t=np.zeros((N,A,L,V,M));t[:,:,:,0]=3;t[1:,:,:,0]=0;t[1:,:,:,1]=3
    t[3]=0
    x=dict(test=t,release=np.tile(np.array([[100,150,999,999],[100,250,999,999]])[None],(N,1,1)),
        valid=np.ones((N,A,L),bool),tune=np.ones((240,A,5,V,M)),family_cal=np.arange(240)%2,valid_cal=np.ones((240,A,5),bool),
        first=np.full((N,A,L),150),onset=np.full(N,106),lead=np.tile([[130.,90.,-1,-1],[130.,12,-1,-1]],(N,1,1)),laws=['clean','tilt','quiet_lag','quiet_bias','quiet_biaslag','ramp'])
    s=decisions(x,dict(fpr=.02,latency_s=.1,deadline=84))
    assert s['ready'][:,0,5,0].tolist()==[False,True,True,False,True,True]and not s['ready'][:,1].any()
    limits.self_test()
def analyze(x,out,p):
    N,A,L,V,M=x['test'].shape
    arm,method,laws=[list(x[k])for k in ('arms','methods','laws')];s=decisions(x,p)
    names=[a+'/'+b for a in arm for b in method]
    negative=laws[:5];positive=[l for l in laws[5:]if l!="jump_quiet"]
    summary=[];families=[]
    for a in range(A):
        for m in range(M):
            name=names[a*M+m]
            row={'name':name,'n':N,'threshold':s['cut'][a,m],'max_process_s':x['max_s'][a]+x['prior_s'][a]+x['batch_s'][a],
                 'bad':int((~x['valid'][:,a]).any(1).sum())}
            for k,law in enumerate(laws):
                if law=='jump_quiet':
                    row[law+'_fp']=int(s['fp'][:,a,k,m].sum())
                    continue
                if k<5:row[law+'_fp']=int(s['fp'][:,a,k,m].sum())
                else:
                    for j in ('correct','timely','ready','early'):
                        row[law+'_'+j]=int(s[j][:,a,k,m].sum())
                    for u in (30,60):row[law+'_'+str(u)]=int((s['correct'][:,a,k,m]&(s['delay'][:,a,k,m]<=u)).sum())
            row['minimum']=min(row[k+'_ready']for k in p['targets'])
            worst=0.
            for j,label in enumerate(['harsh_late','transfer_early']):
                take=x['family']==j;nn=int(take.sum())
                h=dict(name=name,family=label,n=nn)
                for k,law in enumerate(laws):
                    total=int(s['fp'if k<5 or law=='jump_quiet' else 'ready'][take,a,k,m].sum())
                    bnd=cp(total,nn,upper=(k<5 or law=="jump_quiet"))
                    h[law]=total;h[law+'_bound']=bnd
                    if k<5:worst=max(worst,bnd)
                families.append(h)
            row['risk_upper']=worst;summary.append(row)
    files=[out/'table.csv',out/'families.csv',out/'actions.npz',out/'decision.json']
    g.table(files[0],summary);g.table(files[1],families)
    np.savez_compressed(files[2],**{k:s[k]for k in ['cut','ready','timely','fp','early','alarm','possible']})
    order=sorted(summary,key=lambda z:(-z['minimum'],z['risk_upper']))
    print('top development' if p['development'] else 'descriptive order',[(r['name'],r['minimum'])for r in order[:6]],flush=True)
    report=dict(n=N,development=p['development'],bad=int((~x['valid']).sum()),cutoff_finite=bool(np.isfinite(s['cut']).all()),
                maximum_processing_s=float(max(r['max_process_s']for r in summary)),
                calibration_per_family=int(len(x['family_cal'])//2),nominee=p.get('nominee'),negative=negative,positive=positive)
    if not p['development']:files+=confirm(x,out,p,s,report,names)
    g.save(files[3],report)
    return files

def confirm(x,out,p,s,report,names):
    a=x['arms'].index(p['nominee'][0]);m=x['methods'].index(p['nominee'][1])
    N,A,L,V,M=x['test'].shape
    assert x['laws'][0:5]==['clean','tilt','quiet_lag','quiet_bias','quiet_biaslag']
    assert int(x['valid'].sum())<=N*A*L
    who=a*M+m;keep=np.flatnonzero(np.arange(A*M)!=who);J=len(keep)
    elig=limits.calibrate(s['cal'][keep],cap=.05,calibration_alpha=.01,bins=8)
    report['rank']=int(elig['rank'])
    report['cutoff']=float(s['cut'][a,m])
    report['alarm_risk_limit']=.05
    ks=[x['laws'].index(k)for k in p['targets']]
    other=np.array([names[j].split('/')[0] for j in keep])
    visible={tag:np.flatnonzero(np.isin(other,choices))for tag,choices in p['groups'].items()}
    visible['all']=np.arange(J)
    rv=report['reliability']=[];positive=report['sensitivity']=[]
    pool=report['comparisons']=[]
    masks=[('all',np.ones(N,bool)),('harsh_late',x['family']==0),('transfer_early',x['family']==1)]
    for tag,take in masks:
        nn=int(take.sum())
        for i,k in enumerate(x['laws'][:5]):
            y=s['fp'][take,a,i,m]
            rv.append(dict(family=tag,law=k,n=nn,count=int(y.sum()),rate=float(y.mean()),upper95=cp(int(y.sum()),nn,True)))
        for i,k in enumerate(x['laws'][5:],5):
            if k=="jump_quiet":continue
            y=s['ready'][take,a,i,m];yy=s['timely'][take,a,i,m]
            clock=s['alarm'][take,a,i,m];delay=s['delay'][take,a,i,m]
            good=s['correct'][take,a,i,m]
            positive.append(dict(family=tag,law=k,n=nn,ready=int(y.sum()),sensitivity=float(y.mean()),lower95=cp(int(y.sum()),nn),upper95=cp(int(y.sum()),nn,True),
                time_only=int(yy.sum()),possible=int(s['possible'][take,a,i].sum()),premature=int(s['early'][take,a,i,m].sum()),
                by30=int((good&(delay<=30)).sum()),by60=int((good&(delay<=60)).sum()),
                late_issue_after225=int((y&(clock>225)).sum()),
                clock_hist={str(t):int((y&(clock==t)).sum())for t in np.unique(clock[y])},median_s=float(np.median(delay[y]))if y.any()else None))
    # Paired differences across independent holders, reuse weights for every law.
    rng=np.random.default_rng(p['bseed'])
    boot=rng.multinomial(N,np.full(N,1./N),size=p['resamples']).astype(float)
    docs=[];files=[];binned=[]
    def unpack(q,i):return q[:,:,i,:].reshape(N,A*M).T
    def q95(v):return list(map(float,np.quantile(v,[.025,.975])))
    for i,k in enumerate(x['laws'][5:],5):
        if k=="jump_quiet":continue
        panel=unpack(s['ready'],i);c=panel[who];r=panel[keep]
        v=np.repeat(x['valid'][:,:,i,None],M,axis=2).reshape(N,A*M).T[keep]
        z=limits.bin_hits(elig,unpack(s['pre'],i)[keep],unpack(s['best'],i)[keep],v)
        env=limits.audit_bins(elig,z,c,margin=.1,alpha=.05)
        counts=z.sum(2)
        exact=env['arm_lower']
        assert len(exact)==J
        gain=(c[None,:]&~r).sum(1);loss=(~c[None,:]&r).sum(1);total=r.sum(1)
        lower=np.array([cp(int(g1),N,tail=.02)-cp(int(g2),N,True,.02)for g1,g2 in zip(gain,loss)])
        d=c.astype(float)[None,:]-r.astype(float)
        vals=(d@boot.T)/N
        iv=np.quantile(vals,[.025,.975],axis=1)
        for j,idx in enumerate(keep):
            docs.append(dict(law=k,against=names[idx],n=N,ours=int(c.sum()),rival=int(total[j]),gains=int(gain[j]),losses=int(loss[j]),net=float(d[j].mean()),
                lo95=float(iv[0,j]),hi95=float(iv[1,j]),exact=float(lower[j]),optimistic=int(counts[j].max()),optimistic_lower=float(exact[j])))
            if i in ks:
                for b in np.flatnonzero(elig['active'][j]):
                    binned.append(dict(law=k,rival=names[idx],bin=b,lower=elig['edges'][j,b],upper=elig['edges'][j,b+1],hits=counts[j,b],gain=env['wins'][j,b],loss=env['losses'][j,b],lower_limit=env['lower'][j,b]))
        for tag,ii in visible.items():
            assert len(ii)
            j=ii[np.argmax(total[ii])];h=ii[np.argmax(counts[ii].max(1))]
            pool.append(dict(law=k,group=tag,ours=int(c.sum()),best=names[keep[j]],hits=int(total[j]),gains=int(gain[j]),reversals=int(loss[j]),
                     gain=float(d[j].mean()),boot=q95(vals[ii].min(0)),lowest_exact=float(lower[ii].min()),
                     favorable=names[keep[h]],favorable_hits=int(counts[h].max()),min_bin_exact=float(exact[ii].min())))
    report['passed_clean']=all(d['upper95']<.05 for d in rv if d['family']!='all')
    report['passed_absolute']=all(d['lower95']>.8 for d in positive if d['family']=='all'and d['law']in p['targets'])
    report['passed_timing']=report['maximum_processing_s']<p['latency_s']
    report['passed_q1_ceiling']=all(d['lower95']>80/137+.1 for d in positive if d['family']=='all'and d['law']in p['targets'])
    base=all([report['passed_clean'],report['passed_absolute'],report['passed_timing'],report['cutoff_finite'],not report['bad']])
    report['operational_gate']=bool(base)
    report['groups']={}
    for tag in visible:
        q=[d for d in pool if d['group']==tag and d['law'] in p['targets']]
        assert len(q)==len(ks)
        report['groups'][tag]=dict(min_nominal_lower=min(d['lowest_exact']for d in q),min_envelope_lower=min(d['min_bin_exact']for d in q),
        nominal_gate=bool(base and all(d['lowest_exact']>.1 and d['boot'][0]>.1 for d in q)),strict_gate=bool(base and all(d['min_bin_exact']>.1 and d['lowest_exact']>.1 and d['boot'][0]>.1 for d in q)))
    quality=all([report['passed_clean'],report['passed_timing'],report['cutoff_finite'],not report['bad']])
    for tag in report['groups']:
        q=[d for d in pool if d['group']==tag and d['law'] in p['targets']]
        nom=bool(quality and all(d['lowest_exact']>.1 and d['boot'][0]>.1 for d in q))
        report['groups'][tag].update(relative_nominal=nom,relative_robust=bool(nom and all(d['min_bin_exact']>.1 for d in q)))
    from math import comb
    Q=len(x['family_cal'])//2;rank=int(np.ceil((Q+1)*(1.-p['fpr'])))
    tail=Q-rank
    alpha=sum(comb(Q,u)*(.05**u)*(.95**(Q-u))for u in range(tail+1))
    report['risk_certificate']=dict(k=rank,n=Q,columns=10*A*M,single=alpha,bound=alpha*10*A*M,verified_calibration=bool(x['valid_cal'].all()))
    if Q==512:assert rank==505 and alpha*10*A*M<.0242
    proposed=[]
    for ia,clock in enumerate(x['arms']):
        import gap14
        gap=gap14.ARMS[clock][0]
        period=(156.-2.*gap)/128.;base=108.+2.*gap
        final=264.-.1375-(period-.1375)/256.
        for factor in [2,3,5,6,7]:
            for k in ks:
                when=s['alarm'][:,ia,k,m]
                eligible=s['timely'][:,ia,k,m]
                leads=np.where(when>205,final-(base+np.ceil((when+factor-base)/period)*period),100.)
                flag=eligible & (leads>=20.)
                if factor==6 and N!=12:assert np.array_equal(flag,s['ready'][:,ia,k,m])
                proposed.append(dict(arm=clock,method=x['methods'][m],seconds=factor,law=x['laws'][k],n=N,ready=int(flag.sum()),early=int(s['early'][:,ia,k,m].sum()),last=int((flag&(when>205)).sum())))
    f=out/'response.csv';g.table(f,proposed);files.append(f)
    for name,rows in [('risk',rv),('sensitivity',positive),('pairs',docs),('thresholds',binned)]:
        f=out/(name+'.csv');g.table(f,rows);files.append(f)
    return files
