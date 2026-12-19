"""Matched-cost portfolio of full-heating and fixed-report thermal estimators, 19C."""
import sys,json,time
from pathlib import Path as P
sys.path.insert(0,str(P(__file__).resolve().parent))
import numpy as np
from scipy.special import betaincinv
from scipy.signal import lfilter
import guard as g,controller19 as ctl,rescan15 as a,floor16,witness19
plan=g.read(P(__file__).parent/'history19.json')
PANELS=['regular1','regular3','shift1','shift3']
def cast(v):
    if isinstance(v,np.ndarray):return v.tolist()
    if isinstance(v,np.generic):return v.item()
    raise TypeError(type(v))
def draw(i,shift):
    q=a.spec(i,plan['seed'])
    if shift:
        random=np.random.default_rng(np.random.SeedSequence([plan['seed'],i,626]))
        z=int(random.integers(3,6))
        t=np.r_[0,np.cumsum(random.integers(18,116,size=z+1))]
        pulse=np.r_[0.,random.uniform(1,15,z),0.]
        q.update(profile=np.column_stack((t,pulse)).tolist(),rate=(.95,1.05)[i%2],
             loads=np.full((6,3),(.95,1.05)[(i//2)%2]))
    return q
def live_data(m,q):
    p=np.asarray(q['profile']);r,c,y,b=a.readout(q,m)
    gain=q['rate']*(m['U'].T@(m['n'].S*np.r_[q['source'],[1.]*4]))
    field=a.thermal(gain,r,a.forcing(p))
    v=field@m['U'][m['ids']].T
    early=np.empty_like(v)
    for j,tau in enumerate(a.ph.LAG):
        alpha=np.exp(-1/tau)
        early[:,j]=lfilter([1.-alpha],[1.,-alpha],v[:,j])
    np.testing.assert_allclose(early[-1],y[0]-b,atol=1.e-10,rtol=0.)
    clean=np.concatenate([early[:-1]+b,y])
    return p,r,c,clean,b,field[-1]
def perturb(i,label,H):
    t=np.arange(H+1801)[:,None];w=t-H;ch=np.arange(4)[None,:]
    e=.001 if label.endswith('1')else .003
    if label.endswith('1'):d=e*np.sin(.037*w+ch+i)
    elif label=='regular3':d=e*(.65*np.cos(.123*w+i)+.35*np.sign(np.sin(.027*w+ch+i)))
    else:d=np.broadcast_to(e*(1-np.exp(-t/40)),(len(t),4)).copy()
    d[0]=0.
    return e,d
def pick(S,p,y,b,e):
    t=time.perf_counter()
    f,conf=ctl.full(S,p,y,b,e)
    elapsed=time.perf_counter()-t
    # This forecast is fully determined by the disclosed instrument and programme.
    cmd=ctl.kernel18.command(S.prev.forward,p,len(y)-int(p[-1,0]))
    compact=ctl.packets(p,y,b)
    reduced=ctl.scheduled(S,p,compact,b,e,cmd,len(y)-1-int(p[-1,0]))
    f.update(reduced)
    f['pooled']=np.where(conf,np.inf,np.minimum.reduce([f['complete'],*reduced.values()]))
    actions={k:a.first(x)for k,x in f.items()}
    bounds={k:float(f[k][z])if z<=a.END else 1.e12 for k,z in actions.items()}
    charges={k:ctl.charge(k,z,p)for k,z in actions.items()}
    return actions,bounds,charges,int(conf.any()),elapsed,time.perf_counter()-t
def one(S,q,labels,audit):
    p,r,c,y,b,u=live_data(S.m,q);H=int(p[-1,0]);recs={};i=q['i']
    for k in labels:
        e,err=perturb(i,k,H)
        tic=time.perf_counter()
        actions,bounds,charges,conf,elapsed,whole=pick(S,p,y+err,b,e)
        recs[k]=dict(i=i,duration=H,wait=actions,bound=bounds,counts=charges,
            conflict=conf,policy_s=elapsed,all_s=whole)
    # Only the evaluator below has access to modal amplitudes, rates or loads.
    peak,mono=a.actual(r,c)
    assert np.exp(-(a.END+a.START)*r)@np.linalg.norm(c,axis=1)<1.-1e-7
    truth=a.first_safe(peak);floor=floor16.mechanical_floor(S.m,r,u,details=False)
    B=floor['first_safe_s']
    for k,entry in recs.items():
        times=entry['wait']
        danger=0;low=B
        if audit and times['complete']<=a.END:
            e,err=perturb(i,k,H)
            z=times['complete'];prefix=(y+err)[:H+z+1]-b
            rate=q['rate'];grid=np.clip([rate-.0025,rate+.0025],.95,1.05).tolist()
            w=witness19.search(S.m,p,prefix,rate,q['source'],B,error_K=e,max_lp=3,clocks=grid,max_verify=2,lp_time_s=.04)
            low=w['lower_wait_s'];entry['witness']=w;danger=int(w['contradicted_release'] or min(times.values())<low)
        entry.update(box=B,oracle=truth,true_monotone=int(mono),lower=low,contradiction=danger,
            floor_upper=floor['certified_upper_nm'],before=floor['witness_lower_nm'],
            actual={j:(float(peak[t]if mono else a.exact(r,c,t)) if t<=a.END else 1e12)for j,t in times.items()})
    return recs
def cp(k,n):return 1. if k>=n else float(betaincinv(k+1,n-k,.95))
def stats(rows,rng,draws,live):
    n=len(rows);names=list(rows[0]['wait']);ix=names.index
    def mat(k):return np.asarray([list(r[k].values())for r in rows])
    def v(k):return np.asarray([r[k]for r in rows])
    release=mat('wait');w=release.clip(max=a.END)
    counts=mat('counts');act=mat('actual');b=mat('bound')
    B=v('box');T=v('oracle');lb=v('lower');conf=v('conflict')
    failed=(release>a.END)|(release<lb[:,None])|(release<B[:,None])|(release<T[:,None])|(act>1.)|(act>b+1e-8)|(b>1.)
    valid=~failed;prior=v('duration');slots=w+prior[:,None]+256.
    rate=3600*valid.sum(axis=0)/slots.sum(axis=0)
    K=len(names)
    flat=np.column_stack((w,valid,prior));Wt=[];Vt=[]
    for j in range(0,draws,128):
        live()
        weights=rng.multinomial(n,np.full(n,1./n),size=min(128,draws-j));m=weights@flat/n
        Wt.append(m[:,:K]);Vt.append(3600.*m[:,K:2*K]/(256.+m[:,:K]+m[:,[-1]]))
    Wt=np.concatenate(Wt);Vt=np.concatenate(Vt)
    table=[]
    for j,k in enumerate(names):
        h=int(failed[:,j].sum())
        table.append(dict(method=k,n=n,fail=h,deferred=int((release[:,j]>a.END).sum()),upper95=cp(h,n),
            mean_wait_s=float(w[:,j].mean()),p95_s=int(np.quantile(w[:,j],.95,method='higher')),longest=int(w[:,j].max()),
            reported_mean=float(counts[:,j].mean()),reported_max=int(counts[:,j].max()),max_nm=float(np.max(act[:,j])),
            at_floor=int((w[:,j]==B).sum()),extra_over_floor_s=float((w[:,j]-B).mean()),valid_per_h=float(rate[j])))
    contrasts=[]
    for method,ref in [('complete',r)for r in ('control','single','before','direct','ratios','command')]+[
            ('control','before'),('complete','pooled'),('east','pooled'),('northeast','pooled'),
            ('four_sparse','pooled'),('older_east','pooled'),('east','older_east'),('east','four_sparse'),('east','complete')]:
        j=ix(method);l=ix(ref);dw=w[:,l]-w[:,j];worst=-dw
        lo,hi=map(float,np.quantile(Wt[:,l]-Wt[:,j],[.025,.975]))
        vl,vh=map(float,np.quantile(Vt[:,j]-Vt[:,l],[.025,.975]))
        tail=int(np.sort(worst)[int(np.ceil(.95*n))-1]);late=int((worst>5).sum())
        counts_ok=not conf.any()and not failed[:,j].any()and not failed[:,l].any()
        contrasts.append(dict(candidate=method,control=ref,wait_saved=float(dw.mean()),lo=lo,hi=hi,rate_gain=float(rate[j]-rate[l]),
              rate_lower=vl,rate_upper=vh,earlier=int((dw>0).sum()),ties=int((dw==0).sum()),later=int((dw<0).sum()),
              p95_extra=tail,worst_extra=int(worst.max()),over_five=late,
              sparse_pass=bool(ref=='pooled' and counts_ok and -lo<2. and tail<=5)))
    who=ix('complete');checked=[r['witness']for r in rows if 'witness'in r]
    diag=dict(n=n,conflicts=int(conf.sum()),max_policy_s=float(v('policy_s').max()),max_all_s=float(v('all_s').max()),
       total_failures=int(failed.sum()),max_excess=float(np.max(act-b)),
       witness_checks=len(checked),verified=sum(int(c['verified'])for c in checked),
       contra=int(v('contradiction').sum()),gain_mean=(sum(c['gain_s']for c in checked)/len(checked)if checked else None),
       warm_mean=float(prior.mean()),mean_extra_s=float((w[:,who]-B).mean()),
       pass_gate=bool(not conf.any() and not failed[:,[ix('complete'),ix('control')]].any() and
                      not v('contradiction').any() and contrasts[0]['lo']>2 and contrasts[0]['rate_lower']>0))
    return table,contrasts,diag
def run():
    g.start('trial');out=g.OUT
    S=ctl.prepare(a.setup());offset=0;summ={}
    print('prepared',g.cpu(),flush=True)
    for tag,n,labels in [('regular',plan['regular'],PANELS[:2]),('shift',plan['shifted'],PANELS[2:])]:
        groups={k:[]for k in labels}
        with (out/(tag+'-inputs.jsonl')).open('x')as f:
            for i in range(offset,offset+n):
                if i%4==0:g.live()
                if i%8==0:print(tag,i-offset,n,round(g.cpu(),3),flush=True)
                q=draw(i,tag=='shift')
                print(json.dumps(q,default=cast,separators=(',',':')),file=f)
                for key,v in one(S,q,labels,i-offset<plan['audit_first']).items():groups[key].append(v)
        offset+=n
        for k,rows in groups.items():
            pre=out/k;pre.mkdir(mode=0o700)
            for field in ['counts','wait','actual','bound']:
                g.table(pre/(field+'.csv'),[dict(i=r['i'],**r[field])for r in rows])
            g.table(pre/'proof.csv',[{j:x for j,x in r.items()if j not in ('counts','wait','actual','bound','witness')}for r in rows])
            with (pre/'witnesses.jsonl').open('x')as f:
                for r in rows:
                    if 'witness'in r:print(json.dumps(dict(i=r['i'],**r['witness']),default=cast,allow_nan=False,separators=(',',':')),file=f)
            seed=plan['bseed']+PANELS.index(k)
            tab,eff,summ[k]=stats(rows,np.random.default_rng(seed),plan['draws'],g.live)
            g.table(pre/'outcomes.csv',tab);g.table(pre/'comparisons.csv',eff)
            g.seal(pre/'panel.sha256',list(pre.glob('*.csv'))+[pre/'witnesses.jsonl'])
        print('closed',tag,g.cpu(),flush=True)
    g.save(out/'summary.json',summ)
    g.seal(out/'trial.sha256',[out/n for n in ['regular-inputs.jsonl','shift-inputs.jsonl','summary.json']]+[out/k/'panel.sha256'for k in PANELS])
    g.live()
if __name__=='__main__':
    if sys.argv[1:]==['--check']:g.gate();print('19C staged')
    else:run()
