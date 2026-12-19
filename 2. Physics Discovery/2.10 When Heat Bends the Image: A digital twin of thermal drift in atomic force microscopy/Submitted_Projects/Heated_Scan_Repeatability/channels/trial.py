"""Channel study. Truth and omitted sensor values cannot enter the sparse estimator."""
from pathlib import Path as P
import sys,json,time,csv
sys.path.insert(0,str(P(__file__).resolve().parent))
import numpy as np
from scipy.special import betaincinv
import guard as g,controller18 as obs,subset19 as sub,rescan15 as a,floor16
plan=g.read(P(__file__).parent/'channels19.json')
PICKS=('NE','SE+NE')
def cast(v):
    if isinstance(v,np.ndarray):return v.tolist()
    if isinstance(v,np.generic):return v.item()
    raise TypeError(type(v))
def profile(i,shift):
    q=a.spec(i,plan['seed'])
    if shift:
        rng=np.random.default_rng(np.random.SeedSequence([plan['seed'],i,626]))
        z=int(rng.integers(3,6))
        t=np.r_[0,np.cumsum(rng.integers(18,116,size=z+1))]
        heat=np.r_[0.,rng.uniform(1,15,z),0.]
        q.update(profile=np.column_stack([t,heat]).tolist(),rate=(.95,1.05)[i%2],
                 loads=np.full((6,3),(.95,1.05)[(i//2)%2]))
    return q
def error(i,eps):
    t=a.TICKS[:,None];c=np.arange(4)[None,:]
    if eps==.001:return eps*np.sin(.037*t+c+i)
    return eps*(.65*np.cos(.123*t+i)+.35*np.sign(np.sin(.027*t+c+i)))
def prediction(S,p,y,b,eps):
    f,bad=obs.bounds(S,p,y,b,eps)
    public=sub.schedule(S.lag,p)
    # The signed command curve is determined *without* temperature values.
    # Obtain it independently here so its availability never depends on other probes.
    command=obs.kernel18.command(S.forward,p)
    methods={'command':command,'all18':f['combined']}
    for name,ix in sub.PLANS.items():
        data=y[np.ix_(sub.AGES,ix)].copy()
        baseline=b[list(ix)].copy()
        guard,simple,flag=sub.predict(S.lag,public,ix,data,baseline,eps)
        assert not np.shares_memory(data,y)
        methods[name]=np.where(flag,np.inf,np.minimum(command,guard))
        methods['simple_'+name]=np.where(flag,np.inf,np.minimum(command,simple))
        bad=bad|flag
    # The full benchmark computes all subset policies from its paid prefix.
    best=np.minimum.reduce(list(methods.values()));best[bad]=np.inf
    methods['pooled']=best
    return methods,bad
def allowed_input(name,u):
    stop=min(int(u),a.END)
    if name=='command':return 0
    if name in ['all18','pooled']:return 4*(stop+2)
    base=name.removeprefix('simple_')
    return len(sub.PLANS[base])*(1+sum(t<=stop for t in sub.AGES))
def case(S,q,labels):
    i=q['i'];p=np.asarray(q['profile']);m=S.model
    r,c,y,b=a.readout(q,m)
    outputs={}
    for k in labels:
        eps=.003 if k=='regular3'else .001
        tic=time.perf_counter()
        policies,bad=prediction(S,p,y+error(i,eps),b,eps)
        w={name:a.first(x)for name,x in policies.items()}
        beta={name:float(x[w[name]])if w[name]<=a.END else 1.e12 for name,x in policies.items()}
        outputs[k]=(w,beta,bad,time.perf_counter()-tic)
        if k=='regular1'and i in (0,1)and g.OUT.is_dir():
            dest=g.OUT/k;dest.mkdir(exist_ok=True)
            g.save(dest/('example-%d.json'%i),dict(i=i,ages=list(sub.AGES),knots=p.tolist(),baseline=b.tolist(),
                 reported=(y+error(i,eps))[list(sub.AGES)].tolist(),error_K=eps))
    tr,mon=a.actual(r,c);true=a.first_safe(tr)
    assert np.exp(-(a.END+a.START)*r)@np.linalg.norm(c,axis=1)<1.-1.e-7
    u=q['rate']*(m['U'].T@(m['n'].S*np.r_[q['source'],[1.]*4]))*a.terminal(p,r)
    B=floor16.mechanical_floor(m,r,u,details=False);box=B['first_safe_s']
    rec={}
    for k,(w,beta,bad,batch)in outputs.items():
        err={kk:float(tr[t]if mon else a.exact(r,c,t))if t<=a.END else 1.e12 for kk,t in w.items()}
        counts={kk:allowed_input(kk,t)for kk,t in w.items()}
        rec[k]=dict(i=i,wait=w,err=err,counts=counts,bound=beta,box=box,oracle=true,batch_s=batch,
                    prior_s=int(p[-1,0]),bad=int(bad.any()),mono=int(mon),witness=B['witness_lower_nm'],upper=B['certified_upper_nm'])
    return rec
def stats(rows,rng,nboot,live):
    names=list(rows[0]['wait']);n=len(rows);j=names.index
    get=lambda k:np.array([list(r[k].values())for r in rows])
    wait=get('wait');err=get('err');cnt=get('counts');B=get('bound')
    box=np.array([r['box']for r in rows])
    prior=np.array([r['prior_s']for r in rows]);mask=np.array([r['bad']for r in rows])
    fail=((wait<box[:,None])|(wait>a.END)|(B>1.)|(err>B+1e-8)|(err>1.))
    w=np.minimum(wait,a.END);diff=w-w[:,[j('pooled')]]
    assert mask.any()or np.all(diff>=0)
    # Use common bootstrap weights for the paired waits and their simple controls.
    ids=[j(x)for x in sub.PLANS]
    simple=[j('simple_'+x)for x in sub.PLANS]
    delta=w[:,simple]-w[:,ids]
    M=np.column_stack([diff,delta]);v=[]
    for z in range(0,nboot,128):
        live();v.append(rng.multinomial(n,np.full(n,1/n),size=min(128,nboot-z))@M/n)
    lo,hi=np.quantile(np.concatenate(v),[.025,.975],axis=0)
    rates=3600*(~fail).sum(axis=0)/(w+prior[:,None]+256).sum(axis=0)
    stats=[];comparisons=[]
    for c,name in enumerate(names):
        f=int(fail[:,c].sum())
        p95=int(np.sort(diff[:,c])[int(np.ceil(.95*n))-1]);point=int((diff[:,c]>5).sum())
        stats.append(dict(name=name,n=n,mean_wait=float(w[:,c].mean()),failures=f,max_nm=float(err[:,c].max()),
          upper95=1. if f>=n else float(betaincinv(f+1,n-f,.95)),valid_per_h=float(rates[c]),
          mean_values=float(cnt[:,c].mean()),max_values=int(cnt[:,c].max()),
          same=int((diff[:,c]==0).sum()),lost_s=float(diff[:,c].mean()),lo=float(lo[c]),hi=float(hi[c]),
          p95=p95,worst=int(diff[:,c].max()),over5=point,
          gate=bool(hi[c]<2. and p95<=5 and not f and not mask.any()and not fail[:,j('pooled')].any())))
        if name in sub.PLANS:
            u=ids.index(c);idx=len(names)+u
            comparisons.append(dict(name=name,simple_s=float(w[:,simple[u]].mean()),new_s=float(w[:,c].mean()),
              saved=float(delta[:,u].mean()),lo=float(lo[idx]),hi=float(hi[idx]),earlier=int((delta[:,u]>0).sum()),
              tied=int((delta[:,u]==0).sum())))
    return stats,comparisons,dict(n=n,conflicts=int(mask.sum()),unbounded=int(fail.sum()),
                methods=len(names),max_batch_s=max(r['batch_s']for r in rows),primary=[r for r in stats if r['name']in PICKS])
def run():
    g.start('trial');out=g.OUT
    S=obs.prepare(a.setup());offset=0;summary={}
    for tag,n,labels in [('regular',plan['test'],['regular1','regular3']),('shift',plan['shift'],['novel1'])]:
        groups={k:[]for k in labels}
        with (out/(tag+'-inputs.jsonl')).open('x')as f:
            for i in range(offset,offset+n):
                if i%8==0:g.live();print(tag,i-offset,n,round(g.cpu(),3),flush=True)
                q=profile(i,tag=='shift')
                print(json.dumps(q,default=cast,separators=(',',':')),file=f)
                for k,rec in case(S,q,labels).items():groups[k].append(rec)
        offset+=n
        for k,rows in groups.items():
            pre=out/k;pre.mkdir(mode=0o700,exist_ok=True)
            for field in ('counts','wait','bound','err'):
                g.table(pre/(field+'.csv'),[dict(i=r['i'],**r[field])for r in rows])
            g.table(pre/'proof.csv',[{j:x for j,x in r.items()if not isinstance(x,dict)}for r in rows])
            v=plan['bseed']+['regular1','regular3','novel1'].index(k)
            t,c,summary[k]=stats(rows,np.random.default_rng(v),plan['draws'],g.live)
            g.table(pre/'outcomes.csv',t);g.table(pre/'simple.csv',c)
            g.seal(pre/'panel.sha256',list(pre.glob('*.csv'))+list(pre.glob('example-*.json')))
    g.save(out/'summary.json',summary)
    g.seal(out/'trial.sha256',[out/f for f in ('summary.json','regular-inputs.jsonl','shift-inputs.jsonl')]+
           [out/f/'panel.sha256'for f in ('regular1','regular3','novel1')])
    g.live()
if __name__=='__main__':
    if sys.argv[1:]==['--check']:g.gate();print('19S verified')
    else:run()
