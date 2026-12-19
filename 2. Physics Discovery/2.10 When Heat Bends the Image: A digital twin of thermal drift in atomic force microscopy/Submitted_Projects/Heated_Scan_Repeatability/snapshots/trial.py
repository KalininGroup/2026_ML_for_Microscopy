"""Matched-cost portfolio of full-heating and fixed-report thermal estimators, 20S."""
import sys,json,time
from pathlib import Path as P
sys.path.insert(0,str(P(__file__).resolve().parent))
import numpy as np
from scipy.special import betaincinv
from scipy.signal import lfilter
import guard as g,controller19 as ctl,rescan15 as a,floor16,snapshot20 as snap,subset19 as sub
plan=g.read(P(__file__).parent/'schedules20.json')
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
CHANNELS={'NE':(3,),'SE+NE':(1,3),'four':(0,1,2,3)}
PROPOSALS=('eight_SE+NE','anchor_SE+NE')
def decisions(S,p,y,b,e):
    H=int(p[-1,0]);last=len(y)-1-H
    # Bill the strongest available full record, plus policies that may ignore a channel.
    full,bad=ctl.full(S,p,y,b,e)
    pre=ctl.basic
    values=pre._bounds(S.simple.core,p,last+1)
    cmd=values[0].max(axis=1)
    earlier=ctl.scheduled(S,p,ctl.packets(p,y,b),b,e,cmd,last)
    old19=np.minimum.reduce([full['complete'],*earlier.values()])
    curves=dict(control=full['control'],complete=full['complete'],all18=full['before'],previous=old19,
        old_pair=earlier['older_east'],command=cmd)
    sparse=sub.schedule(S.prev.lag,p)
    times=H+np.asarray(sub.AGES);times=times[times<=H+last]
    best=[]
    for key,ix in sub.PLANS.items():
        cut=y[np.ix_(times,ix)].copy()
        guard,simple,fault=sub.predict(S.prev.lag,sparse,ix,cut,b[list(ix)].copy(),e,last=last)
        current=np.where(fault,np.inf,np.minimum.reduce([guard,simple,cmd]))
        curves['cool_'+key]=current
        best.append(current)
    curves['cool_best']=np.minimum.reduce(best)
    # Each on-line policy gets a compact packet; bounds reuse command-only calculations.
    records={}
    for label in ('eight','anchor'):
        t=snap.epochs(p,label)
        t=t[t<=H+last];records[label]=t
        for name,ix in CHANNELS.items():
            values_ch=y[np.ix_(t,ix)].copy()
            curve=snap.predict(S.simple,p,t,values_ch,b[list(ix)].copy(),e,plan=label,last=last,
                               bounds=values,channels=ix)
            curves[label+'_'+name]=curve
    curves['pooled']=np.where(bad,np.inf,np.minimum.reduce(list(curves.values())))
    w={k:a.first(v)for k,v in curves.items()}
    bound={k:float(v[w[k]])if w[k]<=a.END else 1.e12 for k,v in curves.items()}
    bills={}
    for k,t in w.items():
        u=min(t,a.END)
        if k=='command':bill=0
        elif k=='old_pair':bill=2*(1+sum(i<=u for i in sub.AGES))
        elif k.startswith('cool_')and k!='cool_best':
            bill=len(sub.PLANS[k[5:]])*(1+sum(i<=u for i in sub.AGES))
        elif k.startswith(('eight_','anchor_')):
            plan_name,name=k.split('_',1)
            bill=len(CHANNELS[name])*(1+int((records[plan_name]<=H+u).sum()))
        else:bill=4*(H+u+1)
        bills[k]=bill
    return w,bound,bills,int(bad.any()),curves,records
def one(S,q,labels):
    p,r,c,y,b,u=live_data(S.m,q);H=int(p[-1,0]);i=q['i'];out={}
    for k in labels:
        e,d=perturb(i,k,H)
        start=time.perf_counter();w,bound,bills,flag,curves,records=decisions(S,p,y+d,b,e)
        out[k]=dict(i=i,prior_s=H,wait=w,bound=bound,counts=bills,bad=flag,batch_s=time.perf_counter()-start)
        if k=='regular1'and i in (0,1)and g.OUT.is_dir():
            folder=g.OUT/k;folder.mkdir(exist_ok=True)
            g.save(folder/('example-%d.json'%i),dict(i=i,knots=p.tolist(),baseline=b.tolist(),error_K=e,
                    times={tag:t.tolist()for tag,t in records.items()},reported={tag:(y+d)[t].tolist()for tag,t in records.items()}))
    tr,mono=a.actual(r,c);truth=a.first_safe(tr)
    assert np.exp(-(a.END+a.START)*r)@np.linalg.norm(c,axis=1)<1.-1.e-7
    ref=floor16.mechanical_floor(S.m,r,u,details=False)
    for entry in out.values():
        entry.update(oracle=truth,box=ref['first_safe_s'],upper=ref['certified_upper_nm'],witness=ref['witness_lower_nm'],
            err={k:(float(tr[t]if mono else a.exact(r,c,t)) if t<=a.END else 1.e12)for k,t in entry['wait'].items()})
    return out
def cp(k,n):return 1. if k==n else float(betaincinv(k+1,n-k,.95))
def stats(rows,rng,num,live):
    n=len(rows);names=list(rows[0]['wait']);ix=names.index
    m=lambda k:np.array([list(r[k].values())for r in rows])
    box=np.array([r['box']for r in rows])
    charge=np.array([r['prior_s']for r in rows])
    flags=sum(r['bad']for r in rows)
    wait=m('wait');err=m('err');bound=m('bound');bill=m('counts')
    fail=(wait>a.END)|(wait<box[:,None])|(err>1.)|(err>bound+1e-8)|(bound>1.)
    w=wait.clip(max=a.END);base=ix('pooled');diff=w-w[:,[base]]
    assert flags or (diff>=0).all()
    rate=(~fail).sum(0)*3600/(w+charge[:,None]+256.).sum(0)
    buf=[]
    for b in range(0,num,128):
        live()
        weights=rng.multinomial(n,np.full(n,1/n),size=min(128,num-b))
        buf.append(weights@w/n)
    draws=np.concatenate(buf);low,up=np.quantile(draws-draws[:,[base]],[.025,.975],axis=0)
    table=[];tests=[]
    for j,name in enumerate(names):
        bad=int(fail[:,j].sum())
        extra=diff[:,j]
        p95=int(np.sort(extra)[int(np.ceil(.95*n))-1])
        over=int((extra>5).sum())
        gate=bool(not bad and not flags and not fail[:,base].any() and p95<=5 and up[j]<2.)
        results=dict(name=name,n=n,mean_wait=float(w[:,j].mean()),failures=bad,fail_upper95=cp(bad,n),worst_nm=float(err[:,j].max()),
           mean_values=float(bill[:,j].mean()),max_values=int(bill[:,j].max()),valid_per_h=float(rate[j]),
           lost_s=float(extra.mean()),lo=float(low[j]),hi=float(up[j]),p95=p95,worst=int(extra.max()),over5=over,
           exceed_upper95=cp(over,n),same=int((extra==0).sum()),gate=gate)
        table.append(results)
        if name in PROPOSALS:
            for ref in ('old_pair','complete','control','cool_best','previous','eight_four','anchor_four','pooled'):
                h=ix(ref);d=w[:,h]-w[:,j]
                lo,hi=np.quantile(draws[:,h]-draws[:,j],[.025,.975])
                tests.append(dict(name=name,ref=ref,saved=float(d.mean()),lo=float(lo),hi=float(hi),
                    earlier=int((d>0).sum()),ties=int((d==0).sum()),later=int((d<0).sum())))
    return table,tests,dict(n=n,flags=flags,fails=int(fail.sum()),max_compute_s=max(r['batch_s']for r in rows),
              primary=[r for r in table if r['name']in PROPOSALS])
def run():
    g.start('trial');d=g.OUT
    S=ctl.prepare(a.setup());offset=0;summary={}
    for tag,n,labels in [('regular',plan['regular'],PANELS[:2]),('shift',plan['shifted'],PANELS[2:])]:
        groups={k:[]for k in labels}
        with (d/(tag+'-inputs.jsonl')).open('x')as f:
            for i in range(offset,offset+n):
                if i%4==0:g.live()
                if i%8==0:print(tag,i-offset,n,round(g.cpu(),3),flush=True)
                q=draw(i,tag=='shift')
                print(json.dumps(q,default=cast,separators=(',',':')),file=f)
                for k,r in one(S,q,labels).items():groups[k].append(r)
        offset+=n
        for label,rows in groups.items():
            pre=d/label;pre.mkdir(exist_ok=True)
            for k in ('wait','bound','err','counts'):
                g.table(pre/(k+'.csv'),[dict(i=r['i'],**r[k])for r in rows])
            g.table(pre/'proof.csv',[{k:v for k,v in r.items()if not isinstance(v,dict)}for r in rows])
            seed=plan['bseed']+PANELS.index(label)
            tab,tests,summary[label]=stats(rows,np.random.default_rng(seed),plan['draws'],g.live)
            g.table(pre/'outcomes.csv',tab);g.table(pre/'comparisons.csv',tests)
            g.seal(pre/'panel.sha256',list(pre.glob('*.csv'))+list(pre.glob('example-*.json')))
    g.save(d/'summary.json',summary)
    g.seal(d/'trial.sha256',[d/k for k in ('regular-inputs.jsonl','shift-inputs.jsonl','summary.json')]+[d/k/'panel.sha256'for k in PANELS])
    g.live()
if __name__=='__main__':
    if sys.argv[1:]==['--check']:g.gate();print('20S staged')
    else:run()
