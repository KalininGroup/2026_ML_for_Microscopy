"""Matched-cost portfolio of full-heating and fixed-report thermal estimators, 21R."""
import sys,json,time
from pathlib import Path as P
sys.path.insert(0,str(P(__file__).resolve().parent))
import numpy as np
from scipy.special import betaincinv
from scipy.signal import lfilter
import guard as g,controller18 as ctl,rescan15 as a,simple19,features16,decay16
plan=g.read(P(__file__).parent/'risk21.json')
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
from scipy.special import bdtr
NAMES=('ridge','decay','NE','thermal')
def inputs(m,q):
    p,r,c,y,b,u=live_data(m,q)
    peak,mon=a.actual(r,c)
    assert np.exp(-(a.END+a.START)*r)@np.linalg.norm(c,axis=1)<1.-1.e-7
    h=int(p[-1,0])
    return p,r,c,y,b,peak,mon,h
def phase(i):
    return float(np.random.default_rng(np.random.SeedSequence([plan['seed'],i,834603])).uniform(0,2*np.pi))
def perturbation(label,t,H):
    if label.startswith('regular'):return perturb(t,label,H)
    e=.001 if label.endswith('1')else .003
    z=np.full((H+1801,4),e if label.startswith('up')else -e);z[0]=0.
    return e,z
def training(m,label):
    for i in range(plan['setup']):
        if i%32==0:g.live()
        p,r,c,y,b,z,mon,H=inputs(m,draw(i,False));_,err=perturbation(label,phase(i),H)
        yield p,y[H:]+err[H:],b,z,a.predict(m,p,y[H:],b)['nominal']
def scores(S,K,p,y,b,e,fit):
    H=int(p[-1,0]);cool=y[H:]
    old,flags=ctl.bounds(S,p,cool,b,e)
    strong=simple19.predict(K,p,y,b,e,details=True)
    held=flags|strong['conflict']
    fallback=np.where(held,np.inf,np.minimum(old['combined'],strong['single']))
    ridge=features16.predict(S.model,p,cool,b,fit,nominal=a.predict(S.model,p,cool,b)['nominal'])['ridge16']
    decay=decay16.predict(S.model,p,cool,b)['decay_history']
    v=np.stack([ridge,decay,cool[:,-1]-b[-1],fallback])
    v[:,held]=np.inf
    return v,held
def calibrate(Z):
    m=len(Z)
    k=max(i for i in range(1,m+1)if bdtr(i-1,m,.01)<=.05/8)
    return k,np.partition(Z,k-1,axis=0)[k-1]
def actions(V,lim):
    w={'protected':a.first(V[-1])}
    for j,name in enumerate(NAMES):
        ok=np.flatnonzero(V[j]<lim[j])
        w[name]=min(w['protected'],int(ok[0])if len(ok)else a.END+1)
    return w
def score_list(rows,draws,rng,live):
    hist=np.asarray([r['prior_s']for r in rows]);n=len(rows)
    names=('protected',*NAMES)
    d=np.array([[r[k]for k in names]for r in rows])
    z=np.array([[r[k+'_nm']for k in names]for r in rows])
    bad=(d>a.END)|(d<np.array([r['oracle']for r in rows])[:,None])|(z>1.)
    w=d.clip(max=a.END);hours=(hist[:,None]+w+256).sum(0)/3600.
    rate=(~bad).sum(0)/hours
    mat=np.column_stack((w,~bad,hist));W=[];V=[]
    for j in range(0,draws,128):
        live();b=rng.multinomial(n,np.full(n,1./n),size=min(draws-j,128));x=b@mat/n
        W.append(x[:,:5]);V.append(3600*x[:,5:10]/(x[:,[-1]]+256+x[:,:5]))
    W=np.concatenate(W);V=np.concatenate(V)
    stats=[]
    for j,k in enumerate(names):
        u=int(bad[:,j].sum())
        stats.append(dict(name=k,n=n,mean_s=float(w[:,j].mean()),p95_s=int(np.quantile(w[:,j],.95,method='higher')),
            error_count=u,failed_rate=u/n,upper95=(1. if u==n else float(betaincinv(u+1,n-u,.95))),
            defer=int((d[:,j]>a.END).sum()),max_nm=float(z[:,j].max()),valid_per_h=float(rate[j])))
    terms=[]
    for group,ix in [('all',[0,2,3,4]),('protected',[0]),('decay',[2]),('thermal',[4])]:
        f=min(ix,key=lambda j:w[:,j].mean());b=max(ix,key=lambda j:rate[j])
        lo,hi=map(float,np.quantile(W[:,ix].min(1)-W[:,1],[.025,.975]))
        vl,vh=map(float,np.quantile(V[:,1]-V[:,ix].max(1),[.025,.975]))
        terms.append(dict(group=group,fastest=names[f],best_rate=names[b],wait_saved=float((w[:,f]-w[:,1]).mean()),
          lo=lo,hi=hi,gain_hr=float(rate[1]-rate[b]),vl=vl,vh=vh))
    ok=bool(terms[0]['lo']>2. and terms[0]['vl']>0. and stats[1]['upper95']<.01 and not stats[1]['defer']
        and not any(r['conflict']for r in rows)and stats[1]['error_count']<=next(r['error_count']for r in stats if r['name']==terms[0]['fastest']))
    return stats,terms,ok
def run():
    g.start('trial');out=g.OUT;m=a.setup();S=ctl.prepare(m);K=simple19.prepare(m)
    regular=['regular1','regular3']
    fit={z:features16.fit(m,training(m,z))for z in regular}
    g.save(out/'fit.json',json.loads(json.dumps(fit,default=cast)))
    cal={k:[] for k in regular};start=plan['setup']
    for i in range(start,start+plan['calibrate']):
        if i%8==0:g.live()
        if i%64==0:print('calibration',i-start,g.cpu(),flush=True)
        p,r,c,y,b,tr,mon,H=inputs(m,draw(i,False))
        w=a.first_safe(tr)
        for k in regular:
            e,delta=perturbation(k,phase(i),H)
            V,fl=scores(S,K,p,y+delta,b,e,fit[k]);assert not fl.any()
            cal[k].append(np.min(V[:,:w],axis=1)if w else np.full(4,np.inf))
    cuts={k:calibrate(np.stack(v))for k,v in cal.items()}
    g.to_npz(out/'thresholds.npz',**{k:np.stack(v)for k,v in cal.items()})
    g.save(out/'cuts.json',{k:dict(rank=j,values=v.tolist())for k,(j,v)in cuts.items()})
    g.seal(out/'frozen.sha256',[out/t for t in ['cuts.json','thresholds.npz','fit.json']])
    print('locked',g.sha(out/'frozen.sha256'),g.cpu(),flush=True)
    start+=plan['calibrate'];summary={}
    for mode,n,keys in [('test',plan['test'],regular),('shift',plan['shift'],['up1','down1','up3','down3'])]:
        groups={k:[]for k in keys};meta=[]
        for i in range(start,start+n):
            if i%8==0:g.live()
            if i%32==0:print(mode,i-start,g.cpu(),flush=True)
            q=draw(i,mode=='shift');meta.append(json.dumps(q,default=cast,separators=(',',':')));p,r,c,y,b,tr,mon,H=inputs(m,q);oracle=a.first_safe(tr)
            for k in keys:
                src='regular'+k[-1];lim=cuts[src][1];e,delta=perturbation(k,phase(i),H)
                tic=time.perf_counter();V,fl=scores(S,K,p,y+delta,b,e,fit[src])
                w=actions(V,lim)
                rec=dict(i=i,prior_s=H,oracle=oracle,phase=phase(i),conflict=int(fl.any()),batch_s=time.perf_counter()-tic,**w)
                for name,t in w.items():
                    rec[name+'_nm']=1.e12 if t>a.END else float(tr[t]if mon else a.exact(r,c,t))
                    j=NAMES.index(name) if name!='protected'else 3
                    rec[name+'_earlier']=float(V[j,:t].min())if t else 1.e12
                    rec[name+'_now']=float(V[j,t])if t<=a.END else 1.e12
                groups[k].append(rec)
        with (out/(mode+'-inputs.jsonl')).open('x')as f:print('\n'.join(meta),file=f)
        for k,rows in groups.items():
            d=out/k;d.mkdir();g.table(d/'releases.csv',rows)
            rng=np.random.default_rng(plan['bseed']+['regular1','regular3','up1','down1','up3','down3'].index(k))
            table,comparisons,ok=score_list(rows,plan['draws'],rng,g.live)
            g.table(d/'outcomes.csv',table);g.table(d/'paired.csv',comparisons)
            g.seal(d/'report.sha256',list(d.glob('*.csv')))
            summary[k]=dict(criteria=ok,conflicts=sum(r['conflict']for r in rows),worst_batch_s=max(r['batch_s']for r in rows))
        start+=n
    g.save(out/'summary.json',summary)
    g.seal(out/'trial.sha256',[out/'frozen.sha256',out/'summary.json',out/'test-inputs.jsonl',out/'shift-inputs.jsonl']+[out/k/'report.sha256'for k in groups_all()])
    g.live()
def groups_all():return ['regular1','regular3','up1','down1','up3','down3']
if __name__=='__main__':
    if sys.argv[1:]==['--check']:g.gate();print('21R locked')
    else:run()
