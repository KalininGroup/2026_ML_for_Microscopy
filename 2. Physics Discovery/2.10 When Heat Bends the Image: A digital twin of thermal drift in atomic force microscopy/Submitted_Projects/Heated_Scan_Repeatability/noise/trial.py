"""Evaluation for 18N. Each policy is a mapping of publicly supplied prefixes."""
import sys,json,time
from pathlib import Path as P
sys.path.insert(0,str(P(__file__).resolve().parent))
import numpy as np
from scipy.special import betaincinv
import controller18 as ctl,rescan15 as a,guard as g,floor16,decay16
plan=g.read(P(__file__).parent/'noise18.json')
PANELS=('regular1','regular3','novel1','novel_high','novel_low')
def tojson(o):
    if isinstance(o,np.ndarray):return o.tolist()
    if isinstance(o,np.generic):return o.item()
    raise TypeError(type(o))
def apparatus(i,stress):
    q=a.spec(i,plan['seed'])
    if stress:
        rng=np.random.default_rng(np.random.SeedSequence([plan['seed'],i,626]))
        z=int(rng.integers(3,6))
        t=np.r_[0,np.cumsum(rng.integers(18,116,size=z+1))]
        heat=np.r_[0.,rng.uniform(1,15,z),0.]
        q.update(profile=np.column_stack([t,heat]).tolist(),rate=(.95,1.05)[i%2],
              loads=np.full((6,3),(.95,1.05)[(i//2)%2]))
    return q
def perturb(i,panel):
    t=a.TICKS[:,None];c=np.arange(4)[None,:]
    if panel in ('regular1','novel1'):return .001,.001*np.sin(.037*t+c+i)
    if panel=='regular3':return .003,.003*(.65*np.cos(.123*t+i)+.35*np.sign(np.sin(.027*t+c+i)))
    return .001,np.full((len(t),4),.001 if panel=='novel_high'else -.001)
def choices(S,p,y,b,error):
    curves,bad=ctl.bounds(S,p,y,b,error)
    w={k:a.first(arr)for k,arr in curves.items()}
    # Historical strict comparison and no post hoc adaptation.
    def decay(x):
        v=decay16.predict(S.model,p,x,b)['decay_history']
        return a.first(v,np.nextafter(plan['prior_decay'],-np.inf))
    nominal=decay(y)
    w.update(decay=nominal,decay_plus2=min(a.END+1,nominal+2),decay_upper=decay(y+error),
             NE15=a.first(y[:,-1]-b[-1],plan['prior_ne']),fixed=414)
    return w,curves,bad
def evaluator(S,p,r,c,q):
    m=S.model
    tr,mon=a.actual(r,c);truth=a.first_safe(tr)
    assert np.exp(-(a.END+a.START)*r)@np.linalg.norm(c,axis=1)<1.-1e-7
    u=q['rate']*(m['U'].T@(m['n'].S*np.r_[q['source'],[1.]*4]))*a.terminal(p,r)
    box=floor16.mechanical_floor(m,r,u,details=False)
    return tr,mon,truth,box
def one(S,q,labels):
    i=q['i'];p=np.asarray(q['profile'])
    r,c,y,b=a.readout(q,S.model)
    record={}
    for label in labels:
        e,d=perturb(i,label)
        assert np.max(abs(d))<=e+1e-14
        tick=time.perf_counter()
        w,curves,bad=choices(S,p,y+d,b,e)
        record[label]=(w,curves,bad,time.perf_counter()-tick)
    tr,mon,truth,box=evaluator(S,p,r,c,q)
    B=box['first_safe_s'];answers={}
    for key,(w,curves,bad,batch) in record.items():
        w.update(box=B,oracle=truth)
        err={};gap=[];fail=[]
        for name,u in w.items():
            val=1.e12 if u>a.END else float(tr[u]if mon else a.exact(r,c,u))
            err[name]=val
            if name in curves:
                if u<=a.END:gap.append(val-float(curves[name][u]))
                if u<B or u>a.END:fail.append(name)
        chosen=w['combined']
        controlling=','.join(k for k in ['observer16','screen18','command18','shared_lag']if w[k]==chosen)
        excess=max(gap)if gap else 1.e12
        earlier=''if box['witness_lower_nm']is None else box['witness_lower_nm']
        # All-later upper bound at release and the explicit prior witness at B−1.
        row=dict(i=i,prior_s=int(p[-1,0]),max_excess=excess,conflict=int(bad.any()),
            protected_faults=','.join(fail),lead=controlling,batch_s=batch,monotone=int(mon),
            at_box_upper=box['certified_upper_nm'],prior_witness=earlier,
            bound_at_issue=''if chosen>a.END else float(curves['combined'][chosen]),
            **w,**{'release_'+k:(''if w[k]>a.END else float(arr[w[k]]))for k,arr in curves.items()})
        answers[key]=(row,err)
    return answers
def cp(k,n):return 1. if k==n else float(betaincinv(k+1,n-k,.95))
def tabulate(recs,draws,seed,live,rng=None):
    rows=[r for r,_ in recs];names=list(recs[0][1]);n=len(rows)
    wait=np.array([[r[k]for k in names]for r in rows])
    peak=np.array([[e[k]for k in names]for _,e in recs])
    index=names.index
    failed=(peak>1.)|(wait<wait[:,[index('oracle')]])|(wait>a.END)
    w=np.minimum(a.END,wait)
    prior=np.array([r['prior_s']for r in rows])
    time_s=prior[:,None]+w+256
    good=~failed
    rate=3600*good.sum(0)/time_s.sum(0)
    stats=[]
    for j,name in enumerate(names):
        k=int(failed[:,j].sum())
        stats.append(dict(method=name,n=n,mean_s=float(w[:,j].mean()),p95_s=int(np.quantile(w[:,j],.95,method='higher')),
            max_wait_s=int(w[:,j].max()),fail=k,one_side95=cp(k,n),defer=int((wait[:,j]>a.END).sum()),
            max_nm=float(peak[:,j].max())if np.all(wait[:,j]<=a.END)else '',
            fast_by_s=int(np.maximum(0,wait[:,index('oracle')]-w[:,j]).max()),valid_per_hr=float(rate[j])))
    checks=('union_control','observer16','shared_lag','four','decay','decay_plus2','screen18','box')
    if rng is None:rng=np.random.default_rng(seed)
    waits=[];rates=[];matrix=np.column_stack([w,good,prior]);K=len(names)
    for i in range(0,draws,256):
        live()
        counts=rng.multinomial(n,np.full(n,1/n),size=min(draws-i,256))
        proj=counts@matrix/n;tt=proj[:,:K]
        waits.append(tt);rates.append(3600*proj[:,K:2*K]/(tt+256.+proj[:,[-1]]))
    waits=np.concatenate(waits);rates=np.concatenate(rates)
    j=index('combined');B=index('box');U=index('observer16')
    contrasts=[]
    for rival in checks:
        l=index(rival);gain=w[:,l]-w[:,j]
        lo,hi=map(float,np.quantile(waits[:,l]-waits[:,j],[.025,.975]))
        vl,vh=map(float,np.quantile(rates[:,j]-rates[:,l],[.025,.975]))
        contrasts.append(dict(control=rival,mean_seconds=float(gain.mean()),lo95=lo,hi95=hi,
           mean_extra_valid_per_h=float(rate[j]-rate[l]),rate_lo=vl,rate_hi=vh,
           faster=int((gain>0).sum()),same=int((gain==0).sum()),slower=int((gain<0).sum())))
    gap=int((w[:,U]-w[:,B]).sum());recovered=int((w[:,U]-w[:,j]).sum())
    valid=all(not x['conflict']and not x['protected_faults'] and x['max_excess']<=1.e-8 for x in rows)
    diag=dict(n=n,conflicts=sum(x['conflict'] for x in rows),
         worst_realized_excess=max(x['max_excess']for x in rows),max_batch_s=max(x['batch_s']for x in rows),
         nonmono=sum(1-x['monotone']for x in rows),failures=sum(bool(x['protected_faults'])for x in rows),
         mean_extra_over_box=float((w[:,j]-w[:,B]).mean()),matched_box=int((w[:,j]==w[:,B]).sum()),
         recovered_fraction=None if gap<=0 else recovered/gap,
         pass_primary=bool(valid and not failed[:,j].any() and contrasts[0]['lo95']>2 and contrasts[0]['rate_lo']>0))
    return stats,contrasts,diag
def run():
    g.start('trial');out=g.OUT
    S=ctl.prepare(a.setup());summary={}
    start=0
    for tag,n,panels in [('regular',plan['regular'],PANELS[:2]),('shift',plan['shifted'],PANELS[2:])]:
        results={k:[]for k in panels}
        data=out/(tag+'-inputs.jsonl')
        with data.open('x')as f:
            for i in range(start,start+n):
                if i%8==0:g.live()
                if i%16==0:print(tag,i-start,n,round(g.cpu(),2),flush=True)
                q=apparatus(i,tag=='shift')
                print(json.dumps(q,default=tojson,separators=(',',':')),file=f)
                sample=one(S,q,panels)
                for k in panels:results[k].append(sample[k])
        start+=n
        for k,rows in results.items():
            g.live();pre=out/k;pre.mkdir(mode=0o700)
            g.table(pre/'waits.csv',[r for r,_ in rows])
            g.table(pre/'peaks.csv',[dict(i=r['i'],**e)for r,e in rows])
            stats,c,diag=tabulate(rows,plan['draws'],plan['bseed']+PANELS.index(k),g.live)
            summary[k]=diag
            g.table(pre/'summary.csv',stats);g.table(pre/'contrasts.csv',c)
            g.seal(pre/'panel.sha256',[pre/n for n in ['waits.csv','peaks.csv','summary.csv','contrasts.csv']])
        print('panel closed',tag,g.cpu(),flush=True)
    g.save(out/'summary.json',summary)
    g.seal(out/'trial.sha256',[out/x for x in ('regular-inputs.jsonl','shift-inputs.jsonl','summary.json')]+[out/k/'panel.sha256'for k in PANELS])
    g.live()
if __name__=='__main__':
    if sys.argv[1:]==['--check']:g.gate();print('18N signed input verification passed')
    else:run()
