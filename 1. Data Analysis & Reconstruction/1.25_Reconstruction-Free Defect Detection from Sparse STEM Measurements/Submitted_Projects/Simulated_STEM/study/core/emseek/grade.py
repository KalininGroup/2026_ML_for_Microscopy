"""Evaluate the sealed physical rank records using the unmodified YOLO matcher."""
import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parent))
from common import *
from itertools import product
from collections import Counter
import policy
import numpy as np
sys.path.insert(0,str(K))
import benchmark
DRAWS=10000
def scored(row,y,params):
    k=row['code']
    assert y.ndim==2 and y.shape[1]==2 and len(y)>0
    for a in ARMS:
        r=row['pair'][a]
        v=np.array(r['ranked'],float).reshape(-1,3)
        valid=r['status']=='issued'
        if valid:assert len(v)==150 and digest(v.tobytes())==r['ranking_sha256'] and np.all(np.diff(v[:,2])<=0)
        else:assert not len(v)
        scores={}
        for rule in rules(k):
            d=row['decisions'][a][rule];n=d['n']
            p=policy.take(v,rule,params[str(k)][a])
            assert bool(d['valid'])==(p is not None) and n==(p or 0)
            if n not in scores:
                calls=[dict(x_px=x,y_px=y0,score=s) for x,y0,s in v[:n]]
                scores[n]=benchmark.compare.metrics(calls,y)
            m=scores[n];hits=m['hits']
            t_ms=r['readout_ms']+d['ms']
            full=r['attempt_ms']+d['ms']+row['validation_ms']+row['mask_ms']+row['packet_ms']
            assert n==hits+m['false_calls'] and m['truth']==hits+m['misses']==len(y)
            yield dict(fid=row['fid'],code=k,stress=row['stress'],arm=a,rule=rule,positions=row['positions'],
                status=r['status'],valid=d['valid'],cause=r.get('reason',''),charges=CAPS.get(rule,n),
                calls=n,hits=hits,truth=len(y),miss=len(y)-hits,false_calls=n-hits,
                location_sum=hits*(m['mean_error_px'] or 0.),passed=bool(d['valid'] and n and 10*hits>=9*n and 4*hits>=3*len(y)),
                readout_ms=t_ms,total_ms=full)
def ci(x):
    if not np.isfinite(x).all():return None,None
    return tuple(float(q) for q in np.quantile(x,[.025,.975]))
def calc(records,stress,ix):
    stresslist=STRESSES if stress=='pooled' else (stress,)
    def vec(k):return np.array([[records[i,s][k] for s in stresslist] for i in IDS])
    def numbers(k):return vec(k).sum(axis=1)
    n,h,y=[numbers(k) for k in ('calls','hits','truth')]
    H=int(h.sum());N=int(n.sum());Y=int(y.sum())
    z=vec('passed').all(axis=1).astype(int)
    table=dict(views=len(IDS)*len(stresslist),parents=len(IDS),passed=int(z.sum()),truth=Y,calls=N,hits=H,
               false_calls=N-H,miss=Y-H,charges=int(numbers('charges').sum()),
               withheld=int((~vec('valid')).sum()),failed_fits=int((vec('status')!='issued').sum()),
               mean_error_px=float(numbers('location_sum').sum()/H) if H else None,
               precision=H/N if N else None,recall=H/Y,f1=2*H/(Y+N))
    b_h=h[ix].sum(axis=1);b_n=n[ix].sum(axis=1);b_y=y[ix].sum(axis=1)
    reps=dict(f1=2*b_h/(b_n+b_y),precision=np.divide(b_h,b_n,out=np.full(len(ix),np.nan),where=b_n>0),
              recall=b_h/b_y,pass_rate=z[ix].mean(axis=1),hits_per_parent=b_h/len(IDS))
    table['pass_rate']=float(z.mean());table['hits_per_parent']=H/len(IDS)
    for name in ('readout_ms','total_ms'):
        x=vec(name);table[name]=float(np.median(x));table['average_'+name]=float(x.mean())
        reps[name]=np.median(x[ix].reshape(len(ix),-1),axis=1)
    for key in ('precision','recall'):
        table[key+'_lo'],table[key+'_hi']=ci(reps[key])
    return table,reps,z
def evaluate(records,ix,dest):
    grid={(r['code'],r['rule'],r['arm'],r['fid'],r['stress']):r for r in records}
    assert len(grid)==len(records)==sum(len(rules(k)) for k in UNITS)*len(IDS)*4
    stats=[];pairs=[];gaps={};named={};fail=[]
    for k in UNITS:
        for a,s in product(ARMS,STRESSES):
            counts=Counter(grid[k,'archived',a,i,s]['cause'] or 'issued' for i in IDS)
            for reason,n in counts.items():fail.append(dict(fraction=TAGS[k],arm=a,stress=s,reason=reason,n=n))
        for rule,st in product(rules(k),(*STRESSES,'pooled')):
            arms=[]
            for a in ARMS:
                block={(i,s):grid[k,rule,a,i,s] for i,s in product(IDS,STRESSES)}
                g=calc(block,st,ix)
                stats.append(dict(fraction=TAGS[k],rule=rule,stress=st,arm=a,**g[0]))
                named[k,rule,st,a]=g[0];arms.append(g)
            (first,x,f),(second,v,g)=arms
            for metric in ('f1','readout_ms','total_ms','pass_rate','hits_per_parent'):
                lo,hi=ci(x[metric]-v[metric]);a,b=first[metric],second[metric]
                pairs.append(dict(fraction=TAGS[k],rule=rule,stress=st,metric=metric,direct=a,completed=b,
                         delta=a-b,low=lo,high=hi,direct_only_pass=int((f>g).sum()) if metric=='pass_rate' else None,
                         completed_only_pass=int((f<g).sum()) if metric=='pass_rate' else None))
                gaps[k,rule,st,metric]=(lo,hi)
    rows(dest/'summary.csv',stats);rows(dest/'paired.csv',pairs);rows(dest/'fit.csv',fail)
    def at(a,s):return named[8,'continuous',s,a]
    def gap(k):return gaps[8,'continuous','pooled',k]
    def floors(q):return q['precision'] is not None and q['precision']>=.90 and q['recall']>=.75 and q['readout_ms']<100
    def nonempty(a,s):return at(a,s)['calls']>0
    nonzero=all(nonempty(a,s) for a,s in product(ARMS,STRESSES))
    relative=dict(nonempty=nonzero,f1=bool(nonzero and gap('f1')[0]>-.01 and gap('f1')[1]<.01),
                  read=gap('readout_ms')[1]<0,total=gap('total_ms')[1]<0)
    absolute={a:{s:floors(at(a,s)) for s in (*STRESSES,'pooled')} for a in ARMS}
    resolved=all(at(a,'pooled')['withheld']==0 for a in ARMS)
    dump(dest/'decision.json',dict(relative=all(relative.values()),criteria=relative,absolute=absolute,
           resolved=resolved,practical=all(relative.values()) and all(absolute['direct'].values()) and resolved,
           historical_ids=True,independence_verified=False))
def main():
    start();verify(O/'frozen.sha256');verify(O/'predictions.sha256')
    params=policy.prepare(pin_params())
    with (O/'predictions.jsonl').open() as f:pred=[json.loads(r) for r in f]
    assert len(pred)==210
    assert {(r['fid'],r['code'],r['stress']) for r in pred}==set(product(IDS,UNITS,STRESSES))
    # Only now open references.
    labels={}
    for i in IDS:
        p=member(i,True);y=benchmark.read_labels(p)
        assert len(y)>0 and p==member(i,True)
        labels[i]=y
    guard()
    outputs=[]
    for j,r in enumerate(pred):
        if j%60==0:guard()
        outputs.extend(scored(r,labels[r['fid']],params))
    rows(O/'attempts.csv',outputs)
    ix=np.random.default_rng(196216961).integers(0,len(IDS),size=(DRAWS,len(IDS)))
    evaluate(outputs,ix,O)
    verify(O/'predictions.sha256')
    seal('grade',['summary.csv','paired.csv','fit.csv','attempts.csv','decision.json'])
    guard()
if __name__=='__main__':
    if sys.argv[1:]==['--check']:pins();print('import verified',Path(__file__).name)
    else:main()
