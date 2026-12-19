"""Recompute all results using only the archived episode records and Python + numpy."""
from pathlib import Path
import numpy as np,json,csv,hashlib,statistics,sys
from itertools import product
from statistics import fmean
home=Path(__file__).resolve().parent
out=home/'results'
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def load(p):return json.loads(p.read_bytes())
def put(name,rows,check):
    import io
    buf=io.StringIO(newline='')
    wr=csv.DictWriter(buf,fieldnames=list(rows[0]),lineterminator='\n')
    wr.writeheader();wr.writerows(rows)
    store(name+'.csv',buf.getvalue(),check)
def store(n,s,check):
    path=out/n
    if check:assert path.read_bytes()==s.encode(),n
    else:path.write_bytes(s.encode())
def test(vals):
    assert len(vals)==7
    omit=[fmean(vals[:k]+vals[k+1:]) for k in range(7)]
    a=fmean(vals);n=sum(v>0 for v in vals)
    return dict(mean_pp=a,positive=n,min_leave_pp=min(omit),max_leave_pp=max(omit),passes=bool(a>=5 and n>=6 and min(omit)>0))
def report(check=False):
    lock=home/'lock.json'
    l=load(lock);runs=load(out/'runs.json')
    assert runs['lock']==sha(lock) and all(sha(home/x)==h for x,h in l['files'].items())
    dates=sorted(l['dates'].values());dates=sorted(set(dates))
    assert len(dates)==7
    vols=l['dates'];hits=[];change=[];sizes={};count=0;paired=[];stress=[]
    for path,hsh in runs['tune'].items():assert sha(out/path)==hsh
    def csvrows(path):
        with (out/path).open(newline='',encoding='utf8')as f:return list(csv.DictReader(f))
    candidates=csvrows('candidates.csv')
    selections=csvrows('selected.csv')
    assert len(candidates)==40*2*2*12 and len(selections)==7*2*2
    from fractions import Fraction
    for s in selections:
        configs=[]
        for i in range(12):
            part=[r for r in candidates if r['kind']==s['kind'] and r['mode']==s['mode'] and int(r['config'])==i and r['day']!=s['test_date']]
            assert sorted(x['volume']for x in part)==sorted(v for v in vols if vols[v]!=s['test_date'])
            def total(key):
                return sum(sum(Fraction(int(x[key]),int(x['n'])) for x in part if x['day']==date)/sum(x['day']==date for x in part)for date in dates if date!=s['test_date'])
            configs.append((-total('hits'),total('cost'),i))
        assert min(configs)[-1]==int(s['config'])
    for fold in runs['folds']:
        d=fold['test_date']
        assert sorted(fold['test'])==sorted(v for v in vols if vols[v]==d)
        assert sorted(fold['training'])==sorted(v for v in vols if vols[v]!=d)
        for rec in fold['checks']:
            v=rec['v'];k=rec['kind'];assert v in fold['test']
            p=out/(v+'-'+k+'.npz');assert sha(p)==rec['sha']
            with np.load(p,allow_pickle=False)as data:
                loc=data['locations'].astype(int);r=data['results'];names=data['arms'].tolist()
                assert data['reasons'].tolist()==['fixed','guard','exit','truncated','prior']
                assert data['fields'].tolist()==['end_z','end_x','end_y','cost','images','travel','unique','reason']
            h=l['half'][v];m=h-1
            n=len(loc);trans=k=='translated'
            assert n==rec['starts']==(8*(2*m)**3 if trans else 6*h*(2*h-1)**2)
            assert (k,v)not in sizes and len(np.unique(loc,axis=0))==n
            sizes[k,v]=n
            c,q=loc[:,:3],loc[:,3:]
            if trans:
                assert np.all(abs(c)==1) and np.all(abs(q)<=m) and np.all(abs(q-c)<=m)
                reflo=np.full_like(c,-m);refhi=-reflo;lo,hi=c-m,c+m
            else:
                assert np.all(np.abs(c).sum(1)==1)
                reflo=np.full_like(c,-h);refhi=-reflo;lo=np.where(c==1,-1,-h);hi=np.where(c==-1,1,h)
                assert np.all(q>lo) and np.all(q<hi)
            assert r.shape==(2,len(names),n,8)
            outcomes={}
            for side,(lower,upper) in enumerate(((reflo,refhi),(lo,hi))):
                for i,name in enumerate(names):
                    a=r[side,i]
                    if not side and name in ('blind','shortlist'):
                        assert np.all(a==-99);continue
                    reason=a[:,-1];cost=a[:,3];paid=a[:,4];exit_=reason==2
                    assert np.isin(reason,[0,1,2,4]).all() and np.all((cost>=paid)&(paid>=1)&(cost<=25))
                    assert np.all((a[:,6]<=paid)&(a[:,6]>=1)&(a[:,5]>=0))
                    if not name.startswith('axes'):assert np.array_equal(cost,paid)
                    assert np.array_equal(exit_,np.any((a[:,:3]<lower)|(a[:,:3]>upper),axis=1))
                    if name.startswith('safe')or name in ('blind','shortlist'):assert not exit_.any()
                    hit=(a[:,:3]==0).all(axis=1)&~exit_
                    if name=='blind':assert hit.sum()==((2*m+1)**3 if trans else n//2) and int(paid.max())<=2
                    if name=='shortlist':assert int(paid.max())<=10
                    if side and name in ('tuned','safeTuned'):
                        mode='strict' if name=='tuned' else 'known'
                        idx=next(s['config']for s in selections if s['test_date']==d and s['kind']==k and s['mode']==mode)
                        row=next(s for s in candidates if s['volume']==v and s['config']==idx and s['kind']==k and s['mode']==mode)
                        assert hit.sum()==int(row['hits']) and cost.sum()==int(row['cost'])
                    if side and not trans and name in ('learn','pos4','neg4'):
                        for sg in (-1,1):
                            mask=c[:,0]==sg
                            stress.append(dict(v=v,date=d,side=sg,arm=name,n=int(mask.sum()),rate=float(hit[mask].mean()*100)))
                    outcomes[side,name]=hit,exit_
                    count+=n
                    hits.append(dict(kind=k,v=v,date=d,side=side,arm=name,n=n,exact=int(hit.sum()),exit=int(exit_.sum()),
                        wrong=int((~(hit|exit_)).sum()),guard=int((reason==1).sum()),rate=100*float(hit.mean()),exit_rate=100*float(exit_.mean()),
                        wrong_rate=100*float((~(hit|exit_)).mean()),cost=float(cost.mean()),images=float(paid.mean()),travel=float(a[:,5].mean())))
            for side in (0,1):
                for a,b in [('learn','search'),('safeH','safe'),('coarseH','coarse'),('axesH','axes'),('learn','tuned'),('safeH','safeTuned')]:
                    ah,ae=outcomes[side,a];bh,be=outcomes[side,b]
                    f=lambda j:float(np.mean(j)*100)
                    assert not (ah&ae).any() and not (bh&be).any()
                    wall=f(ah&be)-f(bh&ae)
                    inside=f(ah&~bh&~be)-f(bh&~ah&~ae)
                    assert abs(wall+inside-(f(ah)-f(bh)))<1e-10
                    paired.append(dict(kind=k,v=v,date=d,side=side,a=a,b=b,n=n,gain_pp=f(ah)-f(bh),
                      wall_pp=wall,inside_pp=inside,won_exit=int((ah&be).sum()),lost_exit=int((bh&ae).sum()),
                      won_wrong=int((ah&~bh&~be).sum()),lost_wrong=int((bh&~ah&~ae).sum())))
            for name in ('search','learn','coarse','coarseH','axes','axesH','probe','tuned','pos4','neg4'):
                u,e=outcomes[0,name];w,f=outcomes[1,name]
                common=~(e|f);a,b=r[:,names.index(name)]
                assert np.array_equal(a[common],b[common])
                assert not np.any(u&~w&~f) and not np.any(~u&w&~e)
                if not trans:assert not np.any(w&~u) and not np.any(e&~f)
                change.append(dict(kind=k,v=v,date=d,arm=name,n=n,lost=int((u&~w).sum()),gained=int((~u&w).sum()),
                    common=int(common.sum()),both_exit=int((e&f).sum()),ref_only_exit=int((e&~f).sum()),shift_only_exit=int((~e&f).sum())))
    assert len(sizes)==80 and count==runs['total']
    put('volumes',hits,check);put('switches',change,check);put('paired',paired,check)
    put('focus_weights',stress,check)
    def grouped(data,keys):
        groups={}
        for r in data:groups.setdefault(tuple(r[x]for x in keys),[]).append(r)
        ans=[]
        for key,rs in sorted(groups.items()):
            fields=dict(zip(keys,key))
            for a in ('n','exact','exit','wrong','guard'):fields[a]=sum(x[a]for x in rs)
            for a in ('rate','exit_rate','wrong_rate','cost','images','travel'):fields[a]=fmean(x[a]for x in rs)
            ans.append(fields)
        return ans
    daily=grouped(hits,['kind','side','arm','date'])
    overall=grouped(daily,['kind','side','arm'])
    put('dates',daily,check);put('overall',overall,check)
    rates={(x['kind'],x['side'],x['arm'],x['date']):x['rate'] for x in daily}
    pairs=[('learn','search'),('learn','swap'),('learn','probe'),('learn','coarse'),('coarseH','coarse'),('axesH','axes'),
           ('safeH','safe'),('safeH','learn'),('safe','search'),('learn','tuned'),('safeH','safeTuned'),('pos4','learn'),('neg4','learn')]
    contrasts=[]
    for k in ('translated','wall'):
        for side in (0,1):
            extra=[('safeH','safe2'),('safe2H','safe2'),('safeH','safeProbe'),('safeH','safeSwap')]if k=='translated'else []
            if side:extra+=[('learn','blind'),('safeH','blind'),('shortlist','blind'),('safeH','shortlist')]
            for a,b in pairs+extra:
                vals=[rates[k,side,a,d]-rates[k,side,b,d]for d in dates]
                contrasts.append(dict(kind=k,side=side,a=a,b=b,**dict(zip(dates,vals)),**test(vals)))
    put('contrasts',contrasts,check)
    def get(k,side,a,b):
        return next(x for x in contrasts if (x['kind'],x['side'],x['a'],x['b'])==(k,side,a,b))
    summary=dict(episodes=count,counts={k:sum(n for (i,_),n in sizes.items()if i==k)for k in ('translated','wall')})
    for k in ('translated','wall'):
        s=get(k,1,'learn','tuned');r=get(k,0,'learn','tuned')
        gain=test([s[d] for d in dates])
        gain.update(vs_swap_pp=get(k,1,'learn','swap')['mean_pp'],vs_coarse_pp=get(k,1,'learn','coarse')['mean_pp'],
            shift_of_gain_pp=s['mean_pp']-r['mean_pp'],reference_pp=r['mean_pp'],
            bounded_gain_pp=get(k,1,'safeH','safeTuned')['mean_pp'],unit_gain_pp=get(k,1,'learn','search')['mean_pp'])
        gain['supports_corrections']=gain['passes'] and gain['vs_swap_pp']>=5
        summary[k]=gain
    store('assessment.json',json.dumps(summary,indent=2,allow_nan=False),check)
    print(json.dumps(summary,indent=2))
if __name__=='__main__':report('--check' in sys.argv)
