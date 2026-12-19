"""Recompute the signed effects only from archived pair rows. Python standard library."""
from pathlib import Path
import math,statistics as stat,hashlib,csv,json,gzip,itertools
from collections import defaultdict, Counter
wd=Path(__file__).resolve().parent
p=wd/'results'
def tab(x):
    with (gzip.open(x,"rt",newline="") if x.suffix=='.gz' else x.open(newline=""))as f:return list(csv.DictReader(f))
def dump(n,rows):
    with (p/(n+'.csv')).open('w',newline='',encoding='utf-8')as f:
        writer=csv.DictWriter(f,fieldnames=rows[0]);writer.writeheader();writer.writerows(rows)
def first(r):
    q=[int(r[k])for k in ('z','x','y')]
    j=[int(r[k])for k in ('jz','jx','jy')]
    e=[int(r[k])for k in ('end_z','end_x','end_y')]
    assert e==[a+b for a,b in zip(q,j)]
    assert sum(map(abs,e))==int(r['error'])
    return j,e
def score(r):
    t=r['stop'];assert t in ('guard','fixed','exit','truncated') and int(r['cost'])<=25
    assert int(r['hit'])==int(t in ('guard','fixed') and all(int(r['end_'+k])==0 for k in 'zxy'))
    assert len(json.loads(r['moves_path']))+1==int(r['images'])==int(r['cost'])
def contrast(real,fake,runs_a,runs_b):
    ja,ea=first(real);jb,eb=first(fake)
    assert all(real[k]==fake[k]for k in ['volume','index','z','x','y','date'])
    a=int(real['error']);b=int(fake['error'])
    fields=dict(A_error=a,B_error=b,delta=b-a,abs_delta=abs(b-a),
        changed=int(ja!=jb),command_l1=sum(abs(i-j)for i,j in zip(ja,jb)),
        better=int(b<a),worse=int(b>a),tied=int(a==b),
        A_invalid=int(real['invalid']),B_invalid=int(fake['invalid']))
    for k,i,j in zip('zxy',ea,eb):
        fields['A_abs_'+k]=abs(i);fields['B_abs_'+k]=abs(j)
        fields['delta_'+k]=abs(j)-abs(i)
    for name,pref in [('multiH','unit'),('hybrid','coarse')]:
        u,v=runs_a[name],runs_b[name]
        assert u['base_hit']==v['base_hit']
        if ja==jb:assert u['moves_path']==v['moves_path']and u['stop']==v['stop']
        wa,wb=int(u['hit']),int(v['hit'])
        for r,k in [(u,'A'),(v,'B')]:
            fields.update({pref+'_'+k+'_'+metric:int(value) for metric,value in (
                ('exact',r['hit']),('exit',r['stop']=='exit'),('guard',r['stop']=='guard'),
                ('wrong',r['stop']in ('guard','fixed')and r['hit']=='0'),('timeout',r['stop']=='truncated'),
                ('cost',r['cost']),('guard_hit',r['stop']=='guard' and r['hit']=='1'))})
        fields[pref+'_search']=int(u['base_hit'])
        fields[pref+'_net_pp']=100*(wb-wa)
        fields[pref+'_rescued']=int(wb>wa)
        fields[pref+'_lost']=int(wb<wa)
        fields[pref+'_diverged']=int(u['moves_path']!=v['moves_path'])
        assert fields[pref+'_diverged']==fields['changed']
    fields['interaction_pp']=fields['unit_net_pp']-fields['coarse_net_pp']
    return fields
def means(rows,keys):
    return {k:stat.fmean(v[k]for v in rows) for k in keys}
def rule(ds):
    vals=[r['delta']for r in ds]
    n=len(vals)
    assert n==7
    a=stat.fmean(vals);sign=1 if a<0 else -1
    same=sum(v*sign<0 for v in vals)
    leave=[stat.fmean(vals[:k]+vals[k+1:]) for k in range(n)]
    nonzero=all(v*sign<0 for v in leave)
    passed=bool(abs(a)>=.1 and same>=6 and nonzero)
    return dict(date_delta=a,direction_dates=same,leave_min=min(leave),leave_max=max(leave),
        magnitude_pass=abs(a)>=.1,date_pass=same>=6,leave_pass=nonzero,trigger=passed,
        decision='smaller' if passed and a<0 else 'larger' if passed else 'inconclusive')
def main():
    ver=json.loads((p/'verification.json').read_bytes())
    lock=wd/'protocol.lock.json'
    assert hashlib.sha256(lock.read_bytes()).hexdigest()==ver['lock']
    assert json.loads(lock.read_bytes())['code']['summarize.py']==hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
    roster={r['v']:fold['date'] for fold in ver['folds'] for r in fold['checks']}
    assert len(roster)==40 and len(set(roster.values()))==7
    all_pairs=[];native=0
    for v,date in sorted(roster.items()):
        g=tab(p/(v+'-first.csv.gz'))
        firsts={(int(r['index']),int(r['draw'])):r for r in g}
        assert len(firsts)==len(g)
        eps=tab(p/(v+'-episodes.csv.gz'));by=defaultdict(dict)
        assert len(eps)==len(g)*2
        for e in eps:
            score(e)
            by[int(e['index']),int(e['draw'])][e['arm']]=e
        assert set(firsts)==set(by)
        n=len(firsts)//6
        audited=tab(p/(v+'-native.csv'));assert len(audited)==16
        native+=len(audited)
        assert all(r['date']==date and r['volume']==v for r in g)
        for i in range(n):
            for d0,d1 in [(-1,j)for j in range(5)]+[(0,1)]:
                a,b=(i,d0),(i,d1);r=firsts[a]
                f=contrast(r,firsts[b],by[a],by[b])
                all_pairs.append(dict(pair='draw'+str(d1)if d0<0 else 'repeat01',volume=v,date=date,index=i,z=r['z'],x=r['x'],y=r['y'],**f))
    assert len(all_pairs)==3424*6 and native==640
    keys=list(f)
    volumes=[];dates=[];overall=[];counts=[];gate={};loo=[]
    for arm in ['draw0','draw1','draw2','draw3','draw4','repeat01']:
        subset=[r for r in all_pairs if r['pair']==arm]
        local=[]
        for v,date in sorted(roster.items()):
            vs=[r for r in subset if r['volume']==v]
            local.append(dict(pair=arm,volume=v,date=date,n=len(vs),**means(vs,keys)))
        volumes.extend(local)
        daily=[]
        for date in sorted(set(roster.values())):
            vs=[r for r in local if r['date']==date]
            daily.append(dict(pair=arm,date=date,volumes=len(vs),n=sum(e['n']for e in vs),**means(vs,keys)))
        dates.extend(daily)
        for date in sorted(set(roster.values())):
            loo.append(dict(pair=arm,removed=date,delta=stat.fmean(r['delta']for r in daily if r['date']!=date)))
        for method,rows in [('equal_date',daily),('equal_volume',local),('all_starts',subset)]:
            overall.append(dict(pair=arm,weight=method,n=len(subset),**means(rows,keys)))
        counts.append(dict(pair=arm,n=len(subset),**{k:sum(r[k]for r in subset)for k in keys}))
        if arm=='draw0':
            gate=rule(daily)
            assert all(math.isclose(v['delta'],sum(v['delta_'+k] for k in 'zxy'),abs_tol=1e-10) for v in daily)
            bad=set(json.loads(lock.read_bytes())['nonconverged'])
            if bad:
                ok=[row for row in local if row['volume'] not in bad]
                ds=sorted({r['date']for r in ok})
                gate['fit_sensitivity']=dict(removed=sorted(bad),dates=len(ds),volumes=len(ok),
                     delta=stat.fmean(stat.fmean(r['delta']for r in ok if r['date']==d)for d in ds) if ds else None)
    dump('primary_pairs',[r for r in all_pairs if r['pair']=='draw0'])
    for k,t in [('volume',volumes),('date',dates),('overall',overall),('sums',counts),('leave_one_out',loo)]:dump(k,t)
    (p/'decision.json').write_text(json.dumps(dict(**gate,verified_native=native,starts=3424,dates=7,volumes=40,draws=5),indent=2))
    print(gate)
if __name__=='__main__':main()

