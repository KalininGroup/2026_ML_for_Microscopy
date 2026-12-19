"""Offline arithmetic and content checks for the public-free aggregate supplement. No imports outside the standard library."""
from pathlib import Path
import csv, hashlib, json, math
ROOT=Path(__file__).resolve().parent
def rows(name):
    with (ROOT/name).open(newline='',encoding='utf-8') as f:return list(csv.DictReader(f))
def cp(k,n):
    """Solve Pr_p(X <= k)=.05 by monotone bisection. This is one-sided."""
    if k==n:return 1.
    a,b=0.,1.
    for _ in range(70):
        p=(a+b)/2
        c=sum(math.comb(n,j)*p**j*(1-p)**(n-j) for j in range(k+1))
        if c>.05:a=p
        else:b=p
    return (a+b)/2
def equal(x,y):assert math.isclose(float(x),float(y),abs_tol=1e-10,rel_tol=1e-10),(x,y)
def main():
    if not __debug__:raise ValueError('Enable Python assertions')
    for r in (ROOT/'SHA256SUMS').read_text().splitlines():
        key,name=r.split('  ',1)
        p=ROOT/name
        assert p.parent==ROOT and not p.is_symlink()
        assert hashlib.sha256(p.read_bytes()).hexdigest()==key,name
    tally={(r['reader'],r['rule']):r for r in rows('counts.csv')}
    summary={(r['reader'],r['rule'],r['band'],r['condition']):r for r in rows('summary.csv')}
    gates={(r['reader'],r['rule']):r for r in rows('gates.csv')}
    assert len(tally)==len(gates)==26 and len(summary)==468
    for (a,r,b,c),q in summary.items():
        h,f,miss,n,t=map(int,[q[k] for k in ['hits','false_calls','miss','calls','truth']])
        assert h+f==n and h+miss==t and h-4*f==int(q['utility4'])
        if n:equal(q['precision'],h/n)
        if t:equal(q['recall'],h/t)
        if n+t:equal(q['f1'],2*h/(n+t))
        if c=='both':
            for f in ('hits','calls','miss','false_calls','truth','withheld','new_calls','new_true','new_false','top1_hit'):
                assert int(q[f])==sum(int(summary[a,r,b,w][f]) for w in ('native','noisy'))
    for (a,r),v in tally.items():
        assert v['supported']==gates[a,r]['calibrated']=='True'
        assert v['setup']==gates[a,r]['paid_setup']
        for b in ('one','few','low','dense'):assert v[b]==summary[a,r,b,'both']['success']
        assert int(v['low'])==int(v['one'])+int(v['few'])
        q=summary[a,r,'all','both']
        assert all(v[key]==q[key] for key in ('hits','false_calls','utility4'))
        assert v['intact']==q['incidents']
        equal(v['upper'],cp(int(v['intact']),288))
    primary=tally['direct','margin4'];base=tally['direct','max96']
    result=json.loads((ROOT/'decision.json').read_text())
    assert cp(8,288)<=.05<cp(9,288)
    assert not result['technical'] and not result['advancement']
    assert int(primary['intact'])==11 and result['gains']['low']==12
    assert int(primary['hits'])-int(base['hits'])==result['extra_true']==61
    assert int(primary['false_calls'])-int(base['false_calls'])==result['extra_false']==50
    candidates={k:v for k,v in tally.items() if k!=('direct','margin4') and k[1]!='max48'}
    assert len(candidates)==23
    for key,v in [('best',candidates),('best_cheaper',{k:r for k,r in candidates.items() if int(r['setup'])<416}),
                  ('best_direct',{k:r for k,r in candidates.items() if k[0]=='direct'})]:
        w=max(v,key=lambda k:(int(v[k]['low']),-int(v[k]['intact']),-int(v[k]['setup'])))
        assert w==(result[key]['reader'],result[key]['rule'])
        assert int(primary['low'])-int(v[w]['low'])==result[key]['gain']
    p=rows('paired.csv');assert len(p)==130
    for row in p:
        k=row['band'];n=288 if k=='intact' else (384 if k=='low' else (48 if k=='dense' else 192))
        a,r=row['other_reader'],row['other_rule']
        assert row['first']==primary[k] and row['second']==tally[a,r][k]
        delta=int(row['wins'])-int(row['losses'])
        assert int(row['first'])-int(row['second'])==delta
        equal(delta/n,row['delta'])
    assert float(gates['completed','max96']['threshold'])==128. and tally['completed','max96']['one']=='0'
    assert all(int(summary[a,'max96','one','both']['top1_hit'])==360 for a in ('direct','completed'))
    costs=rows('costs.csv')
    assert all(int(x['n'])*209715==int(x['positions']) for x in costs) and sum(int(x['n']) for x in costs)==1136
    print('PASS. 26 policies, 468 summary rows, 130 paired contrasts, exact upper limits and decision arithmetic.')
    print('This verification does not regenerate observations, fit thresholds or reproduce paired bootstrap quantiles.')
if __name__=='__main__':main()
