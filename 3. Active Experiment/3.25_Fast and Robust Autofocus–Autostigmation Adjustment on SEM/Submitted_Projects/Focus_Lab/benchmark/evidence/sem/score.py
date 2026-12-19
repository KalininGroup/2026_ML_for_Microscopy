"""Prespecified paired comparisons, scored by volume. Summarize only a complete study."""
from pathlib import Path
import sys,csv,json,itertools
from collections import Counter
from statistics import mean
HERE=Path(__file__).resolve().parent
def read(p):return json.loads(Path(p).read_bytes())
def rows(p):
    with p.open(newline='') as f:return list(csv.DictReader(f))
def write(p,rr):
    with p.open('x',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=list(rr[0]))
        writer.writeheader();writer.writerows(rr)
def per_volume(folder):
    result=[]
    exp={' '.join(map(str,p)) for p in itertools.product(range(-3,4),repeat=3)}
    labels=read(HERE/'selection.json')['selected']
    for v in labels:
        rr=rows(folder/v/'episodes.csv')
        assert len(rr)==343*8
        dates=set(r['date'] for r in rr)
        assert len(dates)==1
        for arm in ['both','remember','retry','reverse']:
            for width in [3,4]:
                ss=[r for r in rr if r['policy']==arm and int(r['limit'])==width]
                assert len(ss)==343 and {r['start'] for r in ss}==exp
                for r in ss:
                    assert r['volume']==v and 0<=int(r['requests'])<=24
                    assert (r['final']=='0 0 0')==(int(r['hit'])==1)
                    assert int(r['correct'])==int(r['reason']=='agent_stop' and r['hit']=='1')
                    assert int(r['wrong'])==int(r['reason']=='agent_stop' and r['hit']=='0')
                    assert int(r['timeout'])==int(r['reason']=='max_steps')
                    assert int(r['correct'])+int(r['wrong'])+int(r['timeout'])==1
                result.append(dict(volume=v,date=ss[0]['date'],span=2*width+1,method=arm,episodes=len(ss),
                    **{k:sum(int(r[k]) for r in ss) for k in ['correct','wrong','timeout','hit','requests','blocked']}))
    return result
def field_contrasts(rr):
    records=[]
    for field in sorted(set(r['volume'] for r in rr)):
        table={(r['span'],r['method']):r for r in rr if r['volume']==field}
        res=dict(volume=field,date=table[7,'retry']['date'])
        def diff(w,x,y,metric='correct'):return table[w,x][metric]-table[w,y][metric]
        res['delta7']=diff(7,'retry','remember')
        res['delta9']=diff(9,'retry','remember')
        res['range_effect']=res['delta7']-res['delta9']
        for w in [7,9]:
            for k in ['correct','wrong','timeout','hit','requests']:
                res['reverse_vs_retry_'+str(w)+'_'+k]=diff(w,'reverse','retry',k)
        records.append(res)
    return records
def summarize(rr,omit='none'):
    keep=[r for r in rr if r['date']!=omit]
    avg=lambda k:mean(x[k] for x in keep)
    wins=lambda k:sum(x[k]>0 for x in keep)
    out=dict(omit=omit,n_fields=len(keep),range_pp=100*avg('range_effect')/343,positive=wins('range_effect'))
    for width in (7,9):
        key='reverse_vs_retry_'+str(width)+'_'
        out[f'correct_pp_{width}']=100*avg(key+'correct')/343
        out[f'wins_{width}']=wins(key+'correct')
        out[f'wrong_pp_{width}']=100*avg(key+'wrong')/343
        out[f'request_diff_{width}']=avg(key+'requests')/343
    return out
def analyze(folder,out):
    folder=Path(folder);out=Path(out)
    out.mkdir(exist_ok=False,parents=True)
    rr=per_volume(folder);c=field_contrasts(rr)
    assert len(c)==8
    sensitivity=[summarize(c,x) for x in ['none']+sorted(set(r['date'] for r in c))]
    p=sensitivity[0]
    p1=p['range_pp']>=2.28 and p['positive']>=6
    p2=all(p[f'correct_pp_{w}']>0 and p[f'wins_{w}']>=6 and p[f'wrong_pp_{w}']<=0 and p[f'request_diff_{w}']<=0 for w in (7,9))
    summary=[]
    for w in (7,9):
        for m in ['both','remember','retry','reverse']:
            sel=[r for r in rr if r['span']==w and r['method']==m]
            n=sum(q['episodes'] for q in sel)
            summary.append(dict(span=w,method=m,starts=n,
                   **{k+'_pct':sum(q[k] for q in sel)*100/n for k in ['correct','wrong','timeout','hit']},
                   avg_requests=sum(q['requests'] for q in sel)/n))
    write(out/'per_field.csv',rr);write(out/'contrasts.csv',c)
    write(out/'sensitivity.csv',sensitivity);write(out/'rates.csv',summary)
    result={**p,'large_effect':p1,'prefer_reversal':p2}
    with (out/'decision.json').open('x') as f:json.dump(result,f,indent=2)
    return result
if __name__=='__main__':
    if not __debug__:raise SystemExit('Run with checks enabled')
    print(analyze(Path(sys.argv[1]),Path(sys.argv[2])))
