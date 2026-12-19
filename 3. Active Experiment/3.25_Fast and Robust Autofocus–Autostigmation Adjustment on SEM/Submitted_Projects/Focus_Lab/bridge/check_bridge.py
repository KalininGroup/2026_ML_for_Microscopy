"""Independently recompute episode accounting and paired outcomes from recorded action IDs."""
import csv, gzip, hashlib, json, statistics, argparse, itertools
from collections import Counter, defaultdict
from pathlib import Path
import numpy as np

P=Path(__file__).resolve().parent
R=P.parent
UP=R/'benchmark/screen/evidence/upstream'
LABELS=['open','strict','clamp']
ARMS=['actor','guard','gradient']
def read(p):return json.loads(p.read_bytes())
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def compare(out,write=False):
    if not __debug__:raise SystemExit('Enable assertions')
    for f,h in read(out/'lock.json')['sha256'].items():
        src=R/f
        if f=='limit_guard/guard.py' and h=='a11c5351976702b2cbf2812cd3387aead8fa0f634b2ef8f091fd99780e976cda':
            # The frozen actor used only Bounds. Preserve the entire old file
            # and require that the live movement implementation is identical.
            original=P/'guard_original.py.txt'
            def bounds_source(p):
                return p.read_bytes().split(b'from operator import index')[1].split(b'class Result:')[0]
            assert bounds_source(src)==bounds_source(original)
            src=original
        assert sha(src)==h,f
    for f,h in read(out/'done.json')['files'].items():assert sha(out/f)==h,f
    moves=read(UP/'pretrained/plain47_64_64_32/deploy_meta.json')['moves']
    moves={int(idx):tuple(d if i=='ZXY'.index(axis) else 0 for i in range(3)) for idx,(axis,d) in moves.items()}
    with (R/'control-study/volumes.csv').open(encoding='utf-8-sig',newline='') as f:
        meta={r['volume_id']:r for r in csv.DictReader(f)}
    assert len(meta)==40
    table=[]
    for v,item in meta.items():
        h=int(item['grid_size'])//2
        with gzip.open(out/(v+'.json.gz')) as stream:rows=json.load(stream)
        assert len(rows)==144
        by_start=defaultdict(dict)
        for r in rows:
            arm,cond=r['arm'],r['condition']
            assert r['volume_id']==v and arm in ARMS and cond in LABELS
            start=tuple(r['start_offset'])
            assert max(map(abs,start))<=h and r['steps']==len(r['path'])+1<=50==r['max_steps']
            assert r['initial_distance']==sum(map(abs,start))
            current=start
            travel=outside=blocked=0
            exited=False
            def limit(t):return tuple(max(-h,min(h,i)) for i in t)
            for pred,applied,delta,altered in r['path']:
                assert not exited
                proposal=tuple(a+b for a,b in zip(current,moves[pred]))
                actual=limit(proposal) if arm=='guard' else proposal
                assert tuple(a+b for a,b in zip(current,moves[applied]))==actual
                assert bool(altered)==(actual!=proposal)
                blocked+=altered
                dest=limit(actual) if cond=='clamp' else actual
                assert list(delta)==[a-b for a,b in zip(dest,current)]
                current=dest
                travel+=sum(map(abs,delta))
                exited=max(map(abs,current))>h+(2 if cond=='open' else 0)
                outside+=int(not exited and current!=limit(current))
                if arm=='guard':assert current==limit(current)
            if r['blocked_stop'] is not None:
                assert arm=='guard'
                assert limit(tuple(a+b for a,b in zip(current,moves[r['blocked_stop']])))==current
                blocked+=1
            assert blocked==r['blocks']
            assert r['final_offset']==list(current) and r['final_distance']==sum(map(abs,current))
            result=r['outcome']
            assert result in ('success','wrong_stop','truncated','left_area')
            assert exited==(result=='left_area')
            if result=='truncated':assert r['steps']==50
            assert bool(r['success'])==(result=='success')==(not any(current) and result!='truncated')
            assert (cond,arm) not in by_start[start]
            row=dict(date=item['acquired_date'],volume=v,condition=cond,arm=arm,start=start,
                     hit=int(r['success']),exit=int(exited),timeout=int(result=='truncated'),
                     wrong=int(result=='wrong_stop'),requests=r['steps'],travel=travel,exterior=outside,
                     clipped=blocked,blocked_stop=int(r['blocked_stop'] is not None))
            table.append(row)
            by_start[start][cond,arm]=row
        assert len(by_start)==16
        all_starts=list(itertools.product(range(-h,h+1),repeat=3))
        idx=np.random.default_rng(32500+int(v[-2:])).choice(len(all_starts),16,replace=False)
        assert set(by_start)=={all_starts[int(i)] for i in idx}
        for group in by_start.values():
            assert len(group)==9
            assert len({tuple(group[c,'guard'][k] for k in ('hit','requests','travel','clipped','blocked_stop')) for c in LABELS})==1
    def measure(rr):
        n=len(rr)
        t={k:sum(r[k] for r in rr) for k in ('hit','exit','timeout','wrong','exterior','clipped','blocked_stop')}
        assert sum(t[x] for x in ('hit','exit','timeout','wrong'))==n
        t.update(n=n,exact_pct=100*t['hit']/n,requests=statistics.mean(r['requests'] for r in rr),
                 travel=statistics.mean(r['travel'] for r in rr))
        return t
    summary={}
    for c in LABELS:
        sets={a:{(r['volume'],r['start']):r for r in table if r['condition']==c and r['arm']==a} for a in ARMS}
        assert all(len(rr)==640 for rr in sets.values())
        summary[c]={a:measure(list(rr.values())) for a,rr in sets.items()}
        gains=[sets['guard'][k]['hit']-row['hit'] for k,row in sets['actor'].items()]
        summary[c]['guard_minus_actor']=dict(wins=gains.count(1),losses=gains.count(-1),delta_pp=100*sum(gains)/len(gains))
        print(c,[(a,summary[c][a]['hit'],summary[c][a]['exit'],summary[c][a]['timeout'])for a in ARMS],summary[c]['guard_minus_actor'])
    summary['by_date']={d:{c:{a:measure([r for r in table if r['condition']==c and r['arm']==a and r['date']==d])
                       for a in ARMS} for c in LABELS} for d in sorted({r['date'] for r in table})}
    dest=out/'comparison.json'
    if write:
        with dest.open('x') as stream:json.dump(summary,stream,indent=2)
    assert read(dest)==summary
    return summary


if __name__=='__main__':
    a=argparse.ArgumentParser()
    a.add_argument('out',type=Path,nargs='?',default=P/'results')
    a.add_argument('--write',action='store_true')
    args=a.parse_args()
    compare(args.out,args.write)
