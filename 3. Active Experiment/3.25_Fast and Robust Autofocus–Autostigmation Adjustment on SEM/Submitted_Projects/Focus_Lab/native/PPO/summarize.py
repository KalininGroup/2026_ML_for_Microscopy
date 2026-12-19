from pathlib import Path
import math,csv,gzip,json,statistics,collections
from itertools import product
here=Path(__file__).resolve().parent
def mean(a):return statistics.mean(a)
m=json.loads((here/'lock.json').read_text())
starts=collections.defaultdict(list)
with (here.parent/'starts.csv').open()as f:
    for r in csv.DictReader(f):starts[r['volume']].append(r)
runs={}
summary=[]
for model in m['models']:
    fold,seed=model['fold'],model['seed']
    with gzip.open(here/'results'/f'fold{fold}_seed{seed}.csv.gz','rt')as f:
        for r in csv.DictReader(f):
            v=r['volume'];cap=int(r['cap'])
            assert v in model['val'] and v not in model['train'] and int(r['fold'])==fold and int(r['seed'])==seed
            a=bytes.fromhex(r['actions'])
            assert len(a)==int(r['steps'])<=cap and all(0<=j<=12 for j in a)
            assert not any(t==0 for t in a[:-1])
            k=(seed,v,r['z_dac'],r['x_dac'],r['y_dac'])
            assert cap not in runs.setdefault(k,{})
            runs[k][cap]=(a,r['outcome'])
assert len(runs)==25346*3
per=collections.defaultdict(list)
for key,rr in runs.items():
    assert set(rr)=={25,50} and rr[25][0]==rr[50][0][:25]
    for cap,(a,result) in rr.items():
        assert (a[-1]==0)==(result in ('success','wrong_stop'))
        assert result in ('success','wrong_stop','truncated','left_area')
        per[cap,key[0],key[1]].append((result,len(a)))
for (cap,seed,v),paths in sorted(per.items()):
    assert len(paths)==len(starts[v])
    outcomes=collections.Counter(o for o,n in paths)
    summary.append(dict(cap=cap,seed=seed,volume=v,n=len(paths),**{t:outcomes[t] for t in ('success','wrong_stop','left_area','truncated')},
                     exact=outcomes['success']/len(paths),mean_steps=mean(n for o,n in paths)))
assert len(summary)==240
with (here/'volumes.csv').open('w',newline='')as f:
    w=csv.DictWriter(f, fieldnames=list(summary[0]));w.writeheader();w.writerows(summary)
result={}
for cap,target in [(25,.661),(50,.805)]:
    rows=[r for r in summary if r['cap']==cap]
    rates=[mean(r['exact'] for r in rows if r['seed']==s)for s in range(3)]
    result[cap]=dict(seed_exact=rates,macro=mean(rates),sample_sd=statistics.stdev(rates),target=target,
            within_tolerance=abs(mean(rates)-target)<=.001,mean_steps=mean(r['mean_steps']for r in rows),
            counts={t:sum(r[t] for r in rows) for t in ['success','wrong_stop','left_area','truncated']})
print(json.dumps(result,indent=2))
(here/'results.json').write_text(json.dumps(result,indent=2))

