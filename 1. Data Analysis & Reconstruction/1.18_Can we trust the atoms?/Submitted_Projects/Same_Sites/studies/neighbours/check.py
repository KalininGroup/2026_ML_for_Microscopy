"""Audit archived hashes and recompute the primary claims with the standard library."""
from pathlib import Path
import csv, json, math, sys, hashlib
from collections import Counter, defaultdict
from statistics import mean
if not __debug__:raise SystemExit('Run with assertions enabled')
base=Path(__file__).parent.resolve()
orig=base.parent/'identity'
result=base/'results'
def sha(p):
    with p.open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def load(p):return json.loads(p.read_bytes())
def rows(f):
    with (result/f).open(encoding='utf-8-sig',newline='')as f:yield from csv.DictReader(f)
lock=load(base/'Lock.json')
for k,h in lock['code'].items():assert sha(base/k)==h,k
for k,h in lock['source'].items():assert sha(orig/k)==h,k
seal=load(result/'seal.json');score=load(result/'scored.json')
assert seal['lock']==score['lock']==sha(base/'Lock.json')
assert score['seal']==sha(result/'seal.json')
assert lock['at']<=seal['at']<=score['started']<=score['at']
for k,h in {**seal['files'],**score['files']}.items():assert sha(result/k)==h,k
pairs=list(rows('wei-unet-pairs.csv'))
assert len(set((x['id'],x['edge'])for x in pairs))==len(pairs)==22284
counts=Counter(a['reason'] for a in pairs if a['pixels']=='1')
assert sum(counts.values())==11162 and counts['usable']==4593
assert counts['no_reference']+counts['shared_only']+counts['alternative']==2989
assert counts['ordering']+counts['missing_competitor']==2266
print('Earlier pixel selections:',dict(counts))
full=load(result/'metrics.json')
data=list(rows('retained.csv'))
assert len(data)==2*(4848+10+94+10+13)
for cohort,record in full.items():
    by_group=defaultdict(Counter)
    for row in data:
        if cohort!=row['dataset']+'/'+row['tag']:continue
        assert int(row['accepted'])==(int(row['n'])+1)//2
        g=by_group[row['group']]
        g['accepted']+=int(row['accepted'])
        for m in record['hits']:g[m]+=float(row[m])
    assert len(by_group)==record['total_groups']
    rates={m:100*mean(g[m]/g['accepted'] for g in by_group.values() if g['accepted']) for m in record['hits']}
    for m in rates:assert math.isclose(rates[m],record['group_pct'][m],abs_tol=1.e-9)
    diff=rates.pop('combined')-max(rates.values())
    assert math.isclose(diff,record['effect_pp'],abs_tol=1e-9)
    if cohort=='wei/unet':print('Primary gain vs strongest comparator:',round(diff,4),'pp')
print(len(full),'detector and cohort comparisons match. All numerical file hashes verified.')
