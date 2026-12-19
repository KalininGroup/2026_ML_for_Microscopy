"""Paired successes from compare.py. Count correct stops, without treating starts as independent."""
from pathlib import Path
import csv
from collections import defaultdict
root=Path(__file__).parent/'controller-results'
sets=defaultdict(set)
seen=defaultdict(set)
with (root/'episodes.csv').open(encoding='utf-8') as f:
    for r in csv.DictReader(f):
        p=r['section'],r['condition'],r['controller']
        k=r['volume'],int(r['z']),int(r['x']),int(r['y'])
        assert k not in seen[p]
        seen[p].add(k)
        if r['stop']=='success':
            sets[p].add(k)
all_starts=seen['fold','open','gradient']
assert len(all_starts)==1280 and len(seen)==18 and all(x==all_starts for x in seen.values())
with (root/'fields.csv').open(encoding='utf-8') as f:
    table=list(csv.DictReader(f))
print('Split | rule | hybrid only | search only | both | neither | fold wins, ties, losses')
for part in ['fold','day']:
    for cond in ['open','clamp']:
        a=sets[part,cond,'hybrid']
        b=sets['fold',cond,'gradient']
        scores=defaultdict(lambda:defaultdict(int))
        for r in table:
            if (r['section'],r['condition'])==(part,cond):
                scores[r['split']][r['method']]+=int(r['correct'])
        gains=[]
        for split,s in sorted(scores.items()):
            assert len(s)==5
            gains.append(s['hybrid']-max(v for m,v in s.items() if m!='hybrid'))
        print(part,cond,len(a-b),len(b-a),len(a&b),len(all_starts-(a|b)),
              (sum(x>0 for x in gains),gains.count(0),sum(x<0 for x in gains)))
        assert len(a)-len(b)>=.05*len(all_starts)
        assert sum(x>0 for x in gains)>=(3 if part=='fold' else 5)
        if part=='day':
            assert all(v==0 for v in scores['day2026-08-27'].values())
