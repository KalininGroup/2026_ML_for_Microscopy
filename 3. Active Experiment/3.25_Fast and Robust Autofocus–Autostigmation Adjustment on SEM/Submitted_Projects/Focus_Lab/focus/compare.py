"""Independent, standard-library scoring for every archived PPO path and the external sign table."""
import sys,csv,gzip,statistics,json,math
from pathlib import Path
from collections import defaultdict, Counter
root=Path(__file__).resolve().parent
def read(file):
    with (root/file).open(encoding='utf-8-sig',newline='')as f:return list(csv.DictReader(f))
def ppo():
    coords=defaultdict(set)
    for r in read('data/starts.csv'):coords[r['volume']].add(tuple(int(r[c])for c in 'zxy'))
    ref=read('results/efficiency/ppo.csv')
    assert len(ref)==len(set((r['volume'],r['cap'],r['seed'])for r in ref))==240
    by_cap=defaultdict(list);n=0
    for row in ref:
        v,c,s=row['volume'],int(row['cap']),row['seed']
        h=max(z for z,x,y in coords[v]); seen=set();totals=Counter()
        with gzip.open(root/'results/ppo_paths'/f'{v}_{c}_{s}.csv.gz','rt')as f:
            for a in csv.DictReader(f):
                n+=1
                start=tuple(int(a[k])for k in 'zxy');z,x,y=start
                assert start not in seen
                seen.add(start);p=bytes.fromhex(a['path']);req=len(p)+1
                assert int(a['requests'])==req<=c
                ext=travel=double=0
                end=max(map(abs,start))
                for d in p:
                    assert end<=h+2
                    i,j,k=d//25-2,(d//5)%5-2,d%5-2
                    assert sum(m!=0 for m in (i,j,k))==1 and max(abs(i),abs(j),abs(k))<=2
                    z+=i;x+=j;y+=k;end=max(abs(z),abs(x),abs(y))
                    ext+=h<end<=h+2;length=abs(i+j+k)
                    travel+=length;double+=length==2
                assert ext==int(a['synthetic'])
                out=a['outcome']
                if end>h+2:assert out=='left_area'
                elif out=='truncated':assert req==c
                else: assert out==('success'if end==0 else 'wrong_stop')
                hit=out=='success'
                totals.update(dict(exact=hit,strict=hit and ext==0,exit=out=='left_area',requests=req,travel=travel,double=double,success_at_20=hit and req<=20))
        assert seen==coords[v]
        for k,t in totals.items():assert abs(float(row[k])-t/len(seen))<1e-12,(v,c,k)
        by_cap[c].append([totals[k]/len(seen)for k in ('exact','requests','success_at_20')])
    assert n==152076
    for c,m in sorted(by_cap.items()):print('PPO',c,'exact, requests and success by 20',list(map(statistics.fmean,zip(*m))))
    print(n,'PPO paths checked. The archived outcome distinguishes timeout from STOP.')
def external():
    base=root/'analysis/external'
    ref=json.loads((base/'decision.json').read_text())
    points=read(base/'pairs.csv')
    table=defaultdict(list);signs=0
    for p in points:
        dot=0
        for axis in 'xy':
            v=float(p['truth_'+axis])*float(p['pred_'+axis]);dot+=v;signs+=int(v>0)
        assert abs(float(p['cosine'])-dot)<1e-10
        table[p['series']].append(dot)
    assert len(points)==29 and len(table)==7 and signs==56
    mean=statistics.fmean(map(statistics.fmean,table.values()))
    assert abs(mean-ref['blocks']['primary']['means']['pair'])<1e-6
    print('DeepFocus',len(points),'pairs',signs,'correct signs, mean cosine',mean)
if __name__=='__main__':
    if not __debug__:raise SystemExit('Enable assertions')
    external();ppo()

