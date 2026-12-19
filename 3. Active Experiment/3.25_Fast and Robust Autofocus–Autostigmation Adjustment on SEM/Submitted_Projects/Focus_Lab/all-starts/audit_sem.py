"""Recount all nine trials per start, then check the four main methods with the simulator."""
from pathlib import Path
import csv,gzip,collections,json,statistics as st
w=Path(__file__).parent
def read(f):
    with f.open()as file:return list(csv.DictReader(file))
def write(f,records):
    with f.open('w',newline='')as dst:
        wr=csv.DictWriter(dst,fieldnames=records[0].keys(),lineterminator='\n');wr.writeheader();wr.writerows(records)
src=w/'sem'
meta=read(src/'volumes.csv')
out=collections.defaultdict(dict)
days={}
for p in sorted(src.glob('day*.gz')):
    with gzip.open(p,'rt')as f:
        for x in csv.DictReader(f):
            v=x['volume']; m=x['policy'];k=(v,m)
            s=tuple(int(x[a])for a in ['z','x','y'])
            dest=tuple(int(x['end_'+a])for a in ['z','x','y'])
            land=tuple(int(x['land_'+a])for a in ['z','x','y'])
            assert s not in out[k] and (v not in days or days[v]==p.name[3:13])
            days[v]=p.name[3:13]
            out[k][s]=(sum(map(abs,dest)),int(x['images']),x['stop_reason'],land)
assert len(out)==360
matched={}
for p in (w/'native').glob('*.json'):
 for row in json.loads(p.read_bytes()):
    k=row['volume'],row['policy']
    assert k not in matched;matched[k]=row
assert len(matched)==160
extra=[]
for row in meta:
 v=row['volume'];m=row['policy'];k=(v,m)
 data=out[k]
 assert set(data)==set(out[v,'gradient']) and len(data)==int(row['n'])
 assert all(1<=n<=50 for _,n,_,_ in data.values())
 ok=sum(dist==0 for dist,*_ in data.values())
 assert ok==int(row['success'])
 if k in matched:assert matched[k]['n']==len(data) and matched[k]['correct']==ok
 fixed=sum(dist>0 and why=='fixed' for dist,_,why,_ in data.values())
 budget=sum(dist>0 and why=='budget' for dist,_,why,_ in data.values())
 assert ok+fixed+budget==len(data)
 equal=better=worse=0
 if m in ('hybrid','hybrid_scale'):
    ref='gradient' if m=='hybrid' else 'scale'
    for pos,(dist,_,_,land)in data.items():
        a=out[v,ref][pos][0]==0;b=out[v,ref][land][0]==0
        better+=int(b and not a);worse+=int(a and not b);equal+=int((dist==0)==b)
 extra.append(dict(**row,wrong_fixed=fixed,wrong_budget=budget,land_gain=better,land_loss=worse,agrees_landing=equal))
write(src/'recheck.csv',extra)
def summary(records,policy,label):
 q=[x for x in records if x['policy']==policy]
 n=sum(int(x['n']) for x in q)
 r=dict(group=label,policy=policy,volumes=len(q),n=n,correct=sum(int(x['success'])for x in q),wrong_fixed=sum(x['wrong_fixed']for x in q),wrong_budget=sum(x['wrong_budget']for x in q))
 for k in ['success','within_one','total_images','early','distance','land_gain','land_loss']:
    r['mean_'+k]=st.mean(int(x[k])/int(x['n'])for x in q)
 return r
agg=[]
for group in ['all',*sorted(set(days.values()))]:
 a=[r for r in extra if group=='all' or days[r['volume']]==group]
 for m in sorted(set(r['policy']for r in a)):agg.append(summary(a,m,group))
write(src/'audit.csv',agg)
for x in agg[:9]:
 print(x['policy'],x['correct'],x['wrong_fixed'],x['wrong_budget'],*(round(x['mean_'+k],4)for k in ['success','within_one','total_images','early','land_gain','land_loss']))
for m in ('hybrid','hybrid_scale'):
 ref='gradient' if m=='hybrid' else 'scale'
 from_start=[out[k][s][0]==0 for k in sorted(out)if k[1]==m for s in sorted(out[k])]
 earlier=[out[k][s][0]==0 for k in sorted(out)if k[1]==ref for s in sorted(out[k])]
 print(m,'vs',ref,collections.Counter(zip(from_start,earlier)))
 print('volume W/T/L',collections.Counter((x>y)-(x<y) for x,y in [(sum(p[0]==0 for p in out[v,m].values()),sum(p[0]==0 for p in out[v,ref].values()))for v in days]))
print('Checked',sum(len(x)for x in out.values()),'native',sum(x['n']for x in matched.values()))
