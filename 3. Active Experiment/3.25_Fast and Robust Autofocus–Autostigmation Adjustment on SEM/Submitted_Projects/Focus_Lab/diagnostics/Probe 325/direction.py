"""Post hoc summary of signed focus commands. No selection or model fits."""
import collections,csv,gzip,json
from pathlib import Path
w=Path(__file__).parent
rows=[]
for path in sorted((w/'results').glob('vol_*-first.csv.gz')):
    with gzip.open(path,'rt')as f:raw=list(csv.DictReader(f))
    for sign in (-1,1):
        for d in (-1,0,1,2,3,4):
            t=[a for a in raw if int(a['draw'])==d and sign*int(a['z'])>0]
            cmd=[sign*int(a['jz']) for a in t]
            assert all((abs(int(a['end_z']))>abs(int(a['z'])))==(sign*int(a['jz'])>0) for a in t)
            rows.append(dict(volume=t[0]['volume'],date=t[0]['date'],z_sign=sign,draw=d,n=len(t),
                  outward=sum(c>0 for c in cmd),inward=sum(c<0 for c in cmd),zero=cmd.count(0),
                  mean_signed_move=sum(cmd)/len(cmd)))
assert len(rows)==40*2*6
def save(p,rs):
    with p.open('w',newline='')as f:
        writer=csv.DictWriter(f,fieldnames=rs[0]);writer.writeheader();writer.writerows(rs)
save(w/'results/direction.csv',rows)
def pool(rs):
    return {k:sum(r[k]for r in rs)for k in ('n','outward','inward','zero')}
by=[]
for region in ['all','21 and 24 positive','21 to 24 positive','21 to 24 negative','excluding 21 to 24 positive','excluding 8 October']:
    for d in range(-1,5):
        use=[]
        for r in rows:
            if r['draw']!=d:continue
            i=int(r['volume'][-2:]);sz=r['z_sign'];subset=21<=i<=24 and sz==1
            if {'all':True,'21 and 24 positive':i in (21,24) and sz==1,'21 to 24 positive':subset,
                '21 to 24 negative':21<=i<=24 and sz==-1,'excluding 21 to 24 positive':not subset,
                'excluding 8 October':r['date']!='2026-10-08'}[region]:use.append(r)
        by.append(dict(region=region,draw=d,**pool(use)))
save(w/'results/direction_summary.csv',by)
for v in by:
    if v['draw']in (-1,0)or v['region']=='21 and 24 positive':print(*v.values())

