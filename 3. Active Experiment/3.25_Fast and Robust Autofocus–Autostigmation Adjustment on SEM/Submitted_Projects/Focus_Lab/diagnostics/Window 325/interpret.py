"""Descriptive breakdowns of the locked outcomes. Do not select or refit policies here."""
from pathlib import Path
import numpy as np,csv,statistics,json
from statistics import fmean
p=Path(__file__).resolve().parent
r=p/'results'
def rows(n):
    with (r/n).open(newline='',encoding='utf8')as f:return list(csv.DictReader(f))
def write(n,rr):
    with (r/n).open('w',newline='',encoding='utf8') as f:
        writer=csv.DictWriter(f,fieldnames=rr[0]);writer.writeheader();writer.writerows(rr)
def avg(rr,k):
    return fmean(fmean(float(u[k])for u in rr if u['date']==d)for d in sorted({s['date']for s in rr}))
def pooled(rr):return {k:sum(int(r[k])for r in rr)for k in ('n','won_exit','lost_exit','won_wrong','lost_wrong')}
parts=rows('paired.csv')
rr=[]
for kind in ('wall','translated'):
    for side in ('0','1'):
        for method in ('learn','safeH'):
            comp='tuned'if method=='learn'else 'safeTuned'
            group=[s for s in parts if (s['kind'],s['side'],s['a'],s['b'])==(kind,side,method,comp)]
            assert len(group)==40
            rr.append(dict(kind=kind,side=side,arm=method,**{k:avg(group,k)for k in ('gain_pp','wall_pp','inside_pp')},**pooled(group)))
write('attribution.csv',rr)
fw=rows('focus_weights.csv')
for sign in ('-1','1'):
    print('focus side',sign, {n:round(avg([x for x in fw if x['side']==sign and x['arm']==n],'rate'),4) for n in ('learn','pos4','neg4')})
lock=json.loads((p/'lock.json').read_bytes())
rr=[]
for v,h in lock['half'].items():
    with np.load(r/(v+'-translated.npz')) as x:
        loc=x['locations'].astype(int);c,q=loc[:,:3],loc[:,3:]
        results=x['results'];names=x['arms'].tolist()
    d=lock['dates'][v]
    for side in (0,1):
        m=h-1
        face=(np.abs(q-c*side)==m).any(axis=1)
        assert np.all(results[side,names.index('search'),face,-1]==2)
        for tag,eligible in [('face',face),('inside',~face)]:
            for a in ('tuned','learn','safeTuned','safeH'):
                data=results[side,names.index(a),eligible]
                hits=(data[:,:3]==0).all(axis=1)&(data[:,-1]!=2)
                rr.append(dict(v=v,date=d,side=side,stratum=tag,arm=a,n=len(data),exact=int(hits.sum()),exit=int((data[:,-1]==2).sum()),rate=100*hits.mean()))
write('faces.csv',rr)
print('Translated, shifted window')
for tag in ('face','inside'):
    gp=[x for x in rr if x['side']==1 and x['stratum']==tag]
    print(tag,sum(x['n']for x in gp if x['arm']=='learn'),{a:round(avg([x for x in gp if x['arm']==a],'rate'),4)for a in ('tuned','learn','safeTuned','safeH')})

