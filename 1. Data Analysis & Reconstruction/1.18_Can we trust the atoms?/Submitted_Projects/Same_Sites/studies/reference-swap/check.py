"""Recalculate the design contrasts from archived rows without using fitted models."""
import csv,math,json,statistics,collections
from pathlib import Path
w=Path(__file__).parent/'results'
def rows(f):
    with (w/f).open(encoding='utf8') as f:return list(csv.DictReader(f))
q=rows('paired.csv')
assert len(q)==2465 and len(set(t['cell']for t in q))==493
by={(int(t['image']),t['cell']):t for t in q}
assert len(by)==len(q)
arms=rows('arms.csv')
s=json.loads((w/'summary.json').read_bytes())
def eq(a,b):assert math.isclose(float(a),float(b),abs_tol=1.e-7),(a,b)
for t in q:
    i=int(t['image']);n=by[(i+5)%25,t['cell']]
    assert int(t['exact'])==1
    eq(float(t['A'])**2,float(t['within'])**2+float(t['difference'])**2+float(t['cross']))
    for name,key in [('within',t),('placebo',n)]:
        eq(t[name],math.hypot(*[float(t['v'+axis])-float(key['single_'+axis]) for axis in 'xy']))
    eq(t['paired'],math.hypot(*[float(t['v'+k])-float(n['v'+k]) for k in 'xy']))
for key,field in zip(['within','A','B','placebo'],['same','A_original','B_original','placebo']):
    n=sum(float(t[key])<=float(t['bound']) for t in q)
    eq(n/len(q),s[field])
    print(key,n,'of',len(q))
    for arm,pred in [('full','estimate'),('amplitude','amplitude')]:
        for i in [0,5,10,15,20]:
            z=next(r for r in arms if r['method']==arm and r['target']==key and int(r['image'])==i)
            b=[r for r in q if int(r['image'])==i]
            eq(z['mae'],statistics.mean(abs(float(r[pred])-float(r[key])) for r in b))
assert len(arms)==240 and s['wins_against_amplitude']==5 and s['forecast_recovery'] and not s['strong']
print('Reference-effect gate passed. Calibration gate failed.')
