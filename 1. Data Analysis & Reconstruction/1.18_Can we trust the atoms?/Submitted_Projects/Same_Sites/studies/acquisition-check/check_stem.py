"""Audit S2 arithmetic and the paired shift table using the standard library only."""
import csv,json,math,statistics as st,hashlib
from pathlib import Path
w=Path(__file__).parent
def table(path):
    with (w/path).open(encoding='utf8',newline='')as f:return list(csv.DictReader(f))
def close(x,y):assert math.isclose(float(x),float(y),abs_tol=1.e-9)
blocks=table('zhang/blocks.csv');counts=table('zhang/retention.csv')
assert len(blocks)==20
def qualified(r):return int(r['units'])>=150 and float(r['width'])>=224 and float(r['maxstep'])<=8 and float(r['p90'])<=5
assert all(qualified(r)==(r['gate']=='True')for r in blocks)
good={r['block']for r in blocks if qualified(r)}
assert good=={'1','3','6'}
s=table('zhang/scores.csv')
par=json.loads((w/'zhang/scales.json').read_bytes())
cases=table('zhang/cases.csv')
assert len(cases)==len({(r['tag'],r['frame'],r['cell'],r['target']) for r in cases})
assert len(counts)==80 and len(s)==240
by={}
for r in cases:
    assert int(r['frame'])//25==int(r['block']) and int(r['frame'])%5==0
    by.setdefault((r['target'],r['tag'],r['block']),[]).append(r)
for r in counts:
    rows=by.get((r['target'],r['tag'],r['block']),[])
    assert len(rows)==int(r['linked']) and sum(int(z['exact'])for z in rows)==int(r['exact'])
    assert int(r['n'])==5*int(blocks[int(r['block'])]['units'])
    assert sum(int(z['exact']) and float(z['smooth'])<=10 for z in rows)==int(r['smooth_usable'])
    # raw_usable can include centers unavailable after smoothing, so it is read from the recorded counts.
for r in s:
    rows=by[r['target'],'unet',r['block']]
    assert len(rows)==int(r['n'])
    y=[float(z['smooth'])for z in rows]
    def bound(z):
        a,b=float(z['learned']),float(z['proxy'])
        return dict(flat=par['flat'],moment=par['moment'],learned=a,learned_adj=a*par['learned_scale'],jacobian_adj=b*par['proxy_scale'],amplitude_plus=float(z['magnitude'])+par['offset'])[r['arm']]
    bounds=list(map(bound,rows));close(r['radius'],st.mean(bounds))
    hits=sum(a>=b for a,b in zip(bounds,y));close(hits,r['hits'])
    close(r['loss'],st.mean(.9*(b-a)if b>a else .1*(a-b)for a,b in zip(bounds,y)))
    close(r['coverage'],hits/len(y));close(r['missing_as_miss'],hits/(5*int(blocks[int(r['block'])]['units'])))
for target in 'AB':
 for group in ('all','pass_only','omit_registration_failure'):
    def include(r):return r['target']==target and (group=='all' or (r['block']in good if group=='pass_only'else r['block']!='0'))
    for arm in ['learned','learned_adj','amplitude_plus','flat','jacobian_adj','moment']:
        z=[r for r in s if include(r)and r['arm']==arm]
        print(target,group,arm,*(round(st.mean(float(r[k])for r in z),4)for k in ['loss','radius','coverage','missing_as_miss']))
for target in 'AB':
 for m in ['unet','starter']:
    z=[r for r in counts if r['target']==target and r['tag']==m]
    print(target,m,*(sum(int(r[k])for r in z)for k in ['n','linked','exact','raw_usable','smooth_usable']))
q=table('independent/outcomes.csv')
assert len(q)==3*3*4*160
for r in table('independent/sensitivity.csv'):
 g=[z for z in q if all(z[a]==r[a]for a in ['file','size','method'])]
 assert len(g)==int(r['trials']) and sum(bool(z['error']) for z in g)==int(r['available'])
 assert sum(bool(z['error']) and float(z['error'])<=.2 for z in g)==int(r['within'])
 if float(r['size'])==0:assert r['within']==r['available']
for m in ('raw','smooth','gaussian'):
 print(m,'at 0.5 px',sum(int(r['pass02']) for r in q if float(r['size'])==.5 and r['method']==m))
print('Checked all blocks, scores and controlled shifts')
