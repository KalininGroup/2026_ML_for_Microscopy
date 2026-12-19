"""Offline check: the lock, the stored rows against score-118, and every number of results.json and pilot.json rebuilt from the rows.
Usage: python -E -B verify.py   NumPy only."""
import json,hashlib
from pathlib import Path
here=Path(__file__).resolve().parent;root=here.parent
sha=lambda p:hashlib.sha256(Path(p).read_bytes()).hexdigest()
lock=json.loads((here/'protocol.lock.json').read_text())
for f,h in lock['files'].items():assert sha(here/f)==h,f+' changed after the lock'
for f,h in lock['parents'].items():assert sha(here/f)==h,f+' differs from the file the protocol was locked against'
for f,h in json.loads((here/'outputs.sha256.json').read_text()).items():assert sha(here/f)==h,f
print('protocol, parent and output hashes match')
import tally as T
def same_rows(rows,old):return len(rows)==len(old) and all(o['cohort']==r['cohort'] and o['block']==r['block'] and o['frame']==r['frame'] and o['real']==r['real'] and o['cutoff_loss']==r['cutoff_loss'] and abs(o['evidence']-r['evidence'])<1e-9 for o,r in zip(old,rows))
rows=json.loads((here/'rows.json').read_text());pil=json.loads((here/'pilot_rows.json').read_text())
assert same_rows(rows,json.loads((root/'score-118'/'rows_a.json').read_text())['rows']) and same_rows(pil,json.loads((root/'score-118'/'pilot_rows.json').read_text()))
print('candidates match score-118 row for row (%d sealed, %d pilot)'%(len(rows),len(pil)))
def same(a,b):
    if isinstance(a,dict):return a.keys()==b.keys() and all(same(a[k],b[k]) for k in a)
    if isinstance(a,list):return len(a)==len(b) and all(same(x,y) for x,y in zip(a,b))
    if isinstance(a,float) or isinstance(b,float):return abs(a-b)<1e-9
    return a==b
res=json.loads((here/'results.json').read_text())
assert same(T.part([r for r in rows if r['cohort']=='zhang'],'block'),res['zhang']) and same(T.part([r for r in rows if r['cohort']=='vasudevan'],'frame'),res['vasudevan']) and same(T.part(pil,'frame'),json.loads((here/'pilot.json').read_text()))
z=res['zhang'];j=z['rules']['judge'];e=z['rules']['evidence'];d=z['judge_minus_evidence']
assert (z['real'],z['spurious'],j['kept_real'],j['cleared_spurious'],e['cleared_spurious'])==(5908,1229,5718,1186,786) and res['verdict']['judge_meets_bar'] is True
print('rule J: kept %.1f%% [%.1f, %.1f], cleared %.1f%% [%.1f, %.1f] -> %s; evidence score cleared %.1f%%; difference %+.1f points [%+.1f, %+.1f]'%(100*j['kept_real']/z['real'],*[100*x for x in j['share_real_kept_ci']],100*j['cleared_spurious']/z['spurious'],*[100*x for x in j['share_spurious_cleared_ci']],j['passes'],100*e['cleared_spurious']/z['spurious'],100*(j['cleared_spurious']-e['cleared_spurious'])/z['spurious'],*[100*x for x in d['cleared_ci']]))
m=json.loads((here/'matched.json').read_text());q={n:(v['sealed']['kept_real'],v['sealed']['cleared_spurious']) for n,v in m['scores'].items()}
assert q==dict(evidence=(5736,934),combined=(5647,731),anyof=(5696,1007)),q
c=json.loads((here/'control.json').read_text())['zhang'];assert (c['kept_real'],c['cleared_spurious'])==(5627,960)
print('run afterwards, no rule: at matched retention the scores cleared 934, 731 and 1007 of 1229; the starter as judge 960')

