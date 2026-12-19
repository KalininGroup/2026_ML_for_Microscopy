"""Offline check: the lock, the stored rows against the two parent studies, and every number of results.json rebuilt from the rows.
Usage: python -E -B verify.py   NumPy and SciPy only."""
import json,csv,hashlib
from pathlib import Path
import numpy as np
here=Path(__file__).resolve().parent;root=here.parent
sha=lambda p:hashlib.sha256(Path(p).read_bytes()).hexdigest()
lock=json.loads((here/'protocol.lock.json').read_text())
for f,h in lock['files'].items():assert sha(here/f)==h,f+' changed after the lock'
for f,h in lock['parents'].items():assert sha(root/f)==h,f+' differs from the file the protocol was locked against'
for f,h in json.loads((here/'outputs.sha256.json').read_text()).items():assert sha(here/f)==h,f
print('protocol, parent and output hashes match')
A=json.loads((here/'rows_a.json').read_text())['rows'];old=list(csv.DictReader((root/'repeat-118'/'stress'/'rows_a.csv').open()))
assert len(A)==len(old) and all(o['cohort']==r['cohort'] and int(o['block'])==r['block'] and int(o['frame'])==r['frame'] and int(o['real'])==r['real'] and int(o['cutoff_loss'])==r['cutoff_loss'] and abs(float(o['evidence'])-r['evidence'])<1e-9 for o,r in zip(old,A))
T=json.loads((here/'rows_ten.json').read_text());old=json.loads((root/'ranking-frames-118'/'rows.json').read_text())['rows']
assert len(T)==len(old) and all(o['block']==r['block'] and o['i']==r['i'] and o['j']==r['j'] and o['state']==r['state'] and abs(o.get('evidence',0)-r.get('evidence',0))<1e-9 for o,r in zip(old,T))
print('rows match the stress study (%d) and ranking-frames-118 (%d)'%(len(A),len(T)))
import tally as Y
F=Y.F;ch=json.loads((root/'ensemble-118'/'choice.json').read_text());pos=lambda t,v:np.searchsorted(t,v,side='right')/len(t)
for r in A:
    assert abs(r['combined']-sum(pos(ch['tables'][c],r[c]) for c in ch['components']))<1e-12 and abs(r['anyof']-min(pos(F['tables'][c],r[c]) for c in F['components']))<1e-12
res=json.loads((here/'results.json').read_text());m=[r for r in T if r['state']=='measurable']
new=dict(a_zhang=Y.part_a([r for r in A if r['cohort']=='zhang'],'block'),a_vasudevan=Y.part_a([r for r in A if r['cohort']=='vasudevan'],'frame'),b_interior=Y.part_b([r for r in m if r['interior']]),b_all=Y.part_b(m))
def same(a,b):
    if isinstance(a,dict):return a.keys()==b.keys() and all(same(a[k],b[k]) for k in a)
    if isinstance(a,list):return len(a)==len(b) and all(same(x,y) for x,y in zip(a,b))
    if isinstance(a,float):return abs(a-b)<1e-9
    return a==b
for k,v in new.items():assert same(v,res[k]),k
z=new['a_zhang'];c=z['rules']['combined'];a=z['rules']['anyof'];e=z['rules']['evidence'];b=new['b_interior']['combined_minus']['confidence']
assert (z['cutoff_losses'],z['real'],z['spurious'])==(7137,5908,1229) and e['cleared_spurious']==786 and not c['passes'] and not a['passes'] and z['anyof_minus_evidence_cleared']['clears_more'] and new['b_interior']['n']==306 and b['verdict']=='met'
print('A1 combined: kept %.1f%%, cleared %.1f%% -> %s'%(100*c['share_real_kept'],100*c['share_spurious_cleared'],c['passes']))
print('A2 any of three: kept %.1f%%, cleared %.1f%% %s -> %s; minus evidence %+.1f points %s'%(100*a['share_real_kept'],100*a['share_spurious_cleared'],a['share_spurious_cleared_ci'],a['passes'],100*z['anyof_minus_evidence_cleared']['diff'],z['anyof_minus_evidence_cleared']['ci']))
print('B interior, combined against confidence: %+.1f%% [%.4f, %.4f] -> %s'%(100*b['relative'],*b['ci'],b['verdict']))
