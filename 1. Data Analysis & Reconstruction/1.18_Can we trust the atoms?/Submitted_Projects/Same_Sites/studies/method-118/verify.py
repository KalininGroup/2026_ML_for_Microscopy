"""Offline check: lock and detection hashes, then the registered table, differences, intervals and verdict rebuilt from the saved
detections and reference coordinates. The ten experimental frames are detected again from the stored images. NumPy and SciPy.
Usage: python -E -B verify.py"""
import json,hashlib
from pathlib import Path
import numpy as np
import common as C
import importlib.util
_s=importlib.util.spec_from_file_location('method118_score',C.here/'score.py');Q=importlib.util.module_from_spec(_s);_s.loader.exec_module(Q)
H=lambda p:hashlib.sha256(Path(p).read_bytes()).hexdigest()
for f in('protocol.lock.json','detections.sha256.json'):
    L=json.loads((C.here/f).read_text());L=L.get('files',L)
    for n,h in L.items():assert H(C.here/n)==h,n
print('protocol and detection hashes match')
R=json.loads((C.here/'results.json').read_text());det=C.rd(C.here/'detections.npz');ref=C.rd(C.here/'reference.npz');n=len(ref['cut'])-1
refs=[ref['values'][ref['cut'][i]:ref['cut'][i+1]].astype(float) for i in range(n)];S,NE,PE=Q.per_image(refs,lambda a,i:det[a][det[a+'_cut'][i]:det[a+'_cut'][i+1]])
def same(a,b,path=''):
    if isinstance(a,dict):
        assert a.keys()==b.keys(),path
        for k in a:same(a[k],b[k],path+'/'+k)
    elif isinstance(a,float) or isinstance(b,float):assert abs(a-b)<=1e-7,(path,a,b)
    else:assert a==b,(path,a,b)
same(Q.table(S,NE,PE),R['table']);print('table of five arms reproduced on %d images, %d reference spacings'%(n,R['table']['_reference_spacings']))
c=Q.compare(S,NE,PE,'starter');same(c,R['rule_minus']['starter'])
d=dict(D1_at_least_1_point_and_lower_limit_above_zero=bool(c['D1_measurable_points']>=1. and c['D1_lo']>0),D2_lower_limit_at_least_minus_0p002=bool(c['D2_lo']>=-.002),D3_upper_limit_at_most_0p02=bool(c['D3_hi']<=.02));d['rule_beats_starter_as_shipped']=all(d.values());assert d==R['decision']
print('rule minus starter: %+.2f points measurable [%+.2f, %+.2f], F1 %+.4f [%+.4f, %+.4f]; verdict reproduced: %s'%(c['D1_measurable_points'],c['D1_lo'],c['D1_hi'],c['D2_f1'],c['D2_lo'],c['D2_hi'],d['rule_beats_starter_as_shipped']))
inp=C.root/'identity'/'inputs'/'experimental';im=C.rd(inp/'images.npz');r=C.rd(inp/'reference.npz');m=len(im['shape']);D={a:[] for a in C.ARMS}
for i in range(m):
    x,_,_=C.arms(im['values'][im['cut'][i]:im['cut'][i+1]].reshape(im['shape'][i]).astype(float),R['tuned_cutoff'])
    for a in C.ARMS:D[a].append(x[a])
t=Q.table(*Q.per_image([r['values'][r['cut'][i]:r['cut'][i+1]].astype(float) for i in range(m)],lambda a,i:D[a][i]));K=json.loads((C.here/'known.json').read_text())['experimental']['table']
assert [t[a]['measurable'] for a in C.ARMS]==[K[a]['measurable'] for a in C.ARMS]==[482,455,474,499,474] and [t[a]['extra'] for a in C.ARMS]==[56,51,51,54,51]
print('ten experimental frames detected again: measurable 482 raw, 455 starter, 474 rule, of 514')
