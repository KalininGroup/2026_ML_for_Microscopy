"""Offline check: the lock, the stored detections, and every number of results.json rebuilt from them.
Usage: python -E -B verify.py   NumPy and SciPy only."""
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
det=T.rd(here/'detections.npz');res=json.loads((here/'results.json').read_text())
def same(a,b):
    if isinstance(a,dict):return a.keys()==b.keys() and all(same(a[k],b[k]) for k in a)
    if isinstance(a,list):return len(a)==len(b) and all(same(x,y) for x,y in zip(a,b))
    if isinstance(a,float) or isinstance(b,float):return abs(a-b)<1e-9
    return a==b
for c in('wei','experimental'):assert same(T.cohort(c,det),res[c]),c
w=res['wei'];t=w['table'];a=w['wide_minus_old'];b=w['wide_minus_starter'];v=res['verdict']
assert (t['starter']['measurable'],t['old']['measurable'],t['wide']['measurable'],w['reference_spacings'])==(17947,13852,18701,27804)
assert v['r1_wide_beats_old'] is True and v['r2_wide_beats_starter'] is False and v['r2_more_spacings'] is False and v['r2_error_not_higher'] and v['r2_extra_not_more']
old=json.loads((root/'ensemble-118'/'wei.json').read_text());assert sum(r['ensemble'] for r in old['rows'])==t['old']['measurable'] and sum(r['starter'] for r in old['rows'])==t['starter']['measurable']
print('old weights and starter reproduce the earlier Wei counts (%d and %d of %d)'%(t['old']['measurable'],t['starter']['measurable'],w['reference_spacings']))
print('rule 1, wide against old: %+.1f points [%+.1f, %+.1f], error %+.3f px, F1 %+.3f -> %s'%(a['points']['diff'],*a['points']['ci'],a['error_px']['diff'],a['f1']['diff'],v['r1_wide_beats_old']))
print('rule 2, wide against starter: %+.1f points [%+.1f, %+.1f], error %+.3f px, extra %+d -> %s'%(b['points']['diff'],*b['points']['ci'],b['error_px']['diff'],b['extra']['diff'],v['r2_wide_beats_starter']))
