"""Offline check of the held-out test: the lock, the stored tables against ensemble-118, and every number of held_results.json rebuilt.
Usage: python -E -B held_verify.py   NumPy only."""
import json,hashlib
from pathlib import Path
here=Path(__file__).resolve().parent;root=here.parent
sha=lambda p:hashlib.sha256(Path(p).read_bytes()).hexdigest()
lock=json.loads((here/'held.lock.json').read_text())
for f,h in lock['files'].items():assert sha(here/f)==h,f+' changed after the lock'
for f,h in lock['parents'].items():assert sha(here/f)==h,f+' differs from the file the protocol was locked against'
for f,h in json.loads((here/'held_outputs.sha256.json').read_text()).items():assert sha(here/f)==h,f
print('protocol, parent and output hashes match')
import held_tally as T
src=json.loads((here/'held_sites.json').read_text());prev=json.loads((root/'ensemble-118'/'rows.json').read_text());res=json.loads((here/'held_results.json').read_text())
for c in('zhang','vasudevan'):
    P=prev[c]['sites'];S=src[c];assert len(P)==len(S) and all(p['block']==s['block'] and p['frame']==s['frame'] and p['starter']==s['starter'] and p['ensemble']==s['old'] for p,s in zip(P,S)),c
print('starter and first ensemble match ensemble-118 frame for frame (%d and %d frames)'%(len(src['zhang']),len(src['vasudevan'])))
def same(a,b):
    if isinstance(a,dict):return a.keys()==b.keys() and all(same(a[k],b[k]) for k in a)
    if isinstance(a,list):return len(a)==len(b) and all(same(x,y) for x,y in zip(a,b))
    if isinstance(a,float) or isinstance(b,float):return abs(a-b)<1e-9
    return a==b
for c in('zhang','vasudevan'):assert same(T.cohort(src[c],c=='zhang'),res[c]),c
z=res['zhang'];t=z['table'];a=z['wide_minus_starter'];b=z['wide_minus_old'];v=res['verdict']
assert (t['wide']['pairs_measured'],t['old']['pairs_measured'],t['starter']['pairs_measured'],t['wide']['pairs'])==(46351,45278,42156,46550) and (t['wide']['spurious'],t['old']['spurious'],t['starter']['spurious'])==(12,391,947)
assert v['h1_wide_beats_starter'] and v['h2_wide_not_worse_than_first'] and v['blocks_all_three_against_starter']==17
print('H1, retrained against starter: %+.1f points [%+.1f, %+.1f], error %+.3f px, spurious %+d -> %s, in %d of 17 blocks'%(a['pairs_points'],*a['ci']['pairs_points'],a['spacing_error_px'],a['spurious'],v['h1_wide_beats_starter'],v['blocks_all_three_against_starter']))
print('H2, retrained against first ensemble: %+.1f points [%+.1f, %+.1f], error %+.3f px, spurious %+d -> %s'%(b['pairs_points'],*b['ci']['pairs_points'],b['spacing_error_px'],b['spurious'],v['h2_wide_not_worse_than_first']))
