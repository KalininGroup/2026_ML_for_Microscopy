"""Offline check: hashes, signals reproduced from images, results reproduced from signals, tool behaviour.
NumPy and SciPy only. Usage: python -E -B verify.py"""
import json,hashlib,io,contextlib,runpy
from pathlib import Path
import numpy as np
import trust118 as T
import tool118 as S
here=Path(__file__).resolve().parent;inp=here.parent/'identity'/'inputs'
H=lambda p:hashlib.sha256(Path(p).read_bytes()).hexdigest()
for n,h in json.loads((here/'protocol.lock.json').read_text())['sha256'].items():assert H(here/n)==h,n
for n,h in json.loads((here/'signals.sha256.json').read_text()).items():assert H(here/'signals'/n)==h,n
print('protocol and signal hashes match')
def rd(p):
    with np.load(p,allow_pickle=False) as v:return {k:v[k] for k in v.files}
im=rd(inp/'experimental'/'images.npz');s=rd(here/'signals'/'experimental.npz');k=0;tot={}
for i,shape in enumerate(im['shape']):
    x=im['values'][im['cut'][i]:im['cut'][i+1]].reshape(shape).astype(float);g=T.signals(T.detect(x));n=len(g['e'])
    assert np.array_equal(g['e'],s['e'][k:k+n]) and np.allclose(g['X'],s['X'][k:k+n],atol=1e-12,rtol=0);k+=n
    r=T.decide(x);assert len(r['pairs'])==n and sum(r['counts'].values())==n
    for p in r['pairs']:
        assert (p['value_px'] is None)==(p['decision']=='Reject column pair')
        assert p['source']==dict([('Trust measurement','enhanced'),('Re-acquire / adjust denoising','raw fallback'),('Reject column pair',None)])[p['decision']]
    for d,c in r['counts'].items():tot[d]=tot.get(d,0)+c
assert k==len(s['e']);print('experimental signals reproduced from the ten images;',tot)
assert T.decide(np.ones((64,64)))['pairs']==[] and S.decide(np.ones((64,64)))['pairs']==[]   # flat image: no columns, no pairs
# shipped tool
B=S.bias_bound
assert B(6,3.1,'unknown')['status']=='uncalibrated' and B(6,3.1,'stays',readout='centroid')['status']=='uncalibrated' and B(6,3.1,'stays',pixel_pm=10.)['status']=='uncalibrated'
assert B(6,3.1,'stays',regime=False)['status']=='uncalibrated' and B(6,200.,'stays')['status']=='uncalibrated'
assert 'failed a gate' in B(6,(3.1,25.0),'stays')['reason'] and 'null spread' in B(1.0,3.1,'stays')['reason']
b=B(7.68,3.1,'stays');assert b['status']=='calibrated' and b['true_pm'][0]<10<b['true_pm'][1],b          # thermal Ti+10 scene reads 7.68 pm
x=im['values'][im['cut'][0]:im['cut'][1]].reshape(im['shape'][0]).astype(float)
r0=S.decide(x);assert r0['shift_decision'] is None and sum(r0['counts'].values())==len(r0['pairs'])
r=S.decide(x,physics=dict(thickness_nm=(3.1,6.2),oxygen='stays',apparent_pm=6.0));assert r['shift_decision']=='Apply bias bound / calibrate' and r['counts']==r0['counts']   # spacings are never relabelled
assert S.decide(x,physics=dict(thickness_nm=(3.1,6.2),oxygen='stays',apparent_pm=6.0,readout='centroid'))['shift_decision']=='Uncalibrated'
big=x.copy();big[:]=big.mean();big[10,10]+=1e-9;S.decide(big)                                       # near-constant image must not crash
print('shipped tool: bias bound refusals, calibrated case and decisions behave as documented')
assert T.bias_bound(10,3.1,readout='centroid') is None                # other locator: uncalibrated
assert T.bias_bound(10,3.1,pixel_pm=10.) is None and T.bias_bound(10,3.1,regime=False) is None and T.bias_bound(10,200.) is None
before={n:H(here/n) for n in('results.json','model.json')}
with contextlib.redirect_stdout(io.StringIO()):runpy.run_path(str(here/'evaluate.py'))
assert before=={n:H(here/n) for n in before},'results changed on re-run'
print('results.json and model.json reproduced byte for byte from the sealed signals')
r=json.loads((here/'results.json').read_text());p=r['cohorts']['synthetic (primary, held out)']['rows']
print('held-out parents: method %.2f; confidence %.2f; count difference %.2f; neighbour disagreement %.2f; cutoff margin %.2f (registered sign)'%tuple(p[n]['per_parent'] for n in('method','confidence','count difference','neighbour disagreement','cutoff margin')))
print('superior to all four baselines:',r['superior_to_all_four'])
