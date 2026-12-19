"""Descriptive addendum to the locked policy: per-cell cost against the old rule on
912800 and the size of the excess-noise effect in the old 912820 summary.
Changes nothing in the policy. usage: python -I addendum.py BINARY_DIR OLD_SUMMARY_JSON OUT_JSON
"""
import importlib.util,json,sys
from pathlib import Path
import numpy as np
spec=importlib.util.spec_from_file_location('policy',Path(__file__).with_name('policy.py'))
P=importlib.util.module_from_spec(spec);spec.loader.exec_module(P)
root,dev,out=map(Path,sys.argv[1:4])
d=json.loads((root/'design.json').read_text())
with np.load(root/'scores.npz',allow_pickle=False)as v:
    score,logit,origin,render=v['score'],v['logit'],v['origin'],v['render']
x=np.array(d['labels']);g=x[origin,1]*100+x[origin,2];keys=np.unique(g)
p,y=P.blend(score,logit)
lock=json.loads(Path(__file__).with_name('policy.json').read_text())
new=(lock['hf2'],lock['rest'])
res=dict(policy=P.sha(Path(__file__).with_name('policy.json')),old=list(P.OLD),new=list(new),cost={})
for q,view in enumerate(('native','uniform')):
    m=render==q
    a=P.family_rates(P.decide(p,y,*P.OLD)[m],g[m],keys).mean(0)
    b=P.family_rates(P.decide(p,y,*new)[m],g[m],keys).mean(0)
    res['cost'][view]=dict(tpr_change={f:(b-a)[j,:,1].tolist()for j,f in enumerate(P.FIELDS)},
        fpr_change={f:(b-a)[j,:,0].tolist()for j,f in enumerate(P.FIELDS)},
        tpr_change_range=[float((b-a)[:,:,1].min()),float((b-a)[:,:,1].max())],
        fpr_change_range=[float((b-a)[:,:,0].min()),float((b-a)[:,:,0].max())])
s=json.loads(dev.read_text());res['old_rule_high_minus_normal']={}
for view in ('native','uniform'):
    t=np.array([[s[tag][view]['fields'][f]['selected']['mean']for f in P.FIELDS]for tag in ('normal','high')])
    res['old_rule_high_minus_normal'][view]=dict(max_abs_fpr=float(abs(t[1]-t[0])[:,:,0].max()),max_abs_tpr=float(abs(t[1]-t[0])[:,:,1].max()))
out.write_text(json.dumps(res,indent=1,sort_keys=True,allow_nan=False)+'\n')
for view in ('native','uniform'):
    c=res['cost'][view];print(view,'TPR change range pts',np.round(100*np.array(c['tpr_change_range']),2),'FPR change range',np.round(100*np.array(c['fpr_change_range']),2))
    for f in P.FIELDS:print('  ',f,np.round(100*np.array(c['tpr_change'][f]),1))
    print('  high-normal',{k:round(100*v,3)for k,v in res['old_rule_high_minus_normal'][view].items()})
