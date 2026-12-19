"""Exploratory equal-coverage controls after seeing the margin confirmation results.

We count errors on the same minimum-residual angle regardless of the ordering
criterion. The entry's near-hit confidence is used only to order cases.
The withheld material and noise level are never features of an ordering.
"""
import json,argparse
from pathlib import Path
from collections import Counter
import math

def at_coverage(z,k,key):
    # Do not let file order settle a tie: exact attainable interval of the numerator.
    score=sorted((key(x)for x in z),reverse=True)[k-1]
    core=[x for x in z if key(x)>score]
    tie=[x for x in z if key(x)==score]
    left=k-len(core)
    assert 0<left<=len(tie)
    bad=sum(t['error']for t in core)
    fail=sum(t['error']for t in tie)
    bounds=[bad+max(0,left+fail-len(tie)),bad+min(left,fail)]
    return dict(boundary_count=len(tie),slots=left,errors=bounds,tie_mean=bad+left*fail/len(tie))

def assess(src):
    z=[json.loads(line)for line in (src/'confirm2_stats.jsonl').read_text().splitlines()]
    assert len(set(q['id']for q in z))==len(z)==192
    assert Counter(Counter(q['material']for q in z).values())=={8:24}
    for t in z:
        a,b=t['chi2_best'],t['chi2_second']
        assert math.isclose((b-a)/a,t['margin'],abs_tol=1.e-12)and b>=a>0
        assert t['npix']==1600 and math.isclose(a/1600,t['loss_pp'],abs_tol=1e-12)
        lo,hi=t['angle_range']
        t['edge']=min(abs(t['theta_hat']-lo),abs(t['theta_hat']-hi))<1e-8
        assert t['edge']==t['edge_present']
        t['error']=abs(round(t['truth'][0]*100)-round(t['theta_hat']*100))>2
        assert t['error']==t['wrong']
        assert 0<=t['p_near']<=1.00000000001
        t['r2']=not t['edge'] and t['margin']>=.1
    out={}
    base=json.loads((src/'confirm2_summary.json').read_text())['sets']
    for group in ('both','member','node'):
        rows=[t for t in z if group=='both'or t['mode']==group]
        audit=base[group]
        keep=[t for t in rows if t['r2']]
        k=len(keep)
        assert k==audit['rules']['R2_margin_and_interior']['trusted']
        wrong=sum(t['error']for t in keep)
        assert wrong==audit['rules']['R2_margin_and_interior']['wrong']
        assert sum(t['error']for t in rows)==audit['wrong']
        methods={'margin':lambda t:t['margin'],'near':lambda t:t['p_near'],'residual':lambda t:-t['loss_pp']}
        equal={m:at_coverage(rows,k,fn)for m,fn in methods.items()}
        equal.update({'interior_'+m:at_coverage(rows,k,lambda t:(not t['edge'],fn(t)))for m,fn in methods.items()})
        out[group]=dict(n=len(rows),kept=k,wrong=wrong,sources=len(set(t['material']for t in keep)),
            sources_with_errors=len(set(t['material']for t in keep if t['error'])),equal=equal)
    return out

if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('source',type=Path);p.add_argument('out',type=Path)
    p.add_argument('--verify',action='store_true')
    a=p.parse_args()
    X=assess(a.source)
    if a.verify or a.out.exists():assert X==json.loads(a.out.read_text())
    else:a.out.write_text(json.dumps(X,indent=2,sort_keys=True,allow_nan=False)+'\n')
    for k,d in X.items():print(k,d['wrong'],d['kept'],{m:r['errors'] for m,r in d['equal'].items()})
