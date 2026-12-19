"""Usage: python -E -B tally.py [pilot]   Reads rows_a.json and rows_ten.json (or pilot_rows.json), writes results.json. NumPy and SciPy only."""
import sys,json,collections
from pathlib import Path
import numpy as np
here=Path(__file__).resolve().parent;root=here.parent;sys.path[:0]=[str(root/'ranking-118'),str(root/'repeat-118')]
import rank118 as K
R=K.R;F=json.loads((here/'frozen.json').read_text());TH=F['thresholds'];B=10000
RULES=('evidence','combined','anyof','ens_min','bank_spread','len_dev')
def shares(keep,real):return float(keep[real].mean()) if real.any() else float('nan'),float((~keep[~real]).mean()) if (~real).any() else float('nan')
def draws(g):
    ids=np.unique(g);idx=[np.nonzero(g==i)[0] for i in ids];rng=np.random.default_rng(118);return [np.concatenate([idx[j] for j in rng.integers(0,len(ids),len(ids))]) for _ in range(B)]
def ci(v):return [float(x) for x in np.round(np.nanquantile(np.array(v,float),[.025,.975],axis=0),4)]
def part_a(D,unit):
    """cutoff losses only; every rule at its own development threshold. The bar is that of the stress study: 95% and 80%, lower ends 90% and 70%."""
    D=[r for r in D if r['cutoff_loss']];real=np.array([r['real'] for r in D],bool);g=np.array([r[unit] for r in D]);dr=draws(g)
    o=dict(cutoff_losses=len(D),real=int(real.sum()),spurious=int((~real).sum()),rules={});keep={}
    for n in RULES:
        v=np.array([r[n] for r in D]);k=keep[n]=v>=TH[n];a,b=shares(k,real);bs=[shares(k[d],real[d]) for d in dr]
        o['rules'][n]=dict(kept_real=int((k&real).sum()),cleared_spurious=int((~k&~real).sum()),share_real_kept=round(a,4),share_spurious_cleared=round(b,4),
            share_real_kept_ci=ci([x[0] for x in bs]),share_spurious_cleared_ci=ci([x[1] for x in bs]),auc=R.auc(v,real))
        o['rules'][n]['passes']=bool(a>=.95 and b>=.80 and o['rules'][n]['share_real_kept_ci'][0]>=.90 and o['rules'][n]['share_spurious_cleared_ci'][0]>=.70)
    for n in('combined','anyof'):
        d=[shares(keep[n][q],real[q])[1]-shares(keep['evidence'][q],real[q])[1] for q in dr];x=o['rules'][n]['share_spurious_cleared']-o['rules']['evidence']['share_spurious_cleared']
        o[n+'_minus_evidence_cleared']=dict(diff=round(x,4),ci=ci(d),kept_diff=round(o['rules'][n]['share_real_kept']-o['rules']['evidence']['share_real_kept'],4),clears_more=bool(x>0 and ci(d)[0]>0))
    return o
BASE=('confidence','margin','evidence','border')
def part_b(sel):
    """ranking-frames-118 on a set of measurable spacings: area under the loss against coverage curve, paired differences over resamples of the ten frames"""
    by=collections.defaultdict(list)
    for r in sel:by[r['block']].append(r)
    ks=sorted(by);rng=np.random.default_rng(118);L=K.loss(sel);names=('combined','bank_spread','ens_min')+BASE
    a={x:K.aurc([r[x] for r in sel],L) for x in names};d=[]
    for _ in range(B):
        s=[r for p in rng.choice(len(ks),len(ks)) for r in by[ks[p]]];l=K.loss(s);c=K.aurc([r['combined'] for r in s],l);d.append([c-K.aurc([r[x] for r in s],l) for x in BASE])
    d=np.array(d);o=dict(n=len(sel),false=int(sum(r['kind']=='false' for r in sel)),no_ranking=float(L.mean()),oracle=K.aurc(-L,L),aurc=a,combined_minus={})
    for k,x in enumerate(BASE):
        rel=(a['combined']-a[x])/a[x];q=[float(v) for v in np.quantile(d[:,k],[.025,.975])]
        o['combined_minus'][x]=dict(diff=a['combined']-a[x],relative=rel,ci=q,verdict='met' if rel<=-.05 and q[1]<0 else 'inconclusive' if rel<=-.05 else 'not met')
    return o
if __name__=='__main__':
    if sys.argv[1:]==['pilot']:
        print(json.dumps(part_a(json.loads((here/'pilot_rows.json').read_text()),'frame'),indent=1));sys.exit()
    A=json.loads((here/'rows_a.json').read_text());res=dict(thresholds=TH,blocks=A['blocks'])
    res['a_zhang']=part_a([r for r in A['rows'] if r['cohort']=='zhang'],'block');res['a_vasudevan']=part_a([r for r in A['rows'] if r['cohort']=='vasudevan'],'frame')
    T10=[r for r in json.loads((here/'rows_ten.json').read_text()) if r['state']=='measurable']
    res['b_interior']=part_b([r for r in T10 if r['interior']]);res['b_all']=part_b(T10)
    z=res['a_zhang'];res['verdict']=dict(a1_combined_passes=z['rules']['combined']['passes'],a2_anyof_passes=z['rules']['anyof']['passes'],a2_anyof_clears_more_than_evidence=z['anyof_minus_evidence_cleared']['clears_more'],
        b_combined_against_confidence=res['b_interior']['combined_minus']['confidence']['verdict'])
    (here/'results.json').write_text(json.dumps(res,indent=1))
    for c in('a_zhang','a_vasudevan'):
        o=res[c];print(c,o['cutoff_losses'],o['real'],o['spurious'])
        for n,r in o['rules'].items():print('  %-12s kept %.3f %s cleared %.3f %s auc %.3f %s'%(n,r['share_real_kept'],r['share_real_kept_ci'],r['share_spurious_cleared'],r['share_spurious_cleared_ci'],r['auc'],r['passes']))
        print('  ',o['combined_minus_evidence_cleared'],o['anyof_minus_evidence_cleared'])
    for c in('b_interior','b_all'):
        o=res[c];print(c,o['n'],o['false'],'none %.4f oracle %.4f'%(o['no_ranking'],o['oracle']),{k:round(v,4) for k,v in o['aurc'].items()})
        for x,v in o['combined_minus'].items():print('   vs %-10s %+.4f %+.1f%% [%.4f, %.4f] %s'%(x,v['diff'],100*v['relative'],*v['ci'],v['verdict']))
    print(res['verdict'])
