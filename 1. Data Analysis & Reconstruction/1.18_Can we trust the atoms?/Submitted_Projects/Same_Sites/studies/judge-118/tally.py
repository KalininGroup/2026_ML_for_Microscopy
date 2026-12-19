"""Usage: python -E -B tally.py [pilot]   Reads rows.json (or pilot_rows.json), writes results.json (or pilot.json). NumPy only."""
import sys,json
from pathlib import Path
import numpy as np
here=Path(__file__).resolve().parent;root=here.parent
RADIUS=2.25;EVIDENCE=json.loads((root/'score-118'/'frozen.json').read_text())['thresholds']['evidence'];B=10000;GRID=(1.5,1.75,2.,2.25,2.5,2.75,3.)
def shares(keep,real):return float(keep[real].mean()) if real.any() else float('nan'),float((~keep[~real]).mean()) if (~real).any() else float('nan')
def draws(g):
    ids=np.unique(g);idx=[np.nonzero(g==i)[0] for i in ids];rng=np.random.default_rng(118);return [np.concatenate([idx[j] for j in rng.integers(0,len(ids),len(ids))]) for _ in range(B)]
def ci(v):return [float(x) for x in np.round(np.nanquantile(np.array(v,float),[.025,.975],axis=0),4)]
def part(D,unit,intervals=True):
    """cutoff losses only. The bar is that of the stress study: 95% and 80%, lower ends 90% and 70%."""
    D=[r for r in D if r['cutoff_loss']];real=np.array([r['real'] for r in D],bool);g=np.array([r[unit] for r in D]);dr=draws(g) if intervals else []
    o=dict(cutoff_losses=len(D),real=int(real.sum()),spurious=int((~real).sum()),rules={});keep={}
    for n in('judge','judge_first_weights','judge_vote_off','evidence'):
        k=keep[n]=np.array([r['evidence'] for r in D])>=EVIDENCE if n=='evidence' else np.array([r[dict(judge='wide',judge_first_weights='first',judge_vote_off='wide_no_vote')[n]] for r in D])<=RADIUS
        a,b=shares(k,real);q=dict(kept_real=int((k&real).sum()),cleared_spurious=int((~k&~real).sum()),share_real_kept=round(a,4),share_spurious_cleared=round(b,4))
        if intervals:
            bs=[shares(k[d],real[d]) for d in dr];q.update(share_real_kept_ci=ci([x[0] for x in bs]),share_spurious_cleared_ci=ci([x[1] for x in bs]))
            q['passes']=bool(a>=.95 and b>=.80 and q['share_real_kept_ci'][0]>=.90 and q['share_spurious_cleared_ci'][0]>=.70)
        o['rules'][n]=q
    if intervals:
        d=[np.subtract(shares(keep['judge'][q],real[q]),shares(keep['evidence'][q],real[q])) for q in dr];x=np.subtract(shares(keep['judge'],real),shares(keep['evidence'],real))
        o['judge_minus_evidence']=dict(kept=round(float(x[0]),4),kept_ci=ci([v[0] for v in d]),cleared=round(float(x[1]),4),cleared_ci=ci([v[1] for v in d]))
        ids=np.unique(g);o['per_'+unit]=[dict(**{unit:int(i)},real=int(real[g==i].sum()),spurious=int((~real[g==i]).sum()),kept=round(shares(keep['judge'][g==i],real[g==i])[0],4),cleared=round(shares(keep['judge'][g==i],real[g==i])[1],4)) for i in ids]
    w=np.array([r['wide'] for r in D]);o['radius_curve']=[dict(radius=x,kept=round(shares(w<=x,real)[0],4),cleared=round(shares(w<=x,real)[1],4)) for x in GRID]
    return o
if __name__=='__main__':
    if sys.argv[1:]==['pilot']:
        o=part(json.loads((here/'pilot_rows.json').read_text()),'frame');(here/'pilot.json').write_text(json.dumps(o,indent=1));print(json.dumps({k:o[k] for k in('cutoff_losses','real','spurious','rules','radius_curve')},indent=1));sys.exit()
    rows=json.loads((here/'rows.json').read_text());res=dict(radius=RADIUS,evidence_threshold=EVIDENCE,zhang=part([r for r in rows if r['cohort']=='zhang'],'block'),vasudevan=part([r for r in rows if r['cohort']=='vasudevan'],'frame'))
    res['verdict']=dict(judge_meets_bar=res['zhang']['rules']['judge']['passes']);(here/'results.json').write_text(json.dumps(res,indent=1))
    for c in('zhang','vasudevan'):
        o=res[c];print(c,o['cutoff_losses'],'cutoff losses',o['real'],'real',o['spurious'],'spurious')
        for n,q in o['rules'].items():print('  %-20s kept %5.1f%% %s cleared %5.1f%% %s %s'%(n,100*q['share_real_kept'],q.get('share_real_kept_ci'),100*q['share_spurious_cleared'],q.get('share_spurious_cleared_ci'),q.get('passes')))
        print('  judge minus evidence',o['judge_minus_evidence']);print('  radius',[(x['radius'],x['kept'],x['cleared']) for x in o['radius_curve']])
    print(res['verdict'])
