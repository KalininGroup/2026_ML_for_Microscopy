"""Registered outcomes from rows.csv. NumPy only. Usage: python -E -B analyze.py   (writes results.json)"""
import json,csv
from pathlib import Path
import numpy as np
here=Path(__file__).resolve().parent;P=json.loads((here/'pilot.json').read_text());thr=P['thresholds'];names=('evidence','tool','margin','confidence','length')
rows=list(csv.DictReader((here/'rows.csv').open()));blocks=json.loads((here/'blocks.json').read_text())
def auc(s,r):
    s=np.asarray(s,float);r=np.asarray(r,bool)
    if r.all() or not r.any():return None
    o=np.argsort(s,kind='stable');rk=np.empty(len(s));rk[o]=np.arange(1,len(s)+1)
    u,inv,c=np.unique(s,return_inverse=True,return_counts=True);m=np.zeros(len(u));np.add.at(m,inv,rk);rk=(m/c)[inv]
    return float((rk[r].sum()-r.sum()*(r.sum()+1)/2)/(r.sum()*(~r).sum()))
def cohort(name,unit):
    D=[r for r in rows if r['cohort']==name]
    if not D:return None
    real=np.array([r['real']=='1' for r in D]);g=np.array([int(r[unit]) for r in D]);X={n:np.array([float(r[n]) for r in D]) for n in names+('agreement','returns')}
    rules={n:X[n]>=thr[n] for n in names};rules['shipped tool']=X['tool']>=TOOLTHR;rules['evidence at zero']=X['evidence']>0;rules['warn on everything']=np.ones(len(D),bool)
    ids=np.unique(g);idx=[np.nonzero(g==i)[0] for i in ids];rng=np.random.default_rng(118);draws=[np.concatenate([idx[j] for j in rng.integers(0,len(ids),len(ids))]) for _ in range(10000)]
    def shares(k,sel=slice(None)):
        r=real[sel];q=k[sel];return q[r].mean(),(~q[~r]).mean()
    out=dict(units=len(ids),candidates=len(D),real=int(real.sum()),share_real=round(float(real.mean()),4),rules={},auc={n:auc(X[n],real) for n in X},auc_by_unit={n:[auc(X[n][i],real[i]) for i in idx] for n in('evidence','tool','margin','length')})
    B={n:np.array([shares(k,d) for d in draws]) for n,k in rules.items()}
    for n,k in rules.items():
        a,b=shares(k);out['rules'][n]=dict(kept_real=int((k&real).sum()),real=int(real.sum()),cleared_spurious=int((~k&~real).sum()),spurious=int((~real).sum()),share_real_kept=round(float(a),4),share_spurious_cleared=round(float(b),4),
            share_real_kept_ci=np.round(np.nanquantile(B[n][:,0],[.025,.975]),4).tolist(),share_spurious_cleared_ci=np.round(np.nanquantile(B[n][:,1],[.025,.975]),4).tolist(),share_of_warnings_false=round(float((k&~real).sum()/max(1,k.sum())),4))
    out['against_evidence']={}
    for n in('tool','margin','confidence','length','shipped tool'):
        d=B['evidence']-B[n];e=out['rules']['evidence'];c=out['rules'][n];lo,hi=np.nanquantile(d[:,1],[.025,.975])
        out['against_evidence'][n]=dict(cleared_difference=round(e['share_spurious_cleared']-c['share_spurious_cleared'],4),cleared_difference_ci=[round(float(lo),4),round(float(hi),4)],kept_difference=round(e['share_real_kept']-c['share_real_kept'],4),
            evidence_better=bool(e['share_spurious_cleared']-c['share_spurious_cleared']>=.05 and lo>0 and e['share_real_kept']-c['share_real_kept']>=-.01))
    return out
TOOLTHR=json.loads((here.parent/'trust-118'/'repair.json').read_text())['model']['threshold']
Z=cohort('zhang','block');V=cohort('vasudevan','frame');zb=[b for b in blocks if b['cohort']=='zhang'];scored=sum(b['scored'] for b in zb)
res=dict(blocks=blocks,zhang_blocks_scored=scored,testable=bool(scored>=10 and Z is not None and .05<=Z['share_real']<=.95),zhang=Z,vasudevan=V)
if res['testable']:
    e=Z['rules']['evidence'];res['primary']=dict(share_real_kept=e['share_real_kept'],share_real_kept_ci=e['share_real_kept_ci'],share_spurious_cleared=e['share_spurious_cleared'],share_spurious_cleared_ci=e['share_spurious_cleared_ci'],
        passes=bool(e['share_real_kept']>=.95 and e['share_spurious_cleared']>=.80 and e['share_real_kept_ci'][0]>=.90 and e['share_spurious_cleared_ci'][0]>=.70))
(here/'results.json').write_text(json.dumps(res,indent=1))
for c,name in((Z,'zhang'),(V,'vasudevan')):
    if c is None:print(name,'no rows');continue
    print(name,'units',c['units'],'candidates',c['candidates'],'real',c['real'])
    for n,r in c['rules'].items():print('  %-18s kept %4d/%d %.3f %s  cleared %5d/%d %.3f %s'%(n,r['kept_real'],r['real'],r['share_real_kept'],r['share_real_kept_ci'],r['cleared_spurious'],r['spurious'],r['share_spurious_cleared'],r['share_spurious_cleared_ci']))
    print('  auc',{k:round(v,3) if v is not None else None for k,v in c['auc'].items()});print('  against',{k:(v['cleared_difference'],v['cleared_difference_ci'],v['evidence_better']) for k,v in c['against_evidence'].items()})
print('testable',res['testable'],'primary',res.get('primary'))
