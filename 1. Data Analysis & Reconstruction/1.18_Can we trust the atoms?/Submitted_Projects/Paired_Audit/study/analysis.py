"""Analysis with an image operating point and paired base-scene resampling.
Francisco Angulo de Lafuente, MIT.
"""
from __future__ import annotations
from pathlib import Path
import numpy as np
import csv, json
from atoms_challenge.metrics import pooled, selective_curve
from atoms_challenge.run import write_csv
from .model import ARMS

def dump(path, obj):
    Path(path).write_text(json.dumps(obj,indent=2,allow_nan=False)+'\n',encoding='utf-8')

def order(conf,ids):
    return np.lexsort((np.asarray(ids),-np.asarray(conf,dtype=float)))

def quant(a):
    return [float(x) for x in np.quantile(a,[.025,.975])]

def scene_boot(rows,arms,draws=4000,seed=1182026):
    """Weighted reranking handles duplicate scenes exactly, including partial ties."""
    groups,gi=np.unique([r['group_id'] for r in rows],return_inverse=True)
    ids=np.asarray([r['image_id'] for r in rows])
    fail=np.array([r['f1']<.8 for r in rows],dtype=int)
    tp,fp,fn=(np.array([r[k] for r in rows]) for k in ('tp','fp','fn'))
    orders={a:order([r['s_'+a] for r in rows],ids) for a in arms}
    rng=np.random.Generator(np.random.PCG64(seed))
    g=len(groups)
    multiplicities=rng.multinomial(g,np.full(g,1/g),size=draws)
    result={}
    for arm,j in orders.items():
        a=[]
        for start in range(0,draws,64):
            w=multiplicities[start:start+64,gi[j]]
            limit=(w.sum(1)+1)//2
            # Rerank all images within every draw, then truncate at actual coverage.
            take=np.minimum(w,np.maximum(0,limit[:,None]-np.cumsum(w,axis=1)+w))
            assert np.array_equal(take.sum(1),limit)
            cnt=take@fail[j]
            n=take@tp[j]
            d=2*n+take@(fp[j]+fn[j])
            f=np.divide(2.*n,d,out=np.ones_like(d,dtype=float),where=d>0)
            a.append(np.column_stack([cnt,cnt/limit,f]))
        result[arm]=np.vstack(a)
    out={}
    for arm in arms:
        if arm=='confidence': continue
        for other in (('confidence','patch') if arm=='pixelflow' else ('confidence',)):
            diff=result[arm]-result[other]
            out[arm+'_minus_'+other]={k:quant(diff[:,i]) for i,k in enumerate(('failures','risk','f1'))}
    return out, result

def analyze(rows,cols,out,draws=4000):
    out=Path(out)
    ids=np.asarray([r['image_id'] for r in rows])
    groups=sorted(set(r['group_id'] for r in rows))
    levels=sorted(set(r['noise_level'] for r in rows))
    n=len(rows)
    assert len(set(ids))==n
    summary={'images':n,'scenes':len(groups),'all':pooled(rows),
             'failed_images':sum(r['f1']<.8 for r in rows),'methods':{}}
    ci,raw=scene_boot(rows,ARMS,draws=draws)
    summary.update(paired_scene_bootstrap=ci,bootstrap_replicates=draws,bootstrap_seed=1182026)
    np.savez_compressed(out/'bootstrap.npz',**raw)
    maps={}
    point_n=len(cols['matched'])
    k=int(np.ceil(point_n*.90))
    good=cols['matched'].astype(bool)
    per_group=[]
    per_noise=[]
    full_curve=[]
    for arm in ARMS:
        data=[dict(r,image_confidence=r['s_'+arm]) for r in rows]
        curve=selective_curve(data)
        assert np.isclose(curve[1]['requested_coverage'],.5)
        for v in curve:
            full_curve.append(dict(method=arm,**v))
        idx=order([r['s_'+arm] for r in rows],ids)
        h=curve[1]['accepted_images']
        kept=set(idx[:h].tolist())
        maps[arm]=kept
        rejected=set(range(n))-kept
        f=sum(rows[i]['f1']<.8 for i in kept)
        assert np.isclose(f/h,curve[1]['accepted_failure_rate'])
        fa=sum(rows[i]['f1']>=.8 for i in rejected)
        rfail={i for i in range(n) if rows[i]['f1']<.8 and rows[i]['fn']>rows[i]['fp']}
        pi=np.lexsort((cols['column'],cols['image_index'],-cols[arm]))
        assert list(ids)==sorted(ids)
        leftover=int((~good[pi[:k]]).sum())
        false_alerts=int(good[pi[k:]].sum())
        t=np.array([r['ms_'+arm] for r in rows])
        tbase=np.array([r['ms_confidence'] for r in rows])
        group_f=[]
        for g in groups:
            loc=[i for i in idx if rows[i]['group_id']==g]
            half=loc[:(len(loc)+1)//2]
            fg=sum(rows[i]['f1']<.8 for i in half)
            group_f.append(fg)
            per_group.append(dict(method=arm,group_id=g,views=len(loc),
                retained_global=sum(int(i in kept) for i in loc),
                failures_retained_global=sum(rows[i]['f1']<.8 for i in loc if i in kept),
                retained_within=len(half),failures_retained_within=fg))
        for level in levels:
            loc=[i for i,r in enumerate(rows) if r['noise_level']==level]
            per_noise.append(dict(method=arm,noise_level=level,views=len(loc),
                failed=sum(rows[i]['f1']<.8 for i in loc),retained=sum(int(i in kept) for i in loc),
                retained_failed=sum(rows[i]['f1']<.8 for i in loc if i in kept),
                rejected_success=sum(rows[i]['f1']>=.8 for i in loc if i not in kept),
                **pooled([rows[i] for i in loc])))
        summary['methods'][arm]=dict(at_50=dict(**curve[1],failures=f,false_warnings=fa,
            groups_retained=len({rows[i]['group_id'] for i in kept}),
            recall_dominated_failures=len(rfail),recall_dominated_retained=len(rfail&kept),
            within_scene_half_failures=sum(group_f)),
            points_90=dict(total=point_n,retained=k,coverage=k/point_n if point_n else None,
                retained_unmatched=leftover,flagged_matched=false_alerts,
                flagged_unmatched=int((~good).sum())-leftover),
            timing_ms=dict(mean=float(t.mean()),median=float(np.median(t)),
                p95=float(np.percentile(t,95)),median_added=float(np.median(t-tbase))))
    keys=('image_id','group_id','noise_level','tp','fp','fn','f1','mean_error_px')
    changes=[]
    for i,r in enumerate(rows):
        if any((i in maps[a])!=(i in maps['pixelflow']) for a in ARMS[:-1]):
            changes.append(dict(**{key:r[key] for key in keys},
              failure=int(r['f1']<.8),**{'kept_'+a:int(i in maps[a]) for a in ARMS}))
    write_csv(out/'selective.csv',full_curve)
    write_csv(out/'by_noise.csv',per_noise)
    write_csv(out/'by_scene.csv',per_group)
    with (out/'disagreements.csv').open('w',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=[*keys,'failure',*['kept_'+a for a in ARMS]])
        writer.writeheader()
        writer.writerows(changes)
    dump(out/'analysis.json',summary)
    return summary

def decision(pilot,test):
    reasons={}
    for split,summ in [('pilot',pilot),('test',test)]:
        m=summ['methods']
        c=m['pixelflow']
        for control in ('confidence','patch'):
            reasons[split+'_beats_'+control]=c['at_50']['failures']<m[control]['at_50']['failures']
            if split=='test':
                reasons['test_ci_'+control]=summ['paired_scene_bootstrap']['pixelflow_minus_'+control]['failures'][1]<0
        reasons[split+'_cpu']=c['timing_ms']['median_added']<250
        reasons[split+'_full_f1_identical']=bool(summ['csv_parity'])
        if split=='test':
            reasons['retained_f1']=summ['paired_scene_bootstrap']['pixelflow_minus_confidence']['f1'][0]>=-.005
    return {'promote':all(reasons.values()),'criteria':reasons,
        'default':'pixelflow' if all(reasons.values()) else 'confidence'}

