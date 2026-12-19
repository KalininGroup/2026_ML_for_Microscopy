"""Full-feature LOSO audit. Run with the raw dataset path, optionally the original nested results directory."""
from pathlib import Path
import sys, json, hashlib
import numpy as np, pandas as pd
from estimates import image, target, train_arrays, fit_model, digest
from models import base, combine, fixed, desc, mask
from sem_io import layout, label, cost
from selection import Rule, decide
from threadpoolctl import threadpool_limits
from sklearn.metrics import roc_auc_score
home=Path(__file__).resolve().parent
out=Path.cwd()/'recomputed'
out.mkdir(exist_ok=True)
paths,regs=layout(Path(sys.argv[1]))
specs=sorted({r['specimen'] for r in regs.values()})
keys=sorted(regs)
rule=Rule.parse('adaptive|10|5|1|all')
assert rule.code()=='adaptive|10|5|1|all' and len(specs)==3 and len(keys)==12
orig=json.loads((home/'image_manifest.json').read_text())['raw_sha256_low_se']
X,P,A={},{},{}
for k in keys:
    b,z=[image(paths,k,v) for v in ('bse_low','se_low')]
    assert [digest(b),digest(z)]==orig[k]
    X[k]=base(b)
    P[k]=combine([X[k],base(z)])
    A[k]=fixed([X[k]])
    assert X[k].shape==(65536,21) and P[k].shape==(65536,46)
print('Verified 24 input image hashes',flush=True)
def counts(m,gt):
    tp=int((m&gt).sum());fp=int((m&~gt).sum());fn=int((~m&gt).sum())
    assert m.shape==gt.shape==(1024,1024) and tp+fp==m.sum() and tp+fn==gt.sum()
    err=100*abs(fp-fn)/gt.size
    return dict(TP=tp,FP=fp,FN=fn,TN=gt.size-tp-fp-fn,iou=tp/(tp+fp+fn),
        FP_pct=100*fp/gt.size,FN_pct=100*fn/gt.size,wrong_pixel_pct=100*(fp+fn)/gt.size,
        mae_pp=err,wrong=int(err>5))
rows=[];checks=[];grids=[]
if len(sys.argv)>2:
    res=Path(sys.argv[2])
    e=pd.read_csv(res/'estimates.csv',float_precision='round_trip')
    e=e[(e.block=='all')&(e.C==1)&e.train.str.contains('|',regex=False)].set_index(['seed','roi'],verify_integrity=True)
    packed=np.load(res/'packed.npy',mmap_mode='r')
    prev=pd.read_csv(res/'outer_roi.csv',float_precision='round_trip').query("method=='v2'").set_index(['seed','roi'],verify_integrity=True)
    assert len(e)==len(prev)==240
with threadpool_limits(limits=1):
 for hold in specs:
    tr=[k for k in keys if regs[k]['specimen']!=hold]
    te=sorted(set(keys)-set(tr))
    assert len(te)==4 and len(tr)==8
    Y={k:target(paths,k) for k in tr}
    for seed in range(20):
        x,p,y=train_arrays(tr,X,P,Y,seed)
        B=fit_model(x,y,rule.C);C=fit_model(p,y,rule.C)
        for k in te:
            a,b=A[k],B.predict_proba(X[k])[:,1]
            u,v=desc(a),desc(b)
            d,s=100*abs(u['fraction']-v['fraction']),u['sensitivity']
            branch,ok=decide(u['fraction'],v['fraction'],s,rule)
            assert ok
            # Offline C for ablations only. Routing has already been decided using BSE.
            c=C.predict_proba(P[k])[:,1]
            pred={'A':a,'B':b,'Cpair':c}
            bits=np.stack([np.packbits(z>.5) for z in pred.values()])
            gt=label(paths,k)
            metrics={name:counts(mask(z),gt) for name,z in pred.items()}
            if len(sys.argv)>2:
                ref=e.loc[(seed,k)]
                old=prev.loc[(seed,k)]
                assert ref.train=='|'.join(sorted(set(specs)-{hold}))
                assert np.array_equal(bits,packed[int(ref.idx)]),(seed,k)
                assert old.variant==rule.code() and old.branch==branch and abs(old.iou-metrics[branch]['iou'])<1e-14
                assert abs(old.error_pp-metrics[branch]['mae_pp'])<1e-12 and old.reference_fraction==gt.mean()
            checks.append(dict(seed=seed,roi=k,held=hold,train='|'.join(sorted(set(specs)-{hold})),label_sha256=digest(gt),ABC_sha256=digest(bits)))
            common=dict(seed=seed,specimen=hold,roi=k,d_pp=d,s_pp=s,risk=max(d/10,s/5),low_cost=cost(regs[k],'bse_low'))
            for method,nm in [('adaptive',branch),('replace_C_by_B','B' if branch=='Cpair' else branch),('A_only','A'),('B_only','B'),('C_all','Cpair')]:
                se=int(nm=='Cpair')
                rows.append(dict(**common,method=method,branch=nm,SE=se,extra_cost=se*cost(regs[k],'se_low'),**metrics[nm]))
            for td in (9,10,11):
                for ts in (4.95,5,5.05):
                    nm='B' if d<=td else ('A' if s<=ts else 'Cpair')
                    grids.append(dict(seed=seed,roi=k,Td=td,Ts=ts,changed=int(nm!=branch),SE=int(nm=='Cpair'),**metrics[nm]))
        if seed%5==4: print(hold,seed+1,flush=True)
pd.DataFrame(checks).to_csv(out/'hashes.csv',index=False)
r=pd.DataFrame(rows)
r.to_csv(out/'roi.csv',index=False)
g=pd.DataFrame(grids).groupby(['Td','Ts']).agg(mae_pp=('mae_pp','mean'),iou=('iou','mean'),changed_out_of_240=('changed','sum'),SE_total=('SE','sum'))
g.to_csv(out/'grid.csv')
print(g)
cols=['mae_pp','iou','FP_pct','FN_pct','wrong_pixel_pct']
def summary(t):
    return pd.Series({**t[cols].mean().to_dict(),'wrong':t.wrong.sum(),'SE':t.SE.sum(),'cost_ratio':1+t.extra_cost.sum()/t.low_cost.sum()})
seeds=r.groupby(['method','seed']).apply(summary,include_groups=False).reset_index()
seeds.to_csv(out/'seeds.csv',index=False)
summ=seeds.groupby('method')[cols+['wrong','SE','cost_ratio']].agg(['mean','std','min','max'])
summ.columns=['_'.join(v) for v in summ.columns]
summ.to_csv(out/'summary.csv')
print(summ.T.to_string())
main=r.query("method=='adaptive'")
spec=main.groupby(['specimen','seed'])[cols].mean().groupby(level=0).agg(['mean','std'])
spec.columns=['_'.join(v) for v in spec.columns]
spec.to_csv(out/'specimens.csv')
print(spec.to_string())
print(main[main.wrong==1].roi.value_counts(),roc_auc_score(main.wrong,main.risk))
print(main[main.SE==1].roi.value_counts())
print(r[r.roi=='Q980_0h_WC_Overview_Nital'].groupby('method')[cols].mean())
print('Done',len(checks),'ROI-seed sets. Compared with archived masks:',len(sys.argv)>2)
