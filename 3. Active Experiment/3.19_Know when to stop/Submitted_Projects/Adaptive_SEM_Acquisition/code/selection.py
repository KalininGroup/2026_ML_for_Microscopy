"""Inner selection. Only the validation predictions and targets of the two training specimens enter choose()."""
from itertools import product
from typing import NamedTuple
import json, hashlib
from pathlib import Path
import numpy as np
import pandas as pd
from sem_io import layout,label,args
GAPS=(5.,7.5,8.,9.,10.,11.,12.,12.5,15.,20.)
LIMITS=(4.,5.,6.)
CS=(1.,.01,100.)
ORDER=('fixed','logit','pair','fallback','gap_only','adaptive','strict')
class Rule(NamedTuple):
    rule:str
    gap:float=10.
    cut:float=5.
    C:float=1.
    block:str='all'
    def code(self):return f'{self.rule}|{self.gap:g}|{self.cut:g}|{self.C:g}|{self.block}'
    @classmethod
    def parse(cls,x):
        n,g,s,c,b=x.split('|');return cls(n,float(g),float(s),float(c),b)
def grids(main):
    gate=[Rule('adaptive',g,s) for g,s in product(GAPS,LIMITS)]
    opts=[Rule(n) for n in ('fixed','logit','pair')]
    f=[Rule('fallback',g) for g in GAPS];h=[Rule('gap_only',g) for g in GAPS]
    families={'nested_gate':gate,'nested_strict':[Rule('strict',g) for g in GAPS]}
    if main:
        families.update(nested_C=[Rule('adaptive',g,s,c) for g,s,c in product(GAPS,LIMITS,CS)],
            nested_family=opts+f+h+gate,nested_noSE=f,nested_noS=h)
    return families

def decide(a,b,s,r):
    # No SE prediction, cost, label or test-set score is available here.
    conflict=100*abs(a-b)>r.gap
    sensitive=s>r.cut
    name=r.rule
    if name=='fixed':return 'A',True
    if name=='logit':return 'B',True
    if name=='pair':return 'Cpair',True
    if name=='sens_A':return ('Cpair' if sensitive else 'A'),True
    if name=='sens_B':return ('Cpair' if sensitive else 'B'),True
    if not conflict:return 'B',True
    if name=='strict':return 'B',False
    if name=='fallback':return 'A',True
    if name=='gap_only':return 'Cpair',True
    if not sensitive:return 'A',True
    if name=='defer':return 'A',False
    if name=='same_route_B':return 'B',True
    if name=='adaptive':return 'Cpair',True
    raise ValueError(r)
def index_predictions(table):
    lookup={}
    for row in table.itertuples(index=False):
        key=(int(row.seed),tuple(row.train.split('|')),row.block,row.C,row.roi)
        assert key not in lookup and row.spec not in key[1]
        lookup[key]=row
    return lookup

def choose(specs,keys,scoped,targets,meta,seed):
    # No outer specimen in any of the four data arguments.
    assert len(specs)==2 and len(keys)==len(targets)==8 and set(keys)==set(targets)==set(meta)
    assert {m['spec'] for m in meta.values()}==set(specs)
    assert all(t.roi in keys and t.train in specs and t.spec in specs and t.train!=t.spec for t in scoped.values())
    families=grids(seed==17)
    metrics={}
    for rr in families.values():
        for rule in rr:
            if rule in metrics:continue
            folds=[];signature=[]
            for v in specs:
                tr=next(s for s in specs if s!=v)
                err=[];costs=[];se=0
                for k in keys:
                    if meta[k]['spec']!=v:continue
                    t=scoped[(tr,rule.C,k)]
                    branch,yes=decide(t.A,t.B,t.sA,rule)
                    if yes:err.append(100*abs(getattr(t,branch)-targets[k]))
                    upgrade=(branch=='Cpair')
                    costs.append(meta[k]['low']+upgrade*meta[k]['extra'])
                    se+=int(upgrade)
                    signature.append({'A':'A','B':'B','Cpair':'C'}[branch] if yes else '-')
                assert len(costs)==4
                folds.append((np.mean(err) if err else np.nan,len(err),sum(e>5. for e in err),np.mean(costs),se))
            a,b=folds
            eligible=(a[1]>0 and b[1]>0 and a[1]+b[1]>=6) if rule.rule=='strict' else True
            metrics[rule]=dict(variant=rule.code(),inner_mae=(a[0]+b[0])/2,inner_cost=(a[3]+b[3])/2,
                  n_accepted=a[1]+b[1],n_wrong=a[2]+b[2],n_se=a[4]+b[4],
                  val_1=specs[0],mae_1=a[0],val_2=specs[1],mae_2=b[0],pattern=''.join(signature),eligible=eligible)
    rows=[];choices=[]
    for name,rr in families.items():
        selective=name=='nested_strict'
        ok=[q for q in rr if metrics[q]['eligible']]
        def criteria(q):
            z=metrics[q]
            return (z['inner_mae'],-z['n_accepted'] if selective else z['inner_cost'])
        def rank(q):return (*criteria(q),ORDER.index(q.rule),q.gap,q.cut,CS.index(q.C))
        if ok:
            winner=min(ok,key=rank)
            tied=[q for q in ok if criteria(q)==criteria(winner)]
            result=dict(metrics[winner])
            n_min=sum(metrics[q]['inner_mae']==metrics[winner]['inner_mae'] for q in ok)
        else:
            winner=Rule('logit');tied=[];n_min=0
            result=dict(variant=winner.code(),inner_mae=np.nan,inner_cost=np.nan,eligible=False)
        choices.append(dict(analysis=name,**result,n_grid=len(rr),n_min_mae=n_min,n_tied=len(tied),
                        n_patterns=len(set((q.C,metrics[q]['pattern']) for q in rr))))
        for q in rr:
            rows.append(dict(analysis=name,**metrics[q],selected=(q==winner),tied=q in tied))
    return rows,choices

def select_all(root,out,table=None):
    paths,regs=layout(root)
    if table is None:table=pd.read_csv(out/'estimates.csv',float_precision='round_trip')
    meta=json.loads((out/'meta.json').read_text())
    # Never pass any two-specimen fit to tuning. Inner folds require single-specimen fits.
    inner=table[(~table.train.str.contains('|',regex=False))&(table.block=='all')]
    allrows=[];selected=[];log=[]
    for outer in sorted({r['specimen'] for r in regs.values()}):
        trspec=sorted({r['specimen'] for r in regs.values()}-{outer})
        trkeys=sorted(k for k in regs if regs[k]['specimen'] in trspec)
        scoped_meta={k:meta[k] for k in trkeys}
        target={k:float(label(paths,k).mean()) for k in trkeys}
        data=inner[inner.train.isin(trspec)&inner.spec.isin(trspec)]
        assert outer not in data.train.values and outer not in data.spec.values
        for seed,part in data.groupby('seed'):
            scoped={(t.train,t.C,t.roi):t for t in part.itertuples(index=False)}
            assert len(scoped)==len(part)==(24 if seed==17 else 8)
            grid,keys=choose(trspec,trkeys,scoped,target,scoped_meta,seed)
            allrows.extend(dict(outer=outer,seed=seed,**r) for r in grid)
            selected.extend(dict(outer=outer,seed=seed,**r) for r in keys)
            log.append(dict(outer=outer,seed=seed,inner_train_val='|'.join(trspec),label_ids='|'.join(trkeys),n_inner=len(part)))
    pd.DataFrame(allrows).to_csv(out/'inner_scores.csv',index=False)
    pd.DataFrame(log).to_csv(out/'split_audit.csv',index=False)
    ch=pd.DataFrame(selected);ch.to_csv(out/'choices.csv',index=False)
    (out/'choices.sha256').write_text(hashlib.sha256((out/'choices.csv').read_bytes()).hexdigest())
    return ch
if __name__=='__main__':
    ch=select_all(*args())
    print(ch.query('seed==17')[['outer','analysis','variant','inner_mae','n_se','n_tied','n_patterns']].round(4).to_string(index=False))


