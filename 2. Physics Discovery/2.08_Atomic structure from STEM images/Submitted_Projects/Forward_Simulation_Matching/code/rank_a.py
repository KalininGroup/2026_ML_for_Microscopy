import os
import sys, os; sys.path.insert(0,os.path.dirname(os.path.abspath(__file__)))
import numpy as np, pandas as pd, pyarrow.parquet as pq, re
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.model_selection import GroupKFold
from stemsim import Z
C=pd.read_pickle('cands.pkl'); meta=pd.read_pickle('meta2.pkl')
q=pd.concat([pq.read_table(os.environ.get('STEM_DATA','../data')+'/%s-00000-of-00001.parquet'%s,columns=['id','question']).to_pandas() for s in ('train','test')])
q=q.set_index('id').question
def pf(s):
    f=re.search(r'formula is (\S+)\.',s).group(1); out={}
    for e,c in re.findall(r'([A-Z][a-z]?)(\d*)',f): out[e]=out.get(e,0)+(int(c) if c else 1)
    return out
def build(ids,with_label):
    rows=[]
    for sid in ids:
        c=C.get(sid)
        if c is None: continue
        fd=pf(q[sid]); zs=sorted(Z[e] for e in fd); w=[Z[e]**1.7 for e in fd]
        g=dict(l1=c['l1'],l2=c['l2'],th=c['th'],cmax=c['cmax'],f=sum(fd.values()),nel=len(fd),zmax=zs[-1],zmin=zs[0],zr=zs[-1]/zs[0],zmean=np.mean(zs),wr=max(w)/min(w))
        cs=sorted(c['cands'],key=lambda x:x['L']); 
        # dedupe by length
        uniq=[]; 
        for x in cs:
            if not any(abs(x['L']-u['L'])<0.02 and abs(x['ang']-u['ang'])<2 for u in uniq): uniq.append(x)
        for rk,x in enumerate(uniq[:14]):
            r=dict(id=sid,rank=rk,L=x['L'],ang=x['ang'],ncc=x['ncc'],ov=x['ov'],ai=abs(x['i']),aj=abs(x['j']),Lr1=x['L']/g['l1'],Lr2=x['L']/g['l2'],**g)
            if with_label: r['y']=int(abs(x['L']-A_TEXT[sid])<0.05)
            rows.append(r)
    return pd.DataFrame(rows)
tr_ids=meta[(meta.split=='train')].id.tolist(); A_TEXT=dict(zip(meta.id,meta.a))
D=build(tr_ids,True)
cov=D.groupby('id').y.max(); print('train samples with a candidate within 0.05 Å of a_text: %.3f (of %d with candidates)'%(cov.mean(),len(cov)))
feat=[c for c in D.columns if c not in ('id','y')]
oof=np.zeros(len(D)); gkf=GroupKFold(5)
for tr,te in gkf.split(D,D.y,D.id):
    m=HistGradientBoostingClassifier(max_iter=250,learning_rate=0.06,max_leaf_nodes=15).fit(D.iloc[tr][feat],D.iloc[tr].y); oof[te]=m.predict_proba(D.iloc[te][feat])[:,1]
D['p']=oof; pick=D.loc[D.groupby('id').p.idxmax()]; pick['err']=(pick.L-pick.id.map(A_TEXT)).abs()
base=D[D['rank']==0].copy(); base['err']=(base.L-base.id.map(A_TEXT)).abs()
n_all=len(tr_ids); missing=n_all-len(pick); med=np.median(list(A_TEXT[i] for i in tr_ids))
tot_err=pick.err.sum()+sum(abs(A_TEXT[i]-med) for i in tr_ids if i not in set(pick.id))
print('samples w/o candidates (blank/failed):',missing)
print('finest-lattice baseline MAE (rank 0): %.3f'%base.err.mean())
print('ranked-candidate model CV MAE (over samples with candidates): %.3f ; incl. fallback for the rest: %.3f'%(pick.err.mean(),tot_err/n_all))
print('share of samples with error >0.3: %.3f ; >0.1: %.3f'%((pick.err>0.3).mean(),(pick.err>0.1).mean()))
pick=pick.merge(meta[['id','ga']],on='id'); print(pick.groupby(pick.ga==90).err.agg(['mean','count']).round(3))
pick.to_pickle('rank_pick.pkl')
