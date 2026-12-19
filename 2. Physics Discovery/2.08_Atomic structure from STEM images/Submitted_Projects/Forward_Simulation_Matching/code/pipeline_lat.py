import os
import sys, os; sys.path.insert(0,os.path.dirname(os.path.abspath(__file__)))
import numpy as np, pandas as pd, pyarrow.parquet as pq, re, warnings; warnings.filterwarnings('ignore')
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.model_selection import GroupKFold
from stemsim import Z
C=pd.read_pickle('cands2.pkl'); meta=pd.read_pickle('meta2.pkl')
q=pd.concat([pq.read_table(os.environ.get('STEM_DATA','../data')+'/%s-00000-of-00001.parquet'%s,columns=['id','question']).to_pandas() for s in ('train','test')]).set_index('id').question
def pf(s):
    f=re.search(r'formula is (\S+)\.',s).group(1); out={}
    for e,c in re.findall(r'([A-Z][a-z]?)(\d*)',f): out[e]=out.get(e,0)+(int(c) if c else 1)
    return out
A_TEXT=dict(zip(meta.id,meta.a))
def build(ids,lab):
    rows=[]
    for sid in ids:
        c=C.get(sid)
        if c is None: continue
        fd=pf(q[sid]); zs=sorted(Z[e] for e in fd); w=[Z[e]**1.7 for e in fd]
        g=dict(l1=c['l1'],l2=c['l2'],th=c['th'],cmax=c['cmax'],f=sum(fd.values()),nel=len(fd),zmax=zs[-1],zmin=zs[0],zr=zs[-1]/zs[0],zmean=np.mean(zs),wr=max(w)/min(w))
        uniq=[]
        for x in sorted(c['cands'],key=lambda x:x['L']):
            if not any(abs(x['L']-u['L'])<0.02 and abs(x['ang']-u['ang'])<2 for u in uniq): uniq.append(x)
        for rk,x in enumerate(uniq[:14]):
            r=dict(id=sid,rank=rk,L=x['L'],ang=x['ang'],ncc=x['ncc'],ov=x['ov'],ai=abs(x['i']),aj=abs(x['j']),Lr1=x['L']/g['l1'],Lr2=x['L']/g['l2'],vx=x['vx'],vy=x['vy'],**g)
            if lab: r['y']=int(abs(x['L']-A_TEXT[sid])<0.05)
            rows.append(r)
    return pd.DataFrame(rows)
tr_ids=meta[meta.split=='train'].id.tolist(); te_ids=meta[meta.split=='test'].id.tolist()
D=build(tr_ids,True); T=build(te_ids,False)
feat=[c for c in D.columns if c not in ('id','y','vx','vy')]
oof=np.zeros(len(D))
for tr,te in GroupKFold(5).split(D,D.y,D.id):
    m=HistGradientBoostingClassifier(max_iter=250,learning_rate=0.06,max_leaf_nodes=15,random_state=0).fit(D.iloc[tr][feat],D.iloc[tr].y); oof[te]=m.predict_proba(D.iloc[te][feat])[:,1]
D['p']=oof
mfull=HistGradientBoostingClassifier(max_iter=250,learning_rate=0.06,max_leaf_nodes=15,random_state=0).fit(D[feat],D.y); T['p']=mfull.predict_proba(T[feat])[:,1]
pd.to_pickle(dict(train=D,test=T),'lat_rank.pkl')
top=D.loc[D.groupby('id').p.idxmax()]; print('train oof a MAE: %.3f'%((top.L-top.id.map(A_TEXT)).abs().mean()),' n=',len(top),' | test candidates available for',T.id.nunique(),'of',len(te_ids))
