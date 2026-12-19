import sys, os; sys.path.insert(0,os.path.dirname(os.path.abspath(__file__)))
import pickle, numpy as np, pandas as pd, warnings; warnings.filterwarnings('ignore')
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.model_selection import GroupKFold
from predict import load_templates, meta
from feat_lib import *
tm={t.id:t for t in load_templates(meta[meta.split=='train'].id.tolist())}
W={}
for k in (0,1): W.update(pickle.load(open('wide_train_%d.pkl'%k,'rb')))
rows=[]
for sid,fits in W.items():
    if fits: rows+=make_rows(sid,fits,tm)
D=add_derived(pd.DataFrame(rows)); D=D[D.rms.notna()].copy(); D['rel']=D.rms-D.groupby('sid').rms.transform('min'); D['y']=np.log(D.rel+0.01); D.to_pickle('sel_wide_all.pkl')
F=BASE+NEW
def rep(name,s):
    x=s.rms.values; print('%-44s n=%d mean %.3f median %.3f <0.1 %.3f <0.2 %.3f >0.3 %.3f'%(name,len(x),x.mean(),np.median(x),(x<.1).mean(),(x<.2).mean(),(x>.3).mean()),flush=True)
rep('oracle (wide, 120 fits)',D.loc[D.groupby('sid').rms.idxmin()])
p=np.zeros(len(D))
for tr,te in GroupKFold(5).split(D,groups=D.sid):
    a,b=D.iloc[tr],D.iloc[te]; p[te]=HistGradientBoostingRegressor(max_iter=500,learning_rate=0.05,max_depth=6,min_samples_leaf=20,random_state=0).fit(a[F],a.y).predict(b[F])
D['p']=p; rep('wide selector (CV)',D.loc[D.groupby('sid').p.idxmin()])
old=pd.read_pickle('sel_all.pkl'); o=old[old.sid.isin(D.sid.unique())]
# old pipeline on the same queries (needs its own CV predictions)
old=old.copy(); old['rel']=old.rms-old.groupby('sid').rms.transform('min'); po=np.zeros(len(old))
for tr,te in GroupKFold(5).split(old,groups=old.sid):
    a,b=old.iloc[tr],old.iloc[te]; po[te]=HistGradientBoostingRegressor(max_iter=500,learning_rate=0.05,max_depth=6,min_samples_leaf=20,random_state=0).fit(a[F],np.log(a.rel+0.01)).predict(b[F])
old['p']=po; sub=old[old.sid.isin(D.sid.unique())]; rep('old narrow pipeline, same queries',sub.loc[sub.groupby('sid').p.idxmin()])
