import sys, os; sys.path.insert(0,os.path.dirname(os.path.abspath(__file__)))
import numpy as np, pandas as pd, warnings; warnings.filterwarnings('ignore')
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.model_selection import GroupKFold
from feat_lib import BASE,NEW
F=BASE+NEW; W=pd.read_pickle('sel_wide_all.pkl'); N=pd.read_pickle('sel_all.pkl'); N['rel']=N.rms-N.groupby('sid').rms.transform('min'); N['y']=np.log(N.rel+0.01)
def rep(name,s):
    x=s.rms.values; print('%-44s n=%d mean %.3f median %.3f <0.1 %.3f <0.2 %.3f >0.3 %.3f'%(name,len(x),x.mean(),np.median(x),(x<.1).mean(),(x<.2).mean(),(x>.3).mean()),flush=True)
p=np.zeros(len(W)); pn=np.zeros(len(W))
for tr,te in GroupKFold(5).split(W,groups=W.sid):
    tests=set(W.iloc[te].sid); a=W.iloc[tr]; n=N[~N.sid.isin(tests)]
    X=pd.concat([a[F],n[F]]); y=pd.concat([a.y,n.y])
    p[te]=HistGradientBoostingRegressor(max_iter=500,learning_rate=0.05,max_depth=6,min_samples_leaf=20,random_state=0).fit(X,y).predict(W.iloc[te][F])
    pn[te]=HistGradientBoostingRegressor(max_iter=500,learning_rate=0.05,max_depth=6,min_samples_leaf=20,random_state=0).fit(n[F],n.y).predict(W.iloc[te][F])
W['p']=p; rep('wide candidates, selector on wide+narrow',W.loc[W.groupby('sid').p.idxmin()])
W['p']=pn; rep('wide candidates, selector on narrow only',W.loc[W.groupby('sid').p.idxmin()])
