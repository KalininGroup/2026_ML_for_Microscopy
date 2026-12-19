import sys, os; sys.path.insert(0,os.path.dirname(os.path.abspath(__file__)))
import numpy as np, pandas as pd, warnings; warnings.filterwarnings('ignore')
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.model_selection import GroupKFold
D=pd.concat([pd.read_pickle('sel_data2_part0.pkl'),pd.read_pickle('sel_data2_part1.pkl')],ignore_index=True)
D=D[D.rms.notna()].copy(); D['y']=np.log(D.rms.clip(lower=0.005))
g=D.groupby('sid')
D['nm']=g.sc.transform(lambda s:(s-s.mean())/(s.std()+1e-9)); D['dZr']=D.dZ-g.dZ.transform('min'); D['dpgr']=D.dpg-g.dpg.transform('min'); D['lrar']=D.lra-g.lra.transform('min')
D['nsame']=D.groupby(['sid','T']).sc.transform('count'); D['nT']=g['T'].transform('nunique')
for c in ['en_abs','en_inv','rad_inv','z_inv','role_diff']: D[c+'r']=D[c]-g[c].transform('min')
base=['rank','sc','dsc','nm','dZ','same','dpg','dZr','dpgr','lra','lrb','lrar','n','cross','nsame','nT']
new=['en_abs','en_inv','rad_inv','z_inv','role_new','role_old','role_diff','en_absr','en_invr','rad_invr','z_invr','role_diffr']
D.to_pickle('sel_all.pkl')
def cv(feats,name,**kw):
    p=np.zeros(len(D))
    for tr,te in GroupKFold(5).split(D,groups=D.sid):
        m=HistGradientBoostingRegressor(max_iter=kw.get('it',300),learning_rate=0.05,max_depth=kw.get('d',5),min_samples_leaf=20,random_state=0).fit(D.iloc[tr][feats],D.iloc[tr].y); p[te]=m.predict(D.iloc[te][feats])
    D['p']=p; s=D.loc[D.groupby('sid').p.idxmin()]; x=s.rms.values
    print('%-34s n=%d mean %.3f median %.3f <0.1 %.3f <0.2 %.3f >0.3 %.3f'%(name,len(x),x.mean(),np.median(x),(x<.1).mean(),(x<.2).mean(),(x>.3).mean()),flush=True)
print('queries',D.sid.nunique(),'rows',len(D))
o=D.loc[D.groupby('sid').rms.idxmin()].rms.values; print('oracle: median %.3f <0.1 %.3f'%(np.median(o),(o<.1).mean()))
cv(base,'base features'); cv(base+new,'+ chemistry-ordering features'); cv(base+new,'+ chem, deeper/longer',it=500,d=6)
