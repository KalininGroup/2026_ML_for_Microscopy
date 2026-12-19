import pandas as pd, numpy as np,sys
from pathlib import Path
from sklearn.metrics import roc_auc_score
p=Path(sys.argv[1])
t=pd.read_csv(p/'outer_roi.csv',float_precision='round_trip')
t=t[t.method.isin(['v2','same_route_B','A_only','B_only','C_all'])].copy()
n=1024**2
u=t.prediction_fraction*n
v=t.reference_fraction*n
inter=(u+v)*t.iou/(1+t.iou)
assert np.max(abs(inter-np.rint(inter)))<1e-8
t['FP']=u-np.rint(inter)
t['FN']=v-np.rint(inter)
t['FP_pct']=100*t.FP/n;t['FN_pct']=100*t.FN/n
t['bad_pct']=t.FP_pct+t.FN_pct
t['risk']=np.maximum(t.gap_pp/10,t.sensitivity_pp/5)
f=t[t.method=='v2']
print(f.groupby('specimen')[['error_pp','iou','FP_pct','FN_pct']].mean())
print(t.groupby(['method','seed'])[['error_pp','iou','FP_pct','FN_pct','bad_pct']].mean().groupby('method').agg(['mean','std']).T)
print(f.groupby('seed')[['error_pp','iou','FP_pct','FN_pct']].mean().agg(['min','max']))
print(roc_auc_score(f.wrong,f.risk),f[f.wrong].roi.value_counts())
print(f[f.branch=='Cpair'].roi.value_counts())
print(f.groupby('roi').gap_pp.agg(['min','max']))
print(t[t.roi=='Q980_0h_WC_Overview_Nital'].groupby('method')[['error_pp','iou','FP_pct','FN_pct']].mean())
if Path('recomputed/roi.csv').exists():
    t.method=t.method.replace({'v2':'adaptive','same_route_B':'replace_C_by_B'})
    j=t.merge(pd.read_csv('recomputed/roi.csv'),on=['method','seed','roi'],validate='1:1')
    assert len(j)==1200
    for m in ['FP','FN','iou']:
        assert np.max(abs(j[m+'_x']-j[m+'_y']))<1e-12
    print('All 1200 checks passed')
