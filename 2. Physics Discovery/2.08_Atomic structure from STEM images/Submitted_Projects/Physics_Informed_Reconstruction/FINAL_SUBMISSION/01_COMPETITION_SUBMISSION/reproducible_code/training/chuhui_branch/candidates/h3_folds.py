"""Retrain H3 (ExtraTrees thickness model, same recipe as runtime/thickness.py) three times,
each time without one formula fold, so training-image candidates get heights from a model
that never saw their material. Output: bench/out/h3_fold{0,1,2}.joblib"""
import os,sys
W='/home/chenchuhuihu/hackthon/repo/runtime';os.chdir(W);sys.path[:0]=[W,W+'/00_baseline']
import warnings;warnings.filterwarnings('ignore')
import numpy as np,pandas as pd,joblib,json
from sklearn.ensemble import ExtraTreesRegressor
from sklearn.pipeline import make_pipeline
from sklearn.impute import SimpleImputer
from thickness import true,lib
from build import fold,formula
import hashlib
SG=lambda sid:int(hashlib.sha256(str(sid).encode()).hexdigest(),16)%3
MODE=sys.argv[1] if len(sys.argv)>1 else 'formula'
for f in range(3):
 ids=[k for k,a in lib.items() if (SG(a['sid']) if MODE=='sample' else fold(formula(a)))!=f]
 xs=pd.DataFrame([true(lib[i]) for i in ids]);ys=pd.DataFrame([{k:lib[i][k] for k in ['h','v','c']} for i in ids])
 table=pd.concat([xs,ys],axis=1).groupby('wp').median();med=ys.median();cols=xs.columns.drop('wp').tolist()
 X=np.column_stack([xs[cols].to_numpy(float),xs.wp.to_numpy()[:,None]==table.index.to_numpy()])
 m=make_pipeline(SimpleImputer(strategy='median'),ExtraTreesRegressor(n_estimators=75,random_state=34,min_samples_leaf=2)).fit(X,ys)
 joblib.dump(({'ET':m},cols,table,med),f'/home/chenchuhuihu/hackthon/bench/out/h3_{"sample" if MODE=="sample" else "fold"}{f}.joblib',compress=3)
 print('fold',f,'trained on',len(ids),'of',len(lib))
