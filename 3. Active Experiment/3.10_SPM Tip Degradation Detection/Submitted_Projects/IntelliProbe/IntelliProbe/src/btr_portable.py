"""Export trusted fitted BTR models as array-only data, with numerical parity checks.
Usage on Windows: python btr_portable.py --export --root . --out "%USERPROFILE%/Downloads/BTR_Portable"
Usage on Mac: python btr_portable.py --install --root ~/Downloads/BTR_Portable
"""
import argparse, pathlib, shutil
import numpy as np
import joblib
NAMES=['btr_calibration_models.joblib','btr_v2_calibration_models.joblib','btr_v3_calibration_models.joblib']
DIRS=['AFM_Blind_Tip','AFM_Blind_Tip_V2','AFM_Blind_Tip_V3']
class Forest:
    def __init__(self,d):
        self.d=d; self.n_features_in_=d['n_features']; self.n_jobs=1
        if d['classes'] is not None:self.classes_=d['classes']
    def _predict(self,X):
        X=np.asarray(X,dtype=np.float32); assert X.ndim==2 and X.shape[1]==self.n_features_in_ and np.isfinite(X).all()
        out=np.zeros((len(X),self.d['trees'][0][4].shape[1]),float); ix=np.arange(len(X))
        for l,r,f,t,v in self.d['trees']:
            n=np.zeros(len(X),dtype=np.intp)
            while True:
                active=l[n]>=0
                if not active.any():break
                i=ix[active];j=n[active];n[active]=np.where(X[i,f[j]]<=t[j],l[j],r[j])
            out+=v[n]
        return out/len(self.d['trees'])
    def predict_proba(self,X):return self._predict(X)
    def predict(self,X):
        v=self._predict(X)
        return self.classes_[v.argmax(1)] if hasattr(self,'classes_') else v[:,0]
class Linear:
    def __init__(self,d):self.d=d;self.classes_=d['classes'];self.n_features_in_=len(d['mean'])
    def predict_proba(self,X):
        d=self.d;z=((np.asarray(X,dtype=float)-d['mean'])/d['scale'])@d['coef'].T+d['intercept'];z-=z.max(axis=1,keepdims=True);p=np.exp(z);return p/p.sum(axis=1,keepdims=True)
def encode(m):
    if isinstance(m,dict):return {k:encode(v) for k,v in m.items()}
    if isinstance(m,(list,tuple)):return [encode(v) for v in m]
    if hasattr(m,'estimators_'):
        cls=np.asarray(m.classes_) if hasattr(m,'classes_') else None;trees=[]
        for e in m.estimators_:
            t=e.tree_;v=t.value[:,0,:].copy()
            if cls is not None:
                s=v.sum(1,keepdims=True);v=np.divide(v,s,out=np.zeros_like(v),where=s>0)
            trees.append((t.children_left.copy(),t.children_right.copy(),t.feature.copy(),t.threshold.copy(),v))
        d={'kind':'forest','classes':cls,'n_features':int(m.n_features_in_),'trees':trees}
    elif hasattr(m,'steps'):
        s,c=[v for _,v in m.steps];assert type(s).__name__=='StandardScaler' and type(c).__name__=='LogisticRegression' and len(c.classes_)>2
        d={'kind':'linear','classes':np.asarray(c.classes_),'mean':s.mean_.copy(),'scale':s.scale_.copy(),'coef':c.coef_.copy(),'intercept':c.intercept_.copy()}
    else:raise TypeError(type(m))
    # Validate the original vs reconstructed predictions with deterministic inputs,
    # including actual split thresholds for the first tree where feasible.
    n=m.n_features_in_;rng=np.random.default_rng(10);X=rng.normal(size=(128,n)).astype('f4')
    if d['kind']=='forest':
        l,r,f,t,v=trees[0];j=np.flatnonzero(f>=0)[:min(64,len(X))];X[np.arange(len(j)),f[j]]=t[j].astype('f4')
    p=decode(d);method='predict_proba' if hasattr(m,'predict_proba') else 'predict';a=getattr(m,method)(X);b=getattr(p,method)(X);err=float(np.max(np.abs(a-b)));print(type(m).__name__,'max error',err,flush=True);np.testing.assert_allclose(a,b,rtol=2e-6,atol=2e-7)
    return d
def decode(x):
    if isinstance(x,list):return [decode(v) for v in x]
    if isinstance(x,dict):
        if x.get('kind')=='forest':return Forest(x)
        if x.get('kind')=='linear':return Linear(x)
        return {k:decode(v) for k,v in x.items()}
    raise TypeError(type(x))
def load(path):return decode(joblib.load(path))
def main():
    p=argparse.ArgumentParser();p.add_argument('--export',action='store_true');p.add_argument('--install',action='store_true');p.add_argument('--root',type=pathlib.Path,default=pathlib.Path('.'));p.add_argument('--out',type=pathlib.Path,default=pathlib.Path.home()/'Downloads'/'BTR_Portable');p.add_argument('--v1-only',action='store_true');a=p.parse_args();assert a.export != a.install
    for name,folder in zip(NAMES,DIRS):
        portable=name.replace('.joblib','.portable.joblib')
        if a.export:
            matches=list(a.root.rglob(name));assert len(matches)==1,f'{name}: expected one match, found {matches}'
            print('Exporting',matches[0],flush=True);a.out.mkdir(parents=True,exist_ok=True);joblib.dump(encode(joblib.load(matches[0])),a.out/portable,compress=3);print('Verified and saved',a.out/portable,flush=True)
        else:
            src=a.root/portable;dest=pathlib.Path.home()/'AFM_Local'/folder/portable;assert src.is_file(),src;dest.parent.mkdir(parents=True,exist_ok=True);shutil.copy2(src,dest);load(dest);print('Installed',dest,flush=True)
        if a.v1_only:break
    if a.install:
        f=pathlib.Path(__file__).resolve().parent/'integrated_detector.py';s=f.read_text();old='models[k]=joblib.load(v);limit(models[k]);print(\'Loaded\',k,v,flush=True)';new="models[k]=__import__('btr_portable').load(v) if str(v).endswith('.portable.joblib') else joblib.load(v);limit(models[k]);print('Loaded',k,v,flush=True)"; anchor="    missing=[f'{k}: {v}' for k,v in paths.items() if not v.is_file()]";insert="    for k in ('btr1','btr2','btr3'):\n        if k in paths:\n            portable=paths[k].with_name(paths[k].name.replace('.joblib','.portable.joblib'))\n            if portable.is_file():paths[k]=portable\n";assert old in s or new in s;assert anchor in s
        if new not in s:
            shutil.copy2(f,f.with_suffix('.py.original'));f.write_text(s.replace(anchor,insert+anchor).replace(old,new));print('Patched',f,flush=True)
if __name__=='__main__':main()
