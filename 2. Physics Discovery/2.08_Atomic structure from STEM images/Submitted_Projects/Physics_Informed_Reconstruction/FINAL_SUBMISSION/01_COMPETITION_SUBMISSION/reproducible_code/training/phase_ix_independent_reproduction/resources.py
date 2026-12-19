"""Fold-isolated resources for an arbitrary set of held-out Training formulas.
Every resource that is fitted on true training structures is rebuilt from the kept samples only:
  library  template store (00_baseline/build.py body, as chuhui/candidates/build_sample_libs.py does)
  physics  M7 physics priors (05_.../10_checkpoint3A/train.py prior(), as 11_checkpoint3B/fold_priors.py does)
  h3       H3 ExtraTrees thickness/vacuum regressor (chuhui/candidates/h3_folds.py recipe)
  layer    F55 layer-order prior counts (feat55.Priors)
Excluded set is given as a tuple of fold5 ids; cached under 02_fold_isolation/resources/ex_<ids>.pkl (local only).
`python resources.py check` rebuilds the shipped sha256%3 bank-0 resources and compares them (reproduction test)."""
import os,sys,json,pickle,time,hashlib,tempfile,resource
from pathlib import Path
import numpy as np,pandas as pd
os.environ.setdefault('OMP_NUM_THREADS','1')
S=Path(__file__).resolve().parent;sys.path.insert(0,str(S))
import feat55 as F
T=F.T;RT=T/'Final_Submission/runtime';B=RT/'00_baseline'
OUT=T/'Phase_IX_Independent_Training/02_fold_isolation/resources';OUT.mkdir(exist_ok=True)
FOLDS=pd.read_csv(T/'Phase_IX_Independent_Training/02_fold_isolation/folds.csv').set_index('sample_id')
def _build_mod():
    sys.path.insert(0,str(B));o=os.getcwd();os.chdir(B)
    try:
        import build as BLD
    finally:os.chdir(o)
    return BLD
def library(keep_ids):
    BLD=_build_mod();orig,real=BLD.lib,BLD.fold;keep=set(map(int,keep_ids));o=os.getcwd()
    try:
        BLD.lib={k:a for k,a in orig.items() if int(a['sid']) in keep};BLD.fold=lambda q:-1
        with tempfile.TemporaryDirectory() as tmp:
            os.chdir(tmp);os.mkdir('models');BLD.build(0);store=pickle.load(open('models/f0.pkl','rb'))
    finally:BLD.lib,BLD.fold=orig,real;os.chdir(o)
    assert set(store['ids'])==keep;return store
_PH=None
def physics(keep_ids):
    global _PH
    if _PH is None:
        home=T/'05_physics_informed_crystal_reconstruction/11_checkpoint3B_joint_reconstruction';o=os.getcwd();os.chdir(home);g={'__name__':'phys'}
        src=(home/'../10_checkpoint3A/train.py').read_text().split('allpr=')[0]
        src=src.replace("home/'isolated'","home/'run'").replace("home/'training_data_manifest.json'","home/'../10_checkpoint3A/training_data_manifest.json'")
        try:exec(src,g)
        finally:os.chdir(o)
        _PH=g
    keep=set(map(int,keep_ids));ids=[i for i in _PH['ids'] if int(_PH['D'][i]['sid']) in keep]
    assert len(ids)==len(keep);return _PH['prior'](ids)
def h3(keep_ids):
    sys.path[:0]=[str(RT),str(B)];o=os.getcwd();os.chdir(RT)
    try:
        import thickness
    finally:os.chdir(o)
    from sklearn.ensemble import ExtraTreesRegressor
    from sklearn.pipeline import make_pipeline
    from sklearn.impute import SimpleImputer
    keep=set(map(int,keep_ids));lib=thickness.lib
    ids=[k for k,a in lib.items() if int(a['sid']) in keep]
    xs=pd.DataFrame([thickness.true(lib[i]) for i in ids]);ys=pd.DataFrame([{k:lib[i][k] for k in ['h','v','c']} for i in ids])
    table=pd.concat([xs,ys],axis=1).groupby('wp').median();med=ys.median();cols=xs.columns.drop('wp').tolist()
    X=np.column_stack([xs[cols].to_numpy(float),xs.wp.to_numpy()[:,None]==table.index.to_numpy()])
    m=make_pipeline(SimpleImputer(strategy='median'),ExtraTreesRegressor(n_estimators=75,random_state=34,min_samples_leaf=2,n_jobs=1)).fit(X,ys)
    return ({'ET':m},cols,table,med)
def layer(keep_ids):
    keep=set(map(int,keep_ids));return F.Priors([a for a in F.load_lib().values() if int(a['sid']) in keep])
def keep_for(excluded):
    return sorted(FOLDS.index[~FOLDS.fold5.isin(excluded)])
def get(excluded):
    """excluded: iterable of fold5 ids. Returns dict(library,physics,h3,layer,keep,meta)."""
    ex=tuple(sorted(set(excluded)));p=OUT/('ex_'+'-'.join(map(str,ex))+'.pkl')
    if p.exists():return pickle.load(open(p,'rb'))
    keep=keep_for(ex);t=time.time();r=dict(excluded=ex,keep=keep)
    for k,fn in [('library',library),('physics',physics),('h3',h3),('layer',layer)]:
        t1=time.time();r[k]=fn(keep);r[k+'_s']=time.time()-t1
    held=set(FOLDS.formula[FOLDS.fold5.isin(ex)]);kept=set(FOLDS.formula[FOLDS.index.isin(keep)])
    assert not held&kept
    r['meta']=dict(excluded=ex,n_keep=len(keep),n_templates=len(r['library']['templates']),seconds=time.time()-t,
                   maxrss_MB=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/2**20)
    tmp=p.with_suffix('.part');pickle.dump(r,open(tmp,'wb'));tmp.replace(p);return r
def check():
    """Rebuild bank-0 (sha256(formula)%3!=0) resources and compare with the shipped files."""
    keep=sorted(FOLDS.index[FOLDS.bank3!=0]);res={}
    a=library(keep);b=pickle.load(open(B/'models/f0.pkl','rb'))
    res['library_ids_equal']=sorted(a['ids'])==sorted(b['ids']);res['library_templates']=[len(a['templates']),len(b['templates'])]
    res['library_gids_equal']=[t['gid'] for t in a['templates']]==[t['gid'] for t in b['templates']];res['km_equal']=a['km']==b['km']
    p=physics(keep);q=pickle.load(open(B/'models/priors0.pkl','rb'))
    res['physics_ks_equal']=p[0]==q[0];res['physics_cn_equal']=p[3]==q[3];res['physics_ratio_close']=bool(np.allclose(p[2],q[2]))
    res['physics_pairs_close']=set(p[1])==set(q[1]) and all(np.allclose(v,q[1][k]) for k,v in p[1].items())
    m=h3(keep);ref=__import__('joblib').load(RT/'06_thickness_regression/thickness_regressor.joblib')
    sys.path.insert(0,str(RT));import thickness
    lib=thickness.lib;X=pd.DataFrame([thickness.true(a) for a in list(lib.values())[:300]])
    f=lambda mm:mm[0]['ET'].predict(np.column_stack([X[mm[1]].to_numpy(float),X.wp.to_numpy()[:,None]==mm[2].index.to_numpy()]))
    res['h3_max_pred_diff_vs_thickness_regressor']=float(np.abs(f(m)-f(ref)).max())
    (T/'Phase_IX_Independent_Training/02_fold_isolation/resource_reproduction_check.json').write_text(json.dumps(res,indent=1,default=str));print(res)
if __name__=='__main__':
    if sys.argv[1]=='check':check()
    else:
        r=get([int(x) for x in sys.argv[1].split(',')]);print(r['meta'])
