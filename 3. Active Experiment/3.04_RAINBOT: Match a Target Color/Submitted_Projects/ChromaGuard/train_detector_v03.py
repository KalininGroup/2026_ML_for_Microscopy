"""Train on public photographs; group-disjoint OOF validation; export pure NumPy trees."""
import os
for k in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS','NUMEXPR_NUM_THREADS'): os.environ[k]='1'
import argparse,json,sys,hashlib
from pathlib import Path
import numpy as np
from PIL import Image
from sklearn.ensemble import ExtraTreesClassifier
from sklearn.model_selection import GroupKFold
from sklearn.metrics import precision_recall_fscore_support
import filter_v03 as cg

def metrics(y,p,t):
    a,b,c,_=precision_recall_fscore_support(y,p>=t,average='binary',zero_division=0)
    return dict(threshold=float(t),precision=float(a),recall=float(b),f1=float(c))

def export(model,path):
    arrays={k:[] for k in ('left','right','feature','threshold','prob')}; offsets=[0]
    for e in model.estimators_:
        t=e.tree_; start=offsets[-1]
        for key,src in [('left',t.children_left),('right',t.children_right)]: arrays[key].extend(np.where(src<0,-1,src+start))
        arrays['feature'].extend(t.feature); arrays['threshold'].extend(t.threshold)
        v=t.value[:,0,:]; arrays['prob'].extend(v[:,1]/v.sum(axis=1)); offsets.append(start+t.node_count)
    np.savez_compressed(path,offsets=np.array(offsets),max_depth=np.array(max(e.tree_.max_depth for e in model.estimators_)),**{k:np.asarray(v,dtype=np.int32 if k in ('left','right','feature') else np.float64) for k,v in arrays.items()})

def main():
    p=argparse.ArgumentParser(); p.add_argument('--upstream',type=Path,default=Path('upstream')); p.add_argument('--seeds',nargs='+',type=int,default=[31,47]); p.add_argument('--workers',type=int,default=2); p.add_argument('--out',type=Path,default=Path('detector_v03.npz')); p.add_argument('--report',type=Path,default=Path('training_v03.json')); a=p.parse_args()
    root=a.upstream.resolve(); sys.path.insert(0,str(root)); from scoring import new_light,add_anomalies,info_for
    index=json.loads((root/'data/index.json').read_text(encoding='utf-8')); photos=sorted(index['photos'],key=lambda p:(p['set'],p['time'],p['file'])); X=[]; Y=[]; G=[]; M=[]
    for seed in [None]+a.seeds:
        print('Extracting', 'plain' if seed is None else f'hard seed {seed}',flush=True)
        for n,photo in enumerate(photos):
            image=np.asarray(Image.open(root/'data'/photo['file']).convert('RGB')); info=info_for(photo,index['plastic_rgb']); hit=set(photo.get('anomalies',[]))
            if seed is not None:
                rng=np.random.default_rng([seed]+[ord(ch) for ch in photo['id']]); image=new_light(image,rng)
                image,added=add_anomalies(image,{w:tuple(xy) for w,xy in info['wells'].items()},photo['radius'],np.random.default_rng([seed,n])); hit.update(added)
            names,f=cg._features(cg._global_correct(image,info),info); X.extend(f); Y.extend(w in hit for w in names); G.extend([photo['set']]*len(names)); M.extend([seed is None]*len(names))
            if (n+1)%50==0 or n+1==len(photos): print(f'  {n+1}/{len(photos)}',flush=True)
    X=np.asarray(X,np.float32); Y=np.asarray(Y,dtype=int); G=np.asarray(G); M=np.asarray(M,dtype=bool)
    def model(): return ExtraTreesClassifier(n_estimators=96,max_depth=11,min_samples_leaf=8,max_features=.8,class_weight='balanced',random_state=2026,n_jobs=a.workers)
    oof=np.zeros(len(Y)); folds=[]
    for train,val in GroupKFold(n_splits=3).split(X,Y,G):
        m=model().fit(X[train],Y[train]); oof[val]=m.predict_proba(X[val])[:,1]; folds.append(sorted(set(G[val]))); print('Held-out sets:',folds[-1],flush=True)
    grid=[metrics(Y[~M],oof[~M],t) for t in np.linspace(.1,.95,35)]; best=max(grid,key=lambda r:r['f1']); t=best['threshold']; plain=metrics(Y[M],oof[M],t)
    m=model().fit(X,Y); export(m,a.out); cg._MODEL=None
    # verify exported predictions in same directory as filter module
    expected=Path(cg.__file__).with_name('detector_v03.npz').resolve()
    if a.out.resolve()!=expected: raise ValueError('Use default --out detector_v03.npz beside filter_v03.py')
    err=float(np.max(np.abs(cg._model_probs(X[:128])-m.predict_proba(X[:128])[:,1]))); assert err<1e-10,err
    report=dict(training_seeds=a.seeds,photos=len(photos),well_examples=len(Y),positive=int(Y.sum()),held_out_sets=folds,hard_oof=best,plain_oof=plain,threshold_grid=grid,export_max_error=err,model_sha256=hashlib.sha256(a.out.read_bytes()).hexdigest())
    a.report.write_text(json.dumps(report,indent=2)); print(json.dumps({k:v for k,v in report.items() if k!='threshold_grid'},indent=2))
if __name__=='__main__': main()
