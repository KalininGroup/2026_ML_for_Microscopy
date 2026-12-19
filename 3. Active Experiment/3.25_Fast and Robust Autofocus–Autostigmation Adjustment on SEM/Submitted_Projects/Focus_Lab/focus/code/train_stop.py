from learn import *
from trust import SIDES,vector,score,product
HOME=Path(__file__).parent
JOB=WORK/'efficiency-v1'
def examples(v):
    grid=read(v)[2:-2,2:-2,2:-2]
    h=len(grid)//2
    pts=np.indices(grid.shape[:3]).reshape((3,-1)).T
    p=grid[tuple(pts.T)]
    j=pts[:,None,:]+np.array(SIDES)[None,:,:]
    others=grid[tuple(np.moveaxis(j.clip(0,2*h),2,0))]
    ok=((j>=0)&(j<=2*h)).all(2)&(others[:,:,0]<p[:,None,0])
    mask=np.array([[(b>>k)&1 for b in a for k in (0,1)]for a in product((1,2,3),repeat=3)],bool)
    ids,m=np.where((ok[:,None,:]|~mask[None,:,:]).all(-1))
    X=vector(p[ids],others[ids],mask[m])
    Y=(pts[ids]==h).all(1).astype(int)
    return X,Y
def export(model):
    arrays={k:[] for k in ['left','right','feature','value','threshold']}
    j=0;roots=[]
    for tree in model.estimators_:
        t=tree.tree_
        roots.append(j)
        arrays['left'].extend(t.children_left+j)
        arrays['right'].extend(t.children_right+j)
        arrays['feature'].extend(t.feature)
        a=t.value[:,0]
        arrays['value'].extend(a[:,1]/a.sum(1))
        arrays['threshold'].extend(t.threshold)
        j+=t.node_count
    return dict(roots=np.asarray(roots,dtype='int32'),**{k:np.asarray(v,dtype='int32'if k in ('left','right','feature')else float) for k,v in arrays.items()})
def build(pair):
    from sklearn.ensemble import ExtraTreesClassifier
    split,fold=pair
    train,test=fold['train'],fold['val']
    assert not set(train)&set(test)
    if split!='volume':assert not set(map(DATES.get,train))&set(map(DATES.get,test))
    if split=='dual':assert not set(map(mag.get,train))&set(map(mag.get,test))
    X,Y=[np.concatenate(vals,axis=0)for vals in zip(*(examples(v)for v in train))]
    clf=ExtraTreesClassifier(n_estimators=96,min_samples_leaf=2,max_depth=20,max_features='sqrt',random_state=1825,n_jobs=1).fit(X,Y)
    trees=export(clf)
    for i in range(0,len(X),512):
        x=X[i:i+512]
        np.testing.assert_allclose(score(trees,x),clf.predict_proba(x)[:,1],atol=1e-12,rtol=0)
    name=split+str(fold['fold'])
    np.savez_compressed(JOB/'trust'/(name+'.npz'),train=train,test=test,**trees)
    return dict(name=name,n=len(Y),positive=int(Y.sum()),nodes=len(trees['left']),held=test)
def trust_model(v,split):
    fold=next(f for f in groups()[split]if v in f['val'])
    with np.load(JOB/'trust'/(split+str(fold['fold'])+'.npz'))as f:state=dict(f)
    assert set(state['train'])==set(fold['train']) and set(state['test'])==set(fold['val'])
    return state
