from learn import *
def anis(x):
    h=x[...,1:17].reshape(x.shape[:-1]+(4,4))
    return (h[...,0::2]-h[...,1::2]).mean(axis=-2)
def unit(x):
    return x/np.maximum(np.linalg.norm(x,axis=1,keepdims=True),1.e-12)
def build():
    matrices={}
    for v in VOLS:
        a=anis(read(v)[2:-2,2:-2,2:-2])
        m=len(a)//2
        q=np.indices((len(a),len(a))).reshape(2,-1).T
        x=(a[m+1]-a[m-1]).reshape(-1,2)
        y=m-q
        matrices[v]=unit(x).T@unit(y)/len(y)
    results={}
    for name,folds in groups().items():
        results[name]={}
        for f in folds:
            u,_,vt=np.linalg.svd(np.mean([matrices[v]for v in f['train']],axis=0))
            for v in f['val']:
                assert v not in f['train']
                results[name][v]=(u@vt).tolist()
    (W/'align.json').write_text(json.dumps(results,indent=2))
