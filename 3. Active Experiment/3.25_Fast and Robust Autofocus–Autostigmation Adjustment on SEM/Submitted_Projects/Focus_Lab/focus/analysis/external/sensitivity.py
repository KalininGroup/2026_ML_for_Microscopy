from pathlib import Path
import numpy as np,sys,json
sys.path.insert(0,str(Path(__file__).parent))
import external as e
e.cv2.setNumThreads(1)
e.md[1]='b4e621a0a66057e1f575206db29ed6fa'
src,out=map(Path,sys.argv[1:])
out.mkdir(exist_ok=False)
source,h0=e.extract(src,0)
target,h1=e.extract(src,1)
assert len(target)==170 and not set(h0)&set(h1)
train=[a for a in source if abs(a['wd'])<5]
w=np.zeros(len(train))
for ix in e.groups(train).values():w[ix]=1/len(ix)
w/=sum(w)
cal=json.loads(Path(__file__).with_name('decision.json').read_text())
y0=e.matrix(train,'target')
orientation={k:e.rot((w[:,None]*e.matrix(train,k)).T@y0)for k in e.features}
orientation['raw']=e.raw_orientation()
for k,x in orientation.items():np.testing.assert_allclose(x,cal['aligned'][k],atol=1e-8)
def describe(rows):
    y=e.matrix(rows,'target')
    g=e.groups(rows)
    est={k:e.matrix(rows,'pair'if k=='raw'else k)@m for k,m in orientation.items()}
    est['constant']=np.tile(e.unit(w[None,:]@y0),(len(rows),1))
    by={group:{k:float(np.mean((y[ix]*a[ix]).sum(axis=1)))for k,a in est.items()}for group,ix in g.items()}
    means={k:float(np.mean([b[k]for b in by.values()]))for k in est}
    print(len(rows),len(g),means,flush=True)
    return dict(n=len(rows),groups=len(g),means=means,sign_hits={k:int((a*y>0).sum())for k,a in est.items()},n_axes=int((y!=0).sum()),series=by)
a={'bracket':describe([r for r in target if abs(r['wd'])<5]),'outside':describe([r for r in target if abs(r['wd'])>=5]),'all':describe(target)}
(out/'additional.json').write_text(json.dumps(a,indent=2))

