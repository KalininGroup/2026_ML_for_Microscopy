"""Translation sensitivity on experimental signals. No external physical-location truth."""
from pathlib import Path
import numpy as np,sys,os,hashlib,json
from PIL import Image
from scipy import ndimage as ndi
from scipy.spatial import cKDTree
w=Path(__file__).parent
sys.path[:0]=[str(w),str(Path(os.environ['ASROOT'])/'pairs/evidence/Learned')]
import fit as nf,starter_fast
r=w/'independent'
def locate(tile,sig):
    if sig==2:
        x,_,ok=nf.fit(tile,np.array([[20.,20.]]))
        return x[0] if ok[0] else None
    x=starter_fast.predict(tile,float(sig),4,.25)['xy']
    if not len(x):return None
    ds=nf.size(x-20);return x[ds.argmin()] if ds.min()<=3 else None
def run():
    rng=np.random.default_rng(11815);out=[];summary=[]
    for f in json.loads((r/'manifest.json').read_bytes()):
        path=r/f['file'];assert hashlib.sha256(path.read_bytes()).hexdigest()==f['sha256']
        img=np.asarray(Image.open(path),float)
        assert img.ndim==2 and np.isfinite(img).all()
        pts=starter_fast.predict(img,1.,4,.25)['xy']
        dist=cKDTree(pts).query(pts,k=2)[0][:,1]
        ok=(dist>=10)&(pts>22).all(1)&(pts<np.array(img.shape[::-1])-22).all(1)
        subset=rng.permutation(np.flatnonzero(ok))[:160]
        print(path.name,'eligible',ok.sum(),'selected',len(subset),flush=True)
        for j,i in enumerate(subset):
            x,y=np.rint(pts[i]).astype(int)
            tile=img[y-20:y+21,x-20:x+21]
            direction=np.array([(1,0),(-1,0),(0,1),(0,-1)][j%4])
            base=[locate(tile,k) for k in range(3)]
            for size in [0,.25,.5,1.]:
                displacement=size*direction
                target=ndi.shift(tile,displacement[::-1],order=3,mode='reflect')
                for k,mode in enumerate(['raw','smooth','gaussian']):
                    p=locate(target,k)
                    err=nf.size(p-base[k]-displacement)if p is not None and base[k]is not None else None
                    out.append(dict(file=path.name,anchor=int(i),method=mode,x=x,y=y,dx=displacement[0],dy=displacement[1],size=size,error=err,pass02=int(err is not None and err<=.2)))
        for size in [0,.25,.5,1.]:
            for mode in ['raw','smooth','gaussian']:
                g=[i for i in out if i['file']==path.name and i['size']==size and i['method']==mode]
                err=[i['error']for i in g if i['error']is not None]
                summary.append(dict(file=path.name,method=mode,size=size,trials=len(g),available=len(err),within=sum(i['pass02']for i in g),median=np.median(err)if err else None))
                if size==.5:print(summary[-1],flush=True)
    nf.write(r/'outcomes.csv',out);nf.write(r/'sensitivity.csv',summary)
if __name__=='__main__':run()