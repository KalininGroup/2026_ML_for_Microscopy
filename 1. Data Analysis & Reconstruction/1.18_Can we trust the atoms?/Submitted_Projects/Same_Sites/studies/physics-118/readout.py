"""Loads the archived Gaussian-fit readout functions from shift-study/read.py without editing or importing it
(read.py imports the detector environment at module level). Only function bodies are reused, unchanged."""
import ast,hashlib
from pathlib import Path
import numpy as np
from scipy import ndimage as ndi, special
from scipy.spatial import cKDTree
src=Path(__file__).resolve().parents[1]/'shift-study'/'read.py'
READ_SHA=hashlib.sha256(src.read_bytes()).hexdigest()
tree=ast.parse(src.read_text(encoding='utf-8'))
keep=[n for n in tree.body if (isinstance(n,ast.FunctionDef) and n.name in('fourier','gaussian','refs','score','analytic'))
      or (isinstance(n,ast.Assign) and getattr(n.targets[0],'id','') in('a','pixel'))]
ns=dict(np=np,ndi=ndi,special=special,cKDTree=cKDTree)
exec(compile(ast.Module(keep,[]),str(src),'exec'),ns)
fourier,gaussian,refs,score,a,pixel=(ns[k] for k in('fourier','gaussian','refs','score','a','pixel'))
def read_null(tile,pix=pixel[0]):
    """Mean centre-minus-corners displacement (pm) over the four archived sampling phases, x axis seeds."""
    y,x=np.indices((160,160));res=[]
    for phase in range(4):
        rng=np.random.default_rng(1181600+phase)
        origin=79.5+rng.uniform(-.5,.5,2)
        u,v=(x-origin[0])*pix/a,(y-origin[1])*pix/a
        im=fourier(tile,u,v);im=np.maximum(0.,im)/im.max()
        d=score(gaussian(im),refs(0,0,origin,pix),pix)
        res.append(np.nanmean(d,0))
    return np.mean(res,0)
if __name__=='__main__':
    s=np.load(Path(__file__).parent/'smoke'/'smoke.npz')
    ref=np.load(src.parent/'results'/'scene000.npz')['image']
    print('read.py sha',READ_SHA[:16]);print('archived null (dx,dy pm):',np.round(read_null(ref),3))
    for name in('static','phonon'):
        for k in range(1,9):
            print(name,'%5.1f nm'%(k*3.124),np.round(read_null(s[name][k].T),3))
