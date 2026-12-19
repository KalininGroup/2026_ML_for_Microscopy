"""Local-only helper for authorised participants. Reads two specified panels, never sends data."""
from pathlib import Path
import numpy as np,hashlib
SELECTED={'fig1d':'6c0a21d4cd68bb089302f6dd20ddef78ff2a3319c9a6d8e97f457851f676007e',
          'ext_data_fig4':'88bc3e0d8389d30c4fdf4a5f1e758efea9a1b21601248d3c3df2bf74205a054e'}
def load(root,panel):
    f=root/'experiment'/'yu2022'/(panel+'.npz')
    assert hashlib.sha256(f.read_bytes()).hexdigest()==SELECTED[panel]
    with np.load(f,allow_pickle=False) as t:
        x=t['nu'];b=t['B_T']
        mask=t['in_figure']
        assert np.isfinite(x).all() and np.isfinite(b).all() and mask.shape==(len(b),len(x))
        assert np.isin(mask,[0,1]).all()
        assert np.all(np.diff(x)>0)
        return x,b,mask.astype(bool)
def inventory(root):
    for k in SELECTED:
        x,b,m=load(root,k)
        print(k,m.shape,'covered fields',(b[m.any(1)].min(),b[m.any(1)].max()))
        for j in np.argsort(abs(b))[:4]:
            z=x[m[j]]
            print(round(b[j],4),len(z),None if not len(z) else np.round([z.min(),z.max(),np.diff(z).max()],3))
if __name__=='__main__':
    import sys
    inventory(Path(sys.argv[1]))
