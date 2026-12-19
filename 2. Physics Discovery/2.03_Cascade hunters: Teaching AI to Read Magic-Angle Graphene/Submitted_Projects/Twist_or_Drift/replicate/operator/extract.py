"""Pack only converged local spectra into a numerical archive. Retain the full retry table."""
from pathlib import Path
import numpy as np, csv
files=sorted(Path('runs/ipt_105_55_08').glob('nu_*.npz'))
assert len(files)==41
out=[];w=None; diagnostics=[]
for f in files:
    with np.load(f,allow_pickle=False) as data:
        nu=round(float(f.stem[3:]),3)
        ok=bool(data['converged'])
        diagnostics.append((nu,ok,int(data['attempt'])+1,float(data['nu']),float(data['mu']),float(data['nf'])))
        if ok:
            if w is None:w=data['w']
            assert np.allclose(data['w'],w) and np.isclose(data['T'],11.6)
            G=data['Gloc']
            out.append((nu,-G[:,8:].imag.sum(1)/np.pi,-G[:,:8].imag.sum(1)/np.pi))
with open('convergence.csv','w',newline='') as dst:
    wr=csv.writer(dst)
    wr.writerow(['nu','converged','attempts','actual_nu','mu_meV','nf'])
    wr.writerows(diagnostics)
nu,Af,Ac=map(np.asarray,zip(*out))
assert np.isfinite(Af).all() and np.isfinite(Ac).all()
np.savez_compressed('midpoint.npz',nu=nu,w=w,Af=Af,Ac=Ac)
print(len(out),'of',len(files),'converged, excluded', [r[0] for r in diagnostics if not r[1]])
