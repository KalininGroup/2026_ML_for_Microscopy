"""Additional post-lock reproduction of every draw from saved inner-only fits.
Repeat the optimizer once on volume 02, without substituting new parameters.
"""
import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parent))
from paths325 import *
from concurrent.futures import ProcessPoolExecutor
from prepare import RestrictedGrid
import scipy.optimize
def verify(v):
    dest=inputs/v
    grid=RestrictedGrid(raw,v,cache_size=16)
    grid.used=set()
    grid.expected={tuple(int(k[a])for a in 'zxy'):k['sha256'] for k in csvin(dest/'recorded.csv')if k['role']!='excluded'}
    fit=synth.GridFit.from_npz(dest/'inner.npz')
    assert fit.exclude_outer and fit.n_images==len(grid.expected)-1
    if v=='vol_02':
        orig=scipy.optimize.minimize
        def report(*a,**kw):
            s=orig(*a,**kw)
            print('volume 02 repeat optimization status',s.status,'success',s.success,'iterations',s.nit,flush=True)
            return s
        scipy.optimize.minimize=report
        try:rep=synth.fit_grid(grid,exclude_outer=True)
        finally:scipy.optimize.minimize=orig
        assert np.array_equal(fit.theta,rep.theta)and fit.noise==rep.noise and fit.h==rep.h
        print('volume 02 repeat parameters matched',flush=True)
    syn=synth.GridSynth(grid,fit,fit)
    with np.load(dest/'probes.npz')as f:features=f['features']
    rows=csvin(dest/'rendered.csv')
    for line in rows:
        t=tuple(int(line[a])for a in ('outward_z','x','y'))
        z=int(line['draw'])
        a,info=syn.heldout_frame(t,z)
        assert info['source']==[int(line[a])for a in 'zxy'] and hashed(a)==line['sim_sha']
        assert np.array_equal(image_features(a),features[int(line['index']),z])
    assert grid.used<=set(grid.expected)
    return len(rows)
if __name__=='__main__':
    with ProcessPoolExecutor(5)as pool:
        n=0
        for v,c in zip(views,pool.map(verify,views)):
            n+=c
            print(v,c,'verified',flush=True)
    assert n==17120
    print(n,'images and feature vectors reproduced')

