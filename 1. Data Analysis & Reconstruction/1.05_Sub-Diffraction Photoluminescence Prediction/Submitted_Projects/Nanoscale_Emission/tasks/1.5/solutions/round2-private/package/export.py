"""One post-confirmation all-data fit, including a fine-grid ambiguity witness."""
from pathlib import Path
import numpy as np, importlib,sys
from scipy.ndimage import map_coordinates
from run import centers
from field import ambiguity,forward
D=Path.cwd()
data=D/'problems/confirm/data'
model=importlib.import_module(sys.argv[1])
maps=dict(np.load(data/'maps.npz'))
pos=centers()
y=np.load(data/'pl.npy').ravel()
inputs=model.prepare(maps,pos)
grid=np.stack(inputs[3],axis=-1).reshape(8192,-1)
f,d,a=model.fit(inputs,pos,y)
loc=pos+d
inside=((loc>=0)&(loc<=[63,127])).all(axis=1)
fine=f(grid).reshape(64,128)
proj=forward(fine,loc)
np.testing.assert_allclose(proj.ravel(),f(model.sample(inputs[2],pos,d)),atol=1e-4,rtol=0)
deleted=[]; residual=[]; shifts=[]
for tr,te in model.inner(pos):
    g,s,_=model.fit(inputs,pos[tr],y[tr])
    residual.extend(abs(g(model.sample(inputs[2],pos[te],s))-y[te]))
    deleted.append(g(grid))
    shifts.append(s)
assert len(residual)==880
w=np.sort(residual)[int(np.ceil(.9*881))-1]
yy,xx=np.indices((64,128))
rc=np.array([(yy-d[0]+.5)*22/64-.5,(xx-d[1]+.5)*40/128-.5])
registered=map_coordinates(y.reshape(22,40),rc,order=1,mode='constant',cval=np.nan)
witness=ambiguity(fine,loc)
np.testing.assert_allclose(forward(witness,loc),proj,atol=1e-7,rtol=0)
with (D/'map.npz').open('xb') as out:
    np.savez_compressed(out,method=model.METHOD,shift_yx=d,alpha=a,afm_yx=loc.reshape(22,40,2),
        inside=inside.reshape(22,40),pl_registered=registered,registered_mask=np.isfinite(registered),
        fine=fine,alternative_fine=witness,projection=proj,lower90=proj-w,upper90=proj+w,
        deletion_shifts=shifts,fine_deletion_sd=np.std(deleted,axis=0,ddof=1).reshape(64,128),
        calibration_abs=residual,topo_m=maps['pub_topo'])
print(model.METHOD,d,a,w,fine.min(),witness.min())
